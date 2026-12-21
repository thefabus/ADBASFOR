"""BASFOR as a differentiable JAX function, `run`; needs the `jax` extra.

`run` is a plain function, as JAX code is: it composes with `jax.jit`, `jax.grad`,
`jax.value_and_grad` and `jax.vmap`. It is a `jax.custom_vjp` whose forward and backward call the
NumPy core through `jax.pure_callback`, so the model runs on the CPU, outside XLA, and nothing can be
fused into it. Under `jax.vmap`, over params or the drivers, one callback gets the whole batch
(`vmap_method="expand_dims"`) and runs the model once per batch element, one after the other; a
batch of parameter sets, params of shape (batch, 59), is the same `jax.vmap` over params.

`variant` and `ndays` choose the computation, not values in it: they are Python values, fixed when
a function is traced. Under `jax.jit`, close over them or mark them static.

Shapes and `ndays` are checked when `run` is called or traced, and raise at once. Values (NaN, inf,
the order of the N deposition events) can only be checked on concrete arrays: `run` checks them
before it calls the model when it gets concrete arrays, but under a transformation (`jit`, `grad`,
`vmap`) the check happens in the callback, and the ValueError reaches the caller wrapped in a
`jax.errors.JaxRuntimeError` with the same message.
"""

from functools import partial

# Absolute imports resolve to JAX itself, not to this module of the same name.
try:
    import jax
    import jax.numpy as jnp
except ImportError as error:
    raise ImportError('adbasfor.jax needs JAX, the jax extra: pip install "adbasfor[jax]"') from error
import numpy as np

from adbasfor import _native
from adbasfor.core import INPUTS, check_dtype, check_finite, check_ndays, check_shapes, check_values
from adbasfor.schema import DRIVERS, NOUT, Variant, check_variant

__all__ = ["run"]


def _as_array(name: str, x) -> jax.Array:
    """`x` as a JAX array (or tracer), after checking its type and dtype."""
    if not isinstance(x, jax.Array | np.ndarray):
        raise TypeError(f"{name} must be a jax.Array or numpy.ndarray, got {type(x).__name__}")
    x = jnp.asarray(x)
    floating = jnp.issubdtype(x.dtype, jnp.floating)
    check_dtype(name, x.dtype, floating=floating, real=floating or jnp.issubdtype(x.dtype, jnp.integer))
    return x


def _concrete(arrays: tuple[jax.Array, ...]) -> list[np.ndarray] | None:
    """The arrays as NumPy arrays, or None if any is a tracer, whose values are not known yet."""
    try:
        return [np.asarray(x) for x in arrays]
    except jax.errors.TracerArrayConversionError:
        return None


def _forward_host(variant: Variant, ndays: int, *arrays: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(x) for x in arrays]
    check_values(dict(zip(INPUTS, arrays, strict=True)), ndays)
    return _native.forward(variant, arrays, ndays).astype(arrays[0].dtype)


def _backward_host(variant: Variant, ndays: int, grad_output: np.ndarray, *arrays: np.ndarray) -> list:
    """Gradients of the floating inputs, in their dtypes; integer inputs take none."""
    grad_output = np.asarray(grad_output)
    check_finite("the incoming gradient of the output", grad_output)
    arrays = [np.asarray(x) for x in arrays]
    # One gradient per batch element, also for inputs without a batch dimension: the batching
    # rule of pure_callback expects every result batched, and vmap sums them itself.
    grads = _native.backward(variant, arrays, ndays, grad_output, reduce=False)
    return [grad.astype(x.dtype) for grad, x in zip(grads, arrays, strict=True) if _floating(x)]


def _floating(x) -> bool:
    return jnp.issubdtype(x.dtype, jnp.floating)


def _forward(variant: Variant, ndays: int, arrays: tuple[jax.Array, ...]) -> jax.Array:
    result = jax.ShapeDtypeStruct((ndays, NOUT), arrays[0].dtype)
    callback = partial(_forward_host, variant, ndays)
    return jax.pure_callback(callback, result, *arrays, vmap_method="expand_dims")


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def _basfor(variant, ndays, params, weather, fertilisation, n_deposition, pruning, thinning):
    return _forward(variant, ndays, (params, weather, fertilisation, n_deposition, pruning, thinning))


def _basfor_fwd(variant, ndays, *arrays):
    return _forward(variant, ndays, arrays), arrays


def _basfor_bwd(variant, ndays, arrays, grad_output):
    results = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays if _floating(x)]
    callback = partial(_backward_host, variant, ndays)
    grads = iter(jax.pure_callback(callback, results, grad_output, *arrays, vmap_method="expand_dims"))
    return tuple(next(grads) if _floating(x) else None for x in arrays)  # None: no gradient


_basfor.defvjp(_basfor_fwd, _basfor_bwd)


def run(
    params: jax.Array,
    *,
    variant: Variant,
    weather: jax.Array,
    fertilisation: jax.Array,
    n_deposition: jax.Array,
    pruning: jax.Array,
    thinning: jax.Array,
    ndays: int | None = None,
) -> jax.Array:
    """Run BASFOR; returns the output of shape (ndays, 36), columns as in `Output`, differentiable
    with respect to params and every floating driver. Params of shape (batch, 59), a batch of
    parameter sets that share the drivers, give (batch, ndays, 36), as `jax.vmap` over params does.

    The arguments are those of `adbasfor.run`, as JAX or NumPy arrays; `variant` and `ndays` are
    static (Python values). The model computes in float64, as BASFOR does, and returns the dtype
    of `params`. JAX makes every array float32 unless `jax_enable_x64` is set
    (`jax.config.update("jax_enable_x64", True)`), so set it for results to full precision.
    Gradients come in the dtype of their input; integer drivers take none.

    Wrong shapes, `ndays` out of range and non-finite values raise a ValueError naming the
    argument, wrong types a TypeError; under `jit`, `grad` or `vmap` a ValueError about the values
    arrives as a `jax.errors.JaxRuntimeError` (see the module docstring).
    """
    variant = check_variant(variant)
    inputs = (params, weather, fertilisation, n_deposition, pruning, thinning)
    arrays = tuple(_as_array(name, x) for name, x in zip(INPUTS, inputs, strict=True))
    check_shapes({name: tuple(x.shape) for name, x in zip(INPUTS, arrays, strict=True)})
    ndays = check_ndays(ndays, arrays[1].shape[0])
    if (concrete := _concrete(arrays)) is not None:
        check_values(dict(zip(INPUTS, concrete, strict=True)), ndays)
    if arrays[0].ndim == 2:
        unbatched = (None,) * len(DRIVERS)
        return jax.vmap(partial(_basfor, variant, ndays), in_axes=(0, *unbatched))(*arrays)
    return _basfor(variant, ndays, *arrays)
