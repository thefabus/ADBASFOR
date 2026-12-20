"""BASFOR in PyTorch; needs the `torch` extra.

`run` is the differentiable function, with the arguments of `adbasfor.run`; `BASFOR` is a module that
holds the parameters, for training them with a torch optimiser.

Each variant is one PyTorch custom op on checked float64 CPU tensors, the autograd boundary to the
Fortran code; its backward calls BASFOR's Enzyme derivative. `run` checks the caller's inputs with
`adbasfor.core` and casts them to the op, so that autograd returns each gradient in the dtype and
device of its input.
"""

from collections.abc import Iterable
from functools import partial
from operator import index

# Absolute imports resolve to PyTorch itself, not to this module of the same name.
try:
    import torch
    from torch import nn
    from torch.nn.utils import parametrize
except ImportError as error:
    raise ImportError(
        'adbasfor.torch needs PyTorch, the torch extra of adbasfor: pip install "adbasfor[torch]"'
    ) from error

from adbasfor import _native
from adbasfor.core import INPUTS, check_dtype, check_finite, check_inputs, check_params_shape
from adbasfor.schema import NPARAMS, VARIANTS, Variant, check_variant

__all__ = ["BASFOR", "Bounded", "run"]


def _forward(variant: Variant, tensors: tuple[torch.Tensor, ...], ndays: int) -> torch.Tensor:
    return torch.from_numpy(_native.forward(variant, [t.numpy() for t in tensors], ndays))


def _setup_context(ctx, inputs, output) -> None:
    *tensors, ndays = inputs
    ctx.save_for_backward(*tensors)
    ctx.ndays = ndays


def _backward(variant: Variant, ctx, grad_output: torch.Tensor):
    grad_output = grad_output.detach().cpu().numpy()
    check_finite("the incoming gradient of the output", grad_output)
    arrays = [t.detach().numpy() for t in ctx.saved_tensors]
    grads = _native.backward(variant, arrays, ctx.ndays, grad_output, reduce=True)
    return (*(torch.from_numpy(g) for g in grads), None)  # no gradient for ndays


def _register(variant: Variant) -> torch.library.CustomOpDef:
    """The op `adbasfor::<variant>`; custom_op reads its schema from the annotations below."""

    def basfor(
        params: torch.Tensor,
        weather: torch.Tensor,
        fertilisation: torch.Tensor,
        n_deposition: torch.Tensor,
        pruning: torch.Tensor,
        thinning: torch.Tensor,
        ndays: int,
    ) -> torch.Tensor:
        return _forward(variant, (params, weather, fertilisation, n_deposition, pruning, thinning), ndays)

    op = torch.library.custom_op(f"adbasfor::{variant}", basfor, mutates_args=(), device_types="cpu")
    op.register_autograd(partial(_backward, variant), setup_context=_setup_context)
    return op


# Run BASFOR for `ndays` days on float64 CPU tensors of checked inputs; returns (ndays, NOUT), or
# (batch, ndays, NOUT) for params of shape (batch, NPARAMS).
OPS: dict[Variant, torch.library.CustomOpDef] = {variant: _register(variant) for variant in VARIANTS}


def _check_tensor(name: str, tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    real = not (tensor.is_complex() or tensor.dtype == torch.bool)
    check_dtype(name, tensor.dtype, floating=tensor.is_floating_point(), real=real)


def run(
    params: torch.Tensor,
    *,
    variant: Variant,
    weather: torch.Tensor,
    fertilisation: torch.Tensor,
    n_deposition: torch.Tensor,
    pruning: torch.Tensor,
    thinning: torch.Tensor,
    ndays: int | None = None,
) -> torch.Tensor:
    """Run BASFOR; returns the output of shape (ndays, 36), columns as in `Output`, or
    (batch, ndays, 36) for a batch of parameter sets, differentiable with respect to every input.

    The arguments are those of `adbasfor.run`, as tensors:

    - `params`: the 59 parameters in the order of `Param`, any floating dtype; or a batch of
      parameter sets, (batch, 59), which share the drivers and run one after the other.
    - `variant`: "coniferous" or "deciduous", one of `VARIANTS`.
    - `weather`: (days, 7), columns as in `Weather`; rows after `ndays` are not used.
    - `fertilisation`, `n_deposition`, `pruning`, `thinning`: (events, 3) with 0 to 100 events,
      columns as in `Event`. Integer tensors are fine. BASFOR interpolates `n_deposition`
      between its events, so it needs at least 2, in order of date, spanning the simulated days.
    - `ndays`: the number of days to run, 1 to the number of weather rows; all of them by default.

    The model computes in float64, as BASFOR does. The output has the dtype and device of
    `params`; gradients flow to every tensor input in its own shape, dtype and device, but not to
    `ndays`; for a batch, the gradients of the drivers sum over it. Inputs on another device than
    the CPU are copied to the CPU and back, through autograd.

    Wrong shapes, `ndays` out of range and non-finite values (NaN, inf) in any input or in the
    incoming gradient raise a ValueError naming the argument; wrong types a TypeError. The output
    is not checked: NaN output from finite inputs means parameters outside the model's range.
    """
    variant = check_variant(variant)
    tensors = (params, weather, fertilisation, n_deposition, pruning, thinning)
    for name, tensor in zip(INPUTS, tensors, strict=True):
        _check_tensor(name, tensor)
    # Differentiable casts, so that autograd returns each gradient in the dtype and device of its input.
    cpu = [tensor.to(device="cpu", dtype=torch.float64) for tensor in tensors]
    ndays = check_inputs({name: x.detach().numpy() for name, x in zip(INPUTS, cpu, strict=True)}, ndays)
    output = OPS[variant](*cpu, ndays)
    return output.to(device=params.device, dtype=params.dtype)


class Bounded(nn.Module):
    """`lower + (upper - lower) * sigmoid(x)`: a parametrisation that maps any real x into
    (lower, upper), so that an optimiser can step freely while the parameter stays in its bounds.
    Its `right_inverse`, the logit of the scaled value, sets x from a value in real units."""

    def __init__(self, lower: torch.Tensor, upper: torch.Tensor):
        super().__init__()
        self.register_buffer("lower", lower)
        self.register_buffer("upper", upper)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lower + (self.upper - self.lower) * torch.sigmoid(x)

    def right_inverse(self, value: torch.Tensor) -> torch.Tensor:
        return torch.logit((value - self.lower) / (self.upper - self.lower))


def _indices(trainable: Iterable[int] | None) -> list[int]:
    """The positions of the trainable parameters, in the given order; all of them for None."""
    if trainable is None:
        return list(range(NPARAMS))
    try:
        positions = [index(i) for i in trainable]
    except TypeError:
        raise TypeError("trainable must be a sequence of adbasfor.Param or integer positions") from None
    if not all(0 <= i < NPARAMS for i in positions):
        raise ValueError(f"trainable must hold positions from 0 to {NPARAMS - 1}, got {positions}")
    if len(set(positions)) != len(positions):
        raise ValueError(f"trainable must not repeat a parameter, got {positions}")
    return positions


def _bounds(bounds, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`bounds` as tensors like `values`, the trainable parameters, which must lie strictly within."""
    lower, upper = (torch.as_tensor(b, dtype=values.dtype, device=values.device) for b in bounds)
    count = values.shape[-1]
    if lower.shape != (count,) or upper.shape != (count,):
        raise ValueError(
            f"bounds must be (lower, upper) of shape ({count},), one per trainable parameter, "
            f"got {tuple(lower.shape)} and {tuple(upper.shape)}"
        )
    if not (lower < upper).all():
        raise ValueError("bounds must have lower < upper for every trainable parameter")
    # On a bound, the unconstrained value would be infinite.
    if not ((lower < values) & (values < upper)).all():
        raise ValueError("the trainable parameters must start strictly within their bounds")
    return lower, upper


class BASFOR(nn.Module):
    """BASFOR with its parameters, for training them: `model(**drivers)` runs `run(model.params, ...)`.

    - `variant`: "coniferous" or "deciduous".
    - `params`: the initial values of the 59 parameters in the order of `Param`, a tensor or NumPy
      array of a floating dtype, which the module keeps; or a batch of parameter sets, (batch, 59),
      each trained on its own, as an ensemble.
    - `trainable`: the parameters to train, as `Param` members or positions; all by default. They
      form `model.trainable`, an `nn.Parameter` of shape (len(trainable),) or (batch, len(trainable)),
      in the given order; the others are the buffer `model.fixed`.
    - `bounds`: optionally (lower, upper), one value per trainable parameter, in real units. Then
      `trainable` is registered with `torch.nn.utils.parametrize` through `Bounded`, so that the
      optimiser works on an unconstrained value while `model.trainable` reads (and, under
      `torch.no_grad()`, takes) values in real units within the bounds.

    `model.params` holds all 59 parameters in real units. `.to()`, `.float()` and `.double()`
    convert the parameters and so the output; the model itself computes in float64.
    """

    def __init__(
        self,
        variant: Variant,
        params,
        *,
        trainable: Iterable[int] | None = None,
        bounds: tuple | None = None,
    ):
        super().__init__()
        self.variant = check_variant(variant)
        params = torch.as_tensor(params)
        check_dtype("params", params.dtype, floating=params.is_floating_point(), real=not params.is_complex())
        check_params_shape(tuple(params.shape))
        check_finite("params", params.detach().cpu().double().numpy())
        positions = _indices(trainable)
        fixed = sorted(set(range(NPARAMS)) - set(positions))
        # params = cat(trainable, fixed)[..., order]
        order = torch.argsort(torch.tensor(positions + fixed))
        self.register_buffer("order", order, persistent=False)
        values = params.detach()[..., positions].clone()
        self.trainable = nn.Parameter(values)
        self.register_buffer("fixed", params.detach()[..., fixed].clone())
        if bounds is not None:
            parametrize.register_parametrization(self, "trainable", Bounded(*_bounds(bounds, values)))

    @property
    def params(self) -> torch.Tensor:
        """All 59 parameters in real units, (59,) or (batch, 59)."""
        return torch.cat([self.trainable, self.fixed], dim=-1)[..., self.order]

    def extra_repr(self) -> str:
        return f"variant={self.variant!r}, trainable={NPARAMS - self.fixed.shape[-1]} of {NPARAMS}"

    def forward(
        self,
        *,
        weather: torch.Tensor,
        fertilisation: torch.Tensor,
        n_deposition: torch.Tensor,
        pruning: torch.Tensor,
        thinning: torch.Tensor,
        ndays: int | None = None,
    ) -> torch.Tensor:
        """The output of `run` for the module's parameters and these drivers."""
        return run(
            self.params,
            variant=self.variant,
            weather=weather,
            fertilisation=fertilisation,
            n_deposition=n_deposition,
            pruning=pruning,
            thinning=thinning,
            ndays=ndays,
        )
