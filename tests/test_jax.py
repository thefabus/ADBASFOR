"""The JAX function under jit, grad and vmap, in float32 and float64, against the NumPy interface."""

import math
from functools import partial

import numpy as np
import pytest
from conftest import SHORT_DAYS

import adbasfor
from adbasfor import Output, Param

jax = pytest.importorskip("jax")
jnp = jax.numpy
from adbasfor.jax import run  # noqa: E402

GPP = Output.GPP_gCm2d


@pytest.fixture
def drivers(arrays) -> dict[str, np.ndarray]:
    """The drivers of the first days of CONIFEROUS-1: `arrays` without params."""
    return {name: x for name, x in arrays.items() if name != "params"}


def mean_gpp(params, drivers, **options):
    """The mean GPP over the days, per parameter set for a batch."""
    return run(params, variant="coniferous", **drivers, **options)[..., GPP].mean(axis=-1)


def gpp_weights(ndays: int) -> np.ndarray:
    """The gradient of the mean GPP with respect to the output."""
    weights = np.zeros((ndays, len(Output)))
    weights[:, GPP] = 1 / ndays
    return weights


def batch_gpp_vjp(param_sets, drivers, ndays: int) -> dict[str, np.ndarray]:
    """`adbasfor.vjp` of the mean GPP of each parameter set, summed over the batch."""
    weights = np.stack([gpp_weights(ndays)] * len(param_sets))
    return adbasfor.vjp(param_sets, weights, variant="coniferous", **drivers, ndays=ndays)


def test_x64_is_enabled():
    """The comparisons with float64 results below need it; conftest.py sets it."""
    assert jnp.asarray(1.0).dtype == jnp.float64


def test_function_matches_the_numpy_interface(site):
    """Output and gradients for every floating input are those of `adbasfor.run` and `adbasfor.vjp`."""
    weights = np.zeros((site.ndays, len(Output)))
    weights[-3650:, GPP] = 1 / 3650

    def loss(inputs):
        return jnp.sum(run(**inputs, variant=site.variant) * weights)

    output = run(**site.inputs, variant=site.variant)
    np.testing.assert_array_equal(output, site.run())
    grads = jax.grad(loss)(site.inputs)
    expected = site.gradient(weights)
    for name in site.inputs:
        np.testing.assert_array_equal(grads[name], expected[name], err_msg=name)


def test_jit_and_value_and_grad(arrays, drivers):
    params = arrays["params"]
    value, grad = jax.jit(jax.value_and_grad(mean_gpp), static_argnames="ndays")(params, drivers, ndays=100)
    expected = adbasfor.vjp(params, gpp_weights(100), variant="coniferous", **drivers, ndays=100)
    assert value == pytest.approx(adbasfor.run(params, variant="coniferous", **drivers)[:100, GPP].mean())
    np.testing.assert_allclose(grad, expected["params"], rtol=1e-12)


def test_ndays_runs_the_first_days_only(arrays, drivers):
    output = run(arrays["params"], variant="coniferous", **drivers, ndays=100)
    assert output.shape == (100, len(Output))
    grad = jax.grad(lambda weather: mean_gpp(arrays["params"], {**drivers, "weather": weather}, ndays=100))(
        drivers["weather"]
    )
    assert grad.shape == (SHORT_DAYS, 7)
    assert jnp.count_nonzero(grad[100:]) == 0


def test_vmap_over_params(arrays, drivers):
    """A batch of parameter sets, run one after the other, each as on its own."""
    batch = np.stack([arrays["params"] * scale for scale in (1.0, 1.05, 0.95)])
    outputs = jax.vmap(lambda params: run(params, variant="coniferous", **drivers))(batch)
    grads = jax.jit(jax.vmap(jax.grad(mean_gpp), in_axes=(0, None)))(batch, drivers)
    for params, output, grad in zip(batch, outputs, grads, strict=True):
        np.testing.assert_array_equal(output, adbasfor.run(params, variant="coniferous", **drivers))
        expected = adbasfor.vjp(params, gpp_weights(SHORT_DAYS), variant="coniferous", **drivers)
        np.testing.assert_allclose(grad, expected["params"], rtol=1e-12)


def test_float32_inputs(arrays):
    """Float32 inputs give the float64 result of the same (rounded) values, in float32."""
    single = {name: x.astype(np.float32) for name, x in arrays.items()}
    double = {name: x.astype(np.float64) for name, x in single.items()}

    def loss(inputs):
        return run(**inputs, variant="coniferous")[:, GPP].mean()

    output = run(**single, variant="coniferous")
    assert output.dtype == jnp.float32
    np.testing.assert_allclose(output, run(**double, variant="coniferous").astype(np.float32), rtol=1e-6)
    grads32, grads64 = jax.grad(loss)(single), jax.grad(loss)(double)
    for name in arrays:
        assert grads32[name].dtype == jnp.float32, name
        # The mean is taken in float32, so gradients that cancel to rounding error differ in absolute terms.
        scale = np.abs(grads64[name]).max(initial=0.0)
        np.testing.assert_allclose(grads32[name], grads64[name], rtol=1e-5, atol=1e-6 * scale, err_msg=name)


def test_without_x64_the_output_is_float32(arrays, drivers):
    with jax.enable_x64(False):
        output = run(arrays["params"], variant="coniferous", **drivers)
        grad = jax.grad(mean_gpp)(arrays["params"], drivers)
    assert output.dtype == grad.dtype == jnp.float32


def test_integer_calendars(arrays, drivers):
    """Integer drivers take no gradient; the others still do."""
    drivers["thinning"] = np.array([[1900, 200, 0]])
    grad = jax.grad(mean_gpp)(arrays["params"], drivers)
    assert jnp.isfinite(grad).all()
    assert grad[Param.LUEMAX] > 0


def test_arrays_must_be_arrays(arrays, drivers):
    drivers["weather"] = drivers["weather"].tolist()
    with pytest.raises(TypeError, match="weather must be a jax.Array or numpy.ndarray, got list"):
        run(arrays["params"], variant="coniferous", **drivers)


def test_shapes_are_checked_when_traced(arrays, drivers):
    drivers["weather"] = drivers["weather"][:, :6]
    with pytest.raises(ValueError, match=r"weather must have shape \(days, 7\)"):
        jax.jit(mean_gpp)(arrays["params"], drivers)


def test_values_are_checked_in_the_callback_under_jit(arrays, drivers):
    drivers["weather"][123, 3] = math.nan
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"weather contains nan at index \(123, 3\)"):
        jax.jit(mean_gpp)(arrays["params"], drivers)


def test_non_finite_incoming_gradient(arrays, drivers):
    weights = np.zeros((SHORT_DAYS, len(Output)))
    weights[17, GPP] = math.inf

    def loss(params):
        return jnp.sum(run(params, variant="coniferous", **drivers) * weights)

    message = r"the incoming gradient of the output contains inf at index \(17, 31\)"
    with pytest.raises(jax.errors.JaxRuntimeError, match=message):
        jax.grad(loss)(arrays["params"])


def test_a_batch_of_parameter_sets(param_sets, drivers):
    """Explicit batch, vmap and single runs agree to the bit, in output and parameter gradient."""
    explicit = run(param_sets, variant="coniferous", **drivers, ndays=100)
    vmapped = jax.vmap(lambda params: run(params, variant="coniferous", **drivers, ndays=100))(param_sets)
    singles = [run(params, variant="coniferous", **drivers, ndays=100) for params in param_sets]
    assert explicit.shape == (3, 100, len(Output))
    np.testing.assert_array_equal(explicit, vmapped)
    np.testing.assert_array_equal(explicit, np.stack(singles))
    grad = jax.jit(jax.grad(lambda params: mean_gpp(params, drivers, ndays=100).sum()))(param_sets)
    grads = jax.jit(jax.vmap(jax.grad(partial(mean_gpp, ndays=100)), in_axes=(0, None)))
    np.testing.assert_array_equal(grad, grads(param_sets, drivers))
    expected = batch_gpp_vjp(param_sets, drivers, 100)
    np.testing.assert_array_equal(grad, expected["params"])


def test_gradient_of_a_shared_driver_sums_over_the_batch(param_sets, drivers):
    def loss(weather):
        return mean_gpp(param_sets, {**drivers, "weather": weather}, ndays=100).sum()

    expected = batch_gpp_vjp(param_sets, drivers, 100)
    np.testing.assert_allclose(jax.grad(loss)(drivers["weather"]), expected["weather"], rtol=1e-12, atol=0)


def test_vmap_over_a_driver_and_over_a_batch(arrays, param_sets, drivers):
    """Each callback gets the batch of every vmap at once; drivers may be batched by vmap too."""
    weather = np.stack([drivers["weather"], drivers["weather"] * 1.01])

    def batch_run(params, weather):
        return run(params, variant="coniferous", **{**drivers, "weather": weather}, ndays=50)

    outputs = jax.jit(jax.vmap(batch_run, in_axes=(None, 0)))(param_sets, weather)
    assert outputs.shape == (2, 3, 50, len(Output))
    for w, output in zip(weather, outputs, strict=True):
        for params, single in zip(param_sets, output, strict=True):
            np.testing.assert_array_equal(single, batch_run(params, w))
