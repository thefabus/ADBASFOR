"""A batch of parameter sets through the NumPy interface: the stack of the runs one at a time."""

import numpy as np
import pytest

import adbasfor
from adbasfor import Output


def run(arrays, **options):
    return adbasfor.run(**arrays, variant="coniferous", **options)


def vjp(arrays, grad_output, **options):
    return adbasfor.vjp(grad_output=grad_output, **arrays, variant="coniferous", **options)


@pytest.fixture
def grad_output(param_sets) -> np.ndarray:
    """Random weights of the output, one set per parameter set, for 100 days."""
    return np.random.default_rng(0).normal(size=(len(param_sets), 100, len(Output)))


def test_run_stacks_the_single_runs(arrays, param_sets):
    output = run({**arrays, "params": param_sets}, ndays=100)
    expected = np.stack([run({**arrays, "params": params}, ndays=100) for params in param_sets])
    np.testing.assert_array_equal(output, expected)


def test_a_batch_of_one_is_one_run(arrays):
    output = run({**arrays, "params": arrays["params"][None]})
    np.testing.assert_array_equal(output, run(arrays)[None])


def test_output_takes_the_dtype_of_params(arrays, param_sets):
    output = run({**arrays, "params": param_sets.astype(np.float32)}, ndays=10)
    assert output.dtype == np.float32
    assert output.shape == (3, 10, len(Output))


def test_vjp_per_parameter_set_and_summed_over_the_shared_drivers(arrays, param_sets, grad_output):
    """The drivers are inputs of every run, so their gradient is the sum of those of the runs."""
    grads = vjp({**arrays, "params": param_sets}, grad_output, ndays=100)
    singles = [
        vjp({**arrays, "params": params}, weights, ndays=100)
        for params, weights in zip(param_sets, grad_output, strict=True)
    ]
    np.testing.assert_array_equal(grads["params"], np.stack([single["params"] for single in singles]))
    for name in arrays.keys() - {"params"}:
        expected = singles[0][name] + singles[1][name] + singles[2][name]
        assert grads[name].shape == arrays[name].shape, name
        np.testing.assert_array_equal(grads[name], expected, err_msg=name)


def test_vjp_of_an_empty_batch(arrays):
    params = np.empty((0, len(arrays["params"])))
    grads = vjp({**arrays, "params": params}, np.empty((0, 100, len(Output))), ndays=100)
    assert grads["params"].shape == (0, len(arrays["params"]))
    assert not grads["weather"].any()
