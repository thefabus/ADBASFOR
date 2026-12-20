"""Shapes, dtypes, layouts and devices of the PyTorch module, and its use behind a network."""

import math
import re

import numpy as np
import pytest
from conftest import SHORT_DAYS

from adbasfor import Output, Param

torch = pytest.importorskip("torch")
nn = torch.nn
from adbasfor.torch import ADBASFOR  # noqa: E402


@pytest.fixture
def inputs(arrays) -> dict[str, torch.Tensor]:
    """The arrays of the first days of CONIFEROUS-1 as tensors: `model(**inputs)`."""
    return {name: torch.from_numpy(x) for name, x in arrays.items()}


@pytest.fixture(scope="session")
def model() -> ADBASFOR:
    return ADBASFOR("coniferous")


def gradients(model, inputs, ndays=None):
    """Output and the gradient of its mean GPP with respect to every floating input."""
    inputs = {name: x.detach().clone().requires_grad_(x.is_floating_point()) for name, x in inputs.items()}
    output = model(**inputs, ndays=ndays)
    output[:, Output.GPP_gCm2d].mean().backward()
    return output, {name: x.grad for name, x in inputs.items()}


def test_keyword_only_drivers(model, inputs):
    params = inputs.pop("params")
    with pytest.raises(TypeError):
        model(params, *inputs.values())


def test_output_and_gradients_have_the_shapes_of_the_caller(model, inputs):
    output, grads = gradients(model, inputs)
    assert output.shape == (SHORT_DAYS, len(Output))
    for name, x in inputs.items():
        assert grads[name].shape == x.shape, name
    assert grads["params"].count_nonzero() > 0
    assert grads["weather"].count_nonzero() > 0


def test_ndays_runs_the_first_days_only(model, inputs):
    full = model(**inputs)
    output, grads = gradients(model, inputs, ndays=100)
    torch.testing.assert_close(output, full[:100], rtol=0, atol=0)
    assert grads["weather"].shape == (SHORT_DAYS, 7)
    assert grads["weather"][100:].count_nonzero() == 0


def test_empty_calendars_mean_no_events(model, inputs):
    """The site has no fertilisation or pruning; padding the empty calendars must add no event."""
    assert inputs["fertilisation"].shape == inputs["pruning"].shape == (0, 3)
    output, grads = gradients(model, inputs)
    assert torch.isfinite(output).all()
    assert grads["fertilisation"].shape == (0, 3)


def test_calendar_with_100_events(model, inputs):
    """Unused events (year -1) fill the calendar to the size BASFOR declares; the result is the same."""
    padding = torch.full((100 - len(inputs["thinning"]), 3), -1.0, dtype=torch.float64)
    full = {**inputs, "thinning": torch.cat([inputs["thinning"], padding])}
    torch.testing.assert_close(model(**full), model(**inputs), rtol=0, atol=0)


def test_integer_calendars(model, inputs):
    inputs["thinning"] = torch.tensor([[1900, 200, 0]])
    output, grads = gradients(model, inputs)
    assert torch.isfinite(output).all()
    assert grads["thinning"] is None  # integer tensors take no gradient


def test_float32_matches_float64(model, inputs):
    """Float32 inputs give the float64 result of the same (rounded) values, in float32."""
    single = {name: x.float() for name, x in inputs.items()}
    double = {name: x.double() for name, x in single.items()}
    output32, grads32 = gradients(model, single)
    output64, grads64 = gradients(model, double)
    assert output32.dtype == torch.float32
    torch.testing.assert_close(output32, output64.float())
    for name in inputs:
        assert grads32[name].dtype == torch.float32, name
        torch.testing.assert_close(grads32[name], grads64[name].float(), msg=name)


def test_non_contiguous_inputs(model, inputs):
    """Transposed and strided views give the same output and gradients as contiguous copies."""
    views = {
        "params": torch.stack([inputs["params"], inputs["params"]], dim=1)[:, 0],
        "weather": inputs["weather"].T.contiguous().T,
        "n_deposition": torch.repeat_interleave(inputs["n_deposition"], 2, dim=0)[::2],
    }
    assert not any(view.is_contiguous() for view in views.values())
    expected, expected_grads = gradients(model, inputs)
    output, grads = gradients(model, {**inputs, **views})
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    for name in inputs:
        torch.testing.assert_close(grads[name], expected_grads[name], rtol=0, atol=0, msg=name)


def test_parameters_from_a_network(model, inputs):
    """A layer predicts relative changes of the parameters; the loss gradient reaches its weights."""
    torch.manual_seed(0)
    layer = nn.Linear(4, len(Param))
    nn.init.normal_(layer.weight, std=0.01)
    features = torch.randn(4)
    params = inputs.pop("params").float() * torch.exp(layer(features))
    output = model(params, **inputs)
    output[:, Output.GPP_gCm2d].mean().backward()
    assert output.dtype == torch.float32
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.count_nonzero() > 0
    assert layer.bias.grad[Param.LUEMAX] != 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_tensors_are_run_on_the_cpu(model, inputs):
    params = inputs.pop("params").cuda().requires_grad_()
    output = model(params, **inputs)
    assert output.device == params.device
    output.sum().backward()
    assert params.grad.device == params.device


def test_variant_is_shown():
    assert repr(ADBASFOR("deciduous")) == "ADBASFOR(variant='deciduous')"


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        ADBASFOR("evergreen")


def test_module_matches_the_numpy_interface(site):
    """The module returns the output and gradients of `adbasfor.run` and `adbasfor.vjp`, unchanged."""
    weights = np.zeros((site.ndays, len(Output)))
    weights[-3650:, Output.GPP_gCm2d] = 1 / 3650
    inputs = {name: torch.tensor(x, requires_grad=True) for name, x in site.inputs.items()}
    output = ADBASFOR(site.variant)(**inputs)
    (output * torch.from_numpy(weights)).sum().backward()
    np.testing.assert_array_equal(output.detach().numpy(), site.run())
    expected = site.gradient(weights)
    for name, x in inputs.items():
        np.testing.assert_array_equal(x.grad.numpy(), expected[name], err_msg=name)


def test_arrays_are_not_tensors(model, inputs):
    inputs["weather"] = inputs["weather"].numpy()
    with pytest.raises(TypeError, match="weather must be a torch.Tensor, got ndarray"):
        model(**inputs)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_incoming_gradient(model, inputs, value):
    params = inputs.pop("params").requires_grad_()
    output = model(params, **inputs)
    weights = torch.zeros_like(output)
    weights[17, Output.GPP_gCm2d] = value
    position = (17, int(Output.GPP_gCm2d))
    message = f"the incoming gradient of the output contains {value} at index {position}"
    with pytest.raises(ValueError, match=re.escape(message)):
        (output * weights).sum().backward()


def test_a_batch_of_parameter_sets(model, inputs, param_sets):
    """Each parameter set as on its own; the gradient of a shared driver sums over the batch."""
    inputs.pop("params")
    weights = torch.from_numpy(np.random.default_rng(0).normal(size=(len(param_sets), 100, len(Output))))

    def run(params, weights):
        params = params.clone().requires_grad_()
        weather = inputs["weather"].clone().requires_grad_()
        output = model(params, **{**inputs, "weather": weather}, ndays=100)
        (output * weights).sum().backward()
        return output.detach(), params.grad, weather.grad

    output, params_grad, weather_grad = run(torch.from_numpy(param_sets), weights)
    singles = [run(*pair) for pair in zip(torch.from_numpy(param_sets), weights, strict=True)]
    assert output.shape == (3, 100, len(Output))
    torch.testing.assert_close(output, torch.stack([single[0] for single in singles]), rtol=0, atol=0)
    torch.testing.assert_close(params_grad, torch.stack([single[1] for single in singles]), rtol=0, atol=0)
    weather_sum = singles[0][2] + singles[1][2] + singles[2][2]
    torch.testing.assert_close(weather_grad, weather_sum, rtol=0, atol=0)


def test_gradcheck_of_a_batch(model, inputs, param_sets):
    """Autograd against finite differences, in relative changes of the parameters."""
    inputs.pop("params")
    params = torch.from_numpy(param_sets[:2])

    def gpp(scale):
        return model(params * scale, **inputs, ndays=30)[..., Output.GPP_gCm2d]

    scale = torch.ones_like(params, requires_grad=True)
    assert torch.autograd.gradcheck(gpp, scale, eps=1e-6, atol=1e-8, rtol=1e-4)
