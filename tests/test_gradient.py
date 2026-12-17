"""Gradients from Enzyme against central finite differences of the same library."""

import numpy as np
import pytest
import torch

from adbasfor import ADBASFOR
from adbasfor.general import NOUT, OUTPUT_NAMES

STEPS = (1e-4, 1e-5, 1e-6)
LAST_DECADE = slice(-3650, None)
WEATHER_COLUMNS = {"radiation": 2, "temperature": 3, "rain": 4, "wind": 5, "vapour_pressure": 6}


def output_weights(site, output):
    """Weights that select the mean of one output over the last ten years."""
    weights = np.zeros((site.ndays, NOUT))
    weights[LAST_DECADE, OUTPUT_NAMES.index(output)] = 1 / 3650
    return weights


def finite_differences(site, name, direction):
    """Derivative of every output mean along `direction`, one row per step size."""

    def means(step):
        return site.run(**{name: site.inputs[name] + step * direction})[LAST_DECADE].mean(axis=0)

    return np.array([(means(h) - means(-h)) / (2 * h) for h in STEPS])


def assert_close_to_any(analytic, numeric, scale, label):
    """The best step size differs by input: rounding limits small ones, curvature large ones."""
    closest = min(numeric, key=lambda value: abs(value - analytic))
    assert analytic == pytest.approx(closest, rel=1e-3, abs=1e-9 * abs(scale)), label


@pytest.fixture(scope="module")
def output_means(site):
    return site.run()[LAST_DECADE].mean(axis=0)


@pytest.fixture(scope="module")
def parameter_differences(site):
    """Shape (parameter, step, output); one set of model runs covers all outputs."""
    params = site.inputs["params"]
    return np.array([finite_differences(site, "params", row) for row in np.diag(params)])


@pytest.mark.parametrize("output", OUTPUT_NAMES[3:])
def test_parameters(site, output, output_means, parameter_differences):
    column = OUTPUT_NAMES.index(output)
    gradient = site.gradient(output_weights(site, output))["params"] * site.inputs["params"]
    for index, name in enumerate(site.parameter_names):
        numeric = parameter_differences[index, :, column]
        assert_close_to_any(gradient[index], numeric, output_means[column], name)


def assert_gpp_gradient(site, output_means, name, direction):
    column = OUTPUT_NAMES.index("GPP_gCm2d")
    analytic = np.sum(site.gradient(output_weights(site, "GPP_gCm2d"))[name] * direction)
    numeric = finite_differences(site, name, direction)[:, column]
    assert analytic != 0
    assert_close_to_any(analytic, numeric, output_means[column], name)


@pytest.mark.parametrize("column", WEATHER_COLUMNS.values(), ids=WEATHER_COLUMNS.keys())
def test_weather(site, output_means, column):
    direction = np.zeros_like(site.inputs["matrix_weather"])
    direction[:, column] = site.inputs["matrix_weather"][:, column]
    assert_gpp_gradient(site, output_means, "matrix_weather", direction)


@pytest.mark.parametrize("name", ["calendar_ndep", "calendar_thint"])
def test_management(site, output_means, name):
    calendar = site.inputs[name]
    direction = np.zeros_like(calendar)
    used = calendar[:, 0] > 0
    direction[used, 2] = calendar[used, 2]
    assert_gpp_gradient(site, output_means, name, direction)


def test_most_parameters_affect_gpp(site):
    """Guards against derivatives that are silently dropped instead of computed."""
    gradient = site.gradient(output_weights(site, "GPP_gCm2d"))["params"]
    assert np.count_nonzero(gradient) >= 50


def test_torch_backward_returns_the_same_gradient(site):
    weights = output_weights(site, "GPP_gCm2d")
    params = torch.tensor(site.inputs["params"], requires_grad=True)
    others = [torch.tensor(x) for name, x in site.inputs.items() if name != "params"]

    output = ADBASFOR()(params, *others, torch.tensor(site.ndays))
    (output * torch.tensor(weights)).sum().backward()

    expected = site.gradient(weights)["params"]
    np.testing.assert_array_equal(params.grad.numpy(), expected)
