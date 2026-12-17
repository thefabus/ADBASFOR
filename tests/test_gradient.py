"""Gradients from Enzyme against central finite differences of the same library, per variant."""

from functools import cache

import numpy as np
import pytest
import torch
from conftest import site_run

from adbasfor import ADBASFOR
from adbasfor.general import NOUT, OUTPUT_NAMES

STEPS = (1e-4, 1e-5, 1e-6)
LAST_DECADE = 3650  # days
MIN_LAI = 1e-6
# Number of parameters with a nonzero gradient of GPP. FTCCLMIN has no effect at all on DECIDUOUS-1.
NONZERO_GPP_GRADIENTS = {"coniferous": 50, "deciduous": 49}
WEATHER_COLUMNS = {"radiation": 2, "temperature": 3, "rain": 4, "wind": 5, "vapour_pressure": 6}


@cache
def days_with_leaves(name: str) -> np.ndarray:
    """Rows of the last ten years on which the stand has leaves; the outputs are averaged over these.

    A deciduous stand keeps a leaf area of about 1e-14 in winter. NSTATUS then divides differences
    that cancel to rounding error, so LAIcrit and dCLsenNdef are noise, which finite differences
    amplify into derivatives that change sign with the step size.
    """
    site = site_run(name)
    rows = np.arange(site.ndays - LAST_DECADE, site.ndays)
    return rows[site.run()[rows, OUTPUT_NAMES.index("LAI")] >= MIN_LAI]


def output_weights(site, output):
    """Weights that select the mean of one output over the days with leaves."""
    rows = days_with_leaves(site.name)
    weights = np.zeros((site.ndays, NOUT))
    weights[rows, OUTPUT_NAMES.index(output)] = 1 / len(rows)
    return weights


def finite_differences(site, name, direction):
    """Derivative of every output mean along `direction`, one row per step size."""
    rows = days_with_leaves(site.name)

    def means(step):
        return site.run(**{name: site.inputs[name] + step * direction})[rows].mean(axis=0)

    return np.array([(means(h) - means(-h)) / (2 * h) for h in STEPS])


def assert_close_to_any(analytic, numeric, scale, label):
    """The best step size differs by input: rounding limits small ones, curvature large ones."""
    closest = min(numeric, key=lambda value: abs(value - analytic))
    assert analytic == pytest.approx(closest, rel=1e-3, abs=1e-9 * abs(scale)), label


@pytest.fixture(scope="module")
def output_means(site):
    return site.run()[days_with_leaves(site.name)].mean(axis=0)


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
    assert np.count_nonzero(gradient) >= NONZERO_GPP_GRADIENTS[site.variant]


def test_torch_backward_returns_the_same_gradient(site):
    weights = output_weights(site, "GPP_gCm2d")
    params = torch.tensor(site.inputs["params"], requires_grad=True)
    others = [torch.tensor(x) for name, x in site.inputs.items() if name != "params"]

    output = ADBASFOR(site.variant)(params, *others, torch.tensor(site.ndays))
    (output * torch.tensor(weights)).sum().backward()

    expected = site.gradient(weights)["params"]
    np.testing.assert_array_equal(params.grad.numpy(), expected)
