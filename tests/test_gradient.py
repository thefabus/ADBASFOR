"""Gradients from Enzyme against central finite differences of the same library, per variant."""

from functools import cache

import numpy as np
import pytest
from conftest import site_run

from adbasfor import Event, Output, Param, Weather
from adbasfor._native import call_dBASFOR_C
from adbasfor.schema import CALENDAR_ROWS, CALENDARS, NMAXDAYS, NOUT, PARAM_SLOTS

STEPS = (1e-4, 1e-5, 1e-6)
LAST_DECADE = 3650  # days
MIN_LAI = 1e-6
# Number of parameters with a nonzero gradient of GPP. FTCCLMIN has no effect at all on DECIDUOUS-1.
NONZERO_GPP_GRADIENTS = {"coniferous": 50, "deciduous": 49}
WEATHER_COLUMNS = [Weather.GR, Weather.T, Weather.RAIN, Weather.WN, Weather.VP]


@cache
def days_with_leaves(name: str) -> np.ndarray:
    """Rows of the last ten years on which the stand has leaves; the outputs are averaged over these.

    A deciduous stand keeps a leaf area of about 1e-14 in winter. NSTATUS then divides differences
    that cancel to rounding error, so LAIcrit and dCLsenNdef are noise, which finite differences
    amplify into derivatives that change sign with the step size.
    """
    site = site_run(name)
    rows = np.arange(site.ndays - LAST_DECADE, site.ndays)
    return rows[site.run()[rows, Output.LAI] >= MIN_LAI]


def output_weights(site, output):
    """Weights that select the mean of one output over the days with leaves."""
    rows = days_with_leaves(site.name)
    weights = np.zeros((site.ndays, NOUT))
    weights[rows, output] = 1 / len(rows)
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


@pytest.mark.parametrize("output", list(Output)[3:], ids=lambda output: output.name)
def test_parameters(site, output, output_means, parameter_differences):
    gradient = site.gradient(output_weights(site, output))["params"] * site.inputs["params"]
    for param in Param:
        numeric = parameter_differences[param, :, output]
        assert_close_to_any(gradient[param], numeric, output_means[output], param.name)


def assert_gpp_gradient(site, output_means, name, direction):
    gpp = Output.GPP_gCm2d
    analytic = np.sum(site.gradient(output_weights(site, gpp))[name] * direction)
    numeric = finite_differences(site, name, direction)[:, gpp]
    assert analytic != 0
    assert_close_to_any(analytic, numeric, output_means[gpp], name)


@pytest.mark.parametrize("column", WEATHER_COLUMNS, ids=lambda column: column.name)
def test_weather(site, output_means, column):
    direction = np.zeros_like(site.inputs["weather"])
    direction[:, column] = site.inputs["weather"][:, column]
    assert_gpp_gradient(site, output_means, "weather", direction)


@pytest.mark.parametrize("name", ["n_deposition", "thinning"])
def test_management(site, output_means, name):
    calendar = site.inputs[name]
    direction = np.zeros_like(calendar)
    direction[:, Event.amount] = calendar[:, Event.amount]
    assert_gpp_gradient(site, output_means, name, direction)


def test_most_parameters_affect_gpp(site):
    """Guards against derivatives that are silently dropped instead of computed."""
    gradient = site.gradient(output_weights(site, Output.GPP_gCm2d))["params"]
    assert np.count_nonzero(gradient) >= NONZERO_GPP_GRADIENTS[site.variant]


def test_vjp_returns_the_gradient_of_the_library(site):
    """`adbasfor.vjp` pads and trims around dBASFOR_C without changing its gradient."""
    weights = output_weights(site, Output.GPP_gCm2d)
    # Rows and fill of each input in the sizes of the Fortran code; unused calendar rows are -1.
    fortran = {"params": (PARAM_SLOTS, 0), "weather": (NMAXDAYS, 0)}
    fortran.update(dict.fromkeys(CALENDARS, (CALENDAR_ROWS, -1)))
    padded = []
    for name, x in site.inputs.items():
        rows, fill = fortran[name]
        padded.append(np.pad(x, [(0, rows - len(x))] + [(0, 0)] * (x.ndim - 1), constant_values=fill))
    expected = call_dBASFOR_C(*padded, ndays=site.ndays, y=weights, variant=site.variant)[0][: len(Param)]
    np.testing.assert_array_equal(site.gradient(weights)["params"], expected)
