"""Inputs the model would silently get wrong are rejected with an error naming the argument, by
every front end."""

import math
import re

import numpy as np
import pytest

import adbasfor
from adbasfor import Event, Output, Param, Weather


def run_numpy(arrays, ndays=None):
    return adbasfor.run(**arrays, variant="coniferous", ndays=ndays)


def run_torch(arrays, ndays=None):
    import torch

    import adbasfor.torch

    tensors = {name: torch.from_numpy(x) for name, x in arrays.items()}
    return adbasfor.torch.run(**tensors, variant="coniferous", ndays=ndays).numpy()


def run_jax(arrays, ndays=None):
    import adbasfor.jax

    return np.asarray(adbasfor.jax.run(**arrays, variant="coniferous", ndays=ndays))


FRONT_ENDS = {"numpy": run_numpy, "torch": run_torch, "jax": run_jax}


@pytest.fixture(params=FRONT_ENDS)
def run(request):
    """`run(arrays, ndays=None)` runs the model on NumPy arrays through each front end in turn."""
    if request.param != "numpy":
        pytest.importorskip(request.param)
    return FRONT_ENDS[request.param]


CALENDARS = ["fertilisation", "n_deposition", "pruning", "thinning"]


def raises(message: str):
    return pytest.raises(ValueError, match=re.escape(message))


EXPECTED_SHAPES = {
    "params": "(59,) or (batch, 59), one value per adbasfor.Param",
    "weather": "(days, 7), one column per adbasfor.Weather",
    **{name: "(events, 3) with at most 100 events" for name in CALENDARS},
}
WRONG_SHAPES = [("params", (59, 1)), ("params", (2, 60)), ("params", (1, 2, 59)), ("params", ())]
WRONG_SHAPES += [("weather", (400, 6)), ("weather", (2800,))]
WRONG_SHAPES += [(name, shape) for name in CALENDARS for shape in [(5, 2), (15,)]]


@pytest.mark.parametrize(("name", "shape"), WRONG_SHAPES)
def test_wrong_shape(run, arrays, name, shape):
    arrays[name] = np.zeros(shape)
    with raises(f"{name} must have shape {EXPECTED_SHAPES[name]}, got {shape}"):
        run(arrays)


@pytest.mark.parametrize("count", [53, 60, 100])
def test_wrong_number_of_params(run, arrays, count):
    arrays["params"] = np.ones(count)
    with raises(f"params must have shape (59,) or (batch, 59), one value per adbasfor.Param, got ({count},)"):
        run(arrays)


@pytest.mark.parametrize("name", ["weather", *CALENDARS])
def test_drivers_cannot_be_batched(run, arrays, param_sets, name):
    arrays["params"] = param_sets
    arrays[name] = np.stack([arrays[name]] * 3)
    shape = arrays[name].shape
    with raises(f"{name} must not have a batch dimension, got {shape}: only params can be batched"):
        run(arrays)


def test_empty_batch(run, arrays):
    """No parameter sets, no runs: an empty output, as for any empty batch in NumPy."""
    arrays["params"] = np.empty((0, len(Param)))
    assert run(arrays, ndays=100).shape == (0, 100, len(Output))


def test_non_finite_value_in_a_batch_of_params(run, arrays, param_sets):
    param_sets[2, Param.LUEMAX] = math.nan
    arrays["params"] = param_sets
    with raises(f"params contains nan at index (2, {int(Param.LUEMAX)}) (LUEMAX)"):
        run(arrays)


@pytest.mark.parametrize("name", CALENDARS)
def test_calendar_with_more_than_100_events(run, arrays, name):
    arrays[name] = np.full((101, 3), -1.0)
    with raises(f"{name} must have shape (events, 3) with at most 100 events, got (101, 3)"):
        run(arrays)


def test_weather_longer_than_the_fortran_matrix(run, arrays):
    arrays["weather"] = np.repeat(arrays["weather"][:1], 60001, axis=0)
    with raises("weather must have at most 60000 rows (NMAXDAYS in BASFOR), got 60001"):
        run(arrays)


@pytest.mark.parametrize("ndays", [0, -1, 401])
def test_ndays_out_of_range(run, arrays, ndays):
    with raises(f"ndays must be between 1 and the 400 rows of weather, got {ndays}"):
        run(arrays, ndays=ndays)


def test_ndays_must_be_an_integer(run, arrays):
    with pytest.raises(TypeError, match="ndays must be an integer or None, got float"):
        run(arrays, ndays=10.0)


def test_params_must_be_floating(run, arrays):
    arrays["params"] = arrays["params"].astype(np.int64)
    with pytest.raises(TypeError, match="params must have a floating dtype"):
        run(arrays)


def test_arrays_are_not_numpy_arrays(arrays):
    arrays["weather"] = arrays["weather"].tolist()
    with pytest.raises(TypeError, match="weather must be a numpy.ndarray, got list"):
        run_numpy(arrays)


# One position per argument; the empty calendars get one event, so that there is a value to spoil.
BAD_POSITIONS = {
    "params": (Param.SLA,),
    "weather": (123, Weather.T),
    "fertilisation": (0, Event.amount),
    "n_deposition": (3, Event.year),
    "pruning": (0, Event.doy),
    "thinning": (6, Event.amount),
}


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("name", BAD_POSITIONS)
def test_non_finite_input(run, arrays, name, value):
    for calendar in ("fertilisation", "pruning"):
        arrays[calendar] = np.array([[1900.0, 100.0, 0.0]])
    position = BAD_POSITIONS[name]
    arrays[name][position] = value
    detail = " (SLA)" if name == "params" else ""
    with raises(f"{name} contains {value} at index {tuple(int(i) for i in position)}{detail}"):
        run(arrays)


def test_the_first_non_finite_value_is_reported(run, arrays):
    arrays["weather"][200, Weather.GR] = math.nan
    arrays["weather"][100, Weather.VP] = math.inf
    with raises("weather contains inf at index (100, 6)"):
        run(arrays)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_grad_output(arrays, value):
    weights = np.zeros((len(arrays["weather"]), len(Output)))
    weights[17, Output.GPP_gCm2d] = value
    position = (17, int(Output.GPP_gCm2d))
    with raises(f"grad_output contains {value} at index {position}"):
        adbasfor.vjp(grad_output=weights, **arrays, variant="coniferous")


def test_grad_output_must_have_the_shape_of_the_output(arrays):
    with raises("grad_output must have shape (100, 36), the shape of the output, got (400, 36)"):
        adbasfor.vjp(grad_output=np.ones((400, 36)), **arrays, variant="coniferous", ndays=100)


def test_grad_output_must_have_the_batch_of_the_output(arrays, param_sets):
    arrays["params"] = param_sets
    with raises("grad_output must have shape (3, 100, 36), the shape of the output, got (100, 36)"):
        adbasfor.vjp(grad_output=np.ones((100, 36)), **arrays, variant="coniferous", ndays=100)


def test_output_is_not_checked(run, arrays):
    """Finite parameters outside the model's range may give NaN output; that is the caller's to see."""
    arrays["params"][Param.SLA] = 0.0  # leaf N per area divides by SLA
    assert not np.isfinite(run(arrays)).all()


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([], "n_deposition needs at least 2 events to interpolate between, got 0"),
        ([[1700, 200, 1e-7]], "n_deposition needs at least 2 events to interpolate between, got 1"),
        ([[1950, 200, 1e-7], [1700, 200, 1e-7]], "n_deposition events must be in increasing order"),
        ([[1901, 1, 1e-7], [2100, 200, 1e-7]], "n_deposition events must span the simulated days"),
        ([[1700, 1, 1e-7], [1900, 100, 1e-7]], "n_deposition events must span the simulated days"),
    ],
)
def test_n_deposition_must_span_the_run(run, arrays, events, message):
    """Outside its events BASFOR extrapolates N deposition: finite output, but wrong."""
    arrays["n_deposition"] = np.array(events, dtype=np.float64).reshape(-1, 3)
    with raises(message):
        run(arrays)
