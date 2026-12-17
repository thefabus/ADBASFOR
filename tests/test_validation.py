"""Inputs the model would silently get wrong are rejected with an error naming the argument."""

import math
import re

import numpy as np
import pytest
import torch

from adbasfor import Event, Output, Param, Weather

CALENDARS = ["fertilisation", "n_deposition", "pruning", "thinning"]


def raises(message: str):
    return pytest.raises(ValueError, match=re.escape(message))


EXPECTED_SHAPES = {
    "params": "(59,), one value per adbasfor.Param",
    "weather": "(days, 7), one column per adbasfor.Weather",
    **{name: "(events, 3) with at most 100 events" for name in CALENDARS},
}
WRONG_SHAPES = [("params", (59, 1)), ("weather", (400, 6)), ("weather", (2800,))]
WRONG_SHAPES += [(name, shape) for name in CALENDARS for shape in [(5, 2), (15,)]]


@pytest.mark.parametrize(("name", "shape"), WRONG_SHAPES)
def test_wrong_shape(model, inputs, name, shape):
    inputs[name] = torch.zeros(shape, dtype=torch.float64)
    with raises(f"{name} must have shape {EXPECTED_SHAPES[name]}, got {shape}"):
        model(**inputs)


@pytest.mark.parametrize("count", [53, 60, 100])
def test_wrong_number_of_params(model, inputs, count):
    inputs["params"] = torch.ones(count, dtype=torch.float64)
    with raises(f"params must have shape (59,), one value per adbasfor.Param, got ({count},)"):
        model(**inputs)


@pytest.mark.parametrize("name", CALENDARS)
def test_calendar_with_more_than_100_events(model, inputs, name):
    inputs[name] = torch.full((101, 3), -1.0, dtype=torch.float64)
    with raises(f"{name} must have shape (events, 3) with at most 100 events, got (101, 3)"):
        model(**inputs)


def test_weather_longer_than_the_fortran_matrix(model, inputs):
    inputs["weather"] = inputs["weather"][:1].expand(60001, 7)
    with raises("weather must have at most 60000 rows (NMAXDAYS in BASFOR), got 60001"):
        model(**inputs)


@pytest.mark.parametrize("ndays", [0, -1, 401])
def test_ndays_out_of_range(model, inputs, ndays):
    with raises(f"ndays must be between 1 and the 400 rows of weather, got {ndays}"):
        model(**inputs, ndays=ndays)


def test_ndays_must_be_an_integer(model, inputs):
    with pytest.raises(TypeError, match="ndays must be an integer or None, got float"):
        model(**inputs, ndays=10.0)


def test_params_must_be_floating(model, inputs):
    inputs["params"] = inputs["params"].long()
    with pytest.raises(TypeError, match="params must have a floating dtype"):
        model(**inputs)


def test_arrays_are_not_tensors(model, inputs):
    inputs["weather"] = inputs["weather"].numpy()
    with pytest.raises(TypeError, match="weather must be a torch.Tensor, got ndarray"):
        model(**inputs)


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
def test_non_finite_input(model, inputs, name, value):
    for calendar in ("fertilisation", "pruning"):
        inputs[calendar] = torch.tensor([[1900.0, 100.0, 0.0]])
    position = BAD_POSITIONS[name]
    inputs[name][position] = value
    detail = " (SLA)" if name == "params" else ""
    with raises(f"{name} contains {value} at index {tuple(int(i) for i in position)}{detail}"):
        model(**inputs)


def test_the_first_non_finite_value_is_reported(model, inputs):
    inputs["weather"][200, Weather.GR] = math.nan
    inputs["weather"][100, Weather.VP] = math.inf
    with raises("weather contains inf at index (100, 6)"):
        model(**inputs)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_incoming_gradient(model, inputs, value):
    params = inputs.pop("params").requires_grad_()
    output = model(params, **inputs)
    weights = torch.zeros_like(output)
    weights[17, Output.GPP_gCm2d] = value
    position = (17, int(Output.GPP_gCm2d))
    with raises(f"the incoming gradient of the output contains {value} at index {position}"):
        (output * weights).sum().backward()


def test_output_is_not_checked(model, inputs):
    """Finite parameters outside the model's range may give NaN output; that is the caller's to see."""
    inputs["params"][Param.SLA] = 0.0  # leaf N per area divides by SLA
    output = model(**inputs)
    assert not np.isfinite(output.numpy()).all()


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
def test_n_deposition_must_span_the_run(model, inputs, events, message):
    """Outside its events BASFOR extrapolates N deposition: finite output, but wrong."""
    inputs["n_deposition"] = torch.tensor(events, dtype=torch.float64).reshape(-1, 3)
    with raises(message):
        model(**inputs)
