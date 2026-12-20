"""BASFOR on NumPy arrays: the input checks every front end shares, and the model run and its
vector-Jacobian product for callers without an autodiff framework (SciPy optimisers, for example).

BASFOR's `max`, `min` and comparisons can turn a NaN input into finite, wrong output, so
non-finite values are rejected here rather than detected afterwards. The checks take the sizes and
values of the inputs only, so the PyTorch and JAX front ends run them on their own arrays: shapes
and `ndays` as soon as they are known, values on the concrete arrays.

`params` may hold a batch of parameter sets, shape (batch, NPARAMS), which share the drivers; the
model runs once per set, one after the other, as calls into the Fortran code are serial.
"""

from collections.abc import Mapping
from operator import index

import numpy as np

from . import _native
from .schema import (
    CALENDAR_ROWS,
    CALENDARS,
    DRIVERS,
    NEVENT,
    NMAXDAYS,
    NOUT,
    NPARAMS,
    NWEATHER,
    Event,
    Param,
    Variant,
    Weather,
    check_variant,
)

INPUTS: tuple[str, ...] = ("params", *DRIVERS)  # the order in which _native takes the inputs


def check_finite(name: str, array: np.ndarray) -> None:
    """ValueError naming `name` and the first non-finite entry of `array`, if there is one."""
    bad = ~np.isfinite(array)
    if not bad.any():
        return
    position = tuple(int(i) for i in np.argwhere(bad)[0])
    detail = f" ({Param(position[-1]).name})" if name == "params" else ""
    raise ValueError(f"{name} contains {array[position].item()} at index {position}{detail}")


def check_params_shape(shape: tuple[int, ...]) -> None:
    """ValueError unless params has shape (NPARAMS,) or (batch, NPARAMS)."""
    if len(shape) not in (1, 2) or shape[-1] != NPARAMS:
        raise ValueError(
            f"params must have shape ({NPARAMS},) or (batch, {NPARAMS}), one value per adbasfor.Param, "
            f"got {shape}"
        )


def check_shapes(shapes: Mapping[str, tuple[int, ...]]) -> None:
    """ValueError naming the first input, of params and the drivers, whose shape BASFOR cannot take.
    Params may have a batch dimension, the drivers not."""
    check_params_shape(shapes["params"])
    for name in DRIVERS:
        if len(shapes[name]) == 3:
            raise ValueError(
                f"{name} must not have a batch dimension, got {shapes[name]}: "
                "only params can be batched, the parameter sets share the drivers"
            )
    weather = shapes["weather"]
    if len(weather) != 2 or weather[1] != NWEATHER:
        raise ValueError(
            f"weather must have shape (days, {NWEATHER}), one column per adbasfor.Weather, got {weather}"
        )
    if weather[0] > NMAXDAYS:
        raise ValueError(f"weather must have at most {NMAXDAYS} rows (NMAXDAYS in BASFOR), got {weather[0]}")
    for name in CALENDARS:
        shape = shapes[name]
        if len(shape) != 2 or shape[1] != NEVENT or shape[0] > CALENDAR_ROWS:
            raise ValueError(
                f"{name} must have shape (events, {NEVENT}) with at most {CALENDAR_ROWS} events, got {shape}"
            )


def check_ndays(ndays, rows: int) -> int:
    """The number of days to run: `ndays`, or all `rows` of weather if it is None."""
    if ndays is None:
        return rows
    try:
        ndays = index(ndays)
    except TypeError:
        raise TypeError(f"ndays must be an integer or None, got {type(ndays).__name__}") from None
    if not 1 <= ndays <= rows:
        raise ValueError(f"ndays must be between 1 and the {rows} rows of weather, got {ndays}")
    return ndays


def _decimal_year(year: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Time as BASFOR's N_dep computes it."""
    return year + (doy - 0.5) / 366


def _check_n_deposition(n_deposition: np.ndarray, weather: np.ndarray, ndays: int) -> None:
    """BASFOR interpolates N deposition linearly between events and extrapolates outside them
    without warning, so the events must be in order and span the simulated days."""
    events = np.asarray(n_deposition, dtype=np.float64)
    if len(events) < 2:
        raise ValueError(f"n_deposition needs at least 2 events to interpolate between, got {len(events)}")
    times = _decimal_year(events[:, Event.year], events[:, Event.doy])
    if not (times[1:] > times[:-1]).all():
        raise ValueError("n_deposition events must be in increasing order of date")
    days = np.asarray(weather[[0, ndays - 1]], dtype=np.float64)
    first, last = _decimal_year(days[:, Weather.year], days[:, Weather.doy]).tolist()
    if times[0] > first or times[-1] < last:
        raise ValueError(
            f"n_deposition events must span the simulated days ({first:.2f} to {last:.2f}), "
            f"got {times[0]:.2f} to {times[-1]:.2f}"
        )


def check_values(arrays: Mapping[str, np.ndarray], ndays: int) -> None:
    """ValueError naming the first input, of params and the drivers, with a value BASFOR would get
    wrong; the shapes must have been checked. The inputs may have leading batch dimensions that
    broadcast, as in the callbacks of the JAX front end under `jax.vmap`."""
    for name in INPUTS:
        check_finite(name, arrays[name])
    n_deposition, weather = arrays["n_deposition"], arrays["weather"]
    batch = np.broadcast_shapes(n_deposition.shape[:-2], weather.shape[:-2])
    n_deposition = np.broadcast_to(n_deposition, (*batch, *n_deposition.shape[-2:]))
    weather = np.broadcast_to(weather, (*batch, *weather.shape[-2:]))
    for element in np.ndindex(batch):
        _check_n_deposition(n_deposition[element], weather[element], ndays)


def check_inputs(arrays: Mapping[str, np.ndarray], ndays: int | None) -> int:
    """Check the shapes, `ndays` and the values of params and the drivers; returns the days to run."""
    check_shapes({name: tuple(arrays[name].shape) for name in INPUTS})
    ndays = check_ndays(ndays, len(arrays["weather"]))
    check_values(arrays, ndays)
    return ndays


def check_dtype(name: str, dtype, *, floating: bool, real: bool) -> None:
    """TypeError unless the input `name` has a real dtype, and a floating one if it is params, whose
    dtype the output takes. Each front end says whether its `dtype` is floating and real."""
    if name == "params" and not floating:
        raise TypeError(f"params must have a floating dtype (the output takes its dtype), got {dtype}")
    if not real:
        raise TypeError(f"{name} must have a real dtype, got {dtype}")


def _check_type(name: str, array) -> None:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(array).__name__}")
    floating = np.issubdtype(array.dtype, np.floating)
    check_dtype(name, array.dtype, floating=floating, real=floating or np.issubdtype(array.dtype, np.integer))


def _checked(inputs: tuple[np.ndarray, ...], ndays: int | None) -> tuple[list[np.ndarray], int]:
    """The inputs, in the order of INPUTS, after all checks, and the days to run."""
    arrays = dict(zip(INPUTS, inputs, strict=True))
    for name in INPUTS:
        _check_type(name, arrays[name])
    ndays = check_inputs(arrays, ndays)
    return [arrays[name] for name in INPUTS], ndays


def run(
    params: np.ndarray,
    *,
    variant: Variant,
    weather: np.ndarray,
    fertilisation: np.ndarray,
    n_deposition: np.ndarray,
    pruning: np.ndarray,
    thinning: np.ndarray,
    ndays: int | None = None,
) -> np.ndarray:
    """Run BASFOR; returns the output of shape (ndays, 36), columns as in `Output`, or
    (batch, ndays, 36) for a batch of parameter sets.

    - `params`: the 59 parameters in the order of `Param`, any floating dtype; or a batch of
      parameter sets, (batch, 59), which share the drivers and run one after the other.
    - `variant`: "coniferous" or "deciduous", one of `VARIANTS`.
    - `weather`: (days, 7), columns as in `Weather`; rows after `ndays` are not used.
    - `fertilisation`, `n_deposition`, `pruning`, `thinning`: (events, 3) with 0 to 100 events,
      columns as in `Event`; integer arrays are fine. BASFOR interpolates `n_deposition` between
      its events, so it needs at least 2, in order of date, spanning the simulated days.
    - `ndays`: the number of days to run, 1 to the number of weather rows; all of them by default.

    The model computes in float64, as BASFOR does; the output has the dtype of `params`. Wrong
    shapes, `ndays` out of range and non-finite values (NaN, inf) raise a ValueError naming the
    argument; arguments that are not NumPy arrays of a real dtype a TypeError. The output is not
    checked: NaN output from finite inputs means parameters outside the model's range.
    """
    variant = check_variant(variant)
    arrays, ndays = _checked((params, weather, fertilisation, n_deposition, pruning, thinning), ndays)
    return _native.forward(variant, arrays, ndays).astype(params.dtype, copy=False)


def vjp(
    params: np.ndarray,
    grad_output: np.ndarray,
    *,
    variant: Variant,
    weather: np.ndarray,
    fertilisation: np.ndarray,
    n_deposition: np.ndarray,
    pruning: np.ndarray,
    thinning: np.ndarray,
    ndays: int | None = None,
) -> dict[str, np.ndarray | None]:
    """The gradient of `sum(grad_output * run(params, ...))` with respect to every input: the
    vector-Jacobian product of `run`, from BASFOR's derivative by Enzyme.

    `grad_output` has the shape of the output, (ndays, 36) or (batch, ndays, 36); for the gradient
    of one scalar of the output, it holds the derivative of that scalar with respect to each output.
    The other arguments are those of `run`, checked in the same way; a non-finite `grad_output`
    raises a ValueError too.

    Returns a dict from the names of the inputs (`params`, then the drivers) to their gradients, each
    in the shape and dtype of its input, or None for an input of an integer dtype. There is no
    gradient for `ndays`. For a batch of parameter sets, the gradient of params has one row per set
    and those of the drivers, which all sets share, are summed over the batch.
    """
    variant = check_variant(variant)
    arrays, ndays = _checked((params, weather, fertilisation, n_deposition, pruning, thinning), ndays)
    _check_type("grad_output", grad_output)
    shape = (*arrays[0].shape[:-1], ndays, NOUT)
    if grad_output.shape != shape:
        raise ValueError(
            f"grad_output must have shape {shape}, the shape of the output, got {grad_output.shape}"
        )
    check_finite("grad_output", grad_output)
    grads = _native.backward(variant, arrays, ndays, grad_output, reduce=True)
    return {
        name: grad.astype(array.dtype, copy=False) if np.issubdtype(array.dtype, np.floating) else None
        for name, array, grad in zip(INPUTS, arrays, grads, strict=True)
    }
