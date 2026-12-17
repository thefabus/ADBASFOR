"""The one place where the caller's inputs are checked and brought to the sizes BASFOR declares.

BASFOR's `max`, `min` and comparisons can turn a NaN input into finite, wrong output, so
non-finite values are rejected here rather than detected afterwards. Everything after the checks
is a differentiable torch operation (cast to float64, move to the CPU, pad), so autograd returns
each gradient in the shape, dtype and device of its input.

Padding only adds what BASFOR reads as nothing: parameter slots after the last parameter, weather
rows after the last day, calendar rows of -1. Nothing the caller passes is cut off.
"""

from dataclasses import dataclass
from operator import index

import torch
import torch.nn.functional as F

from .schema import (
    CALENDAR_ROWS,
    CALENDARS,
    DRIVERS,
    NEVENT,
    NMAXDAYS,
    NO_EVENT,
    NPARAMS,
    NWEATHER,
    PARAM_SLOTS,
    Drivers,
    Event,
    Param,
    Weather,
)


@dataclass(frozen=True)
class FortranInputs:
    """The six inputs as float64 CPU tensors in the sizes of the Fortran code, and the days to run."""

    tensors: tuple[torch.Tensor, ...]  # params, then the drivers in the order of DRIVERS
    ndays: int


def check_finite(name: str, tensor: torch.Tensor) -> None:
    """ValueError naming `name` and the first non-finite entry of `tensor`, if there is one."""
    bad = ~torch.isfinite(tensor)
    if not bad.any():
        return
    position = tuple(int(i) for i in bad.nonzero()[0])
    detail = f" ({Param(position[0]).name})" if name == "params" else ""
    raise ValueError(f"{name} contains {tensor[position].item()} at index {position}{detail}")


def _check_dtype(name: str, tensor, floating: bool) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if floating and not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype (the output takes its dtype), got {tensor.dtype}")
    if tensor.is_complex() or tensor.dtype == torch.bool:
        raise TypeError(f"{name} must have a real dtype, got {tensor.dtype}")


def _check_shapes(params: torch.Tensor, drivers: Drivers) -> None:
    if params.shape != (NPARAMS,):
        raise ValueError(
            f"params must have shape ({NPARAMS},), one value per adbasfor.Param, got {tuple(params.shape)}"
        )
    weather = drivers["weather"]
    if weather.ndim != 2 or weather.shape[1] != NWEATHER:
        raise ValueError(
            f"weather must have shape (days, {NWEATHER}), one column per adbasfor.Weather, "
            f"got {tuple(weather.shape)}"
        )
    if len(weather) > NMAXDAYS:
        raise ValueError(
            f"weather must have at most {NMAXDAYS} rows (NMAXDAYS in BASFOR), got {len(weather)}"
        )
    for name in CALENDARS:
        calendar = drivers[name]
        if calendar.ndim != 2 or calendar.shape[1] != NEVENT or len(calendar) > CALENDAR_ROWS:
            raise ValueError(
                f"{name} must have shape (events, {NEVENT}) with at most {CALENDAR_ROWS} events, "
                f"got {tuple(calendar.shape)}"
            )


def _check_ndays(ndays, rows: int) -> int:
    if ndays is None:
        return rows
    try:
        ndays = index(ndays)
    except TypeError:
        raise TypeError(f"ndays must be an integer or None, got {type(ndays).__name__}") from None
    if not 1 <= ndays <= rows:
        raise ValueError(f"ndays must be between 1 and the {rows} rows of weather, got {ndays}")
    return ndays


def _decimal_year(year: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
    """Time as BASFOR's N_dep computes it."""
    return year + (doy - 0.5) / 366


def _check_n_deposition(drivers: Drivers, ndays: int) -> None:
    """BASFOR interpolates N deposition linearly between events and extrapolates outside them
    without warning, so the events must be in order and span the simulated days."""
    events = drivers["n_deposition"].detach().double()
    weather = drivers["weather"].detach().double()
    if len(events) < 2:
        raise ValueError(f"n_deposition needs at least 2 events to interpolate between, got {len(events)}")
    times = _decimal_year(events[:, Event.year], events[:, Event.doy])
    if not (times[1:] > times[:-1]).all():
        raise ValueError("n_deposition events must be in increasing order of date")
    days = weather[[0, ndays - 1]]
    first, last = _decimal_year(days[:, Weather.year], days[:, Weather.doy]).tolist()
    if times[0] > first or times[-1] < last:
        raise ValueError(
            f"n_deposition events must span the simulated days ({first:.2f} to {last:.2f}), "
            f"got {times[0].item():.2f} to {times[-1].item():.2f}"
        )


def _fortran(tensor: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
    """`tensor` as float64 on the CPU, padded with `fill` to `rows` rows."""
    tensor = tensor.to(device="cpu", dtype=torch.float64)
    padding = (0, 0) * (tensor.ndim - 1) + (0, rows - len(tensor))
    return F.pad(tensor, padding, value=fill)


def to_fortran(params: torch.Tensor, drivers: Drivers, ndays: int | None) -> FortranInputs:
    """Check the inputs of a run and bring them to BASFOR's sizes; ValueError or TypeError naming the
    first bad argument."""
    _check_dtype("params", params, floating=True)
    for name in DRIVERS:
        _check_dtype(name, drivers[name], floating=False)
    _check_shapes(params, drivers)
    ndays = _check_ndays(ndays, len(drivers["weather"]))
    for name, tensor in {"params": params, **drivers}.items():
        check_finite(name, tensor.detach())
    _check_n_deposition(drivers, ndays)
    padded = (
        _fortran(params, PARAM_SLOTS, 0.0),
        _fortran(drivers["weather"], NMAXDAYS, 0.0),
        *(_fortran(drivers[name], CALENDAR_ROWS, NO_EVENT) for name in CALENDARS),
    )
    return FortranInputs(padded, ndays)
