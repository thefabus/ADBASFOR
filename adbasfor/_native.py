"""Calls of the compiled model (BASFOR_C) and of its Enzyme derivative (dBASFOR_C) through cffi.

Both take the six inputs in the sizes the Fortran code declares, in the order of `_SHAPES`:
params padded to PARAM_SLOTS, weather to NMAXDAYS rows, each calendar to CALENDAR_ROWS rows.
`forward` and `backward` take them in the caller's sizes, pad them and trim the gradients back.
Nothing here checks the values: every front end validates its inputs with `adbasfor.core` first.

Padding only adds what BASFOR reads as nothing: parameter slots after the last parameter, weather
rows after the last day, calendar rows of -1. Nothing the caller passes is cut off.
"""

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from cffi import FFI

from .schema import (
    CALENDAR_ROWS,
    CALENDARS,
    NEVENT,
    NMAXDAYS,
    NO_EVENT,
    NOUT,
    NWEATHER,
    PARAM_SLOTS,
    VARIANTS,
    Variant,
    check_variant,
)

_CDEF = """
void BASFOR_C(double *params, double *matrix_weather,
                double *calendar_fert, double *calendar_ndep,
                double *calendar_prunt, double *calendar_thint,
                int ndays, int nout, double *y);

void dBASFOR_C(double *params, double *dparams,
                double *matrix_weather, double *dmatrix_weather,
                double *calendar_fert, double *dcalendar_fert,
                double *calendar_ndep, double *dcalendar_ndep,
                double *calendar_prunt, double *dcalendar_prunt,
                double *calendar_thint, double *dcalendar_thint,
                int ndays, int nout, double *y, double *dy);
"""

ffi = FFI()
ffi.cdef(_CDEF)
# Both libraries are loaded at import: dlopen is cheap, and a missing one fails at once, not mid-run.
# Each is loaded with its own handle and keeps its own Fortran module state.
_LIBRARIES = {
    variant: ffi.dlopen(str(Path(__file__).parent / "lib" / f"BASFOR_{variant}.so")) for variant in VARIANTS
}
# The Fortran module state is shared by all calls of a library, and cffi releases the GIL during a
# call, so calls from several threads at once would overwrite each other's state. One call at a
# time per library.
_LOCKS = {variant: threading.Lock() for variant in VARIANTS}

# The shapes the Fortran code declares. A wrong shape would make it read or write past the
# arrays, so the calls check them, although `forward` and `backward` already produced these shapes.
_SHAPES = {
    "params": (PARAM_SLOTS,),
    "weather": (NMAXDAYS, NWEATHER),
    **{name: (CALENDAR_ROWS, NEVENT) for name in CALENDARS},
}


def _prepare(arrays, ndays: int) -> dict[str, np.ndarray]:
    """The six inputs as float64 arrays in Fortran order, after checking their Fortran shapes."""
    if not 0 < ndays <= NMAXDAYS:
        raise ValueError(f"ndays must be in 1..{NMAXDAYS}, got {ndays}")
    prepared = {name: np.asfortranarray(a, dtype=np.float64) for name, a in zip(_SHAPES, arrays, strict=True)}
    for name, array in prepared.items():
        if array.shape != _SHAPES[name]:
            raise ValueError(f"{name} must have the Fortran shape {_SHAPES[name]}, got {array.shape}")
    return prepared


def _pointer(array: np.ndarray):
    """Pointer to the memory of a Fortran-ordered array; the transpose is C-contiguous."""
    return ffi.cast("double *", ffi.from_buffer(array.T))


def call_BASFOR_C(*arrays, ndays: int, variant: Variant) -> np.ndarray:
    """Run the model variant on the six inputs; returns the output of shape (ndays, NOUT)."""
    library = _LIBRARIES[check_variant(variant)]
    args = _prepare(arrays, ndays)
    y = np.zeros((ndays, NOUT), dtype=np.float64, order="F")
    with _LOCKS[variant]:
        library.BASFOR_C(*(_pointer(a) for a in args.values()), ndays, NOUT, _pointer(y))
    return y


def call_dBASFOR_C(*arrays, ndays: int, y, variant: Variant) -> tuple[np.ndarray, ...]:
    """Reverse-mode gradient of sum(y * output) with respect to each input.

    `y` holds the weights (the gradient of the loss with respect to the output), shape (ndays, NOUT).
    Returns the gradients of the six inputs, in their order and Fortran shapes.
    """
    library = _LIBRARIES[check_variant(variant)]
    args = _prepare(arrays, ndays)
    y = np.asfortranarray(y, dtype=np.float64)
    if y.shape != (ndays, NOUT):
        raise ValueError(f"y must have shape {(ndays, NOUT)}, got {y.shape}")
    grads = {name: np.zeros_like(a) for name, a in args.items()}
    # Enzyme's reverse mode takes the output as a scratch array and the output weights as its shadow.
    scratch = np.zeros_like(y)
    pointers = [p for name, a in args.items() for p in (_pointer(a), _pointer(grads[name]))]
    with _LOCKS[variant]:
        library.dBASFOR_C(*pointers, ndays, NOUT, _pointer(scratch), _pointer(y))
    return tuple(grads.values())


def _pad(array: np.ndarray, rows: int, fill: float) -> np.ndarray:
    """`array` as float64 in Fortran order, filled with `fill` to `rows` rows."""
    padded = np.full((rows, *array.shape[1:]), fill, dtype=np.float64, order="F")
    padded[: len(array)] = array
    return padded


def _pad_inputs(arrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    params, weather, *calendars = arrays
    return [
        _pad(params, PARAM_SLOTS, 0.0),
        _pad(weather, NMAXDAYS, 0.0),
        *(_pad(calendar, CALENDAR_ROWS, NO_EVENT) for calendar in calendars),
    ]


def forward(variant: Variant, arrays: Sequence[np.ndarray], ndays: int) -> np.ndarray:
    """Run the model on params and the drivers (in the order of DRIVERS) in the caller's sizes;
    returns the float64 output of shape (ndays, NOUT)."""
    return call_BASFOR_C(*_pad_inputs(arrays), ndays=ndays, variant=variant)


def backward(
    variant: Variant, arrays: Sequence[np.ndarray], ndays: int, grad_output: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Gradients of sum(grad_output * output) with respect to the inputs of `forward`, as float64
    arrays in the caller's sizes."""
    grads = call_dBASFOR_C(*_pad_inputs(arrays), ndays=ndays, y=grad_output, variant=variant)
    return tuple(np.ascontiguousarray(grad[: len(array)]) for grad, array in zip(grads, arrays, strict=True))
