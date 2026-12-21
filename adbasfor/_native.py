"""Calls of the compiled model (BASFOR_C) and of its Enzyme derivative (dBASFOR_C) through cffi.

Both take the six inputs in the sizes the Fortran code declares, in the order of `_SHAPES`:
params padded to PARAM_SLOTS, weather to NMAXDAYS rows, each calendar to CALENDAR_ROWS rows.
`forward` and `backward` take them in the caller's sizes, pad them and trim the gradients back;
inputs with leading batch dimensions run once per batch element, one after the other.
Nothing here checks the values: every front end validates its inputs with `adbasfor.core` first.

Padding only adds what BASFOR reads as nothing: parameter slots after the last parameter, weather
rows after the last day, calendar rows of -1. Nothing the caller passes is cut off.
"""

import sys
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
_SUFFIX = ".dll" if sys.platform == "win32" else ".so"
_LIBRARIES = {
    variant: ffi.dlopen(str(Path(__file__).parent / "lib" / f"BASFOR_{variant}{_SUFFIX}"))
    for variant in VARIANTS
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


# Per input, in the order of `_SHAPES`: the dimensions of one model run and the padding that BASFOR
# reads as nothing. Any dimensions before these are batch dimensions.
_INPUT_NDIMS = (1, 2, 2, 2, 2, 2)
_PADDING = ((PARAM_SLOTS, 0.0), (NMAXDAYS, 0.0), *((CALENDAR_ROWS, NO_EVENT),) * len(CALENDARS))


def _split(array: np.ndarray, ndim: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The batch dimensions of `array` and those of one model run."""
    return array.shape[: array.ndim - ndim], array.shape[array.ndim - ndim :]


def _batch_shape(arrays: Sequence[np.ndarray], ndims: Sequence[int]) -> tuple[int, ...]:
    return np.broadcast_shapes(*(_split(a, ndim)[0] for a, ndim in zip(arrays, ndims, strict=True)))


def _run_inputs(arrays: Sequence[np.ndarray], batch: tuple[int, ...]):
    """A function from an index of `batch` to the six inputs of that run, padded to the Fortran
    sizes. Batch dimensions broadcast; an input that is the same for every run is padded once."""
    shared, batched = [], []
    for array, ndim, (rows, fill) in zip(arrays, _INPUT_NDIMS, _PADDING, strict=True):
        lead, run = _split(array, ndim)
        same = all(size == 1 for size in lead)
        shared.append(_pad(array.reshape(run), rows, fill) if same else None)
        batched.append(None if same else np.broadcast_to(array, (*batch, *run)))

    def inputs(index: tuple[int, ...]) -> list[np.ndarray]:
        return [
            padded if padded is not None else _pad(array[index], rows, fill)
            for padded, array, (rows, fill) in zip(shared, batched, _PADDING, strict=True)
        ]

    return inputs


def forward(variant: Variant, arrays: Sequence[np.ndarray], ndays: int) -> np.ndarray:
    """Run the model on params and the drivers (in the order of DRIVERS) in the caller's sizes;
    returns the float64 output of shape (*batch, ndays, NOUT).

    Each input may have batch dimensions before those of one run; they broadcast against each
    other to `batch`, and the model runs once per batch element, one after the other.
    """
    batch = _batch_shape(arrays, _INPUT_NDIMS)
    output = np.empty((*batch, ndays, NOUT))
    inputs = _run_inputs(arrays, batch)
    for index in np.ndindex(batch):
        output[index] = call_BASFOR_C(*inputs(index), ndays=ndays, variant=variant)
    return output


def backward(
    variant: Variant, arrays: Sequence[np.ndarray], ndays: int, grad_output: np.ndarray, *, reduce: bool
) -> tuple[np.ndarray, ...]:
    """Gradients of sum(grad_output * output) with respect to the inputs of `forward`, as float64
    arrays; `grad_output` has shape (*batch, ndays, NOUT), its batch dimensions broadcast too.

    With `reduce`, each gradient has the shape of its input, summed over the batch dimensions the
    input was broadcast along: the gradient of an input shared by all runs is the sum over the
    runs. Without, each has the batch dimensions of all inputs, one gradient per run.
    """
    batch = _batch_shape([*arrays, grad_output], (*_INPUT_NDIMS, 2))
    shapes = [_split(a, ndim) for a, ndim in zip(arrays, _INPUT_NDIMS, strict=True)]
    grads = [np.zeros(lead + run if reduce else batch + run) for lead, run in shapes]
    grad_output = np.broadcast_to(grad_output, (*batch, ndays, NOUT))
    inputs = _run_inputs(arrays, batch)
    for index in np.ndindex(batch):
        run_grads = call_dBASFOR_C(*inputs(index), ndays=ndays, y=grad_output[index], variant=variant)
        for grad, run_grad, (lead, run) in zip(grads, run_grads, shapes, strict=True):
            # The index of this run in the gradient; dimensions of size 1 were broadcast.
            target = index[len(index) - len(lead) :] if reduce else index
            target = tuple(0 if size == 1 else i for i, size in zip(target, grad.shape, strict=False))
            grad[target] += run_grad[: run[0]]
    return tuple(grads)
