"""Calls of the compiled model (BASFOR_C) and of its Enzyme derivative (dBASFOR_C) through cffi."""

from pathlib import Path

import numpy as np
from cffi import FFI

from .general import NCALENDAR, NMAXDAYS, NOUT, NPARAMS, NWEATHER, VARIANTS, Variant, check_variant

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

_CALENDAR_SHAPE = (NCALENDAR, 3)


def _prepare(
    params, matrix_weather, calendar_fert, calendar_ndep, calendar_prunt, calendar_thint, ndays
) -> dict[str, np.ndarray]:
    """Validate the inputs and return them as float64 arrays in Fortran order, params padded."""
    if not 0 < ndays <= NMAXDAYS:
        raise ValueError(f"ndays must be in 1..{NMAXDAYS}, got {ndays}")
    arrays = {
        "params": np.asarray(params, dtype=np.float64),
        "matrix_weather": np.asarray(matrix_weather, dtype=np.float64),
        "calendar_fert": np.asarray(calendar_fert, dtype=np.float64),
        "calendar_ndep": np.asarray(calendar_ndep, dtype=np.float64),
        "calendar_prunt": np.asarray(calendar_prunt, dtype=np.float64),
        "calendar_thint": np.asarray(calendar_thint, dtype=np.float64),
    }
    if arrays["params"].ndim == 1 and len(arrays["params"]) <= NPARAMS:
        arrays["params"] = np.pad(arrays["params"], (0, NPARAMS - len(arrays["params"])))
    expected = {"params": (NPARAMS,), "matrix_weather": (NMAXDAYS, NWEATHER)}
    expected |= {name: _CALENDAR_SHAPE for name in arrays if name.startswith("calendar_")}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {arrays[name].shape}")
    return {name: np.asfortranarray(array) for name, array in arrays.items()}


def _pointer(array: np.ndarray):
    """Pointer to the memory of a Fortran-ordered array; the transpose is C-contiguous."""
    return ffi.cast("double *", ffi.from_buffer(array.T))


def call_BASFOR_C(
    params,
    matrix_weather,
    calendar_fert,
    calendar_ndep,
    calendar_prunt,
    calendar_thint,
    ndays: int,
    *,
    variant: Variant,
) -> np.ndarray:
    """Run the model variant; returns the output of shape (ndays, NOUT)."""
    library = _LIBRARIES[check_variant(variant)]
    args = _prepare(
        params, matrix_weather, calendar_fert, calendar_ndep, calendar_prunt, calendar_thint, ndays
    )
    y = np.zeros((ndays, NOUT), dtype=np.float64, order="F")
    library.BASFOR_C(*(_pointer(a) for a in args.values()), ndays, NOUT, _pointer(y))
    return y


def call_dBASFOR_C(
    params,
    matrix_weather,
    calendar_fert,
    calendar_ndep,
    calendar_prunt,
    calendar_thint,
    ndays: int,
    y,
    *,
    variant: Variant,
) -> tuple[np.ndarray, ...]:
    """Reverse-mode gradient of sum(y * output) with respect to each input.

    `y` holds the weights (the gradient of the loss with respect to the output), shape (ndays, NOUT).
    Returns the gradients of the six inputs, in their order; the one of `params` is padded to NPARAMS.
    """
    library = _LIBRARIES[check_variant(variant)]
    args = _prepare(
        params, matrix_weather, calendar_fert, calendar_ndep, calendar_prunt, calendar_thint, ndays
    )
    y = np.asfortranarray(y, dtype=np.float64)
    if y.shape != (ndays, NOUT):
        raise ValueError(f"y must have shape {(ndays, NOUT)}, got {y.shape}")
    grads = {name: np.zeros_like(a) for name, a in args.items()}
    # Enzyme's reverse mode takes the output as a scratch array and the output weights as its shadow.
    scratch = np.zeros_like(y)
    pointers = [p for name, a in args.items() for p in (_pointer(a), _pointer(grads[name]))]
    library.dBASFOR_C(*pointers, ndays, NOUT, _pointer(scratch), _pointer(y))
    return tuple(grads.values())
