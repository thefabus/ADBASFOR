"""The Fortran forest model BASFOR and its exact gradient by Enzyme.

`run` and `vjp` work on NumPy arrays and need no framework; `adbasfor.torch.ADBASFOR`, with the
`torch` extra, makes BASFOR a differentiable PyTorch module.
"""

from .core import run, vjp
from .schema import VARIANTS, Drivers, Event, Output, Param, Variant, Weather

__all__ = [
    "VARIANTS",
    "Drivers",
    "Event",
    "Output",
    "Param",
    "Variant",
    "Weather",
    "run",
    "vjp",
]
