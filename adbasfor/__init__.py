"""The Fortran forest model BASFOR and its exact gradient by Enzyme.

`run` and `vjp` work on NumPy arrays and need no framework. With the `torch` extra,
`adbasfor.torch.ADBASFOR` makes BASFOR a differentiable PyTorch module; with the `jax` extra,
`adbasfor.jax.run` a differentiable JAX function.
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
