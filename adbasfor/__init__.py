"""The Fortran forest model BASFOR as a differentiable PyTorch operation."""

import torch
from torch import nn

from .boundary import to_fortran
from .op import OPS
from .schema import VARIANTS, Drivers, Event, Output, Param, Variant, Weather, check_variant

__all__ = [
    "ADBASFOR",
    "VARIANTS",
    "Drivers",
    "Event",
    "Output",
    "Param",
    "Variant",
    "Weather",
]


class ADBASFOR(nn.Module):
    """BASFOR as a module: `model(params, **drivers)` returns the output of shape (ndays, 36).

    - `params`: the 59 parameters in the order of `Param`, any floating dtype.
    - `weather`: (days, 7), columns as in `Weather`; rows after `ndays` are not used.
    - `fertilisation`, `n_deposition`, `pruning`, `thinning`: (events, 3) with 0 to 100 events,
      columns as in `Event`. Integer tensors are fine. BASFOR interpolates `n_deposition`
      between its events, so it needs at least 2, in order of date, spanning the simulated days.
    - `ndays`: the number of days to run, 1 to the number of weather rows; all of them by default.

    The model computes in float64, as BASFOR does. The output has the dtype and device of
    `params`; gradients flow to every tensor input in its own shape, dtype and device, but not to
    `ndays`. Inputs on another device than the CPU are copied to the CPU and back, through
    autograd.

    Wrong shapes, `ndays` out of range and non-finite values (NaN, inf) in any input or in the
    incoming gradient raise a ValueError naming the argument; wrong types a TypeError. The output
    is not checked: NaN output from finite inputs means parameters outside the model's range.
    """

    def __init__(self, variant: Variant = "coniferous"):
        super().__init__()
        self.variant = check_variant(variant)

    def extra_repr(self) -> str:
        return f"variant={self.variant!r}"

    def forward(
        self,
        params: torch.Tensor,
        *,
        weather: torch.Tensor,
        fertilisation: torch.Tensor,
        n_deposition: torch.Tensor,
        pruning: torch.Tensor,
        thinning: torch.Tensor,
        ndays: int | None = None,
    ) -> torch.Tensor:
        drivers = Drivers(
            weather=weather,
            fertilisation=fertilisation,
            n_deposition=n_deposition,
            pruning=pruning,
            thinning=thinning,
        )
        inputs = to_fortran(params, drivers, ndays)
        output = OPS[self.variant](*inputs.tensors, inputs.ndays)
        return output.to(device=params.device, dtype=params.dtype)
