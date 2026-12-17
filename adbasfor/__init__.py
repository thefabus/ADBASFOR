"""The Fortran forest model BASFOR as a differentiable PyTorch operation."""

from functools import partial

import torch
from torch import nn

from .call import call_BASFOR_C, call_dBASFOR_C
from .general import NOUT, OUTPUT_NAMES, VARIANTS, Variant, check_variant

__all__ = ["ADBASFOR", "NOUT", "OPS", "OUTPUT_NAMES", "VARIANTS", "Variant"]


def _forward(
    variant: Variant,
    params: torch.Tensor,
    matrix_weather: torch.Tensor,
    calendar_fert: torch.Tensor,
    calendar_ndep: torch.Tensor,
    calendar_prunt: torch.Tensor,
    calendar_thint: torch.Tensor,
    ndays: torch.Tensor,
) -> torch.Tensor:
    output = call_BASFOR_C(
        params.cpu().numpy(),
        matrix_weather.cpu().numpy(),
        calendar_fert.cpu().numpy(),
        calendar_ndep.cpu().numpy(),
        calendar_prunt.cpu().numpy(),
        calendar_thint.cpu().numpy(),
        ndays.cpu().item(),
        variant=variant,
    )
    return torch.from_numpy(output).to(params.device)


def _backward(variant: Variant, ctx, grad_output):
    *arrays, ndays = (x.detach().numpy() for x in ctx.saved_tensors)
    grads = list(
        call_dBASFOR_C(*arrays, ndays=int(ndays), y=grad_output.cpu().detach().numpy(), variant=variant)
    )
    grads[0] = grads[0][: arrays[0].size]  # drop the padding of the parameter vector
    return (*(torch.from_numpy(g) for g in grads), None)  # no gradient for ndays


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _register(variant: Variant) -> torch.library.CustomOpDef:
    """The op `adbasfor::<variant>`; custom_op reads its schema from the annotations below."""

    def run(
        params: torch.Tensor,
        matrix_weather: torch.Tensor,
        calendar_fert: torch.Tensor,
        calendar_ndep: torch.Tensor,
        calendar_prunt: torch.Tensor,
        calendar_thint: torch.Tensor,
        ndays: torch.Tensor,
    ) -> torch.Tensor:
        return _forward(
            variant,
            params,
            matrix_weather,
            calendar_fert,
            calendar_ndep,
            calendar_prunt,
            calendar_thint,
            ndays,
        )

    op = torch.library.custom_op(f"adbasfor::{variant}", run, mutates_args=(), device_types="cpu")
    op.register_autograd(partial(_backward, variant), setup_context=_setup_context)
    return op


# One op per variant: run BASFOR for `ndays` days; returns the output of shape (ndays, NOUT).
OPS: dict[Variant, torch.library.CustomOpDef] = {variant: _register(variant) for variant in VARIANTS}


class ADBASFOR(nn.Module):
    """BASFOR as a module: `forward` takes the arguments of the op of the chosen variant.

    Gradients flow to the parameters, weather and the management calendars, but not to `ndays`.
    """

    def __init__(self, variant: Variant = "coniferous"):
        super().__init__()
        self.variant = check_variant(variant)

    def extra_repr(self) -> str:
        return f"variant={self.variant!r}"

    def forward(
        self,
        params: torch.Tensor,
        matrix_weather: torch.Tensor,
        calendar_fert: torch.Tensor,
        calendar_ndep: torch.Tensor,
        calendar_prunt: torch.Tensor,
        calendar_thint: torch.Tensor,
        ndays: torch.Tensor,
    ) -> torch.Tensor:
        return OPS[self.variant](
            params, matrix_weather, calendar_fert, calendar_ndep, calendar_prunt, calendar_thint, ndays
        )
