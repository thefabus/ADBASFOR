"""The Fortran forest model BASFOR as a differentiable PyTorch operation."""

import torch
from torch import nn

from .call import call_BASFOR_C, call_dBASFOR_C
from .general import NOUT, OUTPUT_NAMES

__all__ = ["ADBASFOR", "NOUT", "OUTPUT_NAMES", "adbasfor_op"]


@torch.library.custom_op("adbasfor::adbasfor", mutates_args=[], device_types="cpu")
def adbasfor_op(
    params: torch.Tensor,
    matrix_weather: torch.Tensor,
    calendar_fert: torch.Tensor,
    calendar_ndep: torch.Tensor,
    calendar_prunt: torch.Tensor,
    calendar_thint: torch.Tensor,
    ndays: torch.Tensor,
) -> torch.Tensor:
    """Run BASFOR (coniferous) for `ndays` days; returns the output of shape (ndays, NOUT)."""
    output = call_BASFOR_C(
        params.cpu().numpy(),
        matrix_weather.cpu().numpy(),
        calendar_fert.cpu().numpy(),
        calendar_ndep.cpu().numpy(),
        calendar_prunt.cpu().numpy(),
        calendar_thint.cpu().numpy(),
        ndays.cpu().item(),
    )
    return torch.from_numpy(output).to(params.device)


def _backward(ctx, grad_output):
    *arrays, ndays = (x.detach().numpy() for x in ctx.saved_tensors)
    grads = list(call_dBASFOR_C(*arrays, ndays=int(ndays), y=grad_output.cpu().detach().numpy()))
    grads[0] = grads[0][: arrays[0].size]  # drop the padding of the parameter vector
    return (*(torch.from_numpy(g) for g in grads), None)  # no gradient for ndays


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


adbasfor_op.register_autograd(_backward, setup_context=_setup_context)


class ADBASFOR(nn.Module):
    """BASFOR as a module: `forward` takes the arguments of `adbasfor_op`.

    Gradients flow to the parameters, weather and the management calendars, but not to `ndays`.
    """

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
        return adbasfor_op(
            params, matrix_weather, calendar_fert, calendar_ndep, calendar_prunt, calendar_thint, ndays
        )
