"""BASFOR as one PyTorch custom op per variant, on inputs in the Fortran sizes.

The ops are the autograd boundary to the Fortran code; `adbasfor.ADBASFOR` is the interface for
callers and brings their inputs to these sizes (see `adbasfor.boundary`).
"""

from functools import partial

import torch

from .boundary import check_finite
from .call import call_BASFOR_C, call_dBASFOR_C
from .schema import VARIANTS, Variant


def _forward(variant: Variant, tensors: tuple[torch.Tensor, ...], ndays: int) -> torch.Tensor:
    output = call_BASFOR_C(*(t.numpy() for t in tensors), ndays=ndays, variant=variant)
    return torch.from_numpy(output)


def _setup_context(ctx, inputs, output) -> None:
    *tensors, ndays = inputs
    ctx.save_for_backward(*tensors)
    ctx.ndays = ndays


def _backward(variant: Variant, ctx, grad_output: torch.Tensor):
    check_finite("the incoming gradient of the output", grad_output)
    arrays = (t.detach().numpy() for t in ctx.saved_tensors)
    grads = call_dBASFOR_C(*arrays, ndays=ctx.ndays, y=grad_output.detach().cpu().numpy(), variant=variant)
    return (*(torch.from_numpy(g) for g in grads), None)  # no gradient for ndays


def _register(variant: Variant) -> torch.library.CustomOpDef:
    """The op `adbasfor::<variant>`; custom_op reads its schema from the annotations below."""

    def run(
        params: torch.Tensor,
        weather: torch.Tensor,
        fertilisation: torch.Tensor,
        n_deposition: torch.Tensor,
        pruning: torch.Tensor,
        thinning: torch.Tensor,
        ndays: int,
    ) -> torch.Tensor:
        return _forward(variant, (params, weather, fertilisation, n_deposition, pruning, thinning), ndays)

    op = torch.library.custom_op(f"adbasfor::{variant}", run, mutates_args=(), device_types="cpu")
    op.register_autograd(partial(_backward, variant), setup_context=_setup_context)
    return op


# Run BASFOR for `ndays` days on float64 CPU tensors in the Fortran sizes; returns (ndays, NOUT).
OPS: dict[Variant, torch.library.CustomOpDef] = {variant: _register(variant) for variant in VARIANTS}
