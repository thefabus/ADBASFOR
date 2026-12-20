"""BASFOR as a differentiable PyTorch module, `ADBASFOR`; needs the `torch` extra.

Each variant is one PyTorch custom op on checked float64 CPU tensors, the autograd boundary to the
Fortran code; its backward calls BASFOR's Enzyme derivative. `ADBASFOR` checks the caller's inputs
with `adbasfor.core` and casts them to the op, so that autograd returns each gradient in the dtype
and device of its input.
"""

from functools import partial

# Absolute imports resolve to PyTorch itself, not to this module of the same name.
try:
    import torch
    from torch import nn
except ImportError as error:
    raise ImportError(
        'adbasfor.torch needs PyTorch, the torch extra of adbasfor: pip install "adbasfor[torch]"'
    ) from error

from adbasfor import _native
from adbasfor.core import INPUTS, check_dtype, check_finite, check_inputs
from adbasfor.schema import VARIANTS, Variant, check_variant

__all__ = ["ADBASFOR"]


def _forward(variant: Variant, tensors: tuple[torch.Tensor, ...], ndays: int) -> torch.Tensor:
    return torch.from_numpy(_native.forward(variant, [t.numpy() for t in tensors], ndays))


def _setup_context(ctx, inputs, output) -> None:
    *tensors, ndays = inputs
    ctx.save_for_backward(*tensors)
    ctx.ndays = ndays


def _backward(variant: Variant, ctx, grad_output: torch.Tensor):
    grad_output = grad_output.detach().cpu().numpy()
    check_finite("the incoming gradient of the output", grad_output)
    arrays = [t.detach().numpy() for t in ctx.saved_tensors]
    grads = _native.backward(variant, arrays, ctx.ndays, grad_output, reduce=True)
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


# Run BASFOR for `ndays` days on float64 CPU tensors of checked inputs; returns (ndays, NOUT), or
# (batch, ndays, NOUT) for params of shape (batch, NPARAMS).
OPS: dict[Variant, torch.library.CustomOpDef] = {variant: _register(variant) for variant in VARIANTS}


def _check_tensor(name: str, tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    real = not (tensor.is_complex() or tensor.dtype == torch.bool)
    check_dtype(name, tensor.dtype, floating=tensor.is_floating_point(), real=real)


class ADBASFOR(nn.Module):
    """BASFOR as a module: `model(params, **drivers)` returns the output of shape (ndays, 36), or
    (batch, ndays, 36) for a batch of parameter sets.

    - `params`: the 59 parameters in the order of `Param`, any floating dtype; or a batch of
      parameter sets, (batch, 59), which share the drivers and run one after the other.
    - `weather`: (days, 7), columns as in `Weather`; rows after `ndays` are not used.
    - `fertilisation`, `n_deposition`, `pruning`, `thinning`: (events, 3) with 0 to 100 events,
      columns as in `Event`. Integer tensors are fine. BASFOR interpolates `n_deposition`
      between its events, so it needs at least 2, in order of date, spanning the simulated days.
    - `ndays`: the number of days to run, 1 to the number of weather rows; all of them by default.

    The model computes in float64, as BASFOR does. The output has the dtype and device of
    `params`; gradients flow to every tensor input in its own shape, dtype and device, but not to
    `ndays`; for a batch, the gradients of the drivers sum over it. Inputs on another device than
    the CPU are copied to the CPU and back, through autograd.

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
        tensors = {
            "params": params,
            "weather": weather,
            "fertilisation": fertilisation,
            "n_deposition": n_deposition,
            "pruning": pruning,
            "thinning": thinning,
        }
        for name in INPUTS:
            _check_tensor(name, tensors[name])
        # Differentiable casts, so that autograd returns each gradient in the dtype and device of its input.
        cpu = [tensors[name].to(device="cpu", dtype=torch.float64) for name in INPUTS]
        ndays = check_inputs({name: x.detach().numpy() for name, x in zip(INPUTS, cpu, strict=True)}, ndays)
        output = OPS[self.variant](*cpu, ndays)
        return output.to(device=params.device, dtype=params.dtype)
