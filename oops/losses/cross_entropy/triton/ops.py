# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import HALF_DTYPES, empty_contiguous, functorch_transforms_active, is_compiling, is_external_fake
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import plain_tensor_call

from . import generic


def _autocast_loss_output_is_float32(logits: Tensor) -> bool:

    return logits.is_cuda and logits.dtype in HALF_DTYPES and torch.is_autocast_enabled("cuda")


def triton_cross_entropy(logits: Tensor, labels: Tensor, *, label_smoothing: float = 0.0) -> Tensor:

    output_float32 = _autocast_loss_output_is_float32(logits)
    if plain_tensor_call(logits, labels) and tensors_need_grad(logits):
        return _EagerCrossEntropy.apply(logits, labels, output_float32, label_smoothing)
    if tensors_need_grad(logits) or is_compiling() or is_external_fake(logits):
        return _cross_entropy_forward(logits, labels, output_float32, label_smoothing)
    return generic._run_cross_entropy(logits, labels, output_float32, label_smoothing=label_smoothing)


@torch.library.custom_op("oops::_cross_entropy_forward", mutates_args=(), device_types="cuda")
def _cross_entropy_forward(logits: Tensor, labels: Tensor, output_float32: bool, label_smoothing: float) -> Tensor:
    return generic._run_cross_entropy(logits, labels, output_float32, label_smoothing=label_smoothing)


@torch.library.register_fake(_cross_entropy_forward)
def _cross_entropy_forward_fake(logits: Tensor, labels: Tensor, output_float32: bool, label_smoothing: float) -> Tensor:
    out_dtype = torch.float32 if output_float32 else logits.dtype
    return empty_contiguous(labels.shape, device=logits.device, dtype=out_dtype)


@torch.library.custom_op("oops::_cross_entropy_backward", mutates_args=(), device_types="cuda")
def _cross_entropy_backward(grad_out: Tensor, logits: Tensor, labels: Tensor, label_smoothing: float) -> Tensor:
    return generic._run_cross_entropy_backward(grad_out, logits, labels, label_smoothing=label_smoothing)


@torch.library.register_fake(_cross_entropy_backward)
def _cross_entropy_backward_fake(grad_out: Tensor, logits: Tensor, labels: Tensor, label_smoothing: float) -> Tensor:
    del grad_out, labels
    return generic._cross_entropy_grad_buffer(logits)


def _cross_entropy_forward_setup_context(ctx, inputs: tuple[Tensor, Tensor, bool, float], output: Tensor) -> None:
    del output
    logits, labels, _output_float32, label_smoothing = inputs
    ctx.label_smoothing = label_smoothing
    ctx.save_for_backward(logits, labels)
    ctx.direct_backward = not is_compiling() and not is_external_fake(logits) and not functorch_transforms_active()
    if ctx.direct_backward:
        ctx.backward_plan = generic._resolve_cross_entropy_backward_plan(logits, labels)


def _cross_entropy_forward_autograd_backward(ctx, grad_out: Tensor) -> tuple[Tensor, None, None, None]:
    logits, labels = ctx.saved_tensors
    if ctx.direct_backward:
        grad_logits = generic._run_cross_entropy_backward(
            grad_out, logits, labels, ctx.backward_plan, label_smoothing=ctx.label_smoothing
        )
    else:
        grad_logits = _cross_entropy_backward(grad_out, logits, labels, ctx.label_smoothing)
    return grad_logits, None, None, None


torch.library.register_autograd(
    _cross_entropy_forward,
    _cross_entropy_forward_autograd_backward,
    setup_context=_cross_entropy_forward_setup_context,
)


class _EagerCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, output_float32, label_smoothing):
        output = generic._run_cross_entropy(logits, labels, output_float32, label_smoothing=label_smoothing)
        _cross_entropy_forward_setup_context(ctx, (logits, labels, output_float32, label_smoothing), output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        return _cross_entropy_forward_autograd_backward(ctx, grad_output)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_cross_entropy_forward", "_cross_entropy_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
