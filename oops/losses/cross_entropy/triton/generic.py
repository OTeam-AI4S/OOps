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

from oops.core._math import _ceil_div
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps_if_needed,
    cuda_device_context,
    empty_contiguous,
    is_compiling,
    require_shape,
    tensors_share_device,
)

from . import kernel
from .profiles import CROSS_ENTROPY, _cross_entropy_forward_target_changes_plan, _resolve_cross_entropy_forward
from .schedule import CrossEntropyPlan, CrossEntropyProblem

_SUPPORTED_LOGIT_DTYPES = STANDARD_FLOAT_DTYPES


_SUPPORTED_LABEL_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def supports_cross_entropy(logits: Tensor, labels: Tensor) -> bool:

    supported = (
        logits.is_cuda
        and labels.is_cuda
        and tensors_share_device(logits, labels)
        and logits.ndim > 0
        and logits.dtype in _SUPPORTED_LOGIT_DTYPES
        and labels.dtype in _SUPPORTED_LABEL_DTYPES
    )
    if not supported:
        return False
    empty_rows = labels.numel() == 0
    if logits.layout != torch.strided or labels.layout != torch.strided:
        if isinstance(empty_rows, torch.SymBool):
            require_shape(empty_rows, "cross_entropy requires strided operands when rows are present")
            return True
        return empty_rows
    class_domain = empty_rows | (logits.shape[-1] > 0)
    if is_compiling() or isinstance(class_domain, torch.SymBool):
        torch._check(class_domain)
        return True
    return class_domain


def _loss_row_layout(logits: Tensor, labels: Tensor) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if labels.ndim > 1 and logits.is_contiguous() and labels.is_contiguous():
        return (labels.numel(),), (logits.shape[-1], 1), (1,)
    return tuple(labels.shape), logits.stride(), labels.stride()


def _run_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    output_float32: bool,
    plan: CrossEntropyPlan | None = None,
    *,
    label_smoothing: float = 0.0,
) -> Tensor:
    with cuda_device_context(logits.device):
        rows = labels.numel()
        out_dtype = torch.float32 if output_float32 else logits.dtype
        if rows == 0:
            return empty_contiguous(labels.shape, device=logits.device, dtype=out_dtype)
        out = torch.empty(labels.shape, device=logits.device, dtype=out_dtype)
        problem = CrossEntropyProblem(rows, logits.shape[-1], logits.dtype)
        if plan is None:
            target = cuda_device_caps_if_needed(logits.device, _cross_entropy_forward_target_changes_plan(problem))
            plan = _resolve_cross_entropy_forward(problem, target=target)
        num_classes = problem.num_classes
        kernel._cross_entropy_forward[plan.grid](
            logits,
            labels,
            out,
            rows,
            num_classes,
            *_loss_row_layout(logits, labels),
            plan.block_rows,
            plan.block_classes,
            _ceil_div(num_classes, plan.block_classes),
            _ceil_div(rows, plan.grid[0] * plan.block_rows),
            label_smoothing=label_smoothing,
            label_mass=1.0 - label_smoothing,
            has_smoothing=label_smoothing != 0.0,
            negate_logits=logits.is_neg(),
            negate_labels=labels.is_neg(),
            num_warps=plan.num_warps,
        )
        return out


def _run_cross_entropy_backward(
    grad_out: Tensor,
    logits: Tensor,
    labels: Tensor,
    plan: CrossEntropyPlan | None = None,
    *,
    label_smoothing: float = 0.0,
) -> Tensor:
    with cuda_device_context(logits.device):
        rows = labels.numel()
        if rows == 0:
            return _cross_entropy_grad_buffer(logits)
        grad_logits = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
        problem = CrossEntropyProblem(rows, logits.shape[-1])
        plan = CROSS_ENTROPY.resolve(problem) if plan is None else plan
        num_classes = problem.num_classes
        grad_shape, grad_strides = tuple(grad_out.shape), grad_out.stride()
        if grad_out.ndim > 1:
            if grad_out.is_contiguous():
                grad_shape, grad_strides = (rows,), (1,)
            elif not any(grad_strides):
                grad_shape, grad_strides = (rows,), (0,)
        kernel._cross_entropy_backward[plan.grid](
            logits,
            labels,
            grad_out,
            grad_logits,
            rows,
            num_classes,
            *_loss_row_layout(logits, labels),
            grad_shape,
            grad_strides,
            plan.block_rows,
            plan.block_classes,
            _ceil_div(num_classes, plan.block_classes),
            _ceil_div(rows, plan.grid[0] * plan.block_rows),
            label_smoothing=label_smoothing,
            label_mass=1.0 - label_smoothing,
            has_smoothing=label_smoothing != 0.0,
            negate_logits=logits.is_neg(),
            negate_labels=labels.is_neg(),
            negate_grad=grad_out.is_neg(),
            num_warps=plan.num_warps,
        )
        return grad_logits


def _cross_entropy_grad_buffer(logits: Tensor) -> Tensor:
    if logits.layout != torch.strided:
        return torch.empty_like(logits)
    return empty_contiguous(logits.shape, device=logits.device, dtype=logits.dtype)


def _resolve_cross_entropy_backward_plan(logits: Tensor, labels: Tensor) -> CrossEntropyPlan | None:
    rows = labels.numel()
    return None if rows == 0 else CROSS_ENTROPY.resolve(CrossEntropyProblem(rows, logits.shape[-1]))
