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

import math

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
    resolve_neg_preserving_broadcast,
    tensors_share_device,
)

from . import distogram_forward, distogram_mask, kernel
from .distogram_launch import _launch_distogram_tiles
from .distogram_layout import _distogram_strides
from .profiles import (
    _cross_entropy_backward_target_changes_plan,
    _cross_entropy_forward_target_changes_plan,
    _distogram_backward_target_changes_plan,
    _distogram_forward_target_changes_plan,
    _resolve_cross_entropy_backward,
    _resolve_cross_entropy_forward,
    _resolve_distogram_backward,
    _resolve_distogram_forward,
)
from .schedule import CrossEntropyPlan, CrossEntropyProblem, DistogramCrossEntropyProblem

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


_SUPPORTED_MASK_DTYPES = (torch.bool, *STANDARD_FLOAT_DTYPES)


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


def _cross_entropy_grad_buffer(logits: Tensor) -> Tensor:
    if logits.layout != torch.strided:
        return torch.empty_like(logits)
    return empty_contiguous(logits.shape, device=logits.device, dtype=logits.dtype)


def supports_distogram_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
) -> bool:
    supported = (
        logits.is_cuda
        and labels.is_cuda
        and token_mask.is_cuda
        and tensors_share_device(logits, labels, token_mask)
        and logits.ndim == 4
        and labels.ndim == 3
        and token_mask.ndim == 2
        and logits.layout == labels.layout == token_mask.layout == torch.strided
        and logits.dtype in _SUPPORTED_LOGIT_DTYPES
        and labels.dtype in _SUPPORTED_LABEL_DTYPES
        and token_mask.dtype in _SUPPORTED_MASK_DTYPES
    )
    if not supported:
        return False

    batch, tokens, _, classes = logits.shape
    same_shape = (
        (labels.shape[0] == batch)
        & (labels.shape[1] == tokens)
        & (labels.shape[2] == tokens)
        & (token_mask.shape[0] == batch)
        & (token_mask.shape[1] == tokens)
        & (logits.shape[2] == tokens)
    )
    if is_compiling() or isinstance(same_shape, torch.SymBool):
        require_shape(same_shape, "distogram labels and token mask must match logits")
    elif not same_shape:
        return False

    empty = (batch == 0) | (tokens == 0)
    has_classes = empty | (classes > 0)
    if is_compiling() or isinstance(has_classes, torch.SymBool):
        require_shape(has_classes, "nonempty distograms must contain at least one class")
        return True
    return has_classes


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
    upstream: Tensor,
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
        problem = CrossEntropyProblem(rows, logits.shape[-1], logits.dtype)
        if plan is None:
            target = cuda_device_caps_if_needed(logits.device, _cross_entropy_backward_target_changes_plan(problem))
            plan = _resolve_cross_entropy_backward(problem, target=target)
        num_classes = problem.num_classes
        upstream_shape, upstream_strides = tuple(upstream.shape), upstream.stride()
        if upstream.ndim > 1:
            if upstream.is_contiguous():
                upstream_shape, upstream_strides = (rows,), (1,)
            elif not any(upstream_strides):
                upstream_shape, upstream_strides = (rows,), (0,)
        kernel._cross_entropy_backward[plan.grid](
            logits,
            labels,
            upstream,
            grad_logits,
            rows,
            num_classes,
            *_loss_row_layout(logits, labels),
            upstream_shape,
            upstream_strides,
            plan.block_rows,
            plan.block_classes,
            _ceil_div(num_classes, plan.block_classes),
            _ceil_div(rows, plan.grid[0] * plan.block_rows),
            label_smoothing=label_smoothing,
            label_mass=1.0 - label_smoothing,
            has_smoothing=label_smoothing != 0.0,
            negate_logits=logits.is_neg(),
            negate_labels=labels.is_neg(),
            negate_upstream=upstream.is_neg(),
            num_warps=plan.num_warps,
        )
        return grad_logits


def _resolve_cross_entropy_backward_plan(logits: Tensor, labels: Tensor) -> CrossEntropyPlan | None:
    rows = labels.numel()
    if rows == 0:
        return None
    problem = CrossEntropyProblem(rows, logits.shape[-1], logits.dtype)
    target = cuda_device_caps_if_needed(logits.device, _cross_entropy_backward_target_changes_plan(problem))
    return _resolve_cross_entropy_backward(problem, target=target)


def _run_distogram_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    eps: float,
    reduction_mode: int,
    output_float32: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, tokens = logits.shape[:2]
    if batch == 0 or tokens == 0:
        out_dtype = torch.float32 if output_float32 else logits.dtype
        undefined_sample = eps == 0 or math.isnan(eps)
        if reduction_mode == 0:
            sample = math.nan if undefined_sample else math.copysign(0.0, eps)
            result = logits.new_full((batch,), sample, dtype=out_dtype)
        else:
            undefined = undefined_sample if batch else reduction_mode == 1
            result = logits.new_full((), math.nan if undefined else 0.0, dtype=out_dtype)
        return result, logits.new_empty((0,), dtype=torch.float32), logits.new_empty((0,), dtype=torch.float32)
    with cuda_device_context(logits.device):
        problem = _distogram_problem(logits)
        target = cuda_device_caps_if_needed(logits.device, _distogram_forward_target_changes_plan(problem))
        plan = _resolve_distogram_forward(problem, target=target)
        return distogram_forward._run_forward(
            resolve_neg_preserving_broadcast(logits),
            resolve_neg_preserving_broadcast(labels),
            resolve_neg_preserving_broadcast(token_mask),
            eps,
            reduction_mode,
            output_float32,
            problem,
            plan,
        )


def _run_distogram_cross_entropy_backward(
    upstream: Tensor,
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    denominator: Tensor,
    samples: Tensor,
    reduction_mode: int,
    need_logits: bool,
    need_token_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    grad_logits = None
    if logits.numel() == 0:
        return (
            torch.empty_like(logits, memory_format=torch.contiguous_format) if need_logits else None,
            torch.empty_like(token_mask, memory_format=torch.contiguous_format) if need_token_mask else None,
        )
    with cuda_device_context(logits.device):
        upstream, denominator = (value.resolve_neg().contiguous() for value in (upstream, denominator))
        logits, labels, token_mask = (resolve_neg_preserving_broadcast(value) for value in (logits, labels, token_mask))
        problem = _distogram_problem(logits)
        if need_logits:
            grad_logits = _run_distogram_logits_backward(
                logits,
                labels,
                token_mask,
                upstream,
                denominator,
                reduction_mode,
                problem,
            )
        grad_token_mask = (
            distogram_mask._run_mask_backward(
                logits,
                labels,
                token_mask,
                samples,
                upstream,
                denominator,
                reduction_mode,
                problem,
            )
            if need_token_mask
            else None
        )
    return grad_logits, grad_token_mask


def _run_distogram_logits_backward(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    upstream: Tensor,
    denominator: Tensor,
    reduction_mode: int,
    problem: DistogramCrossEntropyProblem,
) -> Tensor:
    target = cuda_device_caps_if_needed(logits.device, _distogram_backward_target_changes_plan(problem))
    plan = _resolve_distogram_backward(problem, target=target)
    batch = problem.batch
    num_tokens = problem.num_tokens
    num_classes = problem.num_classes
    grad_logits = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    rows_per_batch = problem.rows_per_batch
    _launch_distogram_tiles(
        kernel._distogram_backward,
        plan.row_blocks,
        batch,
        logits,
        labels,
        token_mask,
        upstream,
        denominator,
        grad_logits,
        rows_per_batch,
        num_tokens,
        num_classes,
        batch,
        plan.wide_offsets,
        reduction_mode=reduction_mode,
        block_rows=plan.block_rows,
        block_classes=plan.block_classes,
        class_tiles=_ceil_div(num_classes, plan.block_classes),
        logit_strides=_distogram_strides(logits),
        label_strides=_distogram_strides(labels),
        mask_strides=_distogram_strides(token_mask),
        num_warps=plan.accumulate_num_warps,
    )
    return grad_logits


def _distogram_problem(logits: Tensor) -> DistogramCrossEntropyProblem:
    return DistogramCrossEntropyProblem(
        batch=logits.shape[0],
        num_tokens=logits.shape[1],
        num_classes=logits.shape[-1],
        dtype=logits.dtype,
    )
