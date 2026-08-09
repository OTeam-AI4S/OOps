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
import triton
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core import TargetDescriptor
from oops.runtime import (
    FLOAT32_DOT_TF32X3,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    is_compiling,
    is_external_fake,
    require_shape,
    require_triton_dot_precision,
    tensor_or_placeholder,
    tensors_share_device,
    unsupported,
)

from ...flash import degenerate_shape, pair_mask_kind
from ...flash.triton import (
    AttentionLaunchContext,
    AttentionPhase,
    AttentionProblem,
    AttentionTensorLayout,
    FlashAttentionBackend,
    attention_bias_strides,
    attention_forward_launchable,
    attention_launch_context,
    attention_shared_bias_strides,
    attention_tensor_strides,
    attention_tile_config,
    masked_attention_tile,
    pair_mask_strides,
    resolve_scale,
)
from ...flash.triton.problem import (
    attention_score_result,
    cast_attention_gradient,
    empty_attention_gradient,
    pair_mask_batch_layout,
    resolve_attention_operand,
    resolve_attention_qkv,
    supports_attention_bias_dtype,
    zero_attention_gradient,
)
from ...flash.triton.schedule import SegmentedAttentionPlan, SegmentedAttentionProblem
from . import kernel
from .bias_backward import _pair_bias_backward
from .profiles import SCHEDULES, SEGMENTED_SCHEDULES

_PAIR_BIAS_FLOAT32_DOT = FLOAT32_DOT_TF32X3


def _pair_bias_attention_forward_launchable(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
) -> bool:
    return attention_forward_launchable(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        pair_bias,
    )


def _bind_pair_bias_problem(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    *,
    bind_launch_strides: bool,
) -> AttentionProblem:
    batch_size, num_samples, num_heads, query_length, head_size = degenerate_shape(query, 5)
    key_length = key.shape[-2]
    tensor_layout = AttentionTensorLayout.HEAD_TOKEN
    mask_kind = pair_mask_kind(query, mask)
    bias_groups = 1 if pair_bias is None or pair_bias.dim() == 3 else pair_bias.shape[-4]
    bias_strides = attention_bias_strides(pair_bias) if bind_launch_strides else (0, 0, 0, 0, 0)
    if bind_launch_strides and statically_known_true(bias_groups == 1):
        batch_stride, _group_stride, head_stride, query_stride, key_stride = bias_strides
        bias_strides = batch_stride, 0, head_stride, query_stride, key_stride
    return AttentionProblem(
        batch_size=batch_size,
        num_groups=num_samples,
        context=AttentionLaunchContext(
            num_heads=num_heads,
            query_length=query_length,
            key_length=key_length,
            head_size=head_size,
            mask_kind=mask_kind,
            element_size=query.element_size(),
        ),
        tensor_layout=tensor_layout,
        lse_shape=tuple(query.shape[:-1]),
        query_strides=(attention_tensor_strides(tensor_layout, query) if bind_launch_strides else (0, 0, 0, 0, 0)),
        key_strides=attention_tensor_strides(tensor_layout, key) if bind_launch_strides else (0, 0, 0, 0, 0),
        value_strides=(attention_tensor_strides(tensor_layout, value) if bind_launch_strides else (0, 0, 0, 0, 0)),
        mask_strides=pair_mask_strides(query, mask_kind, mask) if bind_launch_strides else (0, 0, 0, 0, 0),
        bias_strides=bias_strides,
        shared_bias_strides=(
            attention_shared_bias_strides(pair_bias) if bind_launch_strides and pair_bias is not None else (0, 0, 0, 0)
        ),
        bias_groups=bias_groups,
        mask_batch_layout=pair_mask_batch_layout(mask) if bind_launch_strides else (),
    )


_PAIR_BIAS_BACKEND = FlashAttentionBackend(
    operator="pair_bias_attention",
    float32_dot=_PAIR_BIAS_FLOAT32_DOT,
    bind_problem=_bind_pair_bias_problem,
    schedules=SCHEDULES,
    contiguous_fake_bias_gradient=True,
    bias_backward=_pair_bias_backward,
)


_SEGMENTED_PAIR_BIAS_FLOAT32_DOT = FLOAT32_DOT_TF32X3


def _segmented_problem(
    query: Tensor,
    mask_kind: int,
    query_sample_offsets: Tensor,
    precision: str,
) -> SegmentedAttentionProblem:
    return SegmentedAttentionProblem(
        num_samples=query_sample_offsets.shape[0] - 1,
        total_positions=query.shape[0] * query.shape[1],
        num_heads=query.shape[2],
        head_size=query.shape[3],
        dtype=query.dtype,
        element_size=query.element_size(),
        mask_kind=mask_kind,
        input_precision=precision,
    )


def supports_segmented_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    *,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
) -> bool:

    offsets = (query_sample_offsets, key_sample_offsets, mask_sample_offsets, bias_sample_offsets)
    packed_groups = query_sample_offsets.dim() == 2
    indexed_mask = mask is not None and mask_sample_offsets.ndim == 2
    supported = (
        query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and tensors_share_device(query, key, value, mask, pair_bias, *offsets)
        and query.dim() == key.dim() == value.dim() == 4
        and query.dtype in STANDARD_FLOAT_DTYPES
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and all(offset.is_cuda and offset.dtype is torch.int64 and offset.is_contiguous() for offset in offsets)
        and query_sample_offsets.dim() in (1, 2)
        and (not packed_groups or query_sample_offsets.shape[1] in (3, 4))
        and key_sample_offsets.ndim == 1
        and (mask_sample_offsets.ndim == 1 or (indexed_mask and mask_sample_offsets.shape[1] >= 5))
        and (mask is None or (mask.dtype is torch.bool and (indexed_mask or mask.ndim == 3)))
        and (
            pair_bias is None
            or (
                pair_bias.dim() == 3
                and (
                    bias_sample_offsets.dim() == 1
                    or (bias_sample_offsets.dim() == 2 and bias_sample_offsets.shape[1] >= 9)
                )
                and supports_attention_bias_dtype(query, pair_bias)
            )
        )
    )
    if not supported:
        return False
    count = query_sample_offsets.shape[0]
    relations = [count >= 1, mask_groups >= 0, *(offset.shape[0] == count for offset in offsets[1:])]
    if mask is not None and not indexed_mask:
        relations.append(mask.shape[1] == mask_groups)
    if pair_bias is not None:
        relations.extend((pair_bias.shape[1] == bias_groups, pair_bias.shape[2] == bias_heads))
    if is_compiling() or is_external_fake(query):
        for relation in relations:
            if relation is False:
                return False
            require_shape(relation, "pair_bias_attention packed batch, mask, and bias extents must match")
        return True
    return all(relations)


def _resolve_segmented_plan(
    problem: SegmentedAttentionProblem, phase: AttentionPhase, target: TargetDescriptor
) -> SegmentedAttentionPlan:
    try:
        return SEGMENTED_SCHEDULES.resolve(problem, phase, target=target)
    except ValueError as error:
        raise unsupported("pair_bias_attention", str(error), phase=phase.value, head_size=problem.head_size) from error


def _segmented_mask_strides(mask: Tensor | None) -> tuple[int, int, int]:
    if mask is None:
        return 0, 0, 0
    position, group, head = mask.stride()
    return position, group, 0 if mask.shape[2] == 1 else head


def _segmented_mask_layout(mask: Tensor | None, offsets: Tensor, query_offsets: Tensor) -> Tensor:
    # Hooks can unpack a different view in backward. Cache logical positions only
    # and bind the small index table to the view used by this launch.
    offsets = resolve_attention_operand(offsets).contiguous()
    if mask is None or offsets.ndim == 1 or mask.is_contiguous():
        return offsets
    width = offsets.shape[1]
    factorized = query_offsets.ndim == 2 and query_offsets.shape[1] == 4
    address_columns = 5 + (width - 5) // 2 if factorized else width
    physical = torch.empty_like(offsets)
    block = 256
    kernel._bind_mask_layout[(triton.cdiv(offsets.numel(), block),)](
        offsets, physical, offsets.numel(), tuple(mask.shape), mask.stride(), width, address_columns, block
    )
    return physical


def _launch_segmented(
    entry: triton.JITFunction, plan: SegmentedAttentionPlan, device: torch.device, *operands, **options
) -> None:
    with attention_launch_context("pair_bias_attention", device, plan.phase.value):
        entry[plan.grid](*operands, **options)


def _run_segmented_pair_bias_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    *,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    write_lse: bool = True,
    contiguous_zero_scale: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    with cuda_device_context(query.device):
        if query.numel() == 0 or key.numel() == 0:
            output = attention_score_result(
                query, contiguous=contiguous, zero=True, dtype=torch.float32 if write_lse else query.dtype
            )
            lse = torch.empty(query.shape[:-1], device=query.device, dtype=torch.int64) if write_lse else None
            if write_lse and output.dtype != query.dtype:
                return output.to(query.dtype), lse, output
            return output, lse, None
        query, key, value = resolve_attention_qkv(query, key, value, scale)
        mask = None if mask is None else resolve_attention_operand(mask)
        pair_bias = None if pair_bias is None else resolve_attention_operand(pair_bias)
        query_sample_offsets = resolve_attention_operand(query_sample_offsets).contiguous()
        key_sample_offsets = resolve_attention_operand(key_sample_offsets).contiguous()
        mask_sample_offsets = _segmented_mask_layout(mask, mask_sample_offsets, query_sample_offsets)
        bias_sample_offsets = resolve_attention_operand(bias_sample_offsets).contiguous()
        require_triton_dot_precision(
            "pair_bias_attention",
            query.dtype,
            _SEGMENTED_PAIR_BIAS_FLOAT32_DOT,
            precision,
        )
        problem = _segmented_problem(query, mask_kind, query_sample_offsets, precision)
        packed_groups = query_sample_offsets.shape[1] if query_sample_offsets.ndim == 2 else 0
        indexed_mask = mask is not None and mask_sample_offsets.ndim == 2
        mask_layout_width = mask_sample_offsets.shape[1] if indexed_mask else 0
        bias_layout_width = bias_sample_offsets.shape[1] if bias_sample_offsets.ndim == 2 else 0
        # Unit token axes share the flattened group storage's addressing.
        separate_group_axes = sum(
            int(packed_groups and tensor.shape[1] != 1) << axis for axis, tensor in enumerate((query, key, value))
        )
        plan = _resolve_segmented_plan(problem, AttentionPhase.FORWARD, cuda_device_caps(query.device))
        tile = plan.tile
        block_key = tile.block_key
        assert block_key is not None
        # Backward centering reads the normalized output before storage-dtype rounding.
        staged_head = problem.head_size > tile.block_channel
        output = attention_score_result(
            query, contiguous=contiguous, dtype=torch.float32 if write_lse or staged_head else query.dtype
        )
        public_output = (
            torch.empty_like(output, dtype=query.dtype) if write_lse and output.dtype != query.dtype else None
        )
        lse = torch.empty(query.shape[:-1], device=query.device, dtype=torch.int64) if write_lse else None
        _launch_segmented(
            masked_attention_tile,
            plan,
            query.device,
            kernel._segmented_pair_bias_attention_forward,
            (
                query,
                key,
                value,
                tensor_or_placeholder(mask, query),
                tensor_or_placeholder(pair_bias, query),
                output,
                tensor_or_placeholder(public_output, output),
                tensor_or_placeholder(lse, query),
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                *query.stride(),
                *key.stride(),
                *value.stride(),
                *_segmented_mask_strides(None if indexed_mask else mask),
                *((0, 0, 0) if pair_bias is None else pair_bias.stride()),
                *output.stride(),
                *((0, 0, 0) if lse is None else lse.stride()),
                problem.num_samples,
                query.shape[1],
                problem.num_heads,
                mask_groups,
                bias_groups,
                bias_heads,
                resolve_scale(problem.head_size, scale),
            ),
            attention_tile_config(
                problem.head_size,
                plan.grid[0],
                mask_kind,
                pair_bias is not None,
                write_lse,
                public_output is not None,
                tile.block_query,
                block_key,
                tile.block_channel,
                packed_groups,
                separate_group_axes,
                precision,
                bias_layout_width,
                mask_layout_width,
            ),
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
        )
        if public_output is not None:
            return public_output, lse, output
        return (output if write_lse else output.to(query.dtype)), lse, None


def _run_segmented_pair_bias_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    *,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    contiguous_zero_scale: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    with cuda_device_context(query.device):
        if query.numel() == 0 or key.numel() == 0:
            return (
                zero_attention_gradient(query) if need_grad_query else None,
                zero_attention_gradient(key) if need_grad_key else None,
                zero_attention_gradient(value) if need_grad_value else None,
                zero_attention_gradient(pair_bias) if pair_bias is not None and need_grad_bias else None,
            )
        zero_query = scale == 0.0 and need_grad_query
        zero_key = scale == 0.0 and need_grad_key
        need_grad_query = need_grad_query and not zero_query
        need_grad_key = need_grad_key and not zero_key
        need_grad_bias = need_grad_bias and pair_bias is not None
        needs_delta = need_grad_query or need_grad_key or need_grad_bias
        if (zero_query or zero_key) and not (needs_delta or need_grad_value):
            return (
                attention_score_result(query, contiguous=True, zero=True) if zero_query else None,
                attention_score_result(key, contiguous=True, zero=True) if zero_key else None,
                None,
                None,
            )
        query, key, value = resolve_attention_qkv(query, key, value, scale, read_value=needs_delta)
        if needs_delta:
            output = resolve_attention_operand(output)
        mask = None if mask is None else resolve_attention_operand(mask)
        pair_bias = None if pair_bias is None else resolve_attention_operand(pair_bias)
        lse = resolve_attention_operand(lse)
        grad_output = resolve_attention_operand(grad_output.to(query.dtype))
        query_sample_offsets = resolve_attention_operand(query_sample_offsets).contiguous()
        key_sample_offsets = resolve_attention_operand(key_sample_offsets).contiguous()
        mask_sample_offsets = _segmented_mask_layout(mask, mask_sample_offsets, query_sample_offsets)
        bias_sample_offsets = resolve_attention_operand(bias_sample_offsets).contiguous()
        problem = _segmented_problem(query, mask_kind, query_sample_offsets, precision)
        target = cuda_device_caps(query.device)
        packed_groups = query_sample_offsets.shape[1] if query_sample_offsets.ndim == 2 else 0
        indexed_mask = mask is not None and mask_sample_offsets.ndim == 2
        mask_layout_width = mask_sample_offsets.shape[1] if indexed_mask else 0
        bias_layout_width = bias_sample_offsets.shape[1] if bias_sample_offsets.ndim == 2 else 0
        separate_group_axes = sum(
            int(packed_groups and tensor.shape[1] != 1) << axis for axis, tensor in enumerate((query, key, value))
        )
        effective_scale = resolve_scale(problem.head_size, scale)
        keep_mask = tensor_or_placeholder(mask, query)
        kernel_bias = tensor_or_placeholder(pair_bias, query)
        delta: Tensor | None = None
        delta_block_channel = 0
        if needs_delta:
            preprocess_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_PREPROCESS, target)
            preprocess_tile = preprocess_plan.tile
            delta = torch.empty_like(lse, dtype=torch.float32)
            if need_grad_query:
                delta_block_channel = preprocess_tile.block_channel
            else:
                _launch_segmented(
                    kernel._segmented_pair_bias_attention_backward_preprocess,
                    preprocess_plan,
                    query.device,
                    output,
                    grad_output,
                    delta,
                    query_sample_offsets,
                    *output.stride(),
                    *grad_output.stride(),
                    *delta.stride(),
                    problem.num_samples,
                    query.shape[1],
                    problem.num_heads,
                    problem.head_size,
                    preprocess_plan.grid[0],
                    preprocess_tile.block_query,
                    preprocess_tile.block_channel,
                    packed_groups=packed_groups,
                    separate_group_axes=separate_group_axes,
                    num_warps=preprocess_tile.num_warps,
                )

        grad_bias = torch.empty_like(pair_bias) if pair_bias is not None and need_grad_bias else None
        bias_policy = _pair_bias_backward(target, query, pair_bias)
        full_bias_gradient = (
            grad_bias is not None
            and bias_policy.write_with_query
            and bias_sample_offsets.ndim == 1
            and not packed_groups
            and bias_groups == query.shape[1]
            and bias_heads == query.shape[2]
        )
        grad_query: Tensor | None = None
        state_stride = lse.stride() if delta is None else delta.stride()
        if need_grad_query or full_bias_gradient:
            query_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_QUERY, target)
            query_tile = query_plan.tile
            query_block_key = query_tile.block_key
            assert query_block_key is not None
            grad_query = empty_attention_gradient(query, query_tile.block_channel) if need_grad_query else None
            query_operands = (
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                tensor_or_placeholder(delta, lse),
                output,
                grad_output,
                tensor_or_placeholder(grad_query, query),
                tensor_or_placeholder(grad_bias, query),
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                *query.stride(),
                *key.stride(),
                *value.stride(),
                *_segmented_mask_strides(None if indexed_mask else mask),
                *((0, 0, 0) if pair_bias is None else pair_bias.stride()),
                *lse.stride(),
                *state_stride,
                *output.stride(),
                *grad_output.stride(),
                *((0, 0, 0, 0) if grad_query is None else grad_query.stride()),
                *((0, 0, 0) if grad_bias is None else grad_bias.stride()),
                problem.num_samples,
                query.shape[1],
                problem.num_heads,
                mask_groups,
                bias_groups,
                bias_heads,
                effective_scale,
            )
            query_config = attention_tile_config(
                problem.head_size,
                query_plan.grid[0],
                mask_kind,
                pair_bias is not None,
                need_grad_query,
                full_bias_gradient,
                query_tile.block_query,
                query_block_key,
                query_tile.block_channel,
                delta_block_channel,
                packed_groups,
                separate_group_axes,
                precision,
                bias_layout_width,
                mask_layout_width,
            )
            _launch_segmented(
                masked_attention_tile,
                query_plan,
                query.device,
                kernel._segmented_pair_bias_attention_backward_query,
                query_operands,
                query_config,
                num_warps=query_tile.num_warps,
                num_stages=query_tile.num_stages,
            )

        grad_key: Tensor | None = None
        grad_value: Tensor | None = None
        if need_grad_key or need_grad_value:
            key_value_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_KEY_VALUE, target)
            key_value_tile = key_value_plan.tile
            key_value_block_key = key_value_tile.block_key
            assert key_value_block_key is not None
            grad_key = empty_attention_gradient(key, key_value_tile.block_channel) if need_grad_key else None
            grad_value = empty_attention_gradient(value, key_value_tile.block_channel) if need_grad_value else None
            key_value_operands = (
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                tensor_or_placeholder(delta, lse),
                grad_output,
                tensor_or_placeholder(grad_key, key),
                tensor_or_placeholder(grad_value, value),
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                *query.stride(),
                *key.stride(),
                *value.stride(),
                *_segmented_mask_strides(None if indexed_mask else mask),
                *((0, 0, 0) if pair_bias is None else pair_bias.stride()),
                *lse.stride(),
                *state_stride,
                *grad_output.stride(),
                *((0, 0, 0, 0) if grad_key is None else grad_key.stride()),
                *((0, 0, 0, 0) if grad_value is None else grad_value.stride()),
                problem.num_samples,
                query.shape[1],
                problem.num_heads,
                mask_groups,
                bias_groups,
                bias_heads,
                effective_scale,
            )
            key_value_config = attention_tile_config(
                problem.head_size,
                key_value_plan.grid[0],
                mask_kind,
                pair_bias is not None,
                need_grad_key,
                need_grad_value,
                key_value_tile.block_query,
                key_value_block_key,
                key_value_tile.block_channel,
                packed_groups,
                separate_group_axes,
                precision,
                bias_layout_width,
                mask_layout_width,
            )
            _launch_segmented(
                masked_attention_tile,
                key_value_plan,
                query.device,
                kernel._segmented_pair_bias_attention_backward_key_value,
                key_value_operands,
                key_value_config,
                num_warps=key_value_tile.num_warps,
                num_stages=key_value_tile.num_stages,
            )

        if grad_bias is not None and not full_bias_gradient:
            assert delta is not None
            assert pair_bias is not None
            grad_bias_plan = _resolve_segmented_plan(problem, AttentionPhase.GRAD_BIAS, target)
            grad_bias_tile = grad_bias_plan.tile
            grad_bias_block_key = grad_bias_tile.block_key
            assert grad_bias_block_key is not None
            bias_operands = (
                query,
                key,
                value,
                keep_mask,
                pair_bias,
                lse,
                delta,
                grad_output,
                grad_bias,
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                *query.stride(),
                *key.stride(),
                *value.stride(),
                *_segmented_mask_strides(None if indexed_mask else mask),
                *pair_bias.stride(),
                *lse.stride(),
                *delta.stride(),
                *grad_output.stride(),
                *grad_bias.stride(),
                problem.num_samples,
                query.shape[1],
                problem.num_heads,
                mask_groups,
                bias_groups,
                bias_heads,
                problem.head_size,
                grad_bias_plan.grid[0],
                effective_scale,
                mask_kind,
                bias_groups == 1,
                bias_heads == 1,
                grad_bias_tile.block_query,
                grad_bias_block_key,
                grad_bias_tile.block_channel,
            )
            _launch_segmented(
                kernel._segmented_pair_bias_attention_grad_bias,
                grad_bias_plan,
                query.device,
                *bias_operands,
                bias_layout_width=bias_layout_width,
                mask_layout_width=mask_layout_width,
                input_precision=precision,
                value_feature=grad_bias_tile.value_feature,
                packed_groups=packed_groups,
                separate_group_axes=separate_group_axes,
                num_warps=grad_bias_tile.num_warps,
                num_stages=grad_bias_tile.num_stages,
            )

        return (
            (
                attention_score_result(query, contiguous=contiguous, zero=True)
                if zero_query
                else cast_attention_gradient(grad_query, query.dtype)
            ),
            (
                attention_score_result(key, contiguous=contiguous, zero=True)
                if zero_key
                else cast_attention_gradient(grad_key, key.dtype)
            ),
            cast_attention_gradient(grad_value, value.dtype),
            grad_bias,
        )
