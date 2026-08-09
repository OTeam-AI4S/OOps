# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import torch
import triton
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core import TargetDescriptor, select_target_profile
from oops.runtime import (
    CUDA_MAX_GRID_X,
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    is_tracing,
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
    MIN_BLOCK_CHANNEL,
    attention_score_result,
    empty_attention_gradient,
    pair_mask_batch_layout,
    resolve_attention_operand,
    resolve_attention_qkv,
    supports_attention_bias_dtype,
    zero_attention_gradient,
)
from ...flash.triton.schedule import ResolvedAttentionTile, SegmentedAttentionPlan, SegmentedAttentionProblem
from . import kernel
from .profiles import PAIRED_GRAD_BIAS, SCHEDULES, SEGMENTED_SCHEDULES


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
    validate_only: bool = False,
) -> bool:
    offsets = (query_sample_offsets, key_sample_offsets, mask_sample_offsets, bias_sample_offsets)
    packed_groups = query_sample_offsets.dim() == 2
    indexed_mask = mask is not None and mask_sample_offsets.ndim == 2
    operands: tuple[Tensor | None, ...] = (query, key, value, mask, pair_bias)
    if validate_only:
        offsets_supported = all(offset.dtype is torch.int64 and offset.layout is torch.strided for offset in offsets)
    else:
        operands = (*operands, *offsets)
        offsets_supported = all(
            offset.is_cuda and offset.dtype is torch.int64 and offset.is_contiguous() for offset in offsets
        )
    supported = (
        query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and tensors_share_device(*(t for t in operands if t is not None))
        and query.dim() == key.dim() == value.dim() == 4
        and query.dtype in STANDARD_FLOAT_DTYPES
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and offsets_supported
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
    if is_tracing(query):
        for relation in relations:
            if relation is False:
                return False
            require_shape(relation, "pair_bias_attention packed batch, mask, and bias extents must match")
        return True
    return all(relations)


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
    bind_problem=_bind_pair_bias_problem,
    schedules=SCHEDULES,
    contiguous_fake_bias_gradient=True,
)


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


@lru_cache(maxsize=1024)
def _resolve_segmented_plan(
    problem: SegmentedAttentionProblem, phase: AttentionPhase, target: TargetDescriptor, paired_heads: bool = False
) -> SegmentedAttentionPlan:
    try:
        plan = SEGMENTED_SCHEDULES.resolve(problem, phase, target=target)
        if paired_heads:
            rule = select_target_profile(None, target=target, profiles=PAIRED_GRAD_BIAS)
            if rule is not None and rule.can_implement(problem):
                plan = replace(plan, tile=rule.config.tile.resolve(problem.launch_context))
        return plan
    except ValueError as error:
        raise unsupported("pair_bias_attention", str(error), phase=phase.value, head_size=problem.head_size) from error


def _compact_offsets(packed_groups: int, mask_width: int, bias_width: int, *operands: Tensor | None) -> bool:
    if packed_groups or mask_width or bias_width:
        return False
    for tensor in operands:
        if tensor is None:
            continue
        if tensor.numel() > INT32_MAX:
            return False
        if tensor.ndim == 4:
            # Token rows can pack either groups or heads first.
            _, groups, heads, channels = tensor.shape
            row = groups * heads * channels
            if tensor.stride() not in ((row, heads * channels, channels, 1), (row, channels, groups * channels, 1)):
                return False
        elif not tensor.is_contiguous():
            return False
    return True


def _narrow_tiles(query: Tensor, key: Tensor, tile: ResolvedAttentionTile, compact: bool, cell_stride: int = 1) -> bool:
    if not compact:
        return False
    # Include masked edge lanes as well as the final loop increment.
    queries = query.shape[0] + tile.block_query
    keys = key.shape[0] + (tile.block_key or 0)
    row = query.shape[1] * query.shape[2] * max(query.shape[3], tile.block_channel)
    return max(queries * keys * cell_stride, max(queries, keys) * row) <= INT32_MAX


def _shared_bias_view(
    bias: Tensor | None,
    query: Tensor,
    query_offsets: Tensor,
    key_offsets: Tensor,
    bias_offsets: Tensor,
    packed_groups: int,
    *,
    need_grad_bias: bool = False,
    read_scores: bool = True,
) -> tuple[Tensor | None, Tensor | None]:
    if bias is None:
        return None, None
    if (
        not read_scores
        or bias.numel() == 0
        or bias_offsets.ndim != 1
        or bias.shape[1] != 1
        or packed_groups
        or query.shape[1] == 1
        or bias.stride(0) <= 1
        or not bias.is_contiguous()
    ):
        return bias, torch.empty_like(bias) if need_grad_bias else None
    # Only token offsets count actual rows. A grouped table counts G * Q,
    # so it keeps the original strides instead of duplicating the shared bias.
    cells, _, heads = bias.shape
    positions = query.shape[0]
    head_stride = triton.cdiv(cells + 7 * positions, 8) * 8
    storage = bias.new_empty((heads, head_stride))
    block_keys, block_heads = 256, 8
    tiles = (positions + cells // block_keys) * triton.cdiv(heads, block_heads)
    kernel._pack_shared_bias[(min(tiles, CUDA_MAX_GRID_X),)](
        bias,
        storage,
        query_offsets,
        key_offsets,
        bias_offsets,
        query_offsets.shape[0] - 1,
        heads,
        head_stride,
        block_keys,
        block_heads,
        num_warps=2,
    )
    # dBias reads the original projection only after dQ and dK/dV have
    # finished reading the aligned copy. Reuse that storage for the result.
    gradient = storage.flatten()[: bias.numel()].view_as(bias) if need_grad_bias else None
    return storage.t().unsqueeze(1), gradient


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
    entry: triton.JITFunction,
    plan: SegmentedAttentionPlan,
    device: torch.device,
    *operands,
    tiles_per_sample: int = 0,
    **options,
) -> None:
    # Keep the offset walk linear in batch size. Give token tiles more
    # CTAs for partial tails. Bias tiles already span both sequence axes.
    if plan.phase != AttentionPhase.GRAD_BIAS:
        tiles_per_sample += tiles_per_sample // 2
    programs = min(max(plan.grid[0], tiles_per_sample), CUDA_MAX_GRID_X)
    with attention_launch_context("pair_bias_attention", device, plan.phase.value):
        entry[(programs,)](*operands, maxnreg=plan.tile.maxnreg, **options)


def _segmented_forward_plan(
    query: Tensor, mask_kind: int, query_sample_offsets: Tensor, precision: str
) -> tuple[SegmentedAttentionProblem, SegmentedAttentionPlan]:
    require_triton_dot_precision("pair_bias_attention", query.dtype, None, precision)
    problem = _segmented_problem(query, mask_kind, query_sample_offsets, precision)
    return problem, _resolve_segmented_plan(problem, AttentionPhase.FORWARD, cuda_device_caps(query.device))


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
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    contiguous_zero_scale: bool = False,
    *,
    write_lse: bool = True,
    validate_only: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    with cuda_device_context(query.device):
        if validate_only:
            if query.numel() and key.numel():
                _segmented_forward_plan(query, mask_kind, query_sample_offsets, precision)
                resolve_scale(query.shape[-1], scale)
            return torch.ones((), device="cpu", dtype=torch.bool), None, None
        if query.numel() == 0 or key.numel() == 0:
            output = attention_score_result(
                query, contiguous=contiguous, zero=True, dtype=torch.float32 if write_lse else query.dtype
            )
            lse = torch.empty(query.shape[:-1], device=query.device, dtype=torch.int64) if write_lse else None
            if write_lse and output.dtype != query.dtype:
                return torch.zeros_like(output, dtype=query.dtype), lse, output
            return output, lse, None
        query, key, value = resolve_attention_qkv(query, key, value, scale)
        mask = None if mask is None else resolve_attention_operand(mask)
        pair_bias = None if pair_bias is None else resolve_attention_operand(pair_bias)
        query_sample_offsets = resolve_attention_operand(query_sample_offsets).contiguous()
        key_sample_offsets = resolve_attention_operand(key_sample_offsets).contiguous()
        mask_sample_offsets = _segmented_mask_layout(mask, mask_sample_offsets, query_sample_offsets)
        bias_sample_offsets = resolve_attention_operand(bias_sample_offsets).contiguous()
        problem, plan = _segmented_forward_plan(query, mask_kind, query_sample_offsets, precision)
        packed_groups = query_sample_offsets.shape[1] if query_sample_offsets.ndim == 2 else 0
        indexed_mask = mask is not None and mask_sample_offsets.ndim == 2
        mask_layout_width = mask_sample_offsets.shape[1] if indexed_mask else 0
        bias_layout_width = bias_sample_offsets.shape[1] if bias_sample_offsets.ndim == 2 else 0
        separate_group_axes = sum(
            int(packed_groups and tensor.shape[1] != 1) << axis for axis, tensor in enumerate((query, key, value))
        )
        compact = _compact_offsets(
            packed_groups, mask_layout_width, bias_layout_width, query, key, value, mask, pair_bias
        )
        read_bias, _ = _shared_bias_view(
            pair_bias, query, query_sample_offsets, key_sample_offsets, bias_sample_offsets, packed_groups
        )
        tile = plan.tile
        block_key = tile.block_key
        assert block_key is not None
        # Backward centering reads the normalized output before storage-dtype rounding.
        output = attention_score_result(query, contiguous=contiguous, dtype=torch.float32 if write_lse else query.dtype)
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
                tensor_or_placeholder(read_bias, query),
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
                *((0, 0, 0) if read_bias is None else read_bias.stride()),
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
                read_bias is not pair_bias,
                _narrow_tiles(query, key, tile, compact),
            ),
            tiles_per_sample=triton.cdiv(query.numel(), problem.num_samples * tile.block_query * problem.head_size),
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
        )
        if public_output is not None:
            return public_output, lse, output
        return output, lse, None


def _run_segmented_pair_bias_attention_backward(
    upstream: Tensor,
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
        upstream = resolve_attention_operand(upstream if upstream.dtype == query.dtype else upstream.to(query.dtype))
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
        compact = _compact_offsets(
            packed_groups, mask_layout_width, bias_layout_width, query, key, value, mask, pair_bias, upstream, lse
        )
        effective_scale = resolve_scale(problem.head_size, scale)
        keep_mask = tensor_or_placeholder(mask, query)

        # Fixed stage 1: always launch segmented backward preprocess whenever score gradients are needed.
        delta: Tensor | None = None
        if needs_delta:
            preprocess_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_PREPROCESS, target)
            preprocess_tile = preprocess_plan.tile
            delta = torch.empty_like(lse, dtype=torch.float32)
            _launch_segmented(
                kernel._segmented_pair_bias_attention_backward_preprocess,
                preprocess_plan,
                query.device,
                output,
                upstream,
                delta,
                query_sample_offsets,
                *output.stride(),
                *upstream.stride(),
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

        read_bias, grad_bias = _shared_bias_view(
            pair_bias,
            query,
            query_sample_offsets,
            key_sample_offsets,
            bias_sample_offsets,
            packed_groups,
            need_grad_bias=need_grad_bias,
            read_scores=need_grad_query or need_grad_key or need_grad_value,
        )
        kernel_bias = tensor_or_placeholder(read_bias, query)
        grad_query: Tensor | None = None
        state_stride = lse.stride() if delta is None else delta.stride()

        # Fixed stage 2: segmented backward_query computes grad_query directly in query.dtype.
        if need_grad_query:
            query_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_QUERY, target)
            query_tile = query_plan.tile
            query_block_key = query_tile.block_key
            assert query_block_key is not None
            grad_query = empty_attention_gradient(query)
            query_operands = (
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                tensor_or_placeholder(delta, lse),
                upstream,
                grad_query,
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                *query.stride(),
                *key.stride(),
                *value.stride(),
                *_segmented_mask_strides(None if indexed_mask else mask),
                *((0, 0, 0) if read_bias is None else read_bias.stride()),
                *lse.stride(),
                *state_stride,
                *upstream.stride(),
                *grad_query.stride(),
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
                mask_kind,
                pair_bias is not None,
                query_tile.block_query,
                query_block_key,
                query_tile.block_channel,
                packed_groups,
                separate_group_axes,
                precision,
                bias_layout_width,
                mask_layout_width,
                read_bias is not pair_bias,
                _narrow_tiles(query, key, query_tile, compact),
            )
            _launch_segmented(
                masked_attention_tile,
                query_plan,
                query.device,
                kernel._segmented_pair_bias_attention_backward_query,
                query_operands,
                query_config,
                tiles_per_sample=triton.cdiv(
                    query.numel(), problem.num_samples * query_tile.block_query * problem.head_size
                ),
                num_warps=query_tile.num_warps,
                num_stages=query_tile.num_stages,
            )

        # Fixed stage 3: segmented backward_key_value computes grad_key/grad_value directly in key/value.dtype.
        grad_key: Tensor | None = None
        grad_value: Tensor | None = None
        if need_grad_key or need_grad_value:
            key_value_plan = _resolve_segmented_plan(problem, AttentionPhase.BACKWARD_KEY_VALUE, target)
            key_value_tile = key_value_plan.tile
            key_value_block_key = key_value_tile.block_key
            assert key_value_block_key is not None
            grad_key = empty_attention_gradient(key) if need_grad_key else None
            grad_value = empty_attention_gradient(value) if need_grad_value else None
            key_value_operands = (
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                tensor_or_placeholder(delta, lse),
                upstream,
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
                *((0, 0, 0) if read_bias is None else read_bias.stride()),
                *lse.stride(),
                *state_stride,
                *upstream.stride(),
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
                read_bias is not pair_bias,
                _narrow_tiles(query, key, key_value_tile, compact),
            )
            _launch_segmented(
                masked_attention_tile,
                key_value_plan,
                query.device,
                kernel._segmented_pair_bias_attention_backward_key_value,
                key_value_operands,
                key_value_config,
                tiles_per_sample=triton.cdiv(
                    key.numel(), problem.num_samples * key_value_block_key * problem.head_size
                ),
                num_warps=key_value_tile.num_warps,
                num_stages=key_value_tile.num_stages,
            )

        # Fixed stage 4: segmented grad_bias computes all pair-bias gradients directly in pair_bias.dtype.
        if grad_bias is not None:
            assert delta is not None
            assert pair_bias is not None
            # Adjacent heads share cell loads and stores. Feature rows with
            # a partial dot tile need the registers for channel masking.
            paired = read_bias is not pair_bias and problem.head_size % MIN_BLOCK_CHANNEL == 0
            block_heads = 2 if paired else 1
            cell_stride = max(pair_bias.stride(0), grad_bias.stride(0)) if paired else 1
            grad_bias_plan = _resolve_segmented_plan(problem, AttentionPhase.GRAD_BIAS, target, paired_heads=paired)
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
                upstream,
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
                *upstream.stride(),
                *grad_bias.stride(),
                problem.num_samples,
                query.shape[1],
                problem.num_heads,
                mask_groups,
                bias_groups,
                bias_heads,
                problem.head_size,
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
                narrow=_narrow_tiles(query, key, grad_bias_tile, compact, cell_stride),
                block_heads=block_heads,
                value_feature=grad_bias_tile.value_feature,
                packed_groups=packed_groups,
                separate_group_axes=separate_group_axes,
                tiles_per_sample=triton.cdiv(
                    grad_bias.numel(),
                    problem.num_samples * grad_bias_tile.block_query * grad_bias_block_key * block_heads,
                ),
                num_warps=grad_bias_tile.num_warps,
                num_stages=grad_bias_tile.num_stages,
            )

        return (
            attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else grad_query,
            attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else grad_key,
            grad_value,
            grad_bias,
        )
