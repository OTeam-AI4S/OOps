# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import isqrt, prod

import torch
import triton
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.attention.flash.triton import attention_launch_context
from oops.core import TargetDescriptor
from oops.core.math import ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    require_triton_dot_precision,
    shared_memory_budget,
    tensor_or_placeholder,
    unsupported,
)

from . import kernel
from .dispatch import _fuse_value_accumulator, _row_tiles, _sample_grid, _square_tiles
from .kernel import PACKED_BIAS_ALIGNMENT, ROW_ALIGNMENT, SAMPLE_TABLE_WIDTH
from .profiles import tile_table
from .schedule import PROFILED_HEAD_TILE, AttentionTile, TileTable, TriangleAttentionPhase, _channel_tile, _full_width

_OPERATOR = "triangle_attention"
_REDUCE_BLOCK_OUT = 256


def supports_triangle_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
) -> bool:
    empty = statically_known_true(query.numel() == 0)
    return (
        query.is_cuda
        and query.dim() >= 3
        and query.dtype in STANDARD_FLOAT_DTYPES
        and key.shape == query.shape
        and value.shape == query.shape
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and all(
            operand.device == query.device for operand in (key, value, mask, bias, sample_table) if operand is not None
        )
        and query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
        and (mask is None or mask.dtype == torch.bool)
        and (
            bias is None
            or (bias.dtype in (query.dtype, torch.float32) and (empty or query.dim() == 3 or bias.dim() >= 4))
        )
        and sample_table.dtype is torch.int64
        and sample_table.dim() == 3
        and sample_table.shape[2] == SAMPLE_TABLE_WIDTH
    )


def _dense_batch(tensor: Tensor) -> Tensor:
    return tensor.unsqueeze(0) if tensor.ndim == 4 else tensor.flatten(0, -5)


def _kernel_operand(tensor: Tensor) -> Tensor:
    # Raw pointer loads cannot observe logical view bits.
    return tensor.contiguous().resolve_neg().resolve_conj()


def _prepare_bias(bias: Tensor | None, cols: int, shared: bool) -> tuple[Tensor | None, tuple[bool, int, bool]]:
    # The layout describes bias presence, row alignment (elements), and sample-major storage.
    if bias is None:
        return None, (False, 1, False)
    # Match the row alignment known to the kernel, then pad the copy to full tiles.
    if shared and cols % ROW_ALIGNMENT:
        # Uniform nested samples store complete rows along a flattened bias axis.
        if bias.shape[-1] != cols:
            bias = bias.unflatten(-1, (-1, cols))
        pitch = ceil_div(cols, PACKED_BIAS_ALIGNMENT) * PACKED_BIAS_ALIGNMENT
        packed = torch.zeros((*bias.shape[:-1], pitch), device=bias.device, dtype=bias.dtype)[..., :cols]
        packed.copy_(bias)
        return packed, (True, PACKED_BIAS_ALIGNMENT, False)
    return _kernel_operand(bias), (True, 1, False)


def _shared_bias_storage(bias: Tensor, samples: Tensor, heads: int, dtype: torch.dtype) -> Tensor:
    cells = bias.numel() // heads
    # Each row needs at most alignment - 1 extra elements. As in _square_tiles,
    # bound the number of rows from the packed area and the number of samples.
    rows = isqrt(cells * min(cells, samples.shape[0]))
    return bias.new_empty((heads * (cells + (PACKED_BIAS_ALIGNMENT - 1) * rows),), dtype=dtype)


def _copy_shared_bias(
    bias: Tensor, packed: Tensor, samples: Tensor, heads: int, *, transpose: bool = False, unpack: bool = False
) -> None:
    cells = bias.numel() // heads
    block = PACKED_BIAS_ALIGNMENT
    tiles = _square_tiles(cells, samples.shape[0], block, block)
    grid = min(ceil_div(heads * tiles, samples.shape[0]), CUDA_MAX_GRID_X), min(samples.shape[0], CUDA_MAX_GRID_YZ)
    kernel._copy_shared_bias[grid](
        bias, packed, samples, samples.shape[0], heads, transpose, unpack, block, num_warps=4
    )


def _pack_shared_bias(bias: Tensor, samples: Tensor, heads: int, transpose: bool = False) -> Tensor:
    packed = _shared_bias_storage(bias, samples, heads, bias.dtype)
    _copy_shared_bias(bias, packed, samples, heads, transpose=transpose)
    return packed


def _prepare_mask(mask: Tensor | None, query: Tensor, rows: int, cols: int, transposed: bool):
    if mask is None:
        return None, (False, False, False, (), (), 0, 0, False)
    packed = query.ndim == 3
    mask = mask.resolve_neg()
    if not packed:
        mask = mask.expand(*query.shape[:-4], rows, cols)
    if mask.is_contiguous():
        return mask, (transposed, False, False, (), (), 0, 0, False)
    strides = mask.stride()
    max_offset = sum((size - 1) * stride for size, stride in zip(mask.shape, strides, strict=True))
    wide = max(max(strides), max_offset) > INT32_MAX
    if packed:
        prefix = tuple(mask.shape[1:])
        return mask, (transposed, True, True, prefix, strides[1:], strides[0], prod(prefix), wide)
    return mask, (transposed, True, False, tuple(mask.shape[:-2]), strides[:-2], *strides[-2:], wide)


def _wide_indices(query: Tensor, num_samples: int, uniform_cols: int, tile_width: int) -> bool:
    limit = INT32_MAX + 1 - tile_width
    if num_samples > INT32_MAX + 1 - CUDA_MAX_GRID_YZ:
        return True
    if uniform_cols:
        return uniform_cols > limit
    # The packed cells of each nested N-by-N element are part of this total.
    return query.shape[0] > limit * limit


def _phase_tile(
    table: TileTable,
    phase: TriangleAttentionPhase,
    dtype: torch.dtype,
    head_size: int,
    target: TargetDescriptor,
    *,
    columns: int,
    bias_shared_only: bool,
    precision: str = "ieee",
    need_both_kv: bool = False,
) -> AttentionTile:
    tile = table.tile(
        phase,
        dtype,
        head_size,
        shared_memory_budget(target),
        columns=columns,
        aligned=_aligned_rows(columns),
        bias_shared_only=bias_shared_only,
        precision=precision,
        need_both_kv=need_both_kv,
    )
    if tile is None:
        raise unsupported(
            _OPERATOR, f"{phase.value} tile exceeds the target shared-memory budget", dtype=dtype, head_size=head_size
        )
    return tile


def _lse_storage(query: Tensor) -> Tensor:
    rows = 0 if statically_known_true(query.shape[-1] == 0) else prod(query.shape[:-2])
    return torch.empty((rows, query.shape[-2]), device=query.device, dtype=torch.int64)


def _coalesce_axes(axes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for ext, stride in axes:
        if merged and merged[-1][1] == ext * stride:
            prev_ext, _ = merged[-1]
            merged[-1] = (prev_ext * ext, stride)
        else:
            merged.append((ext, stride))
    return merged


def _pack_axis_pairs(axes: list[tuple[int, int]]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    head = axes[:4]
    padded = [(1, 0)] * (4 - len(head)) + head
    scalars = tuple(item for pair in padded for item in pair)
    extra = tuple(axes[4:])
    return scalars, extra


def _launch_reduce_broadcast_axes(src: Tensor, dst_shape: tuple[int, ...], out_dtype: torch.dtype) -> Tensor:
    out_elements = prod(dst_shape)
    if out_elements == 0:
        return torch.empty(dst_shape, dtype=out_dtype, device=src.device)
    if src.numel() == 0:
        return torch.zeros(dst_shape, dtype=out_dtype, device=src.device)
    src = src.resolve_neg().resolve_conj()
    src_shape = tuple(int(dim) for dim in src.shape)
    src_strides = tuple(int(stride) for stride in src.stride())
    padded_dst = (1,) * (len(src_shape) - len(dst_shape)) + tuple(int(dim) for dim in dst_shape)
    kept_axes: list[tuple[int, int]] = []
    red_axes: list[tuple[int, int]] = []
    reduce_elements = 1
    for s_dim, d_dim, s_str in zip(src_shape, padded_dst, src_strides, strict=True):
        if s_dim == 1:
            continue
        if d_dim == 1:
            red_axes.append((s_dim, s_str))
            reduce_elements *= s_dim
        else:
            kept_axes.append((d_dim, s_str))
    kept_scalars, extra_kept = _pack_axis_pairs(_coalesce_axes(kept_axes))
    red_scalars, extra_red = _pack_axis_pairs(_coalesce_axes(red_axes))
    dst = torch.empty(dst_shape, dtype=out_dtype, device=src.device)
    with attention_launch_context(_OPERATOR, src.device, "reduce_broadcast"):
        grid = (ceil_div(out_elements, _REDUCE_BLOCK_OUT),)
        kernel._reduce_broadcast_axes[grid](
            src,
            dst,
            out_elements,
            reduce_elements,
            *kept_scalars,
            *red_scalars,
            EXTRA_KEPT=extra_kept,
            EXTRA_RED=extra_red,
            BLOCK_OUT=_REDUCE_BLOCK_OUT,
            num_warps=4,
            num_stages=1,
        )
    return dst


def _run_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    save_output: bool,
    *,
    table: TileTable | None = None,
) -> tuple[Tensor, Tensor | None, Tensor]:
    lse = _lse_storage(query)
    output, raw = _launch_forward(
        kernel._forward,
        TriangleAttentionPhase.FORWARD,
        query,
        key,
        value,
        mask,
        bias,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
        lse,
        table,
        save_output=save_output,
    )
    return output, raw, lse


def _run_inference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    *,
    table: TileTable | None = None,
) -> Tensor:
    output, _ = _launch_forward(
        kernel._inference,
        TriangleAttentionPhase.INFERENCE,
        query,
        key,
        value,
        mask,
        bias,
        sample_table,
        uniform_groups,
        uniform_cols,
        bias_shared_only,
        qkv_transposed,
        mask_transposed,
        scale,
        precision,
        None,
        table,
    )

    return output


def _launch_forward(
    entry: triton.JITFunction,
    phase: TriangleAttentionPhase,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    lse: Tensor | None,
    table: TileTable | None,
    *,
    save_output: bool = False,
) -> tuple[Tensor, Tensor | None]:
    save_raw = save_output and query.dtype != torch.float32
    if query.numel() == 0:
        raw = torch.empty_like(query, dtype=torch.float32) if save_raw else None
        return torch.empty_like(query), raw
    mask, mask_layout = _prepare_mask(mask, query, uniform_groups, uniform_cols, mask_transposed)
    original_shape = query.shape if query.ndim not in (3, 5) else None
    if original_shape is not None:
        query, key, value = (_dense_batch(tensor) for tensor in (query, key, value))
        bias = None if bias is None else _dense_batch(bias)
    with attention_launch_context(_OPERATOR, query.device, phase.value):
        query, key, value = (_kernel_operand(tensor) for tensor in (query, key, value))
        cell_stride = sample_table.shape[0]
        sample_table = _kernel_operand(sample_table).flatten(0, 1)
        require_triton_dot_precision(_OPERATOR, query.dtype, None, precision)
        num_heads, head_size = query.shape[-2:]
        target = cuda_device_caps(query.device)
        tile = _phase_tile(
            tile_table(target) if table is None else table,
            phase,
            query.dtype,
            head_size,
            target,
            columns=uniform_cols,
            bias_shared_only=bias_shared_only,
            precision=precision,
        )
        num_samples = sample_table.shape[0]
        tiles = _row_tiles(uniform_groups, uniform_cols, query.shape[0], num_samples, tile.block_query)
        grid = _sample_grid(target, tile, num_heads * tiles, num_samples, uniform=uniform_cols > 0)
        bias, bias_layout = _prepare_bias(bias, uniform_cols, bias_shared_only)
        if bias is not None and bias_shared_only and not uniform_cols:
            bias = _pack_shared_bias(bias, sample_table, num_heads)
            bias_layout = (True, PACKED_BIAS_ALIGNMENT, True)
        block_channel = _channel_tile(head_size, query.dtype, shared_memory_budget(target))
        output_dtype = torch.float32 if save_raw else query.dtype
        output = torch.empty_like(query, dtype=output_dtype)
        operands: list[Tensor | None] = [
            query,
            key,
            value,
            tensor_or_placeholder(mask, query),
            tensor_or_placeholder(bias, query),
            output,
        ]
        public = None
        if lse is not None and output_dtype != query.dtype:
            shape = query.shape if original_shape is None else original_shape
            public = torch.empty(shape, dtype=query.dtype, device=query.device)
        if lse is not None:
            operands.extend((public, lse))
        entry[grid](
            *operands,
            sample_table,
            num_samples,
            cell_stride,
            num_heads,
            _resolve_scale(head_size, scale),
            head_size,
            mask is not None,
            bias_layout,
            qkv_transposed,
            mask_layout,
            _aligned_rows(uniform_cols),
            _even_tiles(uniform_cols, tile.block_query, tile.block_key),
            tile.block_query,
            tile.block_key,
            block_channel,
            input_precision=precision,
            fuse_value_accumulator=_fuse_value_accumulator(target, query.dtype, _full_width(head_size)),
            head_major=tile.head_major and bias_shared_only,
            wide_indices=_wide_indices(query, num_samples, uniform_cols, max(tile.block_query, tile.block_key)),
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            maxnreg=tile.maxnreg,
        )
    if original_shape is not None:
        output = output.reshape(original_shape)
    return (output, None) if public is None else (public, output if save_raw else None)


def _run_backward(
    upstream: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    sample_table: Tensor,
    uniform_groups: int,
    uniform_cols: int,
    bias_shared_only: bool,
    qkv_transposed: bool,
    mask_transposed: bool,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    *,
    bias_owner_shape: list[int] | None = None,
    table: TileTable | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if query.numel() == 0:
        zero_bias = None
        if need_grad_bias and bias is not None:
            rank = len(bias_owner_shape) if bias_owner_shape is not None else bias.ndim
            zero_bias = torch.zeros((1,) * rank, dtype=bias.dtype, device=bias.device)
        return (
            torch.zeros_like(query) if need_grad_query else None,
            torch.zeros_like(key) if need_grad_key else None,
            torch.zeros_like(value) if need_grad_value else None,
            zero_bias,
        )
    mask, mask_layout = _prepare_mask(mask, query, uniform_groups, uniform_cols, mask_transposed)
    original_shape = query.shape if query.ndim not in (3, 5) else None
    bias_shape = None if bias is None else bias.shape
    if original_shape is not None:
        query, key, value = (_dense_batch(tensor) for tensor in (query, key, value))
        upstream, output = _dense_batch(upstream), _dense_batch(output)
        bias = None if bias is None else _dense_batch(bias)
    with attention_launch_context(_OPERATOR, query.device, "backward"):
        # A transposed output view can receive a contiguous gradient in logical order.
        upstream_transposed = qkv_transposed
        if upstream.ndim == 5 and not upstream.is_contiguous():
            swapped = upstream.transpose(-4, -3)
            if swapped.is_contiguous():
                upstream = swapped
                upstream_transposed = not qkv_transposed
        upstream = _kernel_operand(upstream.to(query.dtype))
        query, key = _kernel_operand(query), _kernel_operand(key)
        if need_grad_query or need_grad_key or need_grad_bias:
            value, output = _kernel_operand(value), _kernel_operand(output)
        bias, bias_layout = _prepare_bias(bias, uniform_cols, bias_shared_only)
        cell_stride = sample_table.shape[0]
        lse, sample_table = _kernel_operand(lse), _kernel_operand(sample_table).flatten(0, 1)
        num_heads, head_size = query.shape[-2:]
        num_samples = sample_table.shape[0]
        target = cuda_device_caps(query.device)
        if table is None:
            table = tile_table(target)
        effective_scale = _resolve_scale(head_size, scale)
        block_channel = _channel_tile(head_size, query.dtype, shared_memory_budget(target))
        keep_mask = tensor_or_placeholder(mask, query)
        kernel_bias: Tensor | None = tensor_or_placeholder(bias, query)
        need_grad_bias = need_grad_bias and bias is not None
        aligned = _aligned_rows(uniform_cols)
        packed_shared = bias_shared_only and not uniform_cols
        score_layout = (True, PACKED_BIAS_ALIGNMENT, True) if packed_shared else bias_layout
        if packed_shared and need_grad_query:
            assert bias is not None
            kernel_bias = _pack_shared_bias(bias, sample_table, num_heads)
        common = (
            qkv_transposed,
            upstream_transposed,
            mask_layout,
            aligned,
        )

        delta: Tensor | None = None
        if need_grad_query or need_grad_key or need_grad_bias:
            delta = torch.empty_like(lse, dtype=torch.float32)

        grad_query: Tensor | None = None
        if delta is not None:
            tile = _phase_tile(
                table,
                TriangleAttentionPhase.BACKWARD_QUERY,
                query.dtype,
                head_size,
                target,
                columns=uniform_cols,
                bias_shared_only=bias_shared_only,
                precision=precision,
            )
            tiles = _row_tiles(uniform_groups, uniform_cols, query.shape[0], num_samples, tile.block_query)
            grid = _sample_grid(target, tile, num_heads * tiles, num_samples, uniform=uniform_cols > 0)
            grad_query = torch.empty_like(query) if need_grad_query else None
            kernel._backward_query[grid](
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                output,
                delta,
                upstream,
                tensor_or_placeholder(grad_query, query),
                sample_table,
                num_samples,
                cell_stride,
                num_heads,
                effective_scale,
                head_size,
                mask is not None,
                score_layout,
                *common,
                _even_tiles(uniform_cols, tile.block_query, tile.block_key),
                need_grad_query,
                tile.block_query,
                tile.block_key,
                block_channel,
                precision,
                _wide_indices(query, num_samples, uniform_cols, max(tile.block_query, tile.block_key)),
                head_major=tile.head_major and bias_shared_only,
                num_warps=tile.num_warps,
                num_stages=tile.num_stages,
                maxnreg=tile.maxnreg,
            )

        grad_key: Tensor | None = None
        grad_value: Tensor | None = None
        if need_grad_key or need_grad_value:
            tile = _phase_tile(
                table,
                TriangleAttentionPhase.BACKWARD_KEY_VALUE,
                query.dtype,
                head_size,
                target,
                columns=uniform_cols,
                bias_shared_only=bias_shared_only,
                precision=precision,
                need_both_kv=need_grad_key and need_grad_value,
            )
            tiles = _row_tiles(uniform_groups, uniform_cols, query.shape[0], num_samples, tile.block_key)
            grid = _sample_grid(target, tile, num_heads * tiles, num_samples, uniform=uniform_cols > 0)
            key_major = tile.key_major or head_size > PROFILED_HEAD_TILE
            transpose_bias = tile.transpose_bias or (packed_shared and key_major)
            if packed_shared and (transpose_bias or not need_grad_query):
                # Reuse the query layout when possible and release it before a transpose.
                assert bias is not None
                del kernel_bias
                kernel_bias = _pack_shared_bias(bias, sample_table, num_heads, transpose_bias)
            elif tile.transpose_bias:
                # Keep the original row pitch policy when transposing packed bias matrices.
                assert bias is not None and bias_shared_only and key_major
                matrices = bias.view(-1, uniform_cols, uniform_cols)
                kernel_bias, _ = _prepare_bias(matrices.transpose(-2, -1), uniform_cols, bias_shared_only)
            grad_key = torch.empty_like(key) if need_grad_key else None
            grad_value = torch.empty(value.shape, dtype=value.dtype, device=value.device) if need_grad_value else None
            kernel._backward_key_value[grid](
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                tensor_or_placeholder(delta, lse),
                upstream,
                tensor_or_placeholder(grad_key, query),
                tensor_or_placeholder(grad_value, query),
                sample_table,
                num_samples,
                cell_stride,
                num_heads,
                effective_scale,
                head_size,
                mask is not None,
                score_layout,
                *common,
                _even_tiles(uniform_cols, tile.block_query, tile.block_key),
                need_grad_key,
                need_grad_value,
                tile.block_query,
                tile.block_key,
                block_channel,
                precision,
                key_major,
                transpose_bias,
                _wide_indices(query, num_samples, uniform_cols, max(tile.block_query, tile.block_key)),
                head_major=tile.head_major and bias_shared_only,
                num_warps=tile.num_warps,
                num_stages=tile.num_stages,
                maxnreg=tile.maxnreg,
            )

        grad_bias: Tensor | None = None
        if need_grad_bias:
            assert bias is not None and delta is not None
            tile = _phase_tile(
                table,
                TriangleAttentionPhase.BACKWARD_SHARED_BIAS,
                query.dtype,
                head_size,
                target,
                columns=uniform_cols,
                bias_shared_only=bias_shared_only,
                precision=precision,
            )
            even_bias_tiles = _even_tiles(uniform_cols, tile.block_query, tile.block_key)
            if uniform_cols:
                score_tiles = ceil_div(uniform_cols, tile.block_query) * ceil_div(uniform_cols, tile.block_key)
                tiles = num_samples * (1 if bias_shared_only else uniform_groups) * score_tiles
            else:
                # A nonempty sample owns one bias matrix or one per row.
                matrices = num_samples if bias_shared_only else isqrt(num_samples * query.shape[0])
                tiles = _square_tiles(bias.numel() // num_heads, matrices, tile.block_query, tile.block_key)
            grid = _sample_grid(target, tile, num_heads * tiles, num_samples, uniform=uniform_cols > 0)
            grad_bias_dtype = torch.float32 if bias_owner_shape is not None else bias.dtype
            align_grad = packed_shared and tile.align_bias_gradient
            # dBias reads the original bias. Only Q/K/V backward has a private
            # copy to recycle, and broadcast reductions can require a wider dtype.
            if align_grad and (need_grad_query or need_grad_key or need_grad_value) and bias.dtype == grad_bias_dtype:
                grad_bias = kernel_bias
            del kernel_bias
            if grad_bias is None:
                if align_grad:
                    grad_bias = _shared_bias_storage(bias, sample_table, num_heads, grad_bias_dtype)
                else:
                    grad_bias = torch.empty_like(bias, dtype=grad_bias_dtype, memory_format=torch.contiguous_format)
            kernel._backward_shared_bias[grid](
                query,
                key,
                value,
                keep_mask,
                bias,
                lse,
                delta,
                upstream,
                grad_bias,
                sample_table,
                num_samples,
                cell_stride,
                num_heads,
                effective_scale,
                head_size,
                mask is not None,
                bias_layout,
                *common,
                even_bias_tiles,
                PACKED_BIAS_ALIGNMENT if align_grad else 1,
                tile.block_query,
                tile.block_key,
                block_channel,
                not bias_shared_only,
                tile.short_live_bias,
                tile.group_stages,
                tile.query_group_size,
                input_precision=precision,
                wide_indices=_wide_indices(query, num_samples, uniform_cols, max(tile.block_query, tile.block_key)),
                num_warps=tile.num_warps,
                num_stages=tile.num_stages,
                maxnreg=tile.maxnreg,
            )
            if align_grad:
                del delta
                result = torch.empty_like(bias, dtype=grad_bias_dtype, memory_format=torch.contiguous_format)
                _copy_shared_bias(result, grad_bias, sample_table, num_heads, unpack=True)
                grad_bias = result

    if original_shape is not None:
        grad_query, grad_key, grad_value = (
            gradient.reshape(original_shape) if gradient is not None else None
            for gradient in (grad_query, grad_key, grad_value)
        )
    if grad_bias is not None:
        assert bias is not None and bias_shape is not None
        grad_bias = grad_bias.reshape(bias_shape)
        if bias_owner_shape is not None:
            grad_bias = _launch_reduce_broadcast_axes(grad_bias, tuple(bias_owner_shape), bias.dtype)
    return grad_query, grad_key, grad_value, grad_bias


def _resolve_scale(head_size: int, scale: float | None) -> float:
    return float(head_size**-0.5 if scale is None else scale)


def _aligned_rows(uniform_cols: int) -> bool:
    return uniform_cols > 0 and uniform_cols % ROW_ALIGNMENT == 0


def _even_tiles(uniform_cols: int, block_query: int, block_key: int) -> bool:
    return uniform_cols > 0 and uniform_cols % block_query == 0 and uniform_cols % block_key == 0
