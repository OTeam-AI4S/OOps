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

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor

from oops.core import TargetDescriptor
from oops.core._math import _ceil_div
from oops.runtime import (
    MIN_DOT_BLOCK,
    cuda_device_caps,
    cuda_device_context,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    resolve_neg_preserving_broadcast,
    shared_memory_budget,
    tensor_or_placeholder,
    unsupported,
)
from oops.runtime.cuda import launch_program_tiles
from oops.runtime.operands import _kernel_operand

from . import kernel
from .profiles import SCHEDULES
from .schedule import GemmTile, TriangleMultiplicationPhase

_OPERATOR = "triangle_multiplication"


def _forward(
    normalized_pair: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    mask: Tensor | None,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    sample_row_offsets: Tensor | None,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    retain_combined: bool,
    *,
    output_shape: Sequence[int] = (),
    packed_rank: int = 0,
) -> tuple[Tensor, Tensor | None]:
    with cuda_device_context(normalized_pair.device):
        if guard_native_matmul_state:
            require_native_matmul_precision_state(_OPERATOR, native_matmul_state)
        groups, positions, pair_size = normalized_pair.shape
        shape = output_shape if packed_rank else normalized_pair.shape
        hidden_size = left_value_weight.shape[0]
        if normalized_pair.numel() == 0:
            extent = positions if pair_size else 0
            saved_combined = normalized_pair.new_empty((groups, hidden_size, extent)) if retain_combined else None
            return normalized_pair.new_empty(shape), saved_combined
        normalized_pair = _kernel_operand(normalized_pair)
        left_value_weight = _kernel_operand(left_value_weight)
        left_gate_weight = _kernel_operand(left_gate_weight)
        right_value_weight = _kernel_operand(right_value_weight)
        right_gate_weight = _kernel_operand(right_gate_weight)
        output_norm_weight = _kernel_operand(output_norm_weight)
        output_norm_bias = _kernel_operand(output_norm_bias)
        output_weight = _kernel_operand(output_weight)
        output_gate_weight = _kernel_operand(output_gate_weight)
        if mask is not None:
            mask = resolve_neg_preserving_broadcast(mask)
        if left_value_bias is not None:
            left_value_bias = _kernel_operand(left_value_bias)
        if left_gate_bias is not None:
            left_gate_bias = _kernel_operand(left_gate_bias)
        if right_value_bias is not None:
            right_value_bias = _kernel_operand(right_value_bias)
        if right_gate_bias is not None:
            right_gate_bias = _kernel_operand(right_gate_bias)
        if output_bias is not None:
            output_bias = _kernel_operand(output_bias)
        if output_gate_bias is not None:
            output_gate_bias = _kernel_operand(output_gate_bias)
        target = cuda_device_caps(normalized_pair.device)
        budget = shared_memory_budget(target)
        fp16_accumulation = normalized_pair.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(
            native_matmul_state
        )
        output_tile = _gemm_tile(
            TriangleMultiplicationPhase.OUTPUT_FORWARD,
            normalized_pair.dtype,
            groups * positions,
            pair_size,
            hidden_size,
            budget,
            target,
        )
        if hidden_size:
            projection_weights = (left_value_weight, left_gate_weight, right_value_weight, right_gate_weight)
            projection_biases = (left_value_bias, left_gate_bias, right_value_bias, right_gate_bias)
            factors = _gated_projection(
                normalized_pair,
                mask,
                projection_weights,
                projection_biases,
                target,
                budget,
                precision,
                fp16_accumulation,
                row_layout=_factor_layout(num_tokens, sample_row_offsets),
            )
            combined = _combine(
                factors,
                sample_row_offsets,
                direction,
                num_tokens,
                precision,
                fp16_accumulation,
                target,
            )
            del factors
            normalized, _mean, _rstd = _channel_major_layer_norm(
                combined,
                output_norm_weight,
                output_norm_bias,
                eps,
                pair_size,
                target,
                write_statistics=False,
            )
            del _mean, _rstd
        else:
            normalized = combined = normalized_pair.new_empty((groups, 0, positions))
        saved_combined = combined if retain_combined else None
        del combined
        output = _gated_output(
            normalized,
            normalized_pair,
            output_weight,
            output_gate_weight,
            output_bias,
            output_gate_bias,
            output_tile,
            precision,
            fp16_accumulation,
            shape,
            prod(shape[:packed_rank]) if 0 < packed_rank < len(shape) - 1 else None,
        )
        return output, saved_combined


def _gemm_tile(
    phase: TriangleMultiplicationPhase,
    dtype: torch.dtype,
    num_rows: int,
    pair_size: int,
    hidden_size: int,
    shared_memory_bytes: int,
    target: TargetDescriptor,
    *,
    out_channels: int | None = None,
    reduction_channels: int | None = None,
    operands: int = 2,
) -> GemmTile:
    tile = SCHEDULES.resolve_gemm(
        phase,
        dtype,
        num_rows,
        pair_size,
        hidden_size,
        shared_memory_bytes,
        out_channels=out_channels,
        reduction_channels=reduction_channels,
        operands=operands,
        target=target,
    )
    if tile is None:
        raise unsupported(_OPERATOR, "requires a launchable tile", phase=phase.value)
    return tile


def _mask_layout(mask: Tensor | None) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if mask is None or mask.is_contiguous():
        return 0, (), ()
    return mask.shape[-1], tuple(mask.shape[:-1]), mask.stride()


def _factor_layout(num_tokens: int, sample_row_offsets: Tensor | None) -> tuple[int, int] | None:
    if sample_row_offsets is not None or not num_tokens:
        return None
    alignment = min(num_tokens, MIN_DOT_BLOCK)
    stride = _ceil_div(num_tokens, alignment) * alignment
    return (num_tokens, stride) if stride != num_tokens else None


def _gated_projection(
    normalized_pair: Tensor,
    mask: Tensor | None,
    weights: Sequence[Tensor],
    biases: Sequence[Tensor | None],
    target: TargetDescriptor,
    shared_memory_bytes: int,
    precision: str,
    fp16_accumulation: bool,
    *,
    need_left: bool = True,
    need_right: bool = True,
    channel_major: bool = True,
    row_layout: tuple[int, int] | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    num_groups, num_positions, pair_size = normalized_pair.shape
    hidden_size = weights[0].shape[0]
    factor_count = int(need_left) + int(need_right)
    tile = _gemm_tile(
        TriangleMultiplicationPhase.PROJECTION_FORWARD,
        normalized_pair.dtype,
        num_groups * num_positions * factor_count,
        pair_size,
        hidden_size,
        shared_memory_bytes,
        target,
    )
    row_blocks = _ceil_div(num_positions, tile.block_rows)
    channel_blocks = _ceil_div(hidden_size, tile.block_channels)
    factor_positions = num_positions if row_layout is None else prod(row_layout)
    factor_shape = (
        (num_groups, hidden_size, factor_positions) if channel_major else (num_groups, num_positions, hidden_size)
    )
    left_factor = normalized_pair.new_empty(factor_shape) if need_left else None
    right_factor = normalized_pair.new_empty(factor_shape) if need_right else None
    mask_positions, mask_prefix, mask_strides = _mask_layout(mask)
    launch_program_tiles(
        kernel._gated_projection_forward,
        num_groups * row_blocks * factor_count * channel_blocks,
        normalized_pair,
        *weights,
        *(tensor_or_placeholder(bias, normalized_pair) for bias in biases),
        tensor_or_placeholder(mask, normalized_pair),
        tensor_or_placeholder(left_factor, normalized_pair),
        tensor_or_placeholder(right_factor, normalized_pair),
        num_groups,
        num_positions,
        pair_size,
        hidden_size,
        row_blocks,
        channel_blocks,
        mask_positions,
        mask is not None,
        need_left,
        need_right,
        *(bias is not None for bias in biases),
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        input_precision=precision,
        fp16_accumulation=fp16_accumulation,
        mask_prefix=mask_prefix,
        mask_strides=mask_strides,
        share_activation=tile.share_activation,
        channel_major=channel_major,
        row_layout=row_layout,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return left_factor, right_factor


def _channel_major_layer_norm(
    combined: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    pair_size: int,
    target: TargetDescriptor,
    *,
    write_statistics: bool,
    write_normalized: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    num_groups, hidden_size, num_positions = combined.shape
    normalized = combined.new_empty((num_groups, num_positions, hidden_size)) if write_normalized else combined
    if write_statistics:
        mean = torch.empty((num_groups * num_positions,), device=combined.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
    else:
        mean = rstd = combined
    if not write_statistics and not write_normalized:
        return normalized, mean, rstd
    tile = SCHEDULES.resolve_layer_norm_forward(
        combined.dtype, num_groups, num_positions, pair_size, hidden_size, target=target
    )
    block_rows = tile.block_rows(hidden_size)
    block_hidden = tile.block_hidden(hidden_size, block_rows)
    if block_hidden < hidden_size:
        block_hidden = min(block_hidden, tile.max_streamed_channels)
    row_blocks = _ceil_div(num_positions, block_rows)
    launch_program_tiles(
        kernel._channel_major_layer_norm,
        num_groups * row_blocks,
        combined,
        weight,
        bias,
        normalized,
        mean,
        rstd,
        num_positions,
        hidden_size,
        row_blocks,
        eps,
        write_statistics,
        write_normalized,
        block_rows,
        block_hidden,
        hidden_size > block_hidden,
        num_warps=tile.num_warps,
    )
    return normalized, mean, rstd


def _gated_output(
    normalized: Tensor,
    normalized_pair: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    tile: GemmTile,
    precision: str,
    fp16_accumulation: bool,
    shape: Sequence[int],
    packed_cells: int | None,
) -> Tensor:
    num_groups, num_positions, pair_size = normalized_pair.shape
    hidden_size = output_weight.shape[1]
    row_blocks = _ceil_div(num_positions, tile.block_rows)
    channel_blocks = _ceil_div(pair_size, tile.block_channels)
    output = torch.empty(shape, device=normalized.device, dtype=normalized.dtype)
    launch_program_tiles(
        kernel._gated_output_forward,
        num_groups * row_blocks * channel_blocks,
        normalized,
        normalized_pair,
        output_weight,
        output_gate_weight,
        tensor_or_placeholder(output_bias, normalized_pair),
        tensor_or_placeholder(output_gate_bias, normalized_pair),
        output,
        num_positions,
        pair_size,
        hidden_size,
        row_blocks,
        channel_blocks,
        output_bias is not None,
        output_gate_bias is not None,
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        input_precision=precision,
        fp16_accumulation=fp16_accumulation,
        packed_cells=packed_cells,
        packed_samples=None if packed_cells is None else num_positions // packed_cells,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return output


def _combine(
    factors: tuple[Tensor | None, Tensor | None],
    sample_row_offsets: Tensor | None,
    direction: str,
    num_tokens: int,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
) -> Tensor:
    left, right = factors
    assert left is not None and right is not None
    positions = left.shape[-1] if sample_row_offsets is not None else num_tokens * num_tokens
    combined = left.new_empty((*left.shape[:-1], positions))
    _launch_triangle_contraction(
        left,
        right,
        sample_row_offsets,
        combined,
        num_tokens=num_tokens,
        phase=TriangleMultiplicationPhase.CONTRACTION_FORWARD,
        transpose_left=direction == "incoming",
        transpose_right=direction == "outgoing",
        precision=precision,
        fp16_accumulation=fp16_accumulation,
        target=target,
    )
    return combined


def _launch_triangle_contraction(
    left: Tensor,
    right: Tensor,
    sample_row_offsets: Tensor | None,
    output: Tensor,
    *,
    num_tokens: int,
    phase: TriangleMultiplicationPhase,
    transpose_left: bool,
    transpose_right: bool,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
) -> None:
    if output.numel() == 0:
        return
    num_groups, hidden_size, total_positions = left.shape
    has_offsets = sample_row_offsets is not None
    tile = SCHEDULES.resolve_contraction(
        phase,
        left.dtype,
        num_groups * hidden_size,
        1 if has_offsets else num_tokens,
        total_positions,
        shared_memory_budget(target),
        segmented=has_offsets,
        target=target,
    )
    if tile is None:
        raise unsupported(_OPERATOR, "requires a launchable tile", phase=phase.value)
    if has_offsets:
        assert sample_row_offsets is not None
        offsets = _kernel_operand(sample_row_offsets)
        num_samples = offsets.shape[0] - 1
        total_segments = max(1, num_tokens) * num_samples
        num_programs = _persistent_programs(target, tile.programs_per_multiprocessor)
        kernel._triangle_contraction.run(
            left,
            right,
            offsets,
            output,
            num_samples,
            total_segments,
            total_positions,
            hidden_size,
            num_programs,
            True,
            transpose_left,
            transpose_right,
            tile.block_rows,
            tile.block_columns,
            tile.block_reduction,
            input_precision=precision,
            fp16_accumulation=fp16_accumulation,
            program_start=None,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            grid=(num_programs,),
            warmup=False,
        )
    else:
        tiles_per_matrix = _ceil_div(num_tokens, tile.block_rows) * _ceil_div(num_tokens, tile.block_columns)
        total_tiles = num_groups * hidden_size * tiles_per_matrix
        launch_program_tiles(
            kernel._triangle_contraction,
            total_tiles,
            left,
            right,
            left,
            output,
            0,
            num_tokens,
            total_positions,
            hidden_size,
            total_tiles,
            False,
            transpose_left,
            transpose_right,
            tile.block_rows,
            tile.block_columns,
            tile.block_reduction,
            input_precision=precision,
            fp16_accumulation=fp16_accumulation,
            input_stride=total_positions // num_tokens,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
        )


def _persistent_programs(target: TargetDescriptor, programs_per_multiprocessor: int) -> int:
    multiprocessors = target.resources.multiprocessor_count
    if multiprocessors is None:
        raise RuntimeError("triangle multiplication persistent kernels need the target multiprocessor count")
    return multiprocessors * programs_per_multiprocessor


def _launch_transpose_segmented_mask(mask: Tensor, sample_row_offsets: Tensor) -> Tensor:
    with cuda_device_context(mask.device):
        output = torch.empty(mask.shape, device=mask.device, dtype=mask.dtype)
        if output.numel() == 0:
            return output
        positions = int(mask.shape[-1])
        num_groups = output.numel() // positions
        negate_bits = mask.is_neg()
        raw_mask = torch._neg_view(mask) if negate_bits else mask
        if raw_mask.is_contiguous():
            mask_prefix: tuple[int, ...] = ()
            mask_strides: tuple[int, ...] = ()
        else:
            mask_prefix = tuple(int(s) for s in raw_mask.shape[:-1])
            mask_strides = tuple(int(s) for s in raw_mask.stride())
        offsets = _kernel_operand(sample_row_offsets)
        target = cuda_device_caps(mask.device)
        num_programs = _persistent_programs(target, 2)
        kernel._transpose_segmented_mask.run(
            raw_mask,
            offsets,
            output,
            num_groups,
            offsets.shape[0] - 1,
            positions,
            mask_prefix=mask_prefix,
            mask_strides=mask_strides,
            negate_bits=negate_bits,
            num_programs=num_programs,
            block_cells=256,
            num_warps=4,
            grid=(num_programs,),
            warmup=False,
        )
        return output
