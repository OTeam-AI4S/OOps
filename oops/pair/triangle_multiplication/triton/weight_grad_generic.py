# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetDescriptor
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime.cuda import launch_program_tiles
from oops.runtime.weight_gradient import WeightGradientConfig, dense_weight_gradient

from . import kernel
from .descriptor import _tma_operands
from .forward_generic import _gemm_tile
from .profiles import SCHEDULES
from .schedule import TriangleMultiplicationPhase

_TRITON_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def _output_weight_gradient(
    grad_value: Tensor,
    normalized: Tensor,
    weight_dtype: torch.dtype,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
    shared_memory_bytes: int,
) -> Tensor:
    rows = grad_value.flatten(0, -2)
    features = normalized.flatten(0, -2)
    return _project_weight(rows, features, precision, fp16_accumulation, target, shared_memory_bytes).to(weight_dtype)


def _project_weight(
    upstream: Tensor,
    normalized: Tensor,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
    shared_memory_bytes: int,
    *,
    accumulator: Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    rows, outputs = upstream.shape
    inputs = normalized.shape[1]
    tile = _gemm_tile(
        TriangleMultiplicationPhase.WEIGHT_BACKWARD,
        upstream.dtype,
        rows,
        inputs,
        outputs,
        shared_memory_bytes,
        target,
        out_channels=outputs,
        reduction_channels=rows,
        operands=1,
    )
    return dense_weight_gradient(
        upstream,
        normalized,
        input_precision=precision,
        fp16_acc=fp16_accumulation,
        output_dtype=upstream.dtype if output_dtype is None else output_dtype,
        accumulator=accumulator,
        config=WeightGradientConfig(
            tile.block_rows, tile.block_channels, tile.block_reduction, tile.num_warps, tile.num_stages
        ),
    )


def _launch_grad_pair_gemm(
    packed_rows: Tensor,
    projection_weights: Sequence[Tensor],
    output_gate_weight: Tensor,
    pair_shape: Sequence[int],
    hidden_size: int,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
    shared_memory_bytes: int,
    *,
    destination: Tensor | None = None,
    output_layout: tuple[int, int] | None = None,
) -> Tensor:
    num_rows, packed_width = int(packed_rows.shape[0]), int(packed_rows.shape[1])
    pair_size = int(pair_shape[-1])
    grad_pair = (
        torch.empty(pair_shape, device=packed_rows.device, dtype=packed_rows.dtype)
        if destination is None
        else destination
    )
    if grad_pair.numel() == 0:
        return grad_pair
    tile = _gemm_tile(
        TriangleMultiplicationPhase.GRAD_PAIR,
        packed_rows.dtype,
        num_rows,
        pair_size,
        hidden_size,
        shared_memory_bytes,
        target,
        out_channels=pair_size,
        reduction_channels=packed_width,
        operands=1,
    )
    # Pack the small weights in the native order required by the load instruction.
    grad_desc = weight_desc = None
    if _tma_operands(packed_rows, *projection_weights, output_gate_weight):
        weights = torch.cat([w.T for w in (*projection_weights, output_gate_weight)], dim=1)
        grad_desc = TensorDescriptor.from_tensor(packed_rows, [tile.block_rows, tile.block_reduction])
        weight_desc = TensorDescriptor.from_tensor(weights, [tile.block_channels, tile.block_reduction])
    else:
        weights = torch.cat((*projection_weights, output_gate_weight))
    launch_program_tiles(
        kernel._grad_pair_gemm,
        ceil_div(num_rows, tile.block_rows) * ceil_div(pair_size, tile.block_channels),
        packed_rows,
        weights,
        grad_pair,
        num_rows,
        pair_size,
        packed_width,
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        precision,
        fp16_accumulation,
        output_layout=None if grad_pair.is_contiguous() else output_layout,
        grad_desc=grad_desc,
        weight_desc=weight_desc,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return grad_pair


def _launch_packed_weight_gradients(
    packed_rows: Tensor,
    pair_rows: Tensor,
    weight_demands: tuple[bool, ...],
    starts: tuple[int, ...],
    widths: tuple[int, ...],
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
    shared_memory_bytes: int,
    *,
    partials: dict[int, Tensor] | None = None,
    finish: bool = True,
) -> list[Tensor | None]:
    gradients: list[Tensor | None] = [None] * 5
    for slots, first, stop in _demanded_slot_runs(weight_demands, starts, widths):
        block = _project_weight(
            packed_rows[:, first:stop],
            pair_rows,
            precision,
            fp16_accumulation,
            target,
            shared_memory_bytes,
            accumulator=None if partials is None else partials.get(first),
            output_dtype=torch.float32 if not finish or (partials is not None and first in partials) else None,
        )
        if not finish:
            assert partials is not None
            partials[first] = block
            continue
        for idx, grad in zip(slots, block.split([widths[i] for i in slots]), strict=True):
            # Each custom-op output must own its storage.
            gradients[idx] = grad.to(packed_rows.dtype, copy=True)
    return gradients


def _compute_packed_bias_gradients(
    packed_rows: Tensor,
    bias_demands: tuple[bool, ...],
    starts: tuple[int, ...],
    widths: tuple[int, ...],
    slots: tuple[Tensor | None, ...],
    target: TargetDescriptor,
    *,
    partials: dict[int, Tensor] | None = None,
    finish: bool = True,
) -> list[Tensor | None]:
    bias_gradients: list[Tensor | None] = [None] * 5
    for indices, first, last in _demanded_slot_runs(bias_demands, starts, widths):
        sums = _column_sums(packed_rows[:, first:last], torch.float32, target)
        if partials is not None and first in partials:
            sums = partials[first].add_(sums)
        if not finish:
            assert partials is not None
            partials[first] = sums
            continue
        for index in indices:
            bias = slots[index]
            assert bias is not None
            start = starts[index] - first
            bias_gradients[index] = sums[start : start + widths[index]].to(bias.dtype, copy=True)
    return bias_gradients


def _demanded_slot_runs(
    demanded: tuple[bool, ...], starts: tuple[int, ...], widths: tuple[int, ...]
) -> list[tuple[list[int], int, int]]:
    runs: list[tuple[list[int], int, int]] = []
    for index, needed in enumerate(demanded):
        if not needed:
            continue
        start, stop = starts[index], starts[index] + widths[index]
        if runs and runs[-1][2] == start:
            indices, first, _ = runs[-1]
            indices.append(index)
            runs[-1] = (indices, first, stop)
        else:
            runs.append(([index], start, stop))
    return runs


def _column_sums(matrix: Tensor, out_dtype: torch.dtype, target: TargetDescriptor) -> Tensor:
    matrix = matrix.reshape(-1, matrix.shape[-1]) if matrix.dim() != 2 else matrix
    rows, width = int(matrix.shape[0]), int(matrix.shape[1])
    output = torch.empty((width,), device=matrix.device, dtype=out_dtype)
    if width == 0:
        return output
    if rows == 0:
        output.zero_()
        return output
    tile = SCHEDULES.resolve_column_sum(matrix.dtype, rows, width, target)
    partitions = max(1, min(ceil_div(rows, tile.block_rows), tile.max_partitions))
    partials = torch.empty((partitions, width), device=matrix.device, dtype=torch.float32)
    kernel._column_sum_partial.run(
        matrix,
        partials,
        rows,
        width,
        matrix.stride(0),
        partitions,
        tile.block_rows,
        tile.block_columns,
        num_warps=tile.num_warps,
        grid=(ceil_div(width, tile.block_columns), partitions),
        warmup=False,
    )
    _reduce_partials(partials, output, target=target, round_dtype=None)
    return output


def _reduce_partials(
    partials: Tensor,
    output: Tensor,
    *,
    target: TargetDescriptor,
    round_dtype: torch.dtype | None,
    fp16_accumulation: bool = False,
    accumulate: bool = False,
) -> None:
    if output.numel() == 0:
        return
    num_splits = int(partials.shape[0])
    total_elements = output.numel()
    tile = SCHEDULES.resolve_partial_reduction(output.dtype, num_splits, total_elements, target)
    block_splits = min(tile.block_splits, max(1, next_power_of_two(num_splits)))
    block_columns = tile.block_columns * max(1, tile.block_splits // block_splits)
    round_tl = None if round_dtype is None else _TRITON_DTYPES[round_dtype]
    launch_program_tiles(
        kernel._partial_sum_reduce,
        ceil_div(total_elements, block_columns),
        partials.reshape(num_splits, total_elements),
        output.reshape(total_elements),
        num_splits,
        total_elements,
        round_tl,
        fp16_accumulation,
        accumulate,
        block_columns,
        block_splits,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
