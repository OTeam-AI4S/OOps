# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import torch
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    is_compiling,
    is_tracing,
    supported_triton_dot_precision,
    tensors_share_device,
)
from oops.runtime.cuda import launch_program_tiles

from ..layout import _broadcast_prefix
from . import kernel
from .packed_layout import PackedPanel
from .profiles import SCHEDULES
from .schedule import WeightsPlan, WeightsProblem


def _sparse_gate_forward(averaged: Tensor, gate_logits: Tensor) -> Tensor:
    averaged = (averaged.resolve_neg() if averaged.is_neg() else averaged).contiguous()
    gate_logits = (gate_logits.resolve_neg() if gate_logits.is_neg() else gate_logits).contiguous()
    output = torch.empty_like(averaged)
    elements = output.numel()
    if elements == 0:
        return output
    block = 1024
    launch_program_tiles(
        kernel._sparse_gate_forward,
        ceil_div(elements, block),
        averaged,
        gate_logits,
        output,
        elements,
        output.dtype is torch.float64,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def _sparse_gate_backward(
    gate_logits: Tensor,
    averaged: Tensor,
    upstream: Tensor | None,
    *,
    need_gated: bool,
    need_d_gate: bool,
    need_d_avg: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not (need_gated or need_d_gate or need_d_avg):
        return None, None, None
    gate_logits = (gate_logits.resolve_neg() if gate_logits.is_neg() else gate_logits).contiguous()
    averaged = (averaged.resolve_neg() if averaged.is_neg() else averaged).contiguous()
    if upstream is not None:
        upstream = (upstream.resolve_neg() if upstream.is_neg() else upstream).contiguous()
    gated = torch.empty_like(gate_logits) if need_gated else None
    d_gate = torch.empty_like(gate_logits) if need_d_gate else None
    d_avg = torch.empty_like(gate_logits) if need_d_avg else None
    elements = gate_logits.numel()
    if elements:
        block = 1024
        launch_program_tiles(
            kernel._sparse_gate_backward,
            ceil_div(elements, block),
            gate_logits,
            averaged,
            gate_logits if upstream is None else upstream,
            gate_logits if gated is None else gated,
            gate_logits if d_gate is None else d_gate,
            gate_logits if d_avg is None else d_avg,
            elements,
            gate_logits.dtype is torch.float64,
            need_gated,
            need_d_gate,
            need_d_avg,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return gated, d_gate, d_avg


def _gate_output(
    normalized: Tensor,
    averaged: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    input_precision: str,
    destination: Tensor | None,
    *,
    row_tiles: tuple[int, int, int],
    panel: PackedPanel | None = None,
) -> Tensor:
    shape = normalized.shape[:-1]
    source = averaged if panel is not None or averaged.ndim > normalized.ndim else None
    if panel is not None or (source is not None and not source.is_contiguous()):
        averaged = torch.empty((math.prod(shape), gate_weight.shape[0]), device=averaged.device, dtype=averaged.dtype)
    else:
        averaged = averaged.reshape(math.prod(shape), gate_weight.shape[0])
    normalized = normalized.flatten(0, -2)
    gate_rows, output_rows, coordinate_sequences = row_tiles
    _project_rows(
        normalized,
        gate_weight,
        averaged,
        input_precision,
        apply_gate=True,
        block_rows=gate_rows,
        coordinate_sequences=coordinate_sequences,
        average=source,
        panel=panel,
    )
    output_channels = output_weight.shape[0]
    output = normalized.new_empty((*shape, output_channels)) if destination is None else destination
    _project_rows(averaged, output_weight, output, input_precision, apply_gate=False, block_rows=output_rows)
    return output


def weighted_average_softmax_weights(
    logits: Tensor,
    mask: Tensor | None,
    out_dtype: torch.dtype,
    storage_tokens: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
    *,
    panel: PackedPanel | None = None,
) -> Tensor:
    logits = logits.resolve_neg()
    if panel is None:
        tokens, heads = logits.shape[-2:]
        prefix = _broadcast_prefix(tuple(logits.shape[:-3]), () if mask is None else tuple(mask.shape[:-2]))
        if tuple(logits.shape[:-3]) != tuple(prefix):
            logits = logits.expand(*prefix, tokens, tokens, heads)
        if mask is not None:
            mask = mask.resolve_neg()
            if tuple(mask.shape) != (*prefix, tokens, tokens):
                mask = mask.expand(*prefix, tokens, tokens)
        batch = math.prod(prefix)
        plan = _resolve_weights_plan(logits, batch, storage_tokens, heads)
        weights = torch.empty((batch, heads, storage_tokens, storage_tokens), device=logits.device, dtype=out_dtype)
        mask_strides = (0,) * len(prefix) if mask is None else tuple(mask.stride()[:-2])
        logits_prefix = tuple(logits.stride()[:-3])
        logits_steps = logits.stride()[-3:]
        mask_steps = (0, 0) if mask is None else mask.stride()[-2:]
        weight_steps = weights.stride()
    else:
        # The segment table supplies per-matrix row and head strides.
        plan = panel.weights
        tokens, heads = panel.tokens, panel.heads
        prefix = logits_prefix = mask_strides = ()
        logits_steps = (0, panel.pair_stride, 1)
        mask_steps = (0, panel.mask_stride)
        weight_steps = (0, 0, 0, 1)
        weights = logits.new_empty((panel.probabilities,), dtype=out_dtype)
    kernel._weighted_average_weights.run(
        logits,
        logits if mask is None else mask,
        weights,
        tuple(prefix),
        logits_prefix,
        *logits_steps,
        mask_strides,
        *mask_steps,
        *weight_steps,
        tokens,
        storage_tokens,
        heads,
        plan.logical_rows,
        plan.head_blocks,
        panel is not None or storage_tokens != tokens,
        int(mask is not None),
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
        plan.block_rows,
        plan.block_keys,
        plan.block_heads,
        *(() if panel is None else panel.softmax_layout()),
        num_warps=plan.num_warps,
        grid=plan.grid,
        warmup=False,
    )
    return weights if panel is not None else weights.reshape(*prefix, heads, storage_tokens, storage_tokens)


def _dense_softmax_backward(
    probabilities: Tensor,
    upstream: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    out_dtype: torch.dtype,
    *,
    transpose_output: bool,
    output: Tensor | None = None,
    panel: PackedPanel | None = None,
) -> Tensor:
    if panel is None:
        prefix = tuple(probabilities.shape[:-3])
        heads, storage_tokens = probabilities.shape[-3:-1]
        tokens = logits.shape[-2]
        probabilities = probabilities.resolve_neg().contiguous()
        upstream = upstream.resolve_neg().contiguous()
        if probabilities.ndim != 4:
            probabilities = probabilities.reshape(-1, heads, storage_tokens, storage_tokens)
            upstream = upstream.reshape_as(probabilities)
        batch = probabilities.shape[0]
        plan = _resolve_weights_plan(logits, batch, tokens, heads)
        shared = (*prefix, tokens, tokens, heads) != tuple(logits.shape)
        if output is None:
            output = torch.empty(
                (*prefix, tokens, tokens, heads), device=logits.device, dtype=torch.float32 if shared else out_dtype
            )
        if mask is not None:
            mask = mask.resolve_neg()
            if tuple(mask.shape) != (*prefix, tokens, tokens):
                mask = mask.expand(*prefix, tokens, tokens)
        row_stride, key_stride = output.stride()[-3:-1]
        if transpose_output:
            row_stride, key_stride = key_stride, row_stride
        mask_prefix = (0,) * len(prefix) if mask is None else tuple(mask.stride()[:-2])
        mask_steps = (0, 0) if mask is None else mask.stride()[-2:]
        probability_steps, upstream_steps = probabilities.stride(), upstream.stride()
    else:
        assert output is not None
        plan = panel.weights
        tokens, heads = panel.tokens, panel.heads
        shared = False
        row_stride, key_stride = 0, panel.pair_stride
        prefix = mask_prefix = ()
        mask_steps = (0, panel.mask_stride)
        probability_steps = upstream_steps = (0, 0, 0, 1)
    kernel._weighted_average_softmax_backward.run(
        probabilities,
        upstream,
        output,
        output if mask is None else mask,
        *probability_steps,
        *upstream_steps,
        row_stride,
        key_stride,
        prefix,
        mask_prefix,
        *mask_steps,
        tokens,
        heads,
        plan.logical_rows,
        plan.head_blocks,
        mask is not None,
        plan.block_rows,
        plan.block_keys,
        plan.block_heads,
        *(() if panel is None else panel.softmax_layout()),
        num_warps=plan.num_warps,
        enable_fp_fusion=False,
        grid=plan.grid,
        warmup=False,
    )
    return output.sum_to_size(logits.shape).to(out_dtype) if shared else output


def supports_segmented_pair_weighted_average(
    normalized: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    num_heads: int,
) -> bool:
    supported = (
        normalized.is_cuda
        and logits.is_cuda
        and tensors_share_device(
            normalized,
            logits,
            mask,
            value_weight,
            gate_weight,
            output_weight,
        )
        and normalized.dim() == 2
        and logits.dim() == 2
        and normalized.dtype in STANDARD_FLOAT_DTYPES
        and logits.dtype in STANDARD_FLOAT_DTYPES
        and all(weight.dtype in STANDARD_FLOAT_DTYPES for weight in (value_weight, gate_weight, output_weight))
        and logits.is_contiguous()
        and all(weight.layout is torch.strided for weight in (value_weight, gate_weight, output_weight))
        and normalized.shape[1] > 0
        and num_heads > 0
        and logits.shape[1] == num_heads
        and msa_sizes_cpu.device.type == "cpu"
        and msa_sizes_cpu.dtype is torch.int64
        and msa_sizes_cpu.dim() == 2
        and (mask is None or (mask.is_cuda and mask.dim() >= 1))
    )
    if not supported:
        return False
    valid_batch = (msa_sizes_cpu.shape[0] > 0) | (normalized.shape[0] == 0)
    if is_compiling() or isinstance(valid_batch, torch.SymBool):
        torch._check(valid_batch)
    elif not valid_batch:
        return False
    if is_compiling() or isinstance(value_weight.shape[0], torch.SymInt):
        torch._check(value_weight.shape[0] % num_heads == 0)
    elif value_weight.shape[0] % num_heads:
        return False
    if mask is not None:
        if is_tracing(normalized, logits, mask):
            torch._check(mask.numel() == logits.shape[0])
        elif mask.numel() != logits.shape[0]:
            return False
    return True


def _resolve_weights_plan(logits: Tensor, batch: int, tokens: int, heads: int) -> WeightsPlan:
    problem = WeightsProblem(batch, tokens, heads)
    return SCHEDULES.resolve_weights(problem, target=cuda_device_caps(logits.device))


def _projection_block_sequences(average: Tensor, block_rows: int, limit: int) -> int:
    seqs, tokens = average.shape[-4:-2]
    block_seqs = min(limit, block_rows, next_power_of_two(seqs))
    # For a token-major MSA the two coordinates are exchanged. Fill contiguous
    # positions first, then use any remaining lanes for the strided coordinate.
    if average.stride(-3) < average.stride(-4):
        block_seqs = min(block_seqs, max(1, block_rows // next_power_of_two(tokens)))
    return block_seqs


def _projection_resources(
    rows: int,
    channels: int,
    width: int,
    dtype: torch.dtype,
    apply_gate: bool,
    block_rows: int,
) -> tuple[int, int, int]:
    block_width = max(16, min(64, next_power_of_two(width)))
    reduction_cap = 128 if apply_gate and dtype in HALF_DTYPES else 64
    block_channels = max(16, min(reduction_cap, next_power_of_two(channels)))
    programs = ceil_div(rows, block_rows) * ceil_div(width, block_width)
    return block_width, block_channels, programs


def _project_rows(
    x: Tensor,
    weight: Tensor,
    output: Tensor,
    input_precision: str,
    *,
    apply_gate: bool,
    block_rows: int,
    coordinate_sequences: int = 8,
    average: Tensor | None = None,
    output_keyed: bool = False,
    panel: PackedPanel | None = None,
) -> None:
    x = (x.resolve_neg() if x.is_neg() else x).contiguous()
    weight = weight.resolve_neg()
    rows, channels = x.shape
    width = weight.shape[0]
    effective_precision = supported_triton_dot_precision(input_precision, cuda_device_caps(x.device))
    block_width, block_channels, programs = _projection_resources(
        rows, channels, width, x.dtype, apply_gate or output_keyed, block_rows
    )
    grid: tuple[int, ...] = (min(programs, CUDA_MAX_GRID_X),)
    schedule = 0
    block_seqs = 1
    degree = 1
    feature_stride = 0
    geometry: tuple[int, int, int, tuple[int, ...], tuple[int, ...], int, int, int] = (0, 0, 0, (), (), 0, 0, 0)
    if panel is not None:
        rows = panel.projection_tiles
        degree = panel.degree
        block_seqs = panel.block_seqs
        geometry = (0, 0, panel.table.shape[0], (), (), 0, 0, 0)
        grid = (min(rows * ceil_div(width, block_width), CUDA_MAX_GRID_X),)
    elif average is not None:
        assert output_keyed or apply_gate
        seqs, tokens, _, degree = average.shape[-4:]
        seq_stride, token_stride, head_stride, feature_stride = average.stride()[-4:]
        prefix, strides = average.shape[:-4], average.stride()[:-4]
        groups = math.prod(prefix)
        geometry = (
            seqs,
            tokens,
            groups,
            tuple(prefix),
            strides,
            seq_stride,
            token_stride,
            head_stride,
        )
        block_seqs = _projection_block_sequences(average, block_rows, coordinate_sequences)
        seq_tiles = ceil_div(seqs, block_seqs)
        token_tiles = ceil_div(tokens, block_rows // block_seqs)
        grouped_tokens = token_tiles * ceil_div(width, block_width)
        coordinate_programs = grouped_tokens * seq_tiles * groups
        if seq_tiles <= CUDA_MAX_GRID_YZ and groups <= CUDA_MAX_GRID_YZ:
            schedule = 1
            grid = (min(grouped_tokens, CUDA_MAX_GRID_X), seq_tiles, groups)
        else:
            schedule = 2
            grid = (min(coordinate_programs, CUDA_MAX_GRID_X),)
    output_layout = ((), ()) if output.is_contiguous() else (tuple(output.shape), output.stride())
    kernel._project_rows[grid](
        x,
        weight,
        output,
        output if average is None else average,
        # The coordinate schedule masks rows from sequence and token extents.
        rows if average is None or panel is not None else 0,
        channels,
        width,
        *weight.stride(),
        block_rows,
        block_width,
        block_channels,
        effective_precision,
        apply_gate,
        *geometry,
        schedule,
        block_seqs,
        degree,
        feature_stride,
        output_keyed,
        *output_layout,
        None if panel is None else panel.table,
        num_warps=4,
        num_stages=1,
    )
