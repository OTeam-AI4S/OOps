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
from functools import lru_cache

import torch
import triton.language as tl
from torch import Tensor

from oops.core import TargetDescriptor
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    is_compiling,
    is_tracing,
    resolve_neg_preserving_broadcast,
    supported_triton_dot_precision,
    tensors_share_device,
    unsupported,
)
from oops.runtime.cuda import launch_program_tiles
from oops.runtime.weight_gradient import dense_weight_gradient

from ..layout import _broadcast_prefix
from . import kernel
from .profiles import SCHEDULES, SEGMENTED_SCHEDULES
from .schedule import (
    SegmentedPairWeightedAveragePhase,
    SegmentedPairWeightedAveragePlan,
    SegmentedPairWeightedAverageProblem,
    WeightsPlan,
    WeightsProblem,
)

_TRITON_DOT_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


def _select_gemm_blocks(m: int, n: int, k: int, *, wide: bool = False) -> tuple[int, int, int, int]:
    if wide:
        block_m = 32 if m >= 24 else 16
        block_n = 32 if n >= 24 else 16
        return block_m, block_n, 16, 1
    block_m = 64 if m >= 48 else 32 if m >= 24 else 16
    block_n = 64 if n >= 48 else 32 if n >= 24 else 16
    block_k = 32 if k >= 24 else 16
    return block_m, block_n, block_k, 2


def triton_strided_bmm(
    a: Tensor,
    b: Tensor,
    *,
    out: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    dot_dtype: torch.dtype | None = None,
    precision: str = "ieee",
    accumulate: bool = False,
) -> Tensor:
    a = resolve_neg_preserving_broadcast(a)
    b = resolve_neg_preserving_broadcast(b)
    is_2d = a.ndim == 2
    a_3d = a.unsqueeze(0) if is_2d else a
    b_3d = b.unsqueeze(0) if is_2d else b
    batch_size, m, k = a_3d.shape
    n = b_3d.shape[2]
    if dot_dtype is None:
        if a_3d.dtype == b_3d.dtype:
            resolved_dot_dtype = a_3d.dtype
        else:
            resolved_dot_dtype = torch.promote_types(torch.promote_types(a_3d.dtype, b_3d.dtype), torch.float32)
    else:
        resolved_dot_dtype = dot_dtype
    resolved_out_dtype = resolved_dot_dtype if out_dtype is None else out_dtype
    if out is None:
        out_shape = (m, n) if is_2d else (batch_size, m, n)
        out = torch.empty(out_shape, device=a.device, dtype=resolved_out_dtype)
    c_3d = out.unsqueeze(0) if out.ndim == 2 else out
    if batch_size == 0 or m == 0 or n == 0:
        return out
    wide = resolved_dot_dtype is torch.float64
    effective_precision = "ieee" if wide else supported_triton_dot_precision(precision, cuda_device_caps(a.device))
    block_m, block_n, block_k, num_stages = _select_gemm_blocks(m, n, max(k, 1), wide=wide)
    programs = batch_size * _ceil_div(m, block_m) * _ceil_div(n, block_n)
    launch_program_tiles(
        kernel._strided_bmm,
        programs,
        a_3d,
        b_3d,
        c_3d,
        batch_size,
        m,
        n,
        k,
        *a_3d.stride(),
        *b_3d.stride(),
        *c_3d.stride(),
        _TRITON_DOT_DTYPES[resolved_dot_dtype],
        wide,
        block_m,
        block_n,
        block_k,
        input_precision=effective_precision,
        accumulate=accumulate,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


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
        _ceil_div(elements, block),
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
            _ceil_div(elements, block),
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
) -> Tensor:
    shape = normalized.shape[:-1]
    source = averaged if averaged.ndim > normalized.ndim else None
    if source is not None and not source.is_contiguous():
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
) -> Tensor:
    logits = logits.resolve_neg()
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
    kernel._weighted_average_weights.run(
        logits,
        logits if mask is None else mask,
        weights,
        tuple(prefix),
        tuple(logits.stride()[:-3]),
        *logits.stride()[-3:],
        mask_strides,
        0 if mask is None else mask.stride(-2),
        0 if mask is None else mask.stride(-1),
        *weights.stride(),
        tokens,
        storage_tokens,
        heads,
        plan.logical_rows,
        plan.head_blocks,
        storage_tokens != tokens,
        int(mask is not None),
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
        plan.block_rows,
        plan.block_keys,
        plan.block_heads,
        num_warps=plan.num_warps,
        grid=plan.grid,
        warmup=False,
    )
    return weights.reshape(*prefix, heads, storage_tokens, storage_tokens)


def _dense_softmax_backward(
    probabilities: Tensor,
    upstream: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    out_dtype: torch.dtype,
    *,
    transpose_output: bool,
) -> Tensor:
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
    kernel._weighted_average_softmax_backward.run(
        probabilities,
        upstream,
        output,
        output if mask is None else mask,
        *probabilities.stride(),
        *upstream.stride(),
        row_stride,
        key_stride,
        prefix,
        (0,) * len(prefix) if mask is None else tuple(mask.stride()[:-2]),
        0 if mask is None else mask.stride(-2),
        0 if mask is None else mask.stride(-1),
        tokens,
        heads,
        plan.logical_rows,
        plan.head_blocks,
        mask is not None,
        plan.block_rows,
        plan.block_keys,
        plan.block_heads,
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
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    *,
    allow_strided_msa: bool,
) -> bool:
    metadata = (msa_outer_offsets, msa_packed_offsets, pair_row_offsets, pair_cell_offsets)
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
            *metadata,
        )
        and normalized.dim() == 2
        and logits.dim() == 2
        and normalized.dtype in STANDARD_FLOAT_DTYPES
        and logits.dtype in STANDARD_FLOAT_DTYPES
        and all(weight.dtype in STANDARD_FLOAT_DTYPES for weight in (value_weight, gate_weight, output_weight))
        and (allow_strided_msa or normalized.is_contiguous())
        and logits.is_contiguous()
        and all(weight.layout is torch.strided for weight in (value_weight, gate_weight, output_weight))
        and normalized.shape[1] > 0
        and num_heads > 0
        and logits.shape[1] == num_heads
        and all(
            offset.is_cuda and offset.dtype is torch.int64 and offset.dim() == 1 and offset.is_contiguous()
            for offset in metadata
        )
        and msa_outer_offsets.shape == msa_packed_offsets.shape == pair_row_offsets.shape == pair_cell_offsets.shape
        and (mask is None or (mask.is_cuda and mask.dim() >= 1))
    )
    if not supported:
        return False
    boundaries = msa_outer_offsets.shape[0]
    valid_boundaries = (boundaries >= 1) & ((boundaries > 1) | (normalized.shape[0] == 0))
    if is_compiling() or isinstance(valid_boundaries, torch.SymBool):
        torch._check(valid_boundaries)
    elif not valid_boundaries:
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


def _gate_output_products(
    gate_logits: Tensor,
    averaged: Tensor | None,
    upstream: Tensor | None,
    projection_dtype: torch.dtype,
    *,
    need_grad_gate: bool,
    need_grad_averaged: bool,
    need_gated: bool,
    keyed_view: Tensor | None = None,
    storage_tokens: int = 0,
    layout_config: tuple[int, int, int] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    gate_logits = (gate_logits.resolve_neg() if gate_logits.is_neg() else gate_logits).contiguous()
    if averaged is not None:
        averaged = (averaged.resolve_neg() if averaged.is_neg() else averaged).contiguous()
    if upstream is not None:
        upstream = (upstream.resolve_neg() if upstream.is_neg() else upstream).contiguous()
    grad_averaged = None
    if need_grad_averaged:
        assert upstream is not None
        grad_averaged = keyed_view
        if grad_averaged is None:
            grad_averaged = (
                upstream
                if upstream.dtype is projection_dtype
                else torch.empty(gate_logits.shape, device=gate_logits.device, dtype=projection_dtype)
            )
    block = 1024
    programs, warps = _ceil_div(gate_logits.numel(), block), 4
    geometry: tuple[int, int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int, int, int] = (
        0,
        0,
        0,
        (),
        (),
        (),
        0,
        0,
        0,
        0,
    )
    if keyed_view is not None:
        assert layout_config is not None
        seqs, tokens, heads, degree = keyed_view.shape[-4:]
        block_rows, block_columns, warps = layout_config
        prefix, strides = tuple(keyed_view.shape[:-4]), keyed_view.stride()
        programs = math.prod(prefix) * _ceil_div(seqs, block_rows)
        programs *= _ceil_div(storage_tokens * heads * degree, block_columns)
        geometry = (
            seqs,
            tokens,
            storage_tokens,
            prefix,
            strides[:-4],
            strides[-4:],
            heads,
            degree,
            block_rows,
            block_columns,
        )
    launch_program_tiles(
        kernel._gate_output_products,
        programs,
        gate_logits,
        gate_logits if averaged is None else averaged,
        gate_logits if upstream is None else upstream,
        gate_logits if grad_averaged is None else grad_averaged,
        gate_logits.numel(),
        *geometry,
        need_grad_gate,
        need_grad_averaged,
        need_gated,
        block,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    # Both inputs are scratch panels. Keep the gate VJP in the FP32 logits panel
    # through the reductions over rows (weight) and channels (normalized input).
    return gate_logits if need_grad_gate else None, grad_averaged, averaged if need_gated else None


def _merge_normalized_gradient(gate: Tensor, value: Tensor) -> Tensor:
    # Round each branch separately before the sum into the normalization buffer.
    elements = value.numel()
    block = 1024
    launch_program_tiles(
        kernel._merge_rounded_normalized_gradient,
        _ceil_div(elements, block),
        gate,
        value,
        elements,
        block,
        num_warps=4,
    )
    return value


def _segmented_softmax_backward(
    probabilities: Tensor,
    upstream: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    problem: SegmentedPairWeightedAverageProblem,
) -> Tensor:
    mask = None if mask is None else mask.resolve_neg()
    probabilities = (probabilities.resolve_neg() if probabilities.is_neg() else probabilities).contiguous()
    upstream = (upstream.resolve_neg() if upstream.is_neg() else upstream).contiguous()
    plan = _resolve_plan(problem, SegmentedPairWeightedAveragePhase.SOFTMAX_BACKWARD, logits.device)
    config = plan.config
    grad_logits = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    kernel._segmented_pair_weighted_average_softmax_backward.run(
        probabilities,
        upstream,
        logits if mask is None else mask,
        grad_logits,
        pair_row_offsets,
        pair_cell_offsets,
        problem.num_samples,
        problem.num_heads,
        plan.grid[0],
        0 if mask is None else 1,
        config.block_query,
        config.block_key,
        problem.static_groups,
        0 if mask is None else mask.stride(0),
        () if mask is None else tuple(mask.shape[1:]),
        () if mask is None else tuple(mask.stride()[1:]),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        grid=plan.grid,
        warmup=False,
    )
    return grad_logits


def _resolve_weights_plan(logits: Tensor, batch: int, tokens: int, heads: int) -> WeightsPlan:
    problem = WeightsProblem(batch, tokens, heads)
    return SCHEDULES.resolve_weights(problem, target=cuda_device_caps(logits.device))


def _projection_resources(
    rows: int,
    channels: int,
    width: int,
    dtype: torch.dtype,
    apply_gate: bool,
    block_rows: int,
) -> tuple[int, int, int]:
    block_width = max(16, min(64, _next_power_of_two(width)))
    reduction_cap = 128 if apply_gate and dtype in HALF_DTYPES else 64
    block_channels = max(16, min(reduction_cap, _next_power_of_two(channels)))
    programs = _ceil_div(rows, block_rows) * _ceil_div(width, block_width)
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
    logical_tokens: int = 0,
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
    if average is not None:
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
        block_seqs = min(coordinate_sequences, block_rows, _next_power_of_two(seqs))
        seq_tiles = _ceil_div(seqs, block_seqs)
        token_tiles = _ceil_div(tokens, block_rows // block_seqs)
        grouped_tokens = token_tiles * _ceil_div(width, block_width)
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
        rows if average is None else 0,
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
        logical_tokens,
        output_keyed,
        *output_layout,
        num_warps=4,
        num_stages=1,
    )


def _bind_problem(
    normalized: Tensor,
    logits: Tensor,
    value_weight: Tensor,
    num_heads: int,
    sample_offsets: Tensor,
    input_precision: str,
    *,
    static_groups: int = 1,
) -> SegmentedPairWeightedAverageProblem:
    return SegmentedPairWeightedAverageProblem(
        num_samples=sample_offsets.shape[0] - 1,
        total_msa_rows=normalized.shape[0],
        total_pair_cells=logits.shape[0],
        num_heads=num_heads,
        head_size=value_weight.shape[0] // num_heads,
        dtype=value_weight.dtype,
        input_precision=input_precision,
        static_groups=static_groups,
    )


@lru_cache(maxsize=256)
def _cached_segmented_plan(
    problem: SegmentedPairWeightedAverageProblem,
    phase: SegmentedPairWeightedAveragePhase,
    target: TargetDescriptor,
) -> SegmentedPairWeightedAveragePlan:
    try:
        return SEGMENTED_SCHEDULES.resolve(problem, phase, target=target)
    except ValueError as error:
        raise unsupported("pair_weighted_average", str(error)) from error


def _resolve_plan(
    problem: SegmentedPairWeightedAverageProblem,
    phase: SegmentedPairWeightedAveragePhase,
    device: torch.device,
) -> SegmentedPairWeightedAveragePlan:
    return _cached_segmented_plan(problem, phase, cuda_device_caps(device))


def _softmax_weights(
    logits: Tensor,
    mask: Tensor | None,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    problem: SegmentedPairWeightedAverageProblem,
    *,
    out_dtype: torch.dtype,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    mask = None if mask is None else mask.resolve_neg()
    logits = (logits.resolve_neg() if logits.is_neg() else logits).contiguous()
    plan = _resolve_plan(problem, SegmentedPairWeightedAveragePhase.SOFTMAX, logits.device)
    config = plan.config
    weights = torch.empty(logits.shape, device=logits.device, dtype=out_dtype)
    kernel._segmented_pair_weighted_average_softmax.run(
        logits,
        logits if mask is None else mask,
        weights,
        pair_row_offsets,
        pair_cell_offsets,
        problem.num_samples,
        problem.num_heads,
        plan.grid[0],
        0 if mask is None else 1,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
        config.block_query,
        config.block_key,
        problem.static_groups,
        0 if mask is None else mask.stride(0),
        () if mask is None else tuple(mask.shape[1:]),
        () if mask is None else tuple(mask.stride()[1:]),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        grid=plan.grid,
        warmup=False,
    )
    return weights


def _gate_output_backward(
    upstream: Tensor,
    normalized: Tensor,
    averaged: Tensor | None,
    gate_weight: Tensor,
    output_weight: Tensor,
    input_precision: str,
    fp32_precision: str,
    *,
    need_grad_normalized: bool,
    need_grad_averaged: bool,
    need_grad_gate_weight: bool,
    need_upstream_weight: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    need_grad_gate = need_grad_normalized or need_grad_gate_weight
    if not (need_grad_gate or need_grad_averaged or need_upstream_weight):
        return None, None, None, None
    gate_logits = triton_strided_bmm(
        normalized, gate_weight.transpose(0, 1), out_dtype=torch.float32, precision=input_precision
    )
    grad_gated = (
        triton_strided_bmm(upstream, output_weight, out_dtype=torch.float32, precision=input_precision)
        if need_grad_gate or need_grad_averaged
        else None
    )
    # The packed caller gives up its freshly computed average panel.
    grad_gate, grad_averaged, gated = _gate_output_products(
        gate_logits,
        averaged,
        grad_gated,
        normalized.dtype,
        need_grad_gate=need_grad_gate,
        need_grad_averaged=need_grad_averaged,
        need_gated=need_upstream_weight,
    )
    del grad_gated, gate_logits
    upstream_weight = (
        dense_weight_gradient(
            upstream,
            gated,
            input_precision=input_precision,
        )
        if gated is not None
        else None
    )
    del gated

    grad_normalized = grad_gate_weight = None
    if need_grad_gate:
        assert grad_gate is not None
        if need_grad_gate_weight:
            grad_gate_weight = dense_weight_gradient(
                grad_gate,
                normalized,
                dot_dtype=torch.float32,
                input_precision=fp32_precision,
            )
        if need_grad_normalized:
            grad_normalized = triton_strided_bmm(
                grad_gate,
                gate_weight,
                dot_dtype=torch.float32,
                out_dtype=torch.float32,
                precision=fp32_precision,
            )
    return grad_normalized, grad_averaged, grad_gate_weight, upstream_weight
