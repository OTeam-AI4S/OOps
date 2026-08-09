# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Iterator, Sequence
from math import prod

import torch
from torch import Tensor

from oops.core import TargetDescriptor
from oops.core.math import ceil_div
from oops.runtime import (
    can_collapse_as_view,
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

from ..layout import _sample_major_pair
from . import forward_generic as _fwd
from . import kernel
from . import weight_grad_generic as _wgrad
from .descriptor import _output_sources, _projection_sources
from .norm_gradient import _launch_project_normalized_gradient
from .profiles import SCHEDULES
from .schedule import TriangleMultiplicationPhase as _Phase
from .weight_grad_generic import _reduce_partials

_OUTPUT_NORM_WORKSPACE_BYTES = 256 << 20


def _compact_output_gradient(upstream: Tensor) -> Tensor:
    if not upstream.is_contiguous() and all(
        size == 1 or stride == 0 for size, stride in zip(upstream.shape, upstream.stride(), strict=True)
    ):
        return upstream.as_strided((), ()).resolve_neg()
    # Collapsible views keep both strides, including a strided channel axis.
    return upstream.flatten(0, -2).resolve_neg()


def _backward(
    upstream: Tensor,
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
    combined: Tensor,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    needs: tuple[bool, ...],
    *,
    packed_rank: int = 0,
) -> tuple[Tensor | None, ...]:
    r"""Gradient slots follow the sixteen forward tensors; unrequested slots are None."""
    require_native_matmul_precision_state(_fwd._OPERATOR, native_matmul_state)
    projection_weights: Sequence[Tensor] = (left_value_weight, left_gate_weight, right_value_weight, right_gate_weight)
    projection_biases: Sequence[Tensor | None] = (left_value_bias, left_gate_bias, right_value_bias, right_gate_bias)
    operands = (
        normalized_pair,
        *projection_weights,
        mask,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
        *projection_biases,
        output_bias,
        output_gate_bias,
    )
    if upstream.numel() == 0:
        return tuple(
            torch.zeros_like(tensor, memory_format=torch.contiguous_format) if needed and tensor is not None else None
            for tensor, needed in zip(operands, needs, strict=True)
        )
    with cuda_device_context(normalized_pair.device):
        need_pair, need_output_bias, need_gate_bias = needs[0], needs[14], needs[15]
        need_mask, need_norm_weight, need_norm_bias, need_output_weight, need_gate_weight = needs[5:10]
        num_groups, num_positions, pair_size = normalized_pair.shape
        hidden_size = left_value_weight.shape[0]
        has_factors = hidden_size != 0
        weight_demands = (*(has_factors and need for need in needs[1:5]), need_gate_weight)
        bias_demands = (*(has_factors and need for need in needs[10:14]), need_gate_bias)
        slot_demands = tuple(
            need_pair or weight or bias for weight, bias in zip(weight_demands, bias_demands, strict=True)
        )
        need_left_factor = has_factors and (need_mask or any(slot_demands[:2]))
        need_right_factor = has_factors and (need_mask or any(slot_demands[2:4]))
        need_projection_phase = need_left_factor or need_right_factor
        need_affine = has_factors and (need_norm_weight or need_norm_bias)
        need_output_weight = has_factors and need_output_weight
        need_grad_value = need_projection_phase or need_affine or need_output_weight or need_output_bias
        need_grad_gate = slot_demands[4]
        normalized_pair, output_gate_weight = _kernel_operand(normalized_pair), _kernel_operand(output_gate_weight)
        output_gate_bias = None if output_gate_bias is None else _kernel_operand(output_gate_bias)
        if need_grad_gate or need_projection_phase or need_affine:
            output_weight = _kernel_operand(output_weight)
        if need_grad_gate and output_bias is not None:
            output_bias = _kernel_operand(output_bias)
        if need_projection_phase or need_pair:
            if need_projection_phase and mask is not None:
                mask = resolve_neg_preserving_broadcast(mask)
            projection_weights = tuple(_kernel_operand(weight) for weight in projection_weights)
            projection_biases = tuple(None if bias is None else _kernel_operand(bias) for bias in projection_biases)
        target = cuda_device_caps(normalized_pair.device)
        budget = shared_memory_budget(target)
        fp16_accumulation = normalized_pair.dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(
            native_matmul_state
        )
        widths = (hidden_size,) * 4 + (pair_size,)
        starts_list = []
        packed_width = 0
        for needed, width in zip(slot_demands, widths, strict=True):
            starts_list.append(packed_width if needed else -1)
            if needed:
                packed_width += width
        starts = tuple(starts_list)

        row_layout = _fwd._factor_layout(num_tokens, sample_row_offsets)
        segmented = sample_row_offsets is not None
        # Pair gradients consume every projection slot. Bound the output and
        # projection adjoints, keeping only the output gate live between them.
        workspace = None
        if need_pair and has_factors and (segmented or not need_mask):
            workspace = _fwd._gemm_tile(
                _Phase.PROJECTION_BACKWARD,
                normalized_pair.dtype,
                2 * num_groups * num_positions,
                pair_size,
                hidden_size,
                budget,
                target,
            ).workspace
        live_width = pair_size if workspace is not None else packed_width
        grad_buffer = normalized_pair.new_empty((num_groups, num_positions, live_width))
        need_statistics = need_projection_phase or (has_factors and need_norm_weight)
        need_normalized = has_factors and (need_output_weight or need_grad_gate)
        if need_statistics or need_normalized:
            combined = _kernel_operand(combined)
            if need_normalized or need_projection_phase:
                output_norm_weight = _kernel_operand(output_norm_weight)
            if need_normalized:
                output_norm_bias = _kernel_operand(output_norm_bias)

        grad_combined = grad_output_norm_weight = grad_output_norm_bias = None
        grad_output_weight = grad_output_bias = None
        rows, width = (num_positions, 1) if segmented else (num_tokens, num_tokens)
        row_bytes = width * max(pair_size, hidden_size) * normalized_pair.element_size()
        if workspace is not None:
            grad_combined = torch.empty_like(combined)
        packed_cells = prod(upstream.shape[:packed_rank]) if 0 < packed_rank < upstream.ndim - 1 else None
        if packed_cells is not None and not can_collapse_as_view(upstream, 0, upstream.ndim - 1):
            sample_major = _sample_major_pair(upstream, packed_rank)
            if can_collapse_as_view(sample_major, 0, sample_major.ndim - 1):
                upstream, packed_cells = sample_major, None
        upstream = _compact_output_gradient(upstream)
        output_step = workspace.rows(row_bytes) if workspace is not None else None
        pitch = width if row_layout is None else row_layout[1]
        for logical, physical in _output_slices(num_groups, rows, width, pitch, output_step):
            pair = normalized_pair[logical]
            if need_statistics or need_normalized:
                normalized, mean, rstd = _fwd._channel_major_layer_norm(
                    combined[physical],
                    output_norm_weight,
                    output_norm_bias,
                    eps,
                    pair_size,
                    target,
                    write_statistics=need_statistics,
                    write_normalized=need_normalized,
                    row_layout=row_layout,
                )
            else:
                normalized = mean = rstd = pair
            grad_value = None
            if need_grad_value or need_grad_gate:
                grad_value = _gated_output_backward(
                    upstream,
                    normalized,
                    pair,
                    output_weight,
                    output_gate_weight,
                    output_bias,
                    output_gate_bias,
                    grad_buffer[logical],
                    target,
                    budget,
                    precision,
                    fp16_accumulation,
                    need_grad_value=need_grad_value,
                    need_grad_gate=need_grad_gate,
                    packed_cells=packed_cells,
                    upstream_start=logical[0].start * num_positions + logical[1].start if logical else None,
                )
            if need_output_weight:
                assert grad_value is not None
                grad_output_weight = _wgrad._project_weight(
                    grad_value.view(-1, pair_size),
                    normalized.view(-1, hidden_size),
                    precision,
                    fp16_accumulation,
                    target,
                    budget,
                    accumulator=grad_output_weight,
                    output_dtype=torch.float32 if workspace is not None else None,
                )
            del normalized
            if need_projection_phase or need_affine:
                assert grad_value is not None
                unused_columns = live_width - (pair_size if need_grad_gate else 0)
                projection_workspace = (
                    grad_buffer.view(-1, live_width).view(torch.float32)[:, :hidden_size]
                    if grad_buffer.dtype is torch.bfloat16 and live_width % 2 == 0 and unused_columns >= 2 * hidden_size
                    else None
                )
                destination = grad_combined[physical] if grad_combined is not None else None
                update, dw, db = _layer_norm_transpose_backward(
                    grad_value,
                    combined[physical],
                    output_norm_weight,
                    mean,
                    rstd,
                    output_weight,
                    target,
                    precision,
                    fp16_accumulation,
                    need_grad_combined=need_projection_phase,
                    need_norm_weight=need_norm_weight,
                    need_norm_bias=need_norm_bias,
                    projection_workspace=projection_workspace,
                    row_layout=row_layout,
                    destination=destination,
                )
                if grad_combined is None:
                    grad_combined = update
                grad_output_norm_weight = _accumulate(grad_output_norm_weight, dw)
                grad_output_norm_bias = _accumulate(grad_output_norm_bias, db)
                del projection_workspace, update, destination
            del mean, rstd
            if need_output_bias and output_bias is not None:
                assert grad_value is not None
                part = _wgrad._column_sums(grad_value, torch.float32, target)
                grad_output_bias = _accumulate(grad_output_bias, part)
            del grad_value
        del upstream
        if grad_output_weight is not None:
            grad_output_weight = grad_output_weight.to(output_weight.dtype)
        if grad_output_bias is not None and output_bias is not None:
            grad_output_bias = grad_output_bias.to(output_bias.dtype)
        if grad_output_norm_weight is not None:
            grad_output_norm_weight = grad_output_norm_weight.to(output_norm_weight.dtype)
        if grad_output_norm_bias is not None:
            grad_output_norm_bias = grad_output_norm_bias.to(output_norm_bias.dtype)

        grad_pair = grad_mask = None
        weight_partials: dict[int, Tensor] = {}
        bias_partials: dict[int, Tensor] = {}
        output_layout = wave = None
        stream_packed = workspace is not None and segmented
        if workspace is None:
            step = max(1, rows)
        elif segmented:
            # Round up so an odd final position does not need a separate reduction.
            step = ceil_div(rows, workspace.slices * workspace.alignment) * workspace.alignment
            step = min(step, workspace.rows(num_groups * row_bytes))
            masks = None if mask is None else mask.reshape(num_groups, num_positions)
            if need_mask and mask is not None:
                grad_mask = torch.empty_like(mask, memory_format=torch.contiguous_format)
        else:
            step = workspace.tokens(num_tokens, num_groups * row_bytes)
            pairs = normalized_pair.view(num_groups, num_tokens, num_tokens, pair_size)
            gates = grad_buffer.view_as(pairs)
            masks = None if mask is None else mask.reshape(num_groups, num_tokens, num_tokens)
            outgoing = direction == "outgoing"
        packed_layout = (
            _fwd._packed_factor_layout(sample_row_offsets, num_tokens, num_positions, target)
            if need_projection_phase
            else None
        )
        if packed_layout is not None:
            assert grad_combined is not None
            aligned = combined.new_empty((num_groups, hidden_size, packed_layout[1]))
            _fwd._copy_projection_rows(grad_combined, aligned, num_positions, target_map=packed_layout[0])
            grad_combined = aligned
            del aligned
        # Dense waves slice the contracted token axis. Packed contractions
        # produce both adjoints together, then stream contiguous projection rows.
        adjoints = None
        for start in range(0, max(1, rows), step):
            stop = min(start + step, rows)
            finish = stop == rows
            linear = destination = None
            pair, keep, packed = normalized_pair, mask, grad_buffer
            if workspace is not None and not segmented:
                size = stop - start
                span = slice(start, stop)
                selection = (slice(None), slice(None), span) if outgoing else (slice(None), span)
                positions = num_tokens * size
                output_layout = (size, num_tokens) if outgoing else (positions, num_positions)
                source = pairs[selection]
                if source.is_contiguous():
                    pair = source.view(num_groups, positions, pair_size)
                else:
                    pair = source.new_empty((num_groups, positions, pair_size))
                    _fwd._copy_projection_rows(source, pair, pair_size, source_layout=output_layout)
                keep = None if masks is None else masks[selection].contiguous().view(num_groups, positions)
                destination = gates[selection]
                wave = (num_tokens, size) if outgoing else (size, num_tokens)
                row_layout = _fwd._factor_layout(wave[1], None)
                linear = pair.new_empty((num_groups, positions, 4 * hidden_size), dtype=torch.float32)
            if need_projection_phase and adjoints is None:
                assert grad_combined is not None
                factors = _fwd._gated_projection(
                    pair,
                    keep,
                    projection_weights,
                    projection_biases,
                    target,
                    budget,
                    precision,
                    fp16_accumulation,
                    need_left=need_right_factor,
                    need_right=need_left_factor,
                    row_layout=row_layout,
                    packed_layout=packed_layout,
                    linear=linear,
                )
                adjoints = _combine_backward(
                    grad_combined,
                    factors,
                    sample_row_offsets,
                    direction,
                    num_tokens,
                    precision,
                    fp16_accumulation,
                    target,
                    need_left=need_left_factor,
                    need_right=need_right_factor,
                    wave=wave,
                )
                del factors
                if wave is None:
                    grad_combined = None
            if adjoints is not None:
                layout = packed_layout
                if stream_packed:
                    assert packed_layout is not None
                    span = slice(start, stop)
                    pair = normalized_pair[:, span]
                    keep = None if masks is None else masks[:, span]
                    destination = grad_buffer[:, span]
                    layout = packed_layout[0][span], packed_layout[1]
                if destination is not None:
                    packed = pair.new_empty((*pair.shape[:-1], packed_width))
                    _fwd._copy_projection_rows(
                        destination, packed[..., -pair_size:], pair_size, source_layout=output_layout
                    )
                mask_update = _gated_projection_backward(
                    adjoints,
                    pair,
                    keep,
                    projection_weights,
                    projection_biases,
                    packed,
                    target,
                    budget,
                    precision,
                    fp16_accumulation,
                    need_grad_mask=need_mask,
                    need_left=need_left_factor,
                    need_right=need_right_factor,
                    slot_demands=slot_demands[:4],
                    row_layout=row_layout,
                    packed_layout=layout,
                    linear=linear,
                )
                if stream_packed and grad_mask is not None:
                    assert mask_update is not None
                    grad_mask.view(num_groups, num_positions)[:, span].copy_(mask_update)
                else:
                    grad_mask = mask_update
                del layout, linear, mask_update
                if not stream_packed or finish:
                    adjoints = None
            packed_rows = packed.flatten(0, 1)
            if need_pair:
                update = _wgrad._launch_grad_pair_gemm(
                    packed_rows,
                    projection_weights,
                    output_gate_weight,
                    pair.shape,
                    hidden_size,
                    precision,
                    fp16_accumulation,
                    target,
                    budget,
                    destination=destination,
                    output_layout=output_layout,
                )
                grad_pair = update if destination is None else grad_buffer
            weight_gradients = _wgrad._launch_packed_weight_gradients(
                packed_rows,
                pair.flatten(0, 1),
                weight_demands,
                starts,
                widths,
                precision,
                fp16_accumulation,
                target,
                budget,
                partials=weight_partials,
                finish=finish,
            )
            slots = (*projection_biases, output_gate_bias)
            bias_gradients = _wgrad._compute_packed_bias_gradients(
                packed_rows,
                bias_demands,
                starts,
                widths,
                slots,
                target,
                partials=bias_partials,
                finish=finish,
            )
            del packed_rows, packed, pair, keep

        gradients = (
            grad_pair,
            *weight_gradients[:4],
            grad_mask if mask is not None else None,
            grad_output_norm_weight,
            grad_output_norm_bias,
            grad_output_weight,
            weight_gradients[4],
            *bias_gradients[:4],
            grad_output_bias,
            bias_gradients[4],
        )
        if has_factors:
            return tuple(gradient if needed else None for gradient, needed in zip(gradients, needs, strict=True))
        contig = torch.contiguous_format
        return tuple(
            (
                (torch.zeros_like(tensor, memory_format=contig) if gradient is None else gradient)
                if needed and tensor is not None
                else None
            )
            for tensor, gradient, needed in zip(operands, gradients, needs, strict=True)
        )


def _accumulate(accumulator: Tensor | None, partial: Tensor | None) -> Tensor | None:
    if partial is None:
        return accumulator
    return partial if accumulator is None else accumulator.add_(partial)


def _output_slices(
    groups: int, rows: int, width: int, pitch: int, step: int | None
) -> Iterator[tuple[tuple[slice, ...], tuple[slice, ...]]]:
    if step is None:
        yield (), ()
        return
    for group in range(groups):
        batch = slice(group, group + 1)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            yield (
                (batch, slice(start * width, stop * width)),
                (batch, slice(None), slice(start * pitch, stop * pitch)),
            )


def _combine_backward(
    grad_combined: Tensor,
    factors: tuple[Tensor | None, Tensor | None],
    sample_row_offsets: Tensor | None,
    direction: str,
    num_tokens: int,
    precision: str,
    fp16_accumulation: bool,
    target: TargetDescriptor,
    *,
    need_left: bool,
    need_right: bool,
    wave: tuple[int, int] | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    left, right = factors
    grad_left = grad_right = None
    if need_left:
        assert right is not None
        grad_left = torch.empty_like(right)
    if need_right:
        assert left is not None
        # The left adjoint consumes the right factor before its storage is reused.
        grad_right = torch.empty_like(left) if right is None else right
    operands: tuple[tuple[Tensor | None, Tensor | None, Tensor | None, bool, bool], ...]
    if direction == "outgoing":
        operands = ((grad_combined, right, grad_left, False, False), (grad_combined, left, grad_right, True, False))
    else:
        operands = ((right, grad_combined, grad_left, False, True), (left, grad_combined, grad_right, False, False))
    for lhs, rhs, output, transpose_left, transpose_right in operands:
        if output is None:
            continue
        assert lhs is not None and rhs is not None
        _fwd._launch_triangle_contraction(
            lhs,
            rhs,
            sample_row_offsets,
            output,
            num_tokens=num_tokens,
            phase=_Phase.CONTRACTION_BACKWARD,
            transpose_left=transpose_left,
            transpose_right=transpose_right,
            precision=precision,
            fp16_accumulation=fp16_accumulation,
            target=target,
            wave=wave,
        )
    return grad_left, grad_right


def _gated_output_backward(
    upstream: Tensor,
    normalized: Tensor,
    normalized_pair: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    grad_packed: Tensor,
    target: TargetDescriptor,
    shared_memory_bytes: int,
    precision: str,
    fp16_accumulation: bool,
    *,
    need_grad_value: bool,
    need_grad_gate: bool,
    packed_cells: int | None = None,
    upstream_start: int | None = None,
) -> Tensor | None:
    num_groups, num_positions, pair_size = normalized_pair.shape
    hidden_size = output_weight.shape[1]
    tile = _fwd._gemm_tile(
        _Phase.OUTPUT_BACKWARD,
        normalized.dtype,
        num_groups * num_positions,
        pair_size,
        hidden_size,
        shared_memory_bytes,
        target,
    )
    row_blocks = ceil_div(num_positions, tile.block_rows)
    channel_blocks = ceil_div(pair_size, tile.block_channels)
    grad_value = normalized.new_empty(normalized_pair.shape) if need_grad_value else None
    launch_program_tiles(
        kernel._gated_output_backward,
        num_groups * row_blocks * channel_blocks,
        upstream,
        normalized,
        normalized_pair,
        output_weight,
        output_gate_weight,
        tensor_or_placeholder(output_bias, normalized_pair),
        tensor_or_placeholder(output_gate_bias, normalized_pair),
        tensor_or_placeholder(grad_value, normalized_pair),
        grad_packed,
        num_positions,
        pair_size,
        hidden_size,
        grad_packed.shape[-1],
        row_blocks,
        channel_blocks,
        output_bias is not None,
        output_gate_bias is not None,
        need_grad_value,
        need_grad_gate,
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        num_groups,
        *_output_sources(normalized, normalized_pair, output_weight, output_gate_weight, tile),
        tile.group_rows,
        input_precision=precision,
        fp16_accumulation=fp16_accumulation,
        upstream_is_scalar=upstream.ndim == 0,
        upstream_strides=None if upstream.is_contiguous() else upstream.stride(),
        packed_cells=packed_cells,
        packed_samples=None if packed_cells is None or upstream.ndim == 0 else upstream.shape[0] // packed_cells,
        upstream_start=upstream_start or None,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return grad_value


def _logical_norm_row(
    block: int, row_blocks: int, block_rows: int, num_positions: int, row_layout: tuple[int, int] | None
) -> int:
    group, tile = divmod(block, row_blocks)
    row = tile * block_rows
    if row_layout is not None:
        width, stride = row_layout
        query, key = divmod(row, stride)
        row = query * width + min(key, width)
    return group * num_positions + min(num_positions, row)


def _layer_norm_transpose_backward(
    grad_value: Tensor,
    combined: Tensor,
    output_norm_weight: Tensor,
    mean: Tensor,
    rstd: Tensor,
    output_weight: Tensor,
    target: TargetDescriptor,
    precision: str,
    fp16_accumulation: bool,
    *,
    need_grad_combined: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    projection_workspace: Tensor | None,
    row_layout: tuple[int, int] | None,
    destination: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    num_groups, num_positions, pair_size = grad_value.shape
    hidden_size = output_norm_weight.shape[0]
    budget = shared_memory_budget(target)
    tile = SCHEDULES.resolve_layer_norm_backward(
        combined.dtype, num_groups, num_positions, pair_size, hidden_size, budget, target=target
    )
    if tile is None:
        raise unsupported(_fwd._OPERATOR, "requires a launchable tile", phase="layer_norm_backward")
    rows = num_groups * num_positions
    projection = _fwd._gemm_tile(_Phase.OUTPUT_BACKWARD, grad_value.dtype, rows, pair_size, hidden_size, budget, target)
    block_rows, block_hidden = tile.block_rows, tile.block_hidden
    tiled_hidden = hidden_size > block_hidden
    if tiled_hidden:
        block_rows = min(block_rows, tile.projected_block_rows)
        block_hidden = min(block_hidden, tile.projected_block_hidden)
    # The transpose keeps the normalized input and its FP32 adjoint live together.
    if tile.max_tile_values is not None:
        block_rows = min(block_rows, max(1, tile.max_tile_values // block_hidden))

    row_bytes = hidden_size * torch.float32.itemsize
    affine_bytes = (int(need_norm_weight) + int(need_norm_bias)) * row_bytes
    factor_positions = num_positions if row_layout is None else num_positions // row_layout[0] * row_layout[1]
    programs = min(
        _fwd._persistent_programs(target, tile.programs_per_multiprocessor),
        num_groups * ceil_div(factor_positions, block_rows),
    )
    if affine_bytes:
        programs = min(programs, max(1, _OUTPUT_NORM_WORKSPACE_BYTES // (2 * affine_bytes)))
    rows_per_wave = max(1, (_OUTPUT_NORM_WORKSPACE_BYTES - programs * affine_bytes) // row_bytes)
    block_rows = min(block_rows, 1 << (rows_per_wave.bit_length() - 1))
    row_blocks = ceil_div(factor_positions, block_rows)
    total_blocks = num_groups * row_blocks
    blocks_per_wave = min(total_blocks, rows_per_wave // block_rows)
    grad_rows = grad_value.view(-1, pair_size)
    grad_combined = destination
    if need_grad_combined and grad_combined is None:
        grad_combined = combined.new_empty((num_groups, hidden_size, factor_positions))
    grad_weight_fp32 = combined.new_empty((hidden_size,), dtype=torch.float32) if need_norm_weight else None
    grad_bias_fp32 = combined.new_empty((hidden_size,), dtype=torch.float32) if need_norm_bias else None

    for wave_idx, start in enumerate(range(0, total_blocks, blocks_per_wave)):
        stop = min(start + blocks_per_wave, total_blocks)
        first_row = _logical_norm_row(start, row_blocks, block_rows, num_positions, row_layout)
        last_row = _logical_norm_row(stop, row_blocks, block_rows, num_positions, row_layout)
        projected = _launch_project_normalized_gradient(
            grad_rows[first_row:last_row],
            output_weight,
            projection,
            precision,
            fp16_accumulation=fp16_accumulation,
            destination=None if projection_workspace is None else projection_workspace[: last_row - first_row],
        )
        wave_blocks = stop - start
        num_programs = min(programs, wave_blocks)
        partial_shape = (num_programs, hidden_size)
        weight_partial = projected.new_empty(partial_shape) if need_norm_weight else None
        bias_partial = projected.new_empty(partial_shape) if need_norm_bias else None
        kernel._layer_norm_transpose_backward.run(
            projected,
            combined,
            output_norm_weight,
            mean,
            rstd,
            tensor_or_placeholder(grad_combined, combined),
            tensor_or_placeholder(weight_partial, combined),
            tensor_or_placeholder(bias_partial, combined),
            num_positions,
            hidden_size,
            row_blocks,
            wave_blocks,
            num_programs,
            need_grad_combined,
            need_norm_weight,
            need_norm_bias,
            block_rows,
            block_hidden,
            tiled_hidden,
            channel_stride=combined.stride(-2) if destination is not None else None,
            row_layout=row_layout,
            block_start=start or None,
            row_start=first_row or None,
            projected_row_stride=None if projected.stride(0) == hidden_size else projected.stride(0),
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            grid=(num_programs,),
            warmup=False,
        )
        if weight_partial is not None and grad_weight_fp32 is not None:
            _reduce_partials(weight_partial, grad_weight_fp32, target=target, round_dtype=None, accumulate=wave_idx > 0)
        if bias_partial is not None and grad_bias_fp32 is not None:
            _reduce_partials(bias_partial, grad_bias_fp32, target=target, round_dtype=None, accumulate=wave_idx > 0)
        del projected, weight_partial, bias_partial
    if destination is not None:
        return grad_combined, grad_weight_fp32, grad_bias_fp32
    return (
        grad_combined,
        grad_weight_fp32.to(output_norm_weight.dtype) if grad_weight_fp32 is not None else None,
        grad_bias_fp32.to(output_norm_weight.dtype) if grad_bias_fp32 is not None else None,
    )


def _gated_projection_backward(
    grad_factors: tuple[Tensor | None, Tensor | None],
    normalized_pair: Tensor,
    mask: Tensor | None,
    weights: Sequence[Tensor],
    biases: Sequence[Tensor | None],
    grad_packed: Tensor,
    target: TargetDescriptor,
    shared_memory_bytes: int,
    precision: str,
    fp16_accumulation: bool,
    *,
    need_grad_mask: bool,
    need_left: bool,
    need_right: bool,
    slot_demands: tuple[bool, ...],
    channel_major: bool = True,
    row_layout: tuple[int, int] | None = None,
    packed_layout: tuple[Tensor, int] | None = None,
    linear: Tensor | None = None,
) -> Tensor | None:
    num_groups, num_positions, pair_size = normalized_pair.shape
    hidden_size = weights[0].shape[0]
    factor_count = int(need_left) + int(need_right)
    tile = _fwd._gemm_tile(
        _Phase.PROJECTION_BACKWARD,
        normalized_pair.dtype,
        num_groups * num_positions * factor_count,
        pair_size,
        hidden_size,
        shared_memory_bytes,
        target,
    )
    if linear is not None:
        assert tile.workspace is not None
        tile = tile.workspace.adjoint
    factor_positions = num_positions if row_layout is None else num_positions // row_layout[0] * row_layout[1]
    row_blocks = ceil_div(factor_positions, tile.block_rows)
    channel_blocks = ceil_div(hidden_size, tile.block_channels)
    num_mask_splits = factor_count * channel_blocks
    mask_partial_shape = (num_mask_splits, num_groups, num_positions)
    grad_mask_partial = normalized_pair.new_empty(mask_partial_shape, dtype=torch.float32) if need_grad_mask else None
    mask_positions, mask_prefix, mask_strides = _fwd._mask_layout(mask)
    launch_program_tiles(
        kernel._gated_projection_backward,
        num_groups * row_blocks * num_mask_splits,
        normalized_pair,
        *weights,
        *(tensor_or_placeholder(bias, normalized_pair) for bias in biases),
        tensor_or_placeholder(mask, normalized_pair),
        *(tensor_or_placeholder(factor, normalized_pair) for factor in grad_factors),
        grad_packed,
        tensor_or_placeholder(grad_mask_partial, normalized_pair),
        num_groups,
        num_positions,
        pair_size,
        hidden_size,
        grad_packed.shape[-1],
        row_blocks,
        channel_blocks,
        mask_positions,
        mask is not None,
        need_grad_mask,
        need_left,
        need_right,
        *slot_demands,
        *(bias is not None for bias in biases),
        tile.block_rows,
        tile.block_channels,
        tile.block_reduction,
        *_projection_sources(normalized_pair, weights, tile, row_layout),
        tile.group_rows,
        input_precision=precision,
        fp16_accumulation=fp16_accumulation,
        mask_prefix=mask_prefix,
        mask_strides=mask_strides,
        share_activation=tile.share_activation,
        channel_major=channel_major,
        row_layout=row_layout,
        packed_layout=packed_layout,
        linear_ptr=linear,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    if grad_mask_partial is None or mask is None:
        return None
    grad_mask = torch.empty(mask.shape, device=mask.device, dtype=mask.dtype)
    _reduce_partials(grad_mask_partial, grad_mask, target=target, round_dtype=normalized_pair.dtype)
    return grad_mask
