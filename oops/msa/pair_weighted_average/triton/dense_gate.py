# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from oops.core.math import ceil_div, next_power_of_two
from oops.core.triton import paged_program_id, round_tf32, row_offset
from oops.runtime import cuda_device_caps, resolve_neg_preserving_broadcast, supported_triton_dot_precision
from oops.runtime.cuda import launch_program_tiles

from .generic import _projection_block_sequences, _projection_resources
from .kernel import PROJECTION_END, segment_rows
from .packed_layout import PackedPanel
from .profiles import _dense_normalized_gradient_config, _dense_projection_rows


@triton.jit
def _projection(
    x_ptr,
    weight_ptr,
    rows,
    columns,
    live,
    x_strides,
    weight_strides,
    channels: tl.constexpr,
    width: tl.constexpr,
    block_k: tl.constexpr,
    precision: tl.constexpr,
):
    acc = tl.zeros((rows.shape[0], columns.shape[0]), dtype=tl.float32)
    for start in range(0, channels, block_k):
        k = tl.cast(start, tl.int64) + tl.arange(0, block_k)
        x = tl.load(
            x_ptr + rows[:, None] * x_strides[0] + k[None, :] * x_strides[1],
            live[:, None] & (k[None, :] < channels),
            other=0,
        )
        w = tl.load(
            weight_ptr + k[:, None] * weight_strides[0] + columns[None, :] * weight_strides[1],
            (k[:, None] < channels) & (columns[None, :] < width),
            other=0,
        ).to(x.dtype)
        if precision == "tf32":
            x, w = round_tf32(x), round_tf32(w)
        acc = tl.dot(x, w, acc, input_precision=precision)
    return acc


@triton.jit
def _gate_rows(
    tile,
    seqs,
    tokens,
    prefix,
    prefix_strides,
    keyed_strides,
    block_rows: tl.constexpr,
    block_seqs: tl.constexpr,
):
    block_tokens: tl.constexpr = block_rows // block_seqs
    token_tiles = tl.cdiv(tl.cast(tokens, tl.int64), block_tokens)
    seq_tiles = tl.cdiv(tl.cast(seqs, tl.int64), block_seqs)
    lanes = tl.arange(0, block_rows)
    token = tile % token_tiles * block_tokens + lanes // block_seqs
    seq = tile // token_tiles % seq_tiles * block_seqs + lanes % block_seqs
    group = tile // (token_tiles * seq_tiles)
    rows = (group * seqs + seq) * tokens + token
    live = (seq < seqs) & (token < tokens)
    base = row_offset(group, prefix, prefix_strides)
    keyed_rows = base + seq * keyed_strides[0] + token * keyed_strides[1]
    return rows, keyed_rows, live


@triton.jit
def _keyed_offsets(keyed_rows, columns, keyed_strides, degree: tl.constexpr):
    keyed_columns = columns // degree * keyed_strides[2] + columns % degree * keyed_strides[3]
    return keyed_rows[:, None] + keyed_columns[None, :]


@triton.jit(do_not_specialize=("seqs", "tokens", "program_start"))
def _gate_projection_backward(
    norm_ptr,
    upstream_ptr,
    gate_weight_ptr,
    output_weight_ptr,
    average_ptr,
    gate_grad_ptr,
    gated_ptr,
    upstream_strides,
    gate_strides,
    output_strides,
    seqs,
    tokens,
    prefix,
    prefix_strides,
    keyed_strides,
    channels: tl.constexpr,
    width: tl.constexpr,
    degree: tl.constexpr,
    block_rows: tl.constexpr,
    block_seqs: tl.constexpr,
    block_width: tl.constexpr,
    block_k: tl.constexpr,
    precision: tl.constexpr,
    need_gate: tl.constexpr,
    need_average: tl.constexpr,
    need_gated: tl.constexpr,
    table,
    program_start=None,
):
    tile = paged_program_id(program_start)
    width_tiles: tl.constexpr = tl.cdiv(width, block_width)
    columns = tile % width_tiles * block_width + tl.arange(0, block_width)
    if table is not None:
        rows, keyed_rows, head_stride, live = segment_rows(
            table, seqs, tile // width_tiles, PROJECTION_END, block_rows, block_seqs, degree
        )
    else:
        rows, keyed_rows, live = _gate_rows(
            tile // width_tiles, seqs, tokens, prefix, prefix_strides, keyed_strides, block_rows, block_seqs
        )
    active = live[:, None] & (columns[None, :] < width)
    gate = _projection(
        norm_ptr, gate_weight_ptr, rows, columns, live, (channels, 1), gate_strides, channels, width, block_k, precision
    )
    gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    if need_gate or need_average:
        upstream = _projection(
            upstream_ptr,
            output_weight_ptr,
            rows,
            columns,
            live,
            upstream_strides,
            output_strides,
            channels,
            width,
            block_k,
            precision,
        )
    offsets = rows[:, None] * width + columns[None, :]
    if table is not None:
        keyed = keyed_rows[:, None] + (columns // degree * head_stride + columns % degree)[None, :]
    else:
        keyed = _keyed_offsets(keyed_rows, columns, keyed_strides, degree)
    if need_gate or need_gated:
        average = tl.load(average_ptr + keyed, active, other=0).to(tl.float32)
    if need_gate:
        grad_gate = ((upstream * average) * gate) * (1.0 - gate)
        tl.store(gate_grad_ptr + offsets, grad_gate, active)
    if need_gated:
        tl.store(gated_ptr + offsets, gate * average, active)
    if need_average:
        # Each program owns its average cells and may overwrite them after the gate products.
        tl.store(average_ptr + keyed, upstream * gate, active)


def _gate_backward(
    normalized: Tensor,
    upstream: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    average: Tensor,
    input_precision: str,
    *,
    need_gate: bool,
    need_average: bool,
    need_gated: bool,
    panel: PackedPanel | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    rows, channels = normalized.shape
    width = gate_weight.shape[0]
    gate_grad = normalized.new_empty((rows, width), dtype=torch.float32) if need_gate else None
    gated = normalized.new_empty((rows, width)) if need_gated else None
    upstream = resolve_neg_preserving_broadcast(upstream)
    gate_weight = resolve_neg_preserving_broadcast(gate_weight)
    output_weight = resolve_neg_preserving_broadcast(output_weight)
    target = cuda_device_caps(normalized.device)
    block_rows, _, seq_limit = _dense_projection_rows(target, normalized.dtype)
    block_width, block_k, _ = _projection_resources(rows, channels, width, normalized.dtype, True, block_rows)
    prefix = tuple(average.shape[:-4])
    strides = average.stride()
    if panel is None:
        seqs, tokens, _, degree = average.shape[-4:]
        block_seqs = _projection_block_sequences(average, block_rows, seq_limit)
        programs = math.prod(prefix) * ceil_div(seqs, block_seqs) * ceil_div(tokens, block_rows // block_seqs)
    else:
        seqs, tokens, degree = panel.table.shape[0], panel.tokens, panel.degree
        block_seqs, programs = panel.block_seqs, panel.projection_tiles
    programs *= ceil_div(width, block_width)
    launch_program_tiles(
        _gate_projection_backward,
        programs,
        normalized,
        upstream,
        gate_weight,
        output_weight,
        average,
        normalized if gate_grad is None else gate_grad,
        normalized if gated is None else gated,
        upstream.stride(),
        gate_weight.mT.stride(),
        output_weight.stride(),
        seqs,
        tokens,
        prefix,
        strides[:-4],
        strides[-4:],
        channels,
        width,
        degree,
        block_rows,
        block_seqs,
        block_width,
        block_k,
        supported_triton_dot_precision(input_precision, target),
        need_gate,
        need_average,
        need_gated,
        None if panel is None else panel.table,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return gate_grad, gated


@triton.jit
def _normalized_gradient(
    gate_grad_ptr,
    value_grad_ptr,
    gate_weight_ptr,
    value_weight_ptr,
    norm_grad_ptr,
    gate_strides,
    value_strides,
    count,
    width: tl.constexpr,
    channels: tl.constexpr,
    block_rows: tl.constexpr,
    block_channels: tl.constexpr,
    block_k: tl.constexpr,
    gate_precision: tl.constexpr,
    value_precision: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    channel_tiles: tl.constexpr = tl.cdiv(channels, block_channels)
    rows = tile // channel_tiles * block_rows + tl.arange(0, block_rows)
    columns = tile % channel_tiles * block_channels + tl.arange(0, block_channels)
    live = rows < count
    gate = _projection(
        gate_grad_ptr,
        gate_weight_ptr,
        rows,
        columns,
        live,
        (width, 1),
        gate_strides,
        width,
        channels,
        block_k,
        gate_precision,
    )
    value = _projection(
        value_grad_ptr,
        value_weight_ptr,
        rows,
        columns,
        live,
        (width, 1),
        value_strides,
        width,
        channels,
        block_k,
        value_precision,
    )
    # Each projection is rounded at its cast boundary before adding the two branches.
    dtype: tl.constexpr = norm_grad_ptr.dtype.element_ty
    merged = gate.to(dtype).to(tl.float32) + value.to(dtype).to(tl.float32)
    offsets = rows[:, None] * channels + columns[None, :]
    tl.store(norm_grad_ptr + offsets, merged, live[:, None] & (columns[None, :] < channels))


def _normalized_backward(
    gate_grad: Tensor,
    value_grad: Tensor,
    gate_weight: Tensor,
    value_weight: Tensor,
    destination: Tensor,
    fp32_precision: str,
    input_precision: str,
) -> None:
    rows, channels = destination.shape
    width = gate_weight.shape[0]
    target = cuda_device_caps(destination.device)
    gate_weight = resolve_neg_preserving_broadcast(gate_weight)
    value_weight = resolve_neg_preserving_broadcast(value_weight)
    block_rows, reduction, warps, stages = _dense_normalized_gradient_config(target, width, fp32_precision)
    block_channels = max(16, min(64, next_power_of_two(channels)))
    block_k = max(16, min(reduction, next_power_of_two(width)))
    programs = ceil_div(rows, block_rows) * ceil_div(channels, block_channels)
    launch_program_tiles(
        _normalized_gradient,
        programs,
        gate_grad,
        value_grad,
        gate_weight,
        value_weight,
        destination,
        gate_weight.stride(),
        value_weight.stride(),
        rows,
        width,
        channels,
        block_rows,
        block_channels,
        block_k,
        supported_triton_dot_precision(fp32_precision, target),
        supported_triton_dot_precision(input_precision, target),
        num_warps=warps,
        num_stages=stages,
    )
