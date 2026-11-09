# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, maximum_nan
from oops.matmul.triton.fp8_encoding import encode_fp8, fp8_scale


@triton.jit
def _project_gate_up(
    input_ptr,
    order_ptr,
    weight_desc,
    tiles_ptr,
    starts_ptr,
    input_scale_ptr,
    weight_scale_ptr,
    projection_ptr,
    activation_ptr,
    partial_ptr,
    scale_ptr,
    ROWS: tl.constexpr,
    EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    INPUTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    PREPARED: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    program_start=None,
):
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    columns: tl.constexpr = triton.cdiv(HIDDEN, OUTPUT_BLOCK)
    row = (tile // columns * ROW_BLOCK).to(tl.int32)
    if row >= ROWS - (EXPERTS - 1) * ALIGNMENT:  # noqa: SIM102
        if row >= tl.load(starts_ptr + EXPERTS):
            return
    column = (tile % columns * OUTPUT_BLOCK).to(tl.int32)
    pitch: tl.constexpr = ROWS // ALIGNMENT
    tile_id = row // ALIGNMENT
    group = tl.load(tiles_ptr + 4 * pitch + tile_id)
    scale = tl.load(input_scale_ptr) * tl.load(weight_scale_ptr + group)
    rows = row + tl.arange(0, ROW_BLOCK)
    # Gather quantized tokens directly, sharing each input panel across gate and up.
    start = tl.load(tiles_ptr + tile_id)
    source = tl.load(tiles_ptr + 2 * pitch + tile_id)
    count = tl.load(tiles_ptr + 3 * pitch + tile_id)
    valid = rows - start < count
    assignment = tl.load(order_ptr + source.to(tl.int64) + rows - start, valid, other=0)
    token = (assignment // TOP_K).to(tl.int64)
    gate = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
    up = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
    for step in tl.range(triton.cdiv(INPUTS, INPUT_BLOCK), num_stages=3):
        channel = step * INPUT_BLOCK
        lanes = channel + tl.arange(0, INPUT_BLOCK)
        left = tl.load(
            input_ptr + token[:, None] * INPUTS + lanes[None, :],
            valid[:, None] & (lanes[None, :] < INPUTS),
            other=0.0,
            eviction_policy="evict_last",
        )
        wgate = weight_desc.load([group, column, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK)
        wup = weight_desc.load([group, column + HIDDEN, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK)
        gate += tl.dot(left, wgate.T)
        up += tl.dot(left, wup.T)
    outputs = column + tl.arange(0, OUTPUT_BLOCK)
    active = outputs[None, :] < HIDDEN
    # Preserve both half-precision rounding points of the standalone projections.
    g = (gate * scale).to(PREPARED)
    u = (up * scale).to(PREPARED)
    if projection_ptr is not None:
        offset = rows[:, None].to(tl.int64) * (2 * HIDDEN) + outputs[None, :]
        tl.store(projection_ptr + offset, g, active)
        tl.store(projection_ptr + offset + HIDDEN, u, active)
    if activation_ptr is not None:
        x = g.to(tl.float32)
        act = (x * tl.sigmoid(x) * u.to(tl.float32)).to(PREPARED)
        if partial_ptr is not None:
            magnitude = tl.where(active, tl.abs(act.to(tl.float32)), 0.0)
            peak = tl.reduce(tl.reduce(magnitude, 1, maximum_nan), 0, maximum_nan)
            tl.store(partial_ptr + tile, peak)
            tl.store(activation_ptr + rows[:, None].to(tl.int64) * HIDDEN + outputs[None, :], act, active)
        else:
            packed = encode_fp8(act, tl.load(scale_ptr + group), MAX_VALUE).to(tl.float8e4nv)
            base = (tile_id.to(tl.int64) * HIDDEN + outputs[:, None]) * ALIGNMENT
            address = base + (rows % ALIGNMENT)[None, :]
            tl.store(activation_ptr + address, packed.T, outputs[:, None] < HIDDEN)


@triton.jit
def _group_peak(
    starts_ptr,
    sizes_ptr,
    partial_ptr,
    group,
    ROW_BLOCK: tl.constexpr,
    COLUMN_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    first = tl.load(starts_ptr + group).to(tl.int64) // ROW_BLOCK * COLUMN_TILES
    count = tl.load(sizes_ptr + group).to(tl.int64) // ROW_BLOCK * COLUMN_TILES
    lanes = tl.arange(0, BLOCK)
    magnitude = tl.full((BLOCK,), 0, tl.float32)
    for chunk in range(tl.cdiv(count, BLOCK)):
        local = tl.cast(chunk, tl.int64) * BLOCK + lanes
        values = tl.load(partial_ptr + first + local, local < count, other=0)
        magnitude = maximum_nan(magnitude, values)
    return tl.reduce(magnitude, 0, maximum_nan)


@triton.jit
def _group_scales(
    starts_ptr,
    sizes_ptr,
    partial_ptr,
    scale_ptr,
    MAX_VALUE: tl.constexpr,
    TINY: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    COLUMN_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(0)
    peak = _group_peak(starts_ptr, sizes_ptr, partial_ptr, expert, ROW_BLOCK, COLUMN_TILES, BLOCK)
    tl.store(scale_ptr + expert, fp8_scale(peak, MAX_VALUE, TINY))


@triton.jit
def _pack_fp8(
    values_ptr,
    tiles_ptr,
    scale_ptr,
    row_ptr,
    column_ptr,
    WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    PAGED_COLUMNS: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    column_tile = tl.program_id(1).to(tl.int64)
    if PAGED_COLUMNS:
        column_tile = feature_tile_id()
        if column_tile >= tl.cdiv(WIDTH, COLUMN_BLOCK):
            return
    physical = tile // (ALIGNMENT // ROW_BLOCK)
    start = tl.load(tiles_ptr + physical).to(tl.int64)
    length = tl.load(tiles_ptr + TILE_COUNT + physical).to(tl.int64)
    group = tl.load(tiles_ptr + 4 * TILE_COUNT + physical)
    rows = tile * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    columns = column_tile * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    active = (rows[:, None] - start < length) & (columns[None, :] < WIDTH)
    scale = tl.load(scale_ptr + group)
    offset = rows[:, None] * WIDTH + columns[None, :]
    values = tl.load(values_ptr + offset, active, other=0)
    encoded = encode_fp8(values, scale, MAX_VALUE)
    if row_ptr is not None:
        tl.store(row_ptr + offset, encoded.to(row_ptr.dtype.element_ty), columns[None, :] < WIDTH)
    if column_ptr is not None:
        address = column_ptr + (physical * WIDTH + columns[:, None]) * ALIGNMENT + (rows % ALIGNMENT)[None, :]
        tl.store(address, encoded.to(column_ptr.dtype.element_ty).T, columns[:, None] < WIDTH)


@triton.jit
def _down_adjoint(
    upstream_desc,
    weight_desc,
    activation_ptr,
    tiles_ptr,
    starts_ptr,
    order_ptr,
    routing_ptr,
    upstream_scale_ptr,
    weight_scale_ptr,
    activation_scale_ptr,
    projection_ptr,
    grad_partials_ptr,
    route_partials_ptr,
    route_scale,
    ROUTE_TOKEN_STRIDE: tl.constexpr,
    ROUTE_SLOT_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    EXPERTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    INPUTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
    INPUT_BLOCK: tl.constexpr,
    EMIT_ROUTING: tl.constexpr,
    COLUMNS: tl.constexpr,
    program_start=None,
):
    tile = tl.program_id(0)
    if program_start is not None:
        tile = tile.to(tl.int64) + tl.cast(program_start, tl.int64)
    row = (tile // COLUMNS * ROW_BLOCK).to(tl.int32)
    # Only the reserved tail can be outside the device-computed expert extent.
    if row >= ROWS - (EXPERTS - 1) * ALIGNMENT:  # noqa: SIM102
        if row >= tl.load(starts_ptr + EXPERTS):
            return
    column = (tile % COLUMNS * OUTPUT_BLOCK).to(tl.int32)
    physical_tile = row // ALIGNMENT
    pitch: tl.constexpr = ROWS // ALIGNMENT
    group = tl.load(tiles_ptr + 4 * pitch + physical_tile)
    weight_scale = tl.load(weight_scale_ptr + group)
    result = tl.zeros((ROW_BLOCK, OUTPUT_BLOCK), tl.float32)
    for step in tl.range(triton.cdiv(INPUTS, INPUT_BLOCK), num_stages=3):
        channel = step * INPUT_BLOCK
        upstream = upstream_desc.load([row, channel])
        weight = weight_desc.load([group, column, channel]).reshape(OUTPUT_BLOCK, INPUT_BLOCK)
        result += tl.dot(upstream, weight.T)
    rows = row + tl.arange(0, ROW_BLOCK)
    outputs = column + tl.arange(0, OUTPUT_BLOCK)
    begin = tl.load(tiles_ptr + physical_tile)
    count = tl.load(tiles_ptr + 3 * pitch + physical_tile)
    live = rows - begin < count
    logical_start = tl.load(tiles_ptr + 2 * pitch + physical_tile)
    assignment = tl.load(order_ptr + logical_start.to(tl.int64) + rows - begin, live, other=0).to(tl.int64)
    token = assignment // TOP_K
    scale = tl.load(upstream_scale_ptr + token, live, other=1.0) * weight_scale
    activation_grad = result * scale[:, None]
    active_outputs = outputs[None, :] < OUTPUTS
    if EMIT_ROUTING:
        activation = tl.load(
            activation_ptr
            + (physical_tile.to(tl.int64) * OUTPUTS + outputs[None, :]) * ALIGNMENT
            + rows[:, None] % ALIGNMENT,
            active_outputs,
            other=0.0,
        ).to(tl.float32)
        activation *= tl.load(activation_scale_ptr + group)
        dot = tl.sum(tl.where(active_outputs, activation * activation_grad, 0.0), axis=1)
        if COLUMNS == 1:
            # Each live row owns a unique route slot, even for repeated expert IDs.
            tl.store(route_partials_ptr + assignment, dot * route_scale, live)
        else:
            tl.store(
                route_partials_ptr + rows.to(tl.int64) * COLUMNS + tile % COLUMNS,
                tl.where(live, dot * route_scale, 0.0),
            )
    if projection_ptr is not None:
        coefficient = tl.load(
            routing_ptr + token * ROUTE_TOKEN_STRIDE + (assignment % TOP_K) * ROUTE_SLOT_STRIDE,
            live,
            other=0.0,
        )
        # This tile owns both banks. Reuse them for the prepared gate/up gradients
        # after their final reads, and reduce the peaks before FP8 encoding.
        offset = rows[:, None].to(tl.int64) * (2 * OUTPUTS) + outputs[None, :]
        prepared: tl.constexpr = projection_ptr.dtype.element_ty
        gate = tl.load(projection_ptr + offset, active_outputs, other=0).to(tl.float32)
        up = tl.load(projection_ptr + offset + OUTPUTS, active_outputs, other=0).to(tl.float32)
        grad = ((activation_grad * route_scale) * coefficient[:, None]).to(prepared).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        silu = gate * sigmoid
        derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        dg = ((grad * up) * derivative).to(prepared)
        du = (grad * silu).to(prepared)
        tl.store(projection_ptr + offset, dg, active_outputs)
        tl.store(projection_ptr + offset + OUTPUTS, du, active_outputs)
        magnitude = maximum_nan(tl.abs(dg.to(tl.float32)), tl.abs(du.to(tl.float32)))
        peak = tl.reduce(tl.reduce(tl.where(active_outputs, magnitude, 0.0), 1, maximum_nan), 0, maximum_nan)
        tl.store(grad_partials_ptr + tile, peak)


@triton.jit
def _route_adjoint_sum(
    inverse_ptr,
    partial_ptr,
    output_ptr,
    routes,
    COLUMNS: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    assignments = tl.program_id(0).to(tl.int64) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    lanes = tl.arange(0, COLUMN_BLOCK)
    rows = tl.load(inverse_ptr + assignments, assignments < routes, other=0).to(tl.int64)
    total = tl.full((ROW_BLOCK, COLUMN_BLOCK), 0, tl.float32)
    for start in range(0, COLUMNS, COLUMN_BLOCK):
        columns = start + lanes
        total += tl.load(
            partial_ptr + rows[:, None] * COLUMNS + columns[None, :],
            (assignments[:, None] < routes) & (columns[None, :] < COLUMNS),
            other=0.0,
        )
    tl.store(output_ptr + assignments, tl.sum(total, axis=1), assignments < routes)
