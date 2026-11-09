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

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, maximum_nan
from oops.matmul.triton.fp8_encoding import encode_fp8, fp8_scale


@triton.jit
def _load_gate_up(
    projection_ptr,
    rows,
    columns,
    mask,
    HIDDEN: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
):
    offset = rows[:, None] * P0 + columns[None, :] * P1
    gate = tl.load(projection_ptr + offset, mask, other=0).to(tl.float32)
    up = tl.load(projection_ptr + offset + HIDDEN * P1, mask, other=0).to(tl.float32)
    return gate, up


@triton.jit
def _load_activation(projection_ptr, rows, columns, mask, HIDDEN: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr):
    gate, up = _load_gate_up(projection_ptr, rows, columns, mask, HIDDEN, P0, P1)
    return (gate * tl.sigmoid(gate) * up).to(projection_ptr.dtype.element_ty)


@triton.jit
def _load_activation_grad(
    projection_ptr,
    upstream_ptr,
    rows,
    columns,
    mask,
    HIDDEN: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
):
    gate, up = _load_gate_up(projection_ptr, rows, columns, mask, HIDDEN, P0, P1)
    upstream = tl.load(upstream_ptr + rows[:, None] * G0 + columns[None, :] * G1, mask, other=0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
    return ((upstream * up) * derivative).to(projection_ptr.dtype.element_ty), (upstream * silu).to(
        projection_ptr.dtype.element_ty
    )


@triton.jit
def _amax_partials(
    projection_ptr,
    upstream_ptr,
    tiles_ptr,
    partial_ptr,
    HIDDEN: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    COLUMN_TILES: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    BACKWARD: tl.constexpr,
    PAGED_COLUMNS: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    column_tile = tl.program_id(1).to(tl.int64) if COLUMN_TILES > 1 else 0
    if PAGED_COLUMNS:
        column_tile = feature_tile_id()
        if column_tile >= COLUMN_TILES:
            return
    physical = tile // (ALIGNMENT // ROW_BLOCK)
    start = tl.load(tiles_ptr + physical).to(tl.int64)
    length = tl.load(tiles_ptr + TILE_COUNT + physical).to(tl.int64)
    rows = tile * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    columns = column_tile * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    active = (rows[:, None] - start < length) & (columns[None, :] < HIDDEN)
    if BACKWARD:
        gate, up = _load_activation_grad(projection_ptr, upstream_ptr, rows, columns, active, HIDDEN, P0, P1, G0, G1)
        magnitude = maximum_nan(tl.abs(gate.to(tl.float32)), tl.abs(up.to(tl.float32)))
    else:
        act = _load_activation(projection_ptr, rows, columns, active, HIDDEN, P0, P1)
        magnitude = tl.abs(act.to(tl.float32))
    maximum = tl.reduce(tl.reduce(magnitude, 1, maximum_nan), 0, maximum_nan)
    tl.store(partial_ptr + tile * COLUMN_TILES + column_tile, maximum)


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
    projection_ptr,
    upstream_ptr,
    tiles_ptr,
    scale_ptr,
    row_ptr,
    column_ptr,
    HIDDEN: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    MAX_VALUE: tl.constexpr,
    SAVE_ROW: tl.constexpr,
    SAVE_COLUMN: tl.constexpr,
    BACKWARD: tl.constexpr,
    COLUMN_FIRST: tl.constexpr,
    PAGED_FEATURES: tl.constexpr,
):
    tile = tl.program_id(1 if COLUMN_FIRST else 0).to(tl.int64)
    column_tile = tl.program_id(0 if COLUMN_FIRST else 1).to(tl.int64)
    if PAGED_FEATURES:
        if COLUMN_FIRST:
            tile = feature_tile_id()
            if tile >= TILE_COUNT * (ALIGNMENT // ROW_BLOCK):
                return
        else:
            column_tile = feature_tile_id()
            if column_tile >= tl.cdiv(HIDDEN, COLUMN_BLOCK):
                return
    physical = tile // (ALIGNMENT // ROW_BLOCK)
    start = tl.load(tiles_ptr + physical).to(tl.int64)
    length = tl.load(tiles_ptr + TILE_COUNT + physical).to(tl.int64)
    group = tl.load(tiles_ptr + 4 * TILE_COUNT + physical)
    rows = tile * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    columns = column_tile * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    active = (rows[:, None] - start < length) & (columns[None, :] < HIDDEN)
    scale = tl.load(scale_ptr + group)
    width: tl.constexpr = 2 * HIDDEN if BACKWARD else HIDDEN
    if BACKWARD:
        gate, up = _load_activation_grad(projection_ptr, upstream_ptr, rows, columns, active, HIDDEN, P0, P1, G0, G1)
        encoded = encode_fp8(gate, scale, MAX_VALUE).to(row_ptr.dtype.element_ty)
        encoded_up = encode_fp8(up, scale, MAX_VALUE).to(row_ptr.dtype.element_ty)
    else:
        act = _load_activation(projection_ptr, rows, columns, active, HIDDEN, P0, P1)
        encoded = encode_fp8(act, scale, MAX_VALUE).to(row_ptr.dtype.element_ty)
    if SAVE_ROW:
        address = row_ptr + rows[:, None] * width + columns[None, :]
        tl.store(address, encoded, columns[None, :] < HIDDEN)
        if BACKWARD:
            tl.store(address + HIDDEN, encoded_up, columns[None, :] < HIDDEN)
    if SAVE_COLUMN:
        address = column_ptr + (physical * width + columns[:, None]) * ALIGNMENT + (rows % ALIGNMENT)[None, :]
        tl.store(address, encoded.T, columns[:, None] < HIDDEN)
        if BACKWARD:
            tl.store(address + HIDDEN * ALIGNMENT, encoded_up.T, columns[:, None] < HIDDEN)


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
    activation_grad_ptr,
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
    EMIT_ACTIVATION: tl.constexpr,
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
        tl.store(
            route_partials_ptr + rows.to(tl.int64) * COLUMNS + tile % COLUMNS,
            tl.where(live, dot * route_scale, 0.0),
        )
    if EMIT_ACTIVATION:
        coefficient = tl.load(
            routing_ptr + token * ROUTE_TOKEN_STRIDE + (assignment % TOP_K) * ROUTE_SLOT_STRIDE,
            live,
            other=0.0,
        )
        tl.store(
            activation_grad_ptr + rows[:, None].to(tl.int64) * OUTPUTS + outputs[None, :],
            (activation_grad * route_scale) * coefficient[:, None],
            active_outputs,
        )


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
