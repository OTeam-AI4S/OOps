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

import torch
import triton
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core._math import _ceil_div
from oops.matmul.triton.fp8 import (
    PROJECTION_ROWS,
    projection_programs,
)
from oops.matmul.triton.fp8_layout import FP8GroupLayout, FP8Rows, FP8Weight
from oops.runtime import CUDA_MAX_GRID_YZ, cuda_device_context
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import fp8_swiglu_kernel as kernel
from .fp8_routing import FP8Route
from .generic import _routing_scale
from .profiles import fp8_swiglu_config
from .schedule import FP8SwiGLUConfig, FP8SwiGLUContext

_FP32_TINY = torch.finfo(torch.float32).tiny
_E4M3 = torch.float8_e4m3fn
_E5M2 = torch.float8_e5m2
_ROUTE_SUM_ROWS = 128
_ROUTE_SUM_COLUMNS = 128
_GROUP_SCALE_WARPS = 8
_GROUP_SCALE_BLOCK = 2048


def _prepare_swiglu_rows(
    projections: Tensor,
    layout: FP8GroupLayout,
    *,
    rowwise: bool,
    columnwise: bool,
    scale: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> FP8Rows:
    r"""Encode padded SwiGLU activations, optionally using or filling a per-expert scale buffer."""
    return _prepare_swiglu(
        projections, None, layout, rowwise=rowwise, columnwise=columnwise, scale=scale, scale_out=scale_out
    )


def _prepare_swiglu_grad_rows(
    projections: Tensor,
    upstream: Tensor,
    layout: FP8GroupLayout,
    *,
    rowwise: bool,
    columnwise: bool,
    scale: Tensor | None = None,
) -> FP8Rows:
    r"""Encode the padded gate and up cotangents with per-expert E5M2 scales."""
    return _prepare_swiglu(projections, upstream, layout, rowwise=rowwise, columnwise=columnwise, scale=scale)


def _project_down_adjoint(
    upstream: FP8Rows,
    weight: FP8Weight,
    activation: FP8Rows | None,
    route: FP8Route,
    routing: Tensor,
    route_scale: float,
    *,
    need_da: bool,
    need_dr: bool,
    route_out: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    r"""Apply the down projection and return the selected activation and routing gradients."""
    if not (need_da or need_dr):
        return None, None
    layout = route.layout
    groups, inputs, outputs = weight.shape
    rows = layout.capacity
    projection_programs(layout, groups, outputs, inputs)
    data, upstream_scale = upstream.rowwise_data, upstream.rowwise_scale
    weight_data, weight_scale = weight.storage.columnwise_data, weight.storage.columnwise_scale
    if data is None or upstream_scale is None or weight_data is None or weight_scale is None:
        raise ValueError("FP8 routed adjoint requires encoded upstream rows and transposed weights")
    activation_data = activation.columnwise_data if activation is not None else None
    activation_scale = activation.columnwise_scale if activation is not None else None
    if need_dr and (activation_data is None or activation_scale is None):
        raise ValueError("FP8 routing gradient requires encoded columnwise activations")
    routes = route.order.numel()
    dr = (data.new_empty(routing.shape, dtype=torch.float32) if route_out is None else route_out) if need_dr else None
    if routes == 0:
        da = data.new_zeros((rows, outputs), dtype=upstream.prepared_dtype) if need_da else None
        return da, dr

    config = fp8_swiglu_config(FP8SwiGLUContext(hidden=outputs, outputs=outputs, backward=True), data.device)
    block_width = config.down_output_block
    input_block = config.down_input_block
    columns = _ceil_div(outputs, block_width)
    programs = (rows // PROJECTION_ROWS) * columns
    da = data.new_empty((rows, outputs), dtype=upstream.prepared_dtype) if need_da else None
    route_grid = _ceil_div(routes, _ROUTE_SUM_ROWS)
    with cuda_device_context(data.device):
        upstream_desc = TensorDescriptor.from_tensor(
            data.view(torch.float8_e5m2).reshape(rows, inputs), [PROJECTION_ROWS, input_block]
        )
        weight_values = weight_data.view(torch.float8_e4m3fn).reshape(groups, outputs, inputs)
        weight_desc = TensorDescriptor.from_tensor(weight_values, [1, block_width, input_block])
        activation_values = (
            activation_data.view(torch.float8_e4m3fn) if need_dr and activation_data is not None else None
        )
        partial = data.new_empty((rows, columns), dtype=torch.float32) if need_dr else None
        routing = routing.resolve_neg()
        launch_program_tiles(
            kernel._down_adjoint,
            programs,
            upstream_desc,
            weight_desc,
            activation_values,
            layout.tiles,
            layout.starts,
            route.order,
            routing,
            upstream_scale,
            weight_scale,
            activation_scale,
            da,
            partial,
            _routing_scale(route_scale),
            *routing.stride(),
            rows,
            groups,
            outputs,
            inputs,
            routing.shape[1],
            layout.alignment,
            PROJECTION_ROWS,
            block_width,
            input_block,
            need_da,
            need_dr,
            columns,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
        if need_dr:
            kernel._route_adjoint_sum[(route_grid,)](
                route.inverse,
                partial,
                dr,
                routes,
                columns,
                min(_ROUTE_SUM_COLUMNS, triton.next_power_of_2(columns)),
                _ROUTE_SUM_ROWS,
                num_warps=4,
            )
    return da, dr


def _activation_partials(
    projections: Tensor,
    upstream: Tensor | None,
    layout: FP8GroupLayout,
    config: FP8SwiGLUConfig,
) -> tuple[Tensor, int, int]:
    backward = upstream is not None
    derivative = upstream if upstream is not None else projections
    hidden = projections.shape[1] // 2
    columns = min(triton.next_power_of_2(hidden), config.amax_max_columns)
    rows, warps = config.amax_rows, config.amax_warps
    row_tiles, column_tiles = layout.capacity // rows, triton.cdiv(hidden, columns)
    partials = torch.empty((row_tiles * column_tiles,), device=projections.device, dtype=torch.float32)
    grid = feature_grid(row_tiles, column_tiles)
    kernel._amax_partials[grid](
        projections,
        derivative,
        layout.tiles,
        partials,
        hidden,
        *projections.stride(),
        *derivative.stride(),
        rows,
        columns,
        column_tiles,
        layout.capacity // layout.alignment,
        layout.alignment,
        backward,
        grid[2] > 1,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return partials, rows, column_tiles


def _prepare_swiglu(
    projections: Tensor,
    upstream: Tensor | None,
    layout: FP8GroupLayout,
    *,
    rowwise: bool,
    columnwise: bool,
    scale: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> FP8Rows:
    backward = upstream is not None
    hidden = projections.shape[1] // 2
    width = 2 * hidden if backward else hidden
    dtype = projections.dtype
    if not (rowwise or columnwise):
        return FP8Rows(width, dtype, None, None, None, None)

    storage_dtype = _E5M2 if backward else _E4M3
    maximum = torch.finfo(storage_dtype).max
    experts = layout.num_experts
    tile_count = layout.capacity // layout.alignment
    config = fp8_swiglu_config(
        FP8SwiGLUContext(
            hidden=hidden,
            outputs=width,
            backward=backward,
            columnwise_only=columnwise and not rowwise,
        ),
        projections.device,
    )
    pack_rows, columns, warps = config.pack_rows, config.pack_columns, config.pack_warps
    pack_row_tiles = layout.capacity // pack_rows
    pack_tiles = triton.cdiv(hidden, columns)
    row = torch.empty((layout.capacity * width,), device=projections.device, dtype=storage_dtype) if rowwise else None
    column = (
        torch.empty((layout.capacity * width,), device=projections.device, dtype=storage_dtype) if columnwise else None
    )
    assert scale is None or scale_out is None
    needs_scale = scale is None
    if scale is None:
        scale = scale_out
    if scale is None:
        scale = torch.empty((experts,), device=projections.device, dtype=torch.float32)
    if pack_row_tiles:
        derivative = upstream if upstream is not None else projections
        with cuda_device_context(projections.device):
            if needs_scale:
                partials, amax_rows, amax_tiles = _activation_partials(projections, upstream, layout, config)
                kernel._group_scales[(experts,)](
                    layout.starts,
                    layout.sizes,
                    partials,
                    scale,
                    maximum,
                    _FP32_TINY,
                    amax_rows,
                    amax_tiles,
                    min(_GROUP_SCALE_BLOCK, triton.next_power_of_2(partials.numel())),
                    num_warps=_GROUP_SCALE_WARPS,
                )
            # Keep neighboring 64-byte row fragments adjacent in the launch order.
            column_first = (
                backward and rowwise and columns == 64 and pack_tiles > 1 and pack_row_tiles <= CUDA_MAX_GRID_YZ
            )
            pack_grid = feature_grid(*(pack_tiles, pack_row_tiles) if column_first else (pack_row_tiles, pack_tiles))
            kernel._pack_fp8[pack_grid](
                projections,
                derivative,
                layout.tiles,
                scale,
                row if row is not None else column,
                column if column is not None else row,
                hidden,
                *projections.stride(),
                *derivative.stride(),
                pack_rows,
                columns,
                tile_count,
                layout.alignment,
                maximum,
                rowwise,
                columnwise,
                backward,
                column_first,
                pack_grid[2] > 1,
                num_warps=warps,
                enable_fp_fusion=False,
            )
    elif needs_scale:
        scale.fill_(1.0)
    return FP8Rows(
        width,
        dtype,
        row.view(torch.uint8) if row is not None else None,
        column.view(torch.uint8) if column is not None else None,
        scale if rowwise else None,
        scale if columnwise else None,
    )
