# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core.math import ceil_div
from oops.matmul.triton.fp8 import PROJECTION_ROWS, projection_block, projection_programs
from oops.matmul.triton.fp8_layout import FP8GroupLayout, FP8Operand, FP8Rows, FP8Weight
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import fp8_swiglu_kernel as kernel
from .fp8_routing import FP8Route
from .generic import _routing_scale

_FP32_TINY = torch.finfo(torch.float32).tiny
_E4M3 = torch.float8_e4m3fn
_E5M2 = torch.float8_e5m2
_ROUTE_SUM_ROWS = 128
_ROUTE_SUM_COLUMNS = 128
_GROUP_SCALE_WARPS = 8
_GROUP_SCALE_BLOCK = 2048
_PACK_ELEMENTS = 4096
_PACK_COLUMNS = 128


def _encode_prepared(
    prepared: Tensor,
    layout: FP8GroupLayout,
    partials: Tensor,
    *,
    dtype: torch.dtype,
    rowwise: bool,
    columnwise: bool,
    scale_out: Tensor | None = None,
) -> FP8Rows:
    r"""Encode the prepared projection epilogue using per-expert tile peaks."""
    rows, width = prepared.shape
    maximum = torch.finfo(dtype).max
    scale = scale_out if scale_out is not None else prepared.new_empty((layout.num_experts,), dtype=torch.float32)
    kernel._group_scales[(layout.num_experts,)](
        layout.starts,
        layout.sizes,
        partials,
        scale,
        maximum,
        _FP32_TINY,
        PROJECTION_ROWS,
        partials.shape[1],
        min(_GROUP_SCALE_BLOCK, triton.next_power_of_2(partials.numel())),
        num_warps=_GROUP_SCALE_WARPS,
    )
    row = prepared.new_empty((rows * width,), dtype=dtype) if rowwise else None
    column = prepared.new_empty((rows * width,), dtype=dtype) if columnwise else None
    columns = min(_PACK_COLUMNS, triton.next_power_of_2(width))
    block_rows = min(layout.alignment, _PACK_ELEMENTS // columns)
    grid = feature_grid(rows // block_rows, ceil_div(width, columns))
    kernel._pack_fp8[grid](
        prepared,
        layout.tiles,
        scale,
        row,
        column,
        width,
        block_rows,
        columns,
        rows // layout.alignment,
        layout.alignment,
        maximum,
        grid[2] > 1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return FP8Rows(
        width,
        prepared.dtype,
        row.view(torch.uint8) if row is not None else None,
        column.view(torch.uint8) if column is not None else None,
        scale if rowwise else None,
        scale if columnwise else None,
    )


def _project_gate_up(
    token_encoding: FP8Operand,
    route: FP8Route,
    weight: FP8Weight,
    scale: Tensor,
    dtype: torch.dtype,
    *,
    recompute: bool = False,
    need_projection: bool = False,
    need_activation: bool = True,
) -> tuple[Tensor | None, FP8Rows | None]:
    r"""Compute prepared SwiGLU rows or replay them directly into the transposed FP8 layout."""
    layout = route.layout
    groups, outputs, inputs = weight.shape
    rows, hidden = layout.capacity, outputs // 2
    projection_programs(layout, groups, outputs, inputs)
    data, input_scale = token_encoding.values, token_encoding.scale
    w, weight_scale = weight.storage.rowwise_data, weight.storage.rowwise_scale
    assert w is not None and weight_scale is not None
    # Each CTA keeps one output panel from each weight bank in registers.
    block_width, input_block = min(64, projection_block(hidden)), projection_block(inputs)
    columns = ceil_div(hidden, block_width)
    projections = data.new_empty((rows, outputs), dtype=dtype) if need_projection else None
    activation = data.new_empty((rows, hidden), dtype=_E4M3 if recompute else dtype) if need_activation else None
    partials = None if recompute else data.new_empty((rows // PROJECTION_ROWS, columns), dtype=torch.float32)
    weight_desc = TensorDescriptor.from_tensor(
        w.view(_E4M3).reshape(groups, outputs, inputs), [1, block_width, input_block]
    )
    launch_program_tiles(
        kernel._project_gate_up,
        (rows // PROJECTION_ROWS) * columns,
        data,
        route.order,
        weight_desc,
        layout.tiles,
        layout.starts,
        input_scale,
        weight_scale,
        projections,
        activation,
        partials,
        scale,
        rows,
        groups,
        hidden,
        inputs,
        route.inverse.shape[1],
        layout.alignment,
        PROJECTION_ROWS,
        block_width,
        input_block,
        tl.bfloat16 if dtype == torch.bfloat16 else tl.float16,
        torch.finfo(_E4M3).max,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    if not recompute:
        assert activation is not None and partials is not None
        return None, _encode_prepared(
            activation, layout, partials, dtype=_E4M3, rowwise=True, columnwise=False, scale_out=scale
        )
    encoded = (
        FP8Rows(hidden, dtype, None, activation.view(torch.uint8).flatten(), None, scale)
        if activation is not None
        else None
    )
    return projections, encoded


def _project_down_adjoint(
    upstream: FP8Rows,
    weight: FP8Weight,
    activation: FP8Rows | None,
    route: FP8Route,
    routing: Tensor,
    route_scale: float,
    *,
    projections: Tensor | None,
    route_out: Tensor | None,
) -> Tensor | None:
    r"""Write route gradients and return tile peaks for the in-place gate and up gradients."""
    need_dr = route_out is not None
    layout = route.layout
    groups, inputs, outputs = weight.shape
    rows = layout.capacity
    programs = projection_programs(layout, groups, outputs, inputs)
    data, upstream_scale = upstream.rowwise_data, upstream.rowwise_scale
    weight_data, weight_scale = weight.storage.columnwise_data, weight.storage.columnwise_scale
    if data is None or upstream_scale is None or weight_data is None or weight_scale is None:
        raise ValueError("FP8 routed adjoint requires encoded upstream rows and transposed weights")
    activation_data = activation.columnwise_data if activation is not None else None
    activation_scale = activation.columnwise_scale if activation is not None else None
    if need_dr and (activation_data is None or activation_scale is None):
        raise ValueError("FP8 routing gradient requires encoded columnwise activations")
    routes = route.order.numel()
    block_width = projection_block(outputs)
    input_block = projection_block(inputs)
    columns = ceil_div(outputs, block_width)
    grad_peaks = (
        data.new_empty((rows // PROJECTION_ROWS, columns), dtype=torch.float32) if projections is not None else None
    )
    upstream_desc = TensorDescriptor.from_tensor(data.view(_E5M2).reshape(rows, inputs), [PROJECTION_ROWS, input_block])
    weight_values = weight_data.view(_E4M3).reshape(groups, outputs, inputs)
    weight_desc = TensorDescriptor.from_tensor(weight_values, [1, block_width, input_block])
    activation_values = activation_data.view(_E4M3) if need_dr and activation_data is not None else None
    partial = data.new_empty((rows, columns), dtype=torch.float32) if need_dr and columns > 1 else route_out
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
        projections,
        grad_peaks,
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
        need_dr,
        columns,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False,
    )
    if need_dr and columns > 1:
        kernel._route_adjoint_sum[(ceil_div(routes, _ROUTE_SUM_ROWS),)](
            route.inverse,
            partial,
            route_out,
            routes,
            columns,
            min(_ROUTE_SUM_COLUMNS, triton.next_power_of_2(columns)),
            _ROUTE_SUM_ROWS,
            num_warps=4,
        )
    return grad_peaks
