# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.matmul.triton import grouped_mm_projection_plan
from oops.matmul.triton.schedule import ROW_EXPERT_BLOCK, GroupedMMProblem
from oops.runtime import CUDA_MAX_GRID_X, empty_contiguous

from .dispatch import GateUpTile, _prepare_gate_up_launch
from .kernel import _grouped_gate_up


def _grouped_activation(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    offsets: Tensor,
    precision: str,
    upstream: Tensor | None = None,
    *,
    need_activation: bool = False,
    need_gate: bool = False,
    need_up: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    single_gate = need_up and not (need_gate or need_activation)
    if single_gate:
        up_weight = gate_weight
    rows, channels = input.shape
    groups, hidden = gate_weight.shape[:2]
    contiguous = input.stride(1) == 1 and all(
        value.stride(1) == 1 or value.stride(2) == 1 for value in (gate_weight, up_weight)
    )
    plan = grouped_mm_projection_plan(
        GroupedMMProblem(rows, groups, channels, 2 * hidden, input.dtype, contiguous), input.device
    )
    config = plan.config
    tile = GateUpTile(
        config.block_rows,
        config.block_outputs if single_gate else config.block_outputs // 2,
        config.block_inputs,
        config.project_num_stages,
        separate_projections=True,
    )
    tile, descriptors = _prepare_gate_up_launch(
        input, gate_weight, up_weight, precision, tile, single_gate, need_activation or need_gate
    )
    tile_count = (
        (rows // tile.rows + groups) * ceil_div(hidden, tile.outputs)
        if tile.separate_projections or tile.paired_weights
        else plan.tile_count
    )
    physical_grid = min(tile_count, CUDA_MAX_GRID_X)
    activation = None
    activation_destination: Tensor | None = input
    if need_activation:
        if upstream is None:
            activation = empty_contiguous((rows, hidden), device=input.device, dtype=input.dtype)
            activation_destination = activation
        else:
            activation = upstream
            activation_destination = None
    gradient_columns = (int(need_gate) + int(need_up)) * hidden
    gradient = (
        empty_contiguous((rows, gradient_columns), device=input.device, dtype=input.dtype) if gradient_columns else None
    )
    if rows:
        offsets = offsets.resolve_neg()
        input_desc, gate_desc, up_desc, gate_transposed, up_transposed = descriptors or (
            None,
            None,
            None,
            False,
            False,
        )
        _grouped_gate_up[(physical_grid,)](
            input,
            gate_weight,
            up_weight,
            offsets,
            upstream if upstream is not None else input,
            activation_destination,
            gradient if gradient is not None else input,
            input_desc,
            gate_desc,
            up_desc,
            *input.stride(),
            *gate_weight.stride(),
            *up_weight.stride(),
            offsets.stride(0),
            tile_count,
            GRID_STRIDE=physical_grid < tile_count,
            CHANNELS=channels,
            HIDDEN=hidden,
            GROUPS=groups,
            GROUP_M=tile.group_m,
            GROUP_BLOCK=min(ROW_EXPERT_BLOCK, next_power_of_two(groups)),
            ROW_BLOCK=tile.rows,
            OUTPUT_BLOCK=tile.outputs,
            INPUT_BLOCK=tile.inputs,
            PRECISION=precision,
            NEED_ACTIVATION=need_activation,
            NEED_GATE=need_gate,
            NEED_UP=need_up,
            SEPARATE_PROJECTIONS=tile.separate_projections,
            USE_TMA=descriptors is not None,
            GATE_TRANSPOSED=gate_transposed,
            UP_TRANSPOSED=up_transposed,
            PAIRED_WEIGHTS=tile.paired_weights,
            NEGATIVE_GATE=input.is_neg() != gate_weight.is_neg(),
            NEGATIVE_UP=input.is_neg() != up_weight.is_neg(),
            num_warps=tile.num_warps or config.num_warps,
            num_stages=tile.stages,
            enable_fp_fusion=False,
        )
    return activation, gradient
