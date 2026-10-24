# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNPhase, DenseFFNProblem
from oops.runtime import FLOAT32_DOT_IEEE, HALF_DTYPES, cuda_device_caps

from .profiles import SCHEDULE
from .profiles.sm80 import GROUPED_GATE_UP
from .profiles.sm89 import GROUPED_GATE_UP_PANEL as SM89_GATE_UP_PANEL
from .profiles.sm90 import GROUPED_GATE_UP_PANEL as SM90_GATE_UP_PANEL

_HOPPER = TargetSelector(backend="cuda", architectures=("sm90",))


@dataclass(frozen=True, slots=True)
class GateUpTile:
    rows: int
    outputs: int
    inputs: int
    stages: int
    separate_projections: bool = False
    paired_weights: bool = False
    num_warps: int | None = None
    group_m: int = 1


type GateUpDescriptors = tuple[TensorDescriptor, TensorDescriptor, TensorDescriptor | None, bool, bool]


def _select_dense_tile(
    rows: int,
    outputs: int,
    inputs: int,
    dtype: torch.dtype,
    phase: DenseFFNPhase,
    device: torch.device,
    *,
    input_precision: str = "ieee",
    vectorized: bool = True,
) -> DenseFFNConfig:
    # Triton specializes strides in elements, including for half-precision operands.
    aligned = inputs % 16 == 0 and outputs % 16 == 0
    problem = DenseFFNProblem(
        rows,
        outputs,
        inputs,
        dtype,
        phase,
        aligned=aligned,
        input_precision=input_precision,
        vectorized=vectorized,
    )
    return SCHEDULE.select(problem, cuda_device_caps(device))


def _prepare_gate_up_launch(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    precision: str,
    tile: GateUpTile,
    single_gate: bool,
    need_up_projection: bool,
) -> tuple[GateUpTile, GateUpDescriptors | None]:
    target = cuda_device_caps(input.device)
    can_use_hopper = input.dtype in HALF_DTYPES or (input.dtype == torch.float32 and precision == FLOAT32_DOT_IEEE)
    descriptors = None
    if can_use_hopper and _HOPPER.matches(target):
        from .sm90 import _prepare_gate_up

        tile, descriptors = _prepare_gate_up(input, gate_weight, up_weight, tile, single_gate, need_up_projection)
    elif not single_gate and input.dtype in HALF_DTYPES and GROUPED_GATE_UP.matches(target):
        config = GROUPED_GATE_UP.value
        groups, hidden = gate_weight.shape[:2]
        if input.shape[0] >= groups * config.block_m and hidden >= 4 * config.block_n:
            # Reuse weights across more rows while retaining the grouped GEMM contraction width.
            tile = replace(
                tile, rows=config.block_m, outputs=config.block_n, stages=config.num_stages, num_warps=config.num_warps
            )
    panel = SM90_GATE_UP_PANEL if descriptors is not None else SM89_GATE_UP_PANEL
    if input.dtype in HALF_DTYPES and panel.matches(target):
        # Reuse a weight panel across row tiles before streaming the next one.
        min_panel_bytes, group_m = panel.value
        groups, hidden, channels = gate_weight.shape
        weight_bytes = hidden * channels * gate_weight.element_size() * (1 + int(need_up_projection))
        if weight_bytes >= min_panel_bytes and input.shape[0] >= 2 * tile.rows * groups:
            tile = replace(tile, group_m=group_m)
    return tile, descriptors
