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

from dataclasses import dataclass

import torch
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNPhase, DenseFFNProblem
from oops.runtime import FLOAT32_DOT_IEEE, HALF_DTYPES, cuda_device_caps

from .profiles import SCHEDULE

_HOPPER = TargetSelector(backend="cuda", architectures=("sm90",))


@dataclass(frozen=True, slots=True)
class GateUpTile:
    rows: int
    outputs: int
    inputs: int
    stages: int
    separate_projections: bool = False
    paired_weights: bool = False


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
) -> DenseFFNConfig:
    aligned = (inputs * dtype.itemsize) % 16 == 0 and (outputs * dtype.itemsize) % 16 == 0
    problem = DenseFFNProblem(rows, outputs, inputs, dtype, phase, aligned=aligned, input_precision=input_precision)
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
    can_use_hopper = input.dtype in HALF_DTYPES or (input.dtype == torch.float32 and precision == FLOAT32_DOT_IEEE)
    if can_use_hopper and _HOPPER.matches(cuda_device_caps(input.device)):
        from .sm90 import _prepare_gate_up

        return _prepare_gate_up(input, gate_weight, up_weight, tile, single_gate, need_up_projection)
    return tile, None
