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
from oops.core._math import _ceil_div
from oops.runtime import (
    FLOAT32_DOT_IEEE,
    HALF_DTYPES,
    cuda_device_caps,
    native_matmul_fp16_accumulation_enabled,
)

_AMPERE = TargetSelector(backend="cuda", architectures=("sm80",))
_ADA = TargetSelector(backend="cuda", architectures=("sm89",))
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


def _dense_projection_tile(
    input: Tensor,
    hidden: int,
    state: int | None = None,
    *,
    backward: bool = False,
) -> tuple[int, int, int, int, int] | None:
    if input.dtype not in HALF_DTYPES:
        return None
    if input.dtype is torch.float16 and state is not None and native_matmul_fp16_accumulation_enabled(state):
        return None
    target = cuda_device_caps(input.device)
    if target.backend != "cuda" or "bf16_tensor_core" not in target.features:
        return None
    rows, channels = input.shape
    sms = target.resources.multiprocessor_count or 1
    smem_limit = target.resources.shared_memory_per_block or 0
    if smem_limit < 140 * 1024:
        if backward:
            return 64, 32, 32, 4, 2
        if _ceil_div(rows, 64) * _ceil_div(hidden, 32) < sms:
            return 64, 32, 64, 4, 2
        return 64, 64, 32, 4, 2
    if backward:
        return 128, 32, 32, 4, 3
    if _ceil_div(rows, 64) * _ceil_div(hidden, 32) < sms:
        return 64, 32, 64, 4, 2
    if _HOPPER.matches(target) and _ceil_div(rows, 128) * _ceil_div(hidden, 64) >= sms:
        return 128, 64, 64, 8, 3
    if channels * input.element_size() % 16:
        # Wider output tiles improve unaligned-weight loads when the grid can still fill the device.
        if _ceil_div(rows, 128) * _ceil_div(hidden, 128) >= 2 * sms:
            return 128, 128, 32, 8, 2
        return 128, 64, 32, 4, 3
    return 128, 32, 32, 4, 3


def _grouped_gradient_layout(device: torch.device) -> tuple[bool, bool, bool]:
    target = cuda_device_caps(device)
    ada = _ADA.matches(target)
    # Hopper can use one tensor descriptor for the concatenated input projection.
    return not _HOPPER.matches(target), ada, ada or _AMPERE.matches(target)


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
