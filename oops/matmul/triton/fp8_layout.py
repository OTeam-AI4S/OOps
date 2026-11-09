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

from oops.core._math import _ceil_div

FP8_ROW_ALIGNMENT = 128
_PROJECTION_ALIGNMENT = 16


def aligned_fp8_channels(channels: int) -> int:
    return _ceil_div(channels, _PROJECTION_ALIGNMENT) * _PROJECTION_ALIGNMENT


@dataclass(frozen=True, slots=True)
class FP8Operand:
    values: Tensor
    scale: Tensor


@dataclass(frozen=True, slots=True)
class FP8Rows:
    channels: int
    prepared_dtype: torch.dtype
    rowwise_data: Tensor | None
    columnwise_data: Tensor | None
    rowwise_scale: Tensor | None
    columnwise_scale: Tensor | None


@dataclass(frozen=True, slots=True)
class FP8Weight:
    storage: FP8Rows
    shape: torch.Size


@dataclass(frozen=True, slots=True)
class FP8GroupLayout:
    num_experts: int
    capacity: int
    alignment: int
    sizes: Tensor
    starts: Tensor
    tiles: Tensor
