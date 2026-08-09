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

from oops.core import TargetDescriptor, TargetSelector
from oops.runtime import CUDA_MAX_GRID_X, HALF_DTYPES, unsupported

from .schedule import PROFILED_HEAD_TILE, AttentionTile

_HOPPER = TargetSelector(backend="cuda", architectures=("sm90",))


def _fuse_value_accumulator(target: TargetDescriptor, dtype: torch.dtype, block_channel: int) -> bool:
    return _HOPPER.matches(target) and dtype in HALF_DTYPES and block_channel == PROFILED_HEAD_TILE


def _program_count(target: TargetDescriptor, tile: AttentionTile, uniform_tiles: int) -> int:
    if 0 < uniform_tiles <= CUDA_MAX_GRID_X:
        return uniform_tiles
    multiprocessors = target.resources.multiprocessor_count
    if multiprocessors is None:
        raise unsupported("triangle_attention", "persistent launches require the target multiprocessor count")
    return min(multiprocessors * tile.programs_per_multiprocessor, CUDA_MAX_GRID_X)
