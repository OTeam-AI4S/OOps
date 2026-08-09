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
import triton.language as tl
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context


def invert_permutation(permutation: Tensor) -> Tensor:
    inverse = torch.empty_like(permutation)
    size = permutation.numel()
    if size:
        block = 256
        grid = (min(triton.cdiv(size, block), CUDA_MAX_GRID_X),)
        with cuda_device_context(permutation.device):
            _invert_permutation[grid](permutation, inverse, size, block, num_warps=4)
    return inverse


@triton.jit
def _invert_permutation(permutation, inverse, size, block: tl.constexpr) -> None:
    start = tl.program_id(0).to(tl.int64) * block
    stride = tl.num_programs(0).to(tl.int64) * block
    lane = tl.arange(0, block)
    for offset in tl.range(start, tl.cast(size, tl.int64), stride):
        position = offset + lane
        live = position < size
        destination = tl.load(permutation + position, live, other=0)
        tl.store(inverse + destination, position, live)
