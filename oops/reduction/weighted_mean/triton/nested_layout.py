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

from oops.runtime import cuda_device_context


def _device_table(records: list[tuple[int, ...]], device: torch.device) -> Tensor:
    # Capture retains the pinned source in the graph's host allocator pool.
    with cuda_device_context(device):
        return torch.tensor(records, dtype=torch.int64, device="cpu", pin_memory=True).to(device, non_blocking=True)


@triton.jit
def _sample_record(records, task, samples: tl.constexpr, width: tl.constexpr):
    low = tl.full(task.shape, 0, tl.int64)
    high = tl.full(task.shape, samples - 1, tl.int64)
    for _ in range(samples.bit_length()):
        mid = low + (high - low) // 2
        right = task >= tl.load(records + mid * width)
        high = tl.where((low < high) & ~right, mid, high)
        low = tl.where(right & (low < high), mid + 1, low)
    record = records + low * width
    previous = tl.load(record - width, low > 0, other=0)
    return record, previous


@triton.jit
def _packed_row(records, row, samples: tl.constexpr, rank: tl.constexpr):
    dims: tl.constexpr = rank - 1
    record, start = _sample_record(records, row, samples, 6 + 3 * dims)
    index = row - start
    x = tl.load(record + 1)
    w = tl.load(record + 2)
    for axis in tl.static_range(dims - 1, -1, -1):
        extent = tl.load(record + 6 + axis)
        coordinate = index % extent
        index //= extent
        x += coordinate * tl.load(record + 6 + dims + axis)
        w += coordinate * tl.load(record + 6 + 2 * dims + axis)
    return x, w, tl.load(record + 3), tl.load(record + 4), tl.load(record + 5)
