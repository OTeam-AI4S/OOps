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

from oops.core._math import encode_runtime_index_half
from oops.core.triton import decode_runtime_index

from .cuda import cuda_device_context
from .predicates import is_compiling, is_external_fake

_COPY_BLOCK = 64


@triton.jit(
    do_not_specialize=("start", "count"),
)
def _store_chunk(output, start: tl.int64, low, high, count: tl.int32, block: tl.constexpr):
    lane = tl.arange(0, block)
    values = tl.full((block,), 0, tl.int64)
    for index in tl.static_range(block):
        values = tl.where(lane == index, decode_runtime_index(low[index], high[index]), values)
    tl.store(output + start + lane, values, mask=lane < count)


def copy_captured_metadata(table: Tensor, device: torch.device) -> Tensor:
    # Kernel arguments retain the geometry by value through graph replay.
    result = torch.empty(table.shape, dtype=table.dtype, device=device)
    data = table.reshape(-1).tolist()
    with cuda_device_context(device):
        for start in range(0, len(data), _COPY_BLOCK):
            payload = tuple(data[start : start + _COPY_BLOCK])
            count = len(payload)
            payload += (0,) * (_COPY_BLOCK - count)
            low = tuple(encode_runtime_index_half(value) for value in payload)
            high = tuple(encode_runtime_index_half(value >> 32) for value in payload)
            _store_chunk[(1,)](result, start, low, high, count, _COPY_BLOCK, num_warps=2)
    return result


def needs_capture_safe_copy(anchor: Tensor) -> bool:
    r"""Whether CPU layout metadata needs a capture-safe device copy."""
    if not anchor.is_cuda:
        return False
    if is_compiling():
        # Compiled programs may be captured after tracing finishes.
        return True
    if is_external_fake(anchor):
        return False
    with cuda_device_context(anchor.device):
        return torch.cuda.is_current_stream_capturing()


def copy_cpu_geometry_to_cuda_impl(table: Tensor, device: torch.device) -> Tensor:
    with cuda_device_context(device):
        if torch.cuda.is_current_stream_capturing():
            return copy_captured_metadata(table, device)
        return table.to(device=device, memory_format=torch.contiguous_format)


@torch.library.custom_op(
    "oops::_copy_cpu_geometry_to_cuda",
    mutates_args=(),
    device_types="cpu",
    schema="(Tensor table, Device device) -> Tensor",
)
def copy_cpu_geometry_to_cuda(table: Tensor, device: torch.device) -> Tensor:
    return copy_cpu_geometry_to_cuda_impl(table, device)


@copy_cpu_geometry_to_cuda.register_fake
def _copy_cpu_geometry_to_cuda_fake(table: Tensor, device: torch.device) -> Tensor:
    return table.new_empty(table.shape, device=device)
