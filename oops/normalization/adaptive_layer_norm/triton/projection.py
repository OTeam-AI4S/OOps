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

import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div
from oops.core.triton import paged_program_id, round_tf32
from oops.runtime.cuda import launch_program_tiles

from .source_owned import CompactPlan


@triton.jit
def _conditioning_projection_backward(
    dq_ptr,
    weight_ptr,
    dc_ptr,
    rows,
    weight_row_stride,
    weight_column_stride,
    projection_width: tl.constexpr,
    conditioning_width: tl.constexpr,
    block: tl.constexpr,
    precision: tl.constexpr,
    program_start=None,
):
    columns: tl.constexpr = tl.cdiv(conditioning_width, block)
    lane = tl.arange(0, block).to(tl.int64)
    tile = paged_program_id(program_start)
    m = tile // columns * block + lane
    n = tile % columns * block + lane
    acc = tl.full((block, block), 0, tl.float32)
    for first in range(0, projection_width, block):
        k = first + lane
        live = k < projection_width
        a = tl.load(
            dq_ptr + m[:, None] * projection_width + k[None, :],
            (m < rows)[:, None] & live[None, :],
            0,
        )
        b = tl.load(
            weight_ptr + k[:, None] * weight_row_stride + n[None, :] * weight_column_stride,
            live[:, None] & (n < conditioning_width)[None, :],
            0,
        )
        if precision == "tf32":
            a, b = round_tf32(a), round_tf32(b)
        acc = tl.dot(a, b, acc, input_precision=precision)
    dc = dc_ptr + m[:, None] * conditioning_width + n[None, :]
    tl.store(dc, acc, (m < rows)[:, None] & (n < conditioning_width)[None, :])


def _launch_conditioning_projection_backward(
    dq: Tensor,
    weight: Tensor,
    dc: Tensor,
    precision: str,
    plan: CompactPlan,
) -> None:
    rows, projection_width = dq.shape
    conditioning_width = plan.problem.conditioning_size
    tile = plan.projection_tile
    tiles = _ceil_div(rows, tile) * _ceil_div(conditioning_width, tile)
    launch_program_tiles(
        _conditioning_projection_backward,
        tiles,
        dq,
        weight,
        dc,
        rows,
        *weight.stride(),
        projection_width,
        conditioning_width,
        tile,
        precision,
        num_warps=plan.projection_num_warps,
    )
