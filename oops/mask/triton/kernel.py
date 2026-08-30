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

import triton.language as tl
from triton import jit  # type: ignore[attr-defined]

from .._abi import PAIR_LAYOUT_FIELDS

_PAIR_LAYOUT_FIELDS = tl.constexpr(PAIR_LAYOUT_FIELDS)


@jit
def _mask_program_id(program_start):
    program = tl.program_id(0)
    if program_start is not None:
        program = program.to(tl.int64) + tl.cast(program_start, tl.int64)
    return program


@jit
def _layout_row(layout, members, program, fields: tl.constexpr, end_field: tl.constexpr):
    # Records cover disjoint, consecutive program ranges.
    low = tl.full((), 0, tl.int64)
    high = tl.cast(members, tl.int64)
    while low < high:
        middle = low + (high - low) // 2
        end = tl.load(layout + middle * fields + end_field)
        before_end = program < end
        low = tl.where(before_end, low, middle + 1)
        high = tl.where(before_end, middle, high)
    return layout + low * fields


@jit(do_not_specialize=("members", "program_start"))
def _pair_mask_multi(token_ptr, out_ptr, layout, members, block: tl.constexpr, wide: tl.constexpr, program_start=None):
    program = _mask_program_id(program_start)
    entry = _layout_row(layout, members, program, _PAIR_LAYOUT_FIELDS, 4)
    index_type: tl.constexpr = tl.int64 if wide else tl.int32
    begin = tl.load(entry).to(index_type)
    out_begin = tl.load(entry + 1).to(index_type)
    n = tl.load(entry + 2).to(index_type)
    slot = (program - tl.load(entry + 3)).to(index_type)
    index = slot * block + tl.arange(0, block)
    live = index < n * n
    a = tl.load(token_ptr + begin + index // n, mask=live, other=0) != 0
    b = tl.load(token_ptr + begin + index % n, mask=live, other=0) != 0
    tl.store(out_ptr + out_begin + index, a & b, mask=live)
