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


def _has_contiguous_features(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for extent, stride in zip(reversed(shape), reversed(strides[1:]), strict=True):
        if extent > 1 and stride != expected:
            return False
        expected *= extent
    return True


@triton.jit
def _feature_offset(feature, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(feature.shape, 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (feature % SHAPE[axis]) * STRIDES[axis + 1]
        feature //= SHAPE[axis]
    return offset


@triton.jit
def _negate(value):
    dtype: tl.constexpr = value.dtype
    integer: tl.constexpr = tl.uint64 if dtype == tl.float64 else tl.uint32 if dtype == tl.float32 else tl.uint16
    sign: tl.constexpr = 1 << (dtype.primitive_bitwidth - 1)
    return (value.to(integer, bitcast=True) ^ tl.full((), sign, integer)).to(dtype, bitcast=True)
