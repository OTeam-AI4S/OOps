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

import triton
import triton.language as tl

from oops.core.triton import maximum_nan


@triton.jit
def fp8_scale(magnitude, MAX_VALUE: tl.constexpr, TINY: tl.constexpr):
    scale = maximum_nan(magnitude * (1.0 / MAX_VALUE), TINY)
    return tl.where(magnitude == 0.0, 1.0, scale)


@triton.jit
def encode_fp8(values, scale, MAX_VALUE: tl.constexpr):
    scaled = values.to(tl.float32) / scale
    return tl.where(scaled > MAX_VALUE, MAX_VALUE, tl.where(scaled < -MAX_VALUE, -MAX_VALUE, scaled))
