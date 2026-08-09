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


@triton.jit
def _clamped_direction(x, y, z, eps: tl.constexpr, DOUBLE: tl.constexpr = False):
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    x = x.to(work)
    y = y.to(work)
    z = z.to(work)
    epsilon = tl.full((), eps, work)
    one = tl.full((), 1.0, work)
    norm = tl.sqrt(x * x + y * y + z * z)
    above_clamp = norm >= epsilon
    inverse_length = one / tl.maximum(norm, epsilon)
    return (
        (x * inverse_length).to(work),
        (y * inverse_length).to(work),
        (z * inverse_length).to(work),
        inverse_length,
        above_clamp,
    )
