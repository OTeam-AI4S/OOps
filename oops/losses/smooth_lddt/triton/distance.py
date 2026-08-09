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
def _distance_norm(dx, dy, dz):
    dx = dx.to(tl.float32)
    dy = dy.to(tl.float32)
    dz = dz.to(tl.float32)
    return tl.sqrt(dx * dx + dy * dy + dz * dz)


@triton.jit
def _distance_terms(dx, dy, dz):
    return _distance_norm(dx, dy, dz)


@triton.jit
def _distance_vjp(dx, dy, dz, length, gradient):
    dx = dx.to(tl.float32)
    dy = dy.to(tl.float32)
    dz = dz.to(tl.float32)
    inv = tl.where(length > 0.0, gradient.to(tl.float32) / length.to(tl.float32), 0.0)
    return dx * inv, dy * inv, dz * inv
