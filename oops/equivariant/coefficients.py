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

from fractions import Fraction
from functools import lru_cache
from math import factorial, prod, sqrt

import torch
from torch import Tensor

from oops.runtime import plain_tensor_call

_MAX_COUPLED_CACHE_ENTRIES = 512
_CPU_COUPLING_CACHE: dict[tuple[int, int, int, torch.dtype], Tensor] = {}


@torch.compiler.assume_constant_result
def coupling_coefficients(
    harmonic: int, incoming: int, outgoing: int
) -> tuple[tuple[int, int, int], tuple[float, ...]]:
    return _cached_coupling_coefficients(harmonic, incoming, outgoing)


@lru_cache(maxsize=512)
def _cached_coupling_coefficients(
    harmonic: int, incoming: int, outgoing: int
) -> tuple[tuple[int, int, int], tuple[float, ...]]:
    rotations = tuple(_real_columns(k) for k in (harmonic, incoming, outgoing))
    entries: dict[tuple[int, int, int], float] = {}
    for hz in range(-harmonic, harmonic + 1):
        for iz in range(-incoming, incoming + 1):
            oz = hz + iz
            if abs(oz) > outgoing:
                continue
            coefficient = _clebsch_normalized(harmonic, incoming, outgoing, hz, iz)
            for h, h_unit in rotations[0][hz]:
                for i, i_unit in rotations[1][iz]:
                    for o, o_unit in rotations[2][oz]:
                        key = h + harmonic, i + incoming, o + outgoing
                        contribution = (h_unit * i_unit * o_unit.conjugate()).real * coefficient
                        entries[key] = entries.get(key, 0.0) + contribution
    shape = (2 * harmonic + 1, 2 * incoming + 1, 2 * outgoing + 1)
    values = [0.0] * prod(shape)
    for (h, i, o), value in entries.items():
        values[(h * shape[1] + i) * shape[2] + o] = value
    return shape, tuple(values)


def cpu_coupling_tensor(
    harmonic: int,
    incoming: int,
    outgoing: int,
    *,
    dtype: torch.dtype,
) -> Tensor:
    r"""Return a cached canonical CPU Clebsch–Gordan coupling block."""
    can_cache = plain_tensor_call()
    key = (harmonic, incoming, outgoing, dtype)
    if can_cache:
        cached = _CPU_COUPLING_CACHE.get(key)
        if cached is not None:
            return cached
    with torch.inference_mode(False), torch.no_grad():
        if dtype == torch.float64:
            shape, values = coupling_coefficients(harmonic, incoming, outgoing)
            coefficients = torch.tensor(values, dtype=torch.float64, device="cpu").reshape(shape)
        else:
            canonical = cpu_coupling_tensor(harmonic, incoming, outgoing, dtype=torch.float64)
            coefficients = canonical.to(dtype=dtype)
    if can_cache:
        if len(_CPU_COUPLING_CACHE) >= _MAX_COUPLED_CACHE_ENTRIES:
            _CPU_COUPLING_CACHE.pop(next(iter(_CPU_COUPLING_CACHE)))
        _CPU_COUPLING_CACHE[key] = coefficients
    return coefficients


@lru_cache(maxsize=512)
def _factorials(limit):
    return tuple(factorial(i) for i in range(limit + 1))


def _clebsch_normalized(l1, l2, l3, m1, m2):
    m3 = m1 + m2
    if abs(m3) > l3:
        return 0.0

    a, b, c = l1 + l2 - l3, l1 - m1, l2 + m2
    d, e = l3 - l2 + m1, l3 - l1 - m2
    moments = tuple(k + sign * m for k, m in ((l1, m1), (l2, m2), (l3, m3)) for sign in (-1, 1))
    f = _factorials(l1 + l2 + l3 + 1)
    norm_squared = Fraction(
        prod(f[k] for k in (a, l1 - l2 + l3, -l1 + l2 + l3, *moments)),
        f[l1 + l2 + l3 + 1],
    )
    series = sum(
        Fraction((-1) ** k, prod(f[n] for n in (k, a - k, b - k, c - k, d + k, e + k)))
        for k in range(max(0, -d, -e), min(a, b, c) + 1)
    )
    return sqrt(float(norm_squared * series**2)) * (-1 if series < 0 else 1)


def _real_columns(degree):
    phase = (-1j) ** (degree % 4)
    root2 = sqrt(2)
    columns = {0: [(0, phase)]}
    for m in range(1, degree + 1):
        columns[m] = [(-m, 1j * phase * (-1) ** m / root2), (m, phase * (-1) ** m / root2)]
        columns[-m] = [(-m, -1j * phase / root2), (m, phase / root2)]
    return columns
