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

from functools import lru_cache

from oops.core import TargetDescriptor, select_launch_config, target_delta_changes_config

from ..schedule import SmoothLddtDensePlan, SmoothLddtDenseProblem
from .generic import DENSE_FALLBACK, SMOOTH_LDDT_DENSE
from .sm80 import DENSE_TARGETS
from .sm90 import DENSE_FORWARD_SM90, _dense_forward_can_fill_wave, _dense_forward_has_multiple_tiles

__all__ = [
    "SMOOTH_LDDT_DENSE",
]


@lru_cache(maxsize=1024)
def _dense_target_changes_plan(problem: SmoothLddtDenseProblem, *, forward: bool = False) -> bool:
    return (forward and _dense_forward_has_multiple_tiles(problem)) or target_delta_changes_config(
        problem, DENSE_FALLBACK, DENSE_TARGETS
    )


@lru_cache(maxsize=1024)
def _resolve_dense_plan(
    problem: SmoothLddtDenseProblem, *, target: TargetDescriptor | None, forward: bool = False
) -> SmoothLddtDensePlan:
    if forward and _dense_forward_can_fill_wave(problem, target):
        return DENSE_FORWARD_SM90.resolve(problem)
    return select_launch_config(problem, DENSE_FALLBACK, target=target, target_deltas=DENSE_TARGETS).resolve(problem)
