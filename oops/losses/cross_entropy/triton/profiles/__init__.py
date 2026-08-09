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

from ..schedule import CrossEntropyPlan, CrossEntropyProblem
from .generic import CROSS_ENTROPY, CROSS_ENTROPY_FORWARD_FALLBACK
from .sm80 import CROSS_ENTROPY_FORWARD_TARGETS

__all__ = [
    "CROSS_ENTROPY",
]


@lru_cache(maxsize=1024)
def _cross_entropy_forward_target_changes_plan(problem: CrossEntropyProblem) -> bool:
    return target_delta_changes_config(problem, CROSS_ENTROPY_FORWARD_FALLBACK, CROSS_ENTROPY_FORWARD_TARGETS)


@lru_cache(maxsize=1024)
def _resolve_cross_entropy_forward(
    problem: CrossEntropyProblem, *, target: TargetDescriptor | None
) -> CrossEntropyPlan:
    return select_launch_config(
        problem, CROSS_ENTROPY_FORWARD_FALLBACK, target=target, target_deltas=CROSS_ENTROPY_FORWARD_TARGETS
    ).resolve(problem)
