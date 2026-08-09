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

from oops.core import TargetDescriptor
from oops.runtime import shared_memory_budget

from . import source_owned
from .profiles import select_adaptive_forward_config
from .schedule import AdaptiveLayerNormProblem, ProjectionPlan


def _resolve_adaptive_forward(target: TargetDescriptor, problem: AdaptiveLayerNormProblem) -> ProjectionPlan:
    config = select_adaptive_forward_config(problem, target)
    return source_owned._forward_plan(problem, config, shared_memory_budget(target))
