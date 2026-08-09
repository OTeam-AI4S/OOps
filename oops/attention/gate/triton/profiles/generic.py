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

from oops.core import LaunchProfile
from oops.runtime import HALF_DTYPES

from ..schedule import (
    GateLinearProblem,
    GateLinearRule,
    GateProjectionConfig,
    GateProjectionProblem,
    GateProjectionRule,
)

PROJECTION_FALLBACK = LaunchProfile[GateProjectionProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateProjectionRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
LINEAR_FORWARD_FALLBACK = LaunchProfile[GateLinearProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateLinearRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
BACKWARD_ACTIVATION_FALLBACK = LaunchProfile[GateLinearProblem, GateProjectionConfig](
    GateProjectionConfig(64, 32, 64, 4, 3),
    rules=(GateLinearRule(GateProjectionConfig(64, 64, 64, 4, 3), HALF_DTYPES, min_values=1 << 14),),
)
