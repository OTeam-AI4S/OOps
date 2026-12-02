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

from dataclasses import replace

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import AffineGapAlignmentConfig, AffineGapAlignmentDeltas, AffineGapAlignmentProblem
from .generic import PORTABLE_CONFIG

_SM80_CONFIG = replace(PORTABLE_CONFIG, pipeline_programs_per_multiprocessor=2)
_SM80_DELTA: LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfileDelta(
    default=_SM80_CONFIG,
)

SM80_TARGETS: AffineGapAlignmentDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm80",)), _SM80_DELTA),
)
