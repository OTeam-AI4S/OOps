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

from ..schedule import (
    AffineGapAlignmentConfig,
    AffineGapAlignmentDeltas,
    AffineGapAlignmentProblem,
    AffineGapAlignmentRule,
)
from .generic import PORTABLE_CONFIG

# Ada SM89 (128 SMs, 68 regs/thread in _fill_routes): 4 co-resident warps/SM fill the
# anti-diagonal wavefront across multi-batch inputs while bounding per-batch spin depth to 32;
# tiny batches (<=2) expand up to 128 workers/batch so long alignments span all SMs.
_SM89_DEFAULT = replace(PORTABLE_CONFIG, pipeline_programs_per_multiprocessor=4, max_programs_per_batch=32)
_SM89_DELTA: LaunchProfileDelta[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfileDelta(
    default=_SM89_DEFAULT,
    rules=(
        AffineGapAlignmentRule(
            config=replace(_SM89_DEFAULT, max_programs_per_batch=128),
            max_batches=2,
        ),
    ),
)

SM89_TARGETS: AffineGapAlignmentDeltas = (
    TargetProfile(TargetSelector(backend="cuda", architectures=("sm89",)), _SM89_DELTA),
)
