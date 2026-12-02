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

from ..schedule import AffineGapAlignmentConfig, AffineGapAlignmentProblem

PORTABLE_CONFIG = AffineGapAlignmentConfig(
    block_rows=32,
    block_columns=32,
    pipeline_programs_per_multiprocessor=2,
    max_programs_per_batch=64,
    workspace_bytes=64 * 1024**2,
    fill_num_warps=1,
    trace_num_warps=1,
)

AFFINE_GAP_ALIGNMENT_PROFILE: LaunchProfile[AffineGapAlignmentProblem, AffineGapAlignmentConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
)
