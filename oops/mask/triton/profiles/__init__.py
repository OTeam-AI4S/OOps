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

from ..schedule import MsaMaskSchedule, PairMaskSchedule
from . import sm80, sm89, sm90
from .generic import MSA_MASK_PROFILE, PAIR_MASK_PROFILE

MSA_MASK_SCHEDULE = MsaMaskSchedule(
    generic=MSA_MASK_PROFILE,
    target_deltas=(
        *sm80.MSA_MASK_TARGETS,
        *sm89.MSA_MASK_TARGETS,
        *sm90.MSA_MASK_TARGETS,
    ),
)

PAIR_MASK_SCHEDULE = PairMaskSchedule(
    generic=PAIR_MASK_PROFILE,
    target_deltas=(
        *sm80.PAIR_MASK_TARGETS,
        *sm89.PAIR_MASK_TARGETS,
        *sm90.PAIR_MASK_TARGETS,
    ),
)

__all__ = ["MSA_MASK_SCHEDULE", "PAIR_MASK_SCHEDULE"]
