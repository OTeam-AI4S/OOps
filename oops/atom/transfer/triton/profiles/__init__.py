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

from ..schedule import AssignmentContractSchedule, IndexedTransferSchedule
from . import sm80, sm89, sm90
from .generic import ASSIGNMENT_CONTRACT_PROFILE, INDEXED_TRANSFER_PROFILE

INDEXED_TRANSFER_SCHEDULE = IndexedTransferSchedule(
    generic=INDEXED_TRANSFER_PROFILE,
    target_deltas=(
        *sm80.INDEXED_TRANSFER_TARGETS,
        *sm89.INDEXED_TRANSFER_TARGETS,
        *sm90.INDEXED_TRANSFER_TARGETS,
    ),
)

ASSIGNMENT_CONTRACT_SCHEDULE = AssignmentContractSchedule(
    generic=ASSIGNMENT_CONTRACT_PROFILE,
    target_deltas=(
        *sm80.ASSIGNMENT_CONTRACT_TARGETS,
        *sm89.ASSIGNMENT_CONTRACT_TARGETS,
        *sm90.ASSIGNMENT_CONTRACT_TARGETS,
    ),
)

__all__ = ["ASSIGNMENT_CONTRACT_SCHEDULE", "INDEXED_TRANSFER_SCHEDULE"]
