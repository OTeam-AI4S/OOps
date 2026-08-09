# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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
