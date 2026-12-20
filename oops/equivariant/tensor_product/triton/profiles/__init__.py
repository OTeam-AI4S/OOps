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

from oops.core import TargetDescriptor, select_target_profile

from ..coupling_schedule import CouplingTensorProductSchedule
from ..instruction_schedule import InstructionTensorProductSchedule
from ..plan_schedule import TensorProductPlanSchedule
from ..schedule import WeightedTensorProductSchedule
from .generic import (
    COUPLING_TENSOR_PRODUCT_FALLBACK,
    COUPLING_TENSOR_PRODUCT_GENERIC_PROFILE,
    INSTRUCTION_TENSOR_PRODUCT_FALLBACK,
    INSTRUCTION_TENSOR_PRODUCT_GENERIC_PROFILE,
    TENSOR_PRODUCT_PLAN_FALLBACK,
    TENSOR_PRODUCT_PLAN_GENERIC_PROFILE,
    WEIGHTED_TENSOR_PRODUCT_FALLBACK,
    WEIGHTED_TENSOR_PRODUCT_GENERIC_PROFILE,
)
from .sm80 import COUPLING_TENSOR_PRODUCT_TARGETS as _SM80_COUPLING_TARGETS
from .sm80 import INSTRUCTION_TENSOR_PRODUCT_TARGETS as _SM80_INSTRUCTION_TARGETS
from .sm80 import TENSOR_PRODUCT_PLAN_TARGETS as _SM80_PLAN_TARGETS
from .sm80 import WEIGHTED_TENSOR_PRODUCT_TARGETS as _SM80_WEIGHTED_TARGETS
from .sm89 import COUPLING_TENSOR_PRODUCT_TARGETS as _SM89_COUPLING_TARGETS
from .sm89 import INSTRUCTION_TENSOR_PRODUCT_TARGETS as _SM89_INSTRUCTION_TARGETS
from .sm89 import TENSOR_PRODUCT_PLAN_TARGETS as _SM89_PLAN_TARGETS
from .sm89 import WEIGHTED_TENSOR_PRODUCT_TARGETS as _SM89_WEIGHTED_TARGETS
from .sm90 import COUPLING_TENSOR_PRODUCT_TARGETS as _SM90_COUPLING_TARGETS
from .sm90 import INSTRUCTION_TENSOR_PRODUCT_TARGETS as _SM90_INSTRUCTION_TARGETS
from .sm90 import TENSOR_PRODUCT_PLAN_TARGETS as _SM90_PLAN_TARGETS
from .sm90 import WEIGHTED_TENSOR_PRODUCT_TARGETS as _SM90_WEIGHTED_TARGETS

WEIGHTED_TENSOR_PRODUCT_TARGETS = (
    *_SM80_WEIGHTED_TARGETS,
    *_SM89_WEIGHTED_TARGETS,
    *_SM90_WEIGHTED_TARGETS,
)

COUPLING_TENSOR_PRODUCT_TARGETS = (
    *_SM80_COUPLING_TARGETS,
    *_SM89_COUPLING_TARGETS,
    *_SM90_COUPLING_TARGETS,
)

TENSOR_PRODUCT_PLAN_TARGETS = (
    *_SM80_PLAN_TARGETS,
    *_SM89_PLAN_TARGETS,
    *_SM90_PLAN_TARGETS,
)

INSTRUCTION_TENSOR_PRODUCT_TARGETS = (
    *_SM80_INSTRUCTION_TARGETS,
    *_SM89_INSTRUCTION_TARGETS,
    *_SM90_INSTRUCTION_TARGETS,
)


@lru_cache(maxsize=32)
def resolve_weighted_schedule(target: TargetDescriptor) -> WeightedTensorProductSchedule:
    profile = select_target_profile(
        WEIGHTED_TENSOR_PRODUCT_GENERIC_PROFILE,
        target=target,
        profiles=WEIGHTED_TENSOR_PRODUCT_TARGETS,
    )
    return WeightedTensorProductSchedule(profile=profile)


@lru_cache(maxsize=32)
def resolve_coupling_schedule(target: TargetDescriptor) -> CouplingTensorProductSchedule:
    profile = select_target_profile(
        COUPLING_TENSOR_PRODUCT_GENERIC_PROFILE,
        target=target,
        profiles=COUPLING_TENSOR_PRODUCT_TARGETS,
    )
    multiprocessor_count = target.resources.multiprocessor_count or 128
    return CouplingTensorProductSchedule(profile=profile, multiprocessor_count=multiprocessor_count)


@lru_cache(maxsize=32)
def resolve_plan_schedule(target: TargetDescriptor) -> TensorProductPlanSchedule:
    profile = select_target_profile(
        TENSOR_PRODUCT_PLAN_GENERIC_PROFILE,
        target=target,
        profiles=TENSOR_PRODUCT_PLAN_TARGETS,
    )
    multiprocessor_count = target.resources.multiprocessor_count or 128
    return TensorProductPlanSchedule(profile=profile, multiprocessor_count=multiprocessor_count)


@lru_cache(maxsize=32)
def resolve_instruction_schedule(target: TargetDescriptor) -> InstructionTensorProductSchedule:
    profile = select_target_profile(
        INSTRUCTION_TENSOR_PRODUCT_GENERIC_PROFILE,
        target=target,
        profiles=INSTRUCTION_TENSOR_PRODUCT_TARGETS,
    )
    multiprocessor_count = target.resources.multiprocessor_count or 128
    return InstructionTensorProductSchedule(profile=profile, multiprocessor_count=multiprocessor_count)


__all__ = [
    "COUPLING_TENSOR_PRODUCT_FALLBACK",
    "COUPLING_TENSOR_PRODUCT_GENERIC_PROFILE",
    "COUPLING_TENSOR_PRODUCT_TARGETS",
    "INSTRUCTION_TENSOR_PRODUCT_FALLBACK",
    "INSTRUCTION_TENSOR_PRODUCT_GENERIC_PROFILE",
    "INSTRUCTION_TENSOR_PRODUCT_TARGETS",
    "TENSOR_PRODUCT_PLAN_FALLBACK",
    "TENSOR_PRODUCT_PLAN_GENERIC_PROFILE",
    "TENSOR_PRODUCT_PLAN_TARGETS",
    "WEIGHTED_TENSOR_PRODUCT_FALLBACK",
    "WEIGHTED_TENSOR_PRODUCT_GENERIC_PROFILE",
    "WEIGHTED_TENSOR_PRODUCT_TARGETS",
    "resolve_coupling_schedule",
    "resolve_instruction_schedule",
    "resolve_plan_schedule",
    "resolve_weighted_schedule",
]
