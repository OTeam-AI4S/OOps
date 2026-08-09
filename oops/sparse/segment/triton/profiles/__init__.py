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

from oops.core import TargetDescriptor, select_target_profile

from ..max_fixed import MaxFragmentConfig
from ..softmax_fixed import SoftmaxFragmentConfig
from . import generic, sm80, sm89, sm90

MAX_FRAGMENT_TARGETS = (
    *sm80.MAX_FRAGMENT_TARGETS,
    *sm89.MAX_FRAGMENT_TARGETS,
    *sm90.MAX_FRAGMENT_TARGETS,
)

SOFTMAX_FRAGMENT_TARGETS = (
    *sm80.SOFTMAX_FRAGMENT_TARGETS,
    *sm89.SOFTMAX_FRAGMENT_TARGETS,
    *sm90.SOFTMAX_FRAGMENT_TARGETS,
)


def resolve_max_fragments(target: TargetDescriptor | None) -> MaxFragmentConfig:
    return select_target_profile(generic.MAX_FRAGMENTS, target=target, profiles=MAX_FRAGMENT_TARGETS)


def resolve_softmax_fragments(target: TargetDescriptor | None) -> SoftmaxFragmentConfig:
    return select_target_profile(generic.SOFTMAX_FRAGMENTS, target=target, profiles=SOFTMAX_FRAGMENT_TARGETS)


__all__ = [
    "MAX_FRAGMENT_TARGETS",
    "SOFTMAX_FRAGMENT_TARGETS",
    "resolve_max_fragments",
    "resolve_softmax_fragments",
]
