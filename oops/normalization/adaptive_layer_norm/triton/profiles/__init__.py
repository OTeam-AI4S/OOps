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

from oops.core import TargetDescriptor, select_launch_config

from ..schedule import AdaptiveLayerNormBackwardConfig, AdaptiveLayerNormProblem, ProjectionConfig
from . import sm80, sm89, sm90
from .generic import BACKWARD_FALLBACK, FORWARD_FALLBACK

FORWARD_TARGETS = (*sm80.FORWARD_TARGETS, *sm89.FORWARD_TARGETS, *sm90.FORWARD_TARGETS)
BACKWARD_TARGETS = (*sm80.BACKWARD_TARGETS, *sm89.BACKWARD_TARGETS, *sm90.BACKWARD_TARGETS)


def select_adaptive_forward_config(problem: AdaptiveLayerNormProblem, target: TargetDescriptor) -> ProjectionConfig:
    return select_launch_config(problem, FORWARD_FALLBACK, target=target, target_deltas=FORWARD_TARGETS)


def select_adaptive_backward_config(
    problem: AdaptiveLayerNormProblem,
    target: TargetDescriptor,
) -> AdaptiveLayerNormBackwardConfig:
    return select_launch_config(problem, BACKWARD_FALLBACK, target=target, target_deltas=BACKWARD_TARGETS)


__all__ = [
    "BACKWARD_FALLBACK",
    "BACKWARD_TARGETS",
    "FORWARD_FALLBACK",
    "FORWARD_TARGETS",
    "select_adaptive_backward_config",
    "select_adaptive_forward_config",
]
