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

from oops.core import TargetDescriptor
from oops.runtime import shared_memory_budget, unsupported

from .profiles import SCHEDULES, requires_tf32_rounding
from .schedule import GateProjectionConfig, GateProjectionProblem, _gate_launch_grid


@lru_cache(maxsize=256)
def _projection_config(problem: GateProjectionProblem, target: TargetDescriptor) -> GateProjectionConfig:
    config = SCHEDULES.projection.select(problem, target)
    fitted = config.fit(problem, shared_memory_budget(target))
    if fitted is None:
        raise unsupported("gate_attention_output", "requires enough shared memory for one projection tile")
    return fitted


def _launch_target_projection(
    entry,
    problem: GateProjectionProblem,
    config: GateProjectionConfig,
    target: TargetDescriptor,
    *operands,
    round_attention: bool = False,
) -> None:
    grid, flat_grid = _gate_launch_grid(config.grid(problem.rows, problem.gate_channels), config.prefer_flat_grid)
    entry.run(
        *operands,
        input_precision=problem.input_precision,
        round_tf32=problem.input_precision == "tf32" and requires_tf32_rounding(target),
        flat_grid=flat_grid,
        round_attention=round_attention,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        grid=grid,
        warmup=False,
    )
