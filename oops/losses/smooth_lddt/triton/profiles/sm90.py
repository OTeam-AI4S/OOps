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

from oops.core import TargetDescriptor, TargetSelector
from oops.core._math import _ceil_div

from ..schedule import SmoothLddtDenseConfig, SmoothLddtDenseProblem, SmoothLddtDenseSchedule

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
DENSE_FORWARD_SM90 = SmoothLddtDenseSchedule(SmoothLddtDenseConfig(block_pairs=512))


def _dense_forward_has_multiple_tiles(problem: SmoothLddtDenseProblem) -> bool:
    return problem.atoms * problem.atoms > DENSE_FORWARD_SM90.config.block_pairs


def _dense_forward_can_fill_wave(problem: SmoothLddtDenseProblem, target: TargetDescriptor | None) -> bool:
    if target is None or not _SM90.matches(target) or not _dense_forward_has_multiple_tiles(problem):
        return False
    resources = target.resources
    processors = resources.multiprocessor_count
    max_threads = resources.max_threads_per_multiprocessor
    warp_size = resources.warp_size
    if processors is None or max_threads is None or warp_size is None:
        return False
    # The larger tile amortizes atomic updates when it still fills a resident CTA wave.
    config = DENSE_FORWARD_SM90.config
    ctas_per_sm = max_threads // (config.num_warps * warp_size)
    tiles = _ceil_div(problem.atoms * problem.atoms, config.block_pairs) * problem.batch
    return ctas_per_sm > 0 and tiles >= processors * ctas_per_sm
