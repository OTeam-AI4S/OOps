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

from oops.core import TargetProfile, TargetSelector

from . import generic

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

MAX_FRAGMENT_TARGETS = (TargetProfile(_SM80, replace(generic.MAX_FRAGMENTS, tile_bytes=4096, waves=4)),)

SOFTMAX_FRAGMENT_TARGETS = (
    TargetProfile(
        _SM80, replace(generic.SOFTMAX_FRAGMENTS, min_block_features=16, backward_waves=4, row_tile_factor=2)
    ),
)
