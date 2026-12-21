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

import torch

from oops.core import LaunchProfile, TargetProfile, TargetSelector

from ..schedule import IndexedSignedDihedralConfig, IndexedSignedDihedralRule, IndexedSignedDihedralSchedule

_SM80_WIDE = IndexedSignedDihedralConfig(
    block_edges=256,
    num_warps=8,
    coalesce="repeated",
)
_SM80_COMPACT = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="repeated",
)
_SM80_FP64 = IndexedSignedDihedralConfig(
    block_edges=128,
    num_warps=4,
    coalesce="uniform",
)

INDEXED_SIGNED_DIHEDRAL_TARGETS = (
    TargetProfile(
        TargetSelector(backend="cuda", architectures=("sm80",)),
        IndexedSignedDihedralSchedule(
            LaunchProfile(
                default=_SM80_WIDE,
                rules=(
                    IndexedSignedDihedralRule(_SM80_FP64, dtypes=(torch.float64,)),
                    IndexedSignedDihedralRule(_SM80_COMPACT, max_total_edges=27647),
                    IndexedSignedDihedralRule(_SM80_COMPACT, with_gradient=True),
                    IndexedSignedDihedralRule(_SM80_COMPACT, second_order=True),
                ),
            )
        ),
    ),
)
