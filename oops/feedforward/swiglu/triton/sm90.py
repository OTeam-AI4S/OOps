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

from torch import Tensor

from oops._errors import OOpsUnsupportedError
from oops.matmul.triton.sm90 import grouped_input_descriptor, grouped_weight_descriptor
from oops.runtime import HALF_DTYPES

from .dispatch import GateUpDescriptors, GateUpTile


def _prepare_gate_up(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    tile: GateUpTile,
    single_gate: bool,
    need_up_projection: bool,
) -> tuple[GateUpTile, GateUpDescriptors | None]:
    if input.dtype not in HALF_DTYPES:
        return (tile if single_gate else GateUpTile(64, 32, 16, 1, paired_weights=True)), None

    block = 64
    if input.shape[0] != 0:
        try:
            input_desc = grouped_input_descriptor(input, tile.rows, block)
            gate_desc, gate_transposed = grouped_weight_descriptor(gate_weight, block, block)
            up_desc, up_transposed = (
                grouped_weight_descriptor(up_weight, block, block) if need_up_projection else (None, False)
            )
        except OOpsUnsupportedError:
            pass
        else:
            return (
                GateUpTile(tile.rows, block, block, 3, separate_projections=True),
                (input_desc, gate_desc, up_desc, gate_transposed, up_transposed),
            )
    if single_gate:
        return tile, None
    return replace(tile, outputs=block, inputs=block, separate_projections=True), None
