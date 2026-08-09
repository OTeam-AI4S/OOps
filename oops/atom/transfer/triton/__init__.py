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

from .generic import (
    INDEXED_FLOAT_DTYPES,
    _assignment_mean_metadata,
    _run_assignment_mean_backward,
    _run_assignment_mean_forward,
)
from .ops import (
    triton_assignment_contract,
    triton_atom_to_token_reduce_dense,
    triton_atom_to_token_reduce_nested,
    triton_token_to_atom_broadcast_dense,
    triton_token_to_atom_broadcast_nested,
)

__all__ = [
    "INDEXED_FLOAT_DTYPES",
    "_assignment_mean_metadata",
    "_run_assignment_mean_backward",
    "_run_assignment_mean_forward",
    "triton_assignment_contract",
    "triton_atom_to_token_reduce_dense",
    "triton_atom_to_token_reduce_nested",
    "triton_token_to_atom_broadcast_dense",
    "triton_token_to_atom_broadcast_nested",
]
