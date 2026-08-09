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

from .assignment_generic import (
    _TORCH_TO_TL_DTYPE,
    _assignment_mean_metadata,
    _run_assignment_contract,
    _run_assignment_mean_backward,
    _run_assignment_mean_forward,
    _run_assignment_vjp_finish,
    _select_contract_config,
)
from .broadcast_generic import (
    INDEXED_FLOAT_DTYPES,
    _aligned_batch_strides,
    _dense_mapping_layout,
    _nested_point_strides,
    _run_dense_token_to_atom_gather,
    _run_nested_token_to_atom_gather,
)
from .reduce_generic import (
    _flatten_nested_mapping_for_radix,
    _prepare_dense_ordering,
    _run_dense_indexed_backward,
    _run_dense_indexed_forward,
    _run_nested_indexed_backward,
    _run_nested_indexed_forward,
    _select_indexed_config,
    _work_double_for_indexed,
)

__all__ = [
    "INDEXED_FLOAT_DTYPES",
    "_TORCH_TO_TL_DTYPE",
    "_aligned_batch_strides",
    "_assignment_mean_metadata",
    "_dense_mapping_layout",
    "_flatten_nested_mapping_for_radix",
    "_nested_point_strides",
    "_prepare_dense_ordering",
    "_run_assignment_contract",
    "_run_assignment_mean_backward",
    "_run_assignment_mean_forward",
    "_run_assignment_vjp_finish",
    "_run_dense_indexed_backward",
    "_run_dense_indexed_forward",
    "_run_dense_token_to_atom_gather",
    "_run_nested_indexed_backward",
    "_run_nested_indexed_forward",
    "_run_nested_token_to_atom_gather",
    "_select_contract_config",
    "_select_indexed_config",
    "_work_double_for_indexed",
]
