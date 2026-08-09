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

from .dense_generic import (
    _DENSE_FINAL_ELEMENTS,
    _DENSE_GROUP_BYTES,
    _DENSE_MAX_GROUPS,
    _SUPPORTED_FLOAT_DTYPES,
    _SUPPORTED_INDICATOR_DTYPES,
    _accumulate_dense,
    _build_reference_aabbs,
    _dense_operand_layout,
    _finalize_loss,
    _launch_atom_rows,
    _make_dense_problem,
    _resolve_smooth_lddt_dense_backward_plan,
    _run_smooth_lddt_loss_dense,
    _run_smooth_lddt_loss_dense_backward,
    supports_smooth_lddt_loss_dense,
)
from .sparse_generic import (
    _PAIR_LIST_INVERSIONS,
    _SPARSE_MAX_PARTIALS,
    _coordinate_input_layout,
    _launch_sparse_loss_backward,
    _pair_distance_layout_supported,
    _pair_distance_problem,
    _pair_list_inversion,
    _pair_value_input_layout,
    _resolve_smooth_lddt_mask_backward_plan,
    _resolve_smooth_lddt_pair_distance_backward_plan,
    _resolve_smooth_lddt_sparse_backward_plan,
    _run_pair_distances,
    _run_pair_distances_backward,
    _run_smooth_lddt_loss_mask_backward,
    _run_smooth_lddt_loss_mask_forward,
    _run_smooth_lddt_loss_sparse_backward,
    _run_smooth_lddt_loss_sparse_coordinates_forward,
    _run_sparse_loss,
    _run_sparse_loss_backward_truth,
    _sparse_loss_problem,
    _supports_mask_layout,
    _supports_sparse_coordinates_layout,
    _supports_sparse_layout,
)

__all__ = [
    "_DENSE_FINAL_ELEMENTS",
    "_DENSE_GROUP_BYTES",
    "_DENSE_MAX_GROUPS",
    "_PAIR_LIST_INVERSIONS",
    "_SPARSE_MAX_PARTIALS",
    "_SUPPORTED_FLOAT_DTYPES",
    "_SUPPORTED_INDICATOR_DTYPES",
    "_accumulate_dense",
    "_build_reference_aabbs",
    "_coordinate_input_layout",
    "_dense_operand_layout",
    "_finalize_loss",
    "_launch_atom_rows",
    "_launch_sparse_loss_backward",
    "_make_dense_problem",
    "_pair_distance_layout_supported",
    "_pair_distance_problem",
    "_pair_list_inversion",
    "_pair_value_input_layout",
    "_resolve_smooth_lddt_dense_backward_plan",
    "_resolve_smooth_lddt_mask_backward_plan",
    "_resolve_smooth_lddt_pair_distance_backward_plan",
    "_resolve_smooth_lddt_sparse_backward_plan",
    "_run_pair_distances",
    "_run_pair_distances_backward",
    "_run_smooth_lddt_loss_dense",
    "_run_smooth_lddt_loss_dense_backward",
    "_run_smooth_lddt_loss_mask_backward",
    "_run_smooth_lddt_loss_mask_forward",
    "_run_smooth_lddt_loss_sparse_backward",
    "_run_smooth_lddt_loss_sparse_coordinates_forward",
    "_run_sparse_loss",
    "_run_sparse_loss_backward_truth",
    "_sparse_loss_problem",
    "_supports_mask_layout",
    "_supports_sparse_coordinates_layout",
    "_supports_sparse_layout",
    "supports_smooth_lddt_loss_dense",
]
