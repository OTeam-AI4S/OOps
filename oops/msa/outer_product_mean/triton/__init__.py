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
    pair_backward_target_for,
    pair_tail_target,
    prepare_msa_dual_projection,
    supports_msa_dual_projection,
    supports_project_pair_outer_mean_launch,
    supports_segmented_outer_product_mean,
    triton_dense_outer_chunk,
    triton_dense_pair_count,
    triton_empty_outer_epilogue_channels,
    triton_msa_dual_projection,
    triton_msa_projection_normalization,
    triton_msa_projection_normalization_backward,
    triton_outer_product_count_backward,
    triton_project_pair_outer_mean_backward_chunk,
    triton_project_pair_outer_mean_chunk,
    triton_project_pair_outer_numerator,
    triton_project_pair_outer_weight_backward,
    triton_strided_bmm,
)
from .ops import segmented_outer_product_mean

__all__ = [
    "pair_backward_target_for",
    "pair_tail_target",
    "prepare_msa_dual_projection",
    "segmented_outer_product_mean",
    "supports_msa_dual_projection",
    "supports_project_pair_outer_mean_launch",
    "supports_segmented_outer_product_mean",
    "triton_dense_outer_chunk",
    "triton_dense_pair_count",
    "triton_empty_outer_epilogue_channels",
    "triton_msa_dual_projection",
    "triton_msa_projection_normalization",
    "triton_msa_projection_normalization_backward",
    "triton_outer_product_count_backward",
    "triton_project_pair_outer_mean_backward_chunk",
    "triton_project_pair_outer_mean_chunk",
    "triton_project_pair_outer_numerator",
    "triton_project_pair_outer_weight_backward",
    "triton_strided_bmm",
]
