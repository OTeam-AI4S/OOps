# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .contraction_generic import _backward, _forward
from .pair_outer_generic import (
    pair_backward_target_for,
    pair_tail_target,
    supports_project_pair_outer_mean_launch,
    supports_segmented_outer_product_mean,
    triton_project_pair_outer_mean_backward_chunk,
    triton_project_pair_outer_mean_chunk,
    triton_project_pair_outer_numerator,
    triton_project_pair_outer_weight_backward,
)
from .projection_generic import (
    _make_msa_sequence_major_order,
    _msa_projection_normalization_plan,
    prepare_msa_dual_projection,
    supports_msa_dual_projection,
    triton_dense_outer_chunk,
    triton_dense_pair_count,
    triton_empty_outer_epilogue,
    triton_empty_outer_epilogue_channels,
    triton_msa_dual_projection,
    triton_msa_projection_normalization,
    triton_msa_projection_normalization_backward,
    triton_outer_product_count_backward,
)

__all__ = [
    "_backward",
    "_forward",
    "_make_msa_sequence_major_order",
    "_msa_projection_normalization_plan",
    "pair_backward_target_for",
    "pair_tail_target",
    "prepare_msa_dual_projection",
    "supports_msa_dual_projection",
    "supports_project_pair_outer_mean_launch",
    "supports_segmented_outer_product_mean",
    "triton_dense_outer_chunk",
    "triton_dense_pair_count",
    "triton_empty_outer_epilogue",
    "triton_empty_outer_epilogue_channels",
    "triton_msa_dual_projection",
    "triton_msa_projection_normalization",
    "triton_msa_projection_normalization_backward",
    "triton_outer_product_count_backward",
    "triton_project_pair_outer_mean_backward_chunk",
    "triton_project_pair_outer_mean_chunk",
    "triton_project_pair_outer_numerator",
    "triton_project_pair_outer_weight_backward",
]
