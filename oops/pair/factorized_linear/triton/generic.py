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

from .backward_generic import (  # noqa: F401
    _FP32_MM_NEGATIVE_DISPATCH,
    _TRITON_DTYPES,
    _factorized_linear_fp32_mm_fake,
    _factorized_linear_fp32_mm_op,
    _factorized_linear_segmented_tangent_add_fake,
    _factorized_linear_segmented_tangent_add_op,
    _reduce_partials,
    _run_factorized_linear_fp32_mm,
    _run_segmented_token_tangent_add,
    factorized_linear_fp32_mm,
    factorized_linear_grad_bias,
    factorized_linear_grad_pair,
    factorized_linear_grad_token,
    factorized_linear_grad_weight,
    factorized_linear_segmented_tangent_add,
    factorized_linear_token_reduce,
    segmented_factorized_linear_token_reduce,
)
from .forward_generic import (  # noqa: F401
    _prepare_projection_inputs,
    _reverse_factorized_token_columns,
    _run_factorized_linear_forward,
    _token_dual_projection,
    eager_factorized_linear,
    run_segmented_factorized_linear_forward,
)
from .problem_generic import (  # noqa: F401
    _FAKE_SHARED_MEMORY_BUDGET,
    _PAIR_WEIGHT_LAYOUT_PREFIX,
    _PAIR_WEIGHT_LAYOUT_SPLIT,
    _PAIR_WEIGHT_LAYOUT_SUFFIX,
    _bind_problem,
    _cached_factorized_plans,
    _collapse_leading_layout,
    _collapse_row_layout,
    _factorized_linear_problem,
    _is_2d_strided,
    _pair_weight_layout_code,
    _require_problem,
    _resolve_factorized_plans,
    _resolve_plan,
    _segmented_problem,
    bind_segmented_problem,
    prepare_eager_factorized_linear,
    prepare_eager_segmented_factorized_linear,
    supports_factorized_linear,
    supports_segmented_factorized_linear,
)

__all__ = [
    "_reverse_factorized_token_columns",
    "_run_factorized_linear_forward",
    "bind_segmented_problem",
    "eager_factorized_linear",
    "factorized_linear_fp32_mm",
    "factorized_linear_grad_bias",
    "factorized_linear_grad_pair",
    "factorized_linear_grad_token",
    "factorized_linear_grad_weight",
    "factorized_linear_segmented_tangent_add",
    "factorized_linear_token_reduce",
    "prepare_eager_factorized_linear",
    "prepare_eager_segmented_factorized_linear",
    "run_segmented_factorized_linear_forward",
    "segmented_factorized_linear_token_reduce",
    "supports_factorized_linear",
    "supports_segmented_factorized_linear",
]
