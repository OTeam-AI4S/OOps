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
    bind_segmented_problem,
    eager_factorized_linear,
    factorized_linear_fp32_mm,
    factorized_linear_grad_bias,
    factorized_linear_grad_pair,
    factorized_linear_grad_token,
    factorized_linear_grad_weight,
    factorized_linear_segmented_tangent_add,
    factorized_linear_token_reduce,
    prepare_eager_factorized_linear,
    prepare_eager_segmented_factorized_linear,
    run_segmented_factorized_linear_forward,
    segmented_factorized_linear_token_reduce,
    supports_factorized_linear,
    supports_segmented_factorized_linear,
)
from .ops import (
    _EagerFactorizedPairLinear,
    _FactorizedPairLinear,
    triton_factorized_linear,
)

__all__ = [
    "_EagerFactorizedPairLinear",
    "_FactorizedPairLinear",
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
    "triton_factorized_linear",
]
