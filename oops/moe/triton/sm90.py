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
from torch import Tensor

from oops.runtime import cuda_device_context, resolve_neg_preserving_broadcast
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .generic import _routing_scale
from .schedule import _routing_launch


def _combine_expert_backward(
    upstream: Tensor, inverse: Tensor, weights: Tensor, expert_dtype: torch.dtype, scale: float
) -> Tensor:
    tokens, top_k = inverse.shape
    channels = upstream.shape[1]
    with cuda_device_context(upstream.device):
        grad_expert = torch.empty((tokens * top_k, channels), device=upstream.device, dtype=expert_dtype)
        inverse, weights = inverse.resolve_neg(), resolve_neg_preserving_broadcast(weights)
        plan = _routing_launch(tokens, channels, top_k)
        # Reuse each token's cotangent across its packed routes.
        launch_program_tiles(
            kernel._dispatch_forward,
            plan.token_programs,
            upstream,
            inverse,
            grad_expert,
            tokens,
            channels,
            top_k,
            *upstream.stride(),
            plan.block_tokens,
            plan.block_channels,
            negate_input=upstream.is_neg(),
            weights_ptr=weights,
            scale=_routing_scale(scale),
            stride_inverse_token=inverse.stride(0),
            stride_inverse_slot=inverse.stride(1),
            stride_weight_token=weights.stride(0),
            stride_weight_slot=weights.stride(1),
            weighted=True,
            unroll_slots=plan.block_routes,
            num_warps=plan.num_warps,
            enable_fp_fusion=False,
        )
    return grad_expert
