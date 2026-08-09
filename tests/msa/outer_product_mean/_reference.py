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
from torch.nn import functional as F


def outer_product_mean_reference(
    msa: Tensor,
    msa_mask: Tensor,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None = None,
    right_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    outer_dtype: torch.dtype | None = None,
    divide_before_projection: bool = True,
    denominator_eps: float = 0.0,
    clamp_denominator: bool = False,
    msa_norm_eps: float = 1e-5,
) -> Tensor:
    activation_dtype = left_weight.dtype
    if msa.is_cuda and torch.is_autocast_enabled("cuda"):
        autocast_dtype = torch.get_autocast_dtype("cuda")
        if autocast_dtype in (torch.float16, torch.bfloat16):
            activation_dtype = autocast_dtype
    if msa.shape[-1] == 0:
        normalized = (msa.double() * msa_norm_weight.double() + msa_norm_bias.double()).to(activation_dtype)
    else:
        hidden = msa.double()
        centered = hidden - hidden.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        normalized = (
            msa_norm_weight.double() * torch.rsqrt(variance + msa_norm_eps) * centered + msa_norm_bias.double()
        ).to(activation_dtype)
    mask = msa_mask.to(activation_dtype).unsqueeze(-1)
    accumulation_dtype = torch.float64 if activation_dtype is torch.float64 else torch.float32
    count_mask = msa_mask.to(accumulation_dtype)
    with torch.autocast("cuda", enabled=False):
        left = F.linear(
            normalized, left_weight.to(activation_dtype), None if left_bias is None else left_bias.to(activation_dtype)
        ).to(activation_dtype)
        right = F.linear(
            normalized,
            right_weight.to(activation_dtype),
            None if right_bias is None else right_bias.to(activation_dtype),
        ).to(activation_dtype)
        left, right = left * mask, right * mask
        if outer_dtype is not None:
            left, right = left.to(outer_dtype), right.to(outer_dtype)
        count = torch.einsum("bsi,bsj->bij", count_mask, count_mask).unsqueeze(-1)
        outer = torch.einsum("bsic,bsjd->bijcd", left, right).flatten(-2)
        if divide_before_projection:
            outer = outer.to(accumulation_dtype) / count.clamp_min(1)
        output = F.linear(outer.to(activation_dtype), output_weight.to(activation_dtype), None)
    output_float = output.to(accumulation_dtype)
    if output_bias is not None:
        output_float = output_float + output_bias.to(activation_dtype).to(accumulation_dtype)
    if not divide_before_projection:
        denominator = count + denominator_eps
        output_float = output_float / (denominator.clamp_min(1) if clamp_denominator else denominator)
    return output_float.to(activation_dtype)
