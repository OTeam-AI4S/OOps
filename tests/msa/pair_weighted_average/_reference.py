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


def _mask_logits(logits: Tensor, mask: Tensor | None, value: float, mode: str, in_projection_dtype: bool) -> Tensor:
    if mask is None:
        return logits.float()
    if not in_projection_dtype:
        logits = logits.float()
    keep = torch.atleast_2d(mask).unsqueeze(-3).bool()
    penalty = logits.new_tensor(value)
    return torch.where(keep, logits, logits + penalty if mode == "add" else penalty).float()


def _normalize(hidden: Tensor, weight: Tensor, bias: Tensor, eps: float, dtype: torch.dtype) -> Tensor:
    x = hidden.to(dtype)
    centered = x - x.mean(dim=-1, keepdim=True)
    return centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps) * weight.to(dtype) + bias.to(
        dtype
    )


def pair_weighted_average_reference(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor,
    value_weight: Tensor,
    gate_weight: Tensor,
    pair_logits_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float = 1e-5,
    pair_norm_eps: float = 1e-5,
    mask_value: float = -1e6,
    mask_mode: str = "replace",
    mask_in_projection_dtype: bool = False,
) -> Tensor:
    activation_dtype = msa.dtype
    if msa.is_cuda and torch.is_autocast_enabled("cuda"):
        target_dtype = torch.get_autocast_dtype("cuda")
        if target_dtype in (torch.float16, torch.bfloat16):
            activation_dtype = target_dtype

    width = value_weight.shape[0]
    msa_norm = (
        _normalize(msa, msa_norm_weight, msa_norm_bias, msa_norm_eps, torch.float64).to(msa.dtype).to(activation_dtype)
    )
    pair_norm = _normalize(pair, pair_norm_weight, pair_norm_bias, pair_norm_eps, torch.float64).to(activation_dtype)
    compute_dtype = torch.promote_types(activation_dtype, torch.float32)
    with torch.autocast("cuda", enabled=False):
        value = F.linear(msa_norm, value_weight.to(activation_dtype)).reshape(
            *msa.shape[:-1], num_heads, width // num_heads
        )
        logits = F.linear(pair_norm, pair_logits_weight.to(activation_dtype)).movedim(-1, -3)
        weights = torch.softmax(_mask_logits(logits, pair_mask, mask_value, mask_mode, mask_in_projection_dtype), -1)
        averaged = torch.einsum("...hij,...sjhd->...sihd", weights.to(activation_dtype), value).reshape(-1, width)
        gate = torch.sigmoid(
            msa_norm.reshape(-1, msa_norm.shape[-1]).to(compute_dtype) @ gate_weight.to(compute_dtype).T
        )
        gated = (gate * averaged.to(compute_dtype)).to(activation_dtype)
        output = gated.to(compute_dtype) @ output_weight.to(compute_dtype).T
    return output.reshape_as(msa).to(activation_dtype)


def pair_weighted_average_training_reference(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor,
    value_weight: Tensor,
    gate_weight: Tensor,
    pair_logits_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float = 1e-5,
    pair_norm_eps: float = 1e-5,
    mask_value: float = -1e6,
    mask_mode: str = "replace",
    mask_in_projection_dtype: bool = False,
) -> Tensor:
    activation_dtype = (
        torch.get_autocast_dtype("cuda") if msa.is_cuda and torch.is_autocast_enabled("cuda") else msa.dtype
    )

    def round_straight_through(value: Tensor) -> Tensor:
        return value + (value.to(activation_dtype).float() - value).detach()

    with torch.autocast("cuda", enabled=False):
        normalized = (
            _normalize(msa, msa_norm_weight, msa_norm_bias, msa_norm_eps, torch.float32)
            .to(msa.dtype)
            .to(activation_dtype)
        )
        pair_norm = _normalize(pair, pair_norm_weight, pair_norm_bias, pair_norm_eps, torch.float32).to(
            activation_dtype
        )
        width = value_weight.shape[0]
        value = F.linear(normalized.float(), value_weight.to(activation_dtype).float()).to(activation_dtype)
        value = value.reshape(*msa.shape[:-1], num_heads, width // num_heads)
        logits = F.linear(pair_norm.float(), pair_logits_weight.to(activation_dtype).float()).to(activation_dtype)
        probs = torch.softmax(
            _mask_logits(logits.movedim(-1, -3), pair_mask, mask_value, mask_mode, mask_in_projection_dtype), dim=-1
        )
        averaged = torch.einsum("...hij,...sjhd->...sihd", round_straight_through(probs), value.float())
        averaged = averaged.to(activation_dtype).reshape(*msa.shape[:-1], width)
        gate = torch.sigmoid(F.linear(normalized.float(), gate_weight.to(activation_dtype).float()))
        return F.linear(round_straight_through(gate * averaged.float()), output_weight.to(activation_dtype).float()).to(
            activation_dtype
        )
