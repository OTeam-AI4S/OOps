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

from oops.runtime import zeros_with_dependency


def _native_categorical_msa_projection_backward(
    upstream: Tensor,
    tokens: Tensor | None,
    continuous: Tensor | None,
    weight: Tensor | None,
    vocabulary_size: int,
    continuous_grad_dtype: torch.dtype | None,
    weight_grad_dtype: torch.dtype | None,
    *,
    prepared_dtype: torch.dtype | None = None,
    compact: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    channels = upstream.shape[-1]
    if upstream.numel() == 0:
        cont_shape = (1,) * upstream.ndim if compact else (*upstream.shape[:-1], 2)
        weight_shape = (1, 1) if compact else (channels, vocabulary_size + 2)
        grad_continuous = (
            zeros_with_dependency(upstream, cont_shape).to(continuous_grad_dtype)
            if continuous_grad_dtype is not None
            else None
        )
        grad_weight = (
            zeros_with_dependency(upstream, weight_shape).to(weight_grad_dtype)
            if weight_grad_dtype is not None
            else None
        )
        return grad_continuous, grad_weight

    compute_dtype = upstream.dtype if prepared_dtype is None else prepared_dtype
    with torch.autocast(device_type="cuda", enabled=False):
        flat_upstream = upstream.resolve_neg().to(compute_dtype).reshape(-1, channels)
        grad_continuous = None
        if continuous_grad_dtype is not None:
            assert weight is not None
            continuous_weight = weight[:, vocabulary_size:].resolve_neg().to(compute_dtype)
            grad_continuous = (
                (flat_upstream @ continuous_weight).reshape(*upstream.shape[:-1], 2).to(continuous_grad_dtype)
            )

        grad_weight = None
        if weight_grad_dtype is not None:
            assert tokens is not None and continuous is not None
            flat_continuous = continuous.resolve_neg().to(compute_dtype).reshape(-1, 2)
            projected = flat_upstream.transpose(0, 1) @ flat_continuous
            if vocabulary_size > 0:
                flat_tokens = tokens.resolve_neg().reshape(-1).long()
                valid = (flat_tokens >= 0) & (flat_tokens < vocabulary_size)
                safe_ids = torch.where(valid, flat_tokens, 0)
                masked_upstream = torch.where(valid.unsqueeze(-1), flat_upstream, 0)
                categorical = (
                    flat_upstream.new_zeros((vocabulary_size, channels))
                    .index_add(0, safe_ids, masked_upstream)
                    .transpose(0, 1)
                )
            else:
                categorical = flat_upstream.new_zeros((channels, 0))
            grad_weight = torch.cat((categorical, projected), dim=-1).to(weight_grad_dtype)

    return grad_continuous, grad_weight
