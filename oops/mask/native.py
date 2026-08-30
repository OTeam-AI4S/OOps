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

from torch import Tensor


def _cpu_token_mask_from_msa_mask(msa_mask: Tensor) -> Tensor:
    assert not msa_mask.is_cuda
    return msa_mask.bool().any(dim=-2)


def _cpu_pair_mask_from_token_mask(token_mask: Tensor) -> Tensor:
    assert not token_mask.is_cuda
    dense_mask = token_mask.bool()
    return dense_mask[..., :, None] & dense_mask[..., None, :]


def _cpu_pair_mask_from_msa_mask(msa_mask: Tensor) -> Tensor:
    assert not msa_mask.is_cuda
    token_mask = _cpu_token_mask_from_msa_mask(msa_mask)
    return token_mask[..., :, None] & token_mask[..., None, :]
