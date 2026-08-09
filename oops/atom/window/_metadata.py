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

from oops.runtime import empty_contiguous


def _empty_dense_windows(token_pair: Tensor, atom_to_token: Tensor, n_queries: int, n_keys: int) -> Tensor:
    blocks = (atom_to_token.shape[-1] + n_queries - 1) // n_queries
    return empty_contiguous(
        (*token_pair.shape[:-3], blocks, n_queries, n_keys, token_pair.shape[-1]),
        device=token_pair.device,
        dtype=token_pair.dtype,
    )


def _pair_gradient_fake(upstream: Tensor, shape: tuple[int, ...]) -> Tensor:
    import torch

    strides = []
    stride = torch.sym_min(upstream.numel(), 1)
    for size in reversed(shape):
        strides.append(stride)
        stride *= torch.sym_max(size, 1)
    return upstream.new_empty_strided(shape, tuple(reversed(strides)))
