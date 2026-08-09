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

from math import prod

import torch
from torch import Tensor

from oops.runtime import cuda_device_context

from .ordinary import _ordinary_vjps


def assignment_mean_backward(
    upstream: Tensor,
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    features: Tensor,
    totals: Tensor,
    need_atom: bool,
    need_weights: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    prefix = totals.shape[:-2]
    atoms, channels = atom.shape[-2:]
    tokens = weights.shape[-1]
    if not (prod(prefix) and atoms and tokens and channels):
        return (
            torch.zeros_like(atom, memory_format=torch.contiguous_format) if need_atom else None,
            torch.zeros_like(weights, memory_format=torch.contiguous_format) if need_weights else None,
            torch.zeros_like(mask, memory_format=torch.contiguous_format) if need_mask else None,
        )

    with cuda_device_context(atom.device):
        return _ordinary_vjps(
            atom,
            weights.resolve_neg(),
            mask,
            offset.resolve_neg(),
            upstream.resolve_neg().expand(*prefix, tokens, channels),
            features,
            totals.contiguous().resolve_neg(),
            need_atom,
            need_weights,
            need_mask,
        )
