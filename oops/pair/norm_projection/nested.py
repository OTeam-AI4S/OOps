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

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import packed_static_axis, require_shape, unsupported
from oops.runtime.nested import wrap_nested_channels

from .execution import PairProjectionLayout, _project_pairs


def _norm_projection_nested(
    pair: NestedTensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    *,
    output_layout: PairProjectionLayout,
) -> NestedTensor:
    if output_layout not in ("head_last", "head_major"):
        raise ValueError("output_layout must be 'head_last' or 'head_major'")
    if pair.dim() < 4:
        raise ValueError("norm_projection nested pair elements must have shape (*prefix, Q_i, K_i, C)")
    channel_dim = pair.dim() - 2
    if any(axis == channel_dim for axis in pair.ragged_dims):
        raise unsupported("norm_projection", "requires a static nested pair channel width")

    channels = packed_static_axis(pair, channel_dim)
    packed_pair = pair.values()
    if packed_pair.dim() != pair.dim() - len(pair.ragged_dims):
        raise ValueError("norm_projection packed values must match the nested pair layout")
    if channels != packed_pair.dim() - 1:
        packed_pair = packed_pair.movedim(channels, -1)
    require_shape(packed_pair.shape[-1] == pair.shape[-1], "norm_projection packed channels must match pair channels")
    projected = _project_pairs(
        packed_pair, pair_norm_weight, pair_norm_bias, projection_weight, eps, output_layout="head_last", packed=True
    )
    if channels != projected.dim() - 1:
        projected = projected.movedim(-1, channels)
    return _wrap_projected_pairs(pair, projected, head_major=output_layout == "head_major")


def _wrap_projected_pairs(pair: NestedTensor, projected: Tensor, *, head_major: bool) -> NestedTensor:
    output = wrap_nested_channels(pair, projected)
    if not head_major:
        return output
    batch_dim = 0 if pair.batch_first else 1
    element_dims = tuple(dim for dim in range(pair.dim()) if dim != batch_dim)
    row_dim, column_dim, channel_dim = element_dims[-3:]
    permutation = list(range(pair.dim()))
    permutation[row_dim], permutation[column_dim], permutation[channel_dim] = channel_dim, row_dim, column_dim
    return output.permute(tuple(permutation))
