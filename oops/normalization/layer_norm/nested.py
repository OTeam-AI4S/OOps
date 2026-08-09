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

from collections.abc import Iterable

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import packed_static_axis, unsupported

from .dense import _iter_shape, _layer_norm_dense


def _layer_norm_nested(
    input: NestedTensor,
    normalized_shape: int | Iterable[int],
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
) -> NestedTensor:
    if isinstance(weight, NestedTensor) or isinstance(bias, NestedTensor):
        raise ValueError("layer_norm NestedTensor input requires dense affine parameters")
    if input.dim() < 2:
        raise unsupported(
            "layer_norm",
            "requires at least one element axis",
            ragged_dims=input.ragged_dims,
        )
    shape = _iter_shape(normalized_shape)
    element_rank = input.dim() - 1
    if not shape or len(shape) > element_rank:
        raise ValueError("layer_norm normalized_shape must match trailing element dimensions")
    normalized_axes = range(element_rank - len(shape), element_rank)
    if any(axis >= normalized_axes.start for axis in input.ragged_dims):
        raise unsupported(
            "layer_norm",
            "requires all normalized element dimensions to be static",
            ragged_dims=input.ragged_dims,
        )

    packed = input.values()
    packed_axes = tuple(packed_static_axis(input, axis) for axis in normalized_axes)
    tail = tuple(range(packed.dim() - len(shape), packed.dim()))
    if packed_axes != tail:
        packed = packed.movedim(packed_axes, tail)
    output = _layer_norm_dense(packed, shape, weight, bias, eps)
    if packed_axes != tail:
        output = output.movedim(tail, packed_axes)
    return input.packed_like(output)
