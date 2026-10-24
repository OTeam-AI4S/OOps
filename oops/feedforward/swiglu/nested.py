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

from oops.runtime import packed_static_axis, unsupported


def _pack_swiglu_input(input: NestedTensor, weights: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, int]:
    if any(isinstance(weight, NestedTensor) for weight in weights):
        raise ValueError("swiglu NestedTensor input requires dense shared weights")
    channel = input.dim() - 2
    if channel < 0 or any(axis == channel for axis in input.ragged_dims):
        raise unsupported("swiglu", "requires a static final element channel")
    packed = input.values()
    channel_axis = packed_static_axis(input, channel)
    if channel_axis != packed.ndim - 1:
        packed = packed.movedim(channel_axis, -1)
    return packed, channel_axis


def _unpack_swiglu_output(input: NestedTensor, output: Tensor, channel_axis: int) -> NestedTensor:
    if channel_axis != output.ndim - 1:
        output = output.movedim(-1, channel_axis)
    return input.packed_like(output)
