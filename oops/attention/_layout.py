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
from torch.fx.experimental.symbolic_shapes import statically_known_true


def attention_copy_shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(
        torch.sym_min(size, 1) if broadcast else size
        for size, broadcast in zip(tensor.shape, _attention_broadcast_axes(tensor), strict=True)
    )


def compact_attention_view(tensor: Tensor) -> Tensor:
    broadcast = _attention_broadcast_axes(tensor)
    if not any(broadcast):
        return tensor
    return tensor[tuple(slice(None, 1) if axis else slice(None) for axis in broadcast)]


def _attention_broadcast_axes(tensor: Tensor) -> tuple[bool, ...]:
    return tuple(statically_known_true(stride == 0) for stride in tensor.stride())
