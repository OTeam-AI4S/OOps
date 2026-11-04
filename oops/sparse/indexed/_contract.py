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

from oops.runtime import require_no_forward_mode, require_same_device, require_shape, unsupported

from .native import _indexed_reduce_native
from .triton import triton_indexed_reduce


def _indexed_reduction(
    operator: str,
    values: Tensor,
    indices: Tensor,
    size: int,
    sorted_indices: bool,
    base: Tensor | None = None,
) -> Tensor:
    if (
        not isinstance(values, Tensor)
        or not isinstance(indices, Tensor)
        or (base is not None and not isinstance(base, Tensor))
    ):
        raise TypeError(f"{operator} operands must be tensors")
    if isinstance(size, bool) or not isinstance(size, (int, torch.SymInt)):
        raise TypeError(f"{operator} size must be an integer")
    if type(sorted_indices) is not bool:
        raise TypeError(f"{operator} sorted_indices must be boolean")
    require_shape(size >= 0, f"{operator} size must be nonnegative")
    if values.ndim < 1 or indices.ndim != 1:
        raise ValueError(f"{operator} requires values(E, ...) and indices(E)")
    require_shape(values.shape[0] == indices.shape[0], f"{operator} requires one destination per value row")
    require_shape((indices.shape[0] == 0) | (size > 0), f"{operator} nonempty indices require a nonempty output axis")
    if values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise unsupported(operator, "requires floating values")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{operator} indices must use int32 or int64")
    if any(value is not None and value.layout != torch.strided for value in (base, values, indices)):
        raise unsupported(operator, "requires dense strided operands")
    if base is not None:
        if base.ndim != values.ndim or base.dtype != values.dtype:
            raise ValueError(f"{operator} base and values must have equal rank and dtype")
        for left, right in zip(base.shape[1:], values.shape[1:], strict=True):
            require_shape(left == right, f"{operator} base and values feature axes must match")
    require_same_device(operator, values, indices, base)
    if values.device.type not in ("cpu", "cuda"):
        raise unsupported(operator, "requires CPU or CUDA tensors")
    require_no_forward_mode(operator, values, base)
    if values.is_cuda:
        return triton_indexed_reduce(base, indices, values, size, sorted_indices)
    return _indexed_reduce_native(values, indices, int(size), base)
