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

from oops.runtime import plain_tensor_call

from .triton.sorting import _launch_radix_sort


def stable_index_sort(keys: Tensor) -> tuple[Tensor, Tensor]:
    r"""Sort integer keys stably along the final axis."""
    if not keys.is_cuda:
        return torch.sort(keys, stable=True)
    if not plain_tensor_call(keys):
        return _stable_index_sort_cuda(keys)
    return _launch_radix_sort(keys)


def stable_index_vector_sort(keys: Tensor) -> tuple[Tensor, Tensor]:
    r"""Sort an index vector stably while preserving symbolic edge lengths during tracing."""
    return stable_index_sort(keys)


def _empty_sort_result(keys: Tensor) -> tuple[Tensor, Tensor]:
    return (
        torch.empty(keys.shape, device=keys.device, dtype=keys.dtype),
        torch.empty(keys.shape, device=keys.device, dtype=torch.long),
    )


@torch.library.custom_op("oops::_stable_index_sort_cuda", mutates_args=(), device_types="cuda")
def _stable_index_sort_cuda(keys: Tensor) -> tuple[Tensor, Tensor]:
    return _launch_radix_sort(keys)


@_stable_index_sort_cuda.register_fake
def _stable_index_sort_cuda_fake(keys: Tensor) -> tuple[Tensor, Tensor]:
    return _empty_sort_result(keys)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_stable_index_sort_cuda", torch.library.fallthrough_kernel)
