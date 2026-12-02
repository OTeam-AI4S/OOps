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

from . import generic


def triton_gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int,
    width: int,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    if plain_tensor_call(predicted, reference, paired):
        return generic._run_gdt_paths(predicted, reference, paired, seeds, width, iterations)
    return _gdt_paths(predicted, reference, paired, seeds, width, iterations)


@torch.library.custom_op("oops::_gdt_paths_cuda", mutates_args=(), device_types="cuda")
def _gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int,
    width: int,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    return generic._run_gdt_paths(predicted, reference, paired, seeds, width, iterations)


@_gdt_paths.register_fake
def _gdt_paths_fake(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int,
    width: int,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    del predicted, reference, width, iterations
    shape = (*paired.shape[:-1], 4, seeds)
    return (
        torch.empty(shape, device=paired.device, dtype=torch.int64),
        torch.empty(shape, device=paired.device, dtype=torch.bool),
    )


def triton_tm_search(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
) -> tuple[Tensor, Tensor]:
    if plain_tensor_call(predicted, reference, paired, scale):
        return generic._run_tm_search(predicted, reference, paired, scale)
    return _tm_search(predicted, reference, paired, scale)


@torch.library.custom_op("oops::_tm_search_cuda", mutates_args=(), device_types="cuda")
def _tm_search(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
) -> tuple[Tensor, Tensor]:
    return generic._run_tm_search(predicted, reference, paired, scale)


@_tm_search.register_fake
def _tm_search_fake(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
) -> tuple[Tensor, Tensor]:
    del predicted, reference, paired
    return (
        torch.empty(scale.shape, device=scale.device, dtype=scale.dtype),
        torch.empty(scale.shape, device=scale.device, dtype=torch.bool),
    )


def triton_tm_fit_weights(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor,
) -> tuple[Tensor, Tensor]:
    if plain_tensor_call(predicted, reference, paired, scale, search_cutoff):
        return generic._run_tm_fit_weights(predicted, reference, paired, scale, search_cutoff)
    return _tm_fit_weights(predicted, reference, paired, scale, search_cutoff)


@torch.library.custom_op("oops::_tm_fit_weights_cuda", mutates_args=(), device_types="cuda")
def _tm_fit_weights(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor,
) -> tuple[Tensor, Tensor]:
    return generic._run_tm_fit_weights(predicted, reference, paired, scale, search_cutoff)


@_tm_fit_weights.register_fake
def _tm_fit_weights_fake(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor,
) -> tuple[Tensor, Tensor]:
    del predicted, reference, search_cutoff
    return (
        torch.empty(paired.shape, device=paired.device, dtype=torch.bool),
        torch.empty(scale.shape, device=scale.device, dtype=torch.bool),
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_gdt_paths_cuda", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_tm_search_cuda", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_tm_fit_weights_cuda", torch.library.fallthrough_kernel)
