# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import plain_tensor_call

from .triton.sorting import _launch_radix_sort


def stable_index_sort(keys: Tensor, *, upper_bound: int | None = None) -> tuple[Tensor, Tensor]:
    r"""Sort integer keys stably along the last axis, optionally assuming all keys lie in [0, upper_bound)."""
    if not keys.is_cuda:
        return torch.sort(keys, stable=True)
    if not plain_tensor_call(keys):
        return _stable_index_sort_cuda(keys)
    return _launch_radix_sort(keys, upper_bound)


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
