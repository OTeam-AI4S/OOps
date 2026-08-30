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

from oops.runtime import empty_contiguous, is_tracing

from .generic import _dense_msa_impl, _dense_pair_impl, _msa_impl, _pair_impl

torch.library.define(
    "oops::_packed_msa_mask", "(Tensor values, Tensor sizes, Tensor offsets, bool pair, bool token_major) -> Tensor"
)


@torch.library.impl("oops::_packed_msa_mask", "cuda")
def _packed_msa_mask(values: Tensor, sizes: Tensor, offsets: Tensor, pair: bool, token_major: bool) -> Tensor:
    return _msa_impl(values, sizes, offsets, pair, token_major)


def packed_msa_any(values: Tensor, sizes: Tensor, offsets: Tensor, token_major: bool) -> Tensor:
    execute = torch.ops.oops._packed_msa_mask.default if is_tracing(values) else _msa_impl
    return execute(values, sizes, offsets, False, token_major)


def packed_msa_pair_mask(values: Tensor, sizes: Tensor, offsets: Tensor, token_major: bool) -> Tensor:
    execute = torch.ops.oops._packed_msa_mask.default if is_tracing(values) else _msa_impl
    return execute(values, sizes, offsets, True, token_major)


@torch.library.register_fake("oops::_packed_msa_mask")
def _packed_msa_mask_fake(values: Tensor, sizes: Tensor, offsets: Tensor, pair: bool, token_major: bool) -> Tensor:
    del sizes, offsets, pair, token_major
    total = torch.library.get_ctx().new_dynamic_size(min=0)
    return values.new_empty((total,), dtype=torch.bool)


torch.library.define("oops::_packed_pair_mask", "(Tensor values, Tensor offsets) -> Tensor")


@torch.library.impl("oops::_packed_pair_mask", "cuda")
def _packed_pair_mask(values: Tensor, offsets: Tensor) -> Tensor:
    return _pair_impl(values, offsets)


def packed_pair_mask(values: Tensor, offsets: Tensor) -> Tensor:
    execute = torch.ops.oops._packed_pair_mask.default if is_tracing(values) else _pair_impl
    return execute(values, offsets)


@torch.library.register_fake("oops::_packed_pair_mask")
def _packed_pair_mask_fake(values: Tensor, offsets: Tensor) -> Tensor:
    del offsets
    total = torch.library.get_ctx().new_dynamic_size(min=0)
    return values.new_empty((total,), dtype=torch.bool)


@torch.library.custom_op("oops::_dense_msa_mask_cuda", mutates_args=(), device_types="cuda")
def _dense_msa_mask_cuda(msa_mask: Tensor, pair: bool) -> Tensor:
    return _dense_msa_impl(msa_mask, pair)


@_dense_msa_mask_cuda.register_fake
def _dense_msa_mask_cuda_fake(msa_mask: Tensor, pair: bool) -> Tensor:
    n = msa_mask.shape[-1]
    shape = (*msa_mask.shape[:-2], n, n) if pair else (*msa_mask.shape[:-2], n)
    return empty_contiguous(shape, device=msa_mask.device, dtype=torch.bool)


@torch.library.custom_op("oops::_dense_pair_mask_cuda", mutates_args=(), device_types="cuda")
def _dense_pair_mask_cuda(token_mask: Tensor) -> Tensor:
    return _dense_pair_impl(token_mask)


@_dense_pair_mask_cuda.register_fake
def _dense_pair_mask_cuda_fake(token_mask: Tensor) -> Tensor:
    n = token_mask.shape[-1]
    return empty_contiguous((*token_mask.shape[:-1], n, n), device=token_mask.device, dtype=torch.bool)


def dense_msa_any(msa_mask: Tensor) -> Tensor:
    if is_tracing(msa_mask):
        return _dense_msa_mask_cuda(msa_mask, False)
    return _dense_msa_impl(msa_mask, False)


def dense_msa_pair_mask(msa_mask: Tensor) -> Tensor:
    if is_tracing(msa_mask):
        return _dense_msa_mask_cuda(msa_mask, True)
    return _dense_msa_impl(msa_mask, True)


def dense_pair_mask(token_mask: Tensor) -> Tensor:
    if is_tracing(token_mask):
        return _dense_pair_mask_cuda(token_mask)
    return _dense_pair_impl(token_mask)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_dense_msa_mask_cuda", "_dense_pair_mask_cuda", "_packed_msa_mask", "_packed_pair_mask"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
