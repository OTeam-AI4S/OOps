# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor


def _cpu_token_mask_from_msa_mask(msa_mask: Tensor) -> Tensor:
    assert not msa_mask.is_cuda
    return msa_mask.bool().any(dim=-2)


def _cpu_pair_mask_from_token_mask(token_mask: Tensor) -> Tensor:
    assert not token_mask.is_cuda
    dense_mask = token_mask.bool()
    return dense_mask[..., :, None] & dense_mask[..., None, :]


def _cpu_pair_mask_from_msa_mask(msa_mask: Tensor) -> Tensor:
    assert not msa_mask.is_cuda
    token_mask = _cpu_token_mask_from_msa_mask(msa_mask)
    return token_mask[..., :, None] & token_mask[..., None, :]
