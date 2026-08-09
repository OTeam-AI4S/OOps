# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor

from oops.runtime import empty_contiguous


def _empty_dense_windows(token_pair: Tensor, atom_to_token: Tensor, n_queries: int, n_keys: int) -> Tensor:
    blocks = (atom_to_token.shape[-1] + n_queries - 1) // n_queries
    return empty_contiguous(
        (*token_pair.shape[:-3], blocks, n_queries, n_keys, token_pair.shape[-1]),
        device=token_pair.device,
        dtype=token_pair.dtype,
    )


def _pair_gradient_fake(upstream: Tensor, shape: tuple[int, ...]) -> Tensor:
    import torch

    strides = []
    stride = torch.sym_min(upstream.numel(), 1)
    for size in reversed(shape):
        strides.append(stride)
        stride *= torch.sym_max(size, 1)
    return upstream.new_empty_strided(shape, tuple(reversed(strides)))
