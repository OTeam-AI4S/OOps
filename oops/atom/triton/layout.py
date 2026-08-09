# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context


def invert_permutation(permutation: Tensor) -> Tensor:
    inverse = torch.empty_like(permutation)
    size = permutation.numel()
    if size:
        block = 256
        grid = (min(triton.cdiv(size, block), CUDA_MAX_GRID_X),)
        with cuda_device_context(permutation.device):
            _invert_permutation[grid](permutation, inverse, size, block, num_warps=4)
    return inverse


@triton.jit
def _invert_permutation(permutation, inverse, size, block: tl.constexpr) -> None:
    start = tl.program_id(0).to(tl.int64) * block
    stride = tl.num_programs(0).to(tl.int64) * block
    lane = tl.arange(0, block)
    for offset in tl.range(start, tl.cast(size, tl.int64), stride):
        position = offset + lane
        live = position < size
        destination = tl.load(permutation + position, live, other=0)
        tl.store(inverse + destination, position, live)
