# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context, plain_tensor_call


@triton.jit
def _index(ptr, position, live, stride: tl.constexpr, negative: tl.constexpr):
    value = tl.load(ptr + position * stride, live, 0)
    if negative:
        value = -value
    return value.to(tl.int64)


@triton.jit
def _check_csr(
    offsets,
    ids,
    destinations,
    failed,
    rows,
    edges,
    nodes,
    tiles,
    offset_stride: tl.constexpr,
    id_stride: tl.constexpr,
    dst_stride: tl.constexpr,
    offset_neg: tl.constexpr,
    id_neg: tl.constexpr,
    dst_neg: tl.constexpr,
    block: tl.constexpr,
):
    for tile in range(tl.program_id(0).to(tl.int64), tiles, tl.num_programs(0)):
        position = tile * block + tl.arange(0, block)
        current = _index(offsets, position, position <= rows, offset_stride, offset_neg)
        previous = _index(offsets, position - 1, (position > 0) & (position <= rows), offset_stride, offset_neg)
        invalid = (current < previous) | ((position == 0) & (current != 0))
        if edges is not None:
            invalid |= (position == rows) & (current != edges)
        if ids is not None:
            live = position < edges
            row = _index(ids, position, live, id_stride, id_neg)
            legal = live & (row >= 0) & (row < rows)
            left = _index(offsets, row, legal, offset_stride, offset_neg)
            right = _index(offsets, row + 1, legal, offset_stride, offset_neg)
            invalid |= live & (~legal | (position < left) | (position >= right))
        if destinations is not None:
            dst = _index(destinations, position, position < edges, dst_stride, dst_neg)
            invalid |= (position < edges) & ((dst < 0) | (dst >= nodes))
        if tl.max(invalid.to(tl.int32), 0) != 0:
            tl.atomic_or(failed, 1, sem="relaxed")


def valid_cuda_csr(
    offsets: Tensor,
    edges: int | None,
    ids: Tensor | None,
    destinations: Tensor | None,
    nodes: int | None,
) -> bool:
    tensors = offsets, ids, destinations
    if not plain_tensor_call(*tensors) or any(t is not None and t.layout is not torch.strided for t in tensors):
        return False
    if any(count is not None and count > torch.iinfo(torch.int64).max for count in (edges, nodes)):
        return False
    # Sorted offsets with the correct endpoints already imply the range check.
    # Build the detailed diagnostics only if this pass detects an error.
    count = max(t.numel() for t in tensors if t is not None)
    tiles = triton.cdiv(count, 1024)
    with cuda_device_context(offsets.device):
        failed = torch.zeros((), device=offsets.device, dtype=torch.int32)
        _check_csr[(min(tiles, CUDA_MAX_GRID_X),)](
            offsets,
            ids,
            destinations,
            failed,
            offsets.numel() - 1,
            edges,
            nodes,
            tiles,
            offsets.stride(0),
            ids.stride(0) if ids is not None else 1,
            destinations.stride(0) if destinations is not None else 1,
            offsets.is_neg(),
            ids is not None and ids.is_neg(),
            destinations is not None and destinations.is_neg(),
            1024,
            num_warps=4,
        )
        return not failed.item()
