# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import CUDA_MAX_GRID_X, INT32_MAX, unsupported

from . import routing_kernel

_RADIX_BLOCK = 512
_RADIX_BITS = 8
_SCAN_BLOCK = 1024
_OFFSET_BLOCK = 256


def _routing_metadata(
    expert_indices: Tensor,
    num_experts: int,
    *,
    return_order: bool = False,
    return_offsets: bool = True,
    compact_indices: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor]:
    r"""Build a stable inverse and the requested routing metadata with up to eight bits per radix pass."""
    expert_indices = expert_indices.resolve_neg()
    tokens, top_k = expert_indices.shape
    assignments = tokens * top_k
    # Public dispatch exposes int64 maps. Bounded routing windows can use compact internal maps.
    assert not compact_indices or assignments <= INT32_MAX
    index_dtype = torch.int32 if compact_indices else torch.int64
    device = expert_indices.device
    inverse = torch.empty((tokens, top_k), device=device, dtype=index_dtype)
    if not assignments:
        order = inverse.reshape(-1) if return_order else None
        offsets = torch.zeros((num_experts + 1,), device=device, dtype=index_dtype) if return_offsets else None
        return order, offsets, inverse

    chunks = ceil_div(assignments, _RADIX_BLOCK)
    offset_programs = ceil_div(num_experts, _OFFSET_BLOCK) if return_offsets else 0
    if max(chunks, offset_programs) > CUDA_MAX_GRID_X:
        raise unsupported("moe_dispatch", "exceeds CUDA launch limits")

    row_offsets = torch.empty((num_experts + 1,), device=device, dtype=index_dtype) if return_offsets else None
    bits = max(1, (num_experts - 1).bit_length())
    bins = 1 << min(_RADIX_BITS, max(5, bits))  # Keep at least one warp of bins.
    shifts = range(0, bits, _RADIX_BITS)
    passes = len(shifts)
    need_keys = return_offsets and shifts[-1] > 0
    count_dtype = torch.int32 if assignments <= INT32_MAX else torch.int64
    counts = torch.empty((bins, chunks), device=device, dtype=count_dtype)
    buf_a = torch.empty((assignments,), device=device, dtype=index_dtype) if passes > 1 or return_order else inverse
    buf_b = (
        torch.empty((assignments,), device=device, dtype=index_dtype)
        if passes > 2 or (passes == 2 and return_order)
        else inverse
    )
    sorted_keys = expert_indices.new_empty((assignments,)) if need_keys else None
    dest_order = buf_a

    for pass_index, shift in enumerate(shifts):
        identity = pass_index == 0
        final = pass_index == passes - 1
        source_order = buf_b if (pass_index & 1) == 0 else buf_a
        dest_order = buf_a if (pass_index & 1) == 0 else buf_b
        write_order = return_order or not final
        arguments = (assignments, chunks, top_k, *expert_indices.stride(), shift, bins, _RADIX_BLOCK)
        routing_kernel._count_digits[(chunks,)](
            expert_indices,
            source_order,
            counts,
            *arguments,
            identity,
            num_warps=4,
        )
        routing_kernel._scan_counts[(bins,)](
            counts,
            chunks,
            _SCAN_BLOCK,
            num_warps=4,
        )
        routing_kernel._scatter_digits[(chunks,)](
            expert_indices,
            source_order,
            counts,
            dest_order,
            inverse,
            *arguments,
            identity,
            final,
            WRITE_ORDER=write_order,
            WRITE_KEYS=final and need_keys,
            sorted_keys=sorted_keys,
            key_experts=num_experts,
            row_offsets=row_offsets if passes == 1 else None,
            num_warps=4,
        )

    if row_offsets is not None and sorted_keys is not None:
        routing_kernel._routing_offsets[(offset_programs,)](
            sorted_keys,
            counts,
            row_offsets,
            assignments,
            num_experts,
            chunks,
            _OFFSET_BLOCK,
            bins,
            shifts[-1],
            num_warps=4,
        )
    return dest_order if return_order else None, row_offsets, inverse
