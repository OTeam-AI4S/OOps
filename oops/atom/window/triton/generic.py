# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import (
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps_if_needed,
    cuda_device_context,
    require_shape,
    tensors_share_device,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from ...layout import AtomTokenLayout
from . import kernel
from .profiles import WINDOW_GATHER_SCHEDULE
from .schedule import WindowBlockTilePlan, WindowGatherProblem

WINDOW_FLOAT_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)
# Bound radix-sort scratch and stay below the CUDA sort limit of INT32_MAX items.
_SORT_POINTS = 1 << 26


def _select_plan(
    device: torch.device, n_keys: int, channels: int, dtype: torch.dtype, *, backward: bool
) -> WindowBlockTilePlan:
    problem = WindowGatherProblem(n_keys=max(1, n_keys), channels=max(1, channels), dtype=dtype, backward=backward)
    target = cuda_device_caps_if_needed(device, WINDOW_GATHER_SCHEDULE.target_changes_config(problem))
    return WINDOW_GATHER_SCHEDULE.resolve(problem, target=target)


def supports_token_pair_to_atom_window_gather_dense(
    token_pair: Tensor,
    atom_to_token: Tensor | AtomTokenLayout,
    n_queries: int,
    n_keys: int,
) -> bool:
    layout = atom_to_token
    atom_to_token = layout.atom_to_token if isinstance(layout, AtomTokenLayout) else layout
    layout_supported = (
        token_pair.is_cuda
        and atom_to_token.is_cuda
        and tensors_share_device(token_pair, atom_to_token)
        and token_pair.layout is torch.strided
        and atom_to_token.layout is torch.strided
        and atom_to_token.dim() >= 1
        and token_pair.dim() >= 3
        and token_pair.dtype in WINDOW_FLOAT_DTYPES
        and atom_to_token.dtype == torch.long
        and n_queries > 0
        and n_keys > 0
    )
    if not layout_supported:
        return False
    shape_matches = token_pair.shape[-3] == token_pair.shape[-2]
    if isinstance(layout, AtomTokenLayout):
        shape_matches = shape_matches & (layout.num_tokens == token_pair.shape[-2])
    if isinstance(shape_matches, torch.SymBool):
        require_shape(shape_matches, "token_pair token dimensions and AtomTokenLayout.num_tokens must match")
        return True
    return shape_matches


def supports_token_pair_to_atom_window_gather_nested(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
) -> bool:
    metadata = (token_offsets, atom_offsets, packed_metadata, block_to_sample)
    samples = atom_offsets.shape[0] - 1
    return (
        token_pair.is_cuda
        and token_pair.dim() == 2
        and token_pair.layout is torch.strided
        and token_pair.dtype in WINDOW_FLOAT_DTYPES
        and atom_to_token.is_cuda
        and atom_to_token.dtype is torch.long
        and atom_to_token.dim() in (1, 2)
        and atom_to_token.layout is torch.strided
        and tensors_share_device(token_pair, atom_to_token, *metadata)
        and samples >= 0
        and token_offsets.dtype is torch.int64
        and atom_offsets.dtype is torch.int64
        and packed_metadata.dtype is torch.int64
        and block_to_sample.dtype is torch.int64
        and all(tensor.dim() == 1 and tensor.is_contiguous() for tensor in metadata)
        and token_offsets.shape == atom_offsets.shape
        and packed_metadata.shape[0] == 3 * atom_offsets.shape[0]
    )


def _dense_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    atoms_per_token: int | None,
    n_queries: int,
    n_keys: int,
    valid_tensor: Tensor | None = None,
    valid_value: int = -1,
) -> Tensor:
    del atoms_per_token
    input_shape = tuple(token_pair.shape)
    batch = math.prod(input_shape[:-3]) if token_pair.dim() > 3 else 1
    tokens = input_shape[-2]
    channels = input_shape[-1]
    atoms = atom_to_token.shape[-1]
    n_blocks = ceil_div(atoms, n_queries)
    total_blocks = batch * n_blocks
    output_shape = (*input_shape[:-3], n_blocks, n_queries, n_keys, channels)

    with cuda_device_context(token_pair.device):
        if total_blocks == 0 or channels == 0:
            return torch.empty(output_shape, device=token_pair.device, dtype=token_pair.dtype)
        pair_layout: dict[str, Any] = {}
        if not token_pair.is_contiguous():
            strides = token_pair.stride()
            pair_layout.update(
                PAIR_PREFIX=tuple(input_shape[:-3]),
                PAIR_PREFIX_STRIDES=strides[:-3],
                PAIR_STRIDES=strides[-3:],
            )
        if token_pair.is_neg():
            pair_layout["PAIR_NEGATIVE"] = True

        atom_to_token = atom_to_token.resolve_neg().contiguous()
        mapping_batch_stride = atoms if atom_to_token.ndim > 1 else 0
        plan = _select_plan(token_pair.device, n_keys, channels, token_pair.dtype, backward=False)
        query_tiles = ceil_div(n_queries, plan.sub_queries)
        key_tiles = ceil_div(n_keys, plan.sub_keys)
        _, gy, gz = feature_grid(1, plan.channel_tiles)
        out = torch.empty(
            (batch, n_blocks, n_queries, n_keys, channels),
            device=token_pair.device,
            dtype=token_pair.dtype,
        )
        placeholder = atom_to_token
        launch_program_tiles(
            kernel.token_pair_to_atom_window_gather_forward,
            total_blocks * query_tiles * key_tiles,
            token_pair,
            atom_to_token,
            valid_tensor if valid_tensor is not None else placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            out,
            0,
            atoms,
            tokens,
            channels,
            n_blocks,
            n_queries,
            n_keys,
            (n_keys - n_queries) // 2,
            valid_value,
            mapping_batch_stride,
            query_tiles,
            key_tiles,
            plan.sub_queries,
            plan.sub_keys,
            plan.block_channels,
            NESTED=False,
            HAS_VALID_TENSOR=valid_tensor is not None,
            HAS_VALID_VALUE=valid_tensor is None and valid_value >= 0,
            TRANSPOSE_PAIR=False,
            grid_tail=(gy, gz),
            num_warps=plan.num_warps,
            **pair_layout,
        )
        return out.reshape(output_shape)


def _dense_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    atoms_per_token: int | None = None,
    valid_tensor: Tensor | None = None,
    valid_value: int = -1,
) -> Tensor:
    del atoms_per_token
    batch = math.prod(upstream.shape[:-4]) if upstream.dim() > 4 else 1
    n_blocks = upstream.shape[-4]
    n_queries = upstream.shape[-3]
    n_keys = upstream.shape[-2]
    channels = upstream.shape[-1]
    output_shape = (*upstream.shape[:-4], tokens, tokens, channels)
    total_blocks = batch * n_blocks
    pair_positions = batch * tokens * tokens

    with cuda_device_context(upstream.device):
        if total_blocks == 0 or channels == 0 or tokens == 0:
            return torch.zeros(output_shape, device=upstream.device, dtype=upstream.dtype)
        atom_to_token = atom_to_token.resolve_neg().contiguous()
        atoms = atom_to_token.shape[-1]
        has_valid_tensor = valid_tensor is not None
        has_valid_value = valid_tensor is None and valid_value >= 0
        mapping_batch_stride = atoms if atom_to_token.ndim > 1 else 0
        pad_left = (n_keys - n_queries) // 2
        plan = _select_plan(upstream.device, n_keys, channels, upstream.dtype, backward=True)

        pair_idx = _empty_window_indices(upstream, pair_positions)
        query_tiles = ceil_div(n_queries, plan.sub_queries)
        key_tiles = ceil_div(n_keys, plan.sub_keys)
        placeholder = atom_to_token
        launch_program_tiles(
            kernel.window_pair_indices,
            total_blocks * query_tiles * key_tiles,
            atom_to_token,
            valid_tensor if valid_tensor is not None else placeholder,
            placeholder,
            placeholder,
            placeholder,
            placeholder,
            pair_idx,
            0,
            atoms,
            tokens,
            n_blocks,
            n_queries,
            n_keys,
            pad_left,
            valid_value,
            mapping_batch_stride,
            query_tiles,
            key_tiles,
            plan.sub_queries,
            plan.sub_keys,
            NESTED=False,
            HAS_VALID_TENSOR=has_valid_tensor,
            HAS_VALID_VALUE=has_valid_value,
            TRANSPOSE_PAIR=False,
            num_warps=plan.num_warps,
        )
        flat = _run_csr_backward(upstream, pair_idx, pair_positions, plan)
        return flat.reshape(output_shape)


def _nested_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    with cuda_device_context(token_pair.device):
        pair_negative = token_pair.is_neg()
        atom_to_token = atom_to_token.flatten().resolve_neg().contiguous()
        num_samples = atom_offsets.shape[0] - 1
        total_blocks = block_to_sample.shape[0]
        channels = token_pair.shape[1]
        output = torch.empty(
            (total_blocks, n_queries, n_keys, channels),
            device=token_pair.device,
            dtype=token_pair.dtype,
        )
        if total_blocks > 0 and channels > 0:
            plan = _select_plan(token_pair.device, n_keys, channels, token_pair.dtype, backward=False)
            query_tiles = ceil_div(n_queries, plan.sub_queries)
            key_tiles = ceil_div(n_keys, plan.sub_keys)
            _, gy, gz = feature_grid(1, plan.channel_tiles)
            launch_program_tiles(
                kernel.token_pair_to_atom_window_gather_forward,
                total_blocks * query_tiles * key_tiles,
                token_pair,
                atom_to_token,
                atom_to_token,
                token_offsets,
                atom_offsets,
                packed_metadata,
                block_to_sample,
                output,
                num_samples,
                0,
                0,
                channels,
                total_blocks,
                n_queries,
                n_keys,
                (n_keys - n_queries) // 2,
                -1,
                0,
                query_tiles,
                key_tiles,
                plan.sub_queries,
                plan.sub_keys,
                plan.block_channels,
                NESTED=True,
                HAS_VALID_TENSOR=has_num_valid_atoms,
                HAS_VALID_VALUE=False,
                TRANSPOSE_PAIR=transpose_pair,
                PAIR_STRIDES=None if token_pair.is_contiguous() else token_pair.stride(),
                PAIR_NEGATIVE=pair_negative,
                grid_tail=(gy, gz),
                num_warps=plan.num_warps,
            )
        return output


def _nested_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    pair_positions: int,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    with cuda_device_context(upstream.device):
        atom_to_token = atom_to_token.flatten().resolve_neg().contiguous()
        num_samples = atom_offsets.shape[0] - 1
        total_blocks = block_to_sample.shape[0]
        channels = upstream.shape[-1]
        if total_blocks == 0 or channels == 0 or pair_positions == 0:
            return torch.zeros((pair_positions, channels), device=upstream.device, dtype=upstream.dtype)

        pad_left = (n_keys - n_queries) // 2
        plan = _select_plan(upstream.device, n_keys, channels, upstream.dtype, backward=True)

        pair_idx = _empty_window_indices(upstream, pair_positions)
        query_tiles = ceil_div(n_queries, plan.sub_queries)
        key_tiles = ceil_div(n_keys, plan.sub_keys)
        launch_program_tiles(
            kernel.window_pair_indices,
            total_blocks * query_tiles * key_tiles,
            atom_to_token,
            atom_to_token,
            token_offsets,
            atom_offsets,
            packed_metadata,
            block_to_sample,
            pair_idx,
            num_samples,
            0,
            0,
            total_blocks,
            n_queries,
            n_keys,
            pad_left,
            -1,
            0,
            query_tiles,
            key_tiles,
            plan.sub_queries,
            plan.sub_keys,
            NESTED=True,
            HAS_VALID_TENSOR=has_num_valid_atoms,
            HAS_VALID_VALUE=False,
            TRANSPOSE_PAIR=transpose_pair,
            num_warps=plan.num_warps,
        )
        return _run_csr_backward(upstream, pair_idx, pair_positions, plan)


def _empty_window_indices(upstream: Tensor, pair_positions: int) -> Tensor:
    # Strided inputs reuse the key buffer for physical offsets to channel zero.
    extent = pair_positions
    if not upstream.is_contiguous():
        last = sum((size - 1) * stride for size, stride in zip(upstream.shape[:-1], upstream.stride()[:-1]))
        extent = max(extent, last)
    dtype = torch.int32 if extent <= INT32_MAX else torch.int64
    return torch.empty((math.prod(upstream.shape[:-1]),), device=upstream.device, dtype=dtype)


def _window_upstream_layout(upstream: Tensor) -> dict[str, Any]:
    layout: dict[str, Any] = {}
    if not upstream.is_contiguous():
        strides = upstream.stride()
        layout["UPSTREAM_STRIDES"] = strides[-4:]
        if upstream.ndim > 4:
            layout.update(UPSTREAM_PREFIX=tuple(upstream.shape[:-4]), UPSTREAM_PREFIX_STRIDES=strides[:-4])
    return layout


def _pack_window_runs(upstream: Tensor, indices: Tensor, capacity: int, base: int) -> tuple[Tensor, Tensor]:
    keys, order = indices.sort(stable=True)
    # Reuse the unsorted buffer for tile counts, then for the stable permutation.
    block = 1024
    tiles = ceil_div(indices.numel(), block)
    counts = indices[:tiles]
    launch_program_tiles(kernel.window_count_runs, tiles, keys, counts, indices.numel(), block, num_warps=4)
    prefix = torch.cumsum(counts, dim=0, dtype=torch.int32)
    runs = indices.new_empty((2 * capacity + 3,))
    launch_program_tiles(
        kernel.window_pack_runs,
        tiles,
        keys,
        order,
        prefix,
        indices,
        runs,
        indices.numel(),
        base,
        *upstream.shape[-4:-1],
        block,
        num_warps=4,
        **_window_upstream_layout(upstream),
    )
    return keys, runs


def _run_csr_backward(
    upstream: Tensor,
    pair_idx: Tensor,
    pair_positions: int,
    plan: WindowBlockTilePlan,
) -> Tensor:
    points = pair_idx.numel()
    channels = upstream.shape[-1]
    if points == 0:
        return torch.zeros((pair_positions, channels), device=upstream.device, dtype=upstream.dtype)
    _, gy, gz = feature_grid(1, plan.channel_tiles)
    launch = {
        "DOUBLE": plan.double_precision,
        "CHANNEL_STRIDE": None if upstream.is_contiguous() else upstream.stride(-1),
        "UPSTREAM_NEGATIVE": upstream.is_neg(),
        "grid_tail": (gy, gz),
        "num_warps": plan.csr_num_warps,
    }
    partial_dtype = torch.float64 if plan.double_precision else torch.float32
    # Fully occupied chunks of a long run can reduce in parallel. Reserve at
    # most two bytes of partial sums per point, including wide feature maps.
    chunk = max(512, next_power_of_two(channels * partial_dtype.itemsize // 2))
    # Each occupied cell has one owner. Stable sorting preserves the source
    # order, and contiguous panels carry partial sums in accumulation precision.
    for base in range(0, points, _SORT_POINTS):
        perm = pair_idx[base : base + _SORT_POINTS]
        capacity = min(perm.numel(), pair_positions)
        keys, runs = _pack_window_runs(upstream, perm, capacity, base)
        partials = torch.empty((perm.numel() // chunk, channels), device=upstream.device, dtype=partial_dtype)
        args = (base, channels, plan.csr_block_points, plan.block_channels, chunk)
        launch_program_tiles(
            kernel.window_csr_backward,
            partials.shape[0],
            upstream,
            perm,
            runs,
            keys,
            partials,
            *args,
            PARTIAL=True,
            **launch,
        )
        del keys
        if base == 0:
            dtype = partial_dtype if points > _SORT_POINTS else upstream.dtype
            grad_pair = torch.zeros((pair_positions, channels), device=upstream.device, dtype=dtype)
        launch_program_tiles(
            kernel.window_csr_backward,
            min(capacity, 8192),
            upstream,
            perm,
            runs,
            partials,
            grad_pair,
            *args,
            PARTIAL=False,
            **launch,
        )
        del runs, partials
    return grad_pair.to(upstream.dtype)
