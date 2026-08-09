# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import feature_tile_id, negate_float_bits, paged_program_id, row_offset


@triton.jit
def _bounded_token(token, tokens):
    return tl.minimum(tl.maximum(token.to(tl.int64), 0), tokens - 1)


@triton.jit
def _resolve_window_block(
    global_block,
    atom_to_token_ptr,
    valid_atoms_ptr,
    token_offsets_ptr,
    atom_offsets_ptr,
    metadata_ptr,
    block_to_sample_ptr,
    num_samples,
    atoms,
    tokens,
    channels,
    n_blocks,
    n_queries,
    n_keys,
    pad_left,
    valid_atoms_value,
    mapping_batch_stride,
    NESTED: tl.constexpr,
    HAS_VALID_TENSOR: tl.constexpr,
    HAS_VALID_VALUE: tl.constexpr,
    PAIR_PREFIX: tl.constexpr,
    PAIR_PREFIX_STRIDES: tl.constexpr,
    PAIR_STRIDES: tl.constexpr,
):
    n_queries_i64 = tl.cast(n_queries, tl.int64)
    n_keys_i64 = tl.cast(n_keys, tl.int64)
    pad_left_i64 = tl.cast(pad_left, tl.int64)
    if NESTED:
        metadata_stride = tl.cast(num_samples, tl.int64) + 1
        sample = tl.load(block_to_sample_ptr + global_block).to(tl.int64)
        local_block = global_block - tl.load(metadata_ptr + metadata_stride + sample).to(tl.int64)
        token_start = tl.load(token_offsets_ptr + sample).to(tl.int64)
        token_end = tl.load(token_offsets_ptr + sample + 1).to(tl.int64)
        tokens_i64 = token_end - token_start
        atom_start = tl.load(atom_offsets_ptr + sample).to(tl.int64)
        atom_end = tl.load(atom_offsets_ptr + sample + 1).to(tl.int64)
        atoms_i64 = atom_end - atom_start
        key_start = local_block * n_queries_i64 - pad_left_i64
        if HAS_VALID_TENSOR:
            key_extent = tl.load(metadata_ptr + 2 * metadata_stride + sample).to(tl.int64)
            key_start = tl.minimum(tl.maximum(key_start, 0), tl.maximum(key_extent - n_keys_i64, 0))
        else:
            key_extent = atoms_i64
        pair_base = tl.load(metadata_ptr + sample).to(tl.int64)
        atom_map_ptr = atom_to_token_ptr + atom_start
    else:
        atoms_i64 = tl.cast(atoms, tl.int64)
        tokens_i64 = tl.cast(tokens, tl.int64)
        channels_i64 = tl.cast(channels, tl.int64)
        n_blocks_i64 = tl.cast(n_blocks, tl.int64)
        batch = global_block // n_blocks_i64
        local_block = global_block % n_blocks_i64
        atom_map_ptr = atom_to_token_ptr + batch * tl.cast(mapping_batch_stride, tl.int64)
        key_start = local_block * n_queries_i64 - pad_left_i64
        if HAS_VALID_TENSOR:
            key_extent = tl.load(valid_atoms_ptr).to(tl.int64)
            key_start = tl.minimum(tl.maximum(key_start, 0), tl.maximum(key_extent - n_keys_i64, 0))
        elif HAS_VALID_VALUE:
            key_extent = tl.cast(valid_atoms_value, tl.int64)
            key_start = tl.minimum(tl.maximum(key_start, 0), tl.maximum(key_extent - n_keys_i64, 0))
        else:
            key_extent = atoms_i64
        if PAIR_STRIDES is None:
            pair_base = batch * tokens_i64 * tokens_i64 * channels_i64
        else:
            pair_base = row_offset(batch, PAIR_PREFIX, PAIR_PREFIX_STRIDES)
    return local_block, atoms_i64, tokens_i64, key_start, key_extent, pair_base, atom_map_ptr


@triton.jit(do_not_specialize=("program_start",))
def token_pair_to_atom_window_gather_forward(
    token_pair_ptr,
    atom_to_token_ptr,
    valid_atoms_ptr,
    token_offsets_ptr,
    atom_offsets_ptr,
    metadata_ptr,
    block_to_sample_ptr,
    out_ptr,
    num_samples,
    atoms,
    tokens,
    channels,
    n_blocks,
    n_queries,
    n_keys,
    pad_left,
    valid_atoms_value,
    mapping_batch_stride,
    QUERY_TILES: tl.constexpr,
    KEY_TILES: tl.constexpr,
    SUB_Q: tl.constexpr,
    SUB_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NESTED: tl.constexpr = False,
    HAS_VALID_TENSOR: tl.constexpr = False,
    HAS_VALID_VALUE: tl.constexpr = False,
    TRANSPOSE_PAIR: tl.constexpr = False,
    PAIR_PREFIX: tl.constexpr = (),
    PAIR_PREFIX_STRIDES: tl.constexpr = (),
    PAIR_STRIDES: tl.constexpr = None,
    PAIR_NEGATIVE: tl.constexpr = False,
    program_start=None,
) -> None:
    # Parallelize over tiles within each window while reusing the previous
    # token-pair tile for consecutive atoms that belong to the same token.
    program = paged_program_id(program_start)
    global_block = program // (QUERY_TILES * KEY_TILES)
    first_q = program // KEY_TILES % QUERY_TILES * SUB_Q
    channel_tile = feature_tile_id()
    c_offs = channel_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    if channel_tile * BLOCK_C >= channels:
        return
    c_mask = c_offs < channels

    channels_i64 = tl.cast(channels, tl.int64)
    n_queries_i64 = tl.cast(n_queries, tl.int64)
    n_keys_i64 = tl.cast(n_keys, tl.int64)
    local_block, atoms_i64, tokens_i64, key_start, key_extent, pair_base, atom_map_ptr = _resolve_window_block(
        global_block,
        atom_to_token_ptr,
        valid_atoms_ptr,
        token_offsets_ptr,
        atom_offsets_ptr,
        metadata_ptr,
        block_to_sample_ptr,
        num_samples,
        atoms,
        tokens,
        channels,
        n_blocks,
        n_queries,
        n_keys,
        pad_left,
        valid_atoms_value,
        mapping_batch_stride,
        NESTED,
        HAS_VALID_TENSOR,
        HAS_VALID_VALUE,
        PAIR_PREFIX,
        PAIR_PREFIX_STRIDES,
        PAIR_STRIDES,
    )

    k_offs = program % KEY_TILES * SUB_K + tl.arange(0, SUB_K)
    k_atom = key_start + k_offs
    k_valid = (k_offs < n_keys) & (k_atom >= 0) & (k_atom < key_extent)
    raw_k = tl.load(atom_map_ptr + k_atom, mask=k_valid, other=0)
    kt = _bounded_token(raw_k, tokens_i64)
    kc_mask = (k_offs[:, None] < n_keys) & c_mask[None, :]
    prev_qt = tl.full((), -1, tl.int64)
    tile = tl.zeros((SUB_K, BLOCK_C), dtype=token_pair_ptr.dtype.element_ty)
    for u in range(first_q, tl.minimum(first_q + SUB_Q, n_queries_i64)):
        q_atom = local_block * n_queries_i64 + u
        raw_q = tl.load(atom_map_ptr + q_atom, mask=q_atom < atoms_i64, other=0)
        qt = _bounded_token(raw_q, tokens_i64)
        if qt != prev_qt:
            if NESTED:
                if TRANSPOSE_PAIR:
                    pair_cell = pair_base + kt * tokens_i64 + qt
                else:
                    pair_cell = pair_base + qt * tokens_i64 + kt
                if PAIR_STRIDES is None:
                    pair_offsets = pair_cell[:, None] * channels_i64 + c_offs[None, :]
                else:
                    pair_offsets = pair_cell[:, None] * PAIR_STRIDES[0] + c_offs[None, :] * PAIR_STRIDES[1]
            elif PAIR_STRIDES is None:
                pair_offsets = pair_base + (qt * tokens_i64 + kt[:, None]) * channels_i64 + c_offs[None, :]
            else:
                pair_offsets = (
                    pair_base + qt * PAIR_STRIDES[0] + kt[:, None] * PAIR_STRIDES[1] + c_offs[None, :] * PAIR_STRIDES[2]
                )
            tile = tl.load(token_pair_ptr + pair_offsets, mask=kc_mask, other=0)
            if PAIR_NEGATIVE:
                tile = negate_float_bits(tile)
            prev_qt = qt
        query = global_block * n_queries_i64 + u
        out_offsets = (query * n_keys_i64 + k_offs[:, None]) * channels_i64 + c_offs[None, :]
        tl.store(out_ptr + out_offsets, tile, mask=kc_mask)


@triton.jit(do_not_specialize=("program_start",))
def window_pair_indices(
    atom_to_token_ptr,
    valid_atoms_ptr,
    token_offsets_ptr,
    atom_offsets_ptr,
    metadata_ptr,
    block_to_sample_ptr,
    pair_idx_ptr,
    num_samples,
    atoms,
    tokens,
    n_blocks,
    n_queries,
    n_keys,
    pad_left,
    valid_atoms_value,
    mapping_batch_stride,
    QUERY_TILES: tl.constexpr,
    KEY_TILES: tl.constexpr,
    SUB_Q: tl.constexpr,
    SUB_K: tl.constexpr,
    NESTED: tl.constexpr = False,
    HAS_VALID_TENSOR: tl.constexpr = False,
    HAS_VALID_VALUE: tl.constexpr = False,
    TRANSPOSE_PAIR: tl.constexpr = False,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    global_block = program // (QUERY_TILES * KEY_TILES)
    n_queries_i64 = tl.cast(n_queries, tl.int64)
    n_keys_i64 = tl.cast(n_keys, tl.int64)
    local_block, atoms_i64, tokens_i64, key_start, key_extent, pair_cell_base, atom_map_ptr = _resolve_window_block(
        global_block,
        atom_to_token_ptr,
        valid_atoms_ptr,
        token_offsets_ptr,
        atom_offsets_ptr,
        metadata_ptr,
        block_to_sample_ptr,
        num_samples,
        atoms,
        tokens,
        1,
        n_blocks,
        n_queries,
        n_keys,
        pad_left,
        valid_atoms_value,
        mapping_batch_stride,
        NESTED,
        HAS_VALID_TENSOR,
        HAS_VALID_VALUE,
        (),
        (),
        None,
    )

    q_offs = program // KEY_TILES % QUERY_TILES * SUB_Q + tl.arange(0, SUB_Q)
    k_offs = program % KEY_TILES * SUB_K + tl.arange(0, SUB_K)
    q_atom = local_block * n_queries_i64 + q_offs
    k_atom = key_start + k_offs
    q_valid = (q_offs < n_queries) & (q_atom < atoms_i64)
    k_valid = (k_offs < n_keys) & (k_atom >= 0) & (k_atom < key_extent)
    qt = _bounded_token(tl.load(atom_map_ptr + q_atom, q_valid, 0), tokens_i64)
    kt = _bounded_token(tl.load(atom_map_ptr + k_atom, k_valid, 0), tokens_i64)
    if NESTED and TRANSPOSE_PAIR:
        cell = pair_cell_base + kt[None, :] * tokens_i64 + qt[:, None]
    else:
        cell = pair_cell_base + qt[:, None] * tokens_i64 + kt[None, :]
    out_pos = (global_block * n_queries_i64 + q_offs[:, None]) * n_keys_i64 + k_offs[None, :]
    tl.store(pair_idx_ptr + out_pos, cell, mask=(q_offs[:, None] < n_queries) & (k_offs[None, :] < n_keys))


@triton.jit
def _window_run_heads(keys_ptr, p, active):
    key = tl.load(keys_ptr + p, active, 0)
    prev = tl.load(keys_ptr + p - 1, active & (p > 0), -1)
    return key, active & (key != prev)


@triton.jit(do_not_specialize=("program_start",))
def window_count_runs(keys_ptr, counts_ptr, points, BLOCK: tl.constexpr, program_start=None) -> None:
    program = paged_program_id(program_start)
    p = program * BLOCK + tl.arange(0, BLOCK)
    _, head = _window_run_heads(keys_ptr, p, p < points)
    tl.store(counts_ptr + program, tl.sum(head.to(tl.int32), 0))


@triton.jit(do_not_specialize=("program_start",))
def window_pack_runs(
    keys_ptr,
    order_ptr,
    prefix_ptr,
    perm_ptr,
    runs_ptr,
    points,
    point_base,
    n_blocks,
    n_queries,
    n_keys,
    BLOCK: tl.constexpr,
    UPSTREAM_PREFIX: tl.constexpr = (),
    UPSTREAM_PREFIX_STRIDES: tl.constexpr = (),
    UPSTREAM_STRIDES: tl.constexpr = None,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    p = program * BLOCK + tl.arange(0, BLOCK)
    active = p < points
    key, head = _window_run_heads(keys_ptr, p, active)
    base = tl.load(prefix_ptr + program - 1, program > 0, 0)
    row = base + tl.cumsum(head.to(tl.int32), 0) - 1
    # Pack (cell, start) per occupied cell. The count stays on device for
    # graph replay and a terminal start bounds the last run.
    tl.store(runs_ptr + 2 * row + 1, key, head)
    tl.store(runs_ptr + 2 * row + 2, p, head)
    point = tl.load(order_ptr + p, active, 0).to(tl.int64)
    if UPSTREAM_STRIDES is not None:
        # Decode the logical point once, shared by all channel tiles.
        point += tl.cast(point_base, tl.int64)
        n_blocks_i64 = tl.cast(n_blocks, tl.int64)
        n_queries_i64 = tl.cast(n_queries, tl.int64)
        n_keys_i64 = tl.cast(n_keys, tl.int64)
        query = point // n_keys_i64
        block = query // n_queries_i64
        point = (
            row_offset(block // n_blocks_i64, UPSTREAM_PREFIX, UPSTREAM_PREFIX_STRIDES)
            + block % n_blocks_i64 * UPSTREAM_STRIDES[0]
            + query % n_queries_i64 * UPSTREAM_STRIDES[1]
            + point % n_keys_i64 * UPSTREAM_STRIDES[2]
        )
    tl.store(perm_ptr + p, point, active)
    if program == 0:
        rows = tl.load(prefix_ptr + (points - 1) // BLOCK).to(tl.int64)
        tl.store(runs_ptr, rows)
        tl.store(runs_ptr + 2 * rows + 2, points)


@triton.jit(do_not_specialize=("program_start",))
def window_csr_backward(
    upstream_ptr,
    perm_ptr,
    runs_ptr,
    keys_or_partials_ptr,
    grad_pair_ptr,
    point_base,
    channels,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    CHUNK: tl.constexpr,
    PARTIAL: tl.constexpr,
    DOUBLE: tl.constexpr = False,
    CHANNEL_STRIDE: tl.constexpr = None,
    UPSTREAM_NEGATIVE: tl.constexpr = False,
    program_start=None,
) -> None:
    program = paged_program_id(program_start)
    if PARTIAL:
        # Sorted endpoints agree exactly when the entire chunk lies in one run.
        rows = tl.num_programs(0).to(tl.int64)
        keys = keys_or_partials_ptr + program * CHUNK
        if tl.load(keys) != tl.load(keys + CHUNK - 1):
            return
    else:
        rows = tl.load(runs_ptr).to(tl.int64)
    channel_tile = feature_tile_id()
    c_offs = channel_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    if channel_tile * BLOCK_C >= channels:
        return
    c_mask = c_offs < channels

    channels_i64 = tl.cast(channels, tl.int64)
    out_dtype: tl.constexpr = grad_pair_ptr.dtype.element_ty
    work_dtype: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    for row in range(program, rows, tl.num_programs(0)):
        if PARTIAL:
            cell = row
            start = row * CHUNK
            end = start + CHUNK
            skip = tl.full((), 0, tl.int64)
        else:
            cell = tl.load(runs_ptr + 2 * row + 1).to(tl.int64)
            start = tl.load(runs_ptr + 2 * row + 2).to(tl.int64)
            end = tl.load(runs_ptr + 2 * row + 4).to(tl.int64)
            first = (start + CHUNK - 1) // CHUNK
            last = end // CHUNK
            skip = tl.maximum(last - first, 0) * CHUNK
        dst = grad_pair_ptr + cell * channels_i64 + c_offs
        acc = tl.zeros((BLOCK_C,), dtype=work_dtype)
        if not PARTIAL:
            if point_base > 0:
                acc = tl.load(dst, mask=c_mask, other=0).to(work_dtype)
        p_lane = tl.arange(0, BLOCK_P)
        for pos in range(start, end - skip, BLOCK_P):
            p_offs = pos + p_lane.to(tl.int64)
            if not PARTIAL:
                # Join the two incomplete ends. Full chunks are merged below.
                p_offs = tl.where(p_offs < first * CHUNK, p_offs, p_offs + skip)
            p_mask = p_offs < end
            point = tl.load(perm_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
            pc_mask = p_mask[:, None] & c_mask[None, :]
            if CHANNEL_STRIDE is None:
                point += tl.cast(point_base, tl.int64)
                upstream_offsets = point[:, None] * channels_i64 + c_offs[None, :]
            else:
                upstream_offsets = point[:, None] + c_offs[None, :] * CHANNEL_STRIDE
            vals = tl.load(upstream_ptr + upstream_offsets, mask=pc_mask, other=0)
            if UPSTREAM_NEGATIVE:
                vals = tl.where(pc_mask, negate_float_bits(vals), 0)
            acc += tl.sum(vals.to(work_dtype), axis=0)

        if not PARTIAL:
            for block in range(first, last, BLOCK_P):
                idx = block + p_lane.to(tl.int64)
                offsets = idx[:, None] * channels_i64 + c_offs[None, :]
                values = tl.load(keys_or_partials_ptr + offsets, (idx[:, None] < last) & c_mask[None, :], 0)
                acc += tl.sum(values, axis=0)
        tl.store(dst, acc.to(out_dtype), mask=c_mask)
