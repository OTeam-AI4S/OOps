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
    total_blocks,
    atoms,
    tokens,
    channels,
    n_blocks,
    n_queries,
    n_keys,
    pad_left,
    valid_atoms_value,
    mapping_batch_stride,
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
    global_block = paged_program_id(program_start)
    if global_block >= total_blocks:
        return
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

    pair_dtype: tl.constexpr = token_pair_ptr.dtype.element_ty
    for k_start in range(0, n_keys, SUB_K):
        k_offs = k_start + tl.arange(0, SUB_K)
        k_in_win = k_offs < n_keys
        k_atom = key_start + k_offs.to(tl.int64)
        k_valid = k_in_win & (k_atom >= 0) & (k_atom < key_extent)
        raw_k = tl.load(atom_map_ptr + k_atom, mask=k_valid, other=0)
        kt = tl.where(k_valid, _bounded_token(raw_k, tokens_i64), 0)
        kc_mask = k_in_win[:, None] & c_mask[None, :]

        prev_qt = tl.full((), -1, tl.int64)
        cached_tile = tl.zeros((SUB_K, BLOCK_C), dtype=pair_dtype)

        for u in range(0, n_queries):
            u_i64 = tl.cast(u, tl.int64)
            q_atom = local_block * n_queries_i64 + u_i64
            q_valid = q_atom < atoms_i64
            raw_q = tl.load(atom_map_ptr + q_atom, mask=q_valid, other=0)
            qt = tl.where(q_valid, _bounded_token(raw_q, tokens_i64), tl.full((), 0, tl.int64))
            if qt != prev_qt:
                if NESTED:
                    if TRANSPOSE_PAIR:
                        pair_cell = pair_base + kt[:, None] * tokens_i64 + qt
                    else:
                        pair_cell = pair_base + qt * tokens_i64 + kt[:, None]
                    pair_offsets = pair_cell * channels_i64 + c_offs.to(tl.int64)[None, :]
                elif PAIR_STRIDES is None:
                    pair_offsets = (
                        pair_base + (qt * tokens_i64 + kt[:, None]) * channels_i64 + c_offs.to(tl.int64)[None, :]
                    )
                else:
                    pair_offsets = (
                        pair_base
                        + qt * PAIR_STRIDES[0]
                        + kt[:, None] * PAIR_STRIDES[1]
                        + c_offs.to(tl.int64)[None, :] * PAIR_STRIDES[2]
                    )
                loaded = tl.load(token_pair_ptr + pair_offsets, mask=kc_mask, other=0).to(pair_dtype)
                if PAIR_NEGATIVE:
                    loaded = negate_float_bits(loaded)
                cached_tile = loaded
                prev_qt = qt
            out_offsets = (
                (global_block * n_queries_i64 + u_i64) * n_keys_i64 + k_offs.to(tl.int64)[:, None]
            ) * channels_i64 + c_offs.to(tl.int64)[None, :]
            tl.store(out_ptr + out_offsets, cached_tile, mask=kc_mask)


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
    total_blocks,
    atoms,
    tokens,
    n_blocks,
    n_queries,
    n_keys,
    pad_left,
    valid_atoms_value,
    mapping_batch_stride,
    SUB_K: tl.constexpr,
    NESTED: tl.constexpr = False,
    HAS_VALID_TENSOR: tl.constexpr = False,
    HAS_VALID_VALUE: tl.constexpr = False,
    TRANSPOSE_PAIR: tl.constexpr = False,
    program_start=None,
) -> None:
    global_block = paged_program_id(program_start)
    if global_block >= total_blocks:
        return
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

    for k_start in range(0, n_keys, SUB_K):
        k_offs = k_start + tl.arange(0, SUB_K)
        k_in_win = k_offs < n_keys
        k_atom = key_start + k_offs.to(tl.int64)
        k_valid = k_in_win & (k_atom >= 0) & (k_atom < key_extent)
        raw_k = tl.load(atom_map_ptr + k_atom, mask=k_valid, other=0)
        kt = tl.where(k_valid, _bounded_token(raw_k, tokens_i64), 0)
        for u in range(0, n_queries):
            u_i64 = tl.cast(u, tl.int64)
            q_atom = local_block * n_queries_i64 + u_i64
            q_valid = q_atom < atoms_i64
            raw_q = tl.load(atom_map_ptr + q_atom, mask=q_valid, other=0)
            qt = tl.where(q_valid, _bounded_token(raw_q, tokens_i64), tl.full((), 0, tl.int64))
            if NESTED and TRANSPOSE_PAIR:
                cell = pair_cell_base + kt * tokens_i64 + qt
            else:
                cell = pair_cell_base + qt * tokens_i64 + kt
            out_pos = (global_block * n_queries_i64 + u_i64) * n_keys_i64 + k_offs.to(tl.int64)
            tl.store(pair_idx_ptr + out_pos, cell, mask=k_in_win)


@triton.jit(do_not_specialize=("program_start",))
def window_csr_backward(
    upstream_ptr,
    perm_ptr,
    starts_ptr,
    grad_pair_ptr,
    pair_positions,
    channels,
    n_blocks,
    n_queries,
    n_keys,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
    DOUBLE: tl.constexpr = False,
    UPSTREAM_PREFIX: tl.constexpr = (),
    UPSTREAM_PREFIX_STRIDES: tl.constexpr = (),
    UPSTREAM_STRIDES: tl.constexpr = None,
    UPSTREAM_NEGATIVE: tl.constexpr = False,
    program_start=None,
) -> None:
    cell = paged_program_id(program_start)
    if cell >= pair_positions:
        return
    channel_tile = feature_tile_id()
    c_offs = channel_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    if channel_tile * BLOCK_C >= channels:
        return
    c_mask = c_offs < channels

    channels_i64 = tl.cast(channels, tl.int64)
    start = tl.load(starts_ptr + cell).to(tl.int64)
    end = tl.load(starts_ptr + cell + 1).to(tl.int64)
    out_dtype: tl.constexpr = grad_pair_ptr.dtype.element_ty
    work_dtype: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    acc = tl.zeros((BLOCK_C,), dtype=work_dtype)

    if start < end:
        n_blocks_i64 = tl.cast(n_blocks, tl.int64)
        n_queries_i64 = tl.cast(n_queries, tl.int64)
        n_keys_i64 = tl.cast(n_keys, tl.int64)
        p_lane = tl.arange(0, BLOCK_P)
        for pos in range(start, end, BLOCK_P):
            p_offs = pos + p_lane.to(tl.int64)
            p_mask = p_offs < end
            point = tl.load(perm_ptr + p_offs, mask=p_mask, other=0).to(tl.int64)
            pc_mask = p_mask[:, None] & c_mask[None, :]
            if UPSTREAM_STRIDES is None:
                upstream_offsets = point[:, None] * channels_i64 + c_offs.to(tl.int64)[None, :]
            else:
                v = point % n_keys_i64
                u = (point // n_keys_i64) % n_queries_i64
                global_blk = point // (n_queries_i64 * n_keys_i64)
                local_blk = global_blk % n_blocks_i64
                b = global_blk // n_blocks_i64
                upstream_offsets = (
                    row_offset(b, UPSTREAM_PREFIX, UPSTREAM_PREFIX_STRIDES)[:, None]
                    + local_blk[:, None] * UPSTREAM_STRIDES[0]
                    + u[:, None] * UPSTREAM_STRIDES[1]
                    + v[:, None] * UPSTREAM_STRIDES[2]
                    + c_offs.to(tl.int64)[None, :] * UPSTREAM_STRIDES[3]
                )
            vals = tl.load(upstream_ptr + upstream_offsets, mask=pc_mask, other=0)
            if UPSTREAM_NEGATIVE:
                vals = tl.where(pc_mask, negate_float_bits(vals), 0)
            acc += tl.sum(vals.to(work_dtype), axis=0)

    tl.store(
        grad_pair_ptr + cell * channels_i64 + c_offs.to(tl.int64),
        acc.to(out_dtype),
        mask=c_mask,
    )
