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

from oops.core.triton import divide_rn, feature_tile_id, negate_float_bits, paged_program_id


@triton.jit
def _coord_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    remaining = tl.cast(index, tl.int64)
    offset = remaining * 0
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (remaining % SHAPE[axis]) * STRIDES[axis]
        remaining //= SHAPE[axis]
    return offset


@triton.jit
def _nested_point_offset(point, RECT_POINTS: tl.constexpr, BATCH_STRIDE: tl.constexpr, POINT_STRIDE: tl.constexpr):
    if RECT_POINTS > 0:
        return (point // RECT_POINTS) * BATCH_STRIDE + (point % RECT_POINTS) * POINT_STRIDE
    else:
        return point * POINT_STRIDE


@triton.jit
def _load_maybe_neg(ptr, mask, NEGATIVE: tl.constexpr):
    value = tl.load(ptr, mask, 0)
    if NEGATIVE:
        if value.dtype.is_floating():
            value = negate_float_bits(value)
        else:
            value = (-value).to(value.dtype)
    return value


@triton.jit
def _storage_cast(value, destination: tl.constexpr):
    if value.dtype == tl.float64 and (destination == tl.float16 or destination == tl.bfloat16):
        return value.to(tl.float32).to(destination)
    else:
        return value.to(destination)


@triton.jit
def _nested_clamp_token(
    atom_idx, local_tok, active, atom_offsets_ptr, token_offsets_ptr, batch_samples, STEPS: tl.constexpr
):
    low = tl.full(atom_idx.shape, 0, tl.int64)
    high = tl.full(atom_idx.shape, batch_samples, tl.int64)
    for _ in tl.static_range(STEPS):
        in_range = active & (low < high)
        mid = low + (high - low) // 2
        boundary = tl.load(atom_offsets_ptr + mid + 1, in_range, 0).to(tl.int64)
        above = in_range & (atom_idx >= boundary)
        low = tl.where(above, mid + 1, low)
        high = tl.where(in_range & ~above, mid, high)
    start = tl.load(token_offsets_ptr + low, active, 0).to(tl.int64)
    end = tl.load(token_offsets_ptr + low + 1, active, 0).to(tl.int64)
    return start + tl.minimum(tl.maximum(local_tok, 0), end - start - 1)


@triton.jit(do_not_specialize=("total_atom_rows", "atoms", "tokens", "channels", "batch_samples", "program_start"))
def token_to_atom_gather(
    token_ptr,
    mapping_ptr,
    atom_offsets_ptr,
    token_offsets_ptr,
    out_ptr,
    total_atom_rows,
    atoms,
    tokens,
    channels,
    batch_samples,
    BLOCK_A: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NESTED: tl.constexpr = False,
    REGULAR_WIDTH: tl.constexpr = 0,
    SAMPLES: tl.constexpr = 1,
    STEPS: tl.constexpr = 1,
    MAP_BATCH_REPEAT: tl.constexpr = 1,
    MAP_PREFIX: tl.constexpr = (),
    MAP_PREFIX_STRIDES: tl.constexpr = (),
    MAP_RECT_POINTS: tl.constexpr = 0,
    MAP_BATCH_STRIDE: tl.constexpr = 0,
    MAP_ATOM_STRIDE: tl.constexpr = 1,
    TOK_PREFIX: tl.constexpr = (),
    TOK_PREFIX_STRIDES: tl.constexpr = (),
    TOK_RECT_POINTS: tl.constexpr = 0,
    TOK_BATCH_STRIDE: tl.constexpr = 0,
    TOK_ROW_STRIDE: tl.constexpr = 1,
    TOK_SAMPLE_STRIDE: tl.constexpr = 0,
    TOK_COL_STRIDE: tl.constexpr = 1,
    NEG_TOKEN: tl.constexpr = False,
    NEG_MAP: tl.constexpr = False,
    program_start=None,
) -> None:
    row_tile = paged_program_id(program_start)
    c_tile = feature_tile_id()
    channels_i64 = tl.cast(channels, tl.int64)
    if c_tile * BLOCK_C >= channels_i64:
        return
    row = row_tile * BLOCK_A + tl.arange(0, BLOCK_A).to(tl.int64)
    row_mask = row < total_atom_rows
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < channels_i64

    if NESTED:
        atom_idx = row // SAMPLES
        sample_idx = row % SAMPLES
        map_addr = _nested_point_offset(atom_idx, MAP_RECT_POINTS, MAP_BATCH_STRIDE, MAP_ATOM_STRIDE)
        local_tok = _load_maybe_neg(mapping_ptr + map_addr, row_mask, NEG_MAP).to(tl.int64)
        tok = _nested_clamp_token(
            atom_idx,
            local_tok,
            row_mask,
            atom_offsets_ptr,
            token_offsets_ptr,
            tl.cast(batch_samples, tl.int64),
            STEPS,
        )
        tok_base = (
            _nested_point_offset(tok, TOK_RECT_POINTS, TOK_BATCH_STRIDE, TOK_ROW_STRIDE)
            + sample_idx * TOK_SAMPLE_STRIDE
        )
    else:
        atoms_i64 = tl.cast(atoms, tl.int64)
        tokens_i64 = tl.cast(tokens, tl.int64)
        batch = row // atoms_i64
        atom_idx = row % atoms_i64
        if REGULAR_WIDTH > 0:
            tok = atom_idx // REGULAR_WIDTH
        else:
            map_batch = batch // MAP_BATCH_REPEAT
            map_addr = _coord_offset(map_batch, MAP_PREFIX, MAP_PREFIX_STRIDES) + atom_idx * MAP_ATOM_STRIDE
            raw_tok = _load_maybe_neg(mapping_ptr + map_addr, row_mask, NEG_MAP).to(tl.int64)
            tok = tl.minimum(tl.maximum(raw_tok, 0), tokens_i64 - 1)
        tok_base = _coord_offset(batch, TOK_PREFIX, TOK_PREFIX_STRIDES) + tok * TOK_ROW_STRIDE

    active = row_mask[:, None] & c_mask[None, :]
    vals = _load_maybe_neg(token_ptr + tok_base[:, None] + c_offs[None, :] * TOK_COL_STRIDE, active, NEG_TOKEN)
    tl.store(out_ptr + row[:, None] * channels_i64 + c_offs[None, :], vals, active)


@triton.jit(do_not_specialize=("segment_rows", "atoms", "tokens", "channels", "program_start"))
def atom_to_token_forward(
    atom_ptr,
    mask_ptr,
    token_offsets_ptr,
    permutation_ptr,
    out_ptr,
    counts_ptr,
    numerators_ptr,
    segment_rows,
    atoms,
    tokens,
    channels,
    BLOCK_A: tl.constexpr,
    BLOCK_C: tl.constexpr,
    DOUBLE: tl.constexpr = False,
    NESTED: tl.constexpr = False,
    REGULAR_WIDTH: tl.constexpr = 0,
    HAS_PERMUTATION: tl.constexpr = False,
    HAS_MASK: tl.constexpr = False,
    MASK_IS_INT: tl.constexpr = False,
    MASK_IS_UINT64: tl.constexpr = False,
    NORMALIZE: tl.constexpr = False,
    DENOMINATOR_OFFSET: tl.constexpr = 0.0,
    SAVE_COUNT: tl.constexpr = False,
    SAVE_NUMERATOR: tl.constexpr = False,
    SAMPLES: tl.constexpr = 1,
    MASK_SAMPLES: tl.constexpr = 1,
    MAP_BATCH_REPEAT: tl.constexpr = 1,
    OFFSETS_STRIDE: tl.constexpr = 1,
    ATOM_PREFIX: tl.constexpr = (),
    ATOM_PREFIX_STRIDES: tl.constexpr = (),
    ATOM_RECT_POINTS: tl.constexpr = 0,
    ATOM_BATCH_STRIDE: tl.constexpr = 0,
    ATOM_ROW_STRIDE: tl.constexpr = 1,
    ATOM_SAMPLE_STRIDE: tl.constexpr = 0,
    ATOM_COL_STRIDE: tl.constexpr = 1,
    MASK_PREFIX: tl.constexpr = (),
    MASK_PREFIX_STRIDES: tl.constexpr = (),
    MASK_RECT_POINTS: tl.constexpr = 0,
    MASK_BATCH_STRIDE: tl.constexpr = 0,
    MASK_ATOM_STRIDE: tl.constexpr = 1,
    MASK_SAMPLE_STRIDE: tl.constexpr = 0,
    NEG_ATOM: tl.constexpr = False,
    NEG_MASK: tl.constexpr = False,
    program_start=None,
) -> None:
    segment = paged_program_id(program_start)
    if segment >= segment_rows:
        return
    c_tile = feature_tile_id()
    channels_i64 = tl.cast(channels, tl.int64)
    if c_tile * BLOCK_C >= channels_i64:
        return
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < channels_i64

    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    count_dtype: tl.constexpr = tl.uint64 if MASK_IS_UINT64 else (tl.int64 if MASK_IS_INT else work)
    need_count: tl.constexpr = NORMALIZE or SAVE_COUNT

    if NESTED:
        tok = segment // SAMPLES
        sample_idx = segment % SAMPLES
        start = tl.load(token_offsets_ptr + tok).to(tl.int64)
        end = tl.load(token_offsets_ptr + tok + 1).to(tl.int64)
        length = end - start
        perm_base = tl.full((), 0, tl.int64)
        atom_batch_off = tl.full((), 0, tl.int64)
        mask_batch_off = tl.full((), 0, tl.int64)
    else:
        tokens_i64 = tl.cast(tokens, tl.int64)
        atoms_i64 = tl.cast(atoms, tl.int64)
        batch = segment // tokens_i64
        tok = segment % tokens_i64
        sample_idx = tl.full((), 0, tl.int64)
        atom_batch_off = _coord_offset(batch, ATOM_PREFIX, ATOM_PREFIX_STRIDES)
        if HAS_MASK:
            mask_batch_off = _coord_offset(batch, MASK_PREFIX, MASK_PREFIX_STRIDES)
        else:
            mask_batch_off = tl.full((), 0, tl.int64)
        if REGULAR_WIDTH > 0:
            start = tok * REGULAR_WIDTH
            length = tl.cast(REGULAR_WIDTH, tl.int64)
            perm_base = tl.full((), 0, tl.int64)
        else:
            map_batch = batch // MAP_BATCH_REPEAT
            off_idx = (map_batch * (tokens_i64 + 1) + tok) * OFFSETS_STRIDE
            start = tl.load(token_offsets_ptr + off_idx).to(tl.int64)
            end = tl.load(token_offsets_ptr + off_idx + OFFSETS_STRIDE).to(tl.int64)
            length = end - start
            perm_base = map_batch * atoms_i64

    numerator = tl.zeros((BLOCK_C,), dtype=work)
    count = tl.full((), 0, count_dtype)

    for first in range(0, length, BLOCK_A):
        pos = first + tl.arange(0, BLOCK_A).to(tl.int64)
        a_active = pos < length
        if HAS_PERMUTATION:
            src = tl.load(permutation_ptr + perm_base + start + pos, a_active, 0).to(tl.int64)
        else:
            src = start + pos

        if NESTED:
            atom_row_off = (
                _nested_point_offset(src, ATOM_RECT_POINTS, ATOM_BATCH_STRIDE, ATOM_ROW_STRIDE)
                + sample_idx * ATOM_SAMPLE_STRIDE
            )
            if HAS_MASK:
                mask_off = (
                    _nested_point_offset(src, MASK_RECT_POINTS, MASK_BATCH_STRIDE, MASK_ATOM_STRIDE)
                    + (sample_idx % MASK_SAMPLES) * MASK_SAMPLE_STRIDE
                )
        else:
            atom_row_off = atom_batch_off + src * ATOM_ROW_STRIDE
            if HAS_MASK:
                mask_off = mask_batch_off + src * MASK_ATOM_STRIDE

        values = _load_maybe_neg(
            atom_ptr + atom_row_off[:, None] + c_offs[None, :] * ATOM_COL_STRIDE,
            a_active[:, None] & c_mask[None, :],
            NEG_ATOM,
        ).to(work)
        if HAS_MASK:
            raw_w = _load_maybe_neg(mask_ptr + mask_off, a_active, NEG_MASK)
            w = raw_w.to(work)
            weighted = tl.where(raw_w[:, None] != 0, values * w[:, None], 0.0)
            numerator += tl.sum(weighted, 0, dtype=work)
            if need_count:
                if MASK_IS_INT or MASK_IS_UINT64:
                    count += tl.sum(raw_w.to(count_dtype), 0, dtype=count_dtype)
                else:
                    count += tl.sum(w, 0, dtype=work)
        else:
            numerator += tl.sum(values, 0, dtype=work)

    if HAS_MASK:
        count_work = count.to(work)
    else:
        count_work = length.to(work)

    if SAVE_NUMERATOR:
        tl.store(numerators_ptr + segment * channels_i64 + c_offs, numerator, c_mask)
    if SAVE_COUNT:
        tl.store(counts_ptr + segment, count_work, mask=c_tile == 0)

    if NORMALIZE:
        denom = tl.where(count_work > 0, count_work + tl.full((), DENOMINATOR_OFFSET, work), 1.0)
        result = numerator / denom
    else:
        result = numerator
    tl.store(out_ptr + segment * channels_i64 + c_offs, _storage_cast(result, out_ptr.dtype.element_ty), c_mask)


@triton.jit
def _resolve_backward_rows(
    row,
    row_mask,
    sample_idx,
    atoms,
    tokens,
    batch_samples,
    mapping_ptr,
    atom_offsets_ptr,
    token_offsets_ptr,
    NESTED: tl.constexpr,
    REGULAR_WIDTH: tl.constexpr,
    SAMPLES: tl.constexpr,
    MASK_SAMPLES: tl.constexpr,
    STEPS: tl.constexpr,
    MAP_BATCH_REPEAT: tl.constexpr,
    MAP_PREFIX: tl.constexpr,
    MAP_PREFIX_STRIDES: tl.constexpr,
    MAP_RECT_POINTS: tl.constexpr,
    MAP_BATCH_STRIDE: tl.constexpr,
    MAP_ATOM_STRIDE: tl.constexpr,
    ATOM_PREFIX: tl.constexpr,
    ATOM_PREFIX_STRIDES: tl.constexpr,
    ATOM_RECT_POINTS: tl.constexpr,
    ATOM_BATCH_STRIDE: tl.constexpr,
    ATOM_ROW_STRIDE: tl.constexpr,
    ATOM_SAMPLE_STRIDE: tl.constexpr,
    MASK_PREFIX: tl.constexpr,
    MASK_PREFIX_STRIDES: tl.constexpr,
    MASK_RECT_POINTS: tl.constexpr,
    MASK_BATCH_STRIDE: tl.constexpr,
    MASK_ATOM_STRIDE: tl.constexpr,
    MASK_SAMPLE_STRIDE: tl.constexpr,
    UP_PREFIX: tl.constexpr,
    UP_PREFIX_STRIDES: tl.constexpr,
    UP_ROW_STRIDE: tl.constexpr,
    UP_SAMPLE_STRIDE: tl.constexpr,
    NEG_MAP: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    if NESTED:
        atom_idx = row
        map_addr = _nested_point_offset(atom_idx, MAP_RECT_POINTS, MAP_BATCH_STRIDE, MAP_ATOM_STRIDE)
        local_tok = _load_maybe_neg(mapping_ptr + map_addr, row_mask, NEG_MAP).to(tl.int64)
        tok = _nested_clamp_token(
            atom_idx,
            local_tok,
            row_mask,
            atom_offsets_ptr,
            token_offsets_ptr,
            tl.cast(batch_samples, tl.int64),
            STEPS,
        )
        token_segment = tok * SAMPLES + sample_idx
        grad_atom_row = atom_idx * SAMPLES + sample_idx
        atom_row_off = (
            _nested_point_offset(atom_idx, ATOM_RECT_POINTS, ATOM_BATCH_STRIDE, ATOM_ROW_STRIDE)
            + sample_idx * ATOM_SAMPLE_STRIDE
        )
        if HAS_MASK:
            mask_off = (
                _nested_point_offset(atom_idx, MASK_RECT_POINTS, MASK_BATCH_STRIDE, MASK_ATOM_STRIDE)
                + (sample_idx % MASK_SAMPLES) * MASK_SAMPLE_STRIDE
            )
        else:
            mask_off = tl.full(row.shape, 0, tl.int64)
        up_row_off = tok * UP_ROW_STRIDE + sample_idx * UP_SAMPLE_STRIDE
    else:
        atoms_i64 = tl.cast(atoms, tl.int64)
        tokens_i64 = tl.cast(tokens, tl.int64)
        batch = row // atoms_i64
        atom_idx = row % atoms_i64
        if REGULAR_WIDTH > 0:
            tok = atom_idx // REGULAR_WIDTH
        else:
            map_batch = batch // MAP_BATCH_REPEAT
            map_addr = _coord_offset(map_batch, MAP_PREFIX, MAP_PREFIX_STRIDES) + atom_idx * MAP_ATOM_STRIDE
            raw_tok = _load_maybe_neg(mapping_ptr + map_addr, row_mask, NEG_MAP).to(tl.int64)
            tok = tl.minimum(tl.maximum(raw_tok, 0), tokens_i64 - 1)
        token_segment = batch * tokens_i64 + tok
        grad_atom_row = row
        atom_row_off = _coord_offset(batch, ATOM_PREFIX, ATOM_PREFIX_STRIDES) + atom_idx * ATOM_ROW_STRIDE
        if HAS_MASK:
            mask_off = _coord_offset(batch, MASK_PREFIX, MASK_PREFIX_STRIDES) + atom_idx * MASK_ATOM_STRIDE
        else:
            mask_off = tl.full(row.shape, 0, tl.int64)
        up_row_off = _coord_offset(batch, UP_PREFIX, UP_PREFIX_STRIDES) + tok * UP_ROW_STRIDE
    return token_segment, grad_atom_row, atom_row_off, mask_off, up_row_off


@triton.jit(do_not_specialize=("total_rows", "atoms", "tokens", "channels", "batch_samples", "program_start"))
def atom_to_token_backward(
    upstream_ptr,
    atom_ptr,
    mask_ptr,
    mapping_ptr,
    atom_offsets_ptr,
    token_offsets_ptr,
    counts_ptr,
    numerators_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    total_rows,
    atoms,
    tokens,
    channels,
    batch_samples,
    BLOCK_A: tl.constexpr,
    BLOCK_C: tl.constexpr,
    DOUBLE: tl.constexpr = False,
    NESTED: tl.constexpr = False,
    REGULAR_WIDTH: tl.constexpr = 0,
    HAS_MASK: tl.constexpr = False,
    NORMALIZE: tl.constexpr = False,
    DENOMINATOR_OFFSET: tl.constexpr = 0.0,
    NEED_ATOM: tl.constexpr = True,
    NEED_MASK: tl.constexpr = False,
    SAMPLES: tl.constexpr = 1,
    MASK_SAMPLES: tl.constexpr = 1,
    STEPS: tl.constexpr = 1,
    MAP_BATCH_REPEAT: tl.constexpr = 1,
    MAP_PREFIX: tl.constexpr = (),
    MAP_PREFIX_STRIDES: tl.constexpr = (),
    MAP_RECT_POINTS: tl.constexpr = 0,
    MAP_BATCH_STRIDE: tl.constexpr = 0,
    MAP_ATOM_STRIDE: tl.constexpr = 1,
    ATOM_PREFIX: tl.constexpr = (),
    ATOM_PREFIX_STRIDES: tl.constexpr = (),
    ATOM_RECT_POINTS: tl.constexpr = 0,
    ATOM_BATCH_STRIDE: tl.constexpr = 0,
    ATOM_ROW_STRIDE: tl.constexpr = 1,
    ATOM_SAMPLE_STRIDE: tl.constexpr = 0,
    ATOM_COL_STRIDE: tl.constexpr = 1,
    MASK_PREFIX: tl.constexpr = (),
    MASK_PREFIX_STRIDES: tl.constexpr = (),
    MASK_RECT_POINTS: tl.constexpr = 0,
    MASK_BATCH_STRIDE: tl.constexpr = 0,
    MASK_ATOM_STRIDE: tl.constexpr = 1,
    MASK_SAMPLE_STRIDE: tl.constexpr = 0,
    UP_PREFIX: tl.constexpr = (),
    UP_PREFIX_STRIDES: tl.constexpr = (),
    UP_ROW_STRIDE: tl.constexpr = 1,
    UP_SAMPLE_STRIDE: tl.constexpr = 0,
    UP_COL_STRIDE: tl.constexpr = 1,
    NEG_UPSTREAM: tl.constexpr = False,
    NEG_ATOM: tl.constexpr = False,
    NEG_MASK: tl.constexpr = False,
    NEG_MAP: tl.constexpr = False,
    program_start=None,
) -> None:
    row_tile = paged_program_id(program_start)
    channels_i64 = tl.cast(channels, tl.int64)
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32

    if not NEED_MASK:
        c_tile = feature_tile_id()
        if c_tile * BLOCK_C >= channels_i64:
            return
        row = row_tile * BLOCK_A + tl.arange(0, BLOCK_A).to(tl.int64)
        row_mask = row < total_rows
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < channels_i64
        if NESTED:
            base_row = row // SAMPLES
            sample_idx = row % SAMPLES
        else:
            base_row = row
            sample_idx = tl.full(row.shape, 0, tl.int64)

        token_segment, grad_atom_row, _, mask_off, up_row_off = _resolve_backward_rows(
            base_row,
            row_mask,
            sample_idx,
            atoms,
            tokens,
            batch_samples,
            mapping_ptr,
            atom_offsets_ptr,
            token_offsets_ptr,
            NESTED,
            REGULAR_WIDTH,
            SAMPLES,
            MASK_SAMPLES,
            STEPS,
            MAP_BATCH_REPEAT,
            MAP_PREFIX,
            MAP_PREFIX_STRIDES,
            MAP_RECT_POINTS,
            MAP_BATCH_STRIDE,
            MAP_ATOM_STRIDE,
            ATOM_PREFIX,
            ATOM_PREFIX_STRIDES,
            ATOM_RECT_POINTS,
            ATOM_BATCH_STRIDE,
            ATOM_ROW_STRIDE,
            ATOM_SAMPLE_STRIDE,
            MASK_PREFIX,
            MASK_PREFIX_STRIDES,
            MASK_RECT_POINTS,
            MASK_BATCH_STRIDE,
            MASK_ATOM_STRIDE,
            MASK_SAMPLE_STRIDE,
            UP_PREFIX,
            UP_PREFIX_STRIDES,
            UP_ROW_STRIDE,
            UP_SAMPLE_STRIDE,
            NEG_MAP,
            HAS_MASK,
        )
        active = row_mask[:, None] & c_mask[None, :]
        up = _load_maybe_neg(
            upstream_ptr + up_row_off[:, None] + c_offs[None, :] * UP_COL_STRIDE, active, NEG_UPSTREAM
        ).to(work)
        if NORMALIZE:
            cnt = tl.load(counts_ptr + token_segment, row_mask, 0).to(work)
            denom = tl.where(cnt > 0, cnt + tl.full((), DENOMINATOR_OFFSET, work), 1.0)
        if HAS_MASK:
            raw_w = _load_maybe_neg(mask_ptr + mask_off, row_mask, NEG_MASK)
            w = raw_w.to(work)
            scale = (w / denom) if NORMALIZE else w
            ga = tl.where(raw_w[:, None] != 0, up * scale[:, None], 0.0)
        elif NORMALIZE:
            ga = up / denom[:, None]
        else:
            ga = up
        tl.store(
            grad_atom_ptr + grad_atom_row[:, None] * channels_i64 + c_offs[None, :],
            _storage_cast(ga, grad_atom_ptr.dtype.element_ty),
            active,
        )
    else:
        m_row = row_tile * BLOCK_A + tl.arange(0, BLOCK_A).to(tl.int64)
        m_active = m_row < total_rows
        if NESTED:
            base_row = m_row // MASK_SAMPLES
            group = m_row % MASK_SAMPLES
        else:
            base_row = m_row
            group = tl.full(m_row.shape, 0, tl.int64)

        dm_total = tl.zeros((BLOCK_A,), dtype=work)
        replicas: tl.constexpr = SAMPLES // MASK_SAMPLES
        for s_off in tl.static_range(replicas):
            sample_idx = group + s_off * MASK_SAMPLES
            token_segment, grad_atom_row, atom_row_off, mask_off, up_row_off = _resolve_backward_rows(
                base_row,
                m_active,
                sample_idx,
                atoms,
                tokens,
                batch_samples,
                mapping_ptr,
                atom_offsets_ptr,
                token_offsets_ptr,
                NESTED,
                REGULAR_WIDTH,
                SAMPLES,
                MASK_SAMPLES,
                STEPS,
                MAP_BATCH_REPEAT,
                MAP_PREFIX,
                MAP_PREFIX_STRIDES,
                MAP_RECT_POINTS,
                MAP_BATCH_STRIDE,
                MAP_ATOM_STRIDE,
                ATOM_PREFIX,
                ATOM_PREFIX_STRIDES,
                ATOM_RECT_POINTS,
                ATOM_BATCH_STRIDE,
                ATOM_ROW_STRIDE,
                ATOM_SAMPLE_STRIDE,
                MASK_PREFIX,
                MASK_PREFIX_STRIDES,
                MASK_RECT_POINTS,
                MASK_BATCH_STRIDE,
                MASK_ATOM_STRIDE,
                MASK_SAMPLE_STRIDE,
                UP_PREFIX,
                UP_PREFIX_STRIDES,
                UP_ROW_STRIDE,
                UP_SAMPLE_STRIDE,
                NEG_MAP,
                True,
            )
            if NORMALIZE:
                cnt = tl.load(counts_ptr + token_segment, m_active, 0).to(work)
                pos_cnt = cnt > 0
                denom = tl.where(pos_cnt, cnt + tl.full((), DENOMINATOR_OFFSET, work), 1.0)
                corr = tl.zeros((BLOCK_A,), dtype=work)
            if NEED_ATOM:
                raw_w = _load_maybe_neg(mask_ptr + mask_off, m_active, NEG_MASK)
                w = raw_w.to(work)

            atom_dot = tl.zeros((BLOCK_A,), dtype=work)
            for c_start in range(0, channels_i64, BLOCK_C):
                c_offs = c_start + tl.arange(0, BLOCK_C).to(tl.int64)
                c_mask = c_offs < channels_i64
                active = m_active[:, None] & c_mask[None, :]
                up = _load_maybe_neg(
                    upstream_ptr + up_row_off[:, None] + c_offs[None, :] * UP_COL_STRIDE,
                    active,
                    NEG_UPSTREAM,
                ).to(work)
                x = _load_maybe_neg(
                    atom_ptr + atom_row_off[:, None] + c_offs[None, :] * ATOM_COL_STRIDE,
                    active,
                    NEG_ATOM,
                ).to(work)
                signal = (up / denom[:, None]) if NORMALIZE else up
                atom_dot += tl.sum(x * signal, axis=1)
                if NORMALIZE:
                    num = tl.load(
                        numerators_ptr + token_segment[:, None] * channels_i64 + c_offs[None, :], active, 0
                    ).to(work)
                    corr += tl.sum(-signal * (num / denom[:, None]), axis=1)
                if NEED_ATOM:
                    ga = tl.where(raw_w[:, None] != 0, signal * w[:, None], 0.0)
                    tl.store(
                        grad_atom_ptr + grad_atom_row[:, None] * channels_i64 + c_offs[None, :],
                        _storage_cast(ga, grad_atom_ptr.dtype.element_ty),
                        active,
                    )
            if NORMALIZE:
                dm_total += atom_dot + tl.where(pos_cnt, corr, 0.0)
            else:
                dm_total += atom_dot

        tl.store(grad_mask_ptr + m_row, _storage_cast(dm_total, grad_mask_ptr.dtype.element_ty), m_active)


@triton.jit(do_not_specialize=("owned_batches", "M", "N", "K", "program_start"))
def assignment_contract(
    a_ptr,
    b_ptr,
    scale_ptr,
    out_ptr,
    owned_batches,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
    DOUBLE: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    OWNED_PREFIX: tl.constexpr,
    REPEAT_PREFIX: tl.constexpr,
    REPEATS: tl.constexpr,
    A_BATCH_STRIDES: tl.constexpr,
    A_STRIDE_M: tl.constexpr,
    A_STRIDE_K: tl.constexpr,
    B_BATCH_STRIDES: tl.constexpr,
    B_STRIDE_K: tl.constexpr,
    B_STRIDE_N: tl.constexpr,
    SCALE_MODE: tl.constexpr = 0,
    S_BATCH_STRIDES: tl.constexpr = (),
    S_STRIDE: tl.constexpr = 0,
    NEG_A: tl.constexpr = False,
    NEG_B: tl.constexpr = False,
    NEG_S: tl.constexpr = False,
    program_start=None,
) -> None:
    pid0 = paged_program_id(program_start)
    n_tile = feature_tile_id()
    m_i64 = tl.cast(M, tl.int64)
    n_i64 = tl.cast(N, tl.int64)
    k_i64 = tl.cast(K, tl.int64)
    if n_tile * BLOCK_N >= n_i64:
        return
    m_tiles = tl.cdiv(m_i64, BLOCK_M)
    b_owned = pid0 // m_tiles
    if b_owned >= owned_batches:
        return
    m_tile = pid0 % m_tiles

    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = m_offs < m_i64
    n_mask = n_offs < n_i64

    a_owned_off = _coord_offset(b_owned, OWNED_PREFIX, A_BATCH_STRIDES)
    b_owned_off = _coord_offset(b_owned, OWNED_PREFIX, B_BATCH_STRIDES)
    if SCALE_MODE != 0:
        s_owned_off = _coord_offset(b_owned, OWNED_PREFIX, S_BATCH_STRIDES)

    acc_dtype: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)

    for rep in range(0, REPEATS):
        rep_i64 = tl.cast(rep, tl.int64)
        a_base = a_ptr + a_owned_off + _coord_offset(rep_i64, REPEAT_PREFIX, A_BATCH_STRIDES)
        b_base = b_ptr + b_owned_off + _coord_offset(rep_i64, REPEAT_PREFIX, B_BATCH_STRIDES)
        if SCALE_MODE != 0:
            s_base = scale_ptr + s_owned_off + _coord_offset(rep_i64, REPEAT_PREFIX, S_BATCH_STRIDES)
        if SCALE_MODE == 1:
            s_m = _load_maybe_neg(s_base + m_offs * S_STRIDE, m_mask, NEG_S).to(WORK_DTYPE)

        for k_start in range(0, k_i64, BLOCK_K):
            if DOUBLE:
                for kk in tl.static_range(BLOCK_K):
                    k_idx = k_start + kk
                    k_ok = k_idx < k_i64
                    a_col = _load_maybe_neg(
                        a_base + m_offs * A_STRIDE_M + k_idx * A_STRIDE_K,
                        m_mask & k_ok,
                        NEG_A,
                    ).to(WORK_DTYPE)
                    if SCALE_MODE == 1:
                        a_col = a_col * s_m
                    elif SCALE_MODE == 2:
                        s_val = _load_maybe_neg(s_base + k_idx * S_STRIDE, k_ok, NEG_S).to(WORK_DTYPE)
                        a_col = a_col * s_val
                    b_row = _load_maybe_neg(
                        b_base + k_idx * B_STRIDE_K + n_offs * B_STRIDE_N,
                        n_mask & k_ok,
                        NEG_B,
                    ).to(WORK_DTYPE)
                    acc += a_col[:, None] * b_row[None, :]
            else:
                k_offs = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
                k_mask = k_offs < k_i64
                a_tile = _load_maybe_neg(
                    a_base + m_offs[:, None] * A_STRIDE_M + k_offs[None, :] * A_STRIDE_K,
                    m_mask[:, None] & k_mask[None, :],
                    NEG_A,
                ).to(WORK_DTYPE)
                if SCALE_MODE == 1:
                    a_tile = a_tile * s_m[:, None]
                elif SCALE_MODE == 2:
                    s_k = _load_maybe_neg(s_base + k_offs * S_STRIDE, k_mask, NEG_S).to(WORK_DTYPE)
                    a_tile = a_tile * s_k[None, :]

                b_tile = _load_maybe_neg(
                    b_base + k_offs[:, None] * B_STRIDE_K + n_offs[None, :] * B_STRIDE_N,
                    k_mask[:, None] & n_mask[None, :],
                    NEG_B,
                ).to(WORK_DTYPE)
                if WORK_DTYPE == tl.float32:
                    acc = tl.dot(a_tile, b_tile, acc, input_precision=INPUT_PRECISION)
                else:
                    acc = tl.dot(a_tile, b_tile, acc)

    out_offsets = (b_owned * m_i64 + m_offs[:, None]) * n_i64 + n_offs[None, :]
    tl.store(
        out_ptr + out_offsets,
        _storage_cast(acc, out_ptr.dtype.element_ty),
        m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=("cells", "atoms", "channels", "program_start"))
def assignment_pack_features(
    atom_ptr,
    mask_ptr,
    features_ptr,
    cells,
    atoms,
    channels,
    PREFIX: tl.constexpr,
    ATOM_BATCH_STRIDES: tl.constexpr,
    ATOM_ROW_STRIDE: tl.constexpr,
    ATOM_COL_STRIDE: tl.constexpr,
    MASK_BATCH_STRIDES: tl.constexpr,
    MASK_ATOM_STRIDE: tl.constexpr,
    NEG_ATOM: tl.constexpr = False,
    NEG_MASK: tl.constexpr = False,
    BLOCK: tl.constexpr = 256,
    program_start=None,
) -> None:
    lane = paged_program_id(program_start) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = lane < cells
    channels_i64 = tl.cast(channels, tl.int64)
    atoms_i64 = tl.cast(atoms, tl.int64)
    width = channels_i64 + 1
    row = lane // width
    col = lane % width
    batch = row // atoms_i64
    atom_idx = row % atoms_i64

    work: tl.constexpr = features_ptr.dtype.element_ty
    in_feature = live & (col < channels_i64)
    atom_addr = _coord_offset(batch, PREFIX, ATOM_BATCH_STRIDES) + atom_idx * ATOM_ROW_STRIDE + col * ATOM_COL_STRIDE
    mask_addr = _coord_offset(batch, PREFIX, MASK_BATCH_STRIDES) + atom_idx * MASK_ATOM_STRIDE

    raw_val = _load_maybe_neg(atom_ptr + atom_addr, in_feature, NEG_ATOM).to(work)
    value = tl.where(col < channels_i64, raw_val, tl.full(lane.shape, 1.0, work))
    weight = _load_maybe_neg(mask_ptr + mask_addr, live, NEG_MASK).to(work)
    tl.store(features_ptr + lane, value * weight, live)


@triton.jit(do_not_specialize=("cells", "channels", "program_start"))
def assignment_finish_mean(
    totals_ptr,
    offset_ptr,
    out_ptr,
    cells,
    channels,
    BLOCK: tl.constexpr = 256,
    program_start=None,
) -> None:
    lane = paged_program_id(program_start) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = lane < cells
    channels_i64 = tl.cast(channels, tl.int64)
    row = lane // channels_i64
    col = lane % channels_i64
    base = totals_ptr + row * (channels_i64 + 1)
    work: tl.constexpr = totals_ptr.dtype.element_ty
    epsilon = tl.load(offset_ptr).to(work)
    count = tl.load(base + channels_i64, live, 0.0)
    numerator = tl.load(base + col, live, 0.0)
    mean = divide_rn(numerator, tl.where(count > 0, count + epsilon, 1.0))
    tl.store(out_ptr + lane, _storage_cast(mean, out_ptr.dtype.element_ty), live)


@triton.jit(do_not_specialize=("rows", "tokens", "channels", "program_start"))
def assignment_vjp_signal(
    totals_ptr,
    upstream_ptr,
    offset_ptr,
    signal_ptr,
    rows,
    tokens,
    channels,
    PREFIX: tl.constexpr,
    UP_BATCH_STRIDES: tl.constexpr,
    UP_ROW_STRIDE: tl.constexpr,
    UP_COL_STRIDE: tl.constexpr,
    NEG_UPSTREAM: tl.constexpr = False,
    BLOCK: tl.constexpr = 256,
    program_start=None,
) -> None:
    row = paged_program_id(program_start)
    if row >= rows:
        return
    tokens_i64 = tl.cast(tokens, tl.int64)
    channels_i64 = tl.cast(channels, tl.int64)
    work: tl.constexpr = totals_ptr.dtype.element_ty
    total_base = totals_ptr + row * (channels_i64 + 1)
    up_base = (
        upstream_ptr + _coord_offset(row // tokens_i64, PREFIX, UP_BATCH_STRIDES) + (row % tokens_i64) * UP_ROW_STRIDE
    )
    out_base = signal_ptr + row * (channels_i64 + 1)

    count = tl.load(total_base + channels_i64)
    positive = count > 0.0
    epsilon = tl.load(offset_ptr).to(work)
    divisor = tl.where(positive, count + epsilon, 1.0)
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    accumulated = tl.full((BLOCK,), 0.0, work)

    for begin in range(0, channels_i64, BLOCK):
        c = begin + lanes
        live = c < channels_i64
        seed = _load_maybe_neg(up_base + c * UP_COL_STRIDE, live, NEG_UPSTREAM).to(work)
        ratio_seed = divide_rn(seed, divisor)
        tl.store(out_base + c, ratio_seed, live)
        num = tl.load(total_base + c, live, 0.0)
        accumulated += tl.where(live, ratio_seed * divide_rn(num, divisor), 0.0)
    tl.store(out_base + channels_i64, tl.where(positive, -tl.sum(accumulated, 0), 0.0))


@triton.jit(do_not_specialize=("owned_elements", "atoms", "channels", "program_start"))
def assignment_vjp_finish_atom(
    packed_ptr,
    mask_ptr,
    dx_ptr,
    owned_elements,
    atoms,
    channels,
    EXTRA_COL: tl.constexpr,
    OWNED_PREFIX: tl.constexpr,
    REPEAT_PREFIX: tl.constexpr,
    REPEATS: tl.constexpr,
    PACKED_BATCH_STRIDES: tl.constexpr,
    MASK_BATCH_STRIDES: tl.constexpr,
    MASK_ATOM_STRIDE: tl.constexpr,
    NEG_MASK: tl.constexpr = False,
    BLOCK: tl.constexpr = 256,
    program_start=None,
) -> None:
    idx = paged_program_id(program_start) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = idx < owned_elements
    atoms_i64 = tl.cast(atoms, tl.int64)
    channels_i64 = tl.cast(channels, tl.int64)
    packed_width = channels_i64 + EXTRA_COL

    c = idx % channels_i64
    ba = idx // channels_i64
    a = ba % atoms_i64
    b_owned = ba // atoms_i64

    p_owned = _coord_offset(b_owned, OWNED_PREFIX, PACKED_BATCH_STRIDES)
    m_owned = _coord_offset(b_owned, OWNED_PREFIX, MASK_BATCH_STRIDES)
    work: tl.constexpr = packed_ptr.dtype.element_ty
    total = tl.zeros((BLOCK,), dtype=work)

    for rep in range(0, REPEATS):
        rep_i64 = tl.cast(rep, tl.int64)
        p_off = p_owned + _coord_offset(rep_i64, REPEAT_PREFIX, PACKED_BATCH_STRIDES) + a * packed_width + c
        m_off = m_owned + _coord_offset(rep_i64, REPEAT_PREFIX, MASK_BATCH_STRIDES) + a * MASK_ATOM_STRIDE
        q = tl.load(packed_ptr + p_off, live, 0.0)
        factor = _load_maybe_neg(mask_ptr + m_off, live, NEG_MASK).to(work)
        total += q * factor

    tl.store(dx_ptr + idx, _storage_cast(total, dx_ptr.dtype.element_ty), live)


@triton.jit(do_not_specialize=("owned_elements", "channels", "program_start"))
def assignment_vjp_finish_mask(
    packed_ptr,
    atom_ptr,
    dm_ptr,
    owned_elements,
    channels,
    EXTRA_COL: tl.constexpr,
    OWNED_SHAPE: tl.constexpr,
    REPEAT_SHAPE: tl.constexpr,
    REPEATS: tl.constexpr,
    PACKED_ROW_STRIDES: tl.constexpr,
    ATOM_ROW_STRIDES: tl.constexpr,
    ATOM_COL_STRIDE: tl.constexpr,
    NEG_ATOM: tl.constexpr = False,
    BLOCK_C: tl.constexpr = 64,
    program_start=None,
) -> None:
    slot = paged_program_id(program_start)
    if slot >= owned_elements:
        return
    channels_i64 = tl.cast(channels, tl.int64)
    work: tl.constexpr = packed_ptr.dtype.element_ty

    p_owned = _coord_offset(slot, OWNED_SHAPE, PACKED_ROW_STRIDES)
    x_owned = _coord_offset(slot, OWNED_SHAPE, ATOM_ROW_STRIDES)
    lanes = tl.arange(0, BLOCK_C).to(tl.int64)
    total = tl.full((), 0.0, work)

    for rep in range(0, REPEATS):
        rep_i64 = tl.cast(rep, tl.int64)
        p_row = packed_ptr + p_owned + _coord_offset(rep_i64, REPEAT_SHAPE, PACKED_ROW_STRIDES)
        x_row = atom_ptr + x_owned + _coord_offset(rep_i64, REPEAT_SHAPE, ATOM_ROW_STRIDES)
        dot_acc = tl.full((BLOCK_C,), 0.0, work)
        for begin in range(0, channels_i64, BLOCK_C):
            c = begin + lanes
            c_live = c < channels_i64
            q = tl.load(p_row + c, c_live, 0.0)
            x = _load_maybe_neg(x_row + c * ATOM_COL_STRIDE, c_live, NEG_ATOM).to(work)
            dot_acc += q * x
        row_sum = tl.sum(dot_acc, 0)
        if EXTRA_COL > 0:
            row_sum += tl.load(p_row + channels_i64)
        total += row_sum

    tl.store(dm_ptr + slot, _storage_cast(total, dm_ptr.dtype.element_ty))
