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

from oops.core.triton import negate_float_bits
from oops.sparse.csr.triton.fragments import relative_fragment_start, row_interval
from oops.sparse.csr.triton.indexing import row_for_edge


@triton.jit
def _load_operand(pointer, active, NEGATE: tl.constexpr, work: tl.constexpr):
    value = tl.load(pointer, mask=active, other=0.0)
    if NEGATE:
        value = tl.where(active, negate_float_bits(value), 0.0)
    return value.to(work)


@triton.jit(
    do_not_specialize=(
        "inferred_segments",
        "out_segments",
        "num_edges",
        "fragment_chunks",
        "search_steps",
        "feature_stride",
        "basis_stride",
        "weight_stride",
    ),
)
def _tensor_product_forward(
    features_ptr,
    basis_ptr,
    radial_ptr,
    row_offsets_ptr,
    scratch_ptr,
    counters_ptr,
    out_ptr,
    inferred_segments,
    out_segments,
    num_edges,
    fragment_chunks,
    search_steps,
    feature_stride,
    feature_channel_stride,
    feature_degree_stride,
    basis_stride,
    basis_input_stride,
    basis_basis_stride,
    basis_degree_stride,
    weight_stride,
    weight_output_stride,
    weight_reduction_stride,
    channels_in: tl.constexpr,
    dim_in: tl.constexpr,
    num_basis: tl.constexpr,
    channels_out: tl.constexpr,
    dim_out: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    SEGMENTED: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    FRAGMENT_EDGES: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    output_tiles: tl.constexpr = tl.cdiv(channels_out, BLOCK_OUT)
    degree_tiles: tl.constexpr = tl.cdiv(dim_out, BLOCK_DIM)
    tiles_per_row: tl.constexpr = output_tiles * degree_tiles
    total_k: tl.constexpr = channels_in * num_basis

    if SEGMENTED:
        slots = tl.cast(out_segments, tl.int64) + tl.cast(fragment_chunks - 1, tl.int64)
    else:
        slots = tl.cast(out_segments, tl.int64)

    k_offsets_base = tl.arange(0, BLOCK_K).to(tl.int64)

    for task in range(tl.program_id(0).to(tl.int64), slots * tiles_per_row, tl.num_programs(0)):
        slot = task // tiles_per_row
        tile_id = task % tiles_per_row
        out_block = tile_id // degree_tiles
        degree_block = tile_id % degree_tiles
        out_offsets = out_block * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
        dim_offsets = degree_block * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
        out_mask = out_offsets < channels_out
        dim_mask = dim_offsets < dim_out
        tile_mask = out_mask[:, None] & dim_mask[None, :]

        if SEGMENTED:
            if slot < out_segments:
                row = slot
                row_start, row_stop = row_interval(row_offsets_ptr, row, inferred_segments, num_edges, 1)
                active = tl.full((), True, tl.int1)
                split_row = (fragment_chunks > 1) & ((row_stop - row_start) >= 2 * FRAGMENT_EDGES)
                first_chunk = row_start // FRAGMENT_EDGES
                scratch_slot = 2 * first_chunk
                frag_start = row_start
            else:
                chunk = slot - out_segments + 1
                boundary = chunk * FRAGMENT_EDGES
                row, row_start, row_stop, covered = row_for_edge(
                    row_offsets_ptr,
                    boundary,
                    inferred_segments,
                    num_edges,
                    False,
                    1,
                    search_steps,
                    tl.int64,
                )
                frag_start = relative_fragment_start(row_start, chunk, FRAGMENT_EDGES)
                active = covered & (row_start < boundary) & ((row_stop - frag_start) >= FRAGMENT_EDGES)
                split_row = tl.full((), True, tl.int1)
                first_chunk = row_start // FRAGMENT_EDGES
                scratch_slot = 2 * chunk + 1
            frag_stop = tl.where(
                active,
                tl.where((row_stop - frag_start) < 2 * FRAGMENT_EDGES, row_stop, frag_start + FRAGMENT_EDGES),
                frag_start,
            )
        else:
            row = slot
            row_start = slot
            row_stop = slot + 1
            frag_start = slot
            frag_stop = slot + 1
            active = tl.full((), True, tl.int1)
            split_row = tl.full((), False, tl.int1)
            first_chunk = tl.full((), 0, tl.int64)
            scratch_slot = tl.full((), 0, tl.int64)

        acc = tl.zeros((BLOCK_OUT, BLOCK_DIM), dtype=work)
        edge = frag_start
        while edge < frag_stop:
            k_start = tl.full((), 0, tl.int64)
            while k_start < total_k:
                k_offsets = k_start + k_offsets_base
                k_mask = k_offsets < total_k
                in_channels = k_offsets // num_basis
                basis_offsets = k_offsets - in_channels * num_basis
                projected = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)

                in_degree = tl.full((), 0, tl.int64)
                while in_degree < dim_in:
                    feature = _load_operand(
                        features_ptr
                        + edge * feature_stride
                        + in_channels * feature_channel_stride
                        + in_degree * feature_degree_stride,
                        k_mask,
                        NEGATE_FEATURES,
                        work,
                    )
                    basis = _load_operand(
                        basis_ptr
                        + edge * basis_stride
                        + in_degree * basis_input_stride
                        + basis_offsets[:, None] * basis_basis_stride
                        + dim_offsets[None, :] * basis_degree_stride,
                        k_mask[:, None] & dim_mask[None, :],
                        NEGATE_BASIS,
                        work,
                    )
                    projected += feature[:, None] * basis
                    in_degree += 1

                radial = _load_operand(
                    radial_ptr
                    + edge * weight_stride
                    + out_offsets[:, None] * weight_output_stride
                    + k_offsets[None, :] * weight_reduction_stride,
                    out_mask[:, None] & k_mask[None, :],
                    NEGATE_WEIGHTS,
                    work,
                )
                if DOUBLE:
                    acc += tl.sum(radial[:, :, None] * projected[None, :, :], axis=1)
                else:
                    acc = tl.dot(
                        radial,
                        projected,
                        acc,
                        input_precision=INPUT_PRECISION,
                        out_dtype=tl.float32,
                    )
                k_start += BLOCK_K
            edge += 1

        if SEGMENTED:
            if active:
                if split_row:
                    tl.store(
                        scratch_ptr
                        + (scratch_slot * channels_out + out_offsets[:, None]) * dim_out
                        + dim_offsets[None, :],
                        acc,
                        mask=tile_mask,
                        cache_modifier=".cg",
                    )
                    tl.debug_barrier()
                    num_frags = (row_stop - row_start) // FRAGMENT_EDGES
                    counter_idx = first_chunk * tiles_per_row + tile_id
                    arrived = tl.atomic_add(counters_ptr + counter_idx, 1, sem="acq_rel", scope="gpu")
                    tl.debug_barrier()
                    if arrived == num_frags - 1:
                        total = tl.zeros((BLOCK_OUT, BLOCK_DIM), dtype=work)
                        frag_k = tl.full((), 0, tl.int64)
                        while frag_k < num_frags:
                            read_slot = tl.where(frag_k == 0, 2 * first_chunk, 2 * (first_chunk + frag_k) + 1)
                            part_val = tl.load(
                                scratch_ptr
                                + (read_slot * channels_out + out_offsets[:, None]) * dim_out
                                + dim_offsets[None, :],
                                mask=tile_mask,
                                other=0.0,
                                cache_modifier=".cg",
                            ).to(work)
                            total += part_val
                            frag_k += 1
                        tl.store(
                            out_ptr + (row * channels_out + out_offsets[:, None]) * dim_out + dim_offsets[None, :],
                            total,
                            mask=tile_mask,
                        )
                else:
                    tl.store(
                        out_ptr + (row * channels_out + out_offsets[:, None]) * dim_out + dim_offsets[None, :],
                        acc,
                        mask=tile_mask,
                    )
        else:
            tl.store(
                out_ptr + (row * channels_out + out_offsets[:, None]) * dim_out + dim_offsets[None, :],
                acc,
                mask=tile_mask,
            )
