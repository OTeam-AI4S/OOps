# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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


@triton.jit
def _feature_direction(tangent, edge, channels, axis, mask, SIGN: tl.constexpr):
    ptr, row_stride, channel_stride, degree_stride = tangent
    offsets = edge * row_stride + channels * channel_stride + axis * degree_stride
    return _load_operand(ptr + offsets, mask, SIGN < 0, tl.float32)


@triton.jit
def _basis_direction(tangent, edge, bases, degree, axis, mask, SIGN: tl.constexpr):
    ptr, row_stride, input_stride, basis_stride, degree_stride = tangent
    offsets = edge * row_stride + axis * input_stride + bases[:, None] * basis_stride + degree[None, :] * degree_stride
    return _load_operand(ptr + offsets, mask, SIGN < 0, tl.float32)


@triton.jit
def _weight_direction(tangent, edge, outputs, k, mask, SIGN: tl.constexpr):
    ptr, row_stride, output_stride, k_stride = tangent
    offsets = edge * row_stride + outputs[:, None] * output_stride + k[None, :] * k_stride
    return _load_operand(ptr + offsets, mask, SIGN < 0, tl.float32)


@triton.jit
def _project(
    features,
    basis,
    directions,
    edge,
    channels,
    bases,
    degrees,
    active_k,
    active_dim,
    dim_in: tl.constexpr,
    work: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    DIRECTION_SIGNS: tl.constexpr,
):
    # Keep the two directional terms separate through radial mixing.
    # Their unscaled sum may exceed the range of the work dtype.
    dx: tl.constexpr = DIRECTION_SIGNS[0]
    db: tl.constexpr = DIRECTION_SIGNS[1]
    primal: tl.constexpr = DIRECTION_SIGNS[2] != 0 or not (dx or db)
    feature_ptr, feature_stride, channel_stride, feature_axis_stride = features
    basis_ptr, basis_stride, basis_axis_stride, basis_index_stride, degree_stride = basis
    projected = tl.zeros((channels.shape[0], degrees.shape[0]), dtype=work)
    feature_term = tl.zeros((channels.shape[0], degrees.shape[0]), dtype=work)
    basis_term = tl.zeros((channels.shape[0], degrees.shape[0]), dtype=work)
    x_ptrs = feature_ptr + edge * feature_stride + channels * channel_stride
    b_ptrs = basis_ptr + edge * basis_stride + bases[:, None] * basis_index_stride + degrees[None, :] * degree_stride
    active_bd = active_k[:, None] & active_dim[None, :]
    axis = tl.full((), 0, tl.int64)
    while axis < dim_in:
        if primal or db:
            x = _load_operand(x_ptrs + axis * feature_axis_stride, active_k, NEGATE_FEATURES, work)
        if primal or dx:
            b = _load_operand(b_ptrs + axis * basis_axis_stride, active_bd, NEGATE_BASIS, work)
        if primal:
            projected += x[:, None] * b
        if dx:
            tx = _feature_direction(directions[0], edge, channels, axis, active_k, dx)
            feature_term += tx[:, None] * b
        if db:
            tb = _basis_direction(directions[1], edge, bases, degrees, axis, active_bd, db)
            basis_term += x[:, None] * tb
        axis += 1
    return projected, feature_term, basis_term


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
    directions,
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
    DIRECTION_SIGNS: tl.constexpr,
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
    project_direction: tl.constexpr = DIRECTION_SIGNS[0] != 0 or DIRECTION_SIGNS[1] != 0
    weight_direction: tl.constexpr = DIRECTION_SIGNS[2] != 0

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
                projected, feature_term, basis_term = _project(
                    (features_ptr, feature_stride, feature_channel_stride, feature_degree_stride),
                    (basis_ptr, basis_stride, basis_input_stride, basis_basis_stride, basis_degree_stride),
                    directions,
                    edge,
                    in_channels,
                    basis_offsets,
                    dim_offsets,
                    k_mask,
                    dim_mask,
                    dim_in,
                    work,
                    NEGATE_FEATURES,
                    NEGATE_BASIS,
                    DIRECTION_SIGNS,
                )
                active_w = out_mask[:, None] & k_mask[None, :]
                if not weight_direction or project_direction:
                    radial = _load_operand(
                        radial_ptr
                        + edge * weight_stride
                        + out_offsets[:, None] * weight_output_stride
                        + k_offsets[None, :] * weight_reduction_stride,
                        active_w,
                        NEGATE_WEIGHTS,
                        work,
                    )
                    if DOUBLE:
                        acc += tl.sum(radial[:, :, None] * projected[None, :, :], axis=1)
                    else:
                        if not project_direction:
                            acc = tl.dot(radial, projected, acc, input_precision=INPUT_PRECISION)
                        if DIRECTION_SIGNS[0]:
                            acc = tl.dot(radial, feature_term, acc, input_precision=INPUT_PRECISION)
                        if DIRECTION_SIGNS[1]:
                            acc = tl.dot(radial, basis_term, acc, input_precision=INPUT_PRECISION)
                if weight_direction:
                    dw = _weight_direction(directions[2], edge, out_offsets, k_offsets, active_w, DIRECTION_SIGNS[2])
                    acc = tl.dot(dw, projected, acc, input_precision=INPUT_PRECISION)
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
