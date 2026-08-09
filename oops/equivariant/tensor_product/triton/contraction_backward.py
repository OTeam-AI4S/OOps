# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from .contraction_forward import _basis_direction, _feature_direction, _load_operand, _project, _weight_direction


@triton.jit
def _shared_weight_adjoint(
    upstream,
    features,
    basis,
    gradients,
    directions,
    num_edges,
    groups,
    channels_in: tl.constexpr,
    dim_in: tl.constexpr,
    num_basis: tl.constexpr,
    channels_out: tl.constexpr,
    dim_out: tl.constexpr,
    DOUBLE: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    DIRECTION_SIGNS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    # Every program owns a disjoint (output, radial) tile and reduces a
    # fixed subset of examples. The temporary size depends on the tile grid.
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    total_k: tl.constexpr = channels_in * num_basis
    k_tiles: tl.constexpr = tl.cdiv(total_k, BLOCK_K)
    tiles: tl.constexpr = tl.cdiv(channels_out, BLOCK_OUT) * k_tiles
    dx: tl.constexpr = DIRECTION_SIGNS[0]
    dbasis: tl.constexpr = DIRECTION_SIGNS[1]
    ordinary: tl.constexpr = not (dx or dbasis)
    seed_ptr, row_stride, channel_stride, degree_stride = upstream
    group_count = tl.cast(groups, tl.int64)
    for task in range(tl.program_id(0).to(tl.int64), group_count * tiles, tl.num_programs(0)):
        group = task // tiles
        tile = task % tiles
        outputs = tile // k_tiles * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
        k = tile % k_tiles * BLOCK_K + tl.arange(0, BLOCK_K)
        channels = k // num_basis
        bases = k % num_basis
        active_k = k < total_k
        active_out = outputs < channels_out
        acc = tl.zeros((BLOCK_OUT, BLOCK_K), dtype=work)
        for edge in tl.range(group, tl.cast(num_edges, tl.int64), group_count, num_stages=1):
            for start in tl.range(0, tl.cast(dim_out, tl.int64), BLOCK_DIM, num_stages=1):
                dim = start + tl.arange(0, BLOCK_DIM)
                active_dim = dim < dim_out
                primal, feature_term, basis_term = _project(
                    features,
                    basis,
                    directions,
                    edge,
                    channels,
                    bases,
                    dim,
                    active_k,
                    active_dim,
                    dim_in,
                    work,
                    NEGATE_FEATURES,
                    NEGATE_BASIS,
                    DIRECTION_SIGNS,
                )
                primary = primal if ordinary else (feature_term if dx else basis_term)
                projected = tl.where(active_dim[None, :], primary, 0.0)
                seed = _load_operand(
                    seed_ptr + edge * row_stride + outputs[:, None] * channel_stride + dim[None, :] * degree_stride,
                    active_out[:, None] & active_dim[None, :],
                    NEGATE_UPSTREAM,
                    work,
                )
                if DOUBLE:
                    acc += tl.sum(seed[:, None, :] * projected[None, :, :], axis=2)
                else:
                    acc = tl.dot(seed, tl.trans(projected), acc, input_precision=INPUT_PRECISION)
                    if dx and dbasis:
                        secondary = tl.where(active_dim[None, :], basis_term, 0.0)
                        acc = tl.dot(seed, tl.trans(secondary), acc, input_precision=INPUT_PRECISION)
        offsets = (group * channels_out + outputs[:, None]) * total_k + k[None, :]
        tl.store(gradients + offsets, acc, mask=active_out[:, None] & active_k[None, :])


@triton.jit
def _output_row(segment_ids_ptr, edge, num_segments, SEGMENTED: tl.constexpr):
    if SEGMENTED:
        segment = tl.load(segment_ids_ptr + edge).to(tl.int64)
        segment = tl.maximum(tl.minimum(segment, num_segments - 1), 0)
    else:
        segment = edge
    return segment


@triton.jit(
    do_not_specialize=(
        "num_segments",
        "num_edges",
        "groups",
        "upstream_row_stride",
        "feature_stride",
        "basis_stride",
        "weight_stride",
    ),
)
def _tensor_product_backward(
    upstream_ptr,
    features_ptr,
    basis_ptr,
    radial_ptr,
    segment_ids_ptr,
    grad_features_ptr,
    grad_basis_ptr,
    grad_weights_ptr,
    directions,
    num_segments,
    num_edges,
    groups,
    upstream_row_stride,
    upstream_channel_stride,
    upstream_degree_stride,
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
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    DIRECTION_SIGNS: tl.constexpr,
    NEED_FEATURES: tl.constexpr,
    NEED_BASIS: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    SHARED_WEIGHTS: tl.constexpr,
    SEGMENTED: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_BASIS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    total_k: tl.constexpr = channels_in * num_basis
    block_c: tl.constexpr = BLOCK_K // BLOCK_BASIS
    basis_tiles: tl.constexpr = tl.cdiv(num_basis, BLOCK_BASIS)
    channel_tiles: tl.constexpr = tl.cdiv(channels_in, block_c)
    degree_tiles: tl.constexpr = tl.cdiv(dim_out, BLOCK_DIM)
    dx: tl.constexpr = DIRECTION_SIGNS[0]
    dbasis: tl.constexpr = DIRECTION_SIGNS[1]
    dwgt: tl.constexpr = DIRECTION_SIGNS[2]
    ordinary: tl.constexpr = not (dx or dbasis or dwgt)
    mix_primal: tl.constexpr = (NEED_FEATURES and (ordinary or dbasis)) or (NEED_BASIS and (ordinary or dx))
    mix_tangent: tl.constexpr = (NEED_FEATURES or NEED_BASIS) and dwgt != 0

    if SHARED_WEIGHTS:
        _shared_weight_adjoint(
            (upstream_ptr, upstream_row_stride, upstream_channel_stride, upstream_degree_stride),
            (features_ptr, feature_stride, feature_channel_stride, feature_degree_stride),
            (basis_ptr, basis_stride, basis_input_stride, basis_basis_stride, basis_degree_stride),
            grad_weights_ptr,
            directions,
            num_edges,
            groups,
            channels_in,
            dim_in,
            num_basis,
            channels_out,
            dim_out,
            DOUBLE,
            NEGATE_UPSTREAM,
            NEGATE_FEATURES,
            NEGATE_BASIS,
            DIRECTION_SIGNS,
            INPUT_PRECISION,
            BLOCK_OUT,
            BLOCK_K,
            BLOCK_DIM,
        )
        if not (NEED_FEATURES or NEED_BASIS):
            return

    out_base = tl.arange(0, BLOCK_OUT).to(tl.int64)
    dim_base = tl.arange(0, BLOCK_DIM).to(tl.int64)
    c_base = tl.arange(0, block_c).to(tl.int64)
    b_base = tl.arange(0, BLOCK_BASIS).to(tl.int64)

    # A program owns all three gradients for an edge. Tile the flattened
    # radial axis as (channel, basis) to reduce each adjoint along its own axis.
    for edge in range(tl.program_id(0).to(tl.int64), tl.cast(num_edges, tl.int64), tl.num_programs(0)):
        segment = _output_row(segment_ids_ptr, edge, num_segments, SEGMENTED)
        for tile in tl.range(0, tl.cast(channel_tiles * basis_tiles, tl.int64), num_stages=1):
            channel_tile = tile // basis_tiles
            basis_tile = tile % basis_tiles
            channels = channel_tile * block_c + c_base
            bases = basis_tile * BLOCK_BASIS + b_base
            active_c = channels < channels_in
            active_b = bases < num_basis
            k_offsets = tl.reshape(channels[:, None] * num_basis + bases[None, :], (BLOCK_K,))
            active_k = tl.reshape(active_c[:, None] & active_b[None, :], (BLOCK_K,))

            for degree in tl.range(0, tl.cast(degree_tiles, tl.int64), num_stages=1):
                dim_offsets = degree * BLOCK_DIM + dim_base
                active_dim = dim_offsets < dim_out
                active_bd = active_b[:, None] & active_dim[None, :]
                f_ptrs = features_ptr + edge * feature_stride + channels * feature_channel_stride
                b_ptrs = (
                    basis_ptr
                    + edge * basis_stride
                    + bases[:, None] * basis_basis_stride
                    + dim_offsets[None, :] * basis_degree_stride
                )
                projected = tl.zeros((block_c, BLOCK_BASIS, BLOCK_DIM), dtype=work)
                basis_term = tl.zeros((block_c, BLOCK_BASIS, BLOCK_DIM), dtype=work)
                if NEED_WEIGHTS:
                    # Differentiate the projection before applying the radial
                    # adjoint so the two directional terms share one store.
                    for axis in range(0, tl.cast(dim_in, tl.int64)):
                        if ordinary or dx:
                            if ordinary:
                                feature = _load_operand(
                                    f_ptrs + axis * feature_degree_stride, active_c, NEGATE_FEATURES, work
                                )
                            else:
                                feature = _feature_direction(directions[0], edge, channels, axis, active_c, dx)
                            basis = _load_operand(b_ptrs + axis * basis_input_stride, active_bd, NEGATE_BASIS, work)
                            projected += feature[:, None, None] * basis[None, :, :]
                        if dbasis:
                            feature = _load_operand(
                                f_ptrs + axis * feature_degree_stride, active_c, NEGATE_FEATURES, work
                            )
                            basis = _basis_direction(directions[1], edge, bases, dim_offsets, axis, active_bd, dbasis)
                            if dx:
                                basis_term += feature[:, None, None] * basis[None, :, :]
                            else:
                                projected += feature[:, None, None] * basis[None, :, :]
                    projected = tl.where(active_dim[None, None, :], projected, 0.0)
                    if dx and dbasis:
                        basis_term = tl.where(active_dim[None, None, :], basis_term, 0.0)

                mixed = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
                tangent_mixed = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
                for start in range(0, tl.cast(channels_out, tl.int64), BLOCK_OUT):
                    outputs = start + out_base
                    active_out = outputs < channels_out
                    upstream = _load_operand(
                        upstream_ptr
                        + segment * upstream_row_stride
                        + outputs[:, None] * upstream_channel_stride
                        + dim_offsets[None, :] * upstream_degree_stride,
                        (segment < num_segments) & active_out[:, None] & active_dim[None, :],
                        NEGATE_UPSTREAM,
                        work,
                    )
                    active_w = active_out[:, None] & active_k[None, :]
                    if NEED_WEIGHTS:
                        projection = tl.reshape(projected, (BLOCK_K, BLOCK_DIM))
                        if DOUBLE:
                            dw = tl.sum(upstream[:, None, :] * projection[None, :, :], axis=2)
                        else:
                            dw = tl.dot(upstream, tl.trans(projection), input_precision=INPUT_PRECISION)
                            if dx and dbasis:
                                other = tl.reshape(basis_term, (BLOCK_K, BLOCK_DIM))
                                dw += tl.dot(upstream, tl.trans(other), input_precision=INPUT_PRECISION)
                        dw_ptrs = (
                            grad_weights_ptr + (edge * channels_out + outputs[:, None]) * total_k + k_offsets[None, :]
                        )
                        if degree_tiles > 1:
                            dw += tl.load(dw_ptrs, mask=active_w & (degree > 0), other=0.0).to(work)
                        tl.store(dw_ptrs, dw, mask=active_w)

                    if mix_primal:
                        weight = _load_operand(
                            radial_ptr
                            + edge * weight_stride
                            + outputs[:, None] * weight_output_stride
                            + k_offsets[None, :] * weight_reduction_stride,
                            active_w,
                            NEGATE_WEIGHTS,
                            work,
                        )
                        if DOUBLE:
                            mixed += tl.sum(weight[:, :, None] * upstream[:, None, :], axis=0)
                        else:
                            mixed = tl.dot(tl.trans(weight), upstream, mixed, input_precision=INPUT_PRECISION)
                    if mix_tangent:
                        tangent_weight = _weight_direction(directions[2], edge, outputs, k_offsets, active_w, dwgt)
                        tangent_mixed = tl.dot(
                            tl.trans(tangent_weight), upstream, tangent_mixed, input_precision=INPUT_PRECISION
                        )

                if NEED_FEATURES or NEED_BASIS:
                    # Padded positions can contain 0 * inf. Remove them
                    # before reducing over channels, bases or degrees.
                    mixed = tl.where(active_k[:, None] & active_dim[None, :], mixed, 0.0)
                    adjoint = tl.reshape(mixed, (block_c, BLOCK_BASIS, BLOCK_DIM))
                    if mix_tangent:
                        tangent_mixed = tl.where(active_k[:, None] & active_dim[None, :], tangent_mixed, 0.0)
                        tangent_adjoint = tl.reshape(tangent_mixed, (block_c, BLOCK_BASIS, BLOCK_DIM))
                    for axis in range(0, tl.cast(dim_in, tl.int64)):
                        if NEED_FEATURES:
                            df = tl.zeros((block_c,), dtype=work)
                            if ordinary or dwgt:
                                basis = _load_operand(b_ptrs + axis * basis_input_stride, active_bd, NEGATE_BASIS, work)
                                grad = adjoint if ordinary else tangent_adjoint
                                df = tl.sum(tl.sum(grad * basis[None, :, :], axis=2), axis=1)
                            if dbasis:
                                basis = _basis_direction(
                                    directions[1], edge, bases, dim_offsets, axis, active_bd, dbasis
                                )
                                df += tl.sum(tl.sum(adjoint * basis[None, :, :], axis=2), axis=1)
                            df_ptrs = grad_features_ptr + (edge * channels_in + channels) * dim_in + axis
                            if basis_tiles * degree_tiles > 1:
                                previous = (basis_tile > 0) | (degree > 0)
                                df += tl.load(df_ptrs, mask=active_c & previous, other=0.0).to(work)
                            tl.store(df_ptrs, df, mask=active_c)
                        if NEED_BASIS:
                            db = tl.zeros((BLOCK_BASIS, BLOCK_DIM), dtype=work)
                            if ordinary or dwgt:
                                feature = _load_operand(
                                    f_ptrs + axis * feature_degree_stride, active_c, NEGATE_FEATURES, work
                                )
                                grad = adjoint if ordinary else tangent_adjoint
                                db = tl.sum(feature[:, None, None] * grad, axis=0)
                            if dx:
                                feature = _feature_direction(directions[0], edge, channels, axis, active_c, dx)
                                db += tl.sum(feature[:, None, None] * adjoint, axis=0)
                            db_ptrs = (
                                grad_basis_ptr
                                + ((edge * dim_in + axis) * num_basis + bases[:, None]) * dim_out
                                + dim_offsets[None, :]
                            )
                            if channel_tiles > 1:
                                db += tl.load(db_ptrs, mask=active_bd & (channel_tile > 0), other=0.0).to(work)
                            tl.store(db_ptrs, db, mask=active_bd)

                # A following tile can read these partials in a different lane.
                if degree_tiles > 1 or (NEED_FEATURES and basis_tiles > 1) or (NEED_BASIS and channel_tiles > 1):
                    tl.debug_barrier()
