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

from .contraction_forward import _load_operand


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
    num_segments,
    num_edges,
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
    NEED_FEATURES: tl.constexpr,
    NEED_BASIS: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    SEGMENTED: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    total_k: tl.constexpr = channels_in * num_basis
    k_tiles: tl.constexpr = tl.cdiv(total_k, BLOCK_K)
    total_tasks = tl.cast(num_edges, tl.int64) * k_tiles

    k_base = tl.arange(0, BLOCK_K).to(tl.int64)
    out_base = tl.arange(0, BLOCK_OUT).to(tl.int64)
    dim_base = tl.arange(0, BLOCK_DIM).to(tl.int64)

    for task in range(tl.program_id(0).to(tl.int64), total_tasks, tl.num_programs(0)):
        edge = task // k_tiles
        k_block = task % k_tiles
        k_offsets = k_block * BLOCK_K + k_base
        active_k = k_offsets < total_k
        in_channels = k_offsets // num_basis
        basis_offsets = k_offsets - in_channels * num_basis
        segment = _output_row(segment_ids_ptr, edge, num_segments, SEGMENTED)
        active_segment = segment < num_segments

        degree_start = tl.full((), 0, tl.int64)
        while degree_start < dim_out:
            dim_offsets = degree_start + dim_base
            active_dim = dim_offsets < dim_out

            projected = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
            if NEED_WEIGHTS:
                in_axis = tl.full((), 0, tl.int64)
                while in_axis < dim_in:
                    feature_val = _load_operand(
                        features_ptr
                        + edge * feature_stride
                        + in_channels * feature_channel_stride
                        + in_axis * feature_degree_stride,
                        active_k,
                        NEGATE_FEATURES,
                        work,
                    )
                    basis_val = _load_operand(
                        basis_ptr
                        + edge * basis_stride
                        + in_axis * basis_input_stride
                        + basis_offsets[:, None] * basis_basis_stride
                        + dim_offsets[None, :] * basis_degree_stride,
                        active_k[:, None] & active_dim[None, :],
                        NEGATE_BASIS,
                        work,
                    )
                    projected += feature_val[:, None] * basis_val
                    in_axis += 1

            mixed = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
            out_start = tl.full((), 0, tl.int64)
            while out_start < channels_out:
                out_offsets = out_start + out_base
                active_out = out_offsets < channels_out
                upstream_tile = _load_operand(
                    upstream_ptr
                    + segment * upstream_row_stride
                    + out_offsets[:, None] * upstream_channel_stride
                    + dim_offsets[None, :] * upstream_degree_stride,
                    active_segment & active_out[:, None] & active_dim[None, :],
                    NEGATE_UPSTREAM,
                    work,
                )
                if NEED_WEIGHTS:
                    if DOUBLE:
                        grad_weights_tile = tl.sum(upstream_tile[:, None, :] * projected[None, :, :], axis=2)
                    else:
                        grad_weights_tile = tl.dot(
                            upstream_tile,
                            tl.trans(projected),
                            input_precision=INPUT_PRECISION,
                            out_dtype=tl.float32,
                        )
                    gw_offset = (edge * channels_out + out_offsets[:, None]) * total_k + k_offsets[None, :]
                    active_gw = active_out[:, None] & active_k[None, :]
                    prev_gw = tl.load(
                        grad_weights_ptr + gw_offset,
                        mask=active_gw & (degree_start > 0),
                        other=0.0,
                    ).to(work)
                    tl.store(grad_weights_ptr + gw_offset, prev_gw + grad_weights_tile, mask=active_gw)

                if NEED_FEATURES or NEED_BASIS:
                    weight_tile = _load_operand(
                        radial_ptr
                        + edge * weight_stride
                        + out_offsets[:, None] * weight_output_stride
                        + k_offsets[None, :] * weight_reduction_stride,
                        active_out[:, None] & active_k[None, :],
                        NEGATE_WEIGHTS,
                        work,
                    )
                    if DOUBLE:
                        mixed += tl.sum(weight_tile[:, :, None] * upstream_tile[:, None, :], axis=0)
                    else:
                        mixed = tl.dot(
                            tl.trans(weight_tile),
                            upstream_tile,
                            mixed,
                            input_precision=INPUT_PRECISION,
                            out_dtype=tl.float32,
                        )
                out_start += BLOCK_OUT

            if NEED_FEATURES or NEED_BASIS:
                in_axis = tl.full((), 0, tl.int64)
                while in_axis < dim_in:
                    if NEED_FEATURES:
                        basis_val = _load_operand(
                            basis_ptr
                            + edge * basis_stride
                            + in_axis * basis_input_stride
                            + basis_offsets[:, None] * basis_basis_stride
                            + dim_offsets[None, :] * basis_degree_stride,
                            active_k[:, None] & active_dim[None, :],
                            NEGATE_BASIS,
                            work,
                        )
                        grad_feat_k = tl.sum(mixed * basis_val, axis=1)
                        tl.atomic_add(
                            grad_features_ptr + (edge * channels_in + in_channels) * dim_in + in_axis,
                            grad_feat_k,
                            mask=active_k,
                        )
                    if NEED_BASIS:
                        feature_val = _load_operand(
                            features_ptr
                            + edge * feature_stride
                            + in_channels * feature_channel_stride
                            + in_axis * feature_degree_stride,
                            active_k,
                            NEGATE_FEATURES,
                            work,
                        )
                        grad_basis_kd = feature_val[:, None] * mixed
                        tl.atomic_add(
                            grad_basis_ptr
                            + ((edge * dim_in + in_axis) * num_basis + basis_offsets[:, None]) * dim_out
                            + dim_offsets[None, :],
                            grad_basis_kd,
                            mask=active_k[:, None] & active_dim[None, :],
                        )
                    in_axis += 1
            degree_start += BLOCK_DIM
