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

from .coupling_kernel import _load_operand


@triton.jit(
    do_not_specialize=(
        "batches",
        "feat_batch_stride",
        "basis_batch_stride",
        "weight_batch_stride",
        "out_batch_stride",
    ),
)
def _instruction_forward(
    features,
    basis,
    weights,
    forward_tiles,
    forward_paths,
    output,
    batches,
    num_tiles,
    output_dim,
    feat_batch_stride,
    feat_channel_stride,
    feat_dim_stride,
    basis_batch_stride,
    basis_in_stride,
    basis_f_stride,
    basis_out_stride,
    weight_batch_stride,
    weight_out_stride,
    weight_k_stride,
    out_batch_stride,
    out_channel_stride,
    DOUBLE: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    batches_64 = tl.cast(batches, tl.int64)
    total_tasks = batches_64 * num_tiles
    out_base = tl.arange(0, BLOCK_OUT)
    k_base = tl.arange(0, BLOCK_K)
    dim_base = tl.arange(0, BLOCK_DIM)

    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    for task in range(program, total_tasks, num_programs):
        tile_index = (task // batches_64).to(tl.int32)
        batch_index = task % batches_64

        tile_desc = forward_tiles + tile_index * 5
        channel_start = tl.load(tile_desc + 0)
        channel_limit = tl.load(tile_desc + 1)
        dim_start = tl.load(tile_desc + 2)
        path_begin = tl.load(tile_desc + 3)
        path_end = tl.load(tile_desc + 4)

        out_offsets = channel_start + out_base
        dim_offsets = dim_start + dim_base
        active_out = out_offsets < channel_limit
        active_out_dim = dim_offsets < output_dim

        features_row = features + batch_index * feat_batch_stride
        basis_row = basis + batch_index * basis_batch_stride
        weights_row = weights + batch_index * weight_batch_stride

        acc = tl.zeros((BLOCK_OUT, BLOCK_DIM), dtype=work)

        path_index = path_begin
        while path_index < path_end:
            path_desc = forward_paths + path_index * 7
            path_dim_in = tl.load(path_desc + 0)
            path_dim_out = tl.load(path_desc + 1)
            channels_in = tl.load(path_desc + 2)
            num_basis = tl.load(path_desc + 3)
            input_start = tl.load(path_desc + 4)
            basis_start = tl.load(path_desc + 5)
            weight_start = tl.load(path_desc + 6)

            total_k = channels_in * num_basis
            active_path_dim = dim_offsets < path_dim_out

            k_start = 0
            while k_start < total_k:
                k_offsets = k_start + k_base
                active_k = k_offsets < total_k
                in_channel = input_start + (k_offsets // num_basis)
                basis_index = basis_start + (k_offsets % num_basis)

                projected = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
                in_axis = 0
                while in_axis < path_dim_in:
                    feature_val = _load_operand(
                        features_row + in_channel * feat_channel_stride + in_axis * feat_dim_stride,
                        active_k,
                        NEGATE_FEATURES,
                        work,
                    )
                    basis_val = _load_operand(
                        basis_row
                        + in_axis * basis_in_stride
                        + basis_index[:, None] * basis_f_stride
                        + dim_offsets[None, :] * basis_out_stride,
                        active_k[:, None] & active_path_dim[None, :],
                        NEGATE_BASIS,
                        work,
                    )
                    projected += feature_val[:, None] * basis_val
                    in_axis += 1

                weight_tile = _load_operand(
                    weights_row
                    + out_offsets[:, None] * weight_out_stride
                    + (weight_start + k_offsets[None, :]) * weight_k_stride,
                    active_out[:, None] & active_k[None, :],
                    NEGATE_WEIGHTS,
                    work,
                )
                if DOUBLE:
                    acc += tl.sum(weight_tile[:, :, None] * projected[None, :, :], axis=1)
                else:
                    acc = tl.dot(
                        weight_tile,
                        projected,
                        acc,
                        input_precision=INPUT_PRECISION,
                        out_dtype=tl.float32,
                    )
                k_start += BLOCK_K
            path_index += 1

        tl.store(
            output + batch_index * out_batch_stride + out_offsets[:, None] * out_channel_stride + dim_offsets[None, :],
            acc,
            mask=active_out[:, None] & active_out_dim[None, :],
        )


@triton.jit(
    do_not_specialize=(
        "batches",
        "upstream_batch_stride",
        "feat_batch_stride",
        "basis_batch_stride",
        "weight_batch_stride",
        "grad_feat_batch_stride",
        "grad_basis_batch_stride",
        "grad_weight_batch_stride",
    ),
)
def _instruction_backward(
    upstream,
    features,
    basis,
    weights,
    backward_tiles,
    backward_paths,
    grad_features,
    grad_basis,
    grad_weights,
    batches,
    num_tiles,
    upstream_batch_stride,
    upstream_channel_stride,
    upstream_dim_stride,
    feat_batch_stride,
    feat_channel_stride,
    feat_dim_stride,
    basis_batch_stride,
    basis_in_stride,
    basis_f_stride,
    basis_out_stride,
    weight_batch_stride,
    weight_out_stride,
    weight_k_stride,
    grad_feat_batch_stride,
    grad_feat_channel_stride,
    grad_basis_batch_stride,
    grad_basis_in_stride,
    grad_basis_f_stride,
    grad_weight_batch_stride,
    grad_weight_out_stride,
    DOUBLE: tl.constexpr,
    NEGATE_UPSTREAM: tl.constexpr,
    NEGATE_FEATURES: tl.constexpr,
    NEGATE_BASIS: tl.constexpr,
    NEGATE_WEIGHTS: tl.constexpr,
    NEED_FEATURES: tl.constexpr,
    NEED_BASIS: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    ATOMIC_GRAD_WEIGHTS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
) -> None:
    work: tl.constexpr = tl.float64 if DOUBLE else tl.float32
    batches_64 = tl.cast(batches, tl.int64)
    total_tasks = batches_64 * num_tiles
    out_base = tl.arange(0, BLOCK_OUT)
    k_base = tl.arange(0, BLOCK_K)
    dim_base = tl.arange(0, BLOCK_DIM)

    program = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    for task in range(program, total_tasks, num_programs):
        tile_index = (task // batches_64).to(tl.int32)
        batch_index = task % batches_64

        tile_desc = backward_tiles + tile_index * 2
        path_index = tl.load(tile_desc + 0)
        k_start = tl.load(tile_desc + 1)

        path_desc = backward_paths + path_index * 9
        path_dim_in = tl.load(path_desc + 0)
        path_dim_out = tl.load(path_desc + 1)
        channels_in = tl.load(path_desc + 2)
        num_basis = tl.load(path_desc + 3)
        input_start = tl.load(path_desc + 4)
        basis_start = tl.load(path_desc + 5)
        weight_start = tl.load(path_desc + 6)
        output_start = tl.load(path_desc + 7)
        output_stop = tl.load(path_desc + 8)

        total_k = channels_in * num_basis
        k_offsets = k_start + k_base
        active_k = k_offsets < total_k
        in_channel = input_start + (k_offsets // num_basis)
        basis_index = basis_start + (k_offsets % num_basis)

        upstream_row = upstream + batch_index * upstream_batch_stride
        features_row = features + batch_index * feat_batch_stride
        basis_row = basis + batch_index * basis_batch_stride
        weights_row = weights + batch_index * weight_batch_stride
        grad_feat_row = grad_features + batch_index * grad_feat_batch_stride
        grad_basis_row = grad_basis + batch_index * grad_basis_batch_stride
        grad_weight_row = grad_weights + batch_index * grad_weight_batch_stride

        dim_start = 0
        while dim_start < path_dim_out:
            dim_offsets = dim_start + dim_base
            active_dim = dim_offsets < path_dim_out

            if NEED_WEIGHTS:
                projected = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
                in_axis = 0
                while in_axis < path_dim_in:
                    feature_val = _load_operand(
                        features_row + in_channel * feat_channel_stride + in_axis * feat_dim_stride,
                        active_k,
                        NEGATE_FEATURES,
                        work,
                    )
                    basis_val = _load_operand(
                        basis_row
                        + in_axis * basis_in_stride
                        + basis_index[:, None] * basis_f_stride
                        + dim_offsets[None, :] * basis_out_stride,
                        active_k[:, None] & active_dim[None, :],
                        NEGATE_BASIS,
                        work,
                    )
                    projected += feature_val[:, None] * basis_val
                    in_axis += 1

                out_start = output_start
                while out_start < output_stop:
                    out_offsets = out_start + out_base
                    active_out = out_offsets < output_stop
                    upstream_tile = _load_operand(
                        upstream_row
                        + out_offsets[:, None] * upstream_channel_stride
                        + dim_offsets[None, :] * upstream_dim_stride,
                        active_out[:, None] & active_dim[None, :],
                        NEGATE_UPSTREAM,
                        work,
                    )
                    if DOUBLE:
                        grad_weights_tile = tl.sum(upstream_tile[:, None, :] * projected[None, :, :], axis=2)
                    else:
                        grad_weights_tile = tl.dot(
                            upstream_tile,
                            tl.trans(projected),
                            input_precision=INPUT_PRECISION,
                            out_dtype=tl.float32,
                        )
                    gw_offset = out_offsets[:, None] * grad_weight_out_stride + (weight_start + k_offsets[None, :])
                    active_gw = active_out[:, None] & active_k[None, :]
                    if ATOMIC_GRAD_WEIGHTS:
                        tl.atomic_add(grad_weight_row + gw_offset, grad_weights_tile, mask=active_gw)
                    else:
                        tl.store(grad_weight_row + gw_offset, grad_weights_tile, mask=active_gw)
                    out_start += BLOCK_OUT

            if NEED_FEATURES or NEED_BASIS:
                mixed = tl.zeros((BLOCK_K, BLOCK_DIM), dtype=work)
                out_start = output_start
                while out_start < output_stop:
                    out_offsets = out_start + out_base
                    active_out = out_offsets < output_stop
                    upstream_tile = _load_operand(
                        upstream_row
                        + out_offsets[:, None] * upstream_channel_stride
                        + dim_offsets[None, :] * upstream_dim_stride,
                        active_out[:, None] & active_dim[None, :],
                        NEGATE_UPSTREAM,
                        work,
                    )
                    weight_tile = _load_operand(
                        weights_row
                        + out_offsets[:, None] * weight_out_stride
                        + (weight_start + k_offsets[None, :]) * weight_k_stride,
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
                in_axis = 0
                while in_axis < path_dim_in:
                    if NEED_FEATURES:
                        basis_val = _load_operand(
                            basis_row
                            + in_axis * basis_in_stride
                            + basis_index[:, None] * basis_f_stride
                            + dim_offsets[None, :] * basis_out_stride,
                            active_k[:, None] & active_dim[None, :],
                            NEGATE_BASIS,
                            work,
                        )
                        grad_feat_k = tl.sum(mixed * basis_val, axis=1)
                        tl.atomic_add(
                            grad_feat_row + in_channel * grad_feat_channel_stride + in_axis,
                            grad_feat_k,
                            mask=active_k,
                        )
                    if NEED_BASIS:
                        feature_val = _load_operand(
                            features_row + in_channel * feat_channel_stride + in_axis * feat_dim_stride,
                            active_k,
                            NEGATE_FEATURES,
                            work,
                        )
                        grad_basis_kd = feature_val[:, None] * mixed
                        tl.atomic_add(
                            grad_basis_row
                            + in_axis * grad_basis_in_stride
                            + basis_index[:, None] * grad_basis_f_stride
                            + dim_offsets[None, :],
                            grad_basis_kd,
                            mask=active_k[:, None] & active_dim[None, :],
                        )
                    in_axis += 1

            dim_start += BLOCK_DIM
