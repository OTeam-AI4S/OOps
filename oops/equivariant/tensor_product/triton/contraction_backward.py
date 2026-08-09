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


@triton.jit
def _output_row(segment_ids_ptr, edge, num_segments, segmented: tl.constexpr):
    if segmented:
        segment = tl.load(segment_ids_ptr + edge).to(tl.int64)
        segment = tl.maximum(tl.minimum(segment, num_segments - 1), 0)
    else:
        segment = edge
    return segment


@triton.jit
def _cotangent_pointer(
    grad_ptr, segment, output, degrees, channels_out: tl.constexpr, dim_out: tl.constexpr, grad_strides
):
    if grad_strides is None:
        pointer = grad_ptr + (segment * channels_out + output[:, None]) * dim_out + degrees[None, :]
    else:
        row_stride, channel_stride, degree_stride = grad_strides
        pointer = grad_ptr + segment * row_stride + output[:, None] * channel_stride + degrees[None, :] * degree_stride
    return pointer


@triton.jit
def _mixed_tile(
    radial_ptr,
    grad_ptr,
    edge,
    segment,
    num_segments,
    weight_stride,
    weight_output_stride,
    weight_reduction_stride,
    channels,
    degrees,
    basis,
    channels_in: tl.constexpr,
    num_basis: tl.constexpr,
    channels_out: tl.constexpr,
    dim_out: tl.constexpr,
    block_out: tl.constexpr,
    input_precision: tl.constexpr,
    grad_strides,
):
    mixed = tl.full((channels.shape[0], degrees.shape[0]), 0, tl.float32)
    for out_start in range(0, channels_out, block_out):
        output = out_start + tl.arange(0, block_out).to(tl.int64)
        radial = tl.load(
            radial_ptr
            + edge * weight_stride
            + output[None, :] * weight_output_stride
            + (channels[:, None] * num_basis + basis) * weight_reduction_stride,
            (channels[:, None] < channels_in) & (output[None, :] < channels_out),
            other=0,
        )
        grad = tl.load(
            _cotangent_pointer(grad_ptr, segment, output, degrees, channels_out, dim_out, grad_strides),
            (segment < num_segments) & (output[:, None] < channels_out) & (degrees[None, :] < dim_out),
            other=0,
        )
        mixed = tl.dot(radial, grad, mixed, input_precision=input_precision)
    return mixed


@triton.jit
def _feature_basis_backward(
    features_ptr,
    basis_ptr,
    radial_ptr,
    grad_ptr,
    segment_ids_ptr,
    grad_features_ptr,
    grad_basis_ptr,
    num_segments,
    num_edges,
    feature_gradient_row_stride,
    feature_gradient_channel_stride,
    basis_gradient_row_stride,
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
    need_grad_features: tl.constexpr,
    need_grad_basis: tl.constexpr,
    block_channels: tl.constexpr,
    block_in_dim: tl.constexpr,
    block_out: tl.constexpr,
    block_dim: tl.constexpr,
    input_precision: tl.constexpr,
    segmented: tl.constexpr,
    hoisted_channels: tl.constexpr = False,
    grad_strides=None,
):
    input_tiles: tl.constexpr = tl.cdiv(dim_in, block_in_dim)
    if hoisted_channels:
        channel_tiles: tl.constexpr = tl.cdiv(channels_in, block_channels)
        tiles_per_edge: tl.constexpr = input_tiles * channel_tiles
        for task in range(
            tl.program_id(0).to(tl.int64), tl.cast(num_edges, tl.int64) * tiles_per_edge, tl.num_programs(0)
        ):
            edge = task // tiles_per_edge
            local = task % tiles_per_edge
            inputs = (local // channel_tiles) * block_in_dim + tl.arange(0, block_in_dim).to(tl.int64)
            channels = (local % channel_tiles) * block_channels + tl.arange(0, block_channels).to(tl.int64)
            segment = _output_row(segment_ids_ptr, edge, num_segments, segmented)
            if need_grad_features:
                feature_grad = tl.full((block_channels, block_in_dim), 0, tl.float32)
            if need_grad_basis:
                feature_values = tl.load(
                    features_ptr
                    + edge * feature_stride
                    + channels[None, :] * feature_channel_stride
                    + inputs[:, None] * feature_degree_stride,
                    (inputs[:, None] < dim_in) & (channels[None, :] < channels_in),
                    other=0,
                ).to(tl.float32)
            for basis_index in range(tl.full((), 0, tl.int64), num_basis):
                for degree_start in range(tl.full((), 0, tl.int64), dim_out, block_dim):
                    degrees = degree_start + tl.arange(0, block_dim).to(tl.int64)
                    mixed = _mixed_tile(
                        radial_ptr,
                        grad_ptr,
                        edge,
                        segment,
                        num_segments,
                        weight_stride,
                        weight_output_stride,
                        weight_reduction_stride,
                        channels,
                        degrees,
                        basis_index,
                        channels_in,
                        num_basis,
                        channels_out,
                        dim_out,
                        block_out,
                        input_precision,
                        grad_strides,
                    )
                    if need_grad_features:
                        basis_values = tl.load(
                            basis_ptr
                            + edge * basis_stride
                            + inputs[:, None] * basis_input_stride
                            + basis_index * basis_basis_stride
                            + degrees[None, :] * basis_degree_stride,
                            (inputs[:, None] < dim_in) & (degrees[None, :] < dim_out),
                            other=0,
                        ).to(tl.float32)
                        feature_grad += tl.sum(mixed[:, None, :] * basis_values[None, :, :], axis=2)
                    if need_grad_basis:
                        basis_gradient = tl.sum(feature_values[:, :, None] * mixed[None, :, :], axis=1)
                        tl.store(
                            grad_basis_ptr
                            + edge * basis_gradient_row_stride
                            + (inputs[:, None] * num_basis + basis_index) * dim_out
                            + degrees[None, :],
                            basis_gradient,
                            (inputs[:, None] < dim_in) & (degrees[None, :] < dim_out),
                        )
            if need_grad_features:
                offsets = (
                    edge * feature_gradient_row_stride
                    + channels[:, None] * feature_gradient_channel_stride
                    + inputs[None, :]
                )
                active = (channels[:, None] < channels_in) & (inputs[None, :] < dim_in)
                tl.store(grad_features_ptr + offsets, feature_grad, active)
    else:
        multiple_updates: tl.constexpr = num_basis > 1 or dim_out > block_dim
        for task in range(
            tl.program_id(0).to(tl.int64), tl.cast(num_edges, tl.int64) * input_tiles, tl.num_programs(0)
        ):
            edge = task // input_tiles
            inputs = (task % input_tiles) * block_in_dim + tl.arange(0, block_in_dim).to(tl.int64)
            segment = _output_row(segment_ids_ptr, edge, num_segments, segmented)
            for basis_index in range(tl.full((), 0, tl.int64), num_basis):
                for degree_start in range(tl.full((), 0, tl.int64), dim_out, block_dim):
                    degrees = degree_start + tl.arange(0, block_dim).to(tl.int64)
                    if need_grad_basis:
                        basis_gradient = tl.full((block_in_dim, block_dim), 0, tl.float32)
                    if need_grad_features:
                        basis_values = tl.load(
                            basis_ptr
                            + edge * basis_stride
                            + inputs[:, None] * basis_input_stride
                            + basis_index * basis_basis_stride
                            + degrees[None, :] * basis_degree_stride,
                            (inputs[:, None] < dim_in) & (degrees[None, :] < dim_out),
                            other=0,
                        ).to(tl.float32)
                    for channel_start in range(tl.full((), 0, tl.int64), channels_in, block_channels):
                        channels = channel_start + tl.arange(0, block_channels).to(tl.int64)
                        mixed = _mixed_tile(
                            radial_ptr,
                            grad_ptr,
                            edge,
                            segment,
                            num_segments,
                            weight_stride,
                            weight_output_stride,
                            weight_reduction_stride,
                            channels,
                            degrees,
                            basis_index,
                            channels_in,
                            num_basis,
                            channels_out,
                            dim_out,
                            block_out,
                            input_precision,
                            grad_strides,
                        )
                        if need_grad_features:
                            offsets = (
                                edge * feature_gradient_row_stride
                                + channels[:, None] * feature_gradient_channel_stride
                                + inputs[None, :]
                            )
                            active = (channels[:, None] < channels_in) & (inputs[None, :] < dim_in)
                            update = tl.sum(mixed[:, None, :] * basis_values[None, :, :], axis=2)
                            previous = tl.full((block_channels, block_in_dim), 0, tl.float32)
                            if multiple_updates and ((basis_index != 0) | (degree_start != 0)):
                                previous = tl.load(grad_features_ptr + offsets, active, other=0).to(tl.float32)
                            tl.store(grad_features_ptr + offsets, previous + update, active)
                        if need_grad_basis:
                            feature_values = tl.load(
                                features_ptr
                                + edge * feature_stride
                                + channels[None, :] * feature_channel_stride
                                + inputs[:, None] * feature_degree_stride,
                                (inputs[:, None] < dim_in) & (channels[None, :] < channels_in),
                                other=0,
                            ).to(tl.float32)
                            basis_gradient += tl.sum(feature_values[:, :, None] * mixed[None, :, :], axis=1)
                    if need_grad_features and multiple_updates:
                        # Feature partials may be reloaded with a different lane mapping.
                        tl.debug_barrier()
                    if need_grad_basis:
                        tl.store(
                            grad_basis_ptr
                            + edge * basis_gradient_row_stride
                            + (inputs[:, None] * num_basis + basis_index) * dim_out
                            + degrees[None, :],
                            basis_gradient,
                            (inputs[:, None] < dim_in) & (degrees[None, :] < dim_out),
                        )


@triton.jit
def _weight_backward(
    features_ptr,
    basis_ptr,
    grad_ptr,
    segment_ids_ptr,
    grad_weights_ptr,
    num_segments,
    num_edges,
    feature_stride,
    feature_channel_stride,
    feature_degree_stride,
    basis_stride,
    basis_input_stride,
    basis_basis_stride,
    basis_degree_stride,
    channels_in: tl.constexpr,
    dim_in: tl.constexpr,
    num_basis: tl.constexpr,
    channels_out: tl.constexpr,
    dim_out: tl.constexpr,
    block_out: tl.constexpr,
    block_k: tl.constexpr,
    block_dim: tl.constexpr,
    input_precision: tl.constexpr,
    segmented: tl.constexpr,
    grad_strides=None,
):
    total_k: tl.constexpr = channels_in * num_basis
    output_tiles: tl.constexpr = tl.cdiv(channels_out, block_out)
    reduction_tiles: tl.constexpr = tl.cdiv(total_k, block_k)
    tasks: tl.constexpr = output_tiles * reduction_tiles
    for task in range(tl.program_id(0).to(tl.int64), tl.cast(num_edges, tl.int64) * tasks, tl.num_programs(0)):
        edge, local = task // tasks, task % tasks
        output = (local // reduction_tiles) * block_out + tl.arange(0, block_out).to(tl.int64)
        reduction = (local % reduction_tiles) * block_k + tl.arange(0, block_k).to(tl.int64)
        channels, basis = reduction // num_basis, reduction % num_basis
        segment = _output_row(segment_ids_ptr, edge, num_segments, segmented)
        gradient = tl.full((block_out, block_k), 0, tl.float32)
        for degree_start in range(0, dim_out, block_dim):
            degrees = degree_start + tl.arange(0, block_dim).to(tl.int64)
            projected = tl.full((block_k, block_dim), 0, tl.float32)
            for input_degree in range(dim_in):
                feature_values = tl.load(
                    features_ptr
                    + edge * feature_stride
                    + channels * feature_channel_stride
                    + tl.cast(input_degree, tl.int64) * feature_degree_stride,
                    reduction < total_k,
                    other=0,
                ).to(tl.float32)
                basis_values = tl.load(
                    basis_ptr
                    + edge * basis_stride
                    + tl.cast(input_degree, tl.int64) * basis_input_stride
                    + basis[:, None] * basis_basis_stride
                    + degrees[None, :] * basis_degree_stride,
                    (reduction[:, None] < total_k) & (degrees[None, :] < dim_out),
                    other=0,
                ).to(tl.float32)
                projected += feature_values[:, None] * basis_values
            grad = tl.load(
                _cotangent_pointer(grad_ptr, segment, output, degrees, channels_out, dim_out, grad_strides),
                (segment < num_segments) & (output[:, None] < channels_out) & (degrees[None, :] < dim_out),
                other=0,
            )
            gradient = tl.dot(
                grad.to(tl.float32),
                tl.trans(projected),
                gradient,
                input_precision=input_precision,
                out_dtype=tl.float32,
            )
        tl.store(
            grad_weights_ptr + (edge * channels_out + output[:, None]) * total_k + reduction[None, :],
            gradient,
            (output[:, None] < channels_out) & (reduction[None, :] < total_k),
        )
