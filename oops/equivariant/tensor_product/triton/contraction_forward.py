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

from oops.sparse.csr.triton.indexing import bounded_edge_offset
from oops.sparse.csr.triton.kernel import long_start_bucket


@triton.jit
def _tensor_product_forward(
    features_ptr,
    basis_ptr,
    radial_ptr,
    row_offsets_ptr,
    out_ptr,
    inferred_segments,
    num_edges,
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
    block_out: tl.constexpr,
    block_k: tl.constexpr,
    block_dim: tl.constexpr,
    input_precision: tl.constexpr,
    segment_parts: tl.constexpr,
    adaptive_partial_ptr,
    out_segments,
    long_row_edges: tl.constexpr,
    adaptive_parts: tl.constexpr,
    segmented: tl.constexpr,
) -> None:
    output_tiles: tl.constexpr = tl.cdiv(channels_out, block_out)
    degree_tiles: tl.constexpr = tl.cdiv(dim_out, block_dim)
    slots = tl.cast(out_segments, tl.int64) * segment_parts
    if long_row_edges:
        slots = tl.cast(out_segments, tl.int64) + (tl.cast(num_edges, tl.int64) // long_row_edges) * adaptive_parts
    for task in range(tl.program_id(0).to(tl.int64), slots * output_tiles * degree_tiles, tl.num_programs(0)):
        slot = task // (output_tiles * degree_tiles)
        out_block = task // degree_tiles % output_tiles
        degree_block = task % degree_tiles
        segment = slot // segment_parts
        part = slot % segment_parts
        out_offsets = out_block * block_out + tl.arange(0, block_out)
        dim_offsets = degree_block * block_dim + tl.arange(0, block_dim)
        k_offsets_base = tl.arange(0, block_k).to(tl.int64)
        total_k = channels_in * num_basis

        out_mask = out_offsets < channels_out
        dim_mask = dim_offsets < dim_out

        if segmented:
            in_range = segment < inferred_segments
            start = bounded_edge_offset(tl.load(row_offsets_ptr + segment, mask=in_range, other=0), num_edges)
            stop = bounded_edge_offset(tl.load(row_offsets_ptr + segment + 1, mask=in_range, other=0), num_edges)
            length = tl.maximum(stop - start, 0)
            stop = start + length * (part + 1) // segment_parts
            start += length * part // segment_parts
            active = tl.full((), True, tl.int1)
            output_slot = slot
            if long_row_edges:
                if slot >= out_segments:
                    extra = slot - out_segments
                    bucket = extra // adaptive_parts
                    part = extra % adaptive_parts
                    _segment, start, stop, active = long_start_bucket(
                        row_offsets_ptr, num_edges, inferred_segments, bucket, long_row_edges
                    )
                    length = tl.maximum(stop - start, 0)
                    stop = start + length * (part + 1) // adaptive_parts
                    start += length * part // adaptive_parts
                    output_slot = extra
                else:
                    active = length < long_row_edges
                stop = tl.where(active, stop, start)

        else:
            start, stop = slot, slot + 1
            active = tl.full((), True, tl.int1)
            output_slot = slot

        acc = tl.zeros((block_out, block_dim), dtype=tl.float32)
        edge = start
        while edge < stop:
            k_start = tl.full((), 0, tl.int64)
            while k_start < total_k:
                k_offsets = k_start + k_offsets_base
                k_mask = k_offsets < total_k
                in_channels = k_offsets // num_basis
                basis_offsets = k_offsets - in_channels * num_basis
                projected = tl.zeros((block_k, block_dim), dtype=tl.float32)

                in_degree = tl.full((), 0, tl.int64)
                while in_degree < dim_in:
                    feature = tl.load(
                        features_ptr
                        + edge * feature_stride
                        + in_channels * feature_channel_stride
                        + in_degree * feature_degree_stride,
                        mask=k_mask,
                        other=0.0,
                    )
                    basis = tl.load(
                        basis_ptr
                        + edge * basis_stride
                        + in_degree * basis_input_stride
                        + basis_offsets[:, None] * basis_basis_stride
                        + dim_offsets[None, :] * basis_degree_stride,
                        mask=k_mask[:, None] & dim_mask[None, :],
                        other=0.0,
                    )
                    projected += feature[:, None].to(tl.float32) * basis.to(tl.float32)
                    in_degree += 1

                radial = tl.load(
                    radial_ptr
                    + edge * weight_stride
                    + out_offsets[:, None] * weight_output_stride
                    + k_offsets[None, :] * weight_reduction_stride,
                    mask=out_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                acc += tl.dot(
                    radial.to(tl.float32),
                    projected,
                    input_precision="tf32x3" if features_ptr.dtype.element_ty == tl.float16 else input_precision,
                    out_dtype=tl.float32,
                )
                k_start += block_k
            edge += 1

        if long_row_edges and slot >= out_segments:
            tl.store(
                adaptive_partial_ptr
                + (output_slot * channels_out + out_offsets[:, None]) * dim_out
                + dim_offsets[None, :],
                acc,
                mask=out_mask[:, None] & dim_mask[None, :] & active,
            )
        else:
            tl.store(
                out_ptr + (output_slot * channels_out + out_offsets[:, None]) * dim_out + dim_offsets[None, :],
                acc,
                mask=out_mask[:, None] & dim_mask[None, :] & active,
            )
