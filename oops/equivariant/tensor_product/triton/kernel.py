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

from oops.sparse.csr.triton.kernel import long_start_bucket


@triton.jit
def _weighted_tensor_product_merge(
    partial_ptr,
    out_ptr,
    output_features,
    segments,
    segment_parts: tl.constexpr,
    block_output: tl.constexpr,
) -> None:
    tiles = tl.cdiv(output_features, block_output)
    for task in range(tl.program_id(0).to(tl.int64), tl.cast(segments, tl.int64) * tiles, tl.num_programs(0)):
        segment = task // tiles
        feature = (task % tiles) * block_output + tl.arange(0, block_output)
        parts = tl.arange(0, segment_parts)
        partial = tl.load(
            partial_ptr + (segment * segment_parts + parts[:, None]) * output_features + feature[None, :],
            mask=feature[None, :] < output_features,
            other=0.0,
        )
        tl.store(out_ptr + segment * output_features + feature, tl.sum(partial, 0), mask=feature < output_features)


@triton.jit
def _weighted_tensor_product_long_merge(
    partial_ptr,
    out_ptr,
    row_offsets_ptr,
    num_edges,
    inferred_segments,
    output_features,
    adaptive_parts: tl.constexpr,
    block_output: tl.constexpr,
    threshold: tl.constexpr,
):
    tiles = tl.cdiv(output_features, block_output)
    buckets = tl.cast(num_edges, tl.int64) // threshold
    for task in range(tl.program_id(0).to(tl.int64), buckets * tiles, tl.num_programs(0)):
        bucket = task // tiles
        segment, _start, _stop, active = long_start_bucket(
            row_offsets_ptr, num_edges, inferred_segments, bucket, threshold
        )
        columns = (task % tiles) * block_output + tl.arange(0, block_output)
        parts = tl.arange(0, adaptive_parts)
        values = tl.load(
            partial_ptr + (bucket * adaptive_parts + parts[:, None]) * output_features + columns[None, :],
            mask=active & (columns < output_features)[None, :],
            other=0,
        )
        tl.store(
            out_ptr + segment * output_features + columns, tl.sum(values, 0), mask=active & (columns < output_features)
        )
