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
from torch import Tensor

from oops.core.triton import negate_float_bits


@triton.jit
def bounded_node(node, num_nodes):
    # Empty node axes still need a safe address for masked loads.
    return tl.maximum(tl.minimum(node.to(tl.int64), num_nodes - 1), 0)


@triton.jit
def bounded_edge_offset(edge, num_edges):

    return tl.minimum(tl.maximum(edge.to(tl.int64), 0), num_edges)


@triton.jit
def load_row_offset(pointer, index, live, num_edges, negative: tl.constexpr, stride: tl.constexpr = 1):
    value = tl.load(pointer + index * stride, live, 0)
    if negative:
        value = -value
    return bounded_edge_offset(value, num_edges)


@triton.jit
def row_for_edge(
    offsets_ptr,
    edge,
    num_rows,
    num_edges,
    offsets_negative: tl.constexpr,
    offset_stride: tl.constexpr,
    search_steps,
    row_dtype: tl.constexpr = tl.int32,
    segment_ids=None,
    id_stride: tl.constexpr = 1,
    ids_negative: tl.constexpr = False,
):
    if segment_ids is None:
        low = tl.full(edge.shape, 0, row_dtype)
        high = tl.full(edge.shape, num_rows, row_dtype)
        for _ in range(search_steps):
            live = (edge < num_edges) & (low < high)
            middle = low + (high - low) // 2
            boundary = load_row_offset(
                offsets_ptr, middle.to(tl.int64) + 1, live, num_edges, offsets_negative, offset_stride
            )
            right = boundary <= edge
            low = tl.where(live & right, middle + 1, low)
            high = tl.where(live & ~right, middle, high)
        row = low
        row_live = (edge < num_edges) & (row < num_rows)
    else:
        row_id = tl.load(segment_ids + edge * id_stride, edge < num_edges, 0).to(tl.int64)
        if ids_negative:
            row_id = -row_id
        row_live = (edge < num_edges) & (row_id >= 0) & (row_id < num_rows)
        row = tl.where(row_live, row_id, 0).to(row_dtype)
    start = load_row_offset(offsets_ptr, row.to(tl.int64), row_live, num_edges, offsets_negative, offset_stride)
    stop = load_row_offset(offsets_ptr, row.to(tl.int64) + 1, row_live, num_edges, offsets_negative, offset_stride)
    covered = row_live & (edge >= start) & (edge < stop)
    return row, start, stop, covered


@triton.jit
def feature_storage_offset(column, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(column.shape, 0, tl.int64)
    remaining = column
    for dimension in tl.static_range(len(shape) - 1, -1, -1):
        offset += (remaining % shape[dimension]) * strides[dimension]
        remaining = remaining // shape[dimension]
    return offset


def csr_feature_layout(tensor: Tensor) -> tuple[int, tuple[int, ...], tuple[int, ...], bool] | None:
    negative = tensor.is_neg()
    if tensor.is_contiguous() and not negative:
        return None
    return tensor.stride(0), tuple(tensor.shape[1:]), tensor.stride()[1:], negative


@triton.jit
def load_csr_features(pointer, row, column, features, live, other, dtype: tl.constexpr, layout: tl.constexpr):
    if layout is None:
        return tl.load(pointer + row * features + column, live, other).to(dtype)
    else:
        row_stride: tl.constexpr = layout[0]
        feature_shape: tl.constexpr = layout[1]
        feature_strides: tl.constexpr = layout[2]
        negative: tl.constexpr = layout[3]
        offset = feature_storage_offset(column, feature_shape, feature_strides)
        value = tl.load(pointer + row * row_stride + offset, live, -other if negative else other).to(dtype)
        return negate_float_bits(value) if negative else value
