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

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import INT32_MAX, is_compiling, require_integer, require_shape, unsupported

from .graph import CSRGraph, validate_csr_metadata
from .layout import edge_rows_with_features, narrow_edge_rows
from .triton.metadata import edge_row_ids

INDEX_DTYPES = (torch.int32, torch.int64)


def require_strided_metadata(**tensors: Tensor | None) -> None:
    for name, tensor in tensors.items():
        if tensor is not None and tensor.layout is not torch.strided:
            raise unsupported("CSR execution", f"requires strided {name}", layout=tensor.layout)


def validate_row_offsets(
    row_offsets: Tensor,
    *,
    num_edges: int,
    edge_name: str = "values",
) -> int:
    require_strided_metadata(row_offsets=row_offsets)
    if row_offsets.dim() != 1:
        raise ValueError("row_offsets must have shape (N + 1,)")
    if row_offsets.dtype not in INDEX_DTYPES:
        raise ValueError("row_offsets must be an int32 or int64 tensor")
    require_shape(row_offsets.numel() > 0, "row_offsets must contain at least one offset")
    if row_offsets.device.type == "cpu" and not is_compiling():
        if row_offsets[0].item() != 0:
            raise ValueError("row_offsets must start at zero")
        if row_offsets.stride(0) != 0 and (row_offsets[1:] < row_offsets[:-1]).any().item():
            raise ValueError("row_offsets must be monotonically non-decreasing")
        if row_offsets[-1].item() != num_edges:
            raise ValueError(f"row_offsets[-1] must equal {edge_name}.shape[0]")
    return row_offsets.numel() - 1


def canonical_row_offsets(
    row_offsets: Tensor,
    *,
    device: torch.device,
    num_edges: int,
    num_segments: int | None,
) -> tuple[Tensor, int, int]:
    inferred_segments = validate_row_offsets(row_offsets, num_edges=num_edges)
    if row_offsets.device != device:
        raise ValueError(f"row_offsets must be on {device}, got {row_offsets.device}")
    out_segments = inferred_segments if num_segments is None else require_integer(num_segments, "num_segments")
    require_shape(out_segments >= inferred_segments, "num_segments may not be smaller than row_offsets.shape[0] - 1")
    return row_offsets, inferred_segments, out_segments


def canonical_csr_metadata(
    metadata: Tensor | CSRGraph,
    *,
    device: torch.device,
    num_edges: int,
    num_segments: int | None,
    segment_ids: Tensor | None,
) -> tuple[Tensor, int, int, Tensor | None]:
    if isinstance(metadata, CSRGraph):
        if segment_ids is not None:
            raise TypeError("segment_ids must not be passed separately when row_offsets is a CSRGraph")
        require_shape(metadata.num_edges == num_edges, "CSRGraph.num_edges must match values.shape[0]")
        row_offsets = metadata.row_offsets
        segment_ids = metadata.segment_ids
    else:
        row_offsets = metadata

    offsets, inferred_segments, out_segments = canonical_row_offsets(
        row_offsets,
        device=device,
        num_edges=num_edges,
        num_segments=num_segments,
    )
    validate_cached_segment_ids(segment_ids, row_offsets, num_edges)
    return offsets, inferred_segments, out_segments, segment_ids


def validate_cached_segment_ids(
    segment_ids: Tensor | None,
    row_offsets: Tensor,
    num_edges: int,
) -> None:
    if segment_ids is None:
        return
    if segment_ids.dim() != 1:
        raise ValueError("segment_ids must have shape (E,)")
    if segment_ids.dtype not in INDEX_DTYPES:
        raise ValueError("segment_ids must be an int32 or int64 tensor")
    require_shape(segment_ids.shape[0] == num_edges, "segment_ids length must match row_offsets[-1]")
    if segment_ids.device != row_offsets.device:
        raise ValueError("segment_ids must be on the same device as row_offsets")
    if row_offsets.device.type == "cpu" and segment_ids.device.type == "cpu" and not is_compiling():
        require_strided_metadata(row_offsets=row_offsets, segment_ids=segment_ids)
        validate_csr_metadata(row_offsets, num_edges=num_edges, segment_ids=segment_ids)


def canonical_segment_ids(
    row_offsets: Tensor,
    num_edges: int,
    segment_ids: Tensor | None,
    *,
    feature_shape: tuple[int, ...] | None = None,
) -> Tensor:
    require_strided_metadata(row_offsets=row_offsets, segment_ids=segment_ids)
    ids = segment_ids
    if feature_shape is not None:
        num_edges = edge_rows_with_features(num_edges, feature_shape)
        if ids is not None:
            ids = narrow_edge_rows(ids, num_edges)
    narrow = statically_known_true(row_offsets.numel() - 1 <= INT32_MAX)
    if row_offsets.is_cuda:
        if ids is None:
            out_dtype = torch.int32 if row_offsets.dtype == torch.int32 and narrow else torch.int64
        else:
            out_dtype = ids.dtype if narrow else torch.int64
        return edge_row_ids(
            row_offsets,
            num_edges,
            dtype=out_dtype,
            require_endpoint_coverage=True,
            segment_ids=ids,
        )
    positions = torch.arange(num_edges, device=row_offsets.device, dtype=torch.int64)
    if ids is None:
        ids = torch.searchsorted(
            row_offsets[1:],
            positions,
            right=True,
            out_int32=row_offsets.dtype == torch.int32 and narrow,
        )
    if not narrow:
        ids = ids.to(torch.int64)
    covered = (positions >= row_offsets[0]) & (positions < row_offsets[-1])
    return torch.where(covered, ids, row_offsets.numel() - 1)
