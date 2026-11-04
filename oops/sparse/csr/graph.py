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

from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_or_false, statically_known_true

from oops.runtime import INT32_MAX, is_compiling, require_integer, require_shape, resolve_neg_for_layout

from .sorting import stable_index_vector_sort
from .triton.boundaries import _launch_sorted_row_boundaries
from .triton.column_metadata import _column_sorted_metadata
from .triton.sorting import _permute_vector_cuda

_INDEX_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True, eq=False)
class CSRGraph:
    r"""Store edges grouped by source row in compressed sparse row form.

    Args:
        row_offsets: Int32/int64 boundaries shaped ``(num_rows + 1,)``.
        column_indices: Optional same-device int32/int64 edge columns shaped
            ``(num_edges,)``.
        segment_ids: Optional same-device int32/int64 row-id cache shaped
            ``(num_edges,)``, derived exactly from the offsets.
        source_index: Optional same-device int32/int64 original edge positions,
            shaped ``(num_edges,)``. ``from_edges(sort=True)`` records the
            stable sort permutation here.
        num_rows: Row count; defaults to ``len(row_offsets) - 1`` and must
            agree with it when supplied.
        num_edges: Edge count. Inferred from an edge-aligned vector when
            available, otherwise from the terminal offset.
        check_invariants: Whether to inspect CUDA CSR contents. CPU contents
            are always validated.
        transpose_offsets: Optional column boundaries ``(num_columns + 1,)``.
        transpose_order: Optional CSR edge positions grouped by column. Together
            these describe the transpose without changing payload order.

    Attributes:
        row_offsets: Edge boundaries for each row.
        column_indices: Optional edge columns.
        segment_ids: Optional cached edge-to-row ids.
        source_index: Optional original edge positions.
        num_rows: Resolved integer row count.
        num_edges: Resolved integer edge count.
        check_invariants: Construction-time CUDA validation choice.
        transpose_offsets: Optional edge boundaries for each column.
        transpose_order: Optional CSR edge positions in column groups.

    Raises:
        TypeError: A supplied index field is not a torch tensor.
        ValueError: Index metadata or declared counts disagree, checked
            contents violate CSR invariants, or checked CUDA construction
            lacks an independent edge count.

    Notes:
        Shape, index dtype, and device agreement are always checked. Content
        validation uses ``validate_csr_metadata`` for CPU offsets and when
        ``check_invariants=True``. CUDA validation synchronizes with the host; supply
        ``num_edges`` or an edge-aligned tensor so terminal coverage can be
        checked independently. Column ranges and permutation contents are
        not validated. The dataclass is frozen, but tensors remain mutable;
        callers must keep their contents consistent. Instances compare by
        identity; compare tensor fields explicitly for value equality.
        Transpose positions must be a permutation of all CSR edges, and each
        column slice must contain exactly its edges. Their contents and their
        agreement with ``column_indices`` are trusted, including on CPU.
        Unchecked CUDA construction preserves symbolic counts when the edge
        count is provided or inferred from an edge-aligned tensor.

    Examples:
        >>> import torch
        >>> from oops import CSRGraph
        >>> graph = CSRGraph(torch.tensor([0, 2, 3]))
        >>> (graph.num_rows, graph.num_edges)
        (2, 3)
    """

    row_offsets: Tensor
    column_indices: Tensor | None = None
    segment_ids: Tensor | None = None
    source_index: Tensor | None = None
    num_rows: int | None = None
    num_edges: int | None = None
    check_invariants: bool = field(default=False, kw_only=True, repr=False, compare=False)
    transpose_offsets: Tensor | None = field(default=None, kw_only=True)
    transpose_order: Tensor | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_index_tensor(self.row_offsets, "row_offsets")
        if self.row_offsets.dim() != 1:
            raise ValueError("row_offsets must have shape (num_rows + 1,)")
        require_shape(self.row_offsets.numel() > 0, "row_offsets must contain at least one offset")

        inferred_rows = self.row_offsets.numel() - 1
        if self.num_rows is not None:
            num_rows = require_integer(self.num_rows, "num_rows")
            require_shape(num_rows == inferred_rows, "num_rows must match row_offsets.shape[0] - 1")
        object.__setattr__(self, "num_rows", inferred_rows)

        edges = None if self.num_edges is None else require_integer(self.num_edges, "num_edges")
        for name, tensor in (
            ("column_indices", self.column_indices),
            ("segment_ids", self.segment_ids),
            ("source_index", self.source_index),
            ("transpose_order", self.transpose_order),
        ):
            if tensor is None:
                continue
            _check_index_tensor(tensor, name)
            if tensor.dim() != 1:
                raise ValueError(f"{name} must have shape (num_edges,)")
            if tensor.device != self.row_offsets.device:
                raise ValueError(f"{name} must be on the same device as row_offsets")
            if edges is None:
                edges = tensor.shape[0]
            else:
                require_shape(tensor.shape[0] == edges, f"{name} length must match num_edges")

        if (self.transpose_offsets is None) != (self.transpose_order is None):
            raise ValueError("transpose_offsets and transpose_order must be supplied together")
        if self.transpose_offsets is not None:
            _check_index_tensor(self.transpose_offsets, "transpose_offsets")
            if self.transpose_offsets.ndim != 1:
                raise ValueError("transpose_offsets must contain column boundaries")
            require_shape(self.transpose_offsets.numel() > 0, "transpose_offsets must contain column boundaries")
            if self.transpose_offsets.device != self.row_offsets.device:
                raise ValueError("transpose_offsets must be on the same device as row_offsets")

        if edges is None:
            if self.check_invariants and self.row_offsets.is_cuda:
                raise ValueError(
                    "check_invariants=True with CUDA row_offsets requires num_edges or an edge-aligned tensor"
                )
            edges = int(self.row_offsets[-1].item())
        require_shape(edges >= 0, "num_edges must be non-negative")
        object.__setattr__(self, "num_edges", edges)

        if self.check_invariants or self.row_offsets.device.type == "cpu":
            validate_csr_metadata(self.row_offsets, num_edges=edges, segment_ids=self.segment_ids)
            if self.transpose_offsets is not None:
                validate_csr_metadata(self.transpose_offsets, num_edges=edges)

    @classmethod
    def from_row_offsets(
        cls,
        row_offsets: Tensor,
        column_indices: Tensor | None = None,
        segment_ids: Tensor | None = None,
        *,
        num_edges: int | None = None,
        check_invariants: bool = False,
    ) -> CSRGraph:
        r"""Construct a graph from existing CSR row boundaries.

        Args:
            row_offsets: Int32/int64 boundaries shaped ``(N + 1,)``.
            column_indices: Optional same-device int32/int64 columns shaped ``(E,)``.
            segment_ids: Optional same-device int32/int64 row-id cache shaped
                ``(E,)``, corresponding exactly to the offsets.
            num_edges: Optional edge count; inferred under ``CSRGraph``'s
                construction rules when omitted.
            check_invariants: Inspect CUDA contents when true. CPU contents are
                always checked.

        Returns:
            A ``CSRGraph`` retaining the supplied tensors, with resolved integer
            row and edge counts.

        Raises:
            TypeError: An index field is not a torch tensor.
            ValueError: Metadata or checked contents violate ``CSRGraph``'s
                construction contract.

        Examples:
            >>> import torch
            >>> from oops import CSRGraph
            >>> CSRGraph.from_row_offsets(torch.tensor([0, 2, 3])).num_edges
            3
        """
        return cls(
            row_offsets=row_offsets,
            column_indices=column_indices,
            segment_ids=segment_ids,
            num_edges=num_edges,
            check_invariants=check_invariants,
        )

    @classmethod
    def from_edges(
        cls,
        row_index: Tensor,
        column_index: Tensor | None = None,
        num_rows: int | None = None,
        sort: bool = True,
    ) -> CSRGraph:
        r"""Build CSR boundaries and row ids from edge-aligned source rows.

        Args:
            row_index: One-dimensional int32/int64 source rows shaped ``(E,)``.
            column_index: Optional same-device int32/int64 columns shaped ``(E,)``.
            num_rows: Non-negative row count; inferred from the maximum row id
                when omitted, or zero for no edges.
            sort: Stably group edges by row. When false, input rows must already
                be non-decreasing.

        Returns:
            A ``CSRGraph`` with row boundaries, grouped ``segment_ids``, optional
            reordered columns, and ``source_index`` containing the stable permutation
            when sorting. With int32 row indices, offsets are promoted to
            int64 when the edge count exceeds the int32 range or compilation
            cannot establish that the count fits in int32.

        Raises:
            TypeError: An index operand is not a torch tensor.
            ValueError: Index shapes/dtypes/devices or declared row counts are
                invalid, or checked CPU rows violate range/order requirements.

        Notes:
            Supplying ``num_rows`` avoids host readback on CUDA and supports
            dynamic edge counts under compilation.
            CPU ids are checked; CUDA ids are not synchronized for range or
            ordering. Invalid CUDA rows fall outside the counted row extent;
            unsorted CUDA rows with ``sort=False`` can produce inconsistent cached
            ids. Validate the result explicitly for untrusted CUDA contents.
            Reorder edge values with ``source_index`` when sorting their metadata.

        Examples:
            >>> import torch
            >>> from oops import CSRGraph
            >>> graph = CSRGraph.from_edges(torch.tensor([1, 0, 1]), num_rows=2)
            >>> graph.row_offsets.tolist(), graph.source_index.tolist()
            ([0, 1, 3], [1, 0, 2])
        """
        _check_index_tensor(row_index, "row_index")
        if row_index.dim() != 1:
            raise ValueError("row_index must have shape (num_edges,)")
        if column_index is not None:
            _check_index_tensor(column_index, "column_index")
            if column_index.dim() != 1:
                raise ValueError("column_index must have shape (num_edges,)")
            if column_index.device != row_index.device:
                raise ValueError("column_index must be on the same device as row_index")
            require_shape(
                column_index.shape[0] == row_index.shape[0], "column_index length must match row_index length"
            )

        edge_count = row_index.shape[0]
        rows = _infer_rows_from_edges(row_index, num_rows)
        row_offsets, column_indices, segment_ids, source_index = _build_row_metadata(
            row_index, column_index, rows, sort=sort
        )
        return cls(
            row_offsets=row_offsets,
            column_indices=column_indices,
            segment_ids=segment_ids,
            source_index=source_index,
            num_rows=rows,
            num_edges=edge_count,
        )

    @classmethod
    def from_column_sorted_edges(
        cls,
        row_index: Tensor,
        column_index: Tensor,
        *,
        num_rows: int,
        num_columns: int,
    ) -> CSRGraph:
        r"""Build both CSR directions from edges already grouped by column.

        Args:
            row_index: Int32/int64 destination rows shaped ``(E,)``, in
                ``[0, num_rows)``.
            column_index: Same-device int32/int64 columns shaped ``(E,)``,
                nondecreasing and in ``[0, num_columns)``.
            num_rows: Nonnegative destination row count.
            num_columns: Nonnegative value-bank column count.

        Returns:
            A ``CSRGraph`` with both edge groupings. ``source_index`` maps CSR
            positions to the original edge payloads; ``transpose_order`` maps
            column-grouped positions to CSR positions. Duplicate edges remain
            separate. Row boundaries, segment ids, both order tensors, and
            transpose boundaries use int64. Columns retain the input dtype.

        Raises:
            TypeError: An index operand is not a tensor.
            ValueError: Shapes, index dtypes, devices, declared counts, or
                checked CPU contents violate the contract.

        Notes:
            CPU contents are checked; CUDA contents are caller preconditions.
            CUDA compilation supports dynamic edge counts.
            Metadata storage is linear in E and the two axis counts. Rebuild
            the graph when its edge topology changes, and keep its fields
            consistent through operator backward calls.

        Examples:
            >>> import torch
            >>> from oops import CSRGraph
            >>> graph = CSRGraph.from_column_sorted_edges(
            ...     torch.tensor([2, 0, 1]), torch.tensor([0, 0, 2]),
            ...     num_rows=3, num_columns=3,
            ... )
            >>> graph.source_index.tolist(), graph.transpose_order.tolist()
            ([1, 2, 0], [2, 0, 1])
        """
        _check_index_tensor(row_index, "row_index")
        _check_index_tensor(column_index, "column_index")
        if row_index.ndim != 1 or column_index.ndim != 1:
            raise ValueError("row_index and column_index must have shape (num_edges,)")
        if row_index.device != column_index.device:
            raise ValueError("row_index and column_index must share a shape and device")
        require_shape(
            row_index.shape[0] == column_index.shape[0], "row_index and column_index must share a shape and device"
        )
        rows = _infer_rows_from_edges(row_index, num_rows)
        columns = _infer_rows_from_edges(column_index, num_columns, name="num_columns")
        if row_index.device.type == "cuda":
            if is_compiling():
                row_index = resolve_neg_for_layout(row_index)
                column_index = resolve_neg_for_layout(column_index)
            else:
                row_index, column_index = row_index.resolve_neg(), column_index.resolve_neg()
            order = stable_index_vector_sort(row_index)[1]
            ids, csr_columns, inverse, offsets, boundaries = _column_sorted_metadata(
                row_index, column_index, order, rows, columns
            )
            return cls(
                row_offsets=offsets,
                column_indices=csr_columns,
                segment_ids=ids,
                source_index=order,
                transpose_offsets=boundaries,
                transpose_order=inverse,
                num_rows=rows,
                num_edges=row_index.shape[0],
            )
        if column_index.device.type == "cpu":
            _validate_cpu_rows(column_index, columns)
            if (column_index[1:] < column_index[:-1]).any().item():
                raise ValueError("column_index must be nondecreasing")
        row_offsets, sorted_columns, ids, permutation = _build_row_metadata(
            row_index.to(dtype=torch.int64), column_index, rows, sort=True
        )
        positions = torch.arange(column_index.shape[0], device=column_index.device, dtype=torch.int64)
        assert permutation is not None
        inverse = torch.empty_like(positions).scatter_(0, permutation, positions)
        boundaries = torch.searchsorted(
            column_index.resolve_neg().contiguous(),
            torch.arange(columns + 1, device=column_index.device, dtype=torch.int64),
        )
        return cls(
            row_offsets=row_offsets,
            column_indices=sorted_columns,
            segment_ids=ids,
            source_index=permutation,
            transpose_offsets=boundaries,
            transpose_order=inverse,
            num_rows=rows,
            num_edges=row_index.shape[0],
        )

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> CSRGraph:
        r"""Move graph metadata to a device and preserve declared counts.

        Args:
            device: Destination for every metadata tensor.
            non_blocking: Request asynchronous copies where supported. CPU
                destinations always use blocking copies before content validation.

        Returns:
            A ``CSRGraph`` on the requested device, with the same row/edge counts.
            Copies follow ordinary ``Tensor.to`` behavior and may share tensors
            when no device change is needed.

        Raises:
            ValueError: Destination construction detects inconsistent metadata or
                invalid CPU contents.

        Notes:
            Destination construction applies the normal policy: CPU contents are
            validated; CUDA contents are not inspected. ``check_invariants`` is
            not propagated as a request to validate the destination.

        Examples:
            >>> import torch
            >>> from oops import CSRGraph
            >>> graph = CSRGraph(torch.tensor([0, 1]))
            >>> graph.to("cpu").row_offsets.tolist()
            [0, 1]
        """
        target = torch.device(device)
        copy_non_blocking = non_blocking and target.type != "cpu"
        transpose_offsets = self.transpose_offsets
        return CSRGraph(
            row_offsets=_offsets_to_device(self.row_offsets, target, copy_non_blocking),
            column_indices=_to_device(self.column_indices, target, copy_non_blocking),
            segment_ids=_to_device(self.segment_ids, target, copy_non_blocking),
            source_index=_to_device(self.source_index, target, copy_non_blocking),
            transpose_offsets=(
                None if transpose_offsets is None else _offsets_to_device(transpose_offsets, target, copy_non_blocking)
            ),
            transpose_order=_to_device(self.transpose_order, target, copy_non_blocking),
            num_rows=self.num_rows,
            num_edges=self.num_edges,
        )


def regular_csr_graph(
    num_rows: int,
    fanout: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.long,
) -> CSRGraph:
    r"""Build CSR metadata with the same edge count in every row.

    Args:
        num_rows: Non-negative row count.
        fanout: Non-negative number of edges per row.
        device: Metadata device; None follows PyTorch's default device.
        dtype: Offset and row-id dtype, either torch.int32 or torch.int64.

    Returns:
        A ``CSRGraph`` with offsets at successive multiples of ``fanout`` and
        edge-aligned segment ids. Its edge count is ``num_rows * fanout``.

    Raises:
        ValueError: Counts or index dtype are invalid, or requested int32
            offsets cannot represent the terminal edge count.

    Notes:
        Empty rows and graphs are valid metadata, even when an individual
        operator requires non-empty edge storage. CUDA construction does not
        synchronize metadata contents with the host.

    Examples:
        >>> from oops import regular_csr_graph
        >>> graph = regular_csr_graph(2, 3)
        >>> graph.row_offsets.tolist()
        [0, 3, 6]
    """
    if dtype not in _INDEX_DTYPES:
        raise ValueError("dtype must be torch.int32 or torch.int64")
    rows = require_integer(num_rows, "num_rows")
    degree = require_integer(fanout, "fanout")
    require_shape(rows >= 0, "num_rows must be non-negative")
    require_shape(degree >= 0, "fanout must be non-negative")
    edges = rows * degree
    if dtype == torch.int32:
        require_shape(edges <= INT32_MAX, "int32 row_offsets cannot represent num_rows * fanout; use torch.int64")

    if statically_known_true(edges == 0):
        row_offsets = torch.zeros(1, device=device, dtype=dtype).expand(rows + 1)
        segment_ids = torch.empty(0, device=device, dtype=dtype)
    else:
        row_offsets = torch.arange(rows + 1, device=device, dtype=dtype) * degree
        segment_ids = torch.repeat_interleave(torch.arange(rows, device=device, dtype=dtype), degree, output_size=edges)
    return CSRGraph(
        row_offsets=row_offsets,
        segment_ids=segment_ids,
        num_rows=rows,
        num_edges=edges,
    )


def validate_csr_metadata(
    row_offsets: Tensor,
    *,
    num_edges: int | None = None,
    segment_ids: Tensor | None = None,
    destination_index: Tensor | None = None,
    num_nodes: int | None = None,
) -> None:
    r"""Validate CSR coverage, cached row ids, and optional destination bounds.

    Args:
        row_offsets: Int32/int64 row boundaries shaped ``(N + 1,)``.
        num_edges: Expected edge count ``E``. Defaults first to the length of
            supplied ``segment_ids``, then to supplied ``destination_index``, otherwise
            to the terminal offset.
        segment_ids: Optional same-device int32/int64 row ids shaped ``(E,)``,
            checked for exact agreement with the offsets.
        destination_index: Optional same-device int32/int64 destination ids shaped
            ``(E,)``, checked against ``num_nodes``.
        num_nodes: Non-negative destination node count, required with
            ``destination_index``.

    Returns:
        None when all requested invariants hold: offsets begin at zero, are
        non-decreasing, lie in ``[0, E]``, and end at ``E``; cached row ids
        place each edge in exactly its offset interval; destination ids lie
        in ``[0, num_nodes)``.

    Raises:
        TypeError: An index operand is not a torch tensor.
        ValueError: Tensor metadata or a requested invariant is invalid.
            Content errors identify the violated clause and offending values.

    Notes:
        An independent edge count is needed to validate terminal coverage;
        inferring ``E`` from the terminal offset makes that check vacuous.
        CUDA validation synchronizes with the host. This function is not
        full-graph traceable. Sparse operator calls do not inspect CUDA contents;
        validate untrusted metadata at construction. Invalid contents remain
        outside those operators' numerical contract and are not guaranteed to
        raise there.

    Examples:
        >>> import torch
        >>> from oops import validate_csr_metadata
        >>> offsets = torch.tensor([0, 2, 3])
        >>> row_ids = torch.tensor([0, 0, 1])
        >>> validate_csr_metadata(offsets, num_edges=3, segment_ids=row_ids)
    """
    _check_index_tensor(row_offsets, "row_offsets")
    if row_offsets.dim() != 1:
        raise ValueError("row_offsets must have shape (num_rows + 1,)")
    if row_offsets.numel() == 0:
        raise ValueError("row_offsets must contain at least one offset")
    if segment_ids is not None:
        _check_index_tensor(segment_ids, "segment_ids")
        if segment_ids.dim() != 1:
            raise ValueError("segment_ids must have shape (num_edges,)")
        if segment_ids.device != row_offsets.device:
            raise ValueError("segment_ids must be on the same device as row_offsets")
    if destination_index is not None:
        _check_index_tensor(destination_index, "destination_index")
        if destination_index.dim() != 1:
            raise ValueError("destination_index must have shape (num_edges,)")
        if destination_index.device != row_offsets.device:
            raise ValueError("destination_index must be on the same device as row_offsets")
        if num_nodes is None:
            raise ValueError("num_nodes is required when destination_index is provided")

    num_rows = int(row_offsets.numel()) - 1
    nodes = None if num_nodes is None else require_integer(num_nodes, "num_nodes")
    if nodes is not None and nodes < 0:
        raise ValueError("num_nodes must be non-negative")
    edges: int | None = None
    if num_edges is not None:
        edges = require_integer(num_edges, "num_edges")
    elif segment_ids is not None:
        edges = int(segment_ids.shape[0])
    elif destination_index is not None:
        edges = int(destination_index.shape[0])
    if edges is not None and edges < 0:
        raise ValueError("num_edges must be non-negative")
    if edges is not None and segment_ids is not None and int(segment_ids.shape[0]) != edges:
        raise ValueError(f"segment_ids length must match num_edges ({edges}), got {int(segment_ids.shape[0])}")
    if edges is not None and destination_index is not None and int(destination_index.shape[0]) != edges:
        raise ValueError(
            f"destination_index length must match num_edges ({edges}), got {int(destination_index.shape[0])}"
        )

    if (
        row_offsets.layout is torch.strided
        and row_offsets.stride(0) == 0
        and all(
            tensor is None or tensor.numel() == 0 or tensor.layout is torch.strided
            for tensor in (segment_ids, destination_index)
        )
    ):
        # A repeated boundary is valid only for a zero-edge graph.
        stats = _csr_clause_stats(row_offsets[:1].to(dtype=torch.long), 0, None, None)
    elif segment_ids is None or segment_ids.numel() == 0:
        stats = _csr_clause_stats(row_offsets.resolve_neg(), num_rows, segment_ids, destination_index)
    else:
        stats = _csr_clause_stats(row_offsets.to(dtype=torch.long), num_rows, segment_ids, destination_index)
    (
        first,
        last,
        low_index,
        low_value,
        high_index,
        high_value,
        has_decrease,
        decrease_index,
        decrease_left,
        decrease_right,
        has_misplaced_id,
        misplaced_index,
        misplaced_value,
        misplaced_start,
        misplaced_stop,
        low_dst_index,
        low_dst_value,
        high_dst_index,
        high_dst_value,
    ) = (int(value) for value in stats.tolist())
    if edges is None:
        edges = last

    if first != 0:
        raise ValueError(f"row_offsets must start at zero, got row_offsets[0] = {first}")
    # A negative offset also decreases; report its range violation first.
    if low_value < 0:
        raise ValueError(f"every row_offset must lie in [0, {edges}], got row_offsets[{low_index}] = {low_value}")
    if has_decrease:
        raise ValueError(
            "row_offsets must be monotonically non-decreasing, got "
            f"row_offsets[{decrease_index}] = {decrease_left} > "
            f"row_offsets[{decrease_index + 1}] = {decrease_right}"
        )
    if high_value > edges:
        raise ValueError(f"every row_offset must lie in [0, {edges}], got row_offsets[{high_index}] = {high_value}")
    if last != edges:
        raise ValueError(f"row_offsets[-1] must equal num_edges ({edges}), got {last}")
    if has_misplaced_id:
        if misplaced_value < 0 or misplaced_value >= num_rows:
            raise ValueError(
                f"segment_ids must match row_offsets, got segment_ids[{misplaced_index}] = "
                f"{misplaced_value}, which is outside [0, {num_rows})"
            )
        raise ValueError(
            f"segment_ids must match row_offsets, got segment_ids[{misplaced_index}] = "
            f"{misplaced_value}, whose edges are row_offsets[{misplaced_value}] = "
            f"{misplaced_start} through {misplaced_stop}"
        )
    if destination_index is not None and destination_index.numel() > 0:
        assert nodes is not None
        if low_dst_value < 0:
            raise ValueError(
                f"every destination_index must lie in [0, {nodes}), got "
                f"destination_index[{low_dst_index}] = {low_dst_value}"
            )
        if high_dst_value >= nodes:
            raise ValueError(
                f"every destination_index must lie in [0, {nodes}), got "
                f"destination_index[{high_dst_index}] = {high_dst_value}"
            )


def _csr_clause_stats(
    offsets: Tensor,
    num_rows: int,
    segment_ids: Tensor | None,
    destination_index: Tensor | None,
) -> Tensor:
    device = offsets.device
    zero = torch.zeros(1, device=device, dtype=torch.long)
    low_index = offsets.argmin().reshape(1)
    high_index = offsets.argmax().reshape(1)

    if num_rows > 0:
        decreasing = offsets[1:] < offsets[:-1]
        has_decrease, decrease_index = decreasing.max(dim=0, keepdim=True)
        decrease_left = offsets.index_select(0, decrease_index)
        decrease_right = offsets.index_select(0, decrease_index + 1)
    else:
        has_decrease, decrease_index, decrease_left, decrease_right = zero, zero, zero, zero

    if segment_ids is None or segment_ids.numel() == 0 or num_rows == 0:
        has_misplaced_id, misplaced_index = zero, zero
        misplaced_value, misplaced_start, misplaced_stop = zero, zero, zero
    else:
        ids = segment_ids.to(dtype=torch.long)
        row = ids.clamp(0, num_rows - 1)
        start = offsets.index_select(0, row)
        stop = offsets.index_select(0, row + 1)
        edge = torch.arange(ids.numel(), device=device, dtype=torch.long)
        misplaced = (ids < 0) | (ids >= num_rows) | (edge < start) | (edge >= stop)
        has_misplaced_id, misplaced_index = misplaced.max(dim=0, keepdim=True)
        misplaced_value = ids.index_select(0, misplaced_index)
        misplaced_start = start.index_select(0, misplaced_index)
        misplaced_stop = stop.index_select(0, misplaced_index)

    if destination_index is None or destination_index.numel() == 0:
        low_dst_index, low_dst_value = zero, zero
        high_dst_index, high_dst_value = zero, zero
    else:
        dst = resolve_neg_for_layout(destination_index)
        low_dst_value, low_dst_index = dst.min(dim=0, keepdim=True)
        high_dst_value, high_dst_index = dst.max(dim=0, keepdim=True)

    stats = (
        offsets[:1],
        offsets[-1:],
        low_index,
        offsets.index_select(0, low_index),
        high_index,
        offsets.index_select(0, high_index),
        has_decrease,
        decrease_index,
        decrease_left,
        decrease_right,
        has_misplaced_id,
        misplaced_index,
        misplaced_value,
        misplaced_start,
        misplaced_stop,
        low_dst_index,
        low_dst_value,
        high_dst_index,
        high_dst_value,
    )
    return torch.cat([value.to(dtype=torch.long) for value in stats])


def _check_index_tensor(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype not in _INDEX_DTYPES:
        raise ValueError(f"{name} must be an int32 or int64 tensor")


def _row_boundaries(row_index: Tensor, num_rows: int, dtype: torch.dtype) -> Tensor:
    if row_index.is_cuda:
        return _launch_sorted_row_boundaries(row_index, num_rows, dtype)
    row_index = row_index.to(dtype=torch.long)
    buckets = torch.zeros(num_rows + 1, device=row_index.device, dtype=torch.long)
    buckets[1:].scatter_add_(0, row_index, torch.ones_like(row_index))
    return buckets.cumsum(0, dtype=dtype)


def _build_row_metadata(
    row_index: Tensor, column_index: Tensor | None, rows: int, *, sort: bool
) -> tuple[Tensor, Tensor | None, Tensor, Tensor | None]:
    if row_index.device.type == "cpu":
        _validate_cpu_rows(row_index, rows)
        if not sort and (row_index[1:] < row_index[:-1]).any().item():
            raise ValueError("row_index must be sorted when sort=False")

    compiling_cuda = row_index.is_cuda and is_compiling()
    ordered_rows = resolve_neg_for_layout(row_index) if compiling_cuda else row_index
    order = None
    if sort:
        ordered_rows, order = stable_index_vector_sort(ordered_rows)
        if column_index is not None:
            if compiling_cuda:
                column_index = resolve_neg_for_layout(column_index)
            if column_index.is_cuda:
                column_index = _permute_vector_cuda(column_index, order)
            else:
                column_index = column_index.index_select(0, order)

    edge_count = row_index.shape[0]
    offset_dtype = (
        torch.int32 if row_index.dtype == torch.int32 and guard_or_false(edge_count <= INT32_MAX) else torch.int64
    )
    row_offsets = _row_boundaries(ordered_rows, rows, offset_dtype)
    segment_ids = ordered_rows if sort else row_index
    return row_offsets, column_index, segment_ids, order


def _infer_rows_from_edges(row_index: Tensor, num_rows: int | None, *, name: str = "num_rows") -> int:
    if num_rows is not None:
        rows = require_integer(num_rows, name)
        require_shape(rows >= 0, f"{name} must be non-negative")
        return rows
    if row_index.numel() == 0:
        return 0
    return int(row_index.max().item()) + 1


def _validate_cpu_rows(row_index: Tensor, num_rows: int) -> None:
    if row_index.numel() == 0:
        return
    minimum, maximum = torch.aminmax(row_index)
    if minimum.item() < 0:
        raise ValueError("row_index must be non-negative")
    if maximum.item() >= num_rows:
        raise ValueError("row_index entries must be smaller than num_rows")


def _to_device(tensor: Tensor | None, device: torch.device | str, non_blocking: bool) -> Tensor | None:
    return None if tensor is None else tensor.to(device=device, non_blocking=non_blocking)


def _offsets_to_device(offsets: Tensor, device: torch.device, non_blocking: bool) -> Tensor:
    if offsets.device != device and offsets.layout is torch.strided and statically_known_true(offsets.stride(0) == 0):
        return offsets[:1].to(device=device, non_blocking=non_blocking).expand(offsets.shape)
    return offsets.to(device=device, non_blocking=non_blocking)
