# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch

from oops import CSRGraph, regular_csr_graph, validate_csr_metadata

_INDEX_DTYPES = (torch.int32, torch.int64)


class TestCSRGraph:
    @pytest.mark.parametrize("dtype", _INDEX_DTYPES)
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=["device"])
    @pytest.mark.parametrize("kind", ("offsets", "sorted_edges", "unsorted_edges", "regular", "empty_regular"))
    def test_graph_construction(self, kind, dtype, device):
        if kind in ("regular", "empty_regular"):
            fanout = 3 if kind == "regular" else 0
            graph = regular_csr_graph(4, fanout, device=device, dtype=dtype)
            expected = torch.arange(5, device=device, dtype=dtype) * fanout
            assert graph.num_rows == 4 and graph.num_edges == 4 * fanout
            torch.testing.assert_close(graph.row_offsets, expected)
            return
        if kind == "offsets":
            offsets = torch.tensor([0, 2, 2, 5], device=device, dtype=dtype)
            columns = torch.tensor([5, 6, 2, 3, 4], device=device, dtype=dtype)
            graph = CSRGraph.from_row_offsets(offsets, column_indices=columns)
            expected_offsets, expected_columns = offsets, columns
        else:
            sort = kind == "unsorted_edges"
            rows = torch.tensor([2, 0, 1, 0, 2] if sort else [0, 0, 1, 2, 2], device=device, dtype=dtype)
            columns = torch.tensor([1, 2, 3, 4, 5], device=device, dtype=dtype)
            graph = CSRGraph.from_edges(rows, column_index=columns, num_rows=4, sort=sort)
            expected_offsets = torch.tensor([0, 2, 3, 5, 5], device=device, dtype=dtype)
            expected_columns = torch.tensor([2, 4, 3, 1, 5] if sort else [1, 2, 3, 4, 5], device=device, dtype=dtype)
            expected_ids = torch.tensor([0, 0, 1, 2, 2], device=device, dtype=dtype)
            torch.testing.assert_close(graph.segment_ids, expected_ids)
        torch.testing.assert_close(graph.row_offsets, expected_offsets)
        torch.testing.assert_close(graph.column_indices, expected_columns)
        validate_csr_metadata(
            graph.row_offsets,
            num_edges=5,
            segment_ids=graph.segment_ids,
            destination_index=graph.column_indices,
            num_nodes=7,
        )

    @pytest.mark.parametrize("dtype", _INDEX_DTYPES)
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=["device"])
    @pytest.mark.parametrize("kind", ("duplicate", "empty", "empty_axes"))
    def test_column_sorted_edges(self, kind, dtype, device):
        rows = torch.tensor([2, 0, 0, 1, 2], dtype=dtype)
        columns = torch.tensor([0, 0, 0, 2, 3], dtype=dtype)
        row_count, column_count = 4, 5
        if kind != "duplicate":
            rows, columns = rows[:0], columns[:0]
            if kind == "empty_axes":
                row_count = column_count = 0
        graph = CSRGraph.from_column_sorted_edges(
            rows.to(device), column_index=columns.to(device), num_rows=row_count, num_columns=column_count
        ).to("cpu")
        torch.testing.assert_close(graph.source_index, rows.argsort(stable=True))
        csr_rows = torch.repeat_interleave(torch.arange(row_count), graph.row_offsets.diff().long())
        expected_rows = rows[graph.source_index].long()
        torch.testing.assert_close(csr_rows, expected_rows)
        torch.testing.assert_close(graph.segment_ids.long(), expected_rows)
        torch.testing.assert_close(graph.column_indices, columns[graph.source_index])
        transpose_columns = torch.repeat_interleave(torch.arange(column_count), graph.transpose_offsets.diff().long())
        torch.testing.assert_close(graph.column_indices[graph.transpose_order].long(), transpose_columns)

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("dtype", _INDEX_DTYPES)
    def test_compile(self, cuda, dtype):
        def build(rows, columns):
            graph = CSRGraph.from_column_sorted_edges(rows, columns, num_rows=4, num_columns=5)
            return graph.row_offsets, graph.column_indices, graph.transpose_offsets, graph.transpose_order

        compiled = torch.compile(build, fullgraph=True, dynamic=True)
        rows = torch.tensor([2, 0, 0, 1, 2], device=cuda, dtype=dtype)
        columns = torch.tensor([0, 0, 0, 2, 3], device=cuda, dtype=dtype)
        for count in (3, 5, 0):
            actual = compiled(rows[:count], columns[:count])
            expected = build(rows[:count].cpu(), columns[:count].cpu())
            for tensor, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(tensor.cpu(), reference)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=["device"])
    def test_metadata_validation(self, device):
        offsets = torch.tensor([0, 2, 3], device=device)
        with pytest.raises(ValueError):
            validate_csr_metadata(torch.tensor([0, 2, 1, 3], device=device))
        with pytest.raises(ValueError, match="segment_ids"):
            validate_csr_metadata(offsets, segment_ids=torch.tensor([0, 1, 1], device=device))
        with pytest.raises(ValueError):
            validate_csr_metadata(offsets, destination_index=torch.tensor([1, 3, 0], device=device), num_nodes=3)
