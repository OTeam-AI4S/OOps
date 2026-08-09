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

import pytest
import torch

from oops import CSRGraph, regular_csr_graph, validate_csr_metadata


class TestCSRGraph:

    @pytest.mark.parametrize(
        ("kind", "device"),
        [
            ("offsets", "cpu"),
            ("offsets", "cuda"),
            ("sorted_edges", "cpu"),
            ("sorted_edges", "cuda"),
            ("unsorted_edges", "cpu"),
            ("unsorted_edges", "cuda"),
            ("move", "cuda"),
            ("regular", "cpu"),
            ("empty_regular", "cpu"),
        ],
    )
    def test_forward(self, kind, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if kind in ("regular", "empty_regular"):
            fanout = 3 if kind == "regular" else 0
            graph = regular_csr_graph(4, fanout, dtype=torch.int32)
            expected = torch.arange(5, dtype=torch.int32) * fanout
            assert graph.num_rows == 4 and graph.num_edges == 4 * fanout
            torch.testing.assert_close(graph.row_offsets, expected)
            return
        if kind == "offsets":
            offsets = torch.tensor([0, 2, 2, 5], device=device, dtype=torch.int32)
            columns = torch.tensor([5, 6, 2, 3, 4], device=device, dtype=torch.int32)
            graph = CSRGraph.from_row_offsets(offsets, column_indices=columns)
            expected_offsets = offsets
            expected_columns = columns
        else:
            rows = torch.tensor(
                [2, 0, 1, 0, 2] if kind in ("unsorted_edges", "move") else [0, 0, 1, 2, 2],
                device="cpu" if kind == "move" else device,
                dtype=torch.int32 if kind == "sorted_edges" else torch.int64,
            )
            columns = torch.tensor([1, 2, 3, 4, 5], device=rows.device)
            sort = kind in ("unsorted_edges", "move")
            graph = CSRGraph.from_edges(rows, columns, num_rows=4, sort=sort)
            if kind == "move":
                graph = graph.to(device)
            expected_offsets = torch.tensor([0, 2, 3, 5, 5], device=device, dtype=rows.dtype)
            expected_columns = torch.tensor([2, 4, 3, 1, 5] if sort else [1, 2, 3, 4, 5], device=device)
            expected_ids = torch.tensor([0, 0, 1, 2, 2], device=device, dtype=rows.dtype)
            torch.testing.assert_close(graph.segment_ids, expected_ids)
        torch.testing.assert_close(graph.row_offsets, expected_offsets)
        torch.testing.assert_close(graph.column_indices, expected_columns)
        assert graph.row_offsets.device.type == device
        validate_csr_metadata(graph.row_offsets, num_edges=5, segment_ids=graph.segment_ids)

    @pytest.mark.parametrize("kind", ["scalar", "not-a-tensor"])
    def test_edge_field_type(self, cuda, kind):
        offsets = torch.tensor([0, 1], device=cuda)
        column = offsets[0] if kind == "scalar" else [0]
        with pytest.raises(ValueError if kind == "scalar" else TypeError, match="column_indices"):
            CSRGraph(offsets, column_indices=column)

    @pytest.mark.parametrize("kind", ["offsets", "regular"])
    def test_compiled_symbolic_counts(self, cuda, kind):
        def counts(offsets, columns, row_mask, edge_mask):
            if kind == "regular":
                graph = regular_csr_graph(
                    offsets[row_mask].numel() - 1, columns[edge_mask].numel(), device=offsets.device, dtype=torch.int32
                )
                return graph.row_offsets, graph.segment_ids
            graph = CSRGraph.from_row_offsets(offsets[row_mask], columns[edge_mask])
            return offsets.new_zeros((graph.num_rows, graph.num_edges))

        rows = torch.arange(6, device=cuda)
        edges = torch.arange(5, device=cuda)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            compiled = torch.compile(counts, fullgraph=True, dynamic=True)
            layouts = ((3, 3), (5, 2), (1, 0), (0, 0))
            for row_count, edge_count in (*layouts, (0, 2)) if kind == "regular" else layouts:
                actual = compiled(rows.clamp(max=edge_count), edges, rows <= row_count, edges < edge_count)
                if kind == "offsets":
                    assert actual.shape == (row_count, edge_count)
                else:
                    offsets = torch.arange(row_count + 1, dtype=torch.int32, device=cuda) * edge_count
                    ids = torch.arange(row_count * edge_count, dtype=torch.int32, device=cuda) // max(edge_count, 1)
                    torch.testing.assert_close(actual, (offsets, ids))

    def test_compiled_edges(self, cuda):
        def graph_fields(rows, columns, take):
            graph = CSRGraph.from_edges(rows[take], columns[take], num_rows=4)
            return graph.row_offsets, graph.segment_ids, graph.column_indices, graph.source_index

        rows = torch.tensor([2, 0, 0, 1, 2], device=cuda)
        columns = torch.tensor([0, 0, 0, 2, 3], device=cuda, dtype=torch.int32)
        positions = torch.arange(rows.numel(), device=cuda)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            compiled = torch.compile(graph_fields, fullgraph=True, dynamic=True)
            for count in (3, 0, rows.numel()):
                take = positions < count
                actual = compiled(rows, columns, take)
                expected = graph_fields(rows.cpu(), columns.cpu(), take.cpu())
                for tensor, reference in zip(actual, expected, strict=True):
                    torch.testing.assert_close(tensor.cpu(), reference)

    @pytest.mark.parametrize(
        "case",
        [
            "offset_start",
            "offset_order",
            "segment_order",
            "destination_range",
            "columns",
            "edge_count",
            "int32_overflow",
            "num_rows",
            "fanout",
        ],
    )
    def test_contract(self, case):
        if case in ("num_rows", "fanout"):
            num_rows, fanout = (-0.5, 1) if case == "num_rows" else (2, 1.5)
            with pytest.raises(ValueError, match=rf"{case} must be an integer"):
                regular_csr_graph(num_rows, fanout)
            return
        if case == "int32_overflow":
            with pytest.raises(ValueError, match="int32"):
                regular_csr_graph(torch.iinfo(torch.int32).max, 2, dtype=torch.int32)
            return
        if case == "segment_order":
            offsets = torch.tensor([0, 2, 2, 4], dtype=torch.int32)
            ids = torch.tensor([0, 2, 1, 2], dtype=torch.int32)
            with pytest.raises(ValueError, match=r"got segment_ids\[1\] = 2"):
                validate_csr_metadata(offsets, segment_ids=ids)
            return
        if case == "destination_range":
            offsets = torch.tensor([0, 2, 3], dtype=torch.int32)
            destinations = torch._neg_view(torch.tensor([-1, -3, 0], dtype=torch.int32))
            with pytest.raises(ValueError, match=r"got destination_index\[1\] = 3"):
                validate_csr_metadata(offsets, destination_index=destinations, num_nodes=3)
            return
        if case == "offset_order":
            offsets = torch._neg_view(torch.tensor([0, -2, -1, -3, -2], dtype=torch.int32))
            with pytest.raises(ValueError, match=r"got row_offsets\[1\] = 2 > row_offsets\[2\] = 1"):
                validate_csr_metadata(offsets)
            return
        if case == "offset_start":
            offsets = torch.tensor([1, 2])
        else:
            offsets = torch.tensor([0, 2, 4])
        if case == "edge_count":
            with pytest.raises(ValueError):
                validate_csr_metadata(offsets, num_edges=3)
        else:
            columns = torch.arange(3 if case == "columns" else int(offsets[-1]))
            with pytest.raises(ValueError):
                CSRGraph.from_row_offsets(offsets, column_indices=columns)
