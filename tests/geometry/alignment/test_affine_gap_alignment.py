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

from oops import affine_gap_alignment


def _reference_alignment(
    similarity: torch.Tensor,
    predicted_length: int,
    reference_length: int,
    gap: float,
) -> torch.Tensor:
    predicted_size, reference_size = similarity.shape
    active_predicted = max(0, min(predicted_size, int(predicted_length)))
    active_reference = max(0, min(reference_size, int(reference_length)))
    mapping = torch.full((reference_size,), -1, dtype=torch.int64)
    if active_predicted == 0 or active_reference == 0:
        return mapping

    work_dtype = similarity.dtype
    interior_gap = float(torch.tensor(gap, dtype=torch.float32).to(work_dtype).item())
    boundary = (torch.arange(max(active_predicted, active_reference) + 1, dtype=work_dtype) * gap).tolist()
    values = similarity[:active_predicted, :active_reference].tolist()
    negative_infinity = -float("inf")
    match_table = [[negative_infinity] * (active_reference + 1) for _ in range(active_predicted + 1)]
    gap_table = [[negative_infinity] * (active_reference + 1) for _ in range(active_predicted + 1)]
    routes = [[0] * active_reference for _ in range(active_predicted)]
    for row in range(active_predicted + 1):
        gap_table[row][0] = boundary[row]
    for column in range(active_reference + 1):
        gap_table[0][column] = boundary[column]

    for row in range(1, active_predicted + 1):
        for column in range(1, active_reference + 1):
            match_state = (
                max(match_table[row - 1][column - 1], gap_table[row - 1][column - 1]) + values[row - 1][column - 1]
            )
            open_left, open_up = (
                match_table[row][column - 1] + interior_gap,
                match_table[row - 1][column] + interior_gap,
            )
            left_state, up_state = max(open_left, gap_table[row][column - 1]), max(open_up, gap_table[row - 1][column])
            gap_left = left_state >= up_state
            gap_state = left_state if gap_left else up_state
            gap_from_match = (
                (open_left >= gap_table[row][column - 1]) if gap_left else (open_up >= gap_table[row - 1][column])
            )
            match_table[row][column], gap_table[row][column] = match_state, gap_state
            routes[row - 1][column - 1] = (
                int(match_state >= gap_state) | (int(gap_left) << 1) | (int(gap_from_match) << 2)
            )

    state, row, column = 0, active_predicted, active_reference
    while row > 0 and column > 0:
        route = routes[row - 1][column - 1]
        take_match = (state == 1) or (state == 0 and (route & 1) != 0)
        left = (route & 2) != 0
        if take_match:
            mapping[column - 1] = row - 1
        row -= int(take_match or not left)
        column -= int(take_match or left)
        state = 0 if take_match else (1 if (route & 4) != 0 else 2)
    return mapping


@pytest.mark.usefixtures("compiler_cache")
class TestAffineGapAlignment:
    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_alignment(self, cuda_sm80_plus, dtype):
        similarity = torch.zeros((2, 2, 4, 3), device=cuda_sm80_plus, dtype=dtype).transpose(-1, -2)
        predicted_length = torch.tensor([[2, 9], [-2, 1]], device=cuda_sm80_plus, dtype=torch.int32)
        reference_length = torch.tensor([[3, 2], [4, 0]], device=cuda_sm80_plus)
        expected = torch.tensor(
            [[[-1, 0, 1, -1], [1, 2, -1, -1]], [[-1, -1, -1, -1], [-1, -1, -1, -1]]], device=cuda_sm80_plus
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = affine_gap_alignment(similarity.requires_grad_(), predicted_length, reference_length, -0.6)
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    @pytest.mark.parametrize("batches", (2, 64))
    def test_long_traceback(self, cuda_sm80_plus, dtype, batches):
        similarity = torch.full((batches, 143, 157), -float("inf"), device=cuda_sm80_plus, dtype=dtype)
        diagonal = torch.arange(143, device=cuda_sm80_plus)
        starts = (torch.arange(batches, device=cuda_sm80_plus) % 2) * 5
        similarity[torch.arange(batches, device=cuda_sm80_plus)[:, None], diagonal, starts[:, None] + diagonal] = 1.0
        predicted_length = torch.where(starts == 0, 143, 118)
        reference_length = torch.where(starts == 0, 143, 123)
        matches = torch.arange(157, device=cuda_sm80_plus) - starts[:, None]
        expected = torch.where((matches >= 0) & (matches < predicted_length[:, None]), matches, -1)
        torch.testing.assert_close(affine_gap_alignment(similarity, predicted_length, reference_length, 0.0), expected)

    @pytest.mark.parametrize(("prefix", "transpose"), ((0, False), (61, False), (61, True)))
    def test_gap_extension(self, cuda_sm80_plus, prefix, transpose):
        tail = torch.tensor([[0.0, 0.0, 0.5], [0.75, 0.0, 0.0]])
        similarity = torch.full((prefix + 2, prefix + 3), -float("inf"), device=cuda_sm80_plus, dtype=torch.float32)
        diagonal = torch.arange(prefix, device=cuda_sm80_plus)
        similarity[diagonal, diagonal] = 8.0
        similarity[prefix:, prefix:] = tail.to(device=cuda_sm80_plus)
        if transpose:
            similarity, tail = similarity.mT, tail.mT
        reference_tail = _reference_alignment(tail, *tail.shape, -0.5).to(device=cuda_sm80_plus)
        expected = torch.cat((diagonal, torch.where(reference_tail >= 0, reference_tail + prefix, reference_tail)))
        predicted_length, reference_length = (torch.tensor(size, device=cuda_sm80_plus) for size in similarity.shape)
        torch.testing.assert_close(affine_gap_alignment(similarity, predicted_length, reference_length, -0.5), expected)

    @pytest.mark.parametrize(
        ("dtype", "batches", "predicted_size", "reference_size", "negative"),
        (
            (torch.float32, 3, 135, 149, True),
            (torch.float64, 3, 135, 149, True),
            (torch.float32, 2, 1125, 197, False),
            (torch.float32, 520, 68, 74, False),
        ),
    )
    def test_random_batches(
        self, cuda_sm80_plus, logical_negative_view, dtype, batches, predicted_size, reference_size, negative
    ):
        generator = torch.Generator().manual_seed(2026 + batches)
        gap = -0.6 if negative else -0.5
        if negative:
            similarity_cpu = torch.randn(batches, predicted_size, reference_size, generator=generator, dtype=dtype)
        else:
            similarity_cpu = torch.randint(-2, 3, (batches, predicted_size, reference_size), generator=generator).to(
                dtype
            )
        predicted_length_cpu = torch.randint(0, predicted_size + 1, (batches,), generator=generator, dtype=torch.int32)
        reference_length_cpu = torch.randint(0, reference_size + 1, (batches,), generator=generator, dtype=torch.int64)
        expected = torch.stack(
            [
                _reference_alignment(similarity_cpu[i], predicted_length_cpu[i], reference_length_cpu[i], gap)
                for i in range(batches)
            ]
        )
        similarity = similarity_cpu.to(cuda_sm80_plus)
        predicted_length = predicted_length_cpu.to(cuda_sm80_plus)
        reference_length = reference_length_cpu.to(cuda_sm80_plus)
        if negative:
            similarity = logical_negative_view(similarity.flip(-1)).flip(-1)
            predicted_length, reference_length = logical_negative_view(predicted_length), logical_negative_view(
                reference_length
            )
        torch.testing.assert_close(
            affine_gap_alignment(similarity, predicted_length, reference_length, gap).cpu(), expected
        )

    def test_compile(self, cuda_sm80_plus):
        compiled = torch.compile(affine_gap_alignment, fullgraph=True, dynamic=True)
        for size in (4, 7, 0):
            similarity, length = torch.eye(size, device=cuda_sm80_plus, requires_grad=True), torch.tensor(
                size, device=cuda_sm80_plus
            )
            actual = compiled(similarity, length, length, 0.0)
            assert not actual.requires_grad
            torch.testing.assert_close(actual, torch.arange(size, device=cuda_sm80_plus))

    def test_cuda_graph(self, cuda_sm80_plus):
        generator = torch.Generator().manual_seed(777)
        similarity = torch.randn(4, 130, 140, generator=generator, dtype=torch.float32).to(cuda_sm80_plus)
        predicted_length = torch.tensor([130, 96, 65, 33], device=cuda_sm80_plus, dtype=torch.int32)
        reference_length = torch.tensor([140, 100, 70, 40], device=cuda_sm80_plus, dtype=torch.int32)
        stream = torch.cuda.Stream(device=cuda_sm80_plus)
        with torch.cuda.stream(stream):
            affine_gap_alignment(similarity, predicted_length, reference_length, -0.55)
        torch.cuda.current_stream(cuda_sm80_plus).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            mapping = affine_gap_alignment(similarity, predicted_length, reference_length, -0.55)
        for lengths in (None, ([18, 0, 130, 80], [25, 90, 140, 95])):
            if lengths is not None:
                similarity.copy_(torch.randn(4, 130, 140, generator=generator))
                predicted_length.copy_(torch.tensor(lengths[0], dtype=torch.int32))
                reference_length.copy_(torch.tensor(lengths[1], dtype=torch.int32))
            graph.replay()
            expected = torch.stack(
                [
                    _reference_alignment(similarity[i].cpu(), predicted_length[i], reference_length[i], -0.55)
                    for i in range(4)
                ]
            )
            torch.testing.assert_close(mapping.cpu(), expected)

    def test_invalid_inputs(self, cuda_sm80_plus):
        similarity = torch.empty((2, 4, 3), device=cuda_sm80_plus)
        length = torch.full((2,), 3, device=cuda_sm80_plus)
        with pytest.raises(ValueError, match="float32 range"):
            affine_gap_alignment(similarity, length, length, float("nan"))
