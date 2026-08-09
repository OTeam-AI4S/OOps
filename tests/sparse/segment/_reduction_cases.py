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

from oops import CSRGraph

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def reduction_case(cuda, dtype, lengths, tail, *, index_dtype=torch.int64, strided=False):
    torch.manual_seed(6)
    values = torch.randn(sum(lengths), *tail, device=cuda, dtype=dtype)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=cuda, dtype=index_dtype)
    if strided:
        values = torch.stack((values, torch.randn_like(values)), dim=-1)[..., 0]
        offsets = torch.stack((offsets, torch.full_like(offsets, -1)), dim=-1)[:, 0]
    return values, offsets


class SegmentReductionChecks:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
    @pytest.mark.parametrize(
        "lengths,tail,metadata,strided",
        [
            ((0, 3, 0, 8), (2, 3), "offsets", False),
            ((0, 2, 5), (3,), "segments", False),
            ((2, 0, 3), (4,), "graph", True),
            ((0, 0), (3,), "offsets", False),
        ],
    )
    def test_forward_and_backward(self, cuda, dtype, index_dtype, lengths, tail, metadata, strided, tolerance):
        values, offsets = reduction_case(cuda, dtype, lengths, tail, index_dtype=index_dtype, strided=strided)
        values.requires_grad_()
        reference_values = values.detach().double().requires_grad_()
        segment_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=cuda, dtype=index_dtype),
            torch.tensor(lengths, device=cuda, dtype=index_dtype),
        )
        descriptor = CSRGraph.from_row_offsets(offsets, segment_ids=segment_ids) if metadata == "graph" else offsets
        kwargs = {"segment_ids": segment_ids} if metadata == "segments" else {}

        actual = self.operator(values, descriptor, num_segments=len(lengths) + 2, **kwargs)
        expected = self.reference(reference_values, lengths)
        torch.testing.assert_close(actual.double(), expected, **tolerance(dtype))

        upstream = torch.randn_like(actual)
        (gradient,) = torch.autograd.grad(actual, values, upstream)
        (expected_gradient,) = torch.autograd.grad(expected, reference_values, upstream.double())
        torch.testing.assert_close(gradient.double(), expected_gradient, **tolerance(dtype))

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_higher_order_backward(self, cuda, dtype, tolerance):
        lengths = (0, 3, 5)
        values, offsets = reduction_case(cuda, dtype, lengths, (3,))
        values.requires_grad_()
        reference_values = values.detach().double().requires_grad_()
        output = self.operator(values, offsets, num_segments=len(lengths) + 2)
        reference = self.reference(reference_values, lengths)
        upstream = torch.randn_like(output, requires_grad=True)
        reference_upstream = upstream.detach().double().requires_grad_()
        (actual_grad,) = torch.autograd.grad(output, values, upstream, create_graph=True)
        (expected_grad,) = torch.autograd.grad(reference, reference_values, reference_upstream, create_graph=True)
        direction = torch.randn_like(values)
        (actual_second,) = torch.autograd.grad(actual_grad, upstream, direction)
        (expected_second,) = torch.autograd.grad(expected_grad, reference_upstream, direction.double())
        torch.testing.assert_close(actual_second.double(), expected_second, **tolerance(dtype))

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
    def test_compile(self, cuda, dtype, tolerance):
        operation = torch.compile(self.operator, fullgraph=True, dynamic=True)
        for lengths in ((0, 3, 0, 8), (1, 0, 9)):
            values, offsets = reduction_case(cuda, dtype, lengths, (2, 3))
            values.requires_grad_()
            reference_values = values.detach().double().requires_grad_()
            actual = operation(values, offsets, num_segments=len(lengths) + 2)
            expected = self.reference(reference_values, lengths)
            torch.testing.assert_close(actual.double(), expected, **tolerance(dtype))
            upstream = torch.randn_like(actual)
            (gradient,) = torch.autograd.grad(actual, values, upstream)
            (expected_gradient,) = torch.autograd.grad(expected, reference_values, upstream.double())
            torch.testing.assert_close(gradient.double(), expected_gradient, **tolerance(dtype))
