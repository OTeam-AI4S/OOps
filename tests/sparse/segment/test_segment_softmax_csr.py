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

from oops import CSRGraph, segment_softmax_csr

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _case(cuda, dtype, lengths, tail, values_kind="finite", index_dtype=torch.int64):
    torch.manual_seed(6)
    values = torch.randn(sum(lengths), *tail, device=cuda, dtype=dtype)
    if values_kind == "masked_prefix":
        values[: values.shape[0] // 2] = -torch.inf
    elif values_kind == "all_masked":
        values.fill_(-torch.inf)
    elif values_kind == "nonfinite":
        values[0] = torch.inf
        values[-1] = torch.nan
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=cuda, dtype=index_dtype)
    if values_kind == "strided":
        values = torch.stack((values, torch.randn_like(values)), dim=-1)[..., 0]
        offsets = torch.stack((offsets, torch.full_like(offsets, -1)), dim=-1)[:, 0]
    return values, offsets


def _reference(values, lengths):
    if not sum(lengths):
        return values.clone()
    return torch.cat([part.softmax(0) for part in values.split(lengths)])


class TestSegmentSoftmaxCSR:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
    @pytest.mark.parametrize(
        "lengths,metadata,values_kind",
        [
            ((0, 1, 17, 129), "offsets", "finite"),
            ((0, 2, 5), "segments", "finite"),
            ((2, 0, 3), "graph", "strided"),
            ((33,), "offsets", "masked_prefix"),
            ((17,), "offsets", "all_masked"),
            ((17,), "offsets", "nonfinite"),
            ((0, 0), "offsets", "finite"),
        ],
    )
    def test_forward_and_backward(self, cuda, dtype, index_dtype, lengths, metadata, values_kind, tolerance):
        values, offsets = _case(cuda, dtype, lengths, (3,), values_kind, index_dtype=index_dtype)
        values.requires_grad_()
        reference_values = values.detach().double().requires_grad_()
        segment_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=cuda, dtype=index_dtype),
            torch.tensor(lengths, device=cuda, dtype=index_dtype),
        )
        descriptor = CSRGraph.from_row_offsets(offsets, segment_ids=segment_ids) if metadata == "graph" else offsets
        kwargs = {"segment_ids": segment_ids} if metadata == "segments" else {}

        actual = segment_softmax_csr(values, descriptor, **kwargs)
        expected = _reference(reference_values, lengths)
        torch.testing.assert_close(actual.double(), expected, equal_nan=True, **tolerance(dtype))

        if values_kind not in ("all_masked", "nonfinite"):
            upstream = torch.randn_like(actual)
            (gradient,) = torch.autograd.grad(actual, values, upstream)
            (expected_gradient,) = torch.autograd.grad(expected, reference_values, upstream.double())
            torch.testing.assert_close(gradient.double(), expected_gradient, **tolerance(dtype))

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_higher_order_backward(self, cuda, dtype, tolerance):
        lengths = (1, 6, 10)
        values, offsets = _case(cuda, dtype, lengths, (3,))
        values.requires_grad_()
        reference_values = values.detach().double().requires_grad_()
        output = segment_softmax_csr(values, offsets)
        reference = _reference(reference_values, lengths)
        upstream = torch.randn_like(output)
        (first,) = torch.autograd.grad(output, values, upstream, create_graph=True)
        (ref_first,) = torch.autograd.grad(reference, reference_values, upstream.double(), create_graph=True)
        direction = torch.randn_like(values)
        (second,) = torch.autograd.grad(first, values, direction)
        (ref_second,) = torch.autograd.grad(ref_first, reference_values, direction.double())
        torch.testing.assert_close(second.double(), ref_second, **tolerance(dtype))

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
    def test_compile(self, cuda, dtype, tolerance):
        operation = torch.compile(segment_softmax_csr, fullgraph=True, dynamic=True)
        for lengths in ((0, 3, 0, 8), (1, 0, 9)):
            values, offsets = _case(cuda, dtype, lengths, (2, 3), "strided")
            values.requires_grad_()
            reference_values = values.detach().double().requires_grad_()
            actual = operation(values, offsets)
            expected = _reference(reference_values, lengths)
            torch.testing.assert_close(actual.double(), expected, **tolerance(dtype))
            upstream = torch.randn_like(actual)
            (gradient,) = torch.autograd.grad(actual, values, upstream)
            (expected_gradient,) = torch.autograd.grad(expected, reference_values, upstream.double())
            torch.testing.assert_close(gradient.double(), expected_gradient, **tolerance(dtype))
