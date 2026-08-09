# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch

from oops import segment_sum_csr

from ._reduction_cases import DTYPES, SegmentReductionChecks, reduction_case


def _reference(values, lengths):
    rows = [part.sum(0) for part in values.split(lengths)]
    rows.extend((values[:0].sum(0),) * 2)
    return torch.stack(rows)


class TestSegmentSumCSR(SegmentReductionChecks):
    operator = staticmethod(segment_sum_csr)
    reference = staticmethod(_reference)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_ragged_segments(self, cuda, dtype, tolerance):
        lengths = (0, 1, 17, 137, 2053, 0)
        values, offsets = reduction_case(cuda, dtype, lengths, (5, 7))
        values.requires_grad_()
        reference_values = values.detach().double().requires_grad_()
        output = segment_sum_csr(values, offsets, num_segments=len(lengths) + 2)
        repeated = segment_sum_csr(values, offsets, num_segments=len(lengths) + 2)
        expected = _reference(reference_values, lengths)
        torch.testing.assert_close(output, repeated, rtol=0, atol=0)
        torch.testing.assert_close(output.double(), expected, **tolerance(dtype))
        empty_rows = [0, 5, 6, 7]
        assert torch.count_nonzero(output[empty_rows]) == 0
        upstream = torch.randn_like(output)
        (gradient,) = torch.autograd.grad(output, values, upstream)
        (expected_gradient,) = torch.autograd.grad(expected, reference_values, upstream.double())
        torch.testing.assert_close(gradient.double(), expected_gradient, **tolerance(dtype))

    def test_broadcast_features(self, cuda):
        lengths = (3, 0, 517)
        base, offsets = reduction_case(cuda, torch.float32, lengths, (3,), strided=True)
        base.requires_grad_()
        values = base[:, None, :].expand(-1, 5, -1)
        output = segment_sum_csr(values, offsets, num_segments=len(lengths) + 2)
        expected = _reference(values, lengths)
        torch.testing.assert_close(output, expected)
        upstream = torch.randn_like(output)
        torch.testing.assert_close(
            torch.autograd.grad(output, base, upstream), torch.autograd.grad(expected, base, upstream)
        )

    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_long_negative_views(self, cuda, index_dtype):
        lengths = (0, 2, 65537, 0, 1)
        values, offsets = reduction_case(cuda, torch.float32, lengths, (7,), index_dtype=index_dtype)
        values = torch._neg_view(values.round_()).requires_grad_()
        offsets = torch._neg_view(torch.stack((-offsets, offsets), dim=1)[:, 0])
        output = segment_sum_csr(values, offsets, num_segments=len(lengths) + 2)
        expected = _reference(values, lengths)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        seed = torch._neg_view(torch.randn_like(output))
        actual = torch.autograd.grad(output, values, seed)
        target = torch.autograd.grad(expected, values, seed)
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
