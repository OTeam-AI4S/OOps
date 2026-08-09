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
