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

from oops import indexed_sum

from ._reduction_cases import DTYPES, make_case, reference, tolerance

_KINDS = (
    "regular",
    "sorted",
    "broadcast",
    "wide",
    "dense",
    "negated-vector",
    "carry-span",
    "large-radix",
    "empty-edges",
    "empty-rows",
)


@pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
class TestIndexedSum:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
    @pytest.mark.parametrize("kind", _KINDS)
    def test_forward_and_backward(self, device, dtype, index_dtype, kind):
        base, values, indices = make_case(device, dtype, kind, index_dtype=index_dtype)
        values.requires_grad_()
        actual = indexed_sum(values, indices, base.shape[0], sorted_indices=kind == "sorted")
        expected = reference(values, indices, base.shape[0])
        torch.testing.assert_close(actual, expected, **tolerance(dtype, kind))
        upstream = torch.randn_like(actual)
        (gradient,) = torch.autograd.grad(actual, values, upstream)
        (expected_gradient,) = torch.autograd.grad(expected, values, upstream)
        torch.testing.assert_close(gradient, expected_gradient, **tolerance(dtype, kind))

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_higher_order_backward(self, device, dtype):
        base, values, indices = make_case(device, dtype, "sorted")
        values.requires_grad_()
        actual = indexed_sum(values, indices, base.shape[0], sorted_indices=True)
        expected = reference(values, indices, base.shape[0])
        (first,) = torch.autograd.grad(actual.square().sum(), values, create_graph=True)
        (first_ref,) = torch.autograd.grad(expected.square().sum(), values, create_graph=True)
        torch.testing.assert_close(
            torch.autograd.grad(first.square().sum(), values),
            torch.autograd.grad(first_ref.square().sum(), values),
            **tolerance(dtype),
        )

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
    def test_compile(self, device, dtype):
        operation = torch.compile(indexed_sum, fullgraph=True, dynamic=True)
        for edges in (19, 3, 0):
            base, values, indices = make_case(device, dtype, "regular")
            values.requires_grad_()
            actual = operation(values[:edges], indices[:edges], base.shape[0])
            expected = reference(values[:edges], indices[:edges], base.shape[0])
            torch.testing.assert_close(actual, expected, **tolerance(dtype))
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), values),
                torch.autograd.grad(expected.sum(), values),
                **tolerance(dtype),
            )
