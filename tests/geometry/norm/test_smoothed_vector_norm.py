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
from danling.tensors import NestedTensor

from oops import smoothed_vector_norm

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _reference_dense(vectors: torch.Tensor, eps: float, keepdim: bool = False) -> torch.Tensor:
    squared = vectors.double().square().sum(-1, keepdim=keepdim) + eps
    positive = squared > 0
    return torch.where(positive, squared.masked_fill(~positive, 1.0).sqrt(), 0.0)


@pytest.mark.usefixtures("compiler_cache")
class TestSmoothedVectorNorm:
    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("kind", ["dense", "wide", "strided", "nested", "ragged_width", "zero", "empty"])
    def test_forward_and_backward(self, device, dtype, kind):
        torch.manual_seed(18)
        eps = 0.0 if kind == "zero" else 0.25
        keepdim = kind == "nested"
        if kind == "ragged_width":
            parts = [
                torch.randn(shape, device=device, dtype=dtype, requires_grad=True) for shape in ((2, 0), (3, 5), (1, 3))
            ]
            nested = NestedTensor(parts, ragged_dims=(1, 0))
            actual = smoothed_vector_norm(nested, eps=eps)
            expected_parts = [_reference_dense(p, eps).to(dtype) for p in parts]
            expected = NestedTensor(expected_parts, ragged_dims=(0,))
            assert actual.ragged_dims == expected.ragged_dims
            torch.testing.assert_close(actual.values(), expected.values())
            upstream = torch.randn_like(actual.values())
            torch.testing.assert_close(
                torch.autograd.grad(actual.values(), parts, upstream),
                tuple(g.to(dtype) for g in torch.autograd.grad(expected.values(), parts, upstream)),
            )
            return

        if kind == "empty":
            vectors = torch.empty((3, 0), device=device, dtype=dtype, requires_grad=True)
        elif kind == "zero":
            vectors = torch.zeros((4, 3), device=device, dtype=dtype, requires_grad=True)
        elif kind == "strided":
            vectors = torch.randn((6, 8), device=device, dtype=dtype)[:, ::2].detach().requires_grad_(True)
        else:
            vectors = torch.randn(
                (4, 300) if kind == "wide" else (6, 4), device=device, dtype=dtype, requires_grad=True
            )

        operand = (
            NestedTensor([vectors[:2], vectors[2:2], vectors[2:]], ragged_dims=(0,)) if kind == "nested" else vectors
        )
        with torch.autocast(device.type, enabled=dtype is not torch.float64):
            result = smoothed_vector_norm(operand, eps=eps, keepdim=keepdim)
        if kind == "nested":
            assert isinstance(result, NestedTensor) and result.ragged_dims == (0,)
            actual = result.values()
        else:
            actual = result
        assert actual.dtype is dtype
        ref_vectors = vectors.detach().double().requires_grad_(True)
        expected = _reference_dense(ref_vectors, eps, keepdim=keepdim)
        torch.testing.assert_close(actual, expected.to(dtype))
        upstream = torch.randn_like(actual)
        (grad_actual,) = torch.autograd.grad(actual, vectors, upstream)
        (grad_expected,) = torch.autograd.grad(expected, ref_vectors, upstream.double())
        torch.testing.assert_close(grad_actual, grad_expected.to(dtype))

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("ragged", [False, True])
    def test_functional_vjp(self, device, ragged):
        widths = (1, 3) if ragged else (2, 2)
        vectors = torch.tensor([3.0, 4.0, 0.0, -1.0], device=device)
        template = NestedTensor([torch.empty(w) for w in widths], ragged_dims=(0,)) if ragged else None

        def norm(values):
            if template is not None:
                return smoothed_vector_norm(template.packed_like(values), eps=0.25).values()
            return smoothed_vector_norm(values.view(2, 2), eps=0.25)

        def reference(values):
            squared = torch.stack([sample.square().sum() for sample in values.split(widths)])
            return (squared + 0.25).sqrt()

        values, pullback = torch.func.vjp(norm, vectors)
        expected, expected_pullback = torch.func.vjp(reference, vectors)
        seed = torch.tensor([-0.5, 2.0], device=device)
        torch.testing.assert_close(values, expected)
        torch.testing.assert_close(pullback(seed), expected_pullback(seed))
        grad_fn = torch.func.grad(lambda v: norm(v).sum())
        ref_grad_fn = torch.func.grad(lambda v: reference(v).sum())
        torch.testing.assert_close(grad_fn(vectors), ref_grad_fn(vectors))
        torch.testing.assert_close(
            torch.func.grad(lambda v: grad_fn(v).square().sum())(vectors),
            torch.func.grad(lambda v: ref_grad_fn(v).square().sum())(vectors),
        )
        tangent = torch.tensor([0.2, -0.5, 1.0, 0.3], device=device)
        torch.testing.assert_close(
            torch.func.jvp(norm, (vectors,), (tangent,)), torch.func.jvp(reference, (vectors,), (tangent,))
        )
        leaf = vectors.detach().clone().requires_grad_(True)
        ref_leaf = vectors.detach().clone().requires_grad_(True)
        (g1,) = torch.autograd.grad(norm(leaf).sum(), leaf, create_graph=True)
        (g1_ref,) = torch.autograd.grad(reference(ref_leaf).sum(), ref_leaf, create_graph=True)
        torch.testing.assert_close(
            torch.autograd.grad((g1 * tangent).sum(), leaf)[0],
            torch.autograd.grad((g1_ref * tangent).sum(), ref_leaf)[0],
        )

    def test_compiled(self, cuda):
        compiled = torch.compile(smoothed_vector_norm, fullgraph=True, dynamic=True)
        for rows in (3, 7):
            vectors = torch.randn(rows, 5, device=cuda, requires_grad=True)
            actual = compiled(vectors, eps=0.25)
            expected = _reference_dense(vectors, 0.25).float()
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, vectors, upstream)[0],
                torch.autograd.grad(expected, vectors, upstream)[0],
            )
        values = torch.randn(5, 3, device=cuda, requires_grad=True)
        nested = NestedTensor([values[:2], values[2:2], values[2:]], ragged_dims=(0,))
        nested_out = compiled(nested, eps=0.5)
        expected_nested = _reference_dense(values, 0.5).float()
        torch.testing.assert_close(nested_out.values(), expected_nested)
        torch.testing.assert_close(
            torch.autograd.grad(nested_out.values().sum(), values)[0],
            torch.autograd.grad(expected_nested.sum(), values)[0],
        )

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="non-negative"):
            smoothed_vector_norm(torch.ones(3), eps=-1.0)
