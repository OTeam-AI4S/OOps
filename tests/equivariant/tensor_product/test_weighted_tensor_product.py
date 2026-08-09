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

from oops import weighted_tensor_product


def _naive_weighted_tensor_product(
    features: torch.Tensor, basis: torch.Tensor, radial_weights: torch.Tensor
) -> torch.Tensor:
    radial_weights = radial_weights.reshape(*radial_weights.shape[:-1], features.shape[-2], basis.shape[-2])
    return torch.einsum("...ci,...ifd,...ocf->...od", features, basis, radial_weights)


def _inputs(edges: int, device: torch.device | str, dtype: torch.dtype, grad: bool = False):
    gen = torch.Generator(device=device).manual_seed(100 + edges)
    return (
        torch.randn(edges, 3, 4, device=device, generator=gen, dtype=dtype, requires_grad=grad),
        torch.randn(edges, 4, 2, 3, device=device, generator=gen, dtype=dtype, requires_grad=grad),
        torch.randn(edges, 5, 6, device=device, generator=gen, dtype=dtype, requires_grad=grad),
    )


def _assert_close_grad(actual: torch.Tensor, expected: torch.Tensor, low_precision: bool) -> None:
    if low_precision:
        error = (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1)
        torch.testing.assert_close(error, torch.zeros_like(error), atol=5e-2, rtol=0)
    else:
        torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("compiler_cache")
class TestWeightedTensorProduct:
    @pytest.mark.parametrize(
        ("device", "dtype", "mode"),
        [
            ("cpu", torch.float64, "eager"),
            ("cpu", torch.float32, "broadcast"),
            ("cuda", torch.float16, "eager"),
            ("cuda", torch.bfloat16, "eager"),
            ("cuda", torch.bfloat16, "broadcast"),
            ("cuda", torch.float32, "eager"),
            ("cuda", torch.float32, "noncontiguous"),
            ("cuda", torch.float64, "eager"),
            ("cuda", torch.float64, "broadcast"),
        ],
        indirect=["device"],
    )
    def test_forward(self, device, dtype, mode):
        inputs = _inputs(7, device, dtype)
        if mode == "broadcast":
            inputs = (inputs[0][:1], inputs[1], inputs[2])
        elif mode == "noncontiguous":
            inputs = tuple(v.transpose(0, 1).contiguous().transpose(0, 1) for v in inputs)
        actual = weighted_tensor_product(*inputs)
        expected = _naive_weighted_tensor_product(*(v.double() for v in inputs)).to(dtype)
        tol = {"atol": 5e-2, "rtol": 5e-2} if dtype in (torch.float16, torch.bfloat16) else {}
        torch.testing.assert_close(actual, expected, **tol)

    @pytest.mark.parametrize(
        ("device", "dtype", "mode"),
        [
            ("cpu", torch.float64, "eager"),
            ("cpu", torch.float64, "jvp"),
            ("cpu", torch.float32, "second_order"),
            ("cpu", torch.float64, "empty"),
            ("cuda", torch.float16, "autocast"),
            ("cuda", torch.bfloat16, "autocast"),
            ("cuda", torch.float64, "eager"),
            ("cuda", torch.float32, "jvp"),
            ("cuda", torch.float32, "func"),
            ("cuda", torch.float32, "second_order"),
            ("cuda", torch.bfloat16, "second_order_autocast"),
            ("cuda", torch.float32, "partial_features"),
            ("cuda", torch.bfloat16, "partial_basis"),
            ("cuda", torch.bfloat16, "partial_weights"),
            ("cuda", torch.bfloat16, "single_basis"),
        ],
        indirect=["device"],
    )
    def test_backward(self, device, dtype, mode):
        if mode == "empty":
            leaves = (
                torch.empty((2, 3, 0), device=device, dtype=dtype, requires_grad=True),
                torch.empty((2, 0, 2, 4), device=device, dtype=dtype, requires_grad=True),
                torch.ones((2, 5, 6), device=device, dtype=dtype, requires_grad=True),
            )
            actual = weighted_tensor_product(*leaves)
            torch.testing.assert_close(actual, torch.zeros((2, 5, 4), device=device, dtype=dtype))
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), leaves), tuple(torch.zeros_like(v) for v in leaves)
            )
            return

        autocast = mode in ("autocast", "second_order_autocast")
        second_order = mode in ("second_order", "second_order_autocast")
        inputs = _inputs(7, device, torch.float32 if autocast else dtype, grad=True)
        if mode == "single_basis":
            features, basis, weights = inputs
            inputs = features, basis[..., :1, :], weights[..., : features.shape[-2]]
        elif mode.startswith("partial_"):
            target = {"partial_features": 0, "partial_basis": 1, "partial_weights": 2}[mode]
            inputs = tuple(v.requires_grad_(i == target) for i, v in enumerate(inputs))
        refs = tuple(v.detach().clone().requires_grad_(v.requires_grad) for v in inputs)
        if mode == "jvp":
            tangent = tuple(torch.randn_like(v) for v in inputs)
            torch.testing.assert_close(
                torch.func.jvp(weighted_tensor_product, inputs, tangent),
                torch.func.jvp(_naive_weighted_tensor_product, refs, tangent),
            )
            return
        if mode == "func":
            torch.testing.assert_close(
                torch.func.grad(lambda f, b, w: weighted_tensor_product(f, b, w).sum(), argnums=(0, 1, 2))(*inputs),
                torch.func.grad(lambda f, b, w: _naive_weighted_tensor_product(f, b, w).sum(), argnums=(0, 1, 2))(
                    *refs
                ),
            )
            return

        leaves = tuple(v for v in inputs if v.requires_grad)
        ref_leaves = tuple(v for v in refs if v.requires_grad)
        with torch.autocast(device.type, dtype=dtype if autocast else torch.bfloat16, enabled=autocast):
            actual = weighted_tensor_product(*inputs)
            expected = _naive_weighted_tensor_product(*(v.to(dtype) for v in refs))
        upstream = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, leaves, upstream, create_graph=second_order)
        ref_gradients = torch.autograd.grad(expected, ref_leaves, upstream, create_graph=second_order)
        if second_order:
            tangents = tuple(torch.randn_like(v) for v in gradients)
            for left, right in zip(
                torch.autograd.grad(gradients, inputs, tangents),
                torch.autograd.grad(ref_gradients, refs, tangents),
                strict=True,
            ):
                _assert_close_grad(left, right, autocast)
        for result, reference, leaf in zip(gradients, ref_gradients, leaves, strict=True):
            assert result.dtype == leaf.dtype
            _assert_close_grad(result, reference, autocast or dtype in (torch.float16, torch.bfloat16))

    def test_half_gradient(self, cuda):
        features = torch.full((1, 1, 1), 1 / 512, device=cuda, dtype=torch.float16, requires_grad=True)
        basis = features.detach().unsqueeze(-1)
        weights = torch.full_like(features, 512, requires_grad=True)
        output = weighted_tensor_product(features, basis, weights)
        seed = torch.full_like(output, 512)
        first = torch.autograd.grad(output, features, seed, retain_graph=True)[0]
        tracked = torch.autograd.grad(output, features, seed, create_graph=True)[0]
        torch.testing.assert_close(first, seed)
        torch.testing.assert_close(tracked, first)
        torch.testing.assert_close(torch.autograd.grad(tracked, weights)[0], torch.ones_like(weights))

    def test_compiled(self, cuda):
        compiled = torch.compile(weighted_tensor_product, fullgraph=True, dynamic=True)
        for edges in (5, 11):
            inputs = _inputs(edges, cuda, torch.float32, grad=True)
            refs = tuple(v.detach().clone().requires_grad_(True) for v in inputs)
            actual, expected = compiled(*inputs), _naive_weighted_tensor_product(*refs)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, refs, upstream)
            )
        masked = torch.compile(lambda f, b, w, m: weighted_tensor_product(f[m], b[m], w[m]), fullgraph=True)
        inputs = _inputs(6, cuda, torch.float32, grad=True)
        refs = tuple(v.detach().clone().requires_grad_(True) for v in inputs)
        mask = torch.tensor([True, False, True, True, False, True], device=cuda)
        actual, expected = masked(*inputs, mask), _naive_weighted_tensor_product(*(v[mask] for v in refs))
        seed = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, seed), torch.autograd.grad(expected, refs, seed))
