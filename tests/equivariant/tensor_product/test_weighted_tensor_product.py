# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch

from oops import float32_dot_precision, weighted_tensor_product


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
            ("cuda", torch.float64, "second_order"),
            ("cuda", torch.bfloat16, "second_order_autocast"),
            ("cuda", torch.float32, "partial_features"),
            ("cuda", torch.bfloat16, "partial_basis"),
            ("cuda", torch.float32, "partial_weights"),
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

    @pytest.mark.parametrize("batched", [False, True])
    def test_mixed_cotangents(self, cuda, batched):
        features, basis, weights = _inputs(7, cuda, torch.float32, grad=True)
        operands = features, basis, weights
        output = weighted_tensor_product(*operands)
        seed = torch.randn_like(output, requires_grad=True)
        sources = features, basis
        prefix = (2,) if batched else ()
        directions = tuple(torch.randn(*prefix, *v.shape, device=cuda) for v in sources)

        def mixed(value):
            gradients = torch.autograd.grad(value, sources, seed, create_graph=True)
            return torch.autograd.grad(gradients, (*operands, seed), directions, is_grads_batched=batched)

        reference = _naive_weighted_tensor_product(*operands)
        torch.testing.assert_close(mixed(output), mixed(reference), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("explicit", [False, True])
    def test_shared_weights(self, cuda, logical_negative_view, explicit):
        features, basis, _ = _inputs(37, cuda, torch.float32, grad=True)
        weights = logical_negative_view(torch.randn(5, 12, device=cuda))[:, ::2]
        if explicit:
            weights = weights.expand(37, -1, -1)
        operands = features, basis, weights.detach().requires_grad_()
        actual = weighted_tensor_product(*operands)
        reference = _naive_weighted_tensor_product(*operands)
        seed = torch.randn_like(actual)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, seed),
            torch.autograd.grad(reference, operands, seed),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_mixed_range(self, cuda):
        features = torch.full((1, 1, 1), 2e38, device=cuda, requires_grad=True)
        basis = torch.ones(1, 1, 1, 1, device=cuda, requires_grad=True)
        weights = torch.full_like(features, 0.125, requires_grad=True)
        seed = weights.detach().requires_grad_()
        with float32_dot_precision("ieee"):
            output = weighted_tensor_product(features, basis, weights)
            first = torch.autograd.grad(output, (features, basis), seed, create_graph=True)
            second = torch.autograd.grad(first, (weights, seed), (features, basis))
        expected = torch.full_like(weights, 5e37)
        torch.testing.assert_close(second, (expected, expected))

    def test_compensated_gradients(self, cuda):
        features = torch.ones(2, 3, 1, device=cuda, requires_grad=True)
        basis = torch.ones(2, 1, 2, 3, device=cuda, requires_grad=True)
        weights = torch.ones(2, 2, 6, device=cuda, requires_grad=True)
        with float32_dot_precision("bf16x6"):
            output = weighted_tensor_product(features, basis, weights)
            gradients = torch.autograd.grad(output, (features, basis, weights), torch.ones_like(output))
        torch.testing.assert_close(output, torch.full_like(output, 6))
        torch.testing.assert_close(
            gradients, (torch.full_like(features, 12), torch.full_like(basis, 6), torch.full_like(weights, 3))
        )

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

    def test_compiled_mixed_gradient(self, cuda):
        if torch.cuda.get_device_capability(cuda)[0] < 8:
            pytest.skip("TF32 requires Ampere or newer")

        def mixed_gradient(features, basis, weights):
            output = weighted_tensor_product(features, basis, weights)
            (grad,) = torch.autograd.grad(output.sum(), features, create_graph=True)
            return torch.autograd.grad(grad.sum(), weights)[0]

        features = torch.ones(16, 8, 1, device=cuda, requires_grad=True)
        basis = torch.ones(16, 1, 3, 9, device=cuda)
        weights = torch.ones(16, 8, 24, device=cuda, requires_grad=True)
        with float32_dot_precision("tf32"), torch._dynamo.config.patch(trace_autograd_ops=True):
            compiled = torch.compile(mixed_gradient, backend="eager", fullgraph=True)
            torch.testing.assert_close(compiled(features, basis, weights), torch.full_like(weights, basis.shape[-1]))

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
