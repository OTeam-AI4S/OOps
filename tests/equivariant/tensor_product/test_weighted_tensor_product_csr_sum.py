# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch

from oops import float32_dot_precision, weighted_tensor_product_csr_sum


def _case(kind: str, dtype: torch.dtype, device: torch.device, edges: int | None = None):
    torch.manual_seed(611)
    dims = {
        "wide": (33, 17, 9, 19, 7),
        "many_bases": (3, 2, 67, 17, 5),
        "long": (17, 3, 3, 5, 8),
        "skew_direct": (4, 5, 3, 5, 4),
        "skew_tiled": (4, 3, 3, 3, 4),
    }
    cin, din, bases, dout, cout = dims.get(kind, (2, 3, 4, 2, 3))
    if kind == "empty_basis":
        bases = 0
    default_edges = 512 if kind.startswith("skew") else {"long": 4099, "wide": 41}.get(kind, 9)
    count = default_edges if edges is None else edges
    inputs = (
        torch.randn(count, cin, din, device=device, dtype=dtype) / cin**0.5,
        torch.randn(count, din, bases, dout, device=device, dtype=dtype) / din**0.5,
        torch.randn(count, cout, cin * bases, device=device, dtype=dtype),
    )
    if kind.startswith("skew"):
        lengths = (1,) * 8 + (0, count - 15) + (1,) * 7
        offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device)
    else:
        offsets = torch.tensor([0, 0, count // 2, count // 2, count], device=device)
    if kind == "strided":
        inputs = tuple(torch.stack((v, torch.randn_like(v)), dim=-1)[..., 0] for v in inputs)
        offsets = torch.stack((offsets, torch.full_like(offsets, -1)), dim=-1)[:, 0]
    return inputs, offsets


def _reference(features, basis, weights, offsets):
    if not (features.numel() or basis.numel() or weights.numel()):
        return (features.sum() + basis.sum() + weights.sum()).expand(
            offsets.shape[0] + 1, weights.shape[1], basis.shape[-1]
        )
    cin, bases = features.shape[-2], basis.shape[-2]
    products = torch.einsum(
        "eia,eabj,eoib->eoj", features, basis, weights.reshape(weights.shape[0], weights.shape[1], cin, bases)
    )
    bounds = offsets.cpu().tolist()
    rows = [products[start:stop].sum(0) for start, stop in zip(bounds[:-1], bounds[1:])]
    return torch.stack(rows + [products[:0].sum(0), products[:0].sum(0)])


def _run(features, basis, weights, offsets):
    return weighted_tensor_product_csr_sum(features, basis, weights, offsets, num_segments=offsets.shape[0] + 1)


@pytest.mark.usefixtures("compiler_cache")
class TestWeightedTensorProductCSRSum:
    @pytest.mark.parametrize(
        ("kind", "dtype", "vmap"),
        [
            ("small", torch.bfloat16, True),
            ("wide", torch.float16, False),
            ("wide", torch.float32, False),
            ("long", torch.float32, False),
            ("long", torch.bfloat16, False),
            ("skew_tiled", torch.float32, False),
            ("skew_direct", torch.bfloat16, False),
        ],
    )
    def test_forward(self, cuda, kind, dtype, vmap):
        inputs, offsets = _case(kind, dtype, cuda)
        if vmap:
            batched = tuple(torch.stack([v, v * 2]) for v in inputs)
            actual = torch.vmap(lambda f, b, w: _run(f, b, w, offsets))(*batched)
            expected = torch.stack(
                [_reference(f.double(), b.double(), w.double(), offsets) for f, b, w in zip(*batched, strict=True)]
            )
        else:
            actual = _run(*inputs, offsets)
            expected = _reference(*(v.double() for v in inputs), offsets)
        if kind == "long":
            error = (actual.double() - expected).norm() / expected.norm().clamp_min(1)
            torch.testing.assert_close(
                error, torch.zeros_like(error), atol=2e-4 if dtype == torch.float32 else 1e-2, rtol=0
            )
        else:
            atol, rtol = (
                (2e-4, 2e-4) if dtype == torch.float32 else ((1e-2, 5e-3) if dtype == torch.float16 else (3e-2, 3e-2))
            )
            torch.testing.assert_close(actual.double(), expected, atol=atol, rtol=rtol)

    @pytest.mark.parametrize(
        ("kind", "dtype", "wanted", "mode"),
        [
            ("small", torch.float32, (0, 1, 2), "eager"),
            ("wide", torch.float16, (0, 1, 2), "eager"),
            ("many_bases", torch.float32, (0, 1, 2), "eager"),
            ("small", torch.bfloat16, (0, 1, 2), "eager"),
            ("small", torch.float32, (0, 1, 2), "autocast"),
            ("strided", torch.float32, (0, 1, 2), "eager"),
            ("empty_basis", torch.float32, (0, 1, 2), "eager"),
            ("small", torch.bfloat16, (1, 2), "func"),
            ("skew_direct", torch.bfloat16, (0, 2), "eager"),
        ],
    )
    def test_backward(self, cuda, kind, dtype, wanted, mode):
        inputs, offsets = _case(kind, dtype, cuda)
        inputs = tuple(v.requires_grad_(i in wanted) for i, v in enumerate(inputs))
        effective = torch.bfloat16 if mode == "autocast" else dtype
        refs = tuple(v.detach().to(effective).double().requires_grad_(i in wanted) for i, v in enumerate(inputs))
        expected = _reference(*refs, offsets)
        upstream = torch.randn(expected.shape, device=cuda, dtype=effective)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "autocast"):
            if mode == "func":
                gradients = torch.func.grad(
                    lambda f, b, w: (_run(f, b, w, offsets) * upstream).float().sum(), argnums=wanted
                )(*inputs)
            else:
                actual = _run(*inputs, offsets)
                gradients = torch.autograd.grad(actual, tuple(inputs[i] for i in wanted), upstream)
        references = torch.autograd.grad(expected, tuple(refs[i] for i in wanted), upstream.double())
        atol, rtol = (
            (1e-4, 1e-4)
            if effective == torch.float32
            else ((5e-3, 5e-3) if effective == torch.float16 else (3e-2, 3e-2))
        )
        for got, want, idx in zip(gradients, references, wanted, strict=True):
            assert got.dtype == inputs[idx].dtype
            torch.testing.assert_close(got.double(), want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("cached", [False, True])
    @pytest.mark.parametrize("factors", [(0,), (1,), (2,), (0, 1, 2)], ids=["features", "basis", "weights", "all"])
    def test_mixed_gradients(self, cuda, cached, factors):
        inputs, offsets = _case("small", torch.float32, cuda)
        features, basis, weights = (value.requires_grad_() for value in inputs)
        ids = torch.repeat_interleave(offsets.diff(), output_size=features.shape[0]) if cached else None
        actual = weighted_tensor_product_csr_sum(
            features, basis, weights, offsets, num_segments=offsets.shape[0] + 1, segment_ids=ids
        )
        expected = _reference(features, basis, weights, offsets)
        seed = torch.randn_like(actual, requires_grad=True)
        operands = (features, basis, weights)
        sources = tuple(operands[i] for i in factors)
        directions = tuple(torch.randn_like(source) for source in sources)
        targets = tuple(value for i, value in enumerate(operands) if len(factors) > 1 or i not in factors)

        def mixed(output):
            gradients = torch.autograd.grad(output, sources, seed, create_graph=True)
            return torch.autograd.grad(gradients, (*targets, seed), directions)

        torch.testing.assert_close(mixed(actual), mixed(expected), atol=1e-4, rtol=1e-4)

    def test_mixed_cancellation(self, cuda):
        features = torch.full((1, 1, 1), 0.125, device=cuda, requires_grad=True)
        basis = torch.ones(1, 1, 1, 2, device=cuda, requires_grad=True)
        weights = torch.ones_like(features, requires_grad=True)
        offsets = torch.tensor([0, 1], device=cuda)
        seed = torch.tensor([[[2e38, -2e38]]], device=cuda)
        with float32_dot_precision("ieee"):
            output = weighted_tensor_product_csr_sum(features, basis, weights, offsets)
            first = torch.autograd.grad(output, (basis, weights), seed, create_graph=True)
            second = torch.autograd.grad(first, features, (basis, weights))[0]
        torch.testing.assert_close(second, torch.zeros_like(features))

    def test_half_projection(self, cuda):
        features = torch.full((1, 1, 1), 512, device=cuda, dtype=torch.float16)
        basis = features.unsqueeze(-1)
        weights = torch.full_like(features, 1 / 512, requires_grad=True)
        offsets = torch.tensor([0, 1], device=cuda)
        output = weighted_tensor_product_csr_sum(features, basis, weights, offsets)
        torch.testing.assert_close(output, features)
        torch.testing.assert_close(torch.autograd.grad(output, weights, weights.detach())[0], features)

    def test_compiled(self, cuda):
        compiled = torch.compile(_run, fullgraph=True, dynamic=True)
        for edges in (5, 13):
            inputs, offsets = _case("small", torch.float32, cuda, edges=edges)
            inputs = tuple(v.requires_grad_(True) for v in inputs)
            refs = tuple(v.detach().double().requires_grad_(True) for v in inputs)
            actual = compiled(*inputs, offsets)
            expected = _reference(*refs, offsets)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)
            for got, want in zip(
                torch.autograd.grad(actual, inputs, upstream),
                torch.autograd.grad(expected, refs, upstream.double()),
                strict=True,
            ):
                torch.testing.assert_close(got.double(), want, atol=1e-4, rtol=1e-4)
