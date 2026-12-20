# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import pytest
import torch

from oops import Irreps, TensorProductPlan, clebsch_gordan, tensor_product

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _reference(plan: TensorProductPlan, left: torch.Tensor, right: torch.Tensor, weights: torch.Tensor | None = None):
    prefixes = [left.shape[:-1], right.shape[:-1]] + ([] if weights is None else [weights.shape[:-1]])
    leading = torch.broadcast_shapes(*prefixes)
    s1, s2 = plan.irreps_in1.slices(), plan.irreps_in2.slices()
    parts: list[list[torch.Tensor]] = [[] for _ in plan.irreps_out]
    for p in plan.instructions:
        if 0 in p.path_shape or p.path_weight == 0.0:
            continue
        (u, ir1), (v, ir2), (w, iro) = plan.irreps_in1[p.i_in1], plan.irreps_in2[p.i_in2], plan.irreps_out[p.i_out]
        x = left[..., s1[p.i_in1]].reshape(*left.shape[:-1], u, ir1.dim)
        y = right[..., s2[p.i_in2]].reshape(*right.shape[:-1], v, ir2.dim)
        pw = (
            weights[..., p.weight_slice].reshape(*weights.shape[:-1], *p.path_shape)
            if (p.has_weight and weights is not None)
            else None
        )
        cg = clebsch_gordan(ir1.l, ir2.l, iro.l, dtype=left.dtype, device=left.device)
        out = tensor_product(x, y, cg, connection_mode=p.connection_mode, weights=pw, normalization="none")
        width = w * iro.dim
        parts[p.i_out].append((out.reshape(*out.shape[:-2], width) * p.path_weight).expand(*leading, width))
    blocks = [
        sum(terms[1:], terms[0]) if terms else left.new_zeros(*leading, mul * ir.dim)
        for terms, (mul, ir) in zip(parts, plan.irreps_out, strict=True)
        if mul * ir.dim > 0
    ]
    return torch.cat(blocks, dim=-1) if blocks else left.new_zeros(*leading, 0)


def _build_plan(kind: str) -> TensorProductPlan:
    if kind == "fully_connected":
        return TensorProductPlan.fully_connected("6x0e + 4x1o + 2x2e", "1x0e + 1x1o + 1x2e", "6x0e + 4x1o + 2x2e")
    if kind == "depthwise":
        return TensorProductPlan.depthwise("8x0e + 6x1o + 4x2e", "2x0e + 1x1o + 1x2e")
    if kind == "full":
        return TensorProductPlan.full("6x0e + 4x1o + 2x2e", "1x0e + 2x1o")
    if kind == "high_degree":
        return TensorProductPlan(
            "2x8e + 2x1o",
            "2x8e + 1x8e",
            "2x8e + 3x9e + 2x8e",
            [(0, 0, 0, "uuu", True), (0, 1, 1, "uvw", True), (0, 0, 2, "uvu", True)],
        )
    paths = [
        (0, 0, 0, "uuu", True),
        (0, 0, 1, "uvu", True),
        (1, 1, 4, "uvv", True),
        (0, 0, 2, "uuw", False),
        (0, 0, 3, "uvuv", True),
        (1, 0, 5, "uvw", True),
    ]
    return TensorProductPlan("4x1o + 4x2e + 0x0e", "4x1o + 2x0e", "4x0e + 4x1e + 1x2e + 16x2e + 2x2e + 3x1o", paths)


class TestTensorProductPlan:
    def test_strided_saved_tensors(self, cuda, saved_strided_hook):
        plan = TensorProductPlan.fully_connected("1o", "1o", "0e")
        left, right, weight = (
            torch.randn(7, width, dtype=torch.float64, device=cuda, requires_grad=True) for width in (3, 3, 1)
        )
        inputs = left, right, weight
        with saved_strided_hook():
            actual = plan(*inputs)
        expected = (left * right).sum(-1, keepdim=True) * weight / math.sqrt(3)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream)
        )

    def test_expanded_batch(self, cuda):
        plan = TensorProductPlan.fully_connected("0e", "0e", "0e")
        inputs = tuple(torch.ones(1, 1, device=cuda).expand(3, 1).requires_grad_() for _ in range(3))
        out = plan(*inputs)
        upstream = torch.arange(3, device=cuda, dtype=out.dtype).reshape_as(out)
        for gradient in torch.autograd.grad(out, inputs, upstream):
            torch.testing.assert_close(gradient, upstream.reshape_as(gradient))

    @pytest.mark.parametrize(("normalization", "divisors"), [("element", (5, 5)), ("path", (8, 2)), ("none", (1, 1))])
    def test_weighted_paths(self, normalization, divisors):
        plan = TensorProductPlan.fully_connected(
            "2x1o + 1o", "1o", "0e + 1o", in1_var=(2, 1), path_normalization=normalization
        )
        left, right, weights = torch.randn(3, 3), torch.randn(1, 3), torch.randn(3, requires_grad=True)
        scores = (left @ right.mT).flatten() / math.sqrt(3)
        expected = weights[:2] @ scores[:2] / math.sqrt(divisors[0]) + weights[2] * scores[2] / math.sqrt(divisors[1])
        actual = plan(left.flatten(), right.flatten(), weights)
        torch.testing.assert_close(actual[0], expected)
        torch.testing.assert_close(actual[1:], torch.zeros(3))
        torch.testing.assert_close(torch.autograd.grad(actual[0], weights), torch.autograd.grad(expected, weights))

    def test_sorted_outputs(self):
        plan = TensorProductPlan.depthwise("2x1o + 0e", "0e + 1o", filter_ir_out=["0e", "1o"])
        assert plan.irreps_out == Irreps("2x0e + 0e + 2x1o + 1o")
        assert [path.i_out for path in plan.instructions] == [2, 0, 1, 3]
        assert TensorProductPlan.full("1o + 1o", "1o").weight_numel == 0

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize(
        ("kind", "dtype", "shared_weights"),
        [
            *(
                (kind, dtype, shared)
                for kind in ("fully_connected", "depthwise", "full", "mixed")
                for dtype in DTYPES
                for shared in (False, True)
            ),
            ("high_degree", torch.float64, True),
        ],
    )
    def test_apply(self, device, kind, dtype, shared_weights):
        if device.type == "cpu" and dtype is torch.float16:
            pytest.skip("CPU float16 contraction accuracy is not targeted")
        plan = _build_plan(kind)
        if plan.weight_numel == 0 and not shared_weights:
            pytest.skip("unweighted plan has no weight tensor")
        batches = 5 if kind == "high_degree" else (68 if shared_weights else 11)
        left = torch.randn(batches, plan.irreps_in1.dim, device=device, dtype=dtype, requires_grad=True)
        right = torch.randn(batches, plan.irreps_in2.dim, device=device, dtype=dtype, requires_grad=True)
        lead = () if shared_weights else (batches,)
        weights = (
            torch.randn(*lead, plan.weight_numel, device=device, dtype=dtype, requires_grad=True)
            if plan.weight_numel
            else None
        )
        actual = plan(left, right, weights)
        operands = (left, right) if weights is None else (left, right, weights)
        refs = tuple(v.detach().double().requires_grad_() for v in operands)
        expected = _reference(plan, *refs)
        tol = 1e-10 if kind == "high_degree" else (6e-2 if dtype in (torch.float16, torch.bfloat16) else 2e-4)
        torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=tol)
        upstream = torch.randn_like(actual)
        for got, want in zip(
            torch.autograd.grad(actual, operands, upstream),
            torch.autograd.grad(expected, refs, upstream.double()),
            strict=True,
        ):
            if dtype in (torch.float16, torch.bfloat16):
                assert float((got.double() - want).norm() / want.norm().clamp_min(1.0)) < 5e-2
            else:
                gtol = 1e-10 if kind == "high_degree" else 5e-4
                torch.testing.assert_close(got.double(), want, atol=gtol, rtol=gtol)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_negative_view(self, device, logical_negative_view):
        plan = TensorProductPlan.fully_connected("4x0e + 3x1o", "1x0e + 1x1o", "4x0e + 3x1o")
        left = torch.randn(2, 3, plan.irreps_in1.dim * 2, device=device)[..., ::2].detach().requires_grad_()
        right = torch.randn(1, 3, plan.irreps_in2.dim, device=device, requires_grad=True)
        weights = torch.randn(2, 1, plan.weight_numel, device=device, requires_grad=True)
        actual = plan(*(logical_negative_view(v) for v in (left, right, weights)))
        expected = _reference(plan, left, right, weights)
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
        upstream = logical_negative_view(torch.randn_like(actual))
        torch.testing.assert_close(
            torch.autograd.grad(actual, (left, right, weights), upstream),
            torch.autograd.grad(expected, (left, right, weights), upstream.resolve_neg()),
            atol=1e-4,
            rtol=1e-4,
        )

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("kind", ("fully_connected", "depthwise"))
    def test_compile(self, cuda, kind):
        plan = _build_plan(kind)
        compiled = torch.compile(plan, fullgraph=True, dynamic=True)
        for batches in (5, 11):
            left = torch.randn(batches, plan.irreps_in1.dim, device=cuda, requires_grad=True)
            right = torch.randn(batches, plan.irreps_in2.dim, device=cuda, requires_grad=True)
            weights = torch.randn(batches, plan.weight_numel, device=cuda, requires_grad=True)
            actual, expected = compiled(left, right, weights), plan(left, right, weights)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (left, right, weights), upstream),
                torch.autograd.grad(expected, (left, right, weights), upstream),
                atol=5e-5,
                rtol=5e-5,
            )

    @pytest.mark.usefixtures("compiler_cache")
    def test_differentiation_and_mask(self, cuda):
        plan = TensorProductPlan.fully_connected("2x1o", "1o", "0e + 1e")
        leaves = (
            torch.randn(6, plan.irreps_in1.dim, device=cuda, requires_grad=True),
            torch.randn(6, plan.irreps_in2.dim, device=cuda, requires_grad=True),
            torch.randn(6, plan.weight_numel, device=cuda, requires_grad=True),
        )
        tangents = tuple(torch.randn_like(v) for v in leaves)

        def ref(x, y, w):
            return _reference(plan, x, y, w)

        torch.testing.assert_close(
            torch.func.jvp(plan, leaves, tangents), torch.func.jvp(ref, leaves, tangents), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            torch.func.grad(lambda x, y, w: plan(x, y, w).sum(), argnums=(0, 1, 2))(*leaves),
            torch.func.grad(lambda x, y, w: ref(x, y, w).sum(), argnums=(0, 1, 2))(*leaves),
            atol=1e-4,
            rtol=1e-4,
        )
        first = torch.autograd.grad(plan(*leaves).sum(), leaves, create_graph=True)
        first_ref = torch.autograd.grad(ref(*leaves).sum(), leaves, create_graph=True)
        torch.testing.assert_close(
            torch.autograd.grad(sum(t.square().sum() for t in first), leaves),
            torch.autograd.grad(sum(t.square().sum() for t in first_ref), leaves),
            atol=1e-3,
            rtol=1e-3,
        )
        mask = torch.tensor([True, False, True, True, False, True], device=cuda)
        actual = torch.compile(lambda x, y, w, m: plan(x[m], y[m], w[m]), fullgraph=True)(*leaves, mask)
        expected = ref(*(v[mask] for v in leaves))
        seed = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            torch.autograd.grad(actual, leaves, seed), torch.autograd.grad(expected, leaves, seed), atol=1e-4, rtol=1e-4
        )
