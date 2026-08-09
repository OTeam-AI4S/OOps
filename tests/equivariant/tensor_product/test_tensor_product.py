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

import math

import pytest
import torch

from oops import clebsch_gordan, tensor_product

MODES = ("uvw", "uvu", "uvv", "uuw", "uuu", "uvuv")
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _weight_shape(mode: str, u: int, v: int, w: int) -> tuple[int, ...]:
    return {"uvw": (u, v, w), "uuw": (u, w), "uuu": (u,)}.get(mode, (u, v))


def _reference(left, right, coefficients, *, connection_mode, weights=None, normalization="component"):
    i, j, k = coefficients.shape
    scale = {"component": math.sqrt(k), "norm": math.sqrt(i * j), "none": 1.0}[normalization]
    products = torch.einsum("...ui,...vj,ijk->...uvk", left, right, coefficients * scale)
    if connection_mode.startswith("uu"):
        products = products.diagonal(dim1=-3, dim2=-2).mT
    if weights is None:
        if connection_mode in ("uvu", "uvv"):
            return products.sum(-2 if connection_mode == "uvu" else -3)
        if connection_mode == "uuw":
            return products.sum(-2, keepdim=True)
        return products.flatten(-3, -2) if connection_mode == "uvuv" else products
    eq = {
        "uvw": "...uvk,...uvw->...wk",
        "uvu": "...uvk,...uv->...uk",
        "uvv": "...uvk,...uv->...vk",
        "uuw": "...uk,...uw->...wk",
        "uuu": "...uk,...u->...uk",
        "uvuv": "...uvk,...uv->...uvk",
    }[connection_mode]
    out = torch.einsum(eq, products, weights)
    return out.flatten(-3, -2) if connection_mode == "uvuv" else out


def _verify(
    device,
    mode,
    dtype=torch.float32,
    *,
    batches=17,
    weight_kind="batched",
    normalization="component",
    op=tensor_product,
):
    high = weight_kind == "high_degree"
    u = 2 if high else 4
    v = u if mode.startswith("uu") else 3
    left = torch.randn(batches, u, 17 if high else 5, device=device, dtype=dtype, requires_grad=True)
    right = torch.randn(batches, v, 17 if high else 3, device=device, dtype=dtype, requires_grad=True)
    cg = (
        torch.randn(17, 17, 19, device=device, dtype=dtype, requires_grad=True)
        if high
        else clebsch_gordan(2, 1, 2, device=device, dtype=dtype)
    )
    lead = () if weight_kind == "shared" else (batches,)
    weights = (
        None
        if weight_kind == "none"
        else torch.randn(*lead, *_weight_shape(mode, u, v, 3), device=device, dtype=dtype, requires_grad=True)
    )
    actual = op(left, right, cg, connection_mode=mode, weights=weights, normalization=normalization)
    operands = (left, right, cg, weights) if high else ((left, right) if weights is None else (left, right, weights))
    refs = tuple(v.detach().double().requires_grad_() for v in operands)
    ref_w = refs[3] if high else (None if weights is None else refs[2])
    expected = _reference(
        refs[0],
        refs[1],
        refs[2] if high else cg.double(),
        connection_mode=mode,
        weights=ref_w,
        normalization=normalization,
    )
    tol = 1e-10 if high else (6e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-4)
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
            gtol = 1e-10 if high else 1e-3
            torch.testing.assert_close(got.double(), want, atol=gtol, rtol=gtol)


class TestTensorProduct:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize(
        ("dtype", "weight_kind"),
        [*((dt, k) for dt in DTYPES for k in ("batched", "shared")), (torch.float64, "high_degree")],
    )
    def test_forward_and_backward(self, device, mode, dtype, weight_kind):
        if device.type == "cpu" and dtype is torch.float16:
            pytest.skip("CPU float16 contraction accuracy is not targeted")
        _verify(device, mode, dtype, batches=68 if weight_kind == "shared" else 7, weight_kind=weight_kind)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("mode", ("uvu", "uvv", "uuw", "uuu", "uvuv"))
    @pytest.mark.parametrize("normalization", ("component", "norm", "none"))
    def test_unweighted_modes(self, device, mode, normalization):
        _verify(device, mode, weight_kind="none", normalization=normalization)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("mode", MODES)
    def test_negative_view(self, device, mode, logical_negative_view):
        v = 4 if mode.startswith("uu") else 3
        left = torch.randn(5, 5, 8, device=device)[:, :, ::2].mT.detach().requires_grad_()
        right = torch.randn(5, 3, v * 2, device=device)[:, :, ::2].mT.detach().requires_grad_()
        weights = torch.randn(5, *_weight_shape(mode, 4, v, 3), device=device, requires_grad=True)
        cg = clebsch_gordan(2, 1, 2, device=device).clone().requires_grad_()
        operands = (left, right, cg, weights)
        actual = tensor_product(
            *(logical_negative_view(x) for x in operands[:3]),
            connection_mode=mode,
            weights=logical_negative_view(weights),
        )
        expected = _reference(*operands[:3], connection_mode=mode, weights=weights)
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
        upstream = logical_negative_view(torch.randn_like(actual))
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, upstream),
            torch.autograd.grad(expected, operands, upstream.resolve_neg()),
            atol=1e-3,
            rtol=1e-3,
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("mode", ("uvw", "uvu", "uuu", "uvuv"))
    def test_higher_order_backward(self, device, mode):
        v = 3 if mode == "uuu" else 2
        left = torch.randn(4, 3, 3, device=device, requires_grad=True)
        right = torch.randn(4, v, 3, device=device, requires_grad=True)
        weights = torch.randn(4, *_weight_shape(mode, 3, v, 4), device=device, requires_grad=True)
        cg = clebsch_gordan(1, 1, 1, device=device)
        leaves = (left, right, weights)
        first = torch.autograd.grad(
            tensor_product(left, right, cg, connection_mode=mode, weights=weights).sum(), leaves, create_graph=True
        )
        first_ref = torch.autograd.grad(
            _reference(left, right, cg, connection_mode=mode, weights=weights).sum(), leaves, create_graph=True
        )
        torch.testing.assert_close(
            torch.autograd.grad(sum(t.square().sum() for t in first), leaves),
            torch.autograd.grad(sum(t.square().sum() for t in first_ref), leaves),
            atol=1e-3,
            rtol=1e-3,
        )

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("mode", MODES)
    def test_compile(self, device, mode):
        compiled = torch.compile(tensor_product, fullgraph=True, dynamic=True)
        for batches in (5, 11):
            _verify(device, mode, batches=batches, op=compiled)

    @pytest.mark.usefixtures("compiler_cache")
    def test_differentiation_and_mask(self, cuda):
        cg = clebsch_gordan(1, 1, 1, device=cuda)
        leaves = (
            torch.randn(6, 2, 3, device=cuda, requires_grad=True),
            torch.randn(6, 3, 3, device=cuda, requires_grad=True),
            torch.randn(6, 2, 3, 4, device=cuda, requires_grad=True),
        )
        tangents = tuple(torch.randn_like(v) for v in leaves)

        def run(x, y, w):
            return tensor_product(x, y, cg, connection_mode="uvw", weights=w)

        def ref(x, y, w):
            return _reference(x, y, cg, connection_mode="uvw", weights=w)

        torch.testing.assert_close(
            torch.func.jvp(run, leaves, tangents), torch.func.jvp(ref, leaves, tangents), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            torch.func.grad(lambda x, y, w: run(x, y, w).sum(), argnums=(0, 1, 2))(*leaves),
            torch.func.grad(lambda x, y, w: ref(x, y, w).sum(), argnums=(0, 1, 2))(*leaves),
            atol=1e-4,
            rtol=1e-4,
        )
        mask = torch.tensor([True, False, True, True, False, True], device=cuda)
        actual = torch.compile(lambda x, y, w, m: run(x[m], y[m], w[m]), fullgraph=True)(*leaves, mask)
        expected = ref(*(v[mask] for v in leaves))
        seed = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            torch.autograd.grad(actual, leaves, seed), torch.autograd.grad(expected, leaves, seed), atol=1e-4, rtol=1e-4
        )
