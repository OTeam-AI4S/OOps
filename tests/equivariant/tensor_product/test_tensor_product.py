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

from oops import OOpsUnsupportedError, clebsch_gordan, tensor_product

MODES = ("uvw", "uvu", "uvv", "uuw", "uuu", "uvuv")
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _weight_shape(mode: str, left_channels: int, right_channels: int, output_channels: int) -> tuple[int, ...]:
    return {
        "uvw": (left_channels, right_channels, output_channels),
        "uvu": (left_channels, right_channels),
        "uvv": (left_channels, right_channels),
        "uuw": (left_channels, output_channels),
        "uuu": (left_channels,),
        "uvuv": (left_channels, right_channels),
    }[mode]


def _reference(left, right, coefficients, *, connection_mode, weights=None, normalization="component"):
    left_dim, right_dim, output_dim = coefficients.shape
    scale = {"component": math.sqrt(output_dim), "norm": math.sqrt(left_dim * right_dim), "none": 1.0}[normalization]
    products = torch.einsum("...ui,...vj,ijk->...uvk", left, right, coefficients * scale)
    if connection_mode.startswith("uu"):
        products = products.diagonal(dim1=-3, dim2=-2).mT
    if weights is None:
        if connection_mode == "uvu":
            return products.sum(-2)
        if connection_mode == "uvv":
            return products.sum(-3)
        if connection_mode == "uuw":
            return products.sum(-2, keepdim=True)
        return products.flatten(-3, -2) if connection_mode == "uvuv" else products
    equations = {
        "uvw": "...uvk,...uvw->...wk",
        "uvu": "...uvk,...uv->...uk",
        "uvv": "...uvk,...uv->...vk",
        "uuw": "...uk,...uw->...wk",
        "uuu": "...uk,...u->...uk",
        "uvuv": "...uvk,...uv->...uvk",
    }
    output = torch.einsum(equations[connection_mode], products, weights)
    return output.flatten(-3, -2) if connection_mode == "uvuv" else output


def _verify(
    device,
    mode,
    dtype=torch.float32,
    *,
    batches=17,
    weight_kind="batched",
    normalization="component",
    operation=tensor_product,
):
    right_channels = 4 if mode.startswith("uu") else 3
    left = torch.randn(batches, 4, 5, device=device, dtype=dtype, requires_grad=True)
    right = torch.randn(batches, right_channels, 3, device=device, dtype=dtype, requires_grad=True)
    coefficients = clebsch_gordan(2, 1, 2, device=device, dtype=dtype)
    weights = None
    if weight_kind != "none":
        lead = () if weight_kind == "shared" else (batches,)
        weights = torch.randn(
            *lead, *_weight_shape(mode, 4, right_channels, 3), device=device, dtype=dtype, requires_grad=True
        )
    actual = operation(left, right, coefficients, connection_mode=mode, weights=weights, normalization=normalization)
    operands = (left, right) if weights is None else (left, right, weights)
    ref_operands = tuple(value.detach().double().requires_grad_() for value in operands)
    ref_weights = None if weights is None else ref_operands[2]
    expected = _reference(
        ref_operands[0],
        ref_operands[1],
        coefficients.double(),
        connection_mode=mode,
        weights=ref_weights,
        normalization=normalization,
    )
    tol = 6e-2 if dtype in (torch.float16, torch.bfloat16) else 5e-4
    torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=tol)
    upstream = torch.randn_like(actual)
    for observed, desired in zip(
        torch.autograd.grad(actual, operands, upstream),
        torch.autograd.grad(expected, ref_operands, upstream.double()),
        strict=True,
    ):
        if dtype in (torch.float16, torch.bfloat16):
            assert float((observed.double() - desired).norm() / desired.norm().clamp_min(1.0)) < 5e-2
        else:
            torch.testing.assert_close(observed.double(), desired, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
class TestTensorProduct:
    @pytest.mark.parametrize("mode", MODES)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("weight_kind", ("batched", "shared"))
    def test_forward_and_backward(self, device, mode, dtype, weight_kind):
        if device.type == "cpu" and dtype is torch.float16:
            pytest.skip("CPU float16 contraction accuracy is not targeted")
        _verify(device, mode, dtype, batches=68 if weight_kind == "shared" else 9, weight_kind=weight_kind)

    @pytest.mark.parametrize("mode", ("uvu", "uvv", "uuw", "uuu", "uvuv"))
    @pytest.mark.parametrize("normalization", ("component", "norm", "none"))
    def test_unweighted_modes(self, device, mode, normalization):
        _verify(device, mode, weight_kind="none", normalization=normalization)

    @pytest.mark.parametrize("mode", MODES)
    def test_negative_view(self, device, mode, logical_negative_view):
        right_channels = 4 if mode.startswith("uu") else 3
        left = torch.randn(5, 5, 8, device=device)[:, :, ::2].mT.detach().requires_grad_()
        right = torch.randn(5, 3, right_channels * 2, device=device)[:, :, ::2].mT.detach().requires_grad_()
        weights = torch.randn(5, *_weight_shape(mode, 4, right_channels, 3), device=device, requires_grad=True)
        coefficients = clebsch_gordan(2, 1, 2, device=device).clone().requires_grad_()
        operands = (left, right, coefficients, weights)
        actual = tensor_product(
            *(logical_negative_view(v) for v in operands[:3]),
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

    @pytest.mark.parametrize("mode", ("uvw", "uvu", "uuu", "uvuv"))
    def test_higher_order_backward(self, device, mode):
        right_channels = 3 if mode == "uuu" else 2
        left = torch.randn(4, 3, 3, device=device, requires_grad=True)
        right = torch.randn(4, right_channels, 3, device=device, requires_grad=True)
        weights = torch.randn(4, *_weight_shape(mode, 3, right_channels, 4), device=device, requires_grad=True)
        coefficients = clebsch_gordan(1, 1, 1, device=device)
        if device.type == "cuda":
            with pytest.raises(OOpsUnsupportedError, match="higher-order"):
                torch.autograd.grad(
                    tensor_product(left, right, coefficients, connection_mode=mode, weights=weights).sum(),
                    (left, right, weights),
                    create_graph=True,
                )
            return
        first = torch.autograd.grad(
            tensor_product(left, right, coefficients, connection_mode=mode, weights=weights).sum(),
            (left, right, weights),
            create_graph=True,
        )
        first_ref = torch.autograd.grad(
            _reference(left, right, coefficients, connection_mode=mode, weights=weights).sum(),
            (left, right, weights),
            create_graph=True,
        )
        torch.testing.assert_close(
            torch.autograd.grad(sum(term.square().sum() for term in first), (left, right, weights)),
            torch.autograd.grad(sum(term.square().sum() for term in first_ref), (left, right, weights)),
            atol=1e-3,
            rtol=1e-3,
        )

    @pytest.mark.parametrize("mode", ("uvw", "uvu", "uvv", "uuu", "uvuv"))
    def test_high_degree_coefficients(self, device, mode):
        right_channels = 2 if mode.startswith("uu") else 3
        left = torch.randn(5, 2, 17, device=device, dtype=torch.float64, requires_grad=True)
        right = torch.randn(5, right_channels, 17, device=device, dtype=torch.float64, requires_grad=True)
        coefficients = torch.randn(17, 17, 19, device=device, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(
            5, *_weight_shape(mode, 2, right_channels, 3), device=device, dtype=torch.float64, requires_grad=True
        )
        operands = (left, right, coefficients, weights)
        ref_operands = tuple(value.detach().clone().requires_grad_() for value in operands)
        actual = tensor_product(left, right, coefficients, connection_mode=mode, weights=weights)
        expected = _reference(*ref_operands[:3], connection_mode=mode, weights=ref_operands[3])
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, upstream),
            torch.autograd.grad(expected, ref_operands, upstream),
            atol=1e-10,
            rtol=1e-10,
        )

    @pytest.mark.usefixtures("compiler_cache")
    @pytest.mark.parametrize("mode", MODES)
    def test_compile(self, device, mode):
        compiled = torch.compile(tensor_product, fullgraph=True, dynamic=True)
        for batches in (5, 11):
            _verify(device, mode, batches=batches, operation=compiled)
