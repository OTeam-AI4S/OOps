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

from oops import weighted_mean

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _reference(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    x, w = torch.broadcast_tensors(values.double(), weights.double())
    x = torch.where((w == 0) & ~torch.isfinite(x), 0.0, x)
    denom = w.sum(-1)
    present = denom != 0
    return torch.where(present, (x * w).sum(-1) / torch.where(present, denom, 1.0), float("nan"))


def _dense_case(device: torch.device, dtype: torch.dtype, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(841)
    t = lambda data: torch.tensor(data, device=device, dtype=dtype)  # noqa: E731
    cases = {
        "broadcast_values": lambda: (t([2.0, 8.0, -4.0]), t([[1.0, 0.0, 3.0], [0.5, 1.0, 0.5]])),
        "broadcast_weights": lambda: (t([[6.0, 1.0, -5.0], [-4.0, 2.0, 8.0]]), t([[1.0, 0.5, 2.0]])),
        "signed": lambda: (t([[2.0, 8.0, 4.0], [3.0, 1.0, 5.0]]), t([[1.0, -2.0, 3.0], [2.0, 1.0, -1.0]])),
        "zero_masked_nonfinite": lambda: (
            t([[20.0, 80.0, float("nan")], [2.0, 6.0, float("inf")]]),
            t([1.0, 1.0, 0.0]),
        ),
        "absent": lambda: (
            torch.randn((2, 5), device=device, dtype=dtype),
            torch.zeros((1, 5), device=device, dtype=dtype),
        ),
        "empty": lambda: (
            torch.empty((2, 0), device=device, dtype=dtype),
            torch.ones((1, 0), device=device, dtype=dtype),
        ),
    }
    if kind in cases:
        return cases[kind]()
    return (
        torch.randn((2, 13, 3), device=device, dtype=dtype).transpose(1, 2),
        torch.rand((2, 3, 13), device=device, dtype=dtype) + 0.25,
    )


@pytest.mark.usefixtures("compiler_cache")
class TestWeightedMean:
    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        "kind",
        ["strided", "broadcast_values", "broadcast_weights", "signed", "zero_masked_nonfinite", "absent", "empty"],
    )
    def test_dense(self, device, dtype, kind):
        values, weights = (v.requires_grad_(True) for v in _dense_case(device, dtype, kind))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = weighted_mean(values, weights)
        assert actual.dtype is dtype
        ref_x = values.detach().double().requires_grad_(True)
        ref_w = weights.detach().double().requires_grad_(True)
        expected = _reference(ref_x, ref_w)
        torch.testing.assert_close(actual, expected.to(dtype), equal_nan=True)

        cotangent = torch.ones_like(actual)
        dx, dw = torch.autograd.grad(actual, (values, weights), cotangent)
        ref_dx, ref_dw = torch.autograd.grad(expected, (ref_x, ref_w), cotangent.double())
        torch.testing.assert_close(dx, ref_dx.to(dtype), equal_nan=True)
        torch.testing.assert_close(dw, ref_dw.to(dtype), equal_nan=True)

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("weight_dtype", [torch.bool, torch.int32, torch.int64])
    def test_integer_weights(self, device, dtype, weight_dtype):
        values = torch.tensor(
            [[2.0, 4.0, 8.0, 6.0], [1.0, 3.0, 5.0, 7.0]], device=device, dtype=dtype, requires_grad=True
        )
        weights = torch.tensor(
            [1, 0, 1, 1] if weight_dtype is torch.bool else [2, 0, 3, 1], device=device, dtype=weight_dtype
        )
        actual = weighted_mean(values, weights)
        ref_x = values.detach().double().requires_grad_(True)
        expected = _reference(ref_x, weights)
        torch.testing.assert_close(actual, expected.to(dtype))
        seed = torch.tensor([1.0, -0.5], device=device, dtype=dtype)
        torch.testing.assert_close(
            torch.autograd.grad(actual, values, seed)[0],
            torch.autograd.grad(expected, ref_x, seed.double())[0].to(dtype),
        )

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("mode", ["paired", "multi_ragged", "dense_values"])
    def test_nested_inputs(self, device, dtype, mode):
        torch.manual_seed(19)
        if mode == "dense_values":
            values = torch.tensor([[2.0], [6.0]], device=device, dtype=dtype, requires_grad=True)
            w_parts = [
                torch.tensor([1.0, 3.0], device=device, dtype=dtype, requires_grad=True),
                torch.tensor([2.0, 1.0, 1.0], device=device, dtype=dtype, requires_grad=True),
            ]
            actual = weighted_mean(values, NestedTensor(w_parts, ragged_dims=(0,)))
            expected = torch.stack([_reference(v, w) for v, w in zip(values.unbind(0), w_parts, strict=True)])
            torch.testing.assert_close(actual, expected.to(dtype))
            leaves, seed = (values, *w_parts), torch.ones_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, leaves, seed),
                tuple(g.to(dtype) for g in torch.autograd.grad(expected, leaves, seed.double())),
            )
            return

        shapes = ((3,), (0,), (5,)) if mode == "paired" else ((2, 3), (0, 4), (1, 2))
        ragged = (0,) if mode == "paired" else (0, 1)
        x_parts = [torch.randn(s, device=device, dtype=dtype, requires_grad=True) for s in shapes]
        w_parts = [(torch.rand(s, device=device, dtype=dtype) + 0.25).requires_grad_(True) for s in shapes]
        result = weighted_mean(NestedTensor(x_parts, ragged_dims=ragged), NestedTensor(w_parts, ragged_dims=ragged))
        elements = [_reference(x, w) for x, w in zip(x_parts, w_parts, strict=True)]
        actual = result.values() if isinstance(result, NestedTensor) else result
        expected = torch.cat(elements) if mode == "multi_ragged" else torch.stack(elements)
        torch.testing.assert_close(actual, expected.to(dtype), equal_nan=True)
        seed = torch.nan_to_num(torch.ones_like(actual), 0.0)
        leaves = (*x_parts, *w_parts)
        torch.testing.assert_close(
            torch.autograd.grad(torch.nan_to_num(actual, 0.0), leaves, seed),
            tuple(g.to(dtype) for g in torch.autograd.grad(torch.nan_to_num(expected, 0.0), leaves, seed.double())),
        )

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_compiled(self, device, dtype):
        compiled = torch.compile(weighted_mean, fullgraph=True, dynamic=True)
        for shape in ((3, 5), (4, 7)):
            values = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
            weights = (torch.rand(shape, device=device, dtype=dtype) + 0.25).requires_grad_(True)
            actual = compiled(values, weights)
            ref_x, ref_w = values.detach().double().requires_grad_(True), weights.detach().double().requires_grad_(True)
            expected = _reference(ref_x, ref_w)
            torch.testing.assert_close(actual, expected.to(dtype))
            seed = torch.ones_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (values, weights), seed),
                tuple(g.to(dtype) for g in torch.autograd.grad(expected, (ref_x, ref_w), seed.double())),
            )
