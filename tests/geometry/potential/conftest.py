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


def _reference_linear_flat_bottom_energy(
    value: torch.Tensor, slope: torch.Tensor, lower_bound: torch.Tensor, upper_bound: torch.Tensor
) -> torch.Tensor:
    value, slope, lower_bound, upper_bound = torch.broadcast_tensors(value, slope, lower_bound, upper_bound)
    below, above = value < lower_bound, value > upper_bound
    energy = torch.zeros_like(value)
    energy[below] = slope[below] * (lower_bound[below] - value[below])
    energy[above] = slope[above] * (value[above] - upper_bound[above])
    return energy


def _reference_linear_flat_bottom_derivative(
    value: torch.Tensor, slope: torch.Tensor, lower_bound: torch.Tensor, upper_bound: torch.Tensor
) -> torch.Tensor:
    value, slope, lower_bound, upper_bound = torch.broadcast_tensors(value, slope, lower_bound, upper_bound)
    below, above = value < lower_bound, value > upper_bound
    derivative = torch.zeros_like(value)
    derivative[below] = -slope[below]
    derivative[above] = slope[above]
    return derivative


def _tolerance(dtype: torch.dtype, *, large: bool = False) -> dict[str, float]:
    if dtype in (torch.float16, torch.bfloat16):
        return {"atol": 2e-1, "rtol": 6e-2} if large else {"atol": 2e-2, "rtol": 2e-2}
    if dtype is torch.float32:
        return {"atol": 4e-4, "rtol": 4e-4} if large else {"atol": 2e-5, "rtol": 2e-5}
    return {"atol": 1e-10, "rtol": 1e-10}


@pytest.fixture
def potential_tolerance():
    return _tolerance


@pytest.fixture
def linear_flat_bottom_reference():
    return _reference_linear_flat_bottom_energy, _reference_linear_flat_bottom_derivative


@pytest.fixture
def linear_flat_bottom_case():
    def make(device: torch.device, dtype: torch.dtype, kind: str = "standard"):
        def t(x):
            return torch.tensor(x, device=device, dtype=dtype)

        if kind == "standard":
            return t([-2.0, 0.0, 1.0, 3.5]), t([1.5, 2.0, -1.0, 2.5]), t(0.0), t(2.0)
        if kind in ("broadcast", "negative"):
            val = t([[[-2.0, 0.0, 1.0], [2.0, 3.0, 0.5]], [[4.0, -1.0, 0.0], [1.0, 2.0, 3.0]]])
            return val, t([[[2.0], [3.0]]]), t([0.0, 1.0, 2.0]), t([2.0, 3.0, 4.0])
        if kind == "strided":
            return (
                torch.linspace(-4.0, 6.0, 48, device=device, dtype=dtype).reshape(2, 3, 8)[..., ::2],
                torch.linspace(0.5, 4.0, 16, device=device, dtype=dtype).reshape(2, 1, 8)[..., ::2],
                torch.linspace(-2.0, 2.0, 8, device=device, dtype=dtype)[::2],
                torch.linspace(1.0, 5.0, 8, device=device, dtype=dtype)[::2],
            )
        if kind == "large":
            gen = torch.Generator(device=device).manual_seed(109)
            rows, cols = (32, 128) if device.type == "cpu" else (256, 600)
            return (
                torch.randn((rows, cols), generator=gen, device=device, dtype=dtype) * 3.0,
                torch.linspace(0.5, 2.5, rows, device=device, dtype=dtype).unsqueeze(1),
                torch.linspace(-1.5, -0.5, cols, device=device, dtype=dtype),
                torch.linspace(0.5, 1.5, rows, device=device, dtype=dtype).unsqueeze(1),
            )
        if kind == "inverted":
            return t([-1.0, 0.5, 1.0, 4.0]), t([2.0, 4.0, 6.0, 8.0]), t(3.0), t(0.0)
        if kind == "scalar":
            return t(1.5), t([1.0, 2.0, -3.0]), t([[0.0], [2.0], [1.0]]), t([[1.0], [3.0], [4.0]])
        if kind == "nonfinite":
            return (
                t([torch.nan, torch.inf, -torch.inf, 0.5, 4.0]),
                t([torch.nan, torch.inf, 2.0, 1.0, -3.0]),
                t(1.0),
                t(3.0),
            )
        return torch.empty((2, 0), device=device, dtype=dtype), t([2.0]), t(0.0), t(2.0)

    return make


@pytest.fixture
def verify_linear_flat_bottom(logical_negative_view):
    def verify(operation, reference, operands, *, kind: str = "standard"):
        dtype = operands[0].dtype
        actual_ops = tuple(tensor.detach().clone().requires_grad_(True) for tensor in operands)
        ref_ops = tuple(tensor.detach().clone().requires_grad_(True) for tensor in operands)
        view = logical_negative_view if kind == "negative" else lambda x: x
        with torch.autocast(operands[0].device.type, enabled=dtype is not torch.float64):
            actual = operation(*(view(t) for t in actual_ops))
        expected = reference(*(view(t) for t in ref_ops))
        limits, equal_nan = _tolerance(dtype, large=(kind == "large")), kind == "nonfinite"
        assert actual.dtype is dtype and actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, equal_nan=equal_nan, **limits)

        upstream = (
            logical_negative_view(torch.linspace(-1.5, 2.0, actual.numel(), device=actual.device, dtype=dtype)).reshape(
                actual.shape
            )
            if kind == "negative"
            else torch.ones_like(actual)
        )
        for grad, expected_grad, op in zip(
            torch.autograd.grad(actual, actual_ops, upstream, allow_unused=True),
            torch.autograd.grad(expected, ref_ops, upstream, allow_unused=True),
            actual_ops,
            strict=True,
        ):
            torch.testing.assert_close(
                torch.zeros_like(op) if grad is None else grad,
                torch.zeros_like(op) if expected_grad is None else expected_grad,
                equal_nan=equal_nan,
                **limits,
            )

    return verify
