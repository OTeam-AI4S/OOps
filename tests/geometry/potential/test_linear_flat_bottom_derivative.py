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

from oops import OOpsUnsupportedError, linear_flat_bottom_derivative

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
KINDS = ("standard", "broadcast", "negative", "strided", "large", "inverted", "scalar", "nonfinite", "empty")


@pytest.mark.usefixtures("compiler_cache")
class TestLinearFlatBottomDerivative:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("kind", KINDS)
    def test_forward_and_backward(
        self, device, dtype, kind, linear_flat_bottom_case, linear_flat_bottom_reference, verify_linear_flat_bottom
    ):
        _, reference_derivative = linear_flat_bottom_reference
        verify_linear_flat_bottom(
            linear_flat_bottom_derivative,
            reference_derivative,
            linear_flat_bottom_case(device, dtype, kind),
            kind=kind,
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_compile(self, device, linear_flat_bottom_reference, verify_linear_flat_bottom):
        _, reference_derivative = linear_flat_bottom_reference
        compiled = torch.compile(linear_flat_bottom_derivative, fullgraph=True, dynamic=True)
        for num_rows, num_columns in ((3, 16), (9, 33)):
            operands = (
                torch.linspace(-4.0, 4.0, num_rows * num_columns, device=device).reshape(num_rows, num_columns),
                torch.linspace(0.5, 2.5, num_columns, device=device),
                torch.tensor(-1.0, device=device),
                torch.linspace(0.5, 2.0, num_rows, device=device).unsqueeze(1),
            )
            verify_linear_flat_bottom(compiled, reference_derivative, operands)

        value = torch.tensor([-2.0, 0.5, 3.5], device=device)
        slope = torch.tensor([2.0], device=device, requires_grad=True)
        lower_bound, upper_bound = torch.tensor(0.0, device=device), torch.tensor(2.0, device=device)
        torch.testing.assert_close(
            torch.func.grad(lambda s: linear_flat_bottom_derivative(value, s, lower_bound, upper_bound).sum())(slope),
            torch.func.grad(lambda s: reference_derivative(value, s, lower_bound, upper_bound).sum())(slope),
        )
        torch.testing.assert_close(
            torch.func.jvp(
                lambda s: linear_flat_bottom_derivative(value, s, lower_bound, upper_bound),
                (slope,),
                (torch.ones_like(slope),),
            ),
            torch.func.jvp(
                lambda s: reference_derivative(value, s, lower_bound, upper_bound),
                (slope,),
                (torch.ones_like(slope),),
            ),
        )
        upstream = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
        (gs,) = torch.autograd.grad(
            linear_flat_bottom_derivative(value, slope, lower_bound, upper_bound), slope, upstream, create_graph=True
        )
        (gs_ref,) = torch.autograd.grad(
            reference_derivative(value, slope, lower_bound, upper_bound), slope, upstream, create_graph=True
        )
        torch.testing.assert_close(
            torch.autograd.grad(gs.sum(), upstream)[0], torch.autograd.grad(gs_ref.sum(), upstream)[0]
        )

    def test_deterministic(self, cuda, monkeypatch):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        x = torch.randn((32, 16), device=cuda)
        k_same = torch.ones_like(x, requires_grad=True)
        k_bcast = torch.ones((1, 16), device=cuda, requires_grad=True)
        a, b = x.new_tensor(-0.5), x.new_tensor(0.5)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
        assert torch.autograd.grad(linear_flat_bottom_derivative(x, k_same, a, b).sum(), k_same)[0].shape == x.shape
        with pytest.raises(OOpsUnsupportedError, match="atomics"):
            torch.autograd.grad(linear_flat_bottom_derivative(x, k_bcast, a, b).sum(), k_bcast)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
        with pytest.warns(UserWarning, match="atomics"):
            torch.autograd.grad(linear_flat_bottom_derivative(x, k_bcast, a, b).sum(), k_bcast)
