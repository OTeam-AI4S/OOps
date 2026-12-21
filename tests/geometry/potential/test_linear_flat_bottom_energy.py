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

from oops import OOpsUnsupportedError, linear_flat_bottom_energy

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
KINDS = ("standard", "broadcast", "negative", "strided", "large", "inverted", "scalar", "nonfinite", "empty")


@pytest.mark.usefixtures("compiler_cache")
class TestLinearFlatBottomEnergy:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("kind", KINDS)
    def test_forward_and_backward(
        self, device, dtype, kind, linear_flat_bottom_case, linear_flat_bottom_reference, verify_linear_flat_bottom
    ):
        reference_energy, _ = linear_flat_bottom_reference
        verify_linear_flat_bottom(
            linear_flat_bottom_energy,
            reference_energy,
            linear_flat_bottom_case(device, dtype, kind),
            kind=kind,
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_compile(self, device, linear_flat_bottom_reference, verify_linear_flat_bottom):
        reference_energy, _ = linear_flat_bottom_reference
        compiled = torch.compile(linear_flat_bottom_energy, fullgraph=True, dynamic=True)
        for num_rows, num_columns in ((3, 16), (9, 33)):
            operands = (
                torch.linspace(-4.0, 4.0, num_rows * num_columns, device=device).reshape(num_rows, num_columns),
                torch.linspace(0.5, 2.5, num_columns, device=device),
                torch.tensor(-1.0, device=device),
                torch.linspace(0.5, 2.0, num_rows, device=device).unsqueeze(1),
            )
            verify_linear_flat_bottom(compiled, reference_energy, operands)

        value = torch.tensor([-2.0, 0.5, 3.5], device=device, requires_grad=True)
        slope = torch.tensor([2.0], device=device, requires_grad=True)
        lower_bound, upper_bound = torch.tensor(0.0, device=device), torch.tensor(2.0, device=device)
        torch.testing.assert_close(
            torch.func.grad(lambda x, s: linear_flat_bottom_energy(x, s, lower_bound, upper_bound).sum(), (0, 1))(
                value, slope
            ),
            torch.func.grad(lambda x, s: reference_energy(x, s, lower_bound, upper_bound).sum(), (0, 1))(value, slope),
        )
        tangents = (torch.ones_like(value), torch.ones_like(slope))
        torch.testing.assert_close(
            torch.func.jvp(
                lambda x, s: linear_flat_bottom_energy(x, s, lower_bound, upper_bound), (value, slope), tangents
            ),
            torch.func.jvp(lambda x, s: reference_energy(x, s, lower_bound, upper_bound), (value, slope), tangents),
        )
        (gx,) = torch.autograd.grad(
            linear_flat_bottom_energy(value, slope, lower_bound, upper_bound).sum(), value, create_graph=True
        )
        (gx_ref,) = torch.autograd.grad(
            reference_energy(value, slope, lower_bound, upper_bound).sum(), value, create_graph=True
        )
        torch.testing.assert_close(torch.autograd.grad(gx.sum(), slope)[0], torch.autograd.grad(gx_ref.sum(), slope)[0])

    def test_deterministic(self, cuda, monkeypatch):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        x = torch.randn((32, 16), device=cuda, requires_grad=True)
        k_same = torch.ones_like(x, requires_grad=True)
        k_bcast = torch.ones((1, 16), device=cuda, requires_grad=True)
        a, b = x.new_tensor(-0.5), x.new_tensor(0.5)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
        assert torch.autograd.grad(linear_flat_bottom_energy(x, k_same, a, b).sum(), (x, k_same))[0].shape == x.shape
        assert torch.autograd.grad(linear_flat_bottom_energy(x, k_bcast.detach(), a, b).sum(), x)[0].shape == x.shape
        with pytest.raises(OOpsUnsupportedError, match="atomics"):
            torch.autograd.grad(linear_flat_bottom_energy(x, k_bcast, a, b).sum(), k_bcast)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
        with pytest.warns(UserWarning, match="atomics"):
            torch.autograd.grad(linear_flat_bottom_energy(x, k_bcast, a, b).sum(), k_bcast)
