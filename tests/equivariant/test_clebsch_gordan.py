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

from oops import clebsch_gordan

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


class TestClebschGordan:
    def test_functional_coefficients(self):
        apply = torch.func.functionalize(lambda x: x * clebsch_gordan(1, 1, 0))
        expected = torch.eye(3).unsqueeze(-1) / math.sqrt(3)
        torch.testing.assert_close(apply(torch.ones_like(expected)), expected)
        result = torch.empty_like(expected)
        result.copy_(clebsch_gordan(1, 1, 0))
        torch.testing.assert_close(result, expected)

    def test_vector_couplings(self):
        scalar = clebsch_gordan(1, 1, 0, dtype=torch.float64)
        torch.testing.assert_close(scalar.squeeze(-1), torch.eye(3, dtype=torch.float64) / math.sqrt(3))
        vector = clebsch_gordan(1, 1, 1, dtype=torch.float64)
        basis = torch.eye(3, dtype=torch.float64)
        torch.testing.assert_close(vector, torch.linalg.cross(basis[:, None, :], basis[None, :, :]) / math.sqrt(6))
        quadrupole = clebsch_gordan(1, 1, 2, dtype=torch.float64)
        torch.testing.assert_close(
            torch.einsum("ijk,ijl->kl", quadrupole, quadrupole), torch.eye(5, dtype=torch.float64) / 5
        )
        assert float(torch.einsum("ijk,ijl->kl", vector, quadrupole).abs().max()) < 1e-12

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_parity_and_dtypes(self, device, dtype):
        allowed = clebsch_gordan(2, 1, 2, parity=(1, -1, -1), dtype=dtype, device=device)
        expected = clebsch_gordan(2, 1, 2, dtype=torch.float64, device="cpu").to(device=device, dtype=dtype)
        assert allowed.dtype is dtype and allowed.device.type == device.type
        torch.testing.assert_close(allowed, expected)
        allowed.zero_()
        clebsch_gordan(2, 1, 2, dtype=dtype, device=device).zero_()
        torch.testing.assert_close(clebsch_gordan(2, 1, 2, dtype=dtype, device=device), expected)
        forbidden = clebsch_gordan(2, 1, 2, parity=(1, -1, 1), dtype=dtype, device=device)
        torch.testing.assert_close(forbidden, torch.zeros(5, 3, 5, dtype=dtype, device=device))

    @pytest.mark.usefixtures("compiler_cache")
    def test_compile(self, cuda):
        apply = lambda x: x @ clebsch_gordan(2, 1, 2, dtype=x.dtype, device=x.device)[:, 0, :]  # noqa: E731
        features = torch.randn(4, 5, device=cuda, requires_grad=True)
        actual, expected = torch.compile(apply, fullgraph=True)(features), apply(features)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), features), torch.autograd.grad(expected.sum(), features)
        )

    def test_cuda_graph(self, cuda):
        warm_ref, features, graph = (
            clebsch_gordan(1, 1, 2, device=cuda),
            torch.ones(5, device=cuda),
            torch.cuda.CUDAGraph(),
        )
        with torch.cuda.graph(graph):
            output = (
                clebsch_gordan(1, 1, 2, device=cuda)[0, 0] + clebsch_gordan(5, 1, 4, device=cuda)[0, 0, :5]
            ) * features
        graph.replay()
        torch.testing.assert_close(output, warm_ref[0, 0] + clebsch_gordan(5, 1, 4, device=cuda)[0, 0, :5])
