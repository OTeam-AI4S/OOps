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

from oops import grouped_swiglu

from ._swiglu_cases import Case, SwiGLUChecks, _offsets


class TestGroupedSwiGLU(SwiGLUChecks):
    operator = staticmethod(grouped_swiglu)
    grouped = True

    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(dtype=torch.float32), id="grouped-fp32"),
            pytest.param(Case(dtype=torch.float16, layout="strided"), id="grouped-strided-fp16"),
            pytest.param(Case(dtype=torch.bfloat16, layout="strided_weights"), id="grouped-bf16"),
            pytest.param(Case(dtype=torch.bfloat16, master=True), id="grouped-autocast-bf16"),
            pytest.param(Case(counts=(0, 0, 0, 0)), id="grouped-empty"),
            pytest.param(Case(dtype=torch.float16, active=(1, 3)), id="grouped-partial-grad"),
            pytest.param(
                Case(dtype=torch.float32, layout="strided_weights", active=(0, 2)), id="grouped-fp32-strided-w"
            ),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(19)
        self.verify(cuda, case)

    @pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64])
    def test_negative_view(self, cuda: torch.device, logical_negative_view, offsets_dtype: torch.dtype) -> None:
        torch.manual_seed(27)
        case = Case(dtype=torch.float16, layout="strided_weights")
        raw = torch.randn((sum(case.counts), case.channels), device=cuda, dtype=case.dtype) * 0.2
        refs = tuple(t.detach().clone().requires_grad_() for t in (raw, *self._weights(case, cuda)))
        leaves = tuple(logical_negative_view(t.detach()).requires_grad_() for t in refs)
        offsets = logical_negative_view(_offsets(case.counts, cuda, dtype=offsets_dtype).repeat_interleave(2)[::2])
        actual = self._call(leaves[0], leaves[1:], offsets)
        expected = self._reference(case, refs[0], refs[1:])
        torch.testing.assert_close(actual, expected, rtol=6e-2, atol=2e-2)
        upstream = logical_negative_view(torch.randn_like(actual) * 0.2)
        for got, want in zip(
            torch.autograd.grad(actual, leaves, upstream),
            torch.autograd.grad(expected, refs, upstream),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=6e-2, atol=2e-2)
