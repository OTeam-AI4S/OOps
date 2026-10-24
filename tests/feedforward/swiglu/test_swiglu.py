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

from oops import float32_dot_precision, swiglu

from ._swiglu_cases import Case, SwiGLUChecks


class TestSwiGLU(SwiGLUChecks):
    operator = staticmethod(swiglu)
    grouped = False

    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(dtype=torch.float32), id="dense-fp32"),
            pytest.param(Case(dtype=torch.float16, layout="strided"), id="strided-fp16"),
            pytest.param(Case(dtype=torch.bfloat16, layout="batched"), id="batched-bf16"),
            pytest.param(Case(dtype=torch.bfloat16, layout="strided_weights", counts=(65,)), id="strided-weights-bf16"),
            pytest.param(Case(dtype=torch.bfloat16, layout="nested", master=True), id="nested-autocast-bf16"),
            pytest.param(Case(dtype=torch.float16, layout="transposed", master=True), id="transposed-autocast-fp16"),
            pytest.param(Case(counts=(0,)), id="empty-dense"),
            pytest.param(Case(active=(0,)), id="input-grad-only"),
            pytest.param(Case(active=(1,)), id="gate-grad-only"),
            pytest.param(Case(active=(2,)), id="up-grad-only"),
            pytest.param(Case(dtype=torch.bfloat16, counts=(2051,), channels=33, hidden=67), id="multisplit-bf16"),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(19)
        self.verify(cuda, case)

    def test_precision_controls(self, cuda: torch.device) -> None:
        torch.manual_seed(29)
        if torch.cuda.get_device_capability(cuda)[0] >= 8:
            with float32_dot_precision("tf32"):
                x = torch.randn(33, 32, device=cuda, dtype=torch.float32, requires_grad=True)
                gw = torch.randn(64, 32, device=cuda, dtype=torch.float32, requires_grad=True) * 0.1
                uw = torch.randn(64, 32, device=cuda, dtype=torch.float32, requires_grad=True) * 0.1
                dw = torch.randn(32, 64, device=cuda, dtype=torch.float32, requires_grad=True) * 0.1
                out = swiglu(x, gate_weight=gw, up_weight=uw, down_weight=dw)
                grads = torch.autograd.grad(out.sum(), (x, gw, uw, dw))
                assert all(g.isfinite().all() for g in grads)

        matmul = torch.backends.cuda.matmul
        prev = matmul.allow_fp16_accumulation
        try:
            matmul.allow_fp16_accumulation = True
            self.verify(cuda, Case(dtype=torch.float16, counts=(65,), channels=32, hidden=64))
        finally:
            matmul.allow_fp16_accumulation = prev
