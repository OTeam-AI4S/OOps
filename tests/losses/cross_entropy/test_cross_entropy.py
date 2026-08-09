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
from torch.nn import functional as F

from oops import cross_entropy


@pytest.mark.usefixtures("compiler_cache")
class TestCrossEntropy:
    @pytest.mark.parametrize(
        ("dtype", "shape", "smoothing", "strided", "deterministic"),
        [
            (torch.float32, (128, 64), 0.0, False, False),
            (torch.float16, (64, 32), 0.0, False, False),
            (torch.bfloat16, (64, 32), 0.0, False, False),
            (torch.float32, (33, 257), 0.05, True, False),
            (torch.bfloat16, (16, 67), 0.05, False, True),
            (torch.float32, (8, 67), 1.0, False, False),
            (torch.float32, (8, 4097), 0.05, False, False),
            (torch.float32, (0, 0), 0.0, False, False),
        ],
    )
    def test_forward_and_backward(self, cuda, dtype, shape, smoothing, strided, deterministic):
        torch.manual_seed(1016)
        rows, classes = shape
        logits = torch.randn((classes, rows) if strided else shape, device=cuda, dtype=dtype)
        if strided:
            logits = logits.T
        labels = (
            torch.randint(classes, (rows * 2 if strided else rows,), device=cuda)[:: 2 if strided else 1]
            if rows
            else torch.empty((0,), device=cuda, dtype=torch.long)
        )
        logits.requires_grad_(True)
        reference = logits.detach().float().requires_grad_(True)

        prev, prev_warn = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        try:
            torch.use_deterministic_algorithms(deterministic)
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not torch.float32):
                actual = cross_entropy(logits, labels, label_smoothing=smoothing)
            expected = F.cross_entropy(reference, labels, reduction="none", label_smoothing=smoothing)
            upstream = torch.randn_like(actual)
            (grad_actual,) = torch.autograd.grad(actual, logits, upstream)
            (grad_expected,) = torch.autograd.grad(expected, reference, upstream.float())
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=prev_warn)

        tol = 1e-5 if dtype is torch.float32 else 2e-2
        torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)
        torch.testing.assert_close(grad_actual, grad_expected.to(dtype), atol=tol, rtol=tol)

    def test_compiled(self, cuda):
        compiled = torch.compile(cross_entropy, fullgraph=True, dynamic=True)
        for rows, classes in ((33, 17), (31, 65)):
            logits = torch.randn(rows, classes, device=cuda, requires_grad=True)
            labels = torch.randint(classes, (rows,), device=cuda)
            ref = logits.detach().clone().requires_grad_(True)
            actual = compiled(logits, labels, label_smoothing=0.05)
            expected = F.cross_entropy(ref, labels, reduction="none", label_smoothing=0.05)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits, upstream)[0],
                torch.autograd.grad(expected, ref, upstream)[0],
                atol=1e-5,
                rtol=1e-5,
            )
