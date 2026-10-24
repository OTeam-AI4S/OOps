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

from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import accumulate

import pytest
import torch
from torch.nn import functional as F

from oops import grouped_mm

_TOLERANCE = {
    torch.float32: (4e-4, 4e-5),
    torch.float16: (8e-3, 2e-3),
    torch.bfloat16: (5e-2, 1e-2),
}


@dataclass(frozen=True)
class Case:
    counts: tuple[int, ...] = (3, 0, 17, 1)
    inputs: int = 37
    outputs: int = 45
    dtype: torch.dtype = torch.float32
    offsets_dtype: torch.dtype = torch.int64
    active: tuple[bool, bool] = (True, True)
    strided: bool = False
    masters: bool = False


def _reference(input, weight, counts, target_dtype):
    pieces, start = [], 0
    for expert, count in enumerate(counts):
        x = input[start : start + count].to(target_dtype).float()
        pieces.append(F.linear(x, weight[expert].to(target_dtype).float()).to(target_dtype))
        start += count
    return torch.cat(pieces)


def _operands(
    case: Case, device: torch.device
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    dtype = torch.float32 if case.masters else case.dtype
    rows, groups = sum(case.counts), len(case.counts)
    if case.strided:
        input = torch.randn(case.inputs, rows, device=device, dtype=dtype).T * 0.1
        weight = torch.randn(groups, case.inputs, case.outputs, device=device, dtype=dtype).transpose(-2, -1) * 0.1
    else:
        input = torch.randn(rows, case.inputs, device=device, dtype=dtype) * 0.1
        weight = torch.randn(groups, case.outputs, case.inputs, device=device, dtype=dtype) * 0.1
    values = (input.requires_grad_(case.active[0]), weight.requires_grad_(case.active[1]))
    reference = (
        values[0].detach().clone().requires_grad_(case.active[0]),
        values[1].detach().clone().requires_grad_(case.active[1]),
    )
    offsets = torch.tensor([0, *accumulate(case.counts)], device=device, dtype=case.offsets_dtype)
    if case.strided:
        offsets = offsets.repeat_interleave(2)[::2]
    return values, reference, offsets


def _verify(cuda: torch.device, case: Case, *, operation=grouped_mm) -> None:
    actual, expected, offsets = _operands(case, cuda)
    amp = torch.autocast("cuda", dtype=case.dtype) if case.masters else nullcontext()
    with torch.no_grad(), amp:
        infer_out = operation(*actual, offsets)
    with amp:
        output = operation(*actual, offsets)
    reference = _reference(*expected, case.counts, case.dtype)
    rtol, atol = _TOLERANCE[case.dtype]
    assert output.dtype == case.dtype
    torch.testing.assert_close(infer_out, reference, rtol=rtol, atol=atol)
    torch.testing.assert_close(output, reference, rtol=rtol, atol=atol)

    upstream = torch.randn_like(output)
    actual_grad = torch.autograd.grad(output, tuple(v for v in actual if v.requires_grad), upstream)
    expected_grad = torch.autograd.grad(reference, tuple(v for v in expected if v.requires_grad), upstream)
    for observed, desired in zip(actual_grad, expected_grad, strict=True):
        assert observed.dtype == desired.dtype
        torch.testing.assert_close(observed, desired, rtol=rtol, atol=atol)
    if case.active[1]:
        for expert, count in enumerate(case.counts):
            if count == 0:
                torch.testing.assert_close(actual_grad[-1][expert], torch.zeros_like(actual_grad[-1][expert]))


class TestGroupedMM:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(dtype=torch.float32, strided=True), id="strided-fp32"),
            pytest.param(Case(counts=(257, 0, 513, 1), inputs=64, outputs=128, dtype=torch.float16), id="tiled-fp16"),
            pytest.param(
                Case(counts=(257, 0, 513, 1), inputs=128, outputs=64, dtype=torch.bfloat16, offsets_dtype=torch.int32),
                id="tiled-bf16-int32",
            ),
            pytest.param(Case(counts=(257, 0, 513, 1), inputs=64, outputs=128, dtype=torch.float32), id="tiled-fp32"),
            pytest.param(
                Case(counts=(1031, 0, 2051, 3), inputs=37, outputs=45, dtype=torch.bfloat16),
                id="multisplit-unaligned-bf16",
            ),
            pytest.param(Case(dtype=torch.float16, masters=True), id="autocast-fp16"),
            pytest.param(Case(dtype=torch.bfloat16, masters=True), id="autocast-bf16"),
            pytest.param(Case(active=(True, False)), id="input-grad-only"),
            pytest.param(Case(active=(False, True)), id="weight-grad-only"),
            pytest.param(Case(counts=(0, 0, 0, 0)), id="all-empty-rows"),
            pytest.param(Case(inputs=0), id="zero-input-width"),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(573)
        _verify(cuda, case)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda: torch.device, dtype: torch.dtype) -> None:
        torch.manual_seed(574)
        compiled = torch.compile(grouped_mm, fullgraph=True, dynamic=True)
        base = Case(dtype=dtype, inputs=32, outputs=48, strided=True)
        for counts in ((3, 0, 13, 1), (1, 29, 0, 3)):
            _verify(cuda, replace(base, counts=counts), operation=compiled)

    @pytest.mark.parametrize("offsets_dtype", [torch.int32, torch.int64])
    def test_negative_view(self, cuda: torch.device, logical_negative_view, offsets_dtype: torch.dtype) -> None:
        torch.manual_seed(575)
        case = Case(dtype=torch.float16, offsets_dtype=offsets_dtype, strided=True)
        actual, expected, offsets = _operands(case, cuda)
        neg_in = logical_negative_view(actual[0]).detach().requires_grad_(True)
        neg_w = logical_negative_view(actual[1]).detach().requires_grad_(True)
        neg_offsets = logical_negative_view(offsets)
        out = grouped_mm(neg_in, neg_w, neg_offsets)
        ref = _reference(expected[0], expected[1], case.counts, torch.float16)
        rtol, atol = _TOLERANCE[torch.float16]
        torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
        upstream = logical_negative_view(torch.randn_like(out))
        dx, dw = torch.autograd.grad(out, (neg_in, neg_w), upstream)
        ref_dx, ref_dw = torch.autograd.grad(ref, expected, upstream)
        torch.testing.assert_close(dx, ref_dx, rtol=rtol, atol=atol)
        torch.testing.assert_close(dw, ref_dw, rtol=rtol, atol=atol)

    def test_invalid_inputs(self, cuda: torch.device) -> None:
        (input, weight), _, offsets = _operands(Case(), cuda)
        with pytest.raises(ValueError, match="int32 or int64"):
            grouped_mm(input, weight, offsets.float())
        with pytest.raises(ValueError, match=r"E\+1"):
            grouped_mm(input, weight, offsets[:-1])
