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

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import pytest
import torch
from danling.tensors import NestedTensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Case:
    dtype: torch.dtype = torch.float32
    layout: str = "dense"
    master: bool = False
    counts: tuple[int, ...] = (3, 0, 11, 1)
    active: tuple[int, ...] = (0, 1, 2, 3)
    channels: int = 17
    hidden: int = 37


def _dense_reference(input, weights, target_dtype):
    input = input.to(target_dtype)
    w0, w1, w2 = (w.to(target_dtype) for w in weights)
    with torch.autocast("cuda", enabled=False):
        gate, up = F.linear(input, w0), F.linear(input, w1)
        activation = (F.silu(gate.float()) * up.float()).to(target_dtype)
        return F.linear(activation, w2)


def _offsets(counts, device, dtype=torch.int64):
    return torch.tensor((0, *torch.tensor(counts).cumsum(0).tolist()), device=device, dtype=dtype)


class SwiGLUChecks:
    operator: Callable
    grouped: bool

    def _weights(self, case: Case, device: torch.device):
        prefix = (len(case.counts),) if self.grouped else ()
        param_dtype = torch.float32 if case.master else case.dtype
        gate, up, down = (
            torch.randn((*prefix, *shape), device=device, dtype=param_dtype) * 0.15
            for shape in ((case.hidden, case.channels), (case.hidden, case.channels), (case.channels, case.hidden))
        )
        if case.layout == "strided_weights":
            gate = gate.mT.contiguous().mT
            up = F.pad(up, (0, 8))[..., : case.channels]
        return gate, up, down

    def _call(self, input, weights, offsets, *, op=None):
        kwargs = {"gate_weight": weights[0], "up_weight": weights[1], "down_weight": weights[2]}
        if op is None:
            op = self.operator
        return op(input, offsets, **kwargs) if self.grouped else op(input, **kwargs)

    def _reference(self, case: Case, input, weights):
        if not self.grouped:
            return _dense_reference(input, weights, case.dtype)
        pieces, start = [], 0
        for index, count in enumerate(case.counts):
            pieces.append(_dense_reference(input[start : start + count], tuple(w[index] for w in weights), case.dtype))
            start += count
        return torch.cat(pieces)

    def verify(self, cuda: torch.device, case: Case, *, op=None) -> None:
        rows = sum(case.counts)
        leading = (3, 5) if case.layout in ("batched", "transposed") else (rows,)
        param_dtype = torch.float32 if case.master else case.dtype
        raw = (
            torch.randn(
                (*leading, case.channels * (2 if case.layout == "strided" else 1)), device=cuda, dtype=param_dtype
            )
            * 0.2
        )
        if case.layout == "strided":
            raw = raw[..., ::2]
        if case.layout == "transposed":
            raw = raw.transpose(0, 1)
        operands = tuple(
            value.detach().requires_grad_(index in case.active)
            for index, value in enumerate((raw, *self._weights(case, cuda)))
        )
        reference_operands = tuple(value.detach().clone().requires_grad_(value.requires_grad) for value in operands)
        input: torch.Tensor | NestedTensor = operands[0]
        weights = operands[1:]
        if case.layout == "nested":
            template = NestedTensor([operands[0][:0], operands[0]], ragged_dims=(0,))
            input = template.packed_like(operands[0])
        offsets = _offsets(case.counts, cuda)
        if self.grouped and case.layout == "strided":
            offsets = offsets.repeat_interleave(2)[::2]

        amp = torch.autocast("cuda", dtype=case.dtype) if case.master else nullcontext()
        with torch.no_grad(), amp:
            inference_out = self._call(input, weights, offsets, op=op)
        with amp:
            output = self._call(input, weights, offsets, op=op)
        expected = self._reference(case, reference_operands[0], reference_operands[1:])
        if isinstance(output, NestedTensor):
            assert isinstance(input, NestedTensor) and output.ragged_dims == input.ragged_dims
            inference_out = inference_out.concat
            output = output.concat
        rtol, atol = (5e-4, 2e-4) if case.dtype is torch.float32 else (6e-2, 2e-2)
        torch.testing.assert_close(inference_out, expected, rtol=rtol, atol=atol)
        torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)

        upstream = torch.randn_like(output) * 0.2
        actual_gradients = torch.autograd.grad(output, tuple(v for v in operands if v.requires_grad), upstream)
        expected_gradients = torch.autograd.grad(
            expected, tuple(v for v in reference_operands if v.requires_grad), upstream
        )
        for actual, reference in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda: torch.device, dtype: torch.dtype) -> None:
        torch.manual_seed(21)
        compiled = torch.compile(self.operator, fullgraph=True, dynamic=True)
        for counts in ((3, 0, 5, 1), (7, 2, 0, 4)):
            self.verify(cuda, Case(dtype=dtype, counts=counts), op=compiled)

    def test_invalid_inputs(self, cuda: torch.device) -> None:
        case = Case()
        input = torch.ones((sum(case.counts), 17), device=cuda)
        weights = self._weights(case, cuda)
        offsets = _offsets(case.counts, cuda)
        with pytest.raises(ValueError, match="up_weight"):
            self._call(input, (weights[0], weights[1][..., :-1], weights[2]), offsets)
        if self.grouped:
            with pytest.raises(ValueError, match=r"E \+ 1"):
                self._call(input, weights, offsets[:-1])
        else:
            with pytest.raises(ValueError, match="input and projection channels must match"):
                self._call(input[:, :0], weights, offsets)
