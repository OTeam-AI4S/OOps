# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.nn import functional as F

from oops import float32_dot_precision, transition

_TOLERANCE = {
    torch.float32: (2e-3, 2e-3),
    torch.float16: (2e-2, 2e-2),
    torch.bfloat16: (6e-2, 4e-2),
}
_GRAD_TOLERANCE = {
    torch.float32: (5e-3, 5e-3),
    torch.float16: (3e-2, 3e-2),
    torch.bfloat16: (8e-2, 8e-2),
}


@dataclass(frozen=True)
class Case:
    dtype: torch.dtype = torch.bfloat16
    channels: int = 32
    hidden: int = 128
    layout: str = "dense"
    rows: int = 16
    affine32: bool = False
    masters: bool = False
    active: tuple[int, ...] = (0, 1, 2, 3, 4, 5)


def _weights(case: Case, device: torch.device) -> tuple[Tensor, ...]:
    channels, hidden = case.channels, case.hidden
    parameter_dtype = torch.float32 if case.masters else case.dtype
    affine_dtype = torch.float32 if case.affine32 else parameter_dtype
    shapes = ((channels,), (channels,), (hidden, channels), (hidden, channels), (channels, hidden))
    widths = (channels, channels, hidden, hidden, channels)
    dtypes = (affine_dtype, affine_dtype, parameter_dtype, parameter_dtype, parameter_dtype)
    weights = tuple(
        torch.randn(shape, device=device, dtype=dtype) * width**-0.5
        for shape, width, dtype in zip(shapes, widths, dtypes, strict=True)
    )
    if case.layout == "mixed-weights":
        norm_weight, norm_bias, gate, up, down = weights
        return norm_weight, norm_bias, gate.mT.contiguous().mT, F.pad(up, (1, 2))[:, 1 : channels + 1], down
    if case.layout == "transposed-weights":
        return tuple(w.mT.contiguous().mT if w.ndim == 2 else w for w in weights)
    return weights


def _input(case: Case, rows: int, device: torch.device) -> tuple[Tensor | NestedTensor, Tensor]:
    channels = case.channels
    if case.layout == "strided":
        values = torch.randn((channels, rows), device=device, dtype=case.dtype).T
        return values, values
    if case.layout == "row-strided":
        values = torch.randn((2 * rows, channels), device=device, dtype=case.dtype)[1::2]
        return values, values
    if not case.layout.startswith("nested"):
        shape = (2, rows // 2, channels) if case.layout == "batched" else (rows, channels)
        values = torch.randn(shape, device=device, dtype=case.dtype)
        return values, values

    ragged_dims: tuple[int, ...] = (0, 1)
    if case.layout == "nested-nonleading":
        shapes: tuple[tuple[int, ...], ...] = ((2, 3 + rows, channels), (2, 5 + rows, channels))
        ragged_dims = (1,)
    elif case.layout == "nested-mixed-empty":
        shapes = ((0, 3, channels), (2, 0, channels), (1, 4, channels))
    else:
        shapes = ((2 + rows, 3, channels), (4 + rows, 5, channels))
    template = NestedTensor(
        [torch.empty(s) for s in shapes],
        ragged_dims=ragged_dims,
        batch_first=case.layout != "nested-batch-last",
    )
    values = torch.randn(template.values().shape, device=device, dtype=case.dtype)
    if case.layout == "nested-strided":
        values = values.T.contiguous().T
    return template.packed_like(values), values


def _call(input: Tensor | NestedTensor, weights: tuple[Tensor, ...], eps: float = 1e-5, op=transition):
    return op(
        input,
        input_norm_weight=weights[0],
        input_norm_bias=weights[1],
        gate_weight=weights[2],
        up_weight=weights[3],
        down_weight=weights[4],
        input_norm_eps=eps,
    )


def _values(output: Tensor | NestedTensor) -> Tensor:
    return output.values() if isinstance(output, NestedTensor) else output


def _reference(input: Tensor, weights: tuple[Tensor, ...], dtype: torch.dtype, eps: float = 1e-5) -> Tensor:
    norm_weight, norm_bias, gate_weight, up_weight, down_weight = weights
    normalized = F.layer_norm(input.float(), (input.shape[-1],), norm_weight.float(), norm_bias.float(), eps).to(dtype)
    gate = F.linear(normalized, gate_weight.to(dtype))
    value = F.linear(normalized, up_weight.to(dtype))
    activated = (F.silu(gate.float()) * value.float()).to(dtype)
    return F.linear(activated, down_weight.to(dtype))


def _verify(cuda: torch.device, case: Case, *, rows: int | None = None, op=transition) -> None:
    weights = _weights(case, cuda)
    input, values = _input(case, case.rows if rows is None else rows, cuda)
    operands = (values, *weights)
    for index, operand in enumerate(operands):
        operand.requires_grad_(index in case.active)
    if isinstance(input, NestedTensor):
        input = input.packed_like(values)
    reference_operands = tuple(
        operand.detach().clone().requires_grad_(index in case.active) for index, operand in enumerate(operands)
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=case.dtype, enabled=case.masters):
        inference_out = _call(input, weights, op=op)
    with torch.autocast("cuda", dtype=case.dtype, enabled=case.masters):
        output = _call(input, weights, op=op)
    expected = _reference(reference_operands[0], reference_operands[1:], case.dtype)
    if isinstance(input, NestedTensor):
        assert isinstance(output, NestedTensor)
        assert output.ragged_dims == input.ragged_dims
        assert output.packed_dim_order == input.packed_dim_order
        assert output.batch_first is input.batch_first
    actual = _values(output)
    atol, rtol = _TOLERANCE[case.dtype]
    torch.testing.assert_close(_values(inference_out), expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    grad_atol, grad_rtol = _GRAD_TOLERANCE[case.dtype]
    for index, (operand, reference) in enumerate(zip(operands, reference_operands, strict=True)):
        if index not in case.active:
            assert operand.grad is None
            continue
        assert operand.grad is not None and reference.grad is not None
        assert operand.grad.shape == operand.shape and operand.grad.dtype is operand.dtype
        torch.testing.assert_close(operand.grad, reference.grad, atol=grad_atol, rtol=grad_rtol)


class TestTransition:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(torch.float32, layout="batched"), id="fp32-batched"),
            pytest.param(Case(torch.float16), id="fp16-dense"),
            pytest.param(Case(torch.bfloat16), id="bf16-dense"),
            pytest.param(Case(torch.float16, affine32=True), id="fp16-fp32-affine"),
            pytest.param(Case(torch.bfloat16, affine32=True, layout="row-strided"), id="bf16-row-strided-affine32"),
            pytest.param(Case(torch.float16, masters=True), id="fp16-autocast-masters"),
            pytest.param(Case(torch.bfloat16, masters=True), id="bf16-autocast-masters"),
            pytest.param(Case(torch.float32, channels=65, hidden=259, layout="strided", rows=33), id="strided-fp32"),
            pytest.param(Case(torch.float32, layout="nested", rows=0), id="nested-fp32"),
            pytest.param(Case(torch.float32, layout="nested-strided", rows=0), id="nested-strided"),
            pytest.param(Case(torch.float16, layout="nested-nonleading", rows=0, masters=True), id="nested-fp16"),
            pytest.param(Case(torch.bfloat16, layout="nested-batch-last", rows=0, masters=True), id="nested-bf16"),
            pytest.param(Case(torch.bfloat16, layout="nested-mixed-empty"), id="nested-mixed-empty"),
            pytest.param(Case(torch.bfloat16, rows=0), id="dense-empty"),
            pytest.param(Case(torch.float32, active=(0,)), id="input-grad-only"),
            pytest.param(Case(torch.bfloat16, rows=257, active=(0, 3)), id="input-and-gate-grads"),
            pytest.param(Case(torch.bfloat16, masters=True, active=(4,)), id="up-grad-only"),
            pytest.param(Case(torch.bfloat16, masters=True, active=(1, 2, 3, 4, 5)), id="weight-grads-only"),
            pytest.param(Case(torch.bfloat16, channels=33, hidden=67, rows=2051), id="multisplit-unaligned-bf16"),
            pytest.param(
                Case(torch.bfloat16, channels=65, hidden=259, rows=97, layout="mixed-weights"),
                id="mixed-weight-strides",
            ),
            pytest.param(Case(torch.bfloat16, channels=128, hidden=512, rows=3073, masters=True), id="wide-autocast"),
            pytest.param(Case(torch.bfloat16, channels=1024, hidden=4096, rows=257, masters=True), id="pair-autocast"),
            pytest.param(
                Case(torch.bfloat16, channels=1025, hidden=4097, rows=257, masters=True, layout="transposed-weights"),
                id="pair-unaligned-autocast",
            ),
            pytest.param(
                Case(torch.float16, channels=129, hidden=513, rows=2051, layout="strided"), id="wide-strided-tail"
            ),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(23)
        _verify(cuda, case)

    def test_precision_controls(self, cuda: torch.device) -> None:
        torch.manual_seed(25)
        if torch.cuda.get_device_capability(cuda)[0] >= 8:
            with float32_dot_precision("tf32"):
                _verify(cuda, Case(torch.float32, channels=32, hidden=64, rows=33))
        matmul = torch.backends.cuda.matmul
        prev = matmul.allow_fp16_accumulation
        try:
            matmul.allow_fp16_accumulation = True
            _verify(cuda, Case(torch.float16, channels=32, hidden=64, rows=65))
        finally:
            matmul.allow_fp16_accumulation = prev

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda: torch.device, dtype: torch.dtype) -> None:
        torch.manual_seed(24)
        compiled = torch.compile(transition, fullgraph=True, dynamic=True)
        for rows in (4, 9):
            _verify(cuda, Case(dtype=dtype), rows=rows, op=compiled)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_autocast_preserves_variation(self, cuda: torch.device, dtype: torch.dtype) -> None:
        delta = 2**-10
        x = torch.tensor([[4 - delta, 4 + delta] * 8], device=cuda, requires_grad=True)
        scale = torch.full((16,), 16.0, device=cuda)
        bias = torch.full_like(scale, 8.0)
        eye = torch.eye(16, device=cuda)
        weights = scale, bias, eye, eye, eye
        eps = 3 * delta**2
        with torch.autocast("cuda", dtype=dtype):
            output = _call(x, weights, eps)
        expected = _reference(x, weights, dtype, eps)
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(torch.autograd.grad(output.sum(), x), torch.autograd.grad(expected.sum(), x))

    def test_dynamic_autocast_gradients(self, cuda: torch.device, compiler_cache) -> None:
        width = 16
        delta = 2**-10
        x = torch.tensor([[4 + delta, 4 - delta] * 8] * 2, device=cuda)
        eps = 3 * delta**2
        keep = torch.tensor([True, False], device=cuda)
        scale = torch.ones(width, device=cuda)
        bias = torch.full_like(scale, 0.75)
        gate = torch.zeros(width, width, device=cuda)
        gate[1:, 0] = 1
        up = torch.zeros_like(gate)
        up[:, 0] = 1.25
        weights = scale, bias, gate.requires_grad_(), up.requires_grad_(), torch.eye(width, device=cuda)

        def selected(x, keep, weights):
            return _call(x[keep], weights, eps)

        reference = _reference(x[keep], weights, torch.bfloat16, eps)
        seed = torch.full_like(reference, 1.25)
        expected = torch.autograd.grad(reference, (gate, up), seed)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            for op in (selected, torch.compile(selected, fullgraph=True, dynamic=True)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = op(x, keep, weights)
                actual = torch.autograd.grad(output, (gate, up), seed)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_invalid_inputs(self, cuda: torch.device) -> None:
        case = Case(torch.float32)
        _, values = _input(case, 8, cuda)
        weights = _weights(case, cuda)
        with pytest.raises(ValueError, match="requires a final feature dimension"):
            _call(values[0, 0], weights)
        with pytest.raises(ValueError, match="down_weight must have shape"):
            _call(values, (*weights[:-1], weights[-1][:-1]))
