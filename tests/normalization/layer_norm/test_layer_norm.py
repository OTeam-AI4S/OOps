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

from dataclasses import dataclass

import pytest
import torch
from danling.tensors import NestedTensor
from torch.nn import functional as F

from oops import layer_norm

_TOLERANCE = {torch.float64: 3e-11, torch.float32: 1e-4, torch.float16: 3e-3, torch.bfloat16: 2e-2}
_GRAD_TOLERANCE = {torch.float64: 8e-10, torch.float32: 1e-4, torch.float16: 2e-2, torch.bfloat16: 4e-2}


@dataclass(frozen=True)
class Case:
    dtype: torch.dtype = torch.float32
    layout: str = "dense"
    affine: str = "both"
    master: bool = False
    demand: tuple[bool, bool, bool] = (True, True, True)
    autocast: bool = False
    width: int = 32
    rows: int = 3
    normalized_shape: tuple[int, ...] | None = None


def _make_inputs(case: Case, device: torch.device, rows: int, grad: bool):
    shape = case.normalized_shape if case.normalized_shape is not None else (case.width,)
    template: NestedTensor | None = None
    if case.layout in ("nested", "nested-strided", "nonleading", "batch-last", "mixed-empty"):
        shapes: tuple[tuple[int, ...], ...] = ((2, rows, *shape), (4, rows + 2, *shape))
        ragged: tuple[int, ...] = (0, 1)
        if case.layout == "nonleading":
            ragged = (1,)
        elif case.layout == "mixed-empty":
            shapes = ((0, 3, case.width), (2, 0, case.width), (1, 4, case.width))
        template = NestedTensor(
            [torch.empty(s) for s in shapes], ragged_dims=ragged, batch_first=case.layout != "batch-last"
        )
        values = (
            torch.randn(case.width, template.concat.shape[0], device=device, dtype=case.dtype).T
            if case.layout == "nested-strided"
            else torch.randn(template.concat.shape, device=device, dtype=case.dtype)
        )
    else:
        values = torch.randn(rows, *shape, device=device, dtype=case.dtype)
        if case.layout in ("transposed", "sliced", "expanded"):
            base = torch.randn(1, 7, 9, case.width, device=device, dtype=case.dtype)
            values = (
                base.transpose(-3, -2)
                if case.layout == "transposed"
                else (base[:, :5] if case.layout == "sliced" else base.expand(4, -1, -1, -1))
            ).detach()

    param_dtype = torch.float32 if case.master else case.dtype

    def make_affine() -> torch.Tensor:
        if case.layout == "affine-transposed":
            return torch.randn(shape[::-1], device=device, dtype=param_dtype).mT
        if case.layout == "affine-sliced":
            return torch.randn(shape[0] + 1, shape[1] * 2, device=device, dtype=param_dtype)[: shape[0], ::2]
        if case.layout == "affine-expanded":
            return torch.randn((1, *shape[1:]), device=device, dtype=param_dtype)
        return torch.randn(shape, device=device, dtype=param_dtype)

    w_leaf = make_affine() if case.affine in ("both", "weight") else None
    b_leaf = make_affine() if case.affine in ("both", "bias") else None
    leaves = (values, w_leaf, b_leaf)
    for t, req in zip(leaves, case.demand, strict=True):
        if t is not None:
            t.requires_grad_(grad and req)
    ref_leaves = tuple(None if t is None else t.detach().clone().requires_grad_(t.requires_grad) for t in leaves)

    def expand_affine(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return tensor.expand(shape) if tensor is not None and case.layout == "affine-expanded" else tensor

    assert ref_leaves[0] is not None
    x_in = values if template is None else template.packed_like(values)
    ref_in = ref_leaves[0] if template is None else template.packed_like(ref_leaves[0])
    return (
        (x_in, expand_affine(w_leaf), expand_affine(b_leaf)),
        (ref_in, expand_affine(ref_leaves[1]), expand_affine(ref_leaves[2])),
        leaves,
        ref_leaves,
    )


def _reference(operands, normalized_shape, eps=1e-5):
    input, weight, bias = operands
    work = torch.float64 if input.dtype == torch.float64 else torch.float32

    def dense(value):
        return F.layer_norm(
            value.to(work),
            normalized_shape,
            None if weight is None else weight.to(work),
            None if bias is None else bias.to(work),
            eps,
        ).to(value.dtype)

    if not isinstance(input, NestedTensor):
        return dense(input)
    outputs = [dense(element) for element in torch.unbind(input, dim=0 if input.batch_first else 1)]
    return NestedTensor(outputs, ragged_dims=input.ragged_dims, batch_first=input.batch_first).concat


def _verify(case: Case, cuda: torch.device, *, rows: int | None = None, operation=layer_norm) -> None:
    shape = case.normalized_shape if case.normalized_shape is not None else (case.width,)
    operands, ref_operands, leaves, ref_leaves = _make_inputs(
        case, cuda, case.rows if rows is None else rows, grad=True
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=case.dtype, enabled=case.autocast):
        inference_out = operation(operands[0], shape, operands[1], operands[2])
    with torch.autocast("cuda", dtype=case.dtype, enabled=case.autocast):
        output = operation(operands[0], shape, operands[1], operands[2])
    expected = _reference(ref_operands, shape)
    if isinstance(operands[0], NestedTensor):
        assert isinstance(output, NestedTensor)
        assert (output.ragged_dims, output.packed_dim_order, output.batch_first) == (
            operands[0].ragged_dims,
            operands[0].packed_dim_order,
            operands[0].batch_first,
        )
        inference_out, output = inference_out.concat, output.concat
    assert output.shape == expected.shape and output.dtype is case.dtype
    torch.testing.assert_close(inference_out, expected, atol=_TOLERANCE[case.dtype], rtol=_TOLERANCE[case.dtype])
    torch.testing.assert_close(output, expected, atol=_TOLERANCE[case.dtype], rtol=_TOLERANCE[case.dtype])

    grad_output = torch.randn_like(output)
    output.backward(grad_output)
    expected.backward(grad_output)
    for leaf, ref in zip(leaves, ref_leaves, strict=True):
        if leaf is None or not leaf.requires_grad:
            assert leaf is None or leaf.grad is None
            continue
        assert leaf.grad is not None and ref is not None and ref.grad is not None
        assert leaf.grad.dtype is leaf.dtype and leaf.grad.shape == leaf.shape
        torch.testing.assert_close(
            leaf.grad, ref.grad, atol=_GRAD_TOLERANCE[case.dtype], rtol=_GRAD_TOLERANCE[case.dtype]
        )


class TestLayerNorm:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(torch.float32), id="dense-fp32"),
            pytest.param(Case(torch.float16), id="dense-fp16"),
            pytest.param(Case(torch.bfloat16), id="dense-bf16"),
            pytest.param(Case(torch.float64, width=19), id="dense-fp64"),
            pytest.param(Case(torch.float32, "affine-transposed", normalized_shape=(4, 8)), id="multi-axis-transposed"),
            pytest.param(
                Case(torch.bfloat16, "affine-sliced", master=True, normalized_shape=(4, 8)), id="multi-axis-sliced"
            ),
            pytest.param(Case(torch.float16, "affine-expanded", normalized_shape=(4, 8)), id="multi-axis-expanded"),
            pytest.param(Case(torch.float16, affine="weight"), id="weight-only"),
            pytest.param(Case(torch.bfloat16, affine="bias"), id="bias-only"),
            pytest.param(Case(torch.bfloat16, affine="none"), id="no-affine"),
            pytest.param(Case(torch.float16, master=True, autocast=True), id="fp16-master-autocast"),
            pytest.param(Case(torch.bfloat16, "transposed", master=True), id="transposed"),
            pytest.param(Case(torch.bfloat16, "expanded", master=True), id="expanded"),
            pytest.param(Case(torch.float32, width=8193, rows=17), id="wide-fp32"),
            pytest.param(Case(torch.float32, "nested-strided"), id="nested-fp32-strided"),
            pytest.param(Case(torch.float16, "nonleading"), id="nested-fp16-nonleading"),
            pytest.param(Case(torch.bfloat16, "batch-last"), id="nested-bf16-batch-last"),
            pytest.param(Case(torch.bfloat16, "nested", master=True, autocast=True), id="nested-bf16-autocast"),
            pytest.param(Case(torch.bfloat16, "mixed-empty"), id="nested-mixed-empty"),
            pytest.param(Case(torch.float32, rows=0), id="empty-rows"),
            pytest.param(Case(torch.float32, width=0, rows=4), id="zero-width"),
            pytest.param(Case(torch.float32, demand=(True, False, False)), id="input-grad-only"),
            pytest.param(Case(torch.bfloat16, demand=(False, False, True)), id="bias-grad-only"),
            pytest.param(
                Case(torch.float32, demand=(False, False, True), normalized_shape=(4, 8)), id="multi-bias-only"
            ),
            pytest.param(Case(torch.bfloat16, width=64, rows=20000), id="many-rows"),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(40)
        _verify(case, cuda)

    def test_constant_row_gradient(self, cuda: torch.device) -> None:
        x = torch.ones(1, 96, device=cuda, requires_grad=True)
        (grad,) = torch.autograd.grad(layer_norm(x, 96).sum(), x)
        assert torch.equal(grad, torch.zeros_like(x))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_compile(self, cuda: torch.device, compiler_cache, dtype: torch.dtype) -> None:
        del compiler_cache
        torch.manual_seed(41)
        compiled = torch.compile(layer_norm, fullgraph=True, dynamic=True)
        for rows in (3, 6):
            _verify(Case(dtype=dtype), cuda, rows=rows, operation=compiled)
        if dtype is torch.float32:
            _verify(Case(dtype=dtype, layout="affine-transposed", normalized_shape=(4, 8)), cuda, operation=compiled)

    def test_higher_order(self, cuda: torch.device) -> None:
        torch.manual_seed(42)
        operands, ref_operands, leaves, ref_leaves = _make_inputs(
            Case(torch.float64, normalized_shape=(4, 5)), cuda, 3, grad=True
        )
        active = tuple(t for t in leaves if t is not None)
        ref_active = tuple(t for t in ref_leaves if t is not None)
        out = layer_norm(operands[0], (4, 5), operands[1], operands[2]).square().sum()
        expected = _reference(ref_operands, (4, 5)).square().sum()
        grads = torch.autograd.grad(out, active, create_graph=True)
        ref_grads = torch.autograd.grad(expected, ref_active, create_graph=True)
        dirs = [torch.randn_like(g) for g in grads]
        second = torch.autograd.grad(
            torch.stack([(g * v).sum() for g, v in zip(grads, dirs, strict=True)]).sum(), active
        )
        ref_second = torch.autograd.grad(
            torch.stack([(g * v).sum() for g, v in zip(ref_grads, dirs, strict=True)]).sum(), ref_active
        )
        torch.testing.assert_close(grads, ref_grads, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(second, ref_second, atol=1e-10, rtol=1e-10)
