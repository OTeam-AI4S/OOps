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

from oops import adaptive_layer_norm

_TOLERANCE = {torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 2e-2}


@dataclass(frozen=True)
class Case:
    dtype: torch.dtype = torch.float32
    layout: str = "dense"
    width: int = 32
    conditioning_width: int = 24
    norm_weight: bool = True
    master: bool = False
    autocast: torch.dtype | None = None
    demand: tuple[bool, bool, bool, bool, bool] = (True, True, True, True, True)
    strided: bool = False


def _reference(input, conditioning, projection, scale_bias, weight, *, dtype):
    def dense(x, c):
        x, c = x.to(dtype), c.to(dtype)
        normalized = F.layer_norm(x.double(), (x.shape[-1],))
        norm_w = None if weight is None else weight.to(dtype).double()
        normalized_c = F.layer_norm(c.double(), (c.shape[-1],), norm_w)
        projected = F.linear(normalized_c.to(dtype).double(), projection.to(dtype).double())
        scale, shift = projected.split((x.shape[-1], x.shape[-1]), dim=-1)
        return torch.sigmoid(scale + scale_bias.to(dtype).double()) * normalized + shift

    if not isinstance(input, NestedTensor):
        return dense(input, conditioning)
    b_in, b_cond = (0 if t.batch_first else 1 for t in (input, conditioning))
    outputs = [
        dense(x, c).permute(input.packed_dim_order)
        for x, c in zip(input.unbind(b_in), conditioning.unbind(b_cond), strict=True)
    ]
    return NestedTensor(outputs, ragged_dims=tuple(range(len(input.ragged_dims))), batch_first=input.batch_first).concat


def _nested(shapes, device, dtype, ragged_dims=(0, 1), batch_first=True):
    template = NestedTensor([torch.empty(shape) for shape in shapes], ragged_dims=ragged_dims, batch_first=batch_first)
    return template.packed_like(torch.randn(template.concat.shape, device=device, dtype=dtype))


def _make_inputs(case: Case, device: torch.device, rows: int, grad: bool):
    w, cw = case.width, case.conditioning_width
    nested_templates: tuple[NestedTensor, NestedTensor] | None = None
    if case.layout in ("nested", "nonleading", "batch-last", "nested-unit", "mixed-empty"):
        shapes: tuple[tuple[int, ...], ...] = ((2, rows, w), (4, rows + 2, w))
        ragged: tuple[int, ...] = (0, 1)
        if case.layout == "nonleading":
            shapes, ragged = ((2, rows, w), (2, rows + 2, w)), (1,)
        elif case.layout == "nested-unit":
            shapes, ragged = ((2, 3, rows, w), (2, 3, rows + 2, w)), (2,)
        elif case.layout == "mixed-empty":
            shapes = ((0, 3, w), (2, 0, w), (1, 4, w))
        cond_shapes: tuple[tuple[int, ...], ...] = (
            tuple((2, 1, s[-2], cw) for s in shapes)
            if case.layout == "nested-unit"
            else tuple((*s[:-1], cw) for s in shapes)
        )
        bf = case.layout != "batch-last"
        nt_in, nt_cond = _nested(shapes, device, case.dtype, ragged, bf), _nested(
            cond_shapes, device, case.dtype, ragged, bf
        )
        nested_templates = (nt_in, nt_cond)
        x_val, c_val = nt_in.concat, nt_cond.concat
    elif case.layout == "empty":
        x_val = torch.empty((0, w), device=device, dtype=case.dtype)
        c_val = torch.empty((0, cw), device=device, dtype=case.dtype)
    else:
        shape = (2, rows + 1, rows, w) if case.layout == "unit" else (rows * 4, w)
        cond_shape = (2, 1, rows, cw) if case.layout == "unit" else (rows * 4, cw)
        x_val = torch.randn(shape, device=device, dtype=case.dtype)
        c_val = torch.randn(cond_shape, device=device, dtype=case.dtype)

    param_dtype = torch.float32 if case.master else case.dtype
    proj = torch.randn(2 * w, cw, device=device, dtype=param_dtype) * (max(1, cw) ** -0.5)
    bias = torch.randn(w, device=device, dtype=param_dtype)
    weight = torch.randn(cw, device=device, dtype=param_dtype) if case.norm_weight else None
    if case.strided:
        x_val = torch.stack((x_val, x_val), dim=-1)[..., 1]
        c_val = torch.stack((c_val, c_val), dim=-1)[..., 1]
    leaves = (x_val, c_val, proj, bias, weight)
    for leaf, req in zip(leaves, case.demand, strict=True):
        if leaf is not None:
            leaf.requires_grad_(grad and req)
    ref_leaves = tuple(None if t is None else t.detach().clone().requires_grad_(t.requires_grad) for t in leaves)
    if nested_templates is not None:
        nt_in, nt_cond = nested_templates
        assert ref_leaves[0] is not None and ref_leaves[1] is not None
        operands = (nt_in.packed_like(x_val), nt_cond.packed_like(c_val), proj, bias, weight)
        ref_operands = (nt_in.packed_like(ref_leaves[0]), nt_cond.packed_like(ref_leaves[1]), *ref_leaves[2:])
    else:
        operands, ref_operands = (x_val, c_val, proj, bias, weight), ref_leaves
    return operands, ref_operands, leaves, ref_leaves


def _verify(case: Case, cuda: torch.device, *, rows: int = 3, operation=adaptive_layer_norm) -> None:
    dtype = case.autocast or case.dtype
    tol = _TOLERANCE[dtype]
    operands, ref_operands, leaves, ref_leaves = _make_inputs(case, cuda, rows, grad=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=case.autocast is not None):
        inference_out = operation(*operands)
    with torch.autocast("cuda", dtype=dtype, enabled=case.autocast is not None):
        output = operation(*operands)
    expected = _reference(*ref_operands, dtype=dtype)
    if isinstance(operands[0], NestedTensor):
        assert isinstance(output, NestedTensor)
        assert (output.batch_first, output.ragged_dims, output.packed_dim_order) == (
            operands[0].batch_first,
            operands[0].ragged_dims,
            operands[0].packed_dim_order,
        )
        inference_out, output = inference_out.concat, output.concat
    assert output.shape == expected.shape and output.dtype is dtype
    scale = expected.abs().max().clamp_min(1e-12).item() if expected.numel() else 1.0
    torch.testing.assert_close(inference_out.double(), expected, atol=tol * scale, rtol=tol)
    torch.testing.assert_close(output.double(), expected, atol=tol * scale, rtol=tol)

    grad_output = torch.randn_like(output)
    output.backward(grad_output)
    expected.backward(grad_output.double())
    for leaf, ref in zip(leaves, ref_leaves, strict=True):
        if leaf is None or not leaf.requires_grad:
            assert leaf is None or leaf.grad is None
            continue
        assert leaf.grad is not None and ref is not None and ref.grad is not None
        assert leaf.grad.shape == leaf.shape and leaf.grad.dtype is leaf.dtype
        grad_scale = ref.grad.double().abs().max().clamp_min(1e-12).item() if ref.grad.numel() else 1.0
        torch.testing.assert_close(leaf.grad, ref.grad, atol=tol * grad_scale, rtol=tol)


class TestAdaptiveLayerNorm:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(torch.float32), id="dense-fp32"),
            pytest.param(Case(torch.float16, norm_weight=False), id="dense-fp16-no-weight"),
            pytest.param(Case(torch.bfloat16, conditioning_width=256, strided=True), id="dense-bf16-strided"),
            pytest.param(Case(torch.float16, master=True, autocast=torch.float16), id="autocast-fp16"),
            pytest.param(Case(torch.bfloat16, master=True, autocast=torch.bfloat16), id="autocast-bf16"),
            pytest.param(Case(torch.float32, "unit"), id="unit-fp32"),
            pytest.param(Case(torch.float16, "unit", master=True, autocast=torch.float16), id="unit-autocast-fp16"),
            pytest.param(Case(torch.float32, "nested"), id="nested-fp32"),
            pytest.param(Case(torch.float16, "nonleading"), id="nested-fp16-nonleading"),
            pytest.param(Case(torch.bfloat16, "batch-last"), id="nested-bf16-batch-last"),
            pytest.param(Case(torch.bfloat16, "nested-unit", norm_weight=False), id="nested-unit-no-weight"),
            pytest.param(Case(torch.bfloat16, "mixed-empty"), id="nested-mixed-empty"),
            pytest.param(Case(torch.float32, "empty"), id="dense-empty"),
            pytest.param(Case(torch.float32, demand=(True, False, False, False, False)), id="input-grad-only"),
            pytest.param(Case(torch.bfloat16, demand=(False, False, True, True, True)), id="param-grad-only"),
            pytest.param(Case(torch.bfloat16, width=512, conditioning_width=512), id="wide-hidden-and-cond"),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(50)
        _verify(case, cuda)

    def test_long_conditioning_gradient(self, cuda: torch.device) -> None:
        torch.manual_seed(56)
        case = Case(
            torch.bfloat16,
            width=128,
            conditioning_width=128,
            master=True,
            autocast=torch.bfloat16,
            demand=(False, False, True, False, False),
        )
        _verify(case, cuda, rows=2552)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda: torch.device, dtype: torch.dtype) -> None:
        torch.manual_seed(51)
        compiled = torch.compile(adaptive_layer_norm, fullgraph=True, dynamic=True)
        for rows in (3, 5):
            _verify(Case(dtype=dtype), cuda, rows=rows, operation=compiled)

    def test_higher_order(self, cuda: torch.device) -> None:
        torch.manual_seed(52)
        operands, ref_operands, leaves, ref_leaves = _make_inputs(Case(layout="unit"), cuda, 2, grad=True)
        active = tuple(t for t in leaves if t is not None)
        ref_active = tuple(t for t in ref_leaves if t is not None)
        out = adaptive_layer_norm(*operands)
        expected = _reference(*ref_operands, dtype=torch.float32).float()
        cotangent = torch.randn_like(out)
        grads = torch.autograd.grad(out, active, cotangent, create_graph=True)
        ref_grads = torch.autograd.grad(expected, ref_active, cotangent, create_graph=True)
        dirs = [torch.randn_like(g) for g in grads]
        second = torch.autograd.grad(
            torch.stack([(g * v).sum() for g, v in zip(grads, dirs, strict=True)]).sum(), active
        )
        ref_second = torch.autograd.grad(
            torch.stack([(g * v).sum() for g, v in zip(ref_grads, dirs, strict=True)]).sum(), ref_active
        )
        torch.testing.assert_close(grads, ref_grads, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(second, ref_second, atol=2e-5, rtol=2e-5)
