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

from functools import partial

import pytest
import torch
from torch.nn import functional as F

from oops import TensorProductInstruction, equivariant_tensor_product


def _naive_weighted_tensor_product(
    features: torch.Tensor, basis: torch.Tensor, radial_weights: torch.Tensor
) -> torch.Tensor:
    radial_weights = radial_weights.reshape(*radial_weights.shape[:-1], features.shape[-2], basis.shape[-2])
    return torch.einsum("...ci,...ifd,...ocf->...od", features, basis, radial_weights)


def _instructions(layout: str = "mixed") -> tuple[TensorProductInstruction, ...]:
    if layout not in ("mixed", "wide"):
        paths = 32 if layout == "shared32" else 8
        starts = (0, 1, 0, 2, 1, 0, 0, 2)
        return tuple(
            TensorProductInstruction(
                degree_in=(0, 1, 2)[i % 3],
                degree_out=(0, 2, 1)[i % 3],
                basis_start=2 * (i % 3),
                basis_stop=2 * (i % 3 + 1),
                weight_start=0 if layout == "disjoint" else 6 * i,
                input_channel_start=starts[i] if layout == "irregular" else 0,
                input_channel_stop=(starts[i] + 3) if layout == "irregular" else 3,
                output_channel_start=2 * i if layout == "disjoint" else 0,
                output_channel_stop=2 * (i + 1) if layout == "disjoint" else 7,
            )
            for i in range(paths)
        )
    return (
        TensorProductInstruction(0, 0, 0, 2, 0, None, 0, 3),
        TensorProductInstruction(3 if layout == "wide" else 1, 4 if layout == "wide" else 2, 2, 6, 6, None, 3, 5, 1, 6),
    )


def _reference(features, basis, weights, *, layout="mixed"):
    if layout in ("mixed", "wide"):
        p0 = _naive_weighted_tensor_product(features[..., 0:3, :1], basis[..., :1, 0:2, :1], weights[..., :, 0:6])
        p1 = _naive_weighted_tensor_product(
            features[..., 3:5, : basis.shape[-3]], basis[..., 2:6, :], weights[..., 1:6, 6:14]
        )
        return F.pad(p0, (0, basis.shape[-1] - 1)) + F.pad(p1, (0, 0, 1, 1))
    channels = 16 if layout == "disjoint" else 7
    parts = [
        F.pad(
            _naive_weighted_tensor_product(
                features[..., inst.input_channel_slice, : 2 * inst.degree_in + 1],
                basis[..., : 2 * inst.degree_in + 1, inst.basis_slice, : 2 * inst.degree_out + 1],
                weights[..., inst.output_channel_slice, inst.weight_start : inst.weight_start + 6],
            ),
            (0, 5 - (2 * inst.degree_out + 1), inst.output_channel_start, channels - inst.output_channel_stop),
        )
        for inst in _instructions(layout)
    ]
    return sum(parts[1:], parts[0])


def _case(edges: int, device: torch.device | str, dtype: torch.dtype, *, requires_grad: bool, layout: str = "mixed"):
    gen = torch.Generator(device=device).manual_seed(37 + edges)
    w_cols = 14 if layout in ("mixed", "wide") else (6 if layout == "disjoint" else 6 * len(_instructions(layout)))
    shapes = (
        (edges, 5, 7 if layout == "wide" else 5),
        (edges, {"mixed": 3, "wide": 7}.get(layout, 5), 6, 9 if layout == "wide" else 5),
        (edges, 16 if layout == "disjoint" else 7, w_cols),
    )
    return tuple(
        torch.randn(*s, device=device, dtype=dtype, generator=gen, requires_grad=requires_grad) for s in shapes
    )


def _run(features, basis, weights, *, layout="mixed"):
    return equivariant_tensor_product(
        features, basis, weights, _instructions(layout), output_dim=9 if layout == "wide" else 5
    )


@pytest.mark.usefixtures("compiler_cache")
class TestEquivariantTensorProduct:
    @pytest.mark.parametrize(
        ("device", "dtype", "layout"),
        [
            ("cpu", torch.float32, "mixed"),
            ("cpu", torch.float64, "disjoint"),
            ("cuda", torch.float16, "mixed"),
            ("cuda", torch.bfloat16, "mixed"),
            ("cuda", torch.float32, "wide"),
            ("cuda", torch.float32, "shared8"),
            ("cuda", torch.float32, "shared32"),
            ("cuda", torch.float32, "disjoint"),
            ("cuda", torch.float64, "mixed"),
        ],
        indirect=["device"],
    )
    def test_forward(self, device, dtype, layout):
        inputs = _case(7, device, dtype, requires_grad=False, layout=layout)
        actual = _run(*inputs, layout=layout)
        expected = _reference(*(v.double() for v in inputs), layout=layout)
        tol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else (1e-10 if dtype == torch.float64 else 2e-5)
        torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=tol)

    @pytest.mark.parametrize(
        ("device", "dtype", "mode", "layout", "selection"),
        [
            ("cpu", torch.float64, "eager", "mixed", (0, 1, 2)),
            ("cpu", torch.float64, "jvp", "disjoint", (0, 1, 2)),
            ("cuda", torch.float16, "autocast", "mixed", (0, 1, 2)),
            ("cuda", torch.bfloat16, "autocast", "shared32", (0, 1, 2)),
            ("cuda", torch.float32, "eager", "wide", (0, 1, 2)),
            ("cuda", torch.float32, "eager", "shared8", (0, 1, 2)),
            ("cuda", torch.float32, "eager", "shared32", (0,)),
            ("cuda", torch.float32, "eager", "shared32", (1,)),
            ("cuda", torch.float32, "eager", "shared32", (2,)),
            ("cuda", torch.float32, "eager", "irregular", (0, 1, 2)),
            ("cuda", torch.float32, "eager", "disjoint", (0, 1, 2)),
            ("cuda", torch.float64, "eager", "shared8", (0, 1, 2)),
            ("cuda", torch.float64, "jvp", "shared8", (0, 1, 2)),
            ("cuda", torch.float32, "func", "mixed", (0, 1, 2)),
            ("cuda", torch.float32, "second_order", "mixed", (0, 1, 2)),
        ],
        indirect=["device"],
    )
    def test_backward(self, device, dtype, mode, layout, selection):
        inputs = _case(11, device, torch.float32 if mode == "autocast" else dtype, requires_grad=False, layout=layout)
        inputs = tuple(v.requires_grad_(i in selection) for i, v in enumerate(inputs))
        refs = tuple(v.detach().clone().requires_grad_(i in selection) for i, v in enumerate(inputs))
        run = partial(_run, layout=layout)
        reference = partial(_reference, layout=layout)
        if mode == "jvp":
            tangent = tuple(torch.randn_like(v) for v in inputs)
            torch.testing.assert_close(torch.func.jvp(run, inputs, tangent), torch.func.jvp(reference, refs, tangent))
            return
        if mode == "func":
            torch.testing.assert_close(
                torch.func.grad(lambda f, b, w: run(f, b, w).sum(), argnums=selection)(*inputs),
                torch.func.grad(lambda f, b, w: reference(f, b, w).sum(), argnums=selection)(*refs),
                atol=2e-5,
                rtol=2e-5,
            )
            return

        with torch.autocast(
            device.type, dtype=dtype if mode == "autocast" else torch.bfloat16, enabled=mode == "autocast"
        ):
            output = run(*inputs)
            expected = reference(
                *(v.to(dtype).double() if (mode == "autocast" and layout != "mixed") else v.to(dtype) for v in refs)
            )
        upstream = torch.randn_like(output)
        selected_inputs = tuple(inputs[i] for i in selection)
        selected_refs = tuple(refs[i] for i in selection)
        second = mode == "second_order"
        gradients = torch.autograd.grad(output, selected_inputs, upstream, create_graph=second)
        references = torch.autograd.grad(expected, selected_refs, upstream, create_graph=second)
        if second:
            directions = tuple(torch.randn_like(g) for g in gradients)
            torch.testing.assert_close(
                torch.autograd.grad(gradients, selected_inputs, directions),
                torch.autograd.grad(references, selected_refs, directions),
                atol=5e-5,
                rtol=5e-5,
            )
        for actual, wanted, leaf in zip(gradients, references, selected_inputs, strict=True):
            assert actual.dtype == leaf.dtype
            if mode == "autocast":
                error = (actual.double() - wanted.double()).norm() / wanted.double().norm().clamp_min(1)
                torch.testing.assert_close(error, torch.zeros_like(error), atol=5e-2, rtol=0)
            else:
                tol = 1e-10 if dtype == torch.float64 else 2e-5
                torch.testing.assert_close(actual, wanted, atol=tol, rtol=tol)

    def test_negative_view(self, cuda, logical_negative_view):
        instructions = (
            TensorProductInstruction(8, 9, 0, 3, 0, None, 0, 3, 1, 5),
            TensorProductInstruction(1, 8, 3, 5, 9, None, 2, 4, 3, 6),
        )
        operands = (
            torch.randn(2, 1, 4, 17, device=cuda, dtype=torch.float64, requires_grad=True),
            torch.randn(1, 3, 17, 5, 19, device=cuda, dtype=torch.float64, requires_grad=True),
            torch.randn(6, 13, device=cuda, dtype=torch.float64, requires_grad=True),
        )
        refs = tuple(v.detach().clone().requires_grad_(True) for v in operands)
        actual = equivariant_tensor_product(
            *(logical_negative_view(v) for v in operands), instructions, output_channels=8, output_dim=21
        )
        p0 = _naive_weighted_tensor_product(refs[0][..., 0:3, :17], refs[1][..., :17, 0:3, :19], refs[2][..., 1:5, 0:9])
        p1 = _naive_weighted_tensor_product(refs[0][..., 2:4, :3], refs[1][..., :3, 3:5, :17], refs[2][..., 3:6, 9:13])
        expected = F.pad(p0, (0, 2, 1, 3)) + F.pad(p1, (0, 4, 3, 2))
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        upstream = logical_negative_view(torch.randn_like(actual))
        torch.testing.assert_close(
            torch.autograd.grad(actual, operands, upstream),
            torch.autograd.grad(expected, refs, upstream.resolve_neg()),
            atol=1e-10,
            rtol=1e-10,
        )

    def test_compiled(self, cuda):
        compiled = torch.compile(partial(_run, layout="mixed"), fullgraph=True, dynamic=True)
        for edges in (7, 13):
            inputs = _case(edges, cuda, torch.float32, requires_grad=True, layout="mixed")
            refs = tuple(v.detach().clone().requires_grad_(True) for v in inputs)
            actual, expected = compiled(*inputs), _reference(*refs, layout="mixed")
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, refs, upstream)
            )
        masked_compiled = torch.compile(lambda f, b, w, m: _run(f[m], b[m], w[m], layout="mixed"), fullgraph=True)
        inputs = _case(6, cuda, torch.float32, requires_grad=True, layout="mixed")
        refs = tuple(v.detach().clone().requires_grad_(True) for v in inputs)
        mask = torch.tensor([True, False, True, True, False, True], device=cuda)
        actual = masked_compiled(*inputs, mask)
        expected = _reference(*(v[mask] for v in refs), layout="mixed")
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, upstream),
            torch.autograd.grad(expected, refs, upstream),
            atol=2e-5,
            rtol=2e-5,
        )
