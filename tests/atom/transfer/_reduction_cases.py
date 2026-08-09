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
from danling.tensors import NestedTensor

from oops import AtomTokenLayout

_TOLERANCE = {torch.float64: (1e-7, 1e-7), torch.float32: (1e-5, 1e-5), torch.float16: (1e-2, 1e-2)}


def _case(reference_reduction, kind, dtype, device, training, variant=0, masked=True):
    torch.manual_seed(8421 + variant)
    sampled = kind in ("sampled", "sampled_batch_last")
    nested = sampled or kind in ("nested", "empty")
    samples = 3 if (sampled or not nested) else 1
    channels = 0 if kind == "empty_channels" else 17
    if nested:
        lengths, tokens = (
            ((0, 0), (0, 3)) if kind == "empty" else (((6, 9), (3, 5)) if not variant else ((8, 7), (4, 6)))
        )
    else:
        size = 44 + 22 * variant
        lengths, tokens = (size, size), (11, 11)
    if kind == "sampled_batch_last":
        lengths = (lengths[0],) * len(lengths)

    maps = []
    for length, count in zip(lengths, tokens, strict=True):
        if kind in ("regular", "layout", "shared"):
            idx = torch.arange(length, device=device) // max(length // count, 1)
        else:
            idx = torch.arange(length, device=device) % max(count, 1)
            if kind != "empty":
                idx = idx[torch.randperm(length, device=device)]
        maps.append(idx)

    shape = (
        ((sum(lengths), samples, channels) if sampled else (sum(lengths), channels))
        if nested
        else (2, lengths[0], samples, channels)
    )
    values = torch.randn(shape, device=device, dtype=dtype, requires_grad=training)
    mask_shape = (shape[0], 1, 1) if kind == "assignment" else shape[:-1]
    w_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    weights = (0.5 + torch.rand(mask_shape, device=device, dtype=w_dtype)).requires_grad_(training) if masked else None
    if kind == "dense" and weights is not None:
        with torch.no_grad():
            weights[..., 0] = 0
    refs = (
        values.detach().double().requires_grad_(training),
        None if weights is None else weights.detach().double().requires_grad_(training),
    )

    if nested:
        ragged = (1,) if sampled else (0,)
        atom = NestedTensor(
            [torch.empty(samples, n, channels) if sampled else torch.empty(n, channels) for n in lengths],
            ragged_dims=ragged,
        ).packed_like(values)
        mapping = NestedTensor(maps, ragged_dims=() if kind == "sampled_batch_last" else (0,))
        reference = NestedTensor(
            [torch.empty(samples, n, 1) if sampled else torch.empty(n, 1) for n in tokens], ragged_dims=ragged
        )
        mask = (
            None
            if weights is None
            else NestedTensor(
                [torch.empty(mask_shape[1], n) if sampled else torch.empty(n) for n in lengths], ragged_dims=ragged
            ).packed_like(weights)
        )
        if kind == "sampled_batch_last":
            atom, mapping, reference = (v.transpose(0, 1) for v in (atom, mapping, reference))
            mask = None if mask is None else mask.transpose(0, 1)
    else:
        strided = kind == "dense_strided"
        atom = values.transpose(1, 2) if strided else values.transpose(1, 2).contiguous()
        if kind == "shared":
            mapping = maps[0]
        elif kind in ("layout", "sorted"):
            mapping = AtomTokenLayout.from_atom_to_token(maps[0], num_tokens=tokens[0], sort=kind == "sorted")
        elif kind == "assignment":
            mapping = torch.rand(2, samples, lengths[0], tokens[0], device=device, dtype=dtype)
        else:
            mapping = torch.stack(maps)
            if strided:
                mapping = torch.stack((mapping, mapping), dim=-1)[..., 0]
        reference = None
        mask = (
            None if weights is None else (weights.transpose(1, 2) if strided else weights.transpose(1, 2).contiguous())
        )

    def expected():
        v_parts = refs[0].split(lengths) if nested else refs[0].unbind(0)
        m_parts = (
            (None,) * len(lengths) if refs[1] is None else (refs[1].split(lengths) if nested else refs[1].unbind(0))
        )
        if kind == "assignment":
            return torch.stack(
                [
                    reference_reduction(v.transpose(0, 1), mat.double(), c, None if m is None else m.transpose(0, 1))
                    for v, m, mat, c in zip(v_parts, m_parts, mapping, tokens, strict=True)
                ]
            )
        indices = (
            mapping.unbind(0 if mapping.batch_first else 1)
            if nested
            else ((maps[0],) * len(lengths) if kind in ("shared", "layout", "sorted") else mapping.unbind(0))
        )
        parts = [
            reference_reduction(v, idx, c, m) for v, m, idx, c in zip(v_parts, m_parts, indices, tokens, strict=True)
        ]
        return torch.cat(parts) if nested else torch.stack(parts).transpose(1, 2)

    return (
        (atom, mapping, mask, reference, tokens[0]),
        tuple(x for x in (values, weights) if x is not None),
        tuple(x for x in refs if x is not None),
        expected,
    )


def _run(operator, atom, mapping, mask, reference, tokens):
    if isinstance(atom, NestedTensor):
        return operator(atom, mapping, token_reference=reference, atom_mask=mask).values()
    return operator(atom, mapping, num_tokens=tokens, atom_mask=mask)


@pytest.mark.usefixtures("compiler_cache")
class AtomToTokenChecks:
    bfloat16_tolerance = (1e-2, 1e-2)

    @pytest.mark.parametrize(
        ("kind", "dtype", "device_name", "masked"),
        [
            ("regular", torch.float32, "cuda", False),
            ("shared", torch.float16, "cuda", True),
            ("layout", torch.float16, "cuda", True),
            ("layout", torch.bfloat16, "cuda", True),
            ("layout", torch.float32, "cuda", True),
            ("sorted", torch.bfloat16, "cuda", True),
            ("sorted", torch.float32, "cuda", True),
            ("dense", torch.float16, "cuda", True),
            ("dense", torch.bfloat16, "cuda", True),
            ("dense", torch.float32, "cuda", True),
            ("dense", torch.float64, "cuda", True),
            ("dense_strided", torch.float32, "cuda", True),
            ("assignment", torch.float32, "cuda", True),
            ("assignment", torch.float64, "cuda", True),
            ("assignment", torch.float64, "cpu", True),
            ("nested", torch.bfloat16, "cuda", True),
            ("nested", torch.float32, "cuda", True),
            ("nested", torch.float64, "cuda", True),
            ("sampled", torch.float16, "cuda", True),
            ("sampled", torch.bfloat16, "cuda", True),
            ("sampled_batch_last", torch.float32, "cuda", True),
            ("empty", torch.float32, "cuda", True),
            ("empty_channels", torch.bfloat16, "cuda", True),
        ],
    )
    def test_forward_and_backward(self, request, kind, dtype, device_name, masked):
        device = "cpu" if device_name == "cpu" else request.getfixturevalue("cuda")
        inputs, leaves, references, reference = _case(self.reference, kind, dtype, device, True, masked=masked)
        output, expected = _run(self.operator, *inputs), reference()
        atol, rtol = self.bfloat16_tolerance if dtype == torch.bfloat16 else _TOLERANCE[dtype]
        torch.testing.assert_close(output.double(), expected, atol=atol, rtol=rtol)
        upstream = torch.randn_like(output)
        for got, want in zip(
            torch.autograd.grad(output, leaves, upstream),
            torch.autograd.grad(expected, references, upstream.double()),
            strict=True,
        ):
            torch.testing.assert_close(got.double(), want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_shared_assignment(self, device):
        atom = torch.randn(2, 7, 3, 4, device=device).transpose(1, 2).requires_grad_()
        weights = torch.rand(2, 1, 7, 5, device=device, requires_grad=True)
        mask = torch.rand(2, 1, 7, device=device, requires_grad=True)
        actual, expected = self.operator(atom, weights, atom_mask=mask), self.reference(atom, weights, 5, mask)
        torch.testing.assert_close(actual, expected)
        seed = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (atom, weights, mask), seed),
            torch.autograd.grad(expected, (atom, weights, mask), seed),
        )

    @pytest.mark.parametrize("autocast_dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("mask_kind", ("float32", "bool"))
    def test_autocast_assignment(self, cuda, autocast_dtype, mask_kind):
        atom = torch.randn(2, 6, 4, device=cuda, dtype=autocast_dtype, requires_grad=True)
        weights = torch.rand(2, 6, 3, device=cuda, dtype=torch.float32, requires_grad=True)
        mask = (
            torch.tensor([[True, False, True, True, False, True]] * 2, device=cuda)
            if mask_kind == "bool"
            else (0.5 + torch.rand(2, 6, device=cuda, dtype=torch.float32)).requires_grad_(True)
        )
        with torch.autocast("cuda", dtype=autocast_dtype):
            actual = self.operator(atom, weights, atom_mask=mask)
        assert actual.dtype == autocast_dtype
        expected = torch.stack(
            [
                self.reference(a.double(), w.to(autocast_dtype).double(), 3, m)
                for a, w, m in zip(atom, weights, mask.to(autocast_dtype).double(), strict=True)
            ]
        ).to(autocast_dtype)
        atol, rtol = self.bfloat16_tolerance if autocast_dtype == torch.bfloat16 else _TOLERANCE[autocast_dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        operands = (atom, weights, mask) if mask.requires_grad else (atom, weights)
        upstream = torch.randn_like(actual)
        for got, want in zip(
            torch.autograd.grad(actual, operands, upstream),
            torch.autograd.grad(expected, operands, upstream),
            strict=True,
        ):
            assert got.dtype == want.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @pytest.mark.parametrize("kind", ("bool", "int32", "int64_mask"))
    def test_integer_assignment(self, device, dtype, kind):
        atom = torch.tensor([[2.0, -1.0], [4.0, 3.0]], device=device, dtype=dtype, requires_grad=True)
        weights = (
            torch.tensor([[2, 0], [1, 3]], device=device, dtype=torch.int32)
            if kind == "int32"
            else torch.tensor([[True, False], [True, True]], device=device)
        )
        mask = torch.tensor([2, 3], device=device, dtype=torch.int64) if kind == "int64_mask" else None
        actual = self.operator(atom, weights, atom_mask=mask)
        expected = self.reference(atom.double(), weights.double(), 2, None if mask is None else mask.double()).to(dtype)
        atol, rtol = self.bfloat16_tolerance if dtype == torch.bfloat16 else _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        upstream = torch.ones_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, atom, upstream)[0],
            torch.autograd.grad(expected, atom, upstream)[0],
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_complex_assignment(self, device):
        atom = torch.randn(2, 5, 3, device=device, dtype=torch.complex64, requires_grad=True)
        weights = (0.25 + torch.rand(2, 5, 4, device=device)).requires_grad_(True)
        mask = (0.5 + torch.rand(2, 5, device=device)).requires_grad_(True)
        actual = self.operator(atom, weights, atom_mask=mask)
        expected = torch.stack([self.reference(a, w, 4, m) for a, w, m in zip(atom, weights, mask, strict=True)])
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (atom, weights, mask), upstream),
            torch.autograd.grad(expected, (atom, weights, mask), upstream),
        )

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    def test_masked_nonfinite_atoms(self, cuda, dtype):
        atom = torch.tensor(
            [[[1.0, 2.0], [torch.nan, torch.inf], [5.0, 10.0], [7.0, 14.0]]],
            dtype=dtype,
            device=cuda,
            requires_grad=True,
        )
        mapping = torch.tensor([[0, 0, 1, 1]], device=cuda)
        mask = torch.tensor([[True, False, True, True]], device=cuda)
        actual = self.operator(atom, mapping, num_tokens=3, atom_mask=mask)
        clean = atom.squeeze(0).double().masked_fill(~mask[0, :, None], 0)
        expected = self.reference(clean, mapping[0], 3, mask[0].double()).unsqueeze(0).to(dtype)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), atom), torch.autograd.grad(expected.sum(), atom))

    @pytest.mark.parametrize("mode", ("regular", "indexed_masked", "nested_masked", "assignment", "assignment_scalar"))
    def test_mixed_derivatives(self, cuda, mode):
        torch.manual_seed(912)
        if mode == "regular":
            layout = AtomTokenLayout.regular(4, 3, device=cuda)
            atom = torch.randn(2, 12, 5, device=cuda, requires_grad=True)
            out = self.operator(atom, layout)
            expected = torch.stack([self.reference(a, layout.atom_to_token, 4, None) for a in atom])
            upstream = torch.randn_like(out, requires_grad=True)
            (dx,), (ref_dx,) = (
                torch.autograd.grad(out, atom, upstream, create_graph=True),
                torch.autograd.grad(expected, atom, upstream, create_graph=True),
            )
            seed = torch.randn_like(dx)
            torch.testing.assert_close(dx, ref_dx)
            torch.testing.assert_close(
                torch.autograd.grad(dx, upstream, seed)[0], torch.autograd.grad(ref_dx, upstream, seed)[0]
            )
            return

        if mode in ("assignment", "assignment_scalar"):
            atom = torch.randn(2, 6, 4, device=cuda, requires_grad=True)
            weights = (0.25 + torch.rand(2, 6, 3, device=cuda)).requires_grad_(True)
            mask = (0.5 + torch.rand(() if mode == "assignment_scalar" else (2, 6), device=cuda)).requires_grad_(True)
            out = self.operator(atom, weights, atom_mask=mask)
            expected = torch.stack(
                [self.reference(a, w, 3, m) for a, w, m in zip(atom, weights, mask.expand(2, 6), strict=True)]
            )
            upstream = torch.randn_like(out, requires_grad=True)
            dx, _, dm = torch.autograd.grad(out, (atom, weights, mask), upstream, create_graph=True)
            ref_dx, _, ref_dm = torch.autograd.grad(expected, (atom, weights, mask), upstream, create_graph=True)
            sx, sm = torch.randn_like(dx), torch.randn_like(dm)
            torch.testing.assert_close(
                torch.autograd.grad(dx, (weights, mask, upstream), sx, retain_graph=True),
                torch.autograd.grad(ref_dx, (weights, mask, upstream), sx, retain_graph=True),
            )
            torch.testing.assert_close(
                torch.autograd.grad(dm, (atom, weights, upstream), sm),
                torch.autograd.grad(ref_dm, (atom, weights, upstream), sm),
            )
            return

        inputs, leaves, references, reference = _case(
            self.reference, "nested" if mode == "nested_masked" else "dense", torch.float32, cuda, True, masked=True
        )
        out, expected = _run(self.operator, *inputs), reference()
        upstream = torch.randn_like(out, requires_grad=True)
        ref_up = upstream.detach().double().requires_grad_(True)
        dx, dm = torch.autograd.grad(out, leaves, upstream, create_graph=True)
        ref_dx, ref_dm = torch.autograd.grad(expected, references, ref_up, create_graph=True)
        sx, sm = torch.randn_like(dx), torch.randn_like(dm)
        for got, want in zip(
            torch.autograd.grad(dx, (leaves[1], upstream), sx, retain_graph=True),
            torch.autograd.grad(ref_dx, (references[1], ref_up), sx.double(), retain_graph=True),
            strict=True,
        ):
            torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-5)
        for got, want in zip(
            torch.autograd.grad(dm, (*leaves, upstream), sm),
            torch.autograd.grad(ref_dm, (*references, ref_up), sm.double()),
            strict=True,
        ):
            torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("kind", ["dense", "nested"])
    def test_compiled(self, cuda, kind):
        compiled = torch.compile(partial(_run, self.operator), fullgraph=True, dynamic=True)
        for variant in (0, 1):
            inputs, leaves, references, reference = _case(self.reference, kind, torch.float32, cuda, True, variant)
            output, expected = compiled(*inputs), reference()
            torch.testing.assert_close(output.double(), expected, atol=1e-5, rtol=1e-5)
            upstream = torch.randn_like(output)
            for got, want in zip(
                torch.autograd.grad(output, leaves, upstream),
                torch.autograd.grad(expected, references, upstream.double()),
                strict=True,
            ):
                torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-5)
