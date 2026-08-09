# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import partial

import pytest
import torch
from danling.tensors import NestedTensor

from oops import AtomTokenLayout, atom_to_token_mean

from ._reduction_cases import AtomToTokenChecks

_DENOMINATOR_OFFSET = 1e-6


def _reference(values, mapping, tokens, mask, offset=_DENOMINATOR_OFFSET):
    weights = torch.ones(values.shape[:-1], device=values.device, dtype=values.dtype) if mask is None else mask
    if mapping.is_floating_point():
        weighted = mapping * weights.unsqueeze(-1)
        numerator = weighted.transpose(-1, -2).to(values.dtype) @ values
        counts = weighted.sum(-2)
    else:
        numerator = torch.zeros(tokens, *values.shape[1:], device=values.device, dtype=values.dtype).index_add(
            0, mapping, values * weights.unsqueeze(-1)
        )
        counts = torch.zeros(tokens, *weights.shape[1:], device=values.device, dtype=values.dtype).index_add(
            0, mapping, weights
        )
    denominator = torch.where(counts > 0, counts + offset, torch.ones_like(counts))
    return numerator / denominator.unsqueeze(-1)


class TestAtomToTokenMean(AtomToTokenChecks):
    operator = staticmethod(partial(atom_to_token_mean, denominator_offset=_DENOMINATOR_OFFSET))
    reference = staticmethod(_reference)

    def test_broadcast_mask_vjp(self, cuda):
        atom = torch.tensor([[2.0], [5.0]], device=cuda, requires_grad=True)
        weights = torch.ones(2, 1, device=cuda, requires_grad=True)
        mask = torch.tensor([[1.0, 3.0], [2.0, 0.0]], device=cuda)
        upstream = torch.tensor([[[4.0]], [[-2.0]]], device=cuda)
        actual = atom_to_token_mean(atom, weights, atom_mask=mask)
        expected = _reference(atom, weights, 1, mask, offset=0)
        inputs = atom, weights
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream)
        )

    def test_compiled_negative_autocast(self, cuda, logical_negative_view):
        values = torch.arange(12, device=cuda, dtype=torch.float32).view(3, 4)
        atom = logical_negative_view(values)[:, 1::2].requires_grad_()
        weights = torch.eye(3, device=cuda, requires_grad=True)
        mean = torch.compile(atom_to_token_mean, dynamic=True, fullgraph=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = mean(atom, weights)
        atom_grad, weight_grad = torch.autograd.grad(output, (atom, weights), torch.ones_like(output))
        expected = values[:, 1::2]
        totals = expected.sum(-1)
        torch.testing.assert_close(output, expected.bfloat16())
        torch.testing.assert_close(atom_grad, torch.ones_like(atom))
        torch.testing.assert_close(weight_grad, totals[:, None] - totals[None, :])

    def test_compiled_negative_broadcast(self, cuda, logical_negative_view):
        values = torch.arange(24, device=cuda, dtype=torch.bfloat16).view(1, 2, 3, 4)
        atom = logical_negative_view(values)[..., 1::2].requires_grad_()
        weights = torch.eye(3, device=cuda, dtype=atom.dtype).repeat(2, 1, 1, 1).requires_grad_()
        mask = torch.ones(2, 1, 3, device=cuda, dtype=atom.dtype)
        mean = torch.compile(atom_to_token_mean, dynamic=True, fullgraph=True)
        output = mean(atom, weights, atom_mask=mask)
        expected = values[..., 1::2].expand_as(output)
        torch.testing.assert_close(output, expected)
        dx, dw = torch.autograd.grad(output, (atom, weights), torch.ones_like(output))
        torch.testing.assert_close(dx, torch.full_like(atom, 2))
        totals = expected.sum(-1).sum(1, keepdim=True)
        torch.testing.assert_close(dw, totals[..., :, None] - totals[..., None, :])

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype, weight_dtype", [(torch.int8, torch.bool), (torch.uint8, torch.int32)])
    def test_integer_atom_mean(self, device, dtype, weight_dtype):
        atom = torch.full((16, 1), 20, device=device, dtype=dtype)
        weights = torch.ones((16, 1), device=device, dtype=weight_dtype)
        torch.testing.assert_close(atom_to_token_mean(atom, weights), torch.full((1, 1), 20.0, device=device))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("layout_kind", ["sorted", "batched", "nested"])
    @pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int32, torch.int64])
    @pytest.mark.parametrize("offset", [0.0, 0.5])
    def test_integer_mask_offset(self, cuda, dtype, layout_kind, mask_dtype, offset):
        mapping_1d = torch.tensor([0, 0, 1, 0, 1, 1], device=cuda, dtype=torch.long)
        raw_mask = (
            [[1, 0, 1, 1, 0, 1], [1, 1, 0, 0, 1, 1]]
            if mask_dtype is torch.bool
            else [[2, 0, 1, 3, 0, 2], [1, 2, 0, 0, 1, 3]]
        )
        mask = torch.tensor(raw_mask, device=cuda, dtype=mask_dtype)
        atom = torch.randn((2, 6, 4), device=cuda, dtype=dtype, requires_grad=True)

        if layout_kind == "sorted":
            layout = AtomTokenLayout.from_atom_to_token(mapping_1d, num_tokens=2, detect_regular=False, sort=True)
            output = atom_to_token_mean(atom, layout, atom_mask=mask, denominator_offset=offset)
        elif layout_kind == "batched":
            output = atom_to_token_mean(
                atom, mapping_1d.expand(2, -1), num_tokens=2, atom_mask=mask, denominator_offset=offset
            )
        else:
            features = NestedTensor([torch.empty(6, 4)] * 2, ragged_dims=(0,)).packed_like(atom.flatten(0, 1))
            indices = NestedTensor([mapping_1d, mapping_1d], ragged_dims=(0,))
            masks = NestedTensor(list(mask.unbind()), ragged_dims=(0,))
            tokens = NestedTensor([torch.empty(2, 1)] * 2, ragged_dims=(0,))
            output = (
                atom_to_token_mean(
                    features, indices, token_reference=tokens, atom_mask=masks, denominator_offset=offset
                )
                .values()
                .reshape(2, 2, 4)
            )

        ref_atom = atom.detach().double().requires_grad_(True)
        expected = torch.stack(
            [_reference(a, mapping_1d, 2, m, offset) for a, m in zip(ref_atom, mask.double(), strict=True)]
        )
        tol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
        torch.testing.assert_close(output, expected.to(dtype), atol=tol, rtol=tol)
        torch.testing.assert_close(
            torch.autograd.grad(output.sum(), atom)[0],
            torch.autograd.grad(expected.sum(), ref_atom)[0].to(dtype),
            atol=tol,
            rtol=tol,
        )

    def test_compiled_transposed_atoms(self, cuda):
        values = torch.randn(2, 8, 1, device=cuda, requires_grad=True)
        weights = torch.tensor([[0.5], [0.75]], device=cuda, requires_grad=True)
        atom = NestedTensor(list(values.unbind()), ragged_dims=()).transpose(1, 2)
        mask = NestedTensor(list(weights.unbind()), ragged_dims=())
        mapping = NestedTensor([torch.zeros(1, device=cuda, dtype=torch.long)] * 2, ragged_dims=())
        tokens = NestedTensor([torch.empty(1, 1)] * 2, ragged_dims=())
        actual = torch.compile(atom_to_token_mean, fullgraph=True)(
            atom, mapping, token_reference=tokens, atom_mask=mask, denominator_offset=1.0
        ).values()
        expected = values.transpose(1, 2) * (weights / (1 + weights)).unsqueeze(-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (values, weights)),
            torch.autograd.grad(expected.sum(), (values, weights)),
        )

    def test_assignment_weight_jvp(self):
        atom = torch.tensor([[1.0, 2.0], [4.0, -1.0], [2.0, 5.0]], dtype=torch.float64)
        weights = atom.new_tensor([[0.5, -1.0], [0.25, 0.0], [1.0, -0.5]])
        mask = atom.new_tensor([0.75, 0.5, 1.25])
        direction = atom.new_tensor([[-0.5, 0.25], [1.25, -0.5], [0.125, 1.0]])
        actual = torch.func.jvp(
            lambda w: atom_to_token_mean(atom, w, atom_mask=mask, denominator_offset=_DENOMINATOR_OFFSET),
            (weights,),
            (direction,),
        )
        torch.testing.assert_close(
            actual, torch.func.jvp(lambda w: _reference(atom, w, 2, mask), (weights,), (direction,))
        )

    def test_empty_assignment(self, cuda):
        atom = torch.empty((2, 3, 0), device=cuda, dtype=torch.float64, requires_grad=True)
        weights = atom.new_ones((2, 3, 4), requires_grad=True)
        actual = torch.vmap(atom_to_token_mean)(atom, weights)
        torch.testing.assert_close(actual, atom.new_empty((2, 4, 0)))
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (atom, weights)), (torch.zeros_like(atom), torch.zeros_like(weights))
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_half_overflow_mean(self, cuda, dtype):
        values = (41984.0, 35840.0)
        atom = torch.tensor(values, device=cuda, dtype=dtype).unsqueeze(-1).requires_grad_()
        weights, mask = atom.new_ones((2, 1), requires_grad=True), atom.new_ones((2,), requires_grad=True)
        result = atom_to_token_mean(atom, weights, atom_mask=mask)
        expected = sum(values) / 2
        coeffs = [(v - expected) * 8 for v in values]
        torch.testing.assert_close(result, atom.new_tensor([[expected]]))
        torch.testing.assert_close(
            torch.autograd.grad(result, (atom, weights, mask), result.new_full(result.shape, 16.0)),
            (atom.new_full(atom.shape, 8.0), weights.new_tensor(coeffs).unsqueeze(-1), mask.new_tensor(coeffs)),
        )

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    def test_dense_hvp(self, device, dtype):
        const_x = torch.ones((3, 1), device=device, dtype=dtype, requires_grad=True)
        const_w = torch.ones((3, 1), device=device, dtype=dtype, requires_grad=True)
        assert torch.equal(
            torch.autograd.grad(atom_to_token_mean(const_x, const_w).sum(), (const_x, const_w))[1],
            torch.zeros_like(const_w),
        )
        atom = torch.tensor([[10.0], [8.0]], device=device, dtype=dtype, requires_grad=True)
        weights, mask, seed = (
            atom.new_ones((2, 1), requires_grad=True),
            atom.new_ones((), requires_grad=True),
            atom.new_ones((1, 1), requires_grad=True),
        )

        def loss(x, w, m, g):
            return (atom_to_token_mean(x, w, atom_mask=m).float() * g.float()).sum()

        def ref(x, w, m, g):
            weighted = w.float() * m.float()
            mean = ((weighted.mT @ x.float()) / weighted.sum(0).unsqueeze(-1)).to(dtype).float()
            return (mean * g.float()).sum()

        direction = (atom.new_tensor([[0.125], [-0.125]]), weights.new_tensor([[1.0], [2.0]]), mask.new_tensor(-0.125))
        _, pullback = torch.func.vjp(torch.func.grad(loss, argnums=(0, 1, 2)), atom, weights, mask, seed)
        _, expected = torch.func.vjp(torch.func.grad(ref, argnums=(0, 1, 2)), atom, weights, mask, seed)
        tol = 3e-2 if dtype is torch.bfloat16 else (1e-2 if dtype is torch.float16 else 1e-5)
        torch.testing.assert_close(pullback(direction), expected(direction), rtol=tol, atol=tol)
