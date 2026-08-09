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
from danling.tensors import NestedTensor
from torch.autograd import forward_ad

from oops import AtomTokenLayout, token_to_atom_broadcast


def _nested_case(
    lengths, mappings, *, samples=None, dtype=torch.float32, device="cpu", channels=4, requires_grad=False
):
    shape = (sum(lengths), channels) if samples is None else (sum(lengths), samples, channels)
    tok_tmpl = NestedTensor(
        [torch.empty(n, channels) if samples is None else torch.empty(samples, n, channels) for n in lengths],
        ragged_dims=(0,) if samples is None else (1,),
    )
    if dtype == torch.bool:
        values = torch.randint(0, 2, shape, dtype=torch.bool, device=device)
    elif not dtype.is_floating_point and not dtype.is_complex:
        values = torch.randint(-7, 8, shape, dtype=dtype, device=device)
    else:
        values = torch.randn(shape, dtype=dtype, device=device, requires_grad=requires_grad)
    map_tmpl = NestedTensor([torch.empty(1, dtype=torch.long) for _ in mappings], ragged_dims=(0,))
    flat = [idx for m in mappings for idx in m]
    indices = (
        torch.tensor(flat, dtype=torch.long, device=device) if flat else torch.empty(0, dtype=torch.long, device=device)
    )
    mapping = map_tmpl.packed_with_lengths(indices, torch.tensor([len(m) for m in mappings]))
    return tok_tmpl.packed_like(values), mapping, values, indices


def _nested_reference(values, indices, token_lengths, atom_lengths):
    parts = [
        tok.index_select(0, idx.clamp(0, max(tok.shape[0] - 1, 0)))
        for tok, idx in zip(values.split(token_lengths), indices.split(atom_lengths), strict=True)
    ]
    return torch.cat(parts) if parts else values.new_empty((0, *values.shape[1:]))


def _run(tokens, mapping):
    result = token_to_atom_broadcast(tokens, mapping)
    return result.values() if isinstance(result, NestedTensor) else result


@pytest.mark.usefixtures("compiler_cache")
class TestTokenToAtomBroadcast:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_shared_assignment(self, device):
        token = torch.randn(2, 5, 3, 4, device=device).transpose(1, 2).requires_grad_()
        weights = torch.rand(2, 1, 7, 5, device=device, requires_grad=True)
        actual, expected = token_to_atom_broadcast(token, weights), weights @ token
        torch.testing.assert_close(actual, expected)
        seed = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, (token, weights), seed),
            torch.autograd.grad(expected, (token, weights), seed),
        )

    @pytest.mark.parametrize("autocast_dtype", (torch.float16, torch.bfloat16))
    def test_autocast_assignment(self, cuda, autocast_dtype):
        token = torch.randn(2, 3, 4, device=cuda, dtype=autocast_dtype, requires_grad=True)
        weights = torch.rand(2, 5, 3, device=cuda, dtype=torch.float32, requires_grad=True)
        with torch.autocast("cuda", dtype=autocast_dtype):
            actual = token_to_atom_broadcast(token, weights)
            assert token_to_atom_broadcast(token.detach().double(), weights).dtype == torch.float64
        assert actual.dtype == autocast_dtype
        expected = (weights.to(autocast_dtype).double() @ token.double()).to(autocast_dtype)
        tol = 2e-2 if autocast_dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        upstream = torch.randn_like(actual)
        for got, want in zip(
            torch.autograd.grad(actual, (token, weights), upstream),
            torch.autograd.grad(expected, (token, weights), upstream),
            strict=True,
        ):
            assert got.dtype == want.dtype
            torch.testing.assert_close(got, want, atol=tol, rtol=tol)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64))
    @pytest.mark.parametrize("weight_dtype", (torch.bool, torch.int32))
    def test_integer_assignment(self, device, dtype, weight_dtype):
        token = torch.tensor([[2.0, -1.0], [3.0, 4.0]], device=device, dtype=dtype, requires_grad=True)
        weights = torch.tensor(
            [[1, 0], [1, 1]] if weight_dtype is torch.bool else [[2, -1], [0, 3]], device=device, dtype=weight_dtype
        )
        actual, expected = token_to_atom_broadcast(token, weights), (weights.double() @ token.double()).to(dtype)
        upstream = torch.ones_like(actual)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, token, upstream)[0], torch.autograd.grad(expected, token, upstream)[0]
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64))
    @pytest.mark.parametrize("kind", ("index", "layout", "assignment", "sampled_index"))
    def test_dense_broadcast(self, device, dtype, kind):
        if kind == "sampled_index":
            tokens = torch.randn(2, 3, 5, 4, device=device, dtype=dtype, requires_grad=True)
            index = torch.tensor([[0, 2, 4, 1], [3, 1, 0, 2]], device=device)
            actual = token_to_atom_broadcast(tokens, index)
            expected = torch.stack([part.index_select(-2, idx) for part, idx in zip(tokens, index, strict=True)])
        else:
            tokens = torch.randn(2, 4, 3, device=device, dtype=dtype, requires_grad=True)
            index = torch.tensor([0, 2, 3, 1, 0, 2], device=device)
            mapping = (
                AtomTokenLayout.from_atom_to_token(index, num_tokens=4)
                if kind == "layout"
                else (torch.nn.functional.one_hot(index, 4).to(dtype) if kind == "assignment" else index)
            )
            actual, expected = token_to_atom_broadcast(tokens, mapping), tokens.index_select(-2, index)
        upstream = torch.randn_like(expected)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, tokens, upstream)[0], torch.autograd.grad(expected, tokens, upstream)[0]
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", (torch.int64, torch.bool, torch.complex64))
    @pytest.mark.parametrize("kind", ("index", "assignment", "nested"))
    def test_nonfloat_broadcast(self, device, dtype, kind):
        if kind == "nested":
            nt_tok, nt_map, values, indices = _nested_case(
                (2, 3), ((1, 0), (2, 0, 1)), dtype=dtype, device=device, requires_grad=dtype.is_complex
            )
            actual, expected = _run(nt_tok, nt_map), _nested_reference(values, indices, (2, 3), (2, 3))
            leaves = (values,)
        else:
            index = torch.tensor([0, 2, 1, 0], device=device)
            tokens = (
                torch.tensor([[True, False], [False, True], [True, True]], device=device)
                if dtype is torch.bool
                else (
                    torch.randn(2, 3, 4, device=device, dtype=dtype, requires_grad=True)
                    if dtype.is_complex
                    else torch.arange(24, device=device, dtype=dtype).reshape(2, 3, 4)
                )
            )
            if kind == "assignment":
                mapping = torch.tensor(
                    [[1, 0, 2], [0, 1, 1]],
                    device=device,
                    dtype=dtype if dtype.is_complex else torch.float32,
                    requires_grad=dtype.is_complex,
                )
                expected = (mapping @ tokens.to(mapping.dtype)).to(dtype)
                leaves = (tokens, mapping)
            else:
                mapping = index
                expected = tokens.index_select(-2, index)
                leaves = (tokens,)
            actual = token_to_atom_broadcast(tokens, mapping)
        torch.testing.assert_close(actual, expected)
        if dtype.is_complex:
            seed = torch.randn_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, leaves, seed), torch.autograd.grad(expected, leaves, seed)
            )

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64))
    @pytest.mark.parametrize("mode", ("nested", "sampled", "empty", "jvp"))
    def test_nested_broadcast(self, cuda, dtype, mode):
        lengths = (0, 3) if mode == "empty" else (2, 4, 3)
        mappings = ((), (2, 0)) if mode == "empty" else ((1, 0, 1), (2, 1), (0, 2, 1))
        tokens, mapping, values, indices = _nested_case(
            lengths,
            mappings,
            samples=3 if mode == "sampled" else None,
            dtype=dtype,
            device=cuda,
            requires_grad=mode != "jvp",
        )
        atom_lengths = tuple(map(len, mappings))
        if mode == "jvp":
            tangent = torch.randn_like(values)
            with forward_ad.dual_level():
                primal, actual_tangent = forward_ad.unpack_dual(
                    _run(tokens.packed_like(forward_ad.make_dual(values, tangent)), mapping)
                )
            torch.testing.assert_close(primal, _nested_reference(values, indices, lengths, atom_lengths))
            torch.testing.assert_close(actual_tangent, _nested_reference(tangent, indices, lengths, atom_lengths))
            return

        actual = _run(tokens, mapping)
        ref_values = values.detach().double().requires_grad_(True)
        expected = _nested_reference(ref_values, indices, lengths, atom_lengths)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected.to(dtype))
        torch.testing.assert_close(
            torch.autograd.grad(actual, values, upstream)[0],
            torch.autograd.grad(expected, ref_values, upstream.double())[0].to(dtype),
        )

    def test_nested_clamped_mapping(self, cuda):
        lengths, mappings = (0, 5, 0, 7, 0), ((), (-3, 9, 0, 1) * 4, (), (6, 2, -1, 8) * 4, ())
        tokens, mapping, values, indices = _nested_case(lengths, mappings, samples=3, device=cuda, requires_grad=True)
        ref_values = values.detach().clone().requires_grad_(True)
        actual, expected = _run(tokens, mapping), _nested_reference(
            ref_values, indices, lengths, tuple(map(len, mappings))
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        upstream = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, values, upstream)[0],
            torch.autograd.grad(expected, ref_values, upstream)[0],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_compiled_dynamic_tokens(self, cuda):
        compiled_dense = torch.compile(
            lambda tokens, idx, keep: token_to_atom_broadcast(tokens[keep], idx[keep]), fullgraph=True, dynamic=True
        )
        tokens, indices = torch.randn(7, 3, device=cuda, requires_grad=True), torch.arange(7, device=cuda)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            for length in (3, 0, 5):
                keep = indices < length
                actual, expected = compiled_dense(tokens, indices, keep), tokens[keep]
                seed = torch.randn_like(expected)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, tokens, seed), torch.autograd.grad(expected, tokens, seed)
                )

        compiled_nested = torch.compile(_run, fullgraph=True, dynamic=True)
        for lengths, mappings in (((2, 4), ((1, 0), (3, 1, 0))), ((3, 2), ((0, 2, 1), (1,)))):
            nt_tokens, nt_map, values, flat_idx = _nested_case(lengths, mappings, device=cuda, requires_grad=True)
            torch.testing.assert_close(
                compiled_nested(nt_tokens, nt_map),
                _nested_reference(values, flat_idx, lengths, tuple(map(len, mappings))),
            )
