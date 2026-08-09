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

import math

import pytest
import torch
from danling.tensors import NestedTensor
from torch.nn import functional as F

from oops import AtomTokenLayout, token_pair_to_atom_window_gather


def _reference(token_pair, atom_to_token, n_queries, n_keys):
    atoms = atom_to_token.numel()
    blocks = math.ceil(atoms / n_queries)
    query = F.pad(atom_to_token, (0, blocks * n_queries - atoms)).reshape(blocks, n_queries)
    left = (n_keys - n_queries) // 2
    key = F.pad(atom_to_token, (left, (blocks - 1) * n_queries + n_keys - left - atoms)).unfold(0, n_keys, n_queries)
    return token_pair[..., query[:, :, None].expand(-1, -1, n_keys), key[:, None, :].expand(-1, n_queries, -1), :]


def _clamped_reference(token_pair, atom_to_token, n_queries, n_keys, num_valid_atoms):
    atoms = atom_to_token.numel()
    blocks = math.ceil(atoms / n_queries)
    query = F.pad(atom_to_token, (0, blocks * n_queries - atoms)).reshape(blocks, n_queries)
    starts = (torch.arange(blocks, device=atom_to_token.device) * n_queries - (n_keys - n_queries) // 2).clamp(
        0, max(num_valid_atoms - n_keys, 0)
    )
    key_atoms = starts[:, None] + torch.arange(n_keys, device=atom_to_token.device)[None]
    key = torch.where((key_atoms >= 0) & (key_atoms < num_valid_atoms), atom_to_token[key_atoms.clamp(0, atoms - 1)], 0)
    return token_pair[..., query[:, :, None].expand(-1, -1, n_keys), key[:, None, :].expand(-1, n_queries, -1), :]


def _nested_reference(pair_values, mapping_values, token_lengths, atom_lengths, n_queries, n_keys, valid=None):
    channels = pair_values.shape[-1]
    outputs = []
    for sample, (pair, mapping, tokens) in enumerate(
        zip(
            pair_values.split([n * n for n in token_lengths]),
            mapping_values.split(list(atom_lengths)),
            token_lengths,
            strict=True,
        )
    ):
        pair = pair.reshape(tokens, tokens, channels)
        if mapping.numel() == 0:
            outputs.append(pair.new_empty((0, n_queries, n_keys, channels)) + pair.sum() * 0)
        elif valid is None:
            outputs.append(_reference(pair, mapping, n_queries, n_keys))
        else:
            outputs.append(
                _clamped_reference(
                    pair, mapping, n_queries, n_keys, valid if isinstance(valid, int) else int(valid[sample])
                )
            )
    return torch.cat(outputs)


def _case(kind, dtype, device, training, variant=0):
    torch.manual_seed(8421 + variant)
    channels = 8
    if kind in ("nested", "empty", "nested-valid"):
        tokens = (0, 3) if kind == "empty" else ((3, 5) if not variant else (4, 6))
        mappings = tuple(
            torch.empty(0, dtype=torch.long) if kind == "empty" else torch.arange(2 * n) % n for n in tokens
        )
        tmpl = NestedTensor([torch.empty(n, n, channels) for n in tokens], ragged_dims=(0, 1))
        values = torch.randn(tmpl.concat.shape, device=device, dtype=dtype, requires_grad=training)
        indices = torch.cat([m.to(device=device, dtype=torch.long) for m in mappings])
        lengths = tuple(m.numel() for m in mappings)
        mapping = tmpl.packed_with_lengths(indices, torch.tensor(lengths, dtype=torch.int64))
        ref = values.detach().double().requires_grad_(training)
        valid = torch.tensor([n - 1 for n in lengths]) if kind == "nested-valid" else None
        return (
            (tmpl.packed_like(values), mapping, 2, 4, valid),
            values,
            ref,
            lambda: _nested_reference(ref, indices, tokens, lengths, 2, 4, valid),
        )

    if kind == "raw-batched":
        values = torch.randn(2, 7, 7, channels, device=device, dtype=dtype, requires_grad=training)
        mapping = torch.stack([torch.arange(13, device=device).roll(off) % 7 for off in (0, 2)])
        ref = values.detach().double().requires_grad_(training)
        return (
            (values, mapping, 3, 8, None),
            values,
            ref,
            lambda: torch.stack([_reference(p, ids, 3, 8) for p, ids in zip(ref, mapping, strict=True)]),
        )

    atoms, tokens, queries, keys = (
        (40, 10, 32, 128)
        if kind in ("clamped", "clamped-zero")
        else ((28, 7, 3, 8) if kind == "regular-odd" else (128, 32, 32, 64))
    )
    index = (
        torch.repeat_interleave(torch.arange(tokens, device=device), torch.tensor([5, 3] * 16, device=device))
        if kind == "irregular"
        else torch.arange(atoms, device=device) // 4
    )
    mapping = index if kind == "raw" else AtomTokenLayout.from_atom_to_token(index, num_tokens=tokens)
    values = torch.randn(1, tokens, tokens, channels, device=device, dtype=dtype, requires_grad=training)
    ref = values.detach().double().requires_grad_(training)
    valid = 37 if kind == "clamped" else (0 if kind == "clamped-zero" else None)
    oracle = (
        (lambda: torch.stack([_clamped_reference(part, index, queries, keys, int(valid)) for part in ref]))
        if valid is not None
        else (lambda: _reference(ref, index, queries, keys))
    )
    return (values, mapping, queries, keys, valid), values, ref, oracle


def _run(pair, mapping, queries, keys, valid):
    out = token_pair_to_atom_window_gather(
        pair, mapping, num_query_atoms=queries, num_key_atoms=keys, num_valid_atoms=valid
    )
    return out.values() if isinstance(out, NestedTensor) else out


@pytest.mark.usefixtures("compiler_cache")
class TestTokenPairToAtomWindowGather:
    @pytest.mark.parametrize(
        ("kind", "dtype", "device_name"),
        [
            ("regular", torch.float32, "cuda"),
            ("irregular", torch.float16, "cuda"),
            ("raw", torch.bfloat16, "cuda"),
            ("raw-batched", torch.float32, "cuda"),
            ("clamped", torch.float32, "cpu"),
            ("clamped", torch.bfloat16, "cuda"),
            ("clamped", torch.float64, "cuda"),
            ("nested", torch.float16, "cuda"),
            ("nested", torch.float64, "cuda"),
            ("nested-valid", torch.bfloat16, "cuda"),
            ("empty", torch.float32, "cuda"),
        ],
    )
    def test_forward(self, request, kind, dtype, device_name):
        device = "cpu" if device_name == "cpu" else request.getfixturevalue("cuda")
        inputs, _, _, oracle = _case(kind, dtype, device, False)
        torch.testing.assert_close(_run(*inputs).double(), oracle(), atol=0, rtol=0)

    @pytest.mark.parametrize(
        ("kind", "dtype", "deterministic"),
        [
            ("regular", torch.float16, False),
            ("regular", torch.bfloat16, False),
            ("regular", torch.float32, True),
            ("regular", torch.float64, True),
            ("regular-odd", torch.float32, True),
            ("irregular", torch.float16, False),
            ("raw", torch.float32, False),
            ("raw-batched", torch.bfloat16, False),
            ("clamped", torch.bfloat16, False),
            ("clamped", torch.float64, True),
            ("clamped-zero", torch.float32, False),
            ("nested", torch.float16, False),
            ("nested", torch.bfloat16, False),
            ("nested", torch.float64, True),
            ("nested-valid", torch.float32, False),
            ("empty", torch.float32, True),
        ],
    )
    def test_backward(self, cuda, kind, dtype, deterministic):
        inputs, values, reference, oracle = _case(kind, dtype, cuda, True)
        prev, prev_warn = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        try:
            torch.use_deterministic_algorithms(deterministic)
            actual = _run(*inputs)
            upstream = torch.randn_like(actual)
            (gradient,) = torch.autograd.grad(actual, values, upstream, retain_graph=deterministic)
            if deterministic:
                torch.testing.assert_close(gradient, torch.autograd.grad(actual, values, upstream)[0], atol=0, rtol=0)
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
        expected = oracle()
        torch.testing.assert_close(actual.double(), expected, atol=0, rtol=0)
        atol, rtol = (
            (1.5e-1, 2e-2)
            if dtype in (torch.float16, torch.bfloat16)
            else ((1e-10, 1e-10) if dtype is torch.float64 else (1e-5, 1e-5))
        )
        torch.testing.assert_close(
            gradient.double(), torch.autograd.grad(expected, reference, upstream.double())[0], atol=atol, rtol=rtol
        )

    @pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.complex64])
    @pytest.mark.parametrize("valid", [None, 5])
    def test_nonfloat_dtypes(self, cuda, dtype, valid):
        for dev in ((cuda, torch.device("cpu")) if valid is not None else (cuda,)):
            mapping = torch.tensor([0, 1, 2, 1, 0, 3], device=dev)
            pair = (
                (torch.arange(32, device=dev).reshape(1, 4, 4, 2) % 3 == 0)
                if dtype is torch.bool
                else (
                    torch.randn(1, 4, 4, 2, device=dev, dtype=dtype, requires_grad=True)
                    if dtype.is_complex
                    else torch.arange(32, device=dev, dtype=dtype).reshape(1, 4, 4, 2)
                )
            )
            actual = token_pair_to_atom_window_gather(
                pair, mapping, num_query_atoms=2, num_key_atoms=4, num_valid_atoms=valid
            )
            expected = (
                _reference(pair, mapping, 2, 4) if valid is None else _clamped_reference(pair, mapping, 2, 4, valid)
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            if dtype.is_complex:
                seed = torch.randn_like(actual)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, pair, seed)[0], torch.autograd.grad(expected, pair, seed)[0]
                )

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize("extent_dtype", [torch.uint8, torch.int64, torch.bool])
    def test_clamped_extent_tensor(self, device, extent_dtype):
        pair = torch.arange(150, dtype=torch.float32, device=device).reshape(3, 5, 5, 2)[..., ::2].requires_grad_()
        indices = torch.arange(4, -1, -1, device=device) % 5
        extent_val = True if extent_dtype is torch.bool else 4
        other_device = "cuda" if device.type == "cpu" and torch.cuda.is_available() else "cpu"
        for ext_device in {device, torch.device(other_device)}:
            actual = token_pair_to_atom_window_gather(
                pair,
                indices.expand(3, -1),
                num_query_atoms=2,
                num_key_atoms=4,
                num_valid_atoms=torch.tensor(extent_val, device=ext_device, dtype=extent_dtype),
            )
            reference = pair.detach().double().requires_grad_()
            expected = _clamped_reference(reference, indices, 2, 4, int(extent_val))
            torch.testing.assert_close(actual.double(), expected)
            upstream = torch.ones_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, pair, upstream)[0].double(),
                torch.autograd.grad(expected, reference, upstream.double())[0],
            )

    @pytest.mark.parametrize("kind", ["regular", "nested"])
    def test_compiled(self, cuda, kind):
        compiled = torch.compile(_run, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            inputs, values, reference, oracle = _case(kind, torch.float32, cuda, True, variant=variant)
            actual, expected = compiled(*inputs), oracle()
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual.double(), expected, atol=0, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual, values, upstream)[0].double(),
                torch.autograd.grad(expected, reference, upstream.double())[0],
                atol=1e-5,
                rtol=1e-5,
            )
