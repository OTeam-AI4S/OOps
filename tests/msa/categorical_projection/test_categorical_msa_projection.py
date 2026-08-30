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

from contextlib import ExitStack

import pytest
import torch
from danling.tensors import NestedTensor
from torch.nn import functional as F

from oops import categorical_msa_projection, float32_dot_precision

_TOLERANCE = {torch.float32: (2e-5, 2e-5), torch.float16: (2e-3, 2e-3), torch.bfloat16: (2e-2, 2e-2)}


def _case(device, dtype, layout, *, token_dtype=torch.int64, wanted=("continuous", "weight"), variant=0, master=False):
    channels, vocabulary = 17, 23
    shapes = ((2, 3), (4, 5), (0, 2)) if not variant else ((3, 4), (5, 7), (2, 0))
    if layout == "empty":
        shapes = ((0, 3), (2, 0))
    packed = layout in ("nested", "empty", "batch_second", "permuted_features")
    shape = (sum(m * n for m, n in shapes),) if packed else (2, 5 + variant, 7)
    if layout == "repeated":
        shape = (2, 97, 7)
        tokens = torch.zeros(shape, device=device, dtype=token_dtype)
    else:
        tokens = torch.randint(vocabulary, shape, device=device, dtype=token_dtype)
    if layout == "out_of_range":
        tokens[0, 0, 0], tokens[0, 0, 1] = -1, vocabulary
    param_dtype = torch.float32 if master else dtype
    values = torch.randn((*shape, 2), device=device, dtype=param_dtype, requires_grad="continuous" in wanted)
    weight = (torch.randn(channels, vocabulary + 2, device=device, dtype=param_dtype) * 0.1).requires_grad_(
        "weight" in wanted
    )
    if layout == "strided":
        tokens = tokens.repeat_interleave(2, dim=-1)[..., ::2]
        values = values.detach().repeat_interleave(2, dim=-1)[..., ::2].requires_grad_("continuous" in wanted)
        weight = weight.detach().mT.contiguous().mT.requires_grad_("weight" in wanted)
    continuous = values
    if packed:
        batch_first = layout != "batch_second"
        feature_ragged = (1, 0) if layout == "permuted_features" else (0, 1)
        tokens = NestedTensor(
            [torch.empty(m, n, dtype=token_dtype) for m, n in shapes], ragged_dims=(0, 1), batch_first=batch_first
        ).packed_like(tokens)
        continuous = NestedTensor(
            [torch.empty(m, n, 2) for m, n in shapes], ragged_dims=feature_ragged, batch_first=batch_first
        ).packed_like(values)
    return tokens, continuous, weight, tuple(t for t in (values, weight) if t.requires_grad)


def _values(value):
    return value.values() if isinstance(value, NestedTensor) else value


def _reference(tokens, continuous, weight, *, target_dtype):
    if isinstance(tokens, NestedTensor):
        batch_dim = 0 if tokens.batch_first else 1
        parts = [
            _reference(t, x, weight, target_dtype=target_dtype)
            for t, x in zip(tokens.unbind(batch_dim), continuous.unbind(batch_dim), strict=True)
        ]
        return NestedTensor(parts, ragged_dims=tokens.ragged_dims, batch_first=tokens.batch_first).values()
    vocab = weight.shape[-1] - 2
    ids = tokens.long()
    valid = (ids >= 0) & (ids < vocab)
    safe_one_hot = F.one_hot(ids.clamp(0, max(vocab - 1, 0)), vocab).to(target_dtype) * valid.unsqueeze(-1)
    return F.linear(torch.cat((safe_one_hot, continuous.to(target_dtype)), dim=-1), weight.to(target_dtype))


def _verify(
    cuda,
    dtype,
    layout,
    *,
    token_dtype=torch.int64,
    wanted=("continuous", "weight"),
    master=False,
    precision=None,
    variant=0,
    op=categorical_msa_projection,
):
    tokens, continuous, weight, operands = _case(
        cuda, dtype, layout, token_dtype=token_dtype, wanted=wanted, variant=variant, master=master
    )
    expected = _reference(tokens, continuous, weight, target_dtype=dtype)
    with ExitStack() as stack:
        if master:
            stack.enter_context(torch.autocast("cuda", dtype=dtype))
        if precision is not None:
            stack.enter_context(float32_dot_precision(precision))
        with torch.no_grad():
            inference_out = op(tokens, continuous, weight)
        output = op(tokens, continuous, weight)
        actual = _values(output)
        upstream = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, operands, upstream)
    if isinstance(tokens, NestedTensor):
        assert isinstance(output, NestedTensor) and output.batch_first == tokens.batch_first
    atol, rtol = _TOLERANCE[dtype]
    torch.testing.assert_close(_values(inference_out), expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    expected_gradients = torch.autograd.grad(expected, operands, upstream)
    grad_tol = 5e-2 if master else (1e-2 if precision == "tf32" else (2e-5 if dtype is torch.float32 else 3e-2))
    for gradient, reference, operand in zip(gradients, expected_gradients, operands, strict=True):
        assert gradient.shape == operand.shape and gradient.dtype is operand.dtype
        relative = (gradient.float() - reference.float()).norm() / reference.float().norm().clamp_min(1.0)
        torch.testing.assert_close(relative, torch.zeros_like(relative), atol=grad_tol, rtol=0)


class TestCategoricalMSAProjection:
    @pytest.mark.parametrize(
        ("layout", "dtype", "token_dtype", "master", "wanted", "precision"),
        [
            ("dense", torch.float32, torch.int64, False, ("continuous", "weight"), None),
            ("dense", torch.float32, torch.int64, False, ("continuous", "weight"), "ieee"),
            ("repeated", torch.bfloat16, torch.int64, True, ("weight",), None),
            ("dense", torch.float32, torch.int64, False, ("continuous", "weight"), "tf32"),
            ("dense", torch.float16, torch.int32, False, ("continuous", "weight"), None),
            ("dense", torch.bfloat16, torch.int64, False, ("continuous", "weight"), None),
            ("dense", torch.bfloat16, torch.int64, True, ("continuous", "weight"), None),
            ("strided", torch.float16, torch.int64, False, ("continuous", "weight"), None),
            ("out_of_range", torch.float32, torch.int64, False, ("continuous", "weight"), None),
            ("nested", torch.float32, torch.int64, False, ("continuous", "weight"), None),
            ("nested", torch.float16, torch.int32, True, ("continuous", "weight"), None),
            ("batch_second", torch.bfloat16, torch.int64, False, ("continuous", "weight"), None),
            ("permuted_features", torch.float32, torch.int64, False, ("continuous", "weight"), None),
            ("empty", torch.float32, torch.int64, False, ("continuous", "weight"), None),
            ("nested", torch.bfloat16, torch.int64, False, ("continuous",), None),
            ("dense", torch.float32, torch.int64, False, ("weight",), None),
        ],
    )
    def test_forward_and_backward(self, cuda, layout, dtype, token_dtype, master, wanted, precision):
        torch.manual_seed(71)
        _verify(cuda, dtype, layout, token_dtype=token_dtype, wanted=wanted, master=master, precision=precision)

    def test_higher_order(self, cuda):
        torch.manual_seed(73)
        tokens, continuous, weight, operands = _case(cuda, torch.float32, "dense")
        actual = categorical_msa_projection(tokens, continuous, weight)
        expected = _reference(tokens, continuous, weight, target_dtype=torch.float32)
        upstream = torch.randn_like(actual, requires_grad=True)
        first = torch.autograd.grad(actual, operands, upstream, create_graph=True)
        ref_first = torch.autograd.grad(expected, operands, upstream, create_graph=True)
        second = torch.autograd.grad(torch.stack([g.square().sum() for g in first]).sum(), (*operands, upstream))
        ref_second = torch.autograd.grad(
            torch.stack([g.square().sum() for g in ref_first]).sum(), (*operands, upstream)
        )
        torch.testing.assert_close(first + second, ref_first + ref_second, atol=2e-4, rtol=2e-4)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda, dtype):
        torch.manual_seed(72)
        compiled = torch.compile(categorical_msa_projection, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            _verify(cuda, dtype, "dense", variant=variant, op=compiled)
