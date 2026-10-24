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

from oops import moe_combine


def _case(device, dtype, tokens=13, channels=129, top_k=3):
    expert = torch.randn(tokens * top_k, channels * 2, device=device, dtype=dtype)[:, ::2]
    inverse = torch.empty((tokens, 2 * top_k), device=device, dtype=torch.int64)[:, ::2]
    inverse.copy_(torch.randperm(tokens * top_k, device=device).reshape(tokens, top_k))
    weights = torch.randn(tokens, 2 * top_k, device=device)[:, ::2]
    shared = torch.randn(tokens, 2 * channels, device=device)[:, ::2]
    return expert, inverse, weights, shared


def _reference(expert, inverse, weights, shared, scale):
    result = (
        shared.clone()
        if shared is not None
        else expert.new_zeros((inverse.shape[0], expert.shape[1]), dtype=torch.float32)
    )
    for slot in range(inverse.shape[1]):
        rows = inverse[:, slot]
        result = result + (expert.index_select(0, rows).float() * weights[:, slot : slot + 1]) * scale
    return result + (expert.sum() * 0).float() + weights.sum() * 0 if inverse.shape[1] == 0 else result


def _verify(cuda, dtype, shape=(13, 129, 3), *, scale=1.37, use_shared=True, wanted="all", operation=moe_combine):
    expert, inverse, weights, shared = _case(cuda, dtype, *shape)
    values = [expert, weights] + ([shared] if use_shared else [])
    for value, name in zip(values, ("expert", "weights", "shared"), strict=False):
        value.requires_grad_(wanted == "all" or wanted == name)
    references = [value.detach().clone().requires_grad_(value.requires_grad) for value in values]
    shared_arg = values[2] if use_shared else None
    ref_shared = references[2] if use_shared else None

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inference_out = operation(values[0], inverse, values[1], shared=shared_arg, scale=scale)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = operation(values[0], inverse, values[1], shared=shared_arg, scale=scale)
    expected = _reference(references[0], inverse, references[1], ref_shared, scale)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(inference_out, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    upstream = torch.randn(shape[0], shape[1] * 2, device=cuda)[:, ::2]
    inputs = [v for v in values if v.requires_grad]
    ref_inputs = [v for v in references if v.requires_grad]
    for value, reference, source in zip(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, ref_inputs, upstream),
        inputs,
        strict=True,
    ):
        assert value.dtype == source.dtype
        tol = 2e-5 if source is weights else 0
        torch.testing.assert_close(value, reference, rtol=tol, atol=tol)


class TestMoECombine:
    def test_route_slot_order(self, cuda):
        expert = torch.tensor([[2.0**25], [-(2.0**25)], [1.0]], device=cuda)
        inverse = torch.tensor([[0, 2, 1]], device=cuda)
        weights = torch.ones(1, 3, device=cuda)
        assert moe_combine(expert, inverse, weights).item() == 0.0

    @pytest.mark.parametrize(
        ("dtype", "shape", "scale", "use_shared", "wanted"),
        [
            (torch.float32, (13, 129, 3), 1.37, True, "all"),
            (torch.float16, (13, 65, 7), -0.37, False, "all"),
            (torch.bfloat16, (7, 33, 5), 1.25, True, "all"),
            (torch.bfloat16, (3, 17, 64), 0.0, True, "all"),
            (torch.float32, (13, 129, 3), 1.37, True, "expert"),
            (torch.float16, (13, 129, 3), 1.37, True, "weights"),
            (torch.bfloat16, (13, 129, 3), 1.37, True, "shared"),
            (torch.float32, (0, 17, 3), 1.0, True, "all"),
            (torch.float32, (3, 0, 3), 1.0, True, "all"),
            (torch.float32, (3, 17, 0), 1.0, False, "all"),
        ],
    )
    def test_forward_and_backward(self, cuda, dtype, shape, scale, use_shared, wanted):
        torch.manual_seed(31)
        _verify(cuda, dtype, shape, scale=scale, use_shared=use_shared, wanted=wanted)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda, dtype):
        torch.manual_seed(32)
        compiled = torch.compile(moe_combine, fullgraph=True, dynamic=True)
        for tokens in (7, 13):
            _verify(cuda, dtype, (tokens, 65, 3), operation=compiled)

    def test_invalid_inputs(self, cuda):
        expert, inverse, weights, shared = _case(cuda, torch.float32, 3, 5, 2)
        with pytest.raises(ValueError):
            moe_combine(expert[:-1], inverse, weights, shared=shared)
        with pytest.raises(ValueError):
            moe_combine(expert, inverse, weights, shared=shared, scale=float("nan"))
