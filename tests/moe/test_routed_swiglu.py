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
from torch.nn import functional as F

from oops import routed_swiglu

_SCALE = -0.73
_HALF_RELATIVE_TOLERANCE = 0.02
_FP8_RELATIVE_TOLERANCE = 0.14


def _case(device, tokens, top_k, dtype, *, master=False, use_shared=True):
    experts, channels, hidden = 5, 65, 49
    parameter_dtype = torch.float32 if master else dtype
    input = (torch.randn(tokens, channels * 2, device=device, dtype=parameter_dtype) * 0.2)[:, ::2]
    gate = torch.randn(experts, channels, hidden, device=device, dtype=parameter_dtype).mT / channels**0.5
    up = torch.randn(experts, hidden, channels, device=device, dtype=dtype) / channels**0.5
    down = torch.randn(experts, channels, hidden, device=device, dtype=parameter_dtype) / hidden**0.5
    ids = torch.randint(0, experts - 1, (tokens, top_k * 2), device=device, dtype=torch.int32)[:, ::2]
    weights = (torch.randn(tokens, top_k * 2, device=device) * 0.2)[:, ::2]
    shared = (torch.randn(tokens, channels * 2, device=device) * 0.2)[:, ::2] if use_shared else None
    return (input, weights, gate, up, down, shared), ids


def _reference(input, weights, gate, up, down, shared, ids):
    expert = ids.long()
    gate_values = torch.einsum("tc,tkhc->tkh", input.float(), gate.float()[expert])
    up_values = torch.einsum("tc,tkhc->tkh", input.float(), up.float()[expert])
    activation = F.silu(gate_values) * up_values
    updates = torch.einsum("tkh,tkch->tkc", activation, down.float()[expert])
    terms = (updates * weights[..., None]) * _SCALE
    base = torch.zeros(input.shape, device=input.device, dtype=torch.float32) if shared is None else shared
    output = base + terms[:, :0].sum(1)
    for slot in range(ids.shape[1]):
        output = output + terms[:, slot]
    return output


def _call(input, weights, gate, up, down, shared, ids, precision, *, op=routed_swiglu):
    return op(
        input,
        ids,
        weights,
        gate_weight=gate,
        up_weight=up,
        down_weight=down,
        shared=shared,
        scale=_SCALE,
        precision=precision,
    )


def _verify(
    cuda,
    precision,
    dtype,
    *,
    tokens=29,
    top_k=5,
    master=False,
    use_shared=True,
    demand=(0, 1, 2, 3, 4, 5),
    op=routed_swiglu,
):
    if precision == "fp8" and torch.cuda.get_device_capability(cuda) != (9, 0):
        pytest.skip("Hopper FP8 is required")
    inputs, ids = _case(cuda, tokens, top_k, dtype, master=master, use_shared=use_shared)
    active_indices = tuple(i for i in demand if inputs[i] is not None)
    inputs = tuple(None if v is None else v.detach().requires_grad_(i in active_indices) for i, v in enumerate(inputs))
    refs = tuple(None if v is None else v.detach().clone().requires_grad_(v.requires_grad) for v in inputs)

    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=master):
        infer_out = _call(*inputs, ids, precision, op=op)
    with torch.autocast("cuda", dtype=dtype, enabled=master):
        actual = _call(*inputs, ids, precision, op=op)
    expected = _reference(*refs, ids)
    assert actual.dtype == torch.float32

    cotangent = torch.randn(tokens, actual.shape[1] * 2, device=cuda)[:, ::2]
    gradients = torch.autograd.grad(actual, tuple(inputs[i] for i in active_indices), cotangent)
    reference_gradients = torch.autograd.grad(expected, tuple(refs[i] for i in active_indices), cotangent)
    for index, grad in zip(active_indices, gradients, strict=True):
        assert grad.dtype == inputs[index].dtype
        if index == 5:
            torch.testing.assert_close(grad, cotangent, rtol=0, atol=0)
        if index in (2, 3, 4):
            torch.testing.assert_close(grad[-1], torch.zeros_like(grad[-1]), rtol=0, atol=0)

    for observed, reference in zip(
        (infer_out, actual, *gradients), (expected, expected, *reference_gradients), strict=True
    ):
        if (precision == "native" and dtype is torch.float32) or tokens * top_k == 0:
            torch.testing.assert_close(observed, reference, rtol=3e-5, atol=2e-6)
        else:
            ref_f = reference.float()
            difference = (observed.float() - ref_f).norm()
            rel_tol = _HALF_RELATIVE_TOLERANCE if precision == "native" else _FP8_RELATIVE_TOLERANCE
            torch.testing.assert_close(
                difference, difference.new_zeros(()), rtol=0, atol=rel_tol * float(ref_f.detach().norm())
            )


@pytest.mark.usefixtures("compiler_cache")
class TestRoutedSwiGLU:
    def test_route_slot_order(self, cuda):
        input = torch.ones(1, 1, device=cuda)
        ids = torch.tensor([[0, 1, 0]], device=cuda)
        weights = torch.tensor([[2.0**25, 1.0, -(2.0**25)]], device=cuda)
        expert = torch.ones(2, 1, 1, device=cuda)
        output = routed_swiglu(
            input, ids, weights, gate_weight=expert * 32, up_weight=expert, down_weight=expert / 32, shared=input
        )
        assert output.item() == 0.0

    @pytest.mark.parametrize(
        ("precision", "dtype", "master", "use_shared", "tokens", "top_k", "demand"),
        [
            ("native", torch.float32, False, True, 29, 5, (0, 1, 2, 3, 4, 5)),
            ("native", torch.float16, False, False, 29, 5, (0, 1, 2, 3, 4, 5)),
            ("native", torch.bfloat16, True, True, 29, 5, (0, 1, 2, 3, 4, 5)),
            ("native", torch.bfloat16, False, True, 29, 5, (0, 1, 2, 3)),
            ("native", torch.float32, False, True, 0, 5, (0, 1, 2, 3, 4, 5)),
            ("native", torch.float32, False, True, 17, 0, (0, 1, 2, 3, 4, 5)),
            ("fp8", torch.bfloat16, True, True, 29, 5, (0, 1, 2, 3, 4, 5)),
            ("fp8", torch.float16, False, False, 29, 5, (0, 1, 2, 3, 4, 5)),
            ("fp8", torch.bfloat16, False, True, 31, 7, (1, 4)),
            ("fp8", torch.bfloat16, False, True, 0, 5, (0, 1, 2, 3, 4, 5)),
            ("fp8", torch.float16, False, True, 17, 0, (0, 1, 2, 3, 4, 5)),
        ],
    )
    def test_forward_and_backward(self, cuda, precision, dtype, master, use_shared, tokens, top_k, demand):
        torch.manual_seed(35)
        _verify(cuda, precision, dtype, tokens=tokens, top_k=top_k, master=master, use_shared=use_shared, demand=demand)

    @pytest.mark.parametrize(
        ("precision", "dtype"),
        [
            ("native", torch.float16),
            ("native", torch.bfloat16),
            ("native", torch.float32),
            ("fp8", torch.float16),
            ("fp8", torch.bfloat16),
        ],
    )
    def test_compile(self, cuda, precision, dtype):
        torch.manual_seed(81)
        compiled = torch.compile(routed_swiglu, fullgraph=True, dynamic=True)
        for tokens in (11, 23):
            _verify(cuda, precision, dtype, tokens=tokens, op=compiled)

    def test_invalid_inputs(self, cuda):
        (input, weights, gate, up, down, shared), ids = _case(cuda, 3, 2, torch.float32)
        options = {"gate_weight": gate, "up_weight": up, "down_weight": down, "shared": shared}
        with pytest.raises(ValueError):
            routed_swiglu(input, ids.float(), weights, **options)
        with pytest.raises(ValueError):
            routed_swiglu(input, ids, weights, **options, scale=float("nan"))
