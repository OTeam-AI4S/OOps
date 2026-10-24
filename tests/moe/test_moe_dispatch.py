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

from contextlib import nullcontext

import pytest
import torch

from oops import moe_dispatch


def _case(device, dtype, tokens=13, channels=129, top_k=3, *, index_dtype=torch.int32, num_experts=6):
    input = torch.randn(tokens, channels * 2, device=device, dtype=dtype)[:, ::2]
    indices = torch.empty((tokens, 2 * top_k), device=device, dtype=index_dtype)[:, ::2]
    if num_experts > 0:
        indices.copy_(torch.arange(tokens * top_k, device=device).reshape(tokens, top_k) % num_experts)
    return input, indices


def _verify(
    cuda,
    dtype,
    work_dtype=None,
    shape=(13, 129, 3),
    *,
    index_dtype=torch.int32,
    num_experts=6,
    autocast=False,
    operation=moe_dispatch,
):
    input, indices = _case(cuda, dtype, *shape, index_dtype=index_dtype, num_experts=num_experts)
    input.requires_grad_()
    target_dtype = work_dtype or dtype
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else nullcontext()

    with torch.no_grad(), amp:
        infer_packed, infer_offsets, infer_inverse = operation(input, indices, num_experts, output_dtype=work_dtype)
    with amp:
        packed, offsets, inverse = operation(input, indices, num_experts, output_dtype=work_dtype)

    order = indices.flatten().argsort(stable=True)
    rows = order // shape[2] if shape[2] else order
    expected = input.index_select(0, rows).to(target_dtype)
    counts = torch.bincount(indices.flatten().long(), minlength=num_experts)
    expected_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    expected_inverse = order.argsort().reshape(indices.shape)

    for got, want in (
        (infer_packed, expected),
        (packed, expected),
        (infer_offsets, expected_offsets),
        (offsets, expected_offsets),
        (infer_inverse, expected_inverse),
        (inverse, expected_inverse),
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    upstream = torch.randn(packed.shape[0], 2 * packed.shape[1], device=cuda, dtype=target_dtype)[:, ::2]
    actual_grad = torch.autograd.grad(packed, input, upstream)[0]
    expected_fp32 = torch.zeros(input.shape, device=cuda, dtype=torch.float32)
    for slot in range(shape[2]):
        expected_fp32 = expected_fp32 + upstream.index_select(0, expected_inverse[:, slot]).float()
    tol = 1e-5 if dtype is torch.float32 else (2e-3 if dtype is torch.float16 else 2e-2)
    torch.testing.assert_close(actual_grad, expected_fp32.to(dtype), rtol=tol, atol=tol)


class TestMoEDispatch:
    @pytest.mark.parametrize("magnitude, expected", [(256.0, 1.0), (2.0**25, 0.0)])
    def test_route_gradient_accumulation(self, cuda, magnitude, expected):
        input = torch.ones(1, 1, device=cuda, dtype=torch.bfloat16, requires_grad=True)
        indices = torch.tensor([[0, 2, 1]], device=cuda)
        packed, _, _ = moe_dispatch(input, indices, 3)
        upstream = packed.new_tensor([[magnitude], [-magnitude], [1.0]])
        (gradient,) = torch.autograd.grad(packed, input, upstream)
        assert gradient.item() == expected

    @pytest.mark.parametrize(
        ("dtype", "work_dtype", "shape", "index_dtype", "num_experts", "autocast"),
        [
            (torch.float32, None, (13, 129, 3), torch.int32, 6, False),
            (torch.float16, torch.float32, (13, 65, 5), torch.int64, 6, False),
            (torch.bfloat16, None, (13, 129, 7), torch.int32, 257, False),
            (torch.bfloat16, None, (263, 65, 3), torch.int32, 1031, False),
            (torch.float32, torch.bfloat16, (13, 129, 7), torch.int64, 6, False),
            (torch.float16, torch.bfloat16, (11, 33, 3), torch.int32, 6, False),
            (torch.bfloat16, torch.float16, (11, 33, 3), torch.int64, 6, False),
            (torch.float32, None, (13, 65, 3), torch.int32, 6, True),
            (torch.float32, None, (0, 17, 3), torch.int32, 6, False),
            (torch.float32, None, (3, 0, 3), torch.int32, 6, False),
            (torch.float32, None, (3, 17, 0), torch.int64, 0, False),
        ],
    )
    def test_forward_and_backward(self, cuda, dtype, work_dtype, shape, index_dtype, num_experts, autocast):
        torch.manual_seed(41)
        _verify(cuda, dtype, work_dtype, shape, index_dtype=index_dtype, num_experts=num_experts, autocast=autocast)

    def test_empty_large_experts(self, cuda):
        if torch.cuda.mem_get_info(cuda)[0] < 20 * (1 << 30):
            pytest.skip("requires 20 GiB free CUDA memory")
        input = torch.empty((0, 4), device=cuda, requires_grad=True)
        indices = torch.empty((0, 2), device=cuda, dtype=torch.int64)
        packed, offsets, inverse = moe_dispatch(input, indices, 1 << 31)
        assert packed.shape == (0, 4) and offsets.shape == ((1 << 31) + 1,) and inverse.shape == (0, 2)
        assert int(offsets[0]) == 0 and int(offsets[-1]) == 0

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda, dtype):
        torch.manual_seed(42)
        compiled = torch.compile(moe_dispatch, fullgraph=True, dynamic=True)
        for tokens in (7, 13):
            _verify(cuda, dtype, shape=(tokens, 65, 3), operation=compiled)

    def test_invalid_inputs(self, cuda):
        input, indices = _case(cuda, torch.float32, 3, 5, 2)
        with pytest.raises(ValueError):
            moe_dispatch(input, indices[:2], 6)
        with pytest.raises(ValueError):
            moe_dispatch(input, indices.float(), 6)
