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

from typing import Literal

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.nn import functional as F

from oops import norm_projection

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float32: {"atol": 2e-3, "rtol": 2e-3},
    torch.float16: {"atol": 4e-3, "rtol": 4e-3},
    torch.bfloat16: {"atol": 4e-2, "rtol": 4e-2},
}
_Layout = Literal["head_last", "head_major"]


def _reference(
    pair: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    projection: Tensor,
    *,
    output_layout: _Layout,
) -> Tensor:
    proj_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else pair.dtype
    hidden = pair.float()
    centered = hidden - hidden.mean(dim=-1, keepdim=True)
    normalized = weight.float() * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5) * centered
    if bias is not None:
        normalized = normalized + bias.float()
    with torch.autocast("cuda", enabled=False):
        output = F.linear(normalized.to(proj_dtype), projection.to(proj_dtype))
    return output.movedim(-1, -3).contiguous() if output_layout == "head_major" else output


def _dense_case(
    device: torch.device,
    dtype: torch.dtype,
    *,
    rows: int = 9,
    cols: int = 7,
    channels: int = 48,
    heads: int = 4,
    with_bias: bool = True,
    master_weights: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
    torch.manual_seed(411)
    param_dtype = torch.float32 if master_weights else dtype
    pair = torch.randn((2, rows, cols, channels), device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn((channels,), device=device, dtype=param_dtype, requires_grad=True)
    bias = torch.randn((channels,), device=device, dtype=param_dtype, requires_grad=True) if with_bias else None
    projection = (torch.randn((heads, channels), device=device, dtype=param_dtype) / (channels**0.5)).requires_grad_()
    return pair, weight, bias, projection


def _assert_gradients(
    actual: Tensor,
    expected: Tensor,
    leaves: tuple[Tensor, ...],
    upstream: Tensor,
    dtype: torch.dtype,
    *,
    got_grads: tuple[Tensor, ...] | None = None,
) -> None:
    atol = _TOLERANCE[dtype]["atol"]
    actual_grads = torch.autograd.grad(actual, leaves, upstream) if got_grads is None else got_grads
    for got, want, leaf in zip(actual_grads, torch.autograd.grad(expected, leaves, upstream), leaves, strict=True):
        assert got.shape == leaf.shape and got.dtype == leaf.dtype
        scale = want.float().abs().max().clamp_min(1.0).item() if want.numel() else 1.0
        torch.testing.assert_close(got.float(), want.float(), atol=atol * scale, rtol=0)


class TestNormProjection:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("output_layout", "with_bias", "rows", "channels", "heads", "variant"),
        [
            ("head_last", True, 9, 48, 4, "standard"),
            ("head_major", False, 9, 63, 13, "standard"),
            ("head_major", True, 2, 544, 8, "standard"),
            ("head_major", True, 48, 544, 8, "standard"),
            ("head_last", True, 9, 48, 4, "autocast"),
            ("head_major", True, 9, 48, 4, "autocast"),
            ("head_last", True, 6, 64, 4, "negative"),
        ],
        ids=[
            "head-last",
            "head-major-unbiased",
            "wide-single-split",
            "wide-multi-split",
            "autocast-head-last",
            "autocast-head-major",
            "negative-strided",
        ],
    )
    def test_dense(
        self,
        cuda: torch.device,
        logical_negative_view,
        dtype: torch.dtype,
        output_layout: _Layout,
        with_bias: bool,
        rows: int,
        channels: int,
        heads: int,
        variant: str,
    ) -> None:
        negative = variant == "negative"
        autocast = variant == "autocast" and dtype != torch.float32
        pair, weight, bias, projection = _dense_case(
            cuda,
            dtype,
            rows=rows,
            cols=8 if negative else 7,
            channels=channels,
            heads=heads,
            with_bias=with_bias,
            master_weights=autocast,
        )
        if negative:
            assert bias is not None
            pair = logical_negative_view(pair.detach()).transpose(1, 2)[:, ::2, :, :].requires_grad_(True)
            weight = logical_negative_view(weight.detach()).requires_grad_(True)
            bias = bias.detach()[::1].requires_grad_(True)
            projection = logical_negative_view(projection.detach()).requires_grad_(True)
        leaves = (pair, weight, projection) if bias is None else (pair, weight, bias, projection)

        amp_dtype = dtype if autocast else torch.float16
        with torch.autocast("cuda", dtype=amp_dtype, enabled=autocast):
            expected = _reference(pair, weight, bias, projection, output_layout=output_layout)
        upstream = (
            logical_negative_view(
                torch.randn(expected.shape[0], expected.shape[2], expected.shape[1], heads, device=cuda, dtype=dtype)
            ).transpose(1, 2)
            if negative
            else torch.randn_like(expected)
        )
        prev = torch.are_deterministic_algorithms_enabled()
        if negative:
            torch.use_deterministic_algorithms(True)
        try:
            with torch.autocast("cuda", dtype=amp_dtype, enabled=autocast):
                actual = norm_projection(
                    pair,
                    pair_norm_weight=weight,
                    pair_norm_bias=bias,
                    projection_weight=projection,
                    output_layout=output_layout,
                )
            assert isinstance(actual, Tensor)
            got_grads = torch.autograd.grad(actual, leaves, upstream)
        finally:
            if negative:
                torch.use_deterministic_algorithms(prev)
        assert actual.dtype == dtype
        if output_layout == "head_major":
            assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, **_TOLERANCE[dtype])
        _assert_gradients(actual, expected, leaves, upstream, dtype, got_grads=got_grads)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("output_layout", ("head_last", "head_major"))
    @pytest.mark.parametrize("ragged", (True, False), ids=("ragged", "rectangular"))
    def test_nested(self, cuda: torch.device, dtype: torch.dtype, output_layout: _Layout, ragged: bool) -> None:
        torch.manual_seed(412)
        channels, heads = 48, 4
        shapes = ((3, 5), (0, 4), (4, 7)) if ragged else ((4, 5), (4, 5), (4, 5))
        template = NestedTensor([torch.empty(q, k, channels) for q, k in shapes], ragged_dims=(0, 1) if ragged else ())
        raw = torch.randn(template.values().shape, device=cuda, dtype=dtype, requires_grad=True)
        pair = template.packed_like(raw)
        weight = torch.randn((channels,), device=cuda, dtype=dtype, requires_grad=True)
        bias = torch.randn((channels,), device=cuda, dtype=dtype, requires_grad=True)
        projection = (torch.randn((heads, channels), device=cuda, dtype=dtype) / (channels**0.5)).requires_grad_()

        actual = norm_projection(
            pair,
            pair_norm_weight=weight,
            pair_norm_bias=bias,
            projection_weight=projection,
            output_layout=output_layout,
        )
        assert isinstance(actual, NestedTensor)
        assert actual.ragged_dims == pair.ragged_dims and actual.batch_first == pair.batch_first

        expected_parts = tuple(
            _reference(p_i, weight, bias, projection, output_layout=output_layout) for p_i in torch.unbind(pair)
        )
        torch.testing.assert_close(torch.unbind(actual), expected_parts, **_TOLERANCE[dtype])

        reordered = tuple(part.movedim(0, -1) if output_layout == "head_major" else part for part in expected_parts)
        expected_values = (
            torch.cat(tuple(part.reshape(-1, heads) for part in reordered)) if ragged else torch.stack(reordered)
        )
        actual_values = actual.values()
        _assert_gradients(
            actual_values, expected_values, (raw, weight, bias, projection), torch.randn_like(actual_values), dtype
        )

    def test_compile(self, cuda: torch.device) -> None:
        dtype = torch.bfloat16
        compiled = torch.compile(norm_projection, fullgraph=True, dynamic=True)
        for rows, cols in ((7, 9), (13, 17)):
            pair, weight, bias, projection = _dense_case(cuda, dtype, rows=rows, cols=cols)
            assert bias is not None
            actual = compiled(
                pair,
                pair_norm_weight=weight,
                pair_norm_bias=bias,
                projection_weight=projection,
                output_layout="head_major",
            )
            assert isinstance(actual, Tensor)
            expected = _reference(pair, weight, bias, projection, output_layout="head_major")
            torch.testing.assert_close(actual, expected, **_TOLERANCE[dtype])
            _assert_gradients(actual, expected, (pair, weight, bias, projection), torch.randn_like(actual), dtype)
