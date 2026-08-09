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
from dataclasses import dataclass
from math import prod
from typing import Any

import pytest
import torch
from danling.tensors import NestedTensor

from oops import outer_product_mean

from ._reference import outer_product_mean_reference

_TOLERANCE = {
    torch.float32: {"atol": 3e-3, "rtol": 3e-3},
    torch.float16: {"atol": 3e-2, "rtol": 3e-2},
    torch.bfloat16: {"atol": 8e-2, "rtol": 5e-2},
}
_GRAD_ERROR = {torch.float32: 8e-3, torch.float16: 5e-2, torch.bfloat16: 5e-2}


@dataclass(frozen=True)
class Case:
    dtype: torch.dtype = torch.float32
    layout: str = "dense"
    outer_dtype: torch.dtype | None = None
    mask_kind: str = "bool"
    divide_before: bool = True
    biases: bool = True
    clamp: bool = False
    wanted: str | tuple[str, ...] = "all"
    static_prefix: tuple[int, ...] = ()
    broadcast_mask: bool = False


def _inputs(device, case: Case, *, variant: int = 0):
    channels, hidden, output_channels = (
        (0, 4, 6) if case.layout == "zero_channels" else (32, 16, 24) if case.layout == "strided" else (16, 8, 12)
    )
    if case.layout == "nested_empty":
        shapes: tuple[tuple[int, int], ...] | None = ((0, 4), (3, 0))
    elif case.layout == "nested":
        shapes = ((5 + variant, 4 + variant), (7 + variant, 6 + variant), (2 + variant, 3 + variant))
    elif case.layout == "nested_nonly":
        shapes = ((3, 4 + variant), (3, 7 + variant), (3, 3 + variant))
    else:
        shapes = None

    if shapes is not None:
        shape = (
            (sum(n for _, n in shapes), *case.static_prefix, shapes[0][0], channels)
            if case.layout == "nested_nonly"
            else (sum(m * n for m, n in shapes), *case.static_prefix, channels)
        )
    elif case.layout == "deep":
        shape = (1, 513, 9, channels)
    elif case.layout == "dense_empty":
        shape = (1, 0, 4, channels)
    else:
        shape = (2, 7 + 2 * variant, 9 + 2 * variant, channels)

    values = torch.randn(shape, device=device, dtype=case.dtype)
    mask_values = None
    if case.mask_kind != "none":
        mask_shape = (
            (shape[0], *((1,) * len(case.static_prefix)), *((shapes[0][0],) if case.layout == "nested_nonly" else ()))
            if shapes is not None and case.broadcast_mask
            else shape[:-1]
        )
        mask_values = torch.rand(mask_shape, device=device)
        if case.mask_kind == "bool":
            mask_values = mask_values > 0.25
        elif case.mask_kind == "zero":
            mask_values.zero_()
        else:
            mask_values.add_(0.1)

    scale = max(channels, 1) ** 0.5
    weights: dict[str, torch.Tensor | None] = {
        "msa_norm_weight": torch.randn(channels, device=device),
        "msa_norm_bias": torch.randn(channels, device=device),
        "left_weight": torch.randn(hidden, channels, device=device) / scale,
        "right_weight": torch.randn(hidden, channels, device=device) / scale,
        "output_weight": torch.randn(output_channels, hidden * hidden, device=device) / hidden,
        "left_bias": torch.randn(hidden, device=device) if case.biases else None,
        "right_bias": torch.randn(hidden, device=device) if case.biases else None,
        "output_bias": torch.randn(output_channels, device=device) if case.biases else None,
    }
    named = {"msa": values, **{k: v for k, v in weights.items() if v is not None}}
    if mask_values is not None and mask_values.is_floating_point():
        named["mask"] = mask_values
    for name, tensor in named.items():
        tensor.requires_grad_(case.wanted == "all" or name in case.wanted)

    if shapes is not None:
        rank = len(case.static_prefix)
        ragged = (rank + 1,) if case.layout == "nested_nonly" else (rank, rank + 1)
        msa: torch.Tensor | NestedTensor = NestedTensor(
            [torch.empty(*case.static_prefix, m, n, channels) for m, n in shapes], ragged_dims=ragged
        ).packed_like(values)
        mask: torch.Tensor | NestedTensor | None = (
            None
            if mask_values is None
            else NestedTensor(
                [torch.empty(*case.static_prefix, m, n) for m, n in shapes], ragged_dims=ragged
            ).packed_like(mask_values.expand(shape[:-1]) if case.broadcast_mask else mask_values)
        )
    elif case.layout == "strided":
        msa = values.transpose(1, 2)
        mask = None if mask_values is None else mask_values.transpose(1, 2)
    else:
        msa, mask = values, mask_values
    return msa, mask, weights, tuple(t for t in named.values() if t.requires_grad)


def _reference(msa, mask, weights, options, *, high_precision=False):
    if isinstance(msa, NestedTensor):
        masks = (None,) * len(msa) if mask is None else torch.unbind(mask)
        outputs, out_channels = [], weights["output_weight"].shape[0]
        for value, keep in zip(torch.unbind(msa), masks, strict=True):
            keep = value.new_ones(value.shape[:-1]) if keep is None else keep
            prefix, (depth, tokens, channels) = value.shape[:-3], value.shape[-3:]
            result = _reference(
                value.reshape(prod(prefix), depth, tokens, channels),
                keep.reshape(prod(prefix), depth, tokens),
                weights,
                options,
                high_precision=high_precision,
            ).reshape(*prefix, tokens, tokens, out_channels)
            rank = len(prefix)
            outputs.append(
                result.permute(rank, rank + 1, *range(rank), rank + 2).reshape(tokens * tokens, *prefix, out_channels)
            )
        return torch.cat(outputs)
    if mask is None:
        mask = msa.new_ones(msa.shape[:-1])
    if high_precision:
        msa, mask = msa.double(), mask.double()
        weights = {name: None if value is None else value.double() for name, value in weights.items()}
    return outer_product_mean_reference(msa, mask, **weights, **options)


def _values(value):
    return value.values() if isinstance(value, NestedTensor) else value


def _verify(cuda: torch.device, case: Case, *, variant: int = 0, operation=outer_product_mean) -> None:
    options: dict[str, Any] = {
        "outer_dtype": case.outer_dtype,
        "divide_before_projection": case.divide_before,
        "denominator_eps": 1e-3,
        "clamp_denominator": case.clamp,
    }
    msa, mask, weights, operands = _inputs(cuda, case, variant=variant)
    high_precision = case.dtype is torch.float32 and case.outer_dtype is None
    amp = torch.autocast("cuda", dtype=case.dtype) if case.dtype in (torch.float16, torch.bfloat16) else nullcontext()
    with torch.no_grad(), amp:
        inference_out = operation(msa, mask, **weights, **options)
    with amp:
        output = operation(msa, mask, **weights, **options)
        expected = _reference(msa, mask, weights, options, high_precision=high_precision)
    if isinstance(msa, NestedTensor):
        assert isinstance(output, NestedTensor)
        assert [tuple(x.shape) for x in torch.unbind(output)] == [
            (*x.shape[:-3], x.shape[-2], x.shape[-2], weights["output_weight"].shape[0]) for x in torch.unbind(msa)
        ]
    effective_dtype = max((case.dtype, case.outer_dtype or case.dtype), key=lambda value: torch.finfo(value).eps)
    actual = _values(output)
    torch.testing.assert_close(_values(inference_out).to(expected.dtype), expected, **_TOLERANCE[effective_dtype])
    torch.testing.assert_close(actual.to(expected.dtype), expected, **_TOLERANCE[effective_dtype])

    upstream = torch.randn_like(actual)
    expected_gradients = torch.autograd.grad(expected, operands, upstream)
    actual_gradients = torch.autograd.grad(actual, operands, upstream)
    for actual_gradient, expected_gradient, operand in zip(actual_gradients, expected_gradients, operands, strict=True):
        assert actual_gradient.shape == operand.shape and actual_gradient.dtype == operand.dtype
        relative_error = (
            actual_gradient.double() - expected_gradient.double()
        ).norm() / expected_gradient.double().norm().clamp_min(1.0)
        torch.testing.assert_close(
            relative_error, torch.zeros_like(relative_error), atol=_GRAD_ERROR[effective_dtype], rtol=0
        )


class TestOuterProductMean:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(Case(torch.float32, mask_kind="float"), id="dense-fp32"),
            pytest.param(Case(torch.float32, "deep", mask_kind="none"), id="deep-msa"),
            pytest.param(Case(torch.float16, outer_dtype=torch.float32, biases=False), id="dense-fp16-no-bias"),
            pytest.param(
                Case(torch.bfloat16, outer_dtype=torch.float32, mask_kind="float", divide_before=False),
                id="dense-bf16-post-divide",
            ),
            pytest.param(Case(torch.float32, outer_dtype=torch.bfloat16), id="dense-bf16-outer"),
            pytest.param(Case(torch.float32, "strided", mask_kind="float"), id="strided-fp32"),
            pytest.param(Case(torch.float16, "strided", mask_kind="none"), id="strided-fp16-unmasked"),
            pytest.param(Case(torch.bfloat16, "strided", mask_kind="zero", clamp=True), id="strided-bf16-zero-clamped"),
            pytest.param(Case(torch.float32, "nested", mask_kind="float", static_prefix=(2,)), id="nested-prefix-fp32"),
            pytest.param(
                Case(torch.float16, "nested", mask_kind="zero", divide_before=False, clamp=True),
                id="nested-fp16-zero-clamped",
            ),
            pytest.param(
                Case(
                    torch.bfloat16,
                    "nested",
                    mask_kind="float",
                    divide_before=False,
                    static_prefix=(2,),
                    broadcast_mask=True,
                ),
                id="nested-bf16-broadcast-mask",
            ),
            pytest.param(
                Case(torch.float32, "nested_nonly", mask_kind="float", static_prefix=(2,), broadcast_mask=True),
                id="nested-fixed-depth",
            ),
            pytest.param(Case(torch.float32, "dense_empty", mask_kind="float"), id="dense-empty"),
            pytest.param(Case(torch.bfloat16, "nested_empty", mask_kind="float"), id="nested-empty"),
            pytest.param(Case(torch.float32, "zero_channels", mask_kind="float"), id="zero-channels"),
            pytest.param(Case(torch.float32, mask_kind="float", wanted=("msa", "output_weight")), id="partial-grad"),
        ],
    )
    def test_forward_and_backward(self, cuda: torch.device, case: Case) -> None:
        torch.manual_seed(903)
        _verify(cuda, case)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda: torch.device, dtype: torch.dtype) -> None:
        torch.manual_seed(917)
        compiled = torch.compile(outer_product_mean, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            _verify(cuda, Case(dtype=dtype, mask_kind="float"), variant=variant, operation=compiled)
