# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from contextlib import nullcontext
from math import prod

import pytest
import torch
from danling.tensors import NestedTensor

from oops import pair_weighted_average

from ._reference import pair_weighted_average_reference, pair_weighted_average_training_reference

_TOLERANCE = {
    torch.float32: {"atol": 3e-3, "rtol": 3e-3},
    torch.float16: {"atol": 3e-2, "rtol": 3e-2},
    torch.bfloat16: {"atol": 5e-2, "rtol": 5e-2},
}


def _case(device, dtype, layout, mask_kind, *, wanted="all", variant=0, master=False, fp32_affine=False):
    channels, pair_channels, width, heads = 16, 12, 32, 4
    if layout == "dense-strided":
        channels, pair_channels, width, heads = 73, 29, 77, 7
    shapes = ((2, 3), (0, 5), (4, 7), (2, 0)) if not variant else ((3, 5), (2, 0), (1, 9), (0, 3))
    if layout == "nested-empty":
        shapes = ((0, 3), (2, 0))
    elif layout == "nested-static-depth":
        channels, pair_channels, width, heads = 128, 512, 128, 8
        shapes = ((67, 3), (67, 5), (67, 0)) if not variant else ((2, 7), (2, 0))
    elif layout == "nested-static-tokens":
        shapes = ((3, 5), (0, 5), (7, 5))
    nested = layout.startswith("nested")

    if nested:
        prefix = (2,) if layout in ("nested-prefix", "nested-static-tokens") else ()
        if layout == "nested-static-depth":
            msa_shape = (sum(n for _, n in shapes), shapes[0][0], channels)
        elif layout == "nested-static-tokens":
            msa_shape = (sum(m for m, _ in shapes), *prefix, shapes[0][1], channels)
        else:
            msa_shape = (sum(m * n for m, n in shapes), *prefix, channels)
        pair_shape = (sum(n * n for _, n in shapes), *prefix, pair_channels)
    else:
        seqs, tokens = (0, 5) if layout == "empty" else (3 + variant, 9 + 2 * variant)
        msa_shape, pair_shape = (2, seqs, tokens, channels), (2, tokens, tokens, pair_channels)
        if layout == "deep":
            msa_shape = (2, 257, tokens, channels)
        elif layout == "dense-prefix-shared":
            msa_shape, pair_shape = (2, 3, seqs, tokens, channels), (2, 1, tokens, tokens, pair_channels)

    param_dtype = torch.float32 if master else dtype
    affine_dtype = torch.float32 if (master or fp32_affine) else dtype
    msa_values = torch.randn(msa_shape, device=device, dtype=param_dtype)
    pair_values = torch.randn(pair_shape, device=device, dtype=param_dtype)
    if layout == "dense-prefix-shared":
        pair_values = pair_values.transpose(-2, -3)

    mask_parameters = {}
    if isinstance(mask_kind, tuple):
        mask_kind, mask_parameters = mask_kind
    mask_values = None
    if mask_kind == "key-mask":
        mask_values = torch.arange(pair_shape[-2], device=device) % 2 == 0
    elif mask_kind != "none":
        mask_values = torch.rand(pair_shape[:-1], device=device) > 0.25
        if mask_kind == "all-false":
            mask_values.zero_()
        elif not nested and msa_shape[-2] > 0:
            mask_values[..., 0, :].zero_()
        if mask_kind == "float":
            mask_values = mask_values.to(param_dtype) * -0.5

    weights = {
        "msa_norm_weight": torch.randn(channels, device=device, dtype=affine_dtype),
        "msa_norm_bias": torch.randn(channels, device=device, dtype=affine_dtype),
        "pair_norm_weight": torch.randn(pair_channels, device=device, dtype=affine_dtype),
        "pair_norm_bias": torch.randn(pair_channels, device=device, dtype=affine_dtype),
        "value_weight": torch.randn(width, channels, device=device, dtype=param_dtype) / channels**0.5,
        "gate_weight": torch.randn(width, channels, device=device, dtype=param_dtype) / channels**0.5,
        "pair_logits_weight": torch.randn(heads, pair_channels, device=device, dtype=param_dtype) / pair_channels**0.5,
        "output_weight": torch.randn(channels, width, device=device, dtype=param_dtype) / width**0.5,
        "num_heads": heads,
        **mask_parameters,
    }
    if layout in ("dense-strided", "nested-strided"):
        for name in ("value_weight", "gate_weight", "output_weight"):
            weights[name] = weights[name].mT.contiguous().mT

    named = {
        "msa": msa_values,
        "pair": pair_values,
        **{k: v for k, v in weights.items() if isinstance(v, torch.Tensor)},
    }
    for name, tensor in named.items():
        tensor.requires_grad_(wanted == "all" or name in wanted)

    msa, pair, mask = msa_values, pair_values, mask_values
    if nested:
        pair_dims = (2, 1) if prefix else (0, 1)
        mask_dims = (1, 2) if prefix else (0, 1)
        if layout == "nested-static-depth":
            ragged = (1,)
        elif layout == "nested-static-tokens":
            ragged = (len(prefix),)
        else:
            ragged = pair_dims
        msa = NestedTensor([torch.empty(*prefix, m, n, channels) for m, n in shapes], ragged_dims=ragged).packed_like(
            msa_values
        )
        pair = NestedTensor(
            [torch.empty(*prefix, n, n, pair_channels) for _, n in shapes], ragged_dims=pair_dims
        ).packed_like(pair_values)
        if mask_values is not None:
            mask = NestedTensor([torch.empty(*prefix, n, n) for _, n in shapes], ragged_dims=mask_dims).packed_like(
                mask_values
            )
    elif layout == "rectangular":
        msa = NestedTensor(msa_values.unbind(), ragged_dims=())
        pair = NestedTensor(pair_values.unbind(), ragged_dims=(1, 0))
        mask = None if mask_values is None else NestedTensor(mask_values.unbind(), ragged_dims=(0,))
    return msa, pair, mask, weights, tuple(t for t in named.values() if t.requires_grad)


def _values(value):
    return value.values() if isinstance(value, NestedTensor) else value


def _reference(msa, pair, mask, weights, *, training=False):
    equation = pair_weighted_average_training_reference if training else pair_weighted_average_reference
    if isinstance(msa, NestedTensor):
        masks = (None,) * len(msa) if mask is None else torch.unbind(mask)
        outputs = []
        for x, z, keep in zip(torch.unbind(msa), torch.unbind(pair), masks, strict=True):
            logical = _reference(
                x.unsqueeze(0), z.unsqueeze(0), None if keep is None else keep.unsqueeze(0), weights, training=training
            ).squeeze(0)
            ordered = logical.permute(msa.packed_dim_order)
            leading = prod(logical.shape[axis] for axis in msa.ragged_dims)
            outputs.append(ordered.reshape(leading, *ordered.shape[len(msa.ragged_dims) :]))
        return torch.cat(outputs)
    if msa.numel() == 0:
        zero = sum(value.sum() * 0 for value in weights.values() if isinstance(value, torch.Tensor)) + pair.sum() * 0
        target = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else msa.dtype
        return (msa + zero).to(target)
    return equation(msa, pair, mask, **weights)


def _verify(
    cuda,
    dtype,
    layout,
    mask_kind,
    *,
    wanted="all",
    master=False,
    fp32_affine=False,
    variant=0,
    operation=pair_weighted_average,
):
    msa, pair, mask, weights, operands = _case(
        cuda, dtype, layout, mask_kind, wanted=wanted, variant=variant, master=master, fp32_affine=fp32_affine
    )
    amp = torch.autocast("cuda", dtype=dtype) if master else nullcontext()
    with torch.no_grad(), amp:
        inference_out = operation(msa, pair, mask, **weights)
        expected_infer = _reference(msa, pair, mask, weights, training=False)
    with amp:
        output = operation(msa, pair, mask, **weights)
        expected_train = _reference(msa, pair, mask, weights, training=True)
    if isinstance(msa, NestedTensor):
        assert isinstance(output, NestedTensor)
        assert [tuple(x.shape) for x in torch.unbind(output)] == [tuple(x.shape) for x in torch.unbind(msa)]
    actual = _values(output)
    torch.testing.assert_close(_values(inference_out), expected_infer, **_TOLERANCE[dtype])
    torch.testing.assert_close(actual, expected_train, **_TOLERANCE[dtype])

    upstream = torch.randn_like(actual)
    if layout == "dense-strided":
        upstream = upstream.mT.contiguous().mT
    grad_tol = 8e-3 if dtype is torch.float32 else 8e-2
    for gradient, reference, operand in zip(
        torch.autograd.grad(actual, operands, upstream),
        torch.autograd.grad(expected_train, operands, upstream),
        operands,
        strict=True,
    ):
        assert gradient.shape == operand.shape and gradient.dtype == operand.dtype
        relative = (gradient.float() - reference.float()).norm() / reference.float().norm().clamp_min(1.0)
        torch.testing.assert_close(relative, torch.zeros_like(relative), atol=grad_tol, rtol=0)


class TestPairWeightedAverage:
    def test_strided_saved_tensors(self, cuda, saved_strided_hook):
        torch.manual_seed(81)
        with saved_strided_hook():
            _verify(cuda, torch.bfloat16, "nested-static-depth", "bool", master=True)

    @pytest.mark.parametrize(
        ("layout", "dtype", "mask_kind", "master", "fp32_affine", "wanted"),
        [
            ("deep", torch.bfloat16, "bool", True, False, "all"),
            ("dense", torch.float32, "bool", False, False, "all"),
            ("dense", torch.float16, "none", False, False, "all"),
            ("dense", torch.bfloat16, "float", True, False, "all"),
            ("dense", torch.float16, "bool", False, True, "all"),
            ("dense", torch.float32, "key-mask", False, False, "all"),
            ("dense", torch.float32, ("bool", {"mask_mode": "replace", "mask_value": -0.5}), False, False, "all"),
            (
                "dense",
                torch.bfloat16,
                ("bool", {"mask_mode": "add", "mask_value": -4096.0, "mask_in_projection_dtype": True}),
                False,
                False,
                "all",
            ),
            ("dense-prefix-shared", torch.bfloat16, "float", False, False, "all"),
            ("nested", torch.float32, "none", False, False, "all"),
            ("nested", torch.float16, "all-false", False, True, "all"),
            ("nested", torch.bfloat16, "float", True, False, "all"),
            (
                "nested",
                torch.bfloat16,
                ("all-false", {"mask_mode": "add", "mask_value": -4096.0, "mask_in_projection_dtype": True}),
                False,
                False,
                "all",
            ),
            ("nested-static-depth", torch.float32, "bool", False, False, "all"),
            ("nested-static-depth", torch.bfloat16, "bool", True, False, "all"),
            ("nested-static-tokens", torch.float32, "float", False, False, "all"),
            ("nested-strided", torch.float32, "bool", False, False, "all"),
            ("nested-prefix", torch.float32, "bool", False, False, "all"),
            ("nested", torch.float32, "bool", False, False, ("pair", "value_weight")),
            ("nested", torch.bfloat16, "bool", False, False, ("value_weight",)),
            ("nested-static-depth", torch.float32, "bool", False, False, ("msa_norm_weight", "output_weight")),
            ("rectangular", torch.float32, "bool", False, False, "all"),
            ("empty", torch.bfloat16, "bool", False, False, "all"),
            ("nested-empty", torch.bfloat16, "bool", False, False, "all"),
            ("dense", torch.float32, "none", False, False, ("msa", "value_weight")),
            ("dense-strided", torch.float32, "bool", False, False, "all"),
            ("dense-strided", torch.bfloat16, "bool", True, False, ("pair", "value_weight")),
            ("dense-strided", torch.float16, "none", False, False, ("output_weight",)),
        ],
    )
    def test_forward_and_backward(self, cuda, layout, dtype, mask_kind, master, fp32_affine, wanted):
        torch.manual_seed(81)
        _verify(cuda, dtype, layout, mask_kind, wanted=wanted, master=master, fp32_affine=fp32_affine)

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_gate_gradient_cancellation(self, cuda, nested, dtype):
        options = {"device": cuda, "dtype": dtype}
        msa, pair = torch.zeros(1, 2, 8, 8, **options), torch.zeros(1, 8, 8, 8, **options)
        if nested:
            msa = NestedTensor(msa.unbind(), ragged_dims=(0, 1))
            pair = NestedTensor(pair.unbind(), ragged_dims=(0, 1))

        bias = torch.ones(8, **options)
        bias[0] = 0
        value = torch.zeros(8, 8, **options)
        value[:, -1] = 0.5
        gate = torch.zeros_like(value)
        gate[0, 0], gate[1, 0] = 1, -1
        projection = torch.zeros_like(value)
        projection[0], projection[1, 0] = 1, torch.finfo(dtype).eps / 4
        output = pair_weighted_average(
            msa,
            pair,
            None,
            msa_norm_weight=torch.ones_like(bias),
            msa_norm_bias=bias.requires_grad_(),
            pair_norm_weight=torch.ones_like(bias),
            pair_norm_bias=torch.zeros_like(bias),
            value_weight=value,
            gate_weight=gate.requires_grad_(),
            pair_logits_weight=torch.zeros(1, 8, **options),
            output_weight=projection,
            num_heads=1,
        )
        rows = _values(output).reshape(2, 8, 8)
        grad_gate, grad_bias = torch.autograd.grad(rows[0, :, :2].sum() - rows[1, :, 0].sum(), (gate, bias))
        expected = projection[1, 0]
        torch.testing.assert_close(grad_gate[0], bias * expected, atol=0, rtol=0)
        torch.testing.assert_close(grad_bias[0], expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda, dtype, compiler_cache):
        del compiler_cache
        torch.manual_seed(82)
        compiled = torch.compile(pair_weighted_average, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            _verify(cuda, dtype, "dense", "bool", variant=variant, operation=compiled)
        _verify(cuda, dtype, "empty", "bool", operation=compiled)
        _verify(cuda, dtype, "nested-empty", "bool", operation=compiled)

    def test_nested_compile(self, cuda, compiler_cache):
        del compiler_cache
        torch.manual_seed(83)
        compiled = torch.compile(pair_weighted_average, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            _verify(cuda, torch.float32, "nested", "bool", variant=variant, operation=compiled)
