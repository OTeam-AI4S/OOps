# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Literal

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.nn import functional as F

from oops import triangle_multiplication

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float32: (5e-3, 5e-3),
    torch.float16: (3e-2, 3e-2),
    torch.bfloat16: (5e-2, 5e-2),
}
_PROJECTION_INDICES = (2, 3, 4, 5, 8, 9)
_WEIGHT_NAMES = (
    "input_norm_weight",
    "input_norm_bias",
    "left_value_weight",
    "left_gate_weight",
    "right_value_weight",
    "right_gate_weight",
    "output_norm_weight",
    "output_norm_bias",
    "output_weight",
    "output_gate_weight",
)
_BIAS_NAMES = (
    "left_value_bias",
    "left_gate_bias",
    "right_value_bias",
    "right_gate_bias",
    "output_bias",
    "output_gate_bias",
)


def _reference(
    pair: Tensor,
    mask: Tensor | None,
    weights: tuple[Tensor, ...],
    biases: tuple[Tensor | None, ...],
    direction: str,
) -> Tensor:
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else pair.dtype
    w_f = tuple(w.to(dtype).float() if idx in _PROJECTION_INDICES else w.float() for idx, w in enumerate(weights))
    b_f = tuple(None if b is None else b.to(dtype).float() for b in biases)
    with torch.autocast("cuda", enabled=False):
        normalized = F.layer_norm(pair.to(dtype).float(), (pair.shape[-1],), w_f[0], w_f[1], 1e-5)
        left = F.linear(normalized, w_f[2], b_f[0]) * torch.sigmoid(F.linear(normalized, w_f[3], b_f[1]))
        right = F.linear(normalized, w_f[4], b_f[2]) * torch.sigmoid(F.linear(normalized, w_f[5], b_f[3]))
        if mask is not None:
            m = mask.to(dtype).float().unsqueeze(-1)
            left, right = left * m, right * m
        left, right = left.movedim(-1, -3), right.movedim(-1, -3)
        combined = left @ right.transpose(-1, -2) if direction == "outgoing" else left.transpose(-1, -2) @ right
        combined = combined.movedim(-3, -1)
        norm_update = F.layer_norm(combined, (combined.shape[-1],), w_f[6], w_f[7], 1e-5)
        out = F.linear(norm_update, w_f[8], b_f[4]) * torch.sigmoid(F.linear(normalized, w_f[9], b_f[5]))
        return out.to(dtype)


def _call(
    pair: Tensor | NestedTensor,
    mask: Tensor | NestedTensor | None,
    weights: tuple[Tensor, ...],
    biases: tuple[Tensor | None, ...],
    direction: Literal["incoming", "outgoing"],
) -> Tensor | NestedTensor:
    kwargs: dict = dict(zip(_WEIGHT_NAMES, weights, strict=True), **dict(zip(_BIAS_NAMES, biases, strict=True)))
    return triangle_multiplication(pair, mask, direction=direction, **kwargs)


def _parameters(
    device: torch.device,
    dtype: torch.dtype,
    channels: int = 17,
    hidden: int = 24,
    *,
    with_bias: bool = True,
) -> tuple[tuple[Tensor, ...], tuple[Tensor | None, ...]]:
    in_scale, out_scale = max(channels, 1) ** -0.5, max(hidden, 1) ** -0.5

    def make(shape: tuple[int, ...], scale: float = 1.0) -> Tensor:
        return (torch.randn(shape, device=device, dtype=dtype) * scale).requires_grad_()

    weights = (
        make((channels,)),
        make((channels,)),
        *(make((hidden, channels), in_scale) for _ in range(4)),
        make((hidden,)),
        make((hidden,)),
        make((channels, hidden), out_scale),
        make((channels, channels), in_scale),
    )
    biases: tuple[Tensor | None, ...] = (
        tuple(make((weights[idx].shape[0],), 0.2) for idx in _PROJECTION_INDICES) if with_bias else (None,) * 6
    )
    return weights, biases


def _assert_gradients(
    actual: Tensor,
    expected: Tensor,
    leaves: tuple[Tensor, ...],
    upstream: Tensor,
    dtype: torch.dtype,
) -> None:
    _, rtol = _TOLERANCE[dtype]
    for got, want, leaf in zip(
        torch.autograd.grad(actual, leaves, upstream),
        torch.autograd.grad(expected, leaves, upstream, materialize_grads=True),
        leaves,
        strict=True,
    ):
        assert got.shape == leaf.shape and got.dtype == leaf.dtype
        magnitude = want.float().abs().max().clamp_min(1.0).item() if want.numel() else 1.0
        torch.testing.assert_close(got.float(), want.float(), atol=rtol * magnitude, rtol=0)


class TestTriangleMultiplication:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("direction", "with_bias", "variant"),
        [
            ("outgoing", True, "float_mask"),
            ("incoming", False, "bool_mask"),
            ("outgoing", True, "broadcast_mask"),
            ("outgoing", True, "autocast"),
            ("incoming", True, "autocast"),
            ("outgoing", True, "negative"),
            ("outgoing", True, "negative_zero_hidden"),
        ],
        ids=[
            "outgoing-biased",
            "incoming-unbiased",
            "broadcast-mask",
            "autocast-outgoing",
            "autocast-incoming",
            "negative-strided",
            "negative-zero-hidden",
        ],
    )
    def test_dense(
        self,
        cuda: torch.device,
        logical_negative_view,
        dtype: torch.dtype,
        direction: Literal["incoming", "outgoing"],
        with_bias: bool,
        variant: str,
    ) -> None:
        torch.manual_seed(0)
        negative = variant.startswith("negative")
        autocast = variant == "autocast" and dtype != torch.float32
        channels = 16 if negative else 17
        hidden = 0 if variant == "negative_zero_hidden" else (20 if negative else 24)
        tokens = 17 if negative else 7
        prefix = (2, 3) if variant == "broadcast_mask" else (2,)
        weights, biases = _parameters(cuda, torch.float32 if autocast else dtype, channels, hidden, with_bias=with_bias)

        if negative:
            pair = (
                logical_negative_view(torch.randn((*prefix, tokens, tokens, channels), device=cuda, dtype=dtype))
                .transpose(1, 2)
                .requires_grad_(True)
            )
            mask = (
                logical_negative_view(torch.rand((*prefix, tokens, tokens), device=cuda, dtype=dtype))
                .transpose(1, 2)
                .requires_grad_(True)
            )
            extra_leaves: tuple[Tensor, ...] = (mask,)
        elif variant in ("bool_mask", "autocast"):
            pair = torch.randn((*prefix, tokens, tokens, channels), device=cuda, dtype=dtype, requires_grad=True)
            mask = torch.rand((*prefix, tokens, tokens), device=cuda) > 0.2
            extra_leaves = ()
        else:
            pair = torch.randn((*prefix, tokens, tokens, channels), device=cuda, dtype=dtype, requires_grad=True)
            mask_shape = (2, 1, 1, tokens) if variant == "broadcast_mask" else (*prefix, tokens, tokens)
            mask = torch.rand(mask_shape, device=cuda, dtype=dtype, requires_grad=True)
            extra_leaves = (mask,)

        present_biases = tuple(b for b in biases if b is not None)
        leaves = (pair, *weights, *present_biases, *extra_leaves)

        amp_dtype = dtype if autocast else torch.float16
        with torch.autocast("cuda", dtype=amp_dtype, enabled=autocast):
            actual = _call(pair, mask, weights, biases, direction)
            assert isinstance(actual, Tensor) and actual.dtype == dtype
            expected = _reference(pair, mask, weights, biases, direction)

        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        upstream = (
            logical_negative_view(torch.randn_like(actual)).transpose(1, 2) if negative else torch.randn_like(actual)
        )
        _assert_gradients(actual, expected, leaves, upstream, dtype)

    @pytest.mark.parametrize("partial", (False, True), ids=("full", "partial"))
    @pytest.mark.parametrize(
        ("direction", "tokens", "channels", "hidden"),
        [("incoming", 9, 129, 1153), ("outgoing", 17, 256, 128)],
    )
    def test_wide_gradients(
        self,
        cuda: torch.device,
        partial: bool,
        direction: Literal["incoming", "outgoing"],
        tokens: int,
        channels: int,
        hidden: int,
    ) -> None:
        torch.manual_seed(5)
        dtype = torch.bfloat16
        pair = torch.randn((2, tokens, tokens, channels), dtype=dtype, device=cuda, requires_grad=True)
        weights, biases = _parameters(cuda, torch.float32, channels, hidden)
        mask = torch.rand((2, tokens, tokens), device=cuda, requires_grad=not partial)
        if partial:
            for tensor in (*weights[3:], *biases[1:]):
                if tensor is not None:
                    tensor.requires_grad_(False)
        with torch.autocast("cuda", dtype=dtype):
            actual = _call(pair, mask, weights, biases, direction)
            expected = _reference(pair, mask, weights, biases, direction)
        assert isinstance(actual, Tensor)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        leaves = tuple(t for t in (pair, *weights, *biases, mask) if t is not None and t.requires_grad)
        _assert_gradients(actual, expected, leaves, torch.randn_like(actual), dtype)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("direction", ("outgoing", "incoming"))
    @pytest.mark.parametrize(
        "layout", ("ragged", "uniform", "transposed_mask", "rectangular", "ragged_prefix", "mixed_prefix")
    )
    def test_nested(
        self,
        cuda: torch.device,
        dtype: torch.dtype,
        direction: Literal["incoming", "outgoing"],
        layout: str,
    ) -> None:
        torch.manual_seed(1)
        channels, hidden = 17, 24
        if layout == "rectangular":
            pair_template = NestedTensor([torch.empty(2, 5, 5, channels) for _ in range(3)], ragged_dims=())
            mask_template = NestedTensor([torch.empty(1, 5, 5) for _ in range(3)], ragged_dims=())
        elif layout == "ragged_prefix":
            pair_template = NestedTensor(
                [torch.empty(t, n, n, channels) for t, n in ((1, 3), (2, 5))], ragged_dims=(0, 1, 2)
            )
            mask_template = NestedTensor([torch.empty(1, n, n) for n in (3, 5)], ragged_dims=(1, 2))
        elif layout == "mixed_prefix":
            shapes = ((2, 3, 4), (3, 2, 5))
            pair_template = NestedTensor(
                [torch.empty(a, t, n, n, channels) for a, t, n in shapes], ragged_dims=(0, 1, 2, 3)
            )
            mask_template = NestedTensor([torch.empty(1, t, n, n) for _, t, n in shapes], ragged_dims=(1, 2, 3))
        elif layout == "transposed_mask":
            pair_template = NestedTensor([torch.empty(2, n, n, channels) for n in (3, 5)], ragged_dims=(1, 2))
            mask_template = NestedTensor([torch.empty(1, n, n) for n in (3, 5)], ragged_dims=(2, 1))
        else:
            lengths = (5, 5) if layout == "uniform" else (3, 5)
            pair_template = NestedTensor([torch.empty(n, n, channels) for n in lengths], ragged_dims=(0, 1))
            mask_template = NestedTensor([torch.empty(n, n) for n in lengths], ragged_dims=(0, 1))

        pair_raw = torch.randn(pair_template.values().shape, device=cuda, dtype=dtype, requires_grad=True)
        mask_raw = torch.rand(mask_template.values().shape, device=cuda, dtype=dtype, requires_grad=True)
        pair, mask = pair_template.packed_like(pair_raw), mask_template.packed_like(mask_raw)

        weights, biases = _parameters(cuda, dtype, channels, hidden, with_bias=True)
        leaves = (pair_raw, mask_raw, *weights, *(b for b in biases if b is not None))

        actual = _call(pair, mask, weights, biases, direction)
        assert isinstance(actual, NestedTensor)
        assert actual.ragged_dims == pair.ragged_dims and actual.batch_first == pair.batch_first

        expected_parts = tuple(
            _reference(p_i, m_i, weights, biases, direction)
            for p_i, m_i in zip(torch.unbind(pair), torch.unbind(mask), strict=True)
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(torch.unbind(actual), expected_parts, atol=atol, rtol=rtol)

        if layout == "rectangular":
            expected_values = torch.stack(expected_parts)
        else:
            expected_values = torch.cat(
                tuple(
                    part.permute(pair.packed_dim_order).flatten(0, len(pair.ragged_dims) - 1) for part in expected_parts
                )
            )
        actual_values = actual.values()
        _assert_gradients(actual_values, expected_values, leaves, torch.randn_like(actual_values), dtype)

    def test_empty_channels(self, cuda: torch.device) -> None:
        sizes = ((1, 3), (2, 5))
        pair = NestedTensor([torch.empty(t, n, n, 0, device=cuda) for t, n in sizes])
        mask = NestedTensor([torch.ones(t, n, n, device=cuda) for t, n in sizes])
        weights, biases = _parameters(cuda, torch.float32, 0, 8)
        output = _call(pair, mask, weights, biases, "outgoing")
        assert output.shape == pair.shape
        for grad in torch.autograd.grad(output.values().sum(), weights):
            assert not grad.count_nonzero()

    @pytest.mark.parametrize("length", [3, 5])
    def test_prefix_replay(self, cuda: torch.device, cuda_replay, length: int) -> None:
        sizes = ((1, 3), (2, length))
        pair = NestedTensor([torch.randn(t, n, n, 8, device=cuda) for t, n in sizes])
        mask = NestedTensor([torch.rand(1, n, n, device=cuda) for _, n in sizes])
        weights, biases = _parameters(cuda, torch.float32, 8, 8)
        cuda_replay(lambda: _call(pair, mask, weights, biases, "outgoing").values(), pair.values())

    def test_ragged_compile(self, cuda: torch.device, compiler_cache) -> None:
        del compiler_cache
        torch.manual_seed(4)
        dtype = torch.bfloat16
        weights, biases = _parameters(cuda, torch.float32, 24, 32)
        compiled = torch.compile(_call, fullgraph=True, dynamic=True)
        for lengths in ((7, 17), (17, 35)):
            parts = [torch.randn(n, n, 24, device=cuda, dtype=dtype, requires_grad=True) for n in lengths]
            masks = [torch.rand(n, n, device=cuda) > 0.2 for n in lengths]
            with torch.autocast("cuda", dtype=dtype):
                actual = compiled(NestedTensor(parts), NestedTensor(masks), weights, biases, "incoming")
                expected = torch.cat(
                    [
                        _reference(x, mask, weights, biases, "incoming").flatten(0, 1)
                        for x, mask in zip(parts, masks, strict=True)
                    ]
                )
            values = actual.values()
            atol, rtol = _TOLERANCE[dtype]
            torch.testing.assert_close(values, expected, atol=atol, rtol=rtol)
            leaves = (*parts, *weights, *(bias for bias in biases if bias is not None))
            upstream = torch.randn(*values.shape, 2, device=cuda, dtype=dtype)[..., 0]
            _assert_gradients(values, expected, leaves, upstream, dtype)

    def test_compile(self, cuda: torch.device) -> None:
        dtype = torch.bfloat16
        torch.manual_seed(3)
        channels, hidden = 17, 24
        weights, biases = _parameters(cuda, dtype, channels, hidden, with_bias=True)
        present_biases = tuple(b for b in biases if b is not None)
        compiled = torch.compile(_call, fullgraph=True, dynamic=True)
        atol, rtol = _TOLERANCE[dtype]

        for tokens in (7, 17):
            pair = torch.randn((2, tokens, tokens, channels), device=cuda, dtype=dtype, requires_grad=True)
            mask = torch.rand((2, tokens, tokens), device=cuda) > 0.2
            actual = compiled(pair, mask, weights, biases, "outgoing")
            assert isinstance(actual, Tensor)
            expected = _reference(pair, mask, weights, biases, "outgoing")
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            _assert_gradients(actual, expected, (pair, *weights, *present_biases), torch.randn_like(actual), dtype)
