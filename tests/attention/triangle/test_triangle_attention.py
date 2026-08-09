# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops import triangle_attention

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float32: (5e-3, 5e-3),
    torch.float16: (3e-2, 3e-2),
    torch.bfloat16: (5e-2, 5e-2),
}


def _reference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    bias: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    with torch.autocast("cuda", enabled=False):
        scale_val = query.shape[-1] ** -0.5 if scale is None else scale
        q = query.float().transpose(-2, -3)
        k = key.float().transpose(-2, -3)
        v = value.float().transpose(-2, -3)
        scores = (q @ k.transpose(-1, -2)) * scale_val
        if bias is not None:
            scores = scores + bias.float()
        keep = None if mask is None else mask.bool()[..., :, None, None, :]
        if keep is not None:
            scores = scores.masked_fill(~keep, float("-inf"))
            scores = torch.where(keep.any(dim=-1, keepdim=True), scores, torch.zeros_like(scores))
        probs = torch.softmax(scores, dim=-1)
        if keep is not None:
            probs = probs.masked_fill(~keep, 0.0)
        return (probs @ v).transpose(-2, -3)


def _dense_case(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    variant: str = "shared",
    rows: int = 4,
    cols: int = 33,
    heads: int = 2,
    head_size: int = 24,
    requires_grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    torch.manual_seed(0)
    if variant == "wide":
        cols, head_size = 19, 320
    prefix: tuple[int, ...] = (2, 3) if variant == "full" else () if variant == "unbiased" else (2,)
    q, k, v = (
        torch.randn((*prefix, rows, cols, heads, head_size), device=device, dtype=dtype, requires_grad=requires_grad)
        for _ in range(3)
    )
    if variant == "swapped":
        q, k, v = (
            t.detach().transpose(-4, -3).contiguous().transpose(-4, -3).requires_grad_(requires_grad) for t in (q, k, v)
        )

    if variant == "unbiased":
        mask = None
        bias = None
    else:
        mask_shape = (1, prefix[-1], 1, cols) if variant == "full" else (*prefix, rows, cols)
        mask = torch.rand(mask_shape, device=device) > 0.2
        mask[..., 0] = True
        bias_rows = rows if variant == "full" else 1
        bias = torch.randn(
            (*prefix, bias_rows, heads, cols, cols), device=device, dtype=dtype, requires_grad=requires_grad
        )
    return q, k, v, mask, bias


def _nested_case(
    device: torch.device,
    dtype: torch.dtype,
    variant: str,
    *,
    lengths: tuple[int, int] = (3, 5),
    heads: int = 2,
    head_size: int = 16,
) -> tuple[
    NestedTensor,
    NestedTensor,
    NestedTensor,
    NestedTensor | None,
    NestedTensor,
    tuple[Tensor, Tensor, Tensor, Tensor],
]:
    torch.manual_seed(1)
    if variant in ("prefixed_broadcast", "ragged_prefix", "mixed_prefix"):
        mask: NestedTensor | None
        if variant == "mixed_prefix":
            shapes = ((2, 3, 4), (3, 2, 5))
            qkv_t = NestedTensor(
                [torch.empty(a, t, n, n, heads, head_size) for a, t, n in shapes], ragged_dims=(0, 1, 2, 3)
            )
            bias_t = NestedTensor([torch.empty(a, t, 1, heads, n, n) for a, t, n in shapes], ragged_dims=(0, 1, 4, 5))
            mask = NestedTensor(
                [torch.rand(1, t, n, n, device=device) > 0.2 for _, t, n in shapes], ragged_dims=(1, 2, 3)
            )
        else:
            ragged = variant == "ragged_prefix"
            sizes = tuple((i if ragged else 3, n) for i, n in enumerate(lengths, 1))
            qkv_t = NestedTensor(
                [torch.empty(t, n, n, heads, head_size) for t, n in sizes], ragged_dims=(0, 1, 2) if ragged else (1, 2)
            )
            bias_t = NestedTensor(
                [torch.empty(t if ragged else 1, 1, heads, n, n) for t, n in sizes],
                ragged_dims=(0, 3, 4) if ragged else (3, 4),
            )
            mask = (
                NestedTensor([torch.rand(1, n, n, device=device) > 0.2 for n in lengths], ragged_dims=(1, 2))
                if ragged
                else None
            )
        q_raw, k_raw, v_raw = (
            torch.randn(qkv_t.values().shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3)
        )
        b_raw = torch.randn(bias_t.values().shape, device=device, dtype=dtype, requires_grad=True)
        return (
            qkv_t.packed_like(q_raw),
            qkv_t.packed_like(k_raw),
            qkv_t.packed_like(v_raw),
            mask,
            bias_t.packed_like(b_raw),
            (q_raw, k_raw, v_raw, b_raw),
        )

    qkv_template = NestedTensor([torch.empty(n, n, heads, head_size) for n in lengths], ragged_dims=(0, 1))
    q_raw, k_raw, v_raw = (
        torch.randn(qkv_template.values().shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3)
    )
    q, k, v = (qkv_template.packed_like(raw) for raw in (q_raw, k_raw, v_raw))

    mask_parts = []
    for n in lengths:
        part = torch.rand((n, n), device=device) > 0.2
        part[..., 0] = True
        mask_parts.append(part)
    mask = NestedTensor(mask_parts, ragged_dims=(0, 1))

    bias_template = (
        NestedTensor([torch.empty(n, heads, n, n) for n in lengths], ragged_dims=(0, 2, 3))
        if variant == "full"
        else NestedTensor([torch.empty(1, heads, n, n) for n in lengths], ragged_dims=(2, 3))
    )
    b_raw = torch.randn(bias_template.values().shape, device=device, dtype=dtype, requires_grad=True)
    bias = bias_template.packed_like(b_raw)

    if variant == "swapped":
        q, k, v = (t.transpose(-4, -3) for t in (q, k, v))
        mask = mask.transpose(-2, -1)
        bias = bias.transpose(-2, -1)

    return q, k, v, mask, bias, (q_raw, k_raw, v_raw, b_raw)


class TestTriangleAttention:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("variant", "scale"),
        [("shared", None), ("full", 0.25), ("swapped", None), ("unbiased", None), ("wide", None)],
        ids=["shared", "full", "swapped", "unbiased", "wide"],
    )
    def test_dense(self, cuda: torch.device, dtype: torch.dtype, variant: str, scale: float | None) -> None:
        q, k, v, mask, bias = _dense_case(cuda, dtype, variant=variant)
        leaves = (q, k, v) if bias is None else (q, k, v, bias)
        actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias, scale=scale)
        expected = _reference(q, k, v, mask, bias, scale=scale).to(dtype)

        atol, rtol = _TOLERANCE[dtype]
        if variant == "wide":
            with torch.no_grad():
                infer = triangle_attention(q, k, v, mask=mask, triangle_bias=bias, scale=scale)
            torch.testing.assert_close(infer, actual, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

        upstream = torch.randn_like(actual)
        for got, want, leaf in zip(
            torch.autograd.grad(actual, leaves, upstream),
            torch.autograd.grad(expected, leaves, upstream),
            leaves,
            strict=True,
        ):
            assert got.shape == leaf.shape and got.dtype == leaf.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("variant", ("shared", "swapped"), ids=("transposed-upstream", "transposed-qkv"))
    def test_opposite_gradient_layouts(self, cuda: torch.device, variant: str) -> None:
        q, k, v, mask, bias = _dense_case(cuda, torch.bfloat16, variant=variant, cols=137, head_size=32)
        assert bias is not None
        upstream = torch.randn_like(q, memory_format=torch.contiguous_format)
        if variant == "shared":
            upstream = upstream.transpose(-4, -3).contiguous().transpose(-4, -3)
        leaves = (q, k, v, bias)
        actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        expected = _reference(q, k, v, mask, bias).to(q.dtype)
        atol, rtol = _TOLERANCE[q.dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            torch.autograd.grad(actual, leaves, upstream),
            torch.autograd.grad(expected, leaves, upstream),
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        "variant, lengths, head_size",
        [
            ("shared", (3, 5), 16),
            ("full", (3, 5), 16),
            ("swapped", (3, 5), 16),
            ("prefixed_broadcast", (3, 5), 16),
            ("prefixed_broadcast", (31, 33), 32),
            ("ragged_prefix", (3, 5), 16),
            ("mixed_prefix", (3, 5), 16),
            ("shared", (24, 24), 32),
            ("shared", (31, 31), 32),
            ("swapped", (64, 64), 32),
            ("swapped", (33, 129), 32),
        ],
    )
    def test_nested(
        self, cuda: torch.device, dtype: torch.dtype, variant: str, lengths: tuple[int, int], head_size: int
    ) -> None:
        q, k, v, mask, bias, leaves = _nested_case(cuda, dtype, variant, lengths=lengths, head_size=head_size)
        actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        assert isinstance(actual, NestedTensor)
        assert actual.ragged_dims == q.ragged_dims and actual.packed_dim_order == q.packed_dim_order

        masks = (None,) * len(torch.unbind(q)) if mask is None else torch.unbind(mask)
        expected_parts = tuple(
            _reference(q_i, k_i, v_i, m_i, b_i).to(dtype)
            for q_i, k_i, v_i, m_i, b_i in zip(
                torch.unbind(q), torch.unbind(k), torch.unbind(v), masks, torch.unbind(bias), strict=True
            )
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(torch.unbind(actual), expected_parts, atol=atol, rtol=rtol)

        expected_values = torch.cat(
            tuple(part.permute(q.packed_dim_order).flatten(0, len(q.ragged_dims) - 1) for part in expected_parts)
        )
        upstream = torch.randn_like(actual.values())
        for got, want, leaf in zip(
            torch.autograd.grad(actual.values(), leaves, upstream),
            torch.autograd.grad(expected_values, leaves, upstream),
            leaves,
            strict=True,
        ):
            assert got.shape == leaf.shape and got.dtype == leaf.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("variant, grad_query", [("shared", False), ("swapped", True)])
    def test_nested_partial_gradients(self, cuda: torch.device, variant: str, grad_query: bool) -> None:
        q, k, v, mask, bias, leaves = _nested_case(cuda, torch.bfloat16, variant, lengths=(9, 65), head_size=32)
        assert mask is not None
        k, v = k.detach(), v.detach()
        if not grad_query:
            q = q.detach()
        targets = (leaves[0], leaves[-1]) if grad_query else (leaves[-1],)
        with torch.no_grad():
            mask.values()[: 9 * 9].zero_()
            leaves[-1][-65:].fill_(128.0)
        actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias).values()
        parts = zip(*(torch.unbind(x) for x in (q, k, v, mask, bias)), strict=True)
        expected = torch.cat(
            tuple(_reference(*part).permute(q.packed_dim_order).flatten(0, 1).to(q.dtype) for part in parts)
        )
        upstream = torch.randn_like(actual)
        atol, rtol = _TOLERANCE[q.dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            torch.autograd.grad(actual, targets, upstream),
            torch.autograd.grad(expected, targets, upstream),
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("autocast", (False, True))
    def test_autocast(self, cuda: torch.device, dtype: torch.dtype, autocast: bool) -> None:
        q, k, v, mask, bias_half = _dense_case(cuda, dtype, variant="shared", rows=4, cols=17)
        assert bias_half is not None
        bias = bias_half.detach().float().requires_grad_()
        leaves = (q, k, v, bias)

        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        expected = _reference(q, k, v, mask, bias).to(dtype)

        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        upstream = torch.randn_like(actual)
        for got, want in zip(
            torch.autograd.grad(actual, leaves, upstream),
            torch.autograd.grad(expected, leaves, upstream),
            strict=True,
        ):
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("heads_last", (False, True), ids=("head-major", "heads-last"))
    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("fp32_bias", (False, True))
    def test_shared_bias_mask(self, cuda: torch.device, heads_last: bool, dtype: torch.dtype, fp32_bias: bool) -> None:
        q, k, v, mask, bias = _dense_case(cuda, dtype, rows=5, cols=137, heads=3, head_size=32)
        assert mask is not None and bias is not None
        if fp32_bias:
            bias = bias.detach().float().requires_grad_()
        if heads_last:
            bias = bias.movedim(-3, -1).contiguous().movedim(-1, -3).detach().requires_grad_()
        with torch.no_grad():
            bias[..., -1, :].fill_(128.0)
        mask[:, 0] = False
        mask[:, 1] = True
        mask[:, 2, :-1] = False
        mask[:, 2, -1] = True
        leaves = (q, k, v, bias)
        expected = _reference(q, k, v, mask, bias).to(q.dtype)
        actual = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        with torch.no_grad():
            infer = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        upstream = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, leaves, upstream)
        reference = torch.autograd.grad(expected, leaves, upstream)
        atol, rtol = _TOLERANCE[q.dtype]
        for got, want in zip((actual, infer, *gradients), (expected, expected, *reference), strict=True):
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("bias_grad", (False, True))
    def test_masked_key_value_gradients(self, cuda: torch.device, bias_grad: bool) -> None:
        q, k, v, mask, bias = _dense_case(cuda, torch.bfloat16, rows=5, cols=67, heads=3, head_size=32)
        assert mask is not None and bias is not None
        q = q.detach()
        bias = bias.requires_grad_(bias_grad)
        mask[:, 0] = False
        excluded = ~mask[..., None, None]
        bad_key = k.detach().masked_fill(excluded, float("inf")).requires_grad_()
        bad_value = v.detach().masked_fill(excluded, float("nan")).requires_grad_()
        expected = _reference(q, k, v, mask, bias).to(q.dtype)
        actual = triangle_attention(q, bad_key, bad_value, mask=mask, triangle_bias=bias)
        upstream = torch.randn_like(actual)
        extra = (bias,) if bias_grad else ()
        gradients = torch.autograd.grad(actual, (bad_key, bad_value, *extra), upstream)
        reference = torch.autograd.grad(expected, (k, v, *extra), upstream)
        atol, rtol = _TOLERANCE[q.dtype]
        for got, want in zip((actual, *gradients), (expected, *reference), strict=True):
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("nested", (False, True), ids=("dense", "nested"))
    def test_fully_masked_rows(self, cuda: torch.device, dtype: torch.dtype, nested: bool) -> None:
        if nested:
            q, k, v, mask, bias, leaves = _nested_case(cuda, dtype, "shared")
            assert mask is not None
            with torch.no_grad():
                for raw in leaves[:3]:
                    raw.fill_(float("inf"))
                leaves[3].fill_(float("nan"))
                mask.values().zero_()
            output = triangle_attention(q, k, v, mask=mask, triangle_bias=bias).values()
        else:
            q, k, v, mask, bias = _dense_case(cuda, dtype, variant="shared", rows=4, cols=17)
            assert mask is not None and bias is not None
            leaves = (q, k, v, bias)
            with torch.no_grad():
                for t in (q, k, v):
                    t.fill_(float("inf"))
                bias.fill_(float("nan"))
                mask.zero_()
            output = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)

        torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)
        for grad in torch.autograd.grad(output, leaves, torch.ones_like(output)):
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=0, rtol=0)

    @pytest.mark.parametrize("heads,width", [(0, 16), (2, 0)])
    def test_empty_channels(self, cuda: torch.device, heads: int, width: int) -> None:
        q, k, v, mask, bias, leaves = _nested_case(cuda, torch.float32, "ragged_prefix", heads=heads, head_size=width)
        output = triangle_attention(q, k, v, mask=mask, triangle_bias=bias)
        assert output.shape == q.shape
        for grad in torch.autograd.grad(output.values().sum(), leaves):
            assert not grad.count_nonzero()

    @pytest.mark.parametrize("length", [3, 5])
    def test_prefix_replay(self, cuda: torch.device, cuda_replay, length: int) -> None:
        sizes = ((1, 3), (2, length))
        q = NestedTensor([torch.randn(t, n, n, 2, 16, device=cuda) for t, n in sizes])
        mask = NestedTensor([torch.rand(1, n, n, device=cuda) > 0.2 for _, n in sizes])
        cuda_replay(lambda: triangle_attention(q, q, q, mask=mask).values(), q.values())

    @torch.inference_mode()
    def test_specialized_mask(self, cuda: torch.device) -> None:
        def attend(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> Tensor:
            mask = valid.unsqueeze(-1) & valid.unsqueeze(-2)
            # A caller can specialize the shape before normalizing an already boolean mask.
            assert valid.shape == (2, 17)
            return triangle_attention(q, k, v, mask=mask.bool())

        q, k, v, _, _ = _dense_case(cuda, torch.bfloat16, rows=17, cols=17, requires_grad=False)
        valid = torch.arange(17, device=cuda) < torch.tensor([[11], [17]], device=cuda)
        compiled = torch.compile(attend, backend="eager", fullgraph=True, dynamic=True)
        torch.testing.assert_close(compiled(q, k, v, valid), attend(q, k, v, valid))

    def test_compile(self, cuda: torch.device) -> None:
        dtype = torch.bfloat16
        compiled = torch.compile(triangle_attention, fullgraph=True, dynamic=True)
        atol, rtol = _TOLERANCE[dtype]
        for rows, cols in ((4, 17), (7, 25)):
            q, k, v, mask, bias = _dense_case(cuda, dtype, variant="shared", rows=rows, cols=cols)
            assert bias is not None
            leaves = (q, k, v, bias)
            actual = compiled(q, k, v, mask=mask, triangle_bias=bias)
            expected = _reference(q, k, v, mask, bias).to(dtype)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

            upstream = torch.randn_like(actual)
            for got, want in zip(
                torch.autograd.grad(actual, leaves, upstream),
                torch.autograd.grad(expected, leaves, upstream),
                strict=True,
            ):
                torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
