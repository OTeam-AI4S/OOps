# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops import pair_bias_attention

from ._reference import pair_bias_attention_reference as _reference

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float32: (5e-3, 5e-3),
    torch.float16: (3e-2, 3e-2),
    torch.bfloat16: (5e-2, 5e-2),
}


def _assert_vjp(actual: Tensor, expected: Tensor, leaves: tuple[Tensor, ...], dtype: torch.dtype) -> None:
    atol, rtol = _TOLERANCE[dtype]
    upstream = torch.randn_like(actual)
    for got, want, leaf in zip(
        torch.autograd.grad(actual, leaves, upstream),
        torch.autograd.grad(expected, leaves, upstream),
        leaves,
        strict=True,
    ):
        assert got.shape == leaf.shape and got.dtype == leaf.dtype
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


def _dense_case(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    prefix: tuple[int, ...] = (2,),
    heads: int = 2,
    lengths: tuple[int, int] = (33, 35),
    head_size: int = 32,
    mask_kind: str = "pair",
    bias_kind: str = "full",
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    torch.manual_seed(0)
    rows, cols = lengths
    query = torch.randn((*prefix, heads, rows, head_size), device=device, dtype=dtype, requires_grad=True)
    key = torch.randn((*prefix, heads, cols, head_size), device=device, dtype=dtype, requires_grad=True)
    value = torch.randn((*prefix, heads, cols, head_size), device=device, dtype=dtype, requires_grad=True)

    mask_shapes = {
        "key": (*prefix, cols),
        "head": (*prefix, heads, rows, cols),
        "pair": (*prefix, rows, cols),
    }
    mask = None if mask_kind == "none" else torch.rand(mask_shapes[mask_kind], device=device) > 0.2
    if mask is not None:
        mask[..., 0] = True

    shared_prefix = (*prefix[:-1], 1) if len(prefix) > 1 else prefix
    bias_shapes = {
        "full": (*prefix, heads, rows, cols),
        "shared": (*shared_prefix, heads, rows, cols),
        "broadcast": (*(1,) * len(prefix), 1, 1, cols),
    }
    bias = (
        None
        if bias_kind == "none"
        else torch.randn(bias_shapes[bias_kind], device=device, dtype=dtype, requires_grad=True)
    )
    return query, key, value, mask, bias


def _nested_case(
    device: torch.device, dtype: torch.dtype, layout: str
) -> tuple[NestedTensor, NestedTensor, NestedTensor, NestedTensor, NestedTensor, tuple[Tensor, ...]]:
    torch.manual_seed(1)
    heads = 2
    head_size = 24 if layout == "implicit_group" else 16
    q_lens = (17, 29)
    k_lens = q_lens if layout == "implicit_group" else (23, 19)
    if layout == "group_shared":
        q_lens, k_lens = (65, 129), (23, 67)
    groups = (2, 3) if layout == "doubly_ragged" else (2, 2)
    if layout == "group_mask":
        q_lens, k_lens = (33, 65), (35, 67)
        heads, head_size = 4, 32
    if layout == "fp32_bias":
        q_lens, k_lens = (1, 3), (17, 11)
        heads, head_size = 5, 32
    if layout == "empty_query":
        q_lens, k_lens = (0, 129), (23, 67)
        heads, head_size = 9, 48
    if layout == "per_group":
        q_lens, k_lens, groups = (3, 7), (11, 5), (128, 128)
        heads, head_size = 8, 32

    def make_qkv(lengths: tuple[int, int]) -> tuple[NestedTensor, Tensor]:
        if layout == "implicit_group":
            template = NestedTensor([torch.empty(heads, n, head_size) for n in lengths], ragged_dims=(1,))
        elif layout == "doubly_ragged":
            template = NestedTensor(
                [torch.empty(g, heads, n, head_size) for g, n in zip(groups, lengths, strict=True)],
                ragged_dims=(0, 2),
            )
        else:
            template = NestedTensor([torch.empty(groups[0], heads, n, head_size) for n in lengths], ragged_dims=(2,))
        raw = torch.randn(template.values().shape, device=device, dtype=dtype, requires_grad=True)
        return template.packed_like(raw), raw

    query, q_raw = make_qkv(q_lens)
    key, k_raw = make_qkv(k_lens)
    value, v_raw = make_qkv(k_lens)

    if layout == "implicit_group":
        mask_shapes: list[tuple[int, ...]] = [(k,) for k in k_lens]
        mask_ragged: tuple[int, ...] = (0,)
        bias_template = NestedTensor(
            [torch.empty(heads, q, k) for q, k in zip(q_lens, k_lens, strict=True)], ragged_dims=(1, 2)
        )
    elif layout in ("group_shared", "group_mask", "fp32_bias", "per_group", "empty_query"):
        bias_groups = groups[0] if layout == "per_group" else 1
        mask_groups = groups[0] if layout == "group_mask" else 1
        mask_shapes = [(mask_groups, k) for k in k_lens]
        mask_ragged = (1,)
        bias_template = NestedTensor(
            [torch.empty(bias_groups, heads, q, k) for q, k in zip(q_lens, k_lens, strict=True)], ragged_dims=(2, 3)
        )
    elif layout == "doubly_ragged":
        mask_shapes = [(g, 1, k) for g, k in zip(groups, k_lens, strict=True)]
        mask_ragged = (0, 2)
        bias_template = NestedTensor(
            [torch.empty(1, 1, q, k) for q, k in zip(q_lens, k_lens, strict=True)], ragged_dims=(2, 3)
        )
    else:
        mask_shapes = [(1, 1, k_lens[0]), (1, q_lens[1], k_lens[1])]
        mask_ragged = (1, 2)
        bias_template = NestedTensor(
            [torch.empty(1, 1, q, k) for q, k in zip(q_lens, k_lens, strict=True)], ragged_dims=(2, 3)
        )

    mask_parts = []
    for shape in mask_shapes:
        part = torch.rand(shape, device=device) > 0.2
        part[..., 0] = True
        mask_parts.append(part)
    mask = NestedTensor(mask_parts, ragged_dims=mask_ragged)

    bias_dtype = torch.float32 if layout == "fp32_bias" else dtype
    b_raw = torch.randn(bias_template.values().shape, device=device, dtype=bias_dtype, requires_grad=True)
    return query, key, value, mask, bias_template.packed_like(b_raw), (q_raw, k_raw, v_raw, b_raw)


class TestPairBiasAttention:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("prefix", "lengths", "head_size", "mask_kind", "bias_kind", "scale"),
        [
            ((2,), (33, 35), 32, "pair", "full", None),
            ((2, 3), (19, 37), 24, "key", "shared", 0.25),
            ((2, 2), (17, 23), 16, "head", "broadcast", None),
            ((), (21, 21), 32, "none", "none", None),
            ((2, 2), (19, 23), 320, "pair", "shared", None),
        ],
        ids=["pair-full", "key-shared", "head-broadcast", "unbatched", "wide-head"],
    )
    def test_dense(
        self,
        cuda: torch.device,
        dtype: torch.dtype,
        prefix: tuple[int, ...],
        lengths: tuple[int, int],
        head_size: int,
        mask_kind: str,
        bias_kind: str,
        scale: float | None,
    ) -> None:
        q, k, v, mask, bias = _dense_case(
            cuda, dtype, prefix=prefix, lengths=lengths, head_size=head_size, mask_kind=mask_kind, bias_kind=bias_kind
        )
        leaves = (q, k, v) if bias is None else (q, k, v, bias)
        actual = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias, scale=scale)
        expected = _reference(q, k, v, mask, bias, scale=scale).to(dtype)
        atol, rtol = _TOLERANCE[dtype]
        if head_size > 64:
            with torch.no_grad():
                infer = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias, scale=scale)
            torch.testing.assert_close(infer, actual, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        _assert_vjp(actual, expected, leaves, dtype)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        "layout",
        [
            "sequence_ragged",
            "implicit_group",
            "doubly_ragged",
            "group_shared",
            "group_mask",
            "fp32_bias",
            "per_group",
            "empty_query",
        ],
    )
    def test_nested(self, cuda: torch.device, dtype: torch.dtype, layout: str) -> None:
        q, k, v, mask, bias, leaves = _nested_case(cuda, dtype, layout)
        actual = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias)
        assert isinstance(actual, NestedTensor)
        assert actual.batch_first == q.batch_first and actual.ragged_dims == q.ragged_dims

        parts = tuple(
            _reference(q_i, k_i, v_i, m_i, b_i).to(dtype)
            for q_i, k_i, v_i, m_i, b_i in zip(
                torch.unbind(q), torch.unbind(k), torch.unbind(v), torch.unbind(mask), torch.unbind(bias), strict=True
            )
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(torch.unbind(actual), parts, atol=atol, rtol=rtol)
        if layout == "empty_query":
            with torch.no_grad():
                infer = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias)
            torch.testing.assert_close(torch.unbind(infer), parts, atol=atol, rtol=rtol)

        physical = tuple(part.permute(q.packed_dim_order) for part in parts)
        expected_values = torch.cat(tuple(part.flatten(0, len(q.ragged_dims) - 1) for part in physical))
        _assert_vjp(actual.values(), expected_values, leaves, dtype)

    @pytest.mark.parametrize("groups", [(), (2,)], ids=["implicit", "explicit"])
    def test_static_query_mask(self, cuda: torch.device, groups: tuple[int, ...]) -> None:
        lengths = (2, 3)
        q = NestedTensor([torch.zeros(*groups, 3, 2, 16, device=cuda) for _ in lengths], ragged_dims=())
        keys = [torch.zeros(*groups, 3, n, 16, device=cuda) for n in lengths]
        k = NestedTensor(keys, ragged_dims=(len(groups) + 1,))
        v = NestedTensor(
            [torch.arange(n, device=cuda).float()[:, None].expand_as(x) for n, x in zip(lengths, keys, strict=True)],
            ragged_dims=k.ragged_dims,
        )
        mask = NestedTensor(
            [torch.eye(2, n, device=cuda, dtype=torch.bool).expand(*groups, 2, n) for n in lengths],
            ragged_dims=(len(groups) + 1,),
        )
        for sample in pair_bias_attention(q, k, v, mask=mask).unbind():
            torch.testing.assert_close(sample, torch.arange(2, device=cuda).float()[:, None].expand_as(sample))

    @pytest.mark.parametrize(
        ("q_lens", "k_lens", "explicit"),
        [((3, 3), (2, 3), False), ((3, 4), (5, 5), True), ((3, 3), (5, 5), False)],
    )
    def test_per_head_key_mask(
        self, cuda: torch.device, q_lens: tuple[int, int], k_lens: tuple[int, int], explicit: bool
    ) -> None:
        q_dims = () if q_lens[0] == q_lens[1] else (1,)
        k_dims = () if k_lens[0] == k_lens[1] else (1,)
        q = NestedTensor([torch.zeros(2, n, 16, device=cuda) for n in q_lens], ragged_dims=q_dims)
        k = NestedTensor([torch.zeros(2, n, 16, device=cuda) for n in k_lens], ragged_dims=k_dims)
        v = NestedTensor(
            [torch.arange(n, device=cuda).float()[:, None].expand(2, n, 16) for n in k_lens], ragged_dims=k_dims
        )
        rows = [torch.eye(2, n, device=cuda, dtype=torch.bool) for n in k_lens]
        if explicit:
            rows = [m[:, None] for m in rows]
        mask = NestedTensor(rows, ragged_dims=(rows[0].ndim - 1,) if k_dims else ())
        for sample in pair_bias_attention(q, k, v, mask=mask).unbind():
            torch.testing.assert_close(sample, torch.arange(2, device=cuda).float()[:, None, None].expand_as(sample))

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_prefixed_head_mask(self, cuda: torch.device, dtype: torch.dtype) -> None:
        groups = (1, 3)
        q = NestedTensor([torch.zeros(2, g, 2, 2, 16, device=cuda, dtype=dtype) for g in groups], ragged_dims=(1,))
        values = torch.randn_like(q.values(), requires_grad=True)
        keep = torch.eye(2, device=cuda, dtype=torch.bool)
        mask = NestedTensor([keep.expand(2, g, 2, 2) for g in groups], ragged_dims=(1,))
        output = pair_bias_attention(q, q, q.packed_like(values), mask=mask)
        selected = (values * keep[..., None]).sum(-2, keepdim=True)
        torch.testing.assert_close(output.values(), selected.expand_as(values))
        (gradient,) = torch.autograd.grad(output.values().sum(), values)
        torch.testing.assert_close(gradient, (2 * keep[..., None]).to(dtype).expand_as(values))

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("autocast", (False, True))
    def test_autocast(self, cuda: torch.device, dtype: torch.dtype, autocast: bool) -> None:
        q, k, v, mask, bias_half = _dense_case(
            cuda, dtype, prefix=(2, 2), lengths=(25, 29), head_size=32, mask_kind="pair", bias_kind="shared"
        )
        assert bias_half is not None
        bias = bias_half.detach().float().requires_grad_()
        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            actual = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias)
        expected = _reference(q, k, v, mask, bias).to(dtype)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        _assert_vjp(actual, expected, (q, k, v, bias), dtype)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("nested", (False, True), ids=("dense", "nested"))
    def test_masked_nonfinite(self, cuda: torch.device, dtype: torch.dtype, nested: bool) -> None:
        q, k, v, _, _ = _dense_case(
            cuda, dtype, prefix=(), heads=1, lengths=(3, 3), head_size=16, mask_kind="none", bias_kind="none"
        )
        mask = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0]], device=cuda, dtype=torch.bool)
        with torch.no_grad():
            q[:, 2] = float("nan")
            k[:, 2] = float("nan")
            v[:, 2] = float("inf")

        if nested:
            packed_qkv = tuple(NestedTensor([tensor], ragged_dims=(1,)) for tensor in (q, k, v))
            (output,) = torch.unbind(pair_bias_attention(*packed_qkv, mask=NestedTensor([mask], ragged_dims=(0, 1))))
        else:
            output = pair_bias_attention(q, k, v, mask=mask)

        expected = torch.cat((v[:, :2], torch.zeros_like(v[:, 2:])), dim=1)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(output, expected, atol=atol, rtol=rtol)

        upstream = torch.full_like(output, 0.5)
        upstream[:, 2] = float("nan")
        dq, dk, dv = torch.autograd.grad(output, (q, k, v), upstream)
        torch.testing.assert_close(dq, torch.zeros_like(q), atol=atol, rtol=0)
        torch.testing.assert_close(dk, torch.zeros_like(k), atol=atol, rtol=0)
        torch.testing.assert_close(dv, torch.cat((upstream[:, :2], torch.zeros_like(upstream[:, 2:])), dim=1))

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("nested", (False, True), ids=("dense", "nested"))
    def test_fully_masked_rows(self, cuda: torch.device, dtype: torch.dtype, nested: bool) -> None:
        if nested:
            q, k, v, mask, bias, leaves = _nested_case(cuda, dtype, "sequence_ragged")
            with torch.no_grad():
                v.values().fill_(float("nan"))
                mask.values().zero_()
            output = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias).values()
        else:
            q, k, v, mask, bias = _dense_case(cuda, dtype, prefix=(2,), lengths=(17, 19), head_size=16)
            assert mask is not None and bias is not None
            leaves = (q, k, v, bias)
            with torch.no_grad():
                v.fill_(float("nan"))
                mask.zero_()
            output = pair_bias_attention(q, k, v, mask=mask, pair_bias=bias)

        torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)
        for grad in torch.autograd.grad(output, leaves, torch.full_like(output, float("nan"))):
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=0, rtol=0)

    @pytest.mark.parametrize("heads_last", [False, True])
    def test_compile(self, cuda: torch.device, heads_last: bool) -> None:
        dtype = torch.bfloat16
        compiled = torch.compile(pair_bias_attention, fullgraph=True, dynamic=True)
        atol, rtol = _TOLERANCE[dtype]
        for rows, cols in ((17, 19), (33, 29)):
            q, k, v, mask, bias = _dense_case(
                cuda, dtype, prefix=(2, 3), heads=2, lengths=(rows, cols), head_size=16, bias_kind="shared"
            )
            assert bias is not None
            if heads_last:
                bias = bias.movedim(-3, -1).contiguous().movedim(-1, -3).detach().requires_grad_()
            actual = compiled(q, k, v, mask=mask, pair_bias=bias)
            expected = _reference(q, k, v, mask, bias).to(dtype)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            _assert_vjp(actual, expected, (q, k, v, bias), dtype)
