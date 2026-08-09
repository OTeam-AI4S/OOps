# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.nn import functional as F

from oops import factorized_linear

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float32: {"rtol": 2e-4, "atol": 2e-4},
    torch.float16: {"rtol": 1e-2, "atol": 1e-2},
    torch.bfloat16: {"rtol": 2e-2, "atol": 5e-2},
}


def _reference(pair: Tensor, token: Tensor, weight: Tensor, bias: Tensor | None, prefix: int) -> Tensor:
    tokens = token.shape[-2]
    left = token.unsqueeze(-2).expand(*token.shape[:-2], tokens, tokens, token.shape[-1])
    right = token.unsqueeze(-3).expand_as(left)
    return F.linear(torch.cat((pair[..., :prefix], left, right, pair[..., prefix:]), dim=-1), weight, bias)


def _assert_vjp(
    actual: Tensor,
    expected: Tensor,
    leaves: tuple[Tensor, ...],
    tol: dict[str, float],
    *,
    got_grads: tuple[Tensor, ...] | None = None,
    seed: Tensor | None = None,
) -> None:
    upstream = torch.randn_like(actual) if seed is None else seed
    actual_grads = torch.autograd.grad(actual, leaves, upstream) if got_grads is None else got_grads
    for got, want, leaf in zip(actual_grads, torch.autograd.grad(expected, leaves, upstream), leaves, strict=True):
        assert got.shape == leaf.shape and got.dtype == leaf.dtype
        torch.testing.assert_close(got, want, **tol)


def _dense_case(
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch: int = 2,
    tokens: int = 8,
    master_weights: bool = False,
    requires_grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    torch.manual_seed(0)
    param_dtype = torch.float32 if master_weights else dtype
    pair = torch.randn((batch, tokens, tokens, 6), device=device, dtype=dtype, requires_grad=requires_grad)
    token = torch.randn((batch, tokens, 4), device=device, dtype=dtype, requires_grad=requires_grad)
    weight = (torch.randn((12, 14), device=device, dtype=param_dtype) * 0.1).requires_grad_(requires_grad)
    bias = torch.randn((12,), device=device, dtype=param_dtype, requires_grad=requires_grad)
    return pair, token, weight, bias


def _nested_case(
    device: torch.device,
    dtype: torch.dtype,
    *,
    lengths: tuple[int, ...] = (3, 7, 2),
    static_prefix: tuple[int, ...] = (),
    ragged: bool = True,
) -> tuple[NestedTensor, NestedTensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    torch.manual_seed(1)
    rank = len(static_prefix)
    pair_t = NestedTensor(
        [torch.empty(*static_prefix, n, n, 6) for n in lengths], ragged_dims=(rank, rank + 1) if ragged else ()
    )
    token_t = NestedTensor([torch.empty(*static_prefix, n, 4) for n in lengths], ragged_dims=(rank,) if ragged else ())
    p_raw = torch.randn(pair_t.values().shape, device=device, dtype=dtype, requires_grad=True)
    t_raw = torch.randn(token_t.values().shape, device=device, dtype=dtype, requires_grad=True)
    weight = (torch.randn((12, 14), device=device, dtype=dtype) * 0.1).requires_grad_()
    bias = torch.randn((12,), device=device, dtype=dtype, requires_grad=True)
    return pair_t.packed_like(p_raw), token_t.packed_like(t_raw), weight, bias, (p_raw, t_raw, weight, bias)


class TestFactorizedLinear:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("prefix", "with_bias", "variant"),
        [
            (0, True, "standard"),
            (2, False, "standard"),
            (6, True, "standard"),
            (2, True, "autocast"),
            (2, True, "negative"),
        ],
        ids=["prefix-zero", "split-unbiased", "prefix-full", "autocast", "negative-strided"],
    )
    def test_dense(
        self,
        cuda: torch.device,
        logical_negative_view,
        dtype: torch.dtype,
        prefix: int,
        with_bias: bool,
        variant: str,
    ) -> None:
        negative = variant == "negative"
        autocast = variant == "autocast" and dtype != torch.float32
        pair, token, weight, bias_tensor = _dense_case(
            cuda, dtype, tokens=10 if negative else 8, master_weights=autocast, requires_grad=not negative
        )
        seed = None
        if negative:
            pair = logical_negative_view(pair).transpose(1, 2)[:, ::2, ::2, :].requires_grad_(True)
            token = logical_negative_view(token)[:, ::2, :].requires_grad_(True)
            weight = logical_negative_view(weight).requires_grad_(True)
            bias_tensor = logical_negative_view(bias_tensor).requires_grad_(True)
            seed = logical_negative_view(torch.randn((2, 10, 10, 12), device=cuda, dtype=dtype)).transpose(1, 2)[
                :, ::2, ::2, :
            ]
        bias = bias_tensor if with_bias else None
        leaves = (pair, token, weight, bias_tensor) if with_bias else (pair, token, weight)

        with torch.autocast("cuda", dtype=dtype if autocast else torch.float16, enabled=autocast):
            expected = _reference(pair, token, weight, bias, prefix)
        prev = torch.are_deterministic_algorithms_enabled()
        if negative:
            torch.use_deterministic_algorithms(True)
        try:
            with torch.autocast("cuda", dtype=dtype if autocast else torch.float16, enabled=autocast):
                actual = factorized_linear(pair, token, weight, bias, pair_prefix_size=prefix)
            seed = torch.randn_like(actual) if seed is None else seed
            got_grads = torch.autograd.grad(actual, leaves, seed)
        finally:
            if negative:
                torch.use_deterministic_algorithms(prev)
        assert actual.dtype == dtype
        tol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, **tol)
        _assert_vjp(actual, expected, leaves, tol, got_grads=got_grads, seed=seed)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("ragged", (True, False), ids=("ragged", "rectangular"))
    @pytest.mark.parametrize("static_prefix", ((), (2,)), ids=("unprefixed", "prefixed"))
    def test_nested(self, cuda: torch.device, dtype: torch.dtype, ragged: bool, static_prefix: tuple[int, ...]) -> None:
        pair, token, weight, bias, leaves = _nested_case(
            cuda,
            dtype,
            lengths=(0, 3, 0, 0, 17, 2, 0) if ragged else (5, 5, 5),
            static_prefix=static_prefix,
            ragged=ragged,
        )
        actual = factorized_linear(pair, token, weight, bias, pair_prefix_size=2)
        assert isinstance(actual, NestedTensor)
        assert actual.ragged_dims == pair.ragged_dims and actual.batch_first == pair.batch_first

        expected_parts = tuple(
            _reference(p_i, t_i, weight, bias, 2)
            for p_i, t_i in zip(torch.unbind(pair), torch.unbind(token), strict=True)
        )
        tol = _TOLERANCE[dtype]
        torch.testing.assert_close(torch.unbind(actual), expected_parts, **tol)

        rank = len(static_prefix)
        expected_values = (
            torch.cat(
                tuple(part.permute(rank, rank + 1, *range(rank), rank + 2).flatten(0, 1) for part in expected_parts)
            )
            if ragged
            else torch.stack(expected_parts)
        )
        nested_tol = {"atol": 7e-2, "rtol": 7e-2} if ragged and dtype == torch.bfloat16 else tol
        _assert_vjp(actual.values(), expected_values, leaves, nested_tol)

    def test_ragged_prefix(self, cuda: torch.device, compiler_cache) -> None:
        del compiler_cache
        project = torch.compile(factorized_linear, fullgraph=True, dynamic=True)
        weight = torch.randn(12, 14, device=cuda, requires_grad=True)
        for shapes in (((1, 3), (2, 3)), ((2, 4), (1, 7))):
            pairs = [torch.randn(t, n, n, 6, device=cuda, requires_grad=True) for t, n in shapes]
            tokens = [torch.randn(t, n, 4, device=cuda, requires_grad=True) for t, n in shapes]
            actual = project(NestedTensor(pairs), NestedTensor(tokens), weight, pair_prefix_size=2).unbind()
            expected = tuple(_reference(p, t, weight, None, 2) for p, t in zip(pairs, tokens, strict=True))
            tol = _TOLERANCE[weight.dtype]
            torch.testing.assert_close(actual, expected, **tol)
            samples = tuple(torch.randn_like(item) for item in expected)
            leaves = (*pairs, *tokens, weight)
            torch.testing.assert_close(
                torch.autograd.grad(actual, leaves, samples), torch.autograd.grad(expected, leaves, samples), **tol
            )

    @pytest.mark.parametrize("compiled", [False, True])
    def test_prefix_mismatch(self, cuda: torch.device, compiled: bool) -> None:
        pair = NestedTensor([torch.randn(t, 3, 3, 6, device=cuda) for t in (1, 2)])
        token = NestedTensor([torch.randn(t, 3, 4, device=cuda) for t in (2, 1)])
        weight = torch.randn(12, 14, device=cuda)
        project = torch.compile(factorized_linear, fullgraph=True, dynamic=True) if compiled else factorized_linear
        with pytest.raises(ValueError, match="prefix"):
            project(pair, token, weight, pair_prefix_size=2)

    @pytest.mark.parametrize("nested", (False, True), ids=("dense", "nested"))
    def test_token_weight_cancellation(self, cuda: torch.device, nested: bool) -> None:
        pair = torch.zeros((2, 2, 1), device=cuda, dtype=torch.bfloat16)
        token = torch.ones((2, 1), device=cuda, dtype=torch.bfloat16)
        weight = torch.zeros((1, 3), device=cuda, dtype=torch.bfloat16, requires_grad=True)
        # Each row and column rounds to +/-1 in BF16. The full sum is exactly representable.
        seed = pair.new_tensor([[1, 1 / 512], [1 / 512, -1]])
        if nested:
            pair = NestedTensor([pair], ragged_dims=(0, 1))
            token = NestedTensor([token], ragged_dims=(0,))

        def loss(w: Tensor) -> Tensor:
            output = factorized_linear(pair, token, w, pair_prefix_size=1)
            values = output.values() if nested else output
            return (values * seed.reshape_as(values)).sum()

        (grad,) = torch.autograd.grad(loss(weight), weight)
        expected = weight.new_tensor([[0, 1 / 256, 1 / 256]])
        torch.testing.assert_close(grad, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.func.grad(loss)(weight), expected, rtol=0, atol=0)

    def test_autocast_bias_gradient(self, cuda: torch.device, compiler_cache) -> None:
        del compiler_cache
        pair, token, weight, bias = _dense_case(cuda, torch.float32, batch=1, tokens=17, requires_grad=False)
        bias.requires_grad_()
        compiled = torch.compile(factorized_linear, fullgraph=True, dynamic=True)
        for train_weight in (True, False):
            weight.requires_grad_(train_weight)
            leaves = (weight, bias) if train_weight else (bias,)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                reference = _reference(pair, token, weight, bias, 2)
            expected = torch.autograd.grad(reference.sum(), leaves)[-1]
            for op in (factorized_linear, compiled):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = op(pair, token, weight, bias, pair_prefix_size=2)
                torch.testing.assert_close(torch.autograd.grad(output.sum(), leaves)[-1], expected, atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_func_transforms(self, cuda: torch.device, dtype: torch.dtype) -> None:
        primals = _dense_case(cuda, dtype, requires_grad=False)
        tangents = tuple(torch.randn_like(t) * 0.2 for t in primals)
        tol = _TOLERANCE[dtype]
        torch.testing.assert_close(
            torch.func.jvp(lambda p, t, w, b: factorized_linear(p, t, w, b, pair_prefix_size=2), primals, tangents),
            torch.func.jvp(lambda p, t, w, b: _reference(p, t, w, b, 2), primals, tangents),
            **tol,
        )
        torch.testing.assert_close(
            torch.func.grad(
                lambda p, t, w, b: factorized_linear(p, t, w, b, pair_prefix_size=2).sum(), argnums=(0, 1, 2, 3)
            )(*primals),
            torch.func.grad(lambda p, t, w, b: _reference(p, t, w, b, 2).sum(), argnums=(0, 1, 2, 3))(*primals),
            **tol,
        )

    def test_nested_transforms(self, cuda: torch.device) -> None:
        pair_b = NestedTensor([torch.zeros(512, 512, 4, device=cuda, dtype=torch.bfloat16)], ragged_dims=(0, 1))
        token_b = NestedTensor([torch.zeros(512, 2, device=cuda, dtype=torch.bfloat16)], ragged_dims=(0,))
        weight_b = torch.tensor([[0, 0, 1, 0, 0, 0.5, 0, 0]], device=cuda, dtype=torch.bfloat16)
        values = token_b.values().requires_grad_()

        def loss(v: Tensor) -> Tensor:
            return factorized_linear(pair_b, token_b.packed_like(v), weight_b, pair_prefix_size=2).values().sum()

        (expected_grad,) = torch.autograd.grad(_reference(pair_b[0], values, weight_b, None, 2).sum(), values)
        torch.testing.assert_close(torch.autograd.grad(loss(values), values)[0], expected_grad, atol=0, rtol=0)
        torch.testing.assert_close(torch.func.grad(loss)(values), expected_grad, atol=0, rtol=0)

        pair, token, weight, bias, leaves = _nested_case(cuda, torch.float32, static_prefix=(2,))
        primals = tuple(x.detach() for x in leaves)
        tangents = tuple(torch.randn_like(x) * 0.2 for x in primals)

        def fn(pv: Tensor, tv: Tensor, w: Tensor, b: Tensor) -> Tensor:
            return factorized_linear(pair.packed_like(pv), token.packed_like(tv), w, b, pair_prefix_size=2).values()

        def ref_fn(pv: Tensor, tv: Tensor, w: Tensor, b: Tensor) -> Tensor:
            parts = (
                _reference(p_i, t_i, w, b, 2)
                for p_i, t_i in zip(
                    torch.unbind(pair.packed_like(pv)), torch.unbind(token.packed_like(tv)), strict=True
                )
            )
            return torch.cat(tuple(part.permute(1, 2, 0, 3).flatten(0, 1) for part in parts))

        torch.testing.assert_close(
            torch.func.jvp(fn, primals, tangents),
            torch.func.jvp(ref_fn, primals, tangents),
            **_TOLERANCE[torch.float32],
        )

    def test_compile(self, cuda: torch.device, compiler_cache, logical_negative_view) -> None:
        del compiler_cache
        dtype = torch.bfloat16
        compiled = torch.compile(factorized_linear, fullgraph=True, dynamic=True)
        for tokens in (7, 13):
            pair, token, weight, bias = _dense_case(cuda, dtype, tokens=tokens)
            actual = compiled(pair, token, weight, bias, pair_prefix_size=2)
            expected = _reference(pair, token, weight, bias, 2)
            torch.testing.assert_close(actual, expected, **_TOLERANCE[dtype])
            _assert_vjp(actual, expected, (pair, token, weight, bias), {"atol": 7e-2, "rtol": 7e-2})

        pair_nt, token_nt, weight_f, bias_f, _ = _nested_case(cuda, torch.float32)
        reversed_pair = NestedTensor(list(torch.unbind(pair_nt)), ragged_dims=(1, 0))
        neg_weight = logical_negative_view(weight_f.detach()).requires_grad_(True)
        ref_weight = neg_weight.detach().clone().requires_grad_(True)
        compiled_rev = torch.compile(
            lambda p, t, w, b: factorized_linear(p, t, w, b, pair_prefix_size=2), fullgraph=True, dynamic=False
        )
        got_nt = compiled_rev(reversed_pair, token_nt, neg_weight, bias_f)
        want_nt = factorized_linear(reversed_pair, token_nt, ref_weight, bias_f, pair_prefix_size=2)
        tol32 = _TOLERANCE[torch.float32]
        torch.testing.assert_close(got_nt.values(), want_nt.values(), **tol32)
        seed = torch.randn_like(got_nt.values())
        torch.testing.assert_close(
            torch.autograd.grad(got_nt.values(), neg_weight, seed)[0],
            torch.autograd.grad(want_nt.values(), ref_weight, seed)[0],
            **tol32,
        )
