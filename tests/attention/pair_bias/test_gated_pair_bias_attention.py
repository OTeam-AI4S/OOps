# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.autograd import forward_ad
from torch.nn import functional as F

from oops import gated_pair_bias_attention

from ._reference import pair_bias_attention_reference as _attention_reference

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TOLERANCE = {
    torch.float64: (5e-3, 5e-3),
    torch.float32: (5e-3, 5e-3),
    torch.float16: (5e-2, 5e-2),
    torch.bfloat16: (5e-2, 5e-2),
}


def _reference(
    single: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    *,
    scale: float | None = None,
) -> Tensor:
    attention = _attention_reference(query, key, value, mask, pair_bias, scale=scale).to(query.dtype)
    attention = attention.transpose(-3, -2).flatten(-2)
    return F.linear(torch.sigmoid(F.linear(single, gate_weight, gate_bias)) * attention, output_weight, output_bias)


def _projection_biases(gate: Tensor, output: Tensor) -> tuple[Tensor, Tensor]:
    return torch.randn_like(gate[:, 0], requires_grad=True), torch.randn_like(output[:, 0], requires_grad=True)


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
    prefix: tuple[int, ...] = (2, 3),
    lengths: tuple[int, int] = (21, 25),
    variant: str = "grouped",
    master_weights: bool = False,
    requires_grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor, Tensor, Tensor]:
    torch.manual_seed(0)
    rows, cols = lengths
    heads, head_size, single_channels, output_channels = 2, 16, 19, 23
    width = heads * head_size
    param_dtype = torch.float32 if master_weights else dtype

    single = (torch.randn((*prefix, rows, single_channels), device=device, dtype=param_dtype) * 0.3).requires_grad_(
        requires_grad
    )
    q, k, v = (
        torch.randn((*prefix, heads, n, head_size), device=device, dtype=dtype, requires_grad=requires_grad)
        for n in (rows, cols, cols)
    )

    if variant == "unbatched":
        mask = None
        bias_shape: tuple[int, ...] = (heads, rows, cols)
    elif variant == "broadcast":
        mask = torch.rand((*prefix, cols), device=device) > 0.2
        mask[..., 0] = True
        bias_shape = (*(1,) * len(prefix), 1, 1, cols)
    else:
        mask_prefix = (*prefix[:-1], 1) if len(prefix) > 1 else prefix
        mask = torch.rand((*mask_prefix, rows, cols), device=device) > 0.2
        mask[..., 0] = True
        bias_shape = (*mask_prefix, heads, rows, cols)

    bias = torch.randn(bias_shape, device=device, dtype=param_dtype, requires_grad=requires_grad)
    gate = torch.randn((width, single_channels), device=device, dtype=param_dtype) * (single_channels**-0.5)
    weight = torch.randn((output_channels, width), device=device, dtype=param_dtype) * (width**-0.5)
    return single, q, k, v, mask, bias, gate.requires_grad_(requires_grad), weight.requires_grad_(requires_grad)


def _nested_case(device: torch.device, dtype: torch.dtype, *, implicit_group: bool = False) -> tuple[
    NestedTensor,
    NestedTensor,
    NestedTensor,
    NestedTensor,
    NestedTensor,
    NestedTensor,
    Tensor,
    Tensor,
    tuple[Tensor, ...],
]:
    torch.manual_seed(1)
    lengths, samples, heads, head_size, single_channels, output_channels = (17, 29), 2, 2, 16, 19, 23
    width = heads * head_size

    def pack(template: NestedTensor, scale: float = 1.0) -> tuple[NestedTensor, Tensor]:
        raw = (torch.randn(template.values().shape, device=device, dtype=dtype) * scale).requires_grad_()
        return template.packed_like(raw), raw

    group_prefix = () if implicit_group else (samples,)
    shared_prefix = () if implicit_group else (1,)
    qkv_t = NestedTensor(
        [torch.empty(*group_prefix, heads, n, head_size) for n in lengths], ragged_dims=(1 + len(group_prefix),)
    )
    s_t = NestedTensor(
        [torch.empty(*group_prefix, n, single_channels) for n in lengths], ragged_dims=(len(group_prefix),)
    )
    b_t = NestedTensor(
        [torch.empty(*shared_prefix, 1, n, n) for n in lengths],
        ragged_dims=(1 + len(shared_prefix), 2 + len(shared_prefix)),
    )
    mask_parts = [torch.rand((*shared_prefix, n, n), device=device) > 0.2 for n in lengths]
    for part in mask_parts:
        part[..., 0] = True
    mask = NestedTensor(mask_parts, ragged_dims=(len(shared_prefix), 1 + len(shared_prefix)))

    single, s_raw = pack(s_t, scale=0.3)
    query, q_raw = pack(qkv_t)
    key, k_raw = pack(qkv_t)
    value, v_raw = pack(qkv_t)
    bias, b_raw = pack(b_t)
    gate = (
        torch.randn((width, single_channels), device=device, dtype=dtype) * (single_channels**-0.5)
    ).requires_grad_()
    weight = (torch.randn((output_channels, width), device=device, dtype=dtype) * (width**-0.5)).requires_grad_()
    return single, query, key, value, mask, bias, gate, weight, (s_raw, q_raw, k_raw, v_raw, b_raw, gate, weight)


class TestGatedPairBiasAttention:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize(
        ("prefix", "lengths", "variant", "scale"),
        [
            ((2, 3), (21, 25), "grouped", None),
            ((2, 2), (17, 23), "broadcast", 0.25),
            ((), (19, 19), "unbatched", None),
        ],
        ids=["grouped", "broadcast", "unbatched"],
    )
    def test_dense(
        self,
        cuda: torch.device,
        dtype: torch.dtype,
        prefix: tuple[int, ...],
        lengths: tuple[int, int],
        variant: str,
        scale: float | None,
    ) -> None:
        single, q, k, v, mask, bias, gate, weight = _dense_case(
            cuda, dtype, prefix=prefix, lengths=lengths, variant=variant
        )
        with torch.no_grad():
            infer = gated_pair_bias_attention(
                single, q, k, v, mask=mask, pair_bias=bias, gate_weight=gate, output_weight=weight, scale=scale
            )
        actual = gated_pair_bias_attention(
            single, q, k, v, mask=mask, pair_bias=bias, gate_weight=gate, output_weight=weight, scale=scale
        )
        expected = _reference(single, q, k, v, mask, bias, gate, weight, scale=scale)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(infer, actual, atol=atol, rtol=rtol)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        _assert_vjp(actual, expected, (single, q, k, v, bias, gate, weight), dtype)

    @pytest.mark.parametrize(("keys", "scale"), [(7, 0.0), (0, None)], ids=["zero-scale", "empty-keys"])
    def test_grouped_zero_gradients(self, cuda: torch.device, keys: int, scale: float | None) -> None:
        single, q, k, v, _, bias, gate, weight = _dense_case(cuda, torch.bfloat16, prefix=(1, 160), lengths=(8192, 7))
        k, v, bias = k[..., :keys, :], v[..., :keys, :], bias[..., :1]
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            output = gated_pair_bias_attention(
                single, q, k, v, pair_bias=bias, gate_weight=gate, output_weight=weight, scale=scale
            )
            gradients = torch.autograd.grad(output.sum(), (q, k, bias))
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        for grad in gradients:
            assert torch.count_nonzero(grad).item() == 0

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("implicit_group", (False, True), ids=("grouped", "implicit"))
    def test_nested(self, cuda: torch.device, dtype: torch.dtype, implicit_group: bool) -> None:
        single, q, k, v, mask, bias, gate, weight, leaves = _nested_case(cuda, dtype, implicit_group=implicit_group)
        gate_bias, output_bias = _projection_biases(gate, weight)
        actual = gated_pair_bias_attention(
            single,
            q,
            k,
            v,
            mask=mask,
            pair_bias=bias,
            gate_weight=gate,
            output_weight=weight,
            gate_bias=gate_bias,
            output_bias=output_bias,
        )
        assert isinstance(actual, NestedTensor)
        assert actual.batch_first == single.batch_first and actual.ragged_dims == single.ragged_dims

        parts = tuple(
            _reference(s_i, q_i, k_i, v_i, m_i, b_i, gate, weight, gate_bias, output_bias)
            for s_i, q_i, k_i, v_i, m_i, b_i in zip(
                torch.unbind(single),
                torch.unbind(q),
                torch.unbind(k),
                torch.unbind(v),
                torch.unbind(mask),
                torch.unbind(bias),
                strict=True,
            )
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(torch.unbind(actual), parts, atol=atol, rtol=rtol)
        expected_values = torch.cat(tuple(part.movedim(-2, 0) for part in parts))
        _assert_vjp(actual.values(), expected_values, (*leaves, gate_bias, output_bias), dtype)

    def test_nested_query_hook(self, cuda: torch.device) -> None:
        single, q, k, v, mask, bias, gate, weight, leaves = _nested_case(cuda, torch.float32)
        output = gated_pair_bias_attention(
            single, q, k, v, mask=mask, pair_bias=bias, gate_weight=gate, output_weight=weight
        )
        values = output.values()
        upstream = torch.randn_like(values)
        (expected,) = torch.autograd.grad(values, leaves[1], upstream, retain_graph=True)
        with q.register_hook(lambda grad: grad.packed_like(2 * grad.values())):
            (actual,) = torch.autograd.grad(values, leaves[1], upstream)
        torch.testing.assert_close(actual, 2 * expected)

    @pytest.mark.parametrize(
        ("mode", "proj_dtype"),
        [("autocast", torch.float16), ("autocast", torch.bfloat16), ("mixed", torch.bfloat16), ("fp64", torch.float64)],
    )
    def test_autocast(self, cuda: torch.device, mode: str, proj_dtype: torch.dtype) -> None:
        if mode == "autocast":
            single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, proj_dtype, master_weights=True)
        else:
            single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, torch.float32)
            single = single.detach().to(proj_dtype).requires_grad_()
            gate = gate.detach().to(proj_dtype).requires_grad_()
            if mode == "fp64":
                weight = weight.detach().to(proj_dtype).requires_grad_()
        gate_bias, output_bias = _projection_biases(gate, weight)
        with torch.autocast("cuda", dtype=proj_dtype, enabled=mode == "autocast"):
            actual = gated_pair_bias_attention(
                single,
                q,
                k,
                v,
                mask=mask,
                pair_bias=bias,
                gate_weight=gate,
                output_weight=weight,
                gate_bias=gate_bias,
                output_bias=output_bias,
            )
            expected = _reference(single, q, k, v, mask, bias, gate, weight, gate_bias, output_bias)
        atol, rtol = _TOLERANCE[proj_dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        _assert_vjp(actual, expected, (single, q, k, v, bias, gate, weight, gate_bias, output_bias), proj_dtype)

    @pytest.mark.parametrize("name", ["gate_bias", "output_bias"])
    def test_projection_bias_gradient(self, cuda: torch.device, name: str) -> None:
        single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, torch.float32, requires_grad=False)
        offset = torch.randn_like((gate if name == "gate_bias" else weight)[:, 0], requires_grad=True)
        gb = offset if name == "gate_bias" else None
        ob = None if name == "gate_bias" else offset
        actual = gated_pair_bias_attention(
            single,
            q,
            k,
            v,
            mask=mask,
            pair_bias=bias,
            gate_weight=gate,
            output_weight=weight,
            gate_bias=gb,
            output_bias=ob,
        )
        expected = _reference(single, q, k, v, mask, bias, gate, weight, gb, ob)
        _assert_vjp(actual, expected, (offset,), torch.float32)

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_fully_masked_rows(self, cuda: torch.device, dtype: torch.dtype) -> None:
        single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, dtype, prefix=(2, 2), lengths=(17, 19))
        assert mask is not None
        with torch.no_grad():
            v.fill_(float("nan"))
            mask.zero_()
        actual = gated_pair_bias_attention(
            single, q, k, v, mask=mask, pair_bias=bias, gate_weight=gate, output_weight=weight
        )
        torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
        for grad in torch.autograd.grad(actual, (single, q, k, v, bias, gate, weight), torch.randn_like(actual)):
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=0, rtol=0)

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_jvp_and_higher_order(self, cuda: torch.device, dtype: torch.dtype) -> None:
        single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, dtype, prefix=(2,), lengths=(11, 13))
        gate_bias, output_bias = _projection_biases(gate, weight)
        primals = (single, gate, weight, gate_bias, output_bias)
        tangents = tuple(torch.randn_like(p) * 0.2 for p in primals)
        atol, rtol = _TOLERANCE[dtype]
        with forward_ad.dual_level():
            s_d, g_d, w_d, gb_d, ob_d = (
                forward_ad.make_dual(p.detach(), t) for p, t in zip(primals, tangents, strict=True)
            )
            out_p, out_t = forward_ad.unpack_dual(
                gated_pair_bias_attention(
                    s_d,
                    q.detach(),
                    k.detach(),
                    v.detach(),
                    mask=mask,
                    pair_bias=bias.detach(),
                    gate_weight=g_d,
                    output_weight=w_d,
                    gate_bias=gb_d,
                    output_bias=ob_d,
                )
            )
            ref_p, ref_t = forward_ad.unpack_dual(
                _reference(s_d, q.detach(), k.detach(), v.detach(), mask, bias.detach(), g_d, w_d, gb_d, ob_d)
            )
        assert out_t is not None and ref_t is not None
        torch.testing.assert_close(out_p, ref_p, atol=atol, rtol=rtol)
        torch.testing.assert_close(out_t, ref_t, atol=atol, rtol=rtol)

        actual = gated_pair_bias_attention(
            single, q, k, v, mask=mask, pair_bias=bias, gate_weight=gate, output_weight=weight, gate_bias=gate_bias
        )
        expected = _reference(single, q, k, v, mask, bias, gate, weight, gate_bias)
        (grad_single,) = torch.autograd.grad(actual.sum(), single, create_graph=True)
        (ref_grad_single,) = torch.autograd.grad(expected.sum(), single, create_graph=True)
        torch.testing.assert_close(grad_single, ref_grad_single, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            torch.autograd.grad(grad_single.square().sum(), (single, gate, weight)),
            torch.autograd.grad(ref_grad_single.square().sum(), (single, gate, weight)),
            atol=atol,
            rtol=rtol,
        )

    def test_compile(self, cuda: torch.device) -> None:
        dtype = torch.bfloat16
        compiled = torch.compile(gated_pair_bias_attention, fullgraph=True, dynamic=True)
        atol, rtol = _TOLERANCE[dtype]
        for rows, cols in ((17, 19), (29, 23)):
            single, q, k, v, mask, bias, gate, weight = _dense_case(cuda, dtype, prefix=(2, 2), lengths=(rows, cols))
            gate_bias, output_bias = _projection_biases(gate, weight)
            actual = compiled(
                single,
                q,
                k,
                v,
                mask=mask,
                pair_bias=bias,
                gate_weight=gate,
                output_weight=weight,
                gate_bias=gate_bias,
                output_bias=output_bias,
            )
            expected = _reference(single, q, k, v, mask, bias, gate, weight, gate_bias, output_bias)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            _assert_vjp(actual, expected, (single, q, k, v, bias, gate, weight, gate_bias, output_bias), dtype)
