# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.nn import functional as F

from oops import float32_dot_precision, gate_attention_output

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_TOLERANCE = {
    torch.float64: (1e-12, 1e-12),
    torch.float32: (2e-3, 2e-3),
    torch.float16: (3e-2, 3e-2),
    torch.bfloat16: (6e-2, 6e-2),
}


def _reference(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
) -> Tensor:
    *prefix, heads, length, head_size = attention.shape
    flat = attention.transpose(-3, -2).reshape(*prefix, length, heads * head_size)
    return F.linear(torch.sigmoid(F.linear(single, gate_weight, gate_bias)) * flat, output_weight, output_bias)


def _biases(gate_weight: Tensor, output_weight: Tensor) -> dict[str, Tensor]:
    return {
        "gate_bias": gate_weight.new_empty(gate_weight.shape[0]).normal_().requires_grad_(),
        "output_bias": output_weight.new_empty(output_weight.shape[0]).normal_().requires_grad_(),
    }


def _dense_case(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    layout: str = "batched",
    rows: int = 37,
    head_size: int = 16,
    master_weights: bool = False,
    requires_grad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    torch.manual_seed(71)
    prefix: tuple[int, ...] = (2, 3) if layout == "prefixed" else () if layout == "unbatched" else (2,)
    weight_dtype = torch.float32 if master_weights else dtype
    width = 4 * head_size
    attention = torch.randn((*prefix, 4, rows, head_size), device=device, dtype=dtype, requires_grad=requires_grad)
    single = torch.randn((*prefix, rows, 48), device=device, dtype=dtype, requires_grad=requires_grad)
    gate_weight = (torch.randn(width, 48, device=device, dtype=weight_dtype) / (48**0.5)).requires_grad_(requires_grad)
    output_weight = (torch.randn((31, width), device=device, dtype=weight_dtype) / 8.0).requires_grad_(requires_grad)
    return attention, single, gate_weight, output_weight


def _nested_case(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    variant: str = "implicit",
    lengths: tuple[int, ...] = (3, 0, 5),
) -> tuple[NestedTensor, NestedTensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    torch.manual_seed(72)
    if variant == "reordered":
        lengths = (3, 2, 4)
        att_template = NestedTensor([torch.empty(2, 2, n, 4) for n in lengths], ragged_dims=(0, 2))
        s_template = NestedTensor([torch.empty(2, n, 5) for n in lengths], ragged_dims=(1, 0))
    elif variant == "sampled":
        att_template = NestedTensor([torch.empty(3, 2, n, 4) for n in lengths], ragged_dims=(2,))
        s_template = NestedTensor([torch.empty(3, n, 5) for n in lengths], ragged_dims=(1,))
    else:
        att_template = NestedTensor([torch.empty(2, n, 4) for n in lengths], ragged_dims=(1,))
        s_template = NestedTensor([torch.empty(n, 5) for n in lengths], ragged_dims=(0,))

    att_raw = torch.randn(att_template.values().shape, device=device, dtype=dtype, requires_grad=True)
    s_raw = torch.randn(s_template.values().shape, device=device, dtype=dtype, requires_grad=True)
    gate_weight = torch.randn((8, 5), device=device, dtype=dtype, requires_grad=True)
    output_weight = torch.randn((7, 8), device=device, dtype=dtype, requires_grad=True)
    return (
        att_template.packed_like(att_raw),
        s_template.packed_like(s_raw),
        gate_weight,
        output_weight,
        (att_raw, s_raw, gate_weight, output_weight),
    )


class TestGateAttentionOutput:
    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("layout", ("batched", "prefixed", "unbatched", "cpu"))
    def test_dense(self, request: pytest.FixtureRequest, dtype: torch.dtype, layout: str) -> None:
        device: torch.device | str = "cpu" if layout == "cpu" else request.getfixturevalue("cuda")
        attention, single, gate, weight = _dense_case(device, dtype, layout="batched" if layout == "cpu" else layout)
        leaves = (attention, single, gate, weight)

        actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight)
        expected = _reference(attention, single, gate, weight)
        atol, rtol = _TOLERANCE[dtype]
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

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize(
        ("selected", "rows", "head_size"),
        [("gate_bias", 7, 16), ("output_bias", 7, 16), ("both", 0, 16), ("both", 7, 0)],
        ids=["gate", "output", "empty-rows", "empty-heads"],
    )
    def test_bias_gradients(self, device: torch.device, selected: str, rows: int, head_size: int) -> None:
        attention, single, gate, weight = _dense_case(
            device, torch.float32, rows=rows, head_size=head_size, requires_grad=False
        )
        biases = _biases(gate, weight)
        if selected != "both":
            biases = {selected: biases[selected]}
        actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight, **biases)
        expected = _reference(attention, single, gate, weight, **biases)
        upstream = torch.randn_like(actual)
        leaves = tuple(biases.values())
        atol, rtol = _TOLERANCE[torch.float32]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            torch.autograd.grad(actual, leaves, upstream),
            torch.autograd.grad(expected, leaves, upstream),
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("variant", ("implicit", "sampled", "reordered"))
    def test_nested(self, cuda: torch.device, dtype: torch.dtype, variant: str) -> None:
        attention, single, gate, weight, raw_leaves = _nested_case(cuda, dtype, variant=variant)
        biases = _biases(gate, weight) if variant == "sampled" else {}
        leaves = (*raw_leaves, *biases.values())
        actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight, **biases)
        assert isinstance(actual, NestedTensor)
        assert actual.batch_first == single.batch_first and actual.ragged_dims == single.ragged_dims

        expected_parts = tuple(
            _reference(a_i, s_i, gate, weight, **biases)
            for a_i, s_i in zip(attention.unbind(), single.unbind(), strict=True)
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual.unbind(), expected_parts, atol=atol, rtol=rtol)

        expected_values = NestedTensor(
            expected_parts, ragged_dims=single.ragged_dims, batch_first=single.batch_first
        ).values()
        upstream = torch.randn_like(actual.values())
        for got, want, leaf in zip(
            torch.autograd.grad(actual.values(), leaves, upstream),
            torch.autograd.grad(expected_values, leaves, upstream),
            leaves,
            strict=True,
        ):
            assert got.shape == leaf.shape and got.dtype == leaf.dtype
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("autocast", (True, False), ids=("autocast", "mixed-non-autocast"))
    def test_autocast(self, cuda: torch.device, dtype: torch.dtype, autocast: bool) -> None:
        if autocast:
            attention, single, gate, weight = _dense_case(cuda, dtype, master_weights=True)
            biases = _biases(gate, weight)
        else:
            att32, _, _, weight = _dense_case(cuda, torch.float32)
            _, single, gate, _ = _dense_case(cuda, dtype)
            attention = att32
            biases = {
                "gate_bias": gate.new_empty(gate.shape[0]).normal_().requires_grad_(),
                "output_bias": weight.new_empty(weight.shape[0]).normal_().requires_grad_(),
            }
        leaves = (attention, single, gate, weight, *biases.values())
        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight, **biases)
            expected = _reference(attention, single, gate, weight, **biases)

        assert actual.dtype == (dtype if autocast else torch.float32)
        atol, rtol = _TOLERANCE[dtype]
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

    @pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
    @pytest.mark.parametrize("strided", (False, True), ids=("contiguous", "transposed"))
    def test_retained_gradients(self, cuda: torch.device, dtype: torch.dtype, strided: bool) -> None:
        attention, single, gate, weight = _dense_case(cuda, dtype, rows=521, master_weights=True)
        if strided:
            gate = gate.mT.contiguous().mT
            weight = weight.mT.contiguous().mT
        leaves = (attention, single, gate, weight)
        with torch.autograd.graph.saved_tensors_hooks(torch.clone, lambda x: x), torch.autocast("cuda", dtype=dtype):
            actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight)
        with torch.autocast("cuda", dtype=dtype):
            expected = _reference(*leaves)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        for retain in (True, False):
            seed = torch.randn_like(actual.transpose(0, 1), memory_format=torch.contiguous_format)
            upstream = (seed * 0.1).transpose(0, 1)
            torch.testing.assert_close(
                torch.autograd.grad(actual, leaves, upstream, retain_graph=retain),
                torch.autograd.grad(expected, leaves, upstream, retain_graph=retain),
                atol=atol,
                rtol=rtol,
            )

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_jvp_and_higher_order(self, cuda: torch.device, dtype: torch.dtype) -> None:
        def project(attention, single, gate, weight, gate_bias, output_bias):
            return gate_attention_output(
                attention, single, gate_weight=gate, output_weight=weight, gate_bias=gate_bias, output_bias=output_bias
            )

        attention, single, gate, weight = _dense_case(cuda, dtype, rows=9)
        operands = (attention, single, gate, weight, *_biases(gate, weight).values())
        tangents = tuple(torch.randn_like(t) * 0.2 for t in operands)
        atol, rtol = _TOLERANCE[dtype]

        torch.testing.assert_close(
            torch.func.jvp(project, operands, tangents),
            torch.func.jvp(_reference, operands, tangents),
            atol=atol,
            rtol=rtol,
        )

        actual = project(*operands)
        expected = _reference(*operands)
        upstream = (torch.randn_like(actual) * 0.2).requires_grad_()
        first = torch.autograd.grad(actual, operands, upstream, create_graph=True)
        ref_first = torch.autograd.grad(expected, operands, upstream, create_graph=True)
        second_inputs = (*operands[:-1], upstream)
        second = torch.autograd.grad(torch.stack([t.square().sum() for t in first]).sum(), second_inputs)
        ref_second = torch.autograd.grad(torch.stack([t.square().sum() for t in ref_first]).sum(), second_inputs)
        for got, want in zip(first + second, ref_first + ref_second, strict=True):
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("mode", ("ieee", "tf32", "tf32x3"))
    def test_float32_dot_precision(self, cuda: torch.device, mode: str) -> None:
        attention, single, gate, weight = _dense_case(cuda, torch.float32, rows=23)
        biases = _biases(gate, weight)
        leaves = (attention, single, gate, weight, *biases.values())
        with float32_dot_precision(mode):
            actual = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight, **biases)
            expected = _reference(attention, single, gate, weight, **biases)
            upstream = torch.randn_like(actual)
            got_grads = torch.autograd.grad(actual, leaves, upstream)
        want_grads = torch.autograd.grad(expected, leaves, upstream)
        tol = (1e-2, 1e-2) if mode == "tf32" else _TOLERANCE[torch.float32]
        torch.testing.assert_close(actual, expected, atol=tol[0], rtol=tol[1])
        torch.testing.assert_close(got_grads, want_grads, atol=tol[0], rtol=tol[1])

    @torch.no_grad()
    def test_nested_lengths(self, cuda: torch.device) -> None:
        attention, single, gate, weight, _ = _nested_case(cuda, torch.bfloat16, lengths=(3, 4))
        compiled = torch.compile(gate_attention_output, fullgraph=True, dynamic=True)
        actual = compiled(attention, single, gate_weight=gate, output_weight=weight)
        expected = gate_attention_output(attention, single, gate_weight=gate, output_weight=weight)
        torch.testing.assert_close(actual.unbind(), expected.unbind())
        _, mismatched, *_ = _nested_case(cuda, torch.bfloat16, lengths=(4, 3))
        with pytest.raises(ValueError, match="lengths"):
            compiled(attention, mismatched, gate_weight=gate, output_weight=weight)

    def test_compile(self, cuda: torch.device) -> None:
        dtype = torch.float32
        compiled = torch.compile(gate_attention_output, fullgraph=True, dynamic=True)
        atol, rtol = _TOLERANCE[dtype]
        for rows in (17, 37):
            attention, single, gate, weight = _dense_case(cuda, dtype, rows=rows)
            biases = _biases(gate, weight)
            leaves = (attention, single, gate, weight, *biases.values())
            actual = compiled(attention, single, gate_weight=gate, output_weight=weight, **biases)
            expected = _reference(attention, single, gate, weight, **biases)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(
                torch.autograd.grad(actual, leaves, upstream),
                torch.autograd.grad(expected, leaves, upstream),
                atol=atol,
                rtol=rtol,
            )
