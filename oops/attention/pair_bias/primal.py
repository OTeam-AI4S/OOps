# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._C import _functorch
from torch._functorch.pyfunctorch import temporarily_pop_interpreter_stack

from ..gate.gate_attention_output import gate_attention_output
from .execution import _execute_pair_bias_attention
from .pair_bias_attention import pair_bias_attention


def _sym_min(left, right):
    if type(left) is int and type(right) is int:
        return left if left <= right else right
    return torch.sym_min(left, right)


def _sym_max(left, right):
    if type(left) is int and type(right) is int:
        return left if left >= right else right
    return torch.sym_max(left, right)


def _nonunit_extent(size):
    return _sym_min(1, _sym_max(size - 1, 1 - size))


def _mask_group_axis(mask: Tensor, axis: int) -> int:
    return mask.dim() - 4 if mask.dim() > 5 else axis


def _primal_attention(query, key, value, mask, pair_bias, *, scale, level, skip_values=False):
    def unwrap(operand):
        if operand is None:
            return None
        if isinstance(operand, NestedTensor):
            values = operand.values()
            primal = _functorch._unwrap_for_grad(values, level)
            return operand if primal is values else operand.packed_like(primal)
        return _functorch._unwrap_for_grad(operand, level)

    # Only the validated attention's current JVP layer must be absent during Triton allocation.
    with temporarily_pop_interpreter_stack():
        primals = tuple(unwrap(operand) for operand in (query, key, value, mask, pair_bias))
        return _execute_pair_bias_attention(*primals, scale, skip_values=skip_values)


def _gated_output(operands, scale, output_bias=None, *, attention=pair_bias_attention):
    single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias = operands
    result = attention(query, key, value, mask=mask, pair_bias=bias, scale=scale)
    return gate_attention_output(
        result,
        single,
        gate_weight=gate_weight,
        output_weight=output_weight,
        gate_bias=gate_bias,
        output_bias=output_bias,
    )
