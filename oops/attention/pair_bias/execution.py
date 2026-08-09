# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from danling.tensors import NestedTensor
from torch import Tensor
from torch.autograd import forward_ad

from .dense import _pair_bias_attention_dense
from .nested import (
    _pair_bias_attention_nested,
    _pair_bias_attention_nested_prefix,
    _pair_bias_attention_rectangular,
)


def _attention_primals(query, key, value, pair_bias):
    primals = query, key, value, pair_bias
    if forward_ad._current_level >= 0 and isinstance(query, NestedTensor):
        return tuple(operand.values() if isinstance(operand, NestedTensor) else operand for operand in primals)
    return primals


def _execute_pair_bias_attention(query, key, value, mask, pair_bias, scale, *, skip_values: bool = False):
    if isinstance(query, NestedTensor):
        values = _nested_pair_bias_attention_values(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
        return query.packed_like(values)
    if isinstance(key, NestedTensor) or isinstance(value, NestedTensor):
        raise ValueError("pair_bias_attention query, key, and value must all use NestedTensor")
    if isinstance(mask, NestedTensor) or isinstance(pair_bias, NestedTensor):
        raise ValueError("pair_bias_attention dense query/key/value cannot use NestedTensor mask or pair_bias")
    return _pair_bias_attention_dense(query, key, value, mask, pair_bias, scale, skip_values=skip_values)


def _nested_pair_bias_attention_values(query, key, value, mask, pair_bias, scale, *, skip_values: bool) -> Tensor:
    if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
        raise ValueError("pair_bias_attention query, key, and value must all use NestedTensor")
    if mask is not None and not isinstance(mask, NestedTensor):
        raise ValueError("pair_bias_attention nested query/key/value require a NestedTensor mask")
    if pair_bias is not None and not isinstance(pair_bias, NestedTensor):
        raise ValueError("pair_bias_attention nested query/key/value require a NestedTensor pair_bias")
    rectangular = (
        query.ragged_dims == ()
        and key.ragged_dims == ()
        and value.ragged_dims == ()
        and (mask is None or mask.ragged_dims == ())
        and (pair_bias is None or pair_bias.ragged_dims == ())
    )
    if rectangular:
        return _pair_bias_attention_rectangular(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
    if query.ndim > 5:
        return _pair_bias_attention_nested_prefix(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
    return _pair_bias_attention_nested(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
