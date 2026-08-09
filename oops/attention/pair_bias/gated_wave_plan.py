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

from math import prod

import torch
from torch import Tensor

from oops.attention._layout import attention_copy_shape, compact_attention_view
from oops.attention.flash.triton import (
    AttentionAdmissionKey,
    PreparedAttention,
    attention_admission_key,
    prepare_attention,
    prepare_attention_mask,
    run_attention_forward,
)
from oops.runtime import HALF_DTYPES, MetadataCache

from ..gate.triton import triton_gate_wave_forward
from .primal import _mask_group_axis, _nonunit_extent, _sym_max, _sym_min
from .triton.generic import _PAIR_BIAS_BACKEND

_GATED_ACTIVATION_BUDGET = 512 << 20


def _gated_wave_size(operands, axis: int, bias_grad: bool, *, needs=None) -> int:
    single, query, key, value, mask, bias, gate_weight, output_weight, _ = operands
    tensors = (single, query, key, value, bias, gate_weight, output_weight)
    channels = query.shape[-3] * query.shape[-1]
    batch = query.shape[0] if query.dim() == 5 else 1
    rows = batch * query.shape[-2]
    element_size = max(4, *(t.element_size() for t in tensors))
    activation_bytes = rows * (3 * channels + output_weight.shape[0]) * element_size
    need_single = single.requires_grad if needs is None else needs[0]
    need_key = key.requires_grad if needs is None else needs[2]
    need_value = value.requires_grad if needs is None else needs[3]
    activation_bytes += rows * single.shape[-1] * single.element_size() if need_single else 0
    activation_bytes += (int(need_key) + int(need_value)) * batch * key.shape[-2] * channels * element_size
    score_bias_vjp = int(bias_grad) * _nonunit_extent(bias.shape[-1])
    bias_bytes = score_bias_vjp * bias.element_size() * bias.numel() // _sym_max(1, bias.shape[axis])
    shared_bias = 1 - _nonunit_extent(bias.shape[axis])
    fixed_bytes = shared_bias * bias_bytes
    wave_bytes = activation_bytes + (1 - shared_bias) * bias_bytes
    bias_copy = prod(attention_copy_shape(bias))
    if bias.dtype in HALF_DTYPES:
        fixed_bytes += shared_bias * score_bias_vjp * bias_copy * torch.float32.itemsize
    if mask is not None:
        copy_shape = attention_copy_shape(mask)
        mask_groups = copy_shape[_mask_group_axis(mask, axis)]
        mask_bytes = torch.int16.itemsize * prod(copy_shape) // _sym_max(mask_groups, 1)
        shared_mask = 1 - _nonunit_extent(mask_groups)
        fixed_bytes += shared_mask * mask_bytes
        wave_bytes += (1 - shared_mask) * mask_bytes
    return _sym_max(1, (_GATED_ACTIVATION_BUDGET - fixed_bytes) // _sym_max(wave_bytes, 1))


def _gated_wave_inputs(operands, axis, start, count):
    if start == 0 and count == operands[1].shape[axis]:
        return operands

    def narrow(tensor, dim):
        return tensor if tensor.shape[dim] == 1 else tensor.narrow(dim, start, count)

    mask = operands[4]
    return (
        *(narrow(tensor, axis) for tensor in operands[:4]),
        None if mask is None else narrow(mask, _mask_group_axis(mask, axis)),
        narrow(operands[5], axis),
        *operands[6:],
    )


def _retained_groups(groups, wave):
    one_wave = _sym_min(1, _sym_max(0, wave - groups + 1))
    tail = _sym_min(wave // 2, _sym_max(1, groups % wave))
    return one_wave * groups + (1 - one_wave) * tail


def _wave_plan(operands, needs):
    query = operands[1]
    axis = query.dim() - 4
    groups = query.shape[axis]
    wave = _gated_wave_size(operands, axis, needs[5], needs=needs)
    multiple = groups > wave
    retain = _retained_groups(groups, wave)
    replay = wave - retain if multiple else wave
    return axis, groups, replay, retain


def _wave_intervals(groups, replay, retain):
    remaining = groups - retain
    for start in range(0, remaining, replay):
        yield start, min(replay, remaining - start), False
    if retain:
        yield remaining, retain, True


def _wave_bias(operands, axis, needs, multiple):
    bias = operands[5]
    if multiple and bias.shape[axis] == 1 and needs[5] and bias.shape[-1] != 1 and bias.dtype in HALF_DTYPES:
        view = compact_attention_view(bias)
        wide_bias = view.float()
        return wide_bias if view is bias else wide_bias.expand(bias.shape)
    return bias


def _prepare_shared_wave_operands(operands, axis, needs, multiple):
    if not multiple:
        return operands, False
    mask = operands[4]
    mask_prepared = mask is not None and mask.shape[_mask_group_axis(mask, axis)] == 1
    if mask_prepared:
        mask = prepare_attention_mask(mask)
    bias = _wave_bias(operands, axis, needs, multiple)
    return (*operands[:4], mask, bias, *operands[6:]), mask_prepared


def _gate_vjp_needs(needs):
    need_scores = any(needs[index] for index in (1, 2, 5))
    need_gate_gradient = needs[0] or needs[6] or needs[8]
    need_attention = need_scores or needs[3]
    return need_attention, need_attention or need_gate_gradient, need_scores or need_gate_gradient


_WAVE_PREPARED_ATTENTIONS: MetadataCache[AttentionAdmissionKey, PreparedAttention] = MetadataCache()


def _prepare_wave_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    precision: str,
) -> PreparedAttention | None:
    if query.numel() == 0 or key.numel() == 0:
        return None
    for tensor in (query, key, value, mask, bias):
        if tensor is not None and (tensor.is_neg() or tensor.is_conj()):
            return None
    key_metadata = attention_admission_key((query, key, value, mask, bias), precision=precision)
    prepared = _WAVE_PREPARED_ATTENTIONS.get(key_metadata)
    if prepared is not None:
        return prepared
    prepared = prepare_attention(_PAIR_BIAS_BACKEND, query, key, value, mask, bias, precision=precision)
    return None if prepared is None else _WAVE_PREPARED_ATTENTIONS.store(key_metadata, prepared)


def _prepare_wave(
    operands,
    scale,
    axis,
    needs,
    multiple,
    *,
    proj_dtype: torch.dtype,
    att_precision: str,
    proj_precision: str,
    mask_prepared: bool,
    need_product: bool = True,
    retain_intermediates: bool = True,
):
    need_attention, need_gate, need_raw = _gate_vjp_needs(needs)
    need_attention = need_attention and retain_intermediates
    need_gate = need_gate and retain_intermediates
    need_raw = need_raw and retain_intermediates
    single, query, key, value, mask, _, gate_weight, _, gate_bias = operands
    if mask is not None and not mask_prepared:
        mask = prepare_attention_mask(mask)
    bias = _wave_bias(operands, axis, needs, multiple)
    prepared = _prepare_wave_attention(query, key, value, mask, bias, att_precision)
    raw, lse, _ = run_attention_forward(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        bias,
        scale=scale,
        precision=att_precision,
        write_lse=need_attention,
        keep_float32_output=need_attention or need_raw,
        prepared=prepared,
    )
    product, logits = triton_gate_wave_forward(
        raw,
        single,
        gate_weight,
        gate_bias,
        proj_dtype=proj_dtype,
        precision=proj_precision,
        att_dtype=query.dtype,
        need_product=need_product,
        need_logits=need_gate,
    )
    return raw if need_raw else None, lse, logits if need_gate else None, product


def _cache_tensors(single, query, gate_weight, proj_dtype: torch.dtype, axis: int, extent: int, needs):
    need_attention, need_gate, need_raw = _gate_vjp_needs(needs)
    need_product = bool(needs[7])
    query_shape, single_shape = list(query.shape), list(single.shape)
    query_shape[axis] = single_shape[axis] = extent
    gate_shape = (*single_shape[:-1], gate_weight.shape[0])
    return (
        torch.empty(query_shape if need_raw else (0,), device=query.device, dtype=torch.float32),
        torch.empty(query_shape[:-1] if need_attention else (0,), device=query.device, dtype=torch.int64),
        torch.empty(gate_shape if need_gate else (0,), device=single.device, dtype=proj_dtype),
        torch.empty(gate_shape if need_product else (0,), device=single.device, dtype=proj_dtype),
    )
