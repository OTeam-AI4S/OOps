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

from bisect import bisect_right
from functools import lru_cache
from typing import cast

import torch
from torch import Tensor

from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    resolve_neg_preserving_broadcast,
    triton_dot_precision,
    unsupported,
)
from oops.runtime.weight_gradient import dense_weight_gradient

from ..execution import (
    _accumulate_shared_gradient,
    _finish_shared_gradient,
    _keyed_average_values,
    _normalization_backward,
    _normalization_forward,
    _restore_average_values,
    _view_average_values,
)
from ..precision import _require_pair_weighted_average_native_matmul_state
from .dense_generic import _project_keyed_values
from .dispatch import _select_gate_output, _select_value_projection_rows
from .generic import (
    _bind_problem,
    _gate_output_backward,
    _merge_normalized_gradient,
    _segmented_softmax_backward,
    _softmax_weights,
    triton_strided_bmm,
)
from .packed_layout import _launch_layout
from .projection import ProjectionGradients

_PACKED_TILE_ELEMENTS = 1 << 24


_Wave = tuple[int, int, int, int]
_Topology = tuple[tuple[int, ...], ...]
_SampleSpan = tuple[int, int]


@lru_cache(maxsize=128)
def _sequence_waves(sizes: _Topology, row_budget: int) -> tuple[_Wave, ...]:
    waves = []
    row = sequence = start_row = start_sequence = 0
    for depth, tokens, _channels in sizes:
        if row > start_row:
            waves.append((start_row, row, start_sequence, sequence))
            start_row, start_sequence = row, sequence
        if tokens == 0:
            sequence += depth
            continue
        remaining = depth
        while remaining:
            available = row_budget - (row - start_row)
            if row > start_row and available < tokens:
                waves.append((start_row, row, start_sequence, sequence))
                start_row, start_sequence = row, sequence
                available = row_budget
            take = min(remaining, max(1, available // tokens))
            row += take * tokens
            sequence += take
            remaining -= take
    if row > start_row:
        waves.append((start_row, row, start_sequence, sequence))
    return tuple(waves)


def _waves(msa: Tensor, sizes: Tensor, width: int) -> tuple[tuple[_Wave, ...], _Topology]:
    row_budget = max(1, _PACKED_TILE_ELEMENTS // max(msa.shape[1], width))
    topology = tuple(tuple(int(size) for size in row) for row in sizes.tolist())
    waves = _sequence_waves(topology, row_budget)
    if not waves or waves[-1][1] != msa.shape[0]:
        raise ValueError("pair_weighted_average packed MSA rows disagree with element sizes")
    return waves, topology


@lru_cache(maxsize=128)
def _sample_spans(topology: _Topology, waves: tuple[_Wave, ...]) -> tuple[_SampleSpan, ...]:
    row_ends: list[int] = []
    samples: list[_SampleSpan] = []
    rows = cells = 0
    for depth, tokens, _channels in topology:
        if depth and tokens:
            rows += depth * tokens
            row_ends.append(rows)
            samples.append((cells, tokens))
        cells += tokens * tokens
    return tuple(samples[bisect_right(row_ends, start)] for start, _, _, _ in waves)


def _wave_storage(
    values: Tensor,
    wave: _Wave,
    metadata: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    groups: int = 1,
    msa_order: str = "token",
    destination: Tensor | None = None,
) -> Tensor:
    start, stop, _, _ = wave
    channels = values.shape[-1]
    output = values.new_empty((stop - start, channels)) if destination is None else destination
    _launch_layout(values, output, *metadata[:3], start, stop - start, groups, msa_order, destination is not None)
    return output


def _wave_probabilities(probabilities: Tensor, span: _SampleSpan, heads: int) -> Tensor:
    cell, tokens = span
    return probabilities[cell : cell + tokens * tokens].view(tokens, tokens, heads).permute(2, 0, 1)


def _recompute_packed_projection(
    normalized: Tensor,
    value_weight: Tensor,
    prob_3d: Tensor,
    heads: int,
    tokens: int,
    coordinate_projection: tuple[int, int, int],
    input_precision: str,
    *,
    need_keyed_values: bool,
    need_averaged: bool,
    preserve_layout: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    if not (need_keyed_values or need_averaged):
        return None, None
    rows, channels = normalized.shape
    seqs = rows // tokens
    normalized_4d = normalized.view(1, seqs, tokens, channels)
    keyed, layout = _project_keyed_values(
        normalized_4d,
        value_weight,
        prob_3d.unsqueeze(0),
        heads,
        coordinate_projection,
        input_precision,
    )
    if not need_averaged:
        return keyed, None
    averaged_keyed = triton_strided_bmm(prob_3d, keyed, precision=input_precision)
    kept_keyed = keyed if need_keyed_values else None
    if preserve_layout:
        averaged_out = _view_average_values(averaged_keyed, layout)
    else:
        averaged_out = _restore_average_values(averaged_keyed, layout).reshape(rows, value_weight.shape[0])
    return kept_keyed, averaged_out


def _run_packed_forward(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    msa_order: str,
    groups: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    with cuda_device_context(msa.device):
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        if mask is not None and mask.numel() != logits.shape[0]:
            raise unsupported("pair_weighted_average", "requires matching packed mask and pair-logit lengths")
        if msa.shape[0] == 0 or value_weight.shape[0] == 0:
            return torch.zeros((msa.shape[0], output_weight.shape[0]), device=msa.device, dtype=logits.dtype)
        msa, norm_weight, norm_bias, logits, value_weight, gate_weight, output_weight = (
            resolve_neg_preserving_broadcast(value)
            for value in (msa, norm_weight, norm_bias, logits, value_weight, gate_weight, output_weight)
        )
        waves, topology = _waves(msa, msa_sizes_cpu, value_weight.shape[0])
        problem = _bind_problem(
            msa,
            logits,
            value_weight,
            num_heads,
            pair_row_offsets,
            input_precision,
            static_groups=groups,
        )
        probabilities = _softmax_weights(
            logits,
            mask,
            pair_row_offsets,
            pair_cell_offsets,
            problem,
            out_dtype=value_weight.dtype,
            mask_value=mask_value,
            additive_mask=additive_mask,
            mask_in_projection_dtype=mask_in_projection_dtype,
        )
        output = torch.empty((msa.shape[0], output_weight.shape[0]), device=msa.device, dtype=value_weight.dtype)
        target = cuda_device_caps(msa.device)
        gate_output, use_average_view = _select_gate_output(target, value_weight.dtype)
        coordinate_projection = _select_value_projection_rows(target, value_weight.dtype)
        metadata = (msa_outer_offsets, msa_packed_offsets, pair_row_offsets, pair_cell_offsets)
        spans = _sample_spans(topology, waves)
        reorder = msa_order == "token" or msa_order == "transposed" or groups > 1
        for wave, span in zip(waves, spans, strict=True):
            start, stop, _, _ = wave
            _, tokens = span
            rows = stop - start
            seqs = rows // tokens
            msa_tile = (
                _wave_storage(msa, wave, metadata, groups=groups, msa_order=msa_order) if reorder else msa[start:stop]
            )
            normalized = _normalization_forward(msa_tile, norm_weight, norm_bias, eps, value_weight.dtype)
            prob_3d = _wave_probabilities(probabilities, span, num_heads)
            _, averaged = _recompute_packed_projection(
                normalized,
                value_weight,
                prob_3d,
                num_heads,
                tokens,
                coordinate_projection,
                input_precision,
                need_keyed_values=False,
                need_averaged=True,
                preserve_layout=use_average_view,
            )
            assert averaged is not None
            destination = None if reorder else output[start:stop].view(1, seqs, tokens, output_weight.shape[0])
            update = gate_output(
                normalized.view(1, seqs, tokens, normalized.shape[1]),
                averaged,
                gate_weight,
                output_weight,
                input_precision,
                destination,
            ).reshape(rows, output_weight.shape[0])
            if reorder:
                _wave_storage(update, wave, metadata, groups=groups, msa_order=msa_order, destination=output)
            del normalized, averaged, update, msa_tile
        return output


def _run_packed_backward(
    upstream: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    msa_order: str,
    groups: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(msa.device):
        if msa.shape[0] == 0 or value_weight.shape[0] == 0:
            return (
                torch.zeros(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None,
                torch.zeros_like(norm_weight) if need_norm_weight else None,
                torch.zeros_like(norm_bias) if need_norm_bias else None,
                torch.zeros_like(logits) if need_logits else None,
                (
                    torch.zeros(value_weight.shape, device=value_weight.device, dtype=value_weight.dtype)
                    if need_value_weight
                    else None
                ),
                (
                    torch.zeros(gate_weight.shape, device=gate_weight.device, dtype=gate_weight.dtype)
                    if need_gate_weight
                    else None
                ),
                (
                    torch.zeros(output_weight.shape, device=output_weight.device, dtype=output_weight.dtype)
                    if need_output_weight
                    else None
                ),
            )
        msa_outer_offsets = msa_outer_offsets.resolve_neg().contiguous()
        msa_packed_offsets = msa_packed_offsets.resolve_neg().contiguous()
        pair_row_offsets = pair_row_offsets.resolve_neg().contiguous()
        pair_cell_offsets = pair_cell_offsets.resolve_neg().contiguous()
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        fp32_precision = triton_dot_precision(torch.float32, None, native_matmul_state)
        upstream = resolve_neg_preserving_broadcast(upstream)
        need_normalized = need_msa or need_norm_weight or need_norm_bias
        need_recomputed_average = need_normalized or need_gate_weight or need_output_weight
        need_values = need_normalized or need_value_weight
        need_average = need_values or need_logits
        msa, norm_weight, norm_bias, logits, value_weight, gate_weight, output_weight = (
            resolve_neg_preserving_broadcast(value)
            for value in (msa, norm_weight, norm_bias, logits, value_weight, gate_weight, output_weight)
        )
        waves, topology = _waves(msa, msa_sizes_cpu, value_weight.shape[0])
        problem = _bind_problem(
            msa,
            logits,
            value_weight,
            num_heads,
            pair_row_offsets,
            input_precision,
            static_groups=groups,
        )
        probabilities = _softmax_weights(
            logits,
            mask,
            pair_row_offsets,
            pair_cell_offsets,
            problem,
            out_dtype=torch.float32 if need_logits else value_weight.dtype,
            mask_value=mask_value,
            additive_mask=additive_mask,
            mask_in_projection_dtype=mask_in_projection_dtype,
        )
        probabilities = (probabilities.resolve_neg() if probabilities.is_neg() else probabilities).contiguous()
        rounded_probabilities = (
            probabilities.to(value_weight.dtype) if need_values or need_recomputed_average else probabilities
        )
        grad_probabilities = torch.zeros_like(probabilities) if need_logits else None
        grad_msa = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None
        grad_norm_weight: Tensor | None = None
        grad_norm_bias: Tensor | None = None
        projection_gradients = ProjectionGradients(
            (value_weight, gate_weight, output_weight),
            (need_value_weight, need_gate_weight, need_output_weight),
            len(waves) != 1,
        )
        target = cuda_device_caps(msa.device)
        coordinate_projection = _select_value_projection_rows(target, value_weight.dtype)
        metadata = (msa_outer_offsets, msa_packed_offsets, pair_row_offsets, pair_cell_offsets)
        spans = _sample_spans(topology, waves)
        reorder = msa_order == "token" or msa_order == "transposed" or groups > 1
        width = value_weight.shape[0]
        head_size = width // num_heads

        for wave, span in zip(waves, spans, strict=True):
            start, stop, _, _ = wave
            _, tokens = span
            rows = stop - start
            seqs = rows // tokens
            msa_tile = (
                _wave_storage(msa, wave, metadata, groups=groups, msa_order=msa_order) if reorder else msa[start:stop]
            )
            upstream_tile = (
                _wave_storage(upstream, wave, metadata, groups=groups, msa_order=msa_order)
                if reorder
                else upstream[start:stop]
            )
            destination = None if grad_msa is None or reorder else grad_msa[start:stop]
            normalized = _normalization_forward(
                msa_tile,
                norm_weight,
                norm_bias,
                eps,
                value_weight.dtype,
                destination=destination,
            )
            prob_3d = _wave_probabilities(rounded_probabilities, span, num_heads)
            keyed, averaged = _recompute_packed_projection(
                normalized,
                value_weight,
                prob_3d,
                num_heads,
                tokens,
                coordinate_projection,
                input_precision,
                need_keyed_values=need_logits,
                need_averaged=need_recomputed_average,
                preserve_layout=False,
            )
            gate_input, grad_averaged, gate_contribution, output_contribution = _gate_output_backward(
                upstream_tile,
                normalized,
                averaged,
                gate_weight,
                output_weight,
                input_precision,
                fp32_precision,
                need_grad_normalized=need_normalized,
                need_grad_averaged=need_average,
                need_grad_gate_weight=need_gate_weight,
                need_upstream_weight=need_output_weight,
            )
            del averaged
            grad_normalized = gate_input
            value_contribution = None
            if need_average:
                assert grad_averaged is not None
                grad_averaged_5d = grad_averaged.reshape(1, seqs, tokens, num_heads, head_size)
                incoming, value_layout = _keyed_average_values(grad_averaged_5d, (1,), tokens)
                if need_logits:
                    assert keyed is not None and grad_probabilities is not None
                    wave_grad_prob = _wave_probabilities(grad_probabilities, span, num_heads)
                    triton_strided_bmm(
                        incoming,
                        keyed.mT,
                        out=wave_grad_prob,
                        precision=input_precision,
                        accumulate=True,
                    )
                if need_values:
                    grad_keyed = triton_strided_bmm(
                        prob_3d.transpose(-1, -2),
                        incoming,
                        precision=input_precision,
                    )
                    grad_rows = _restore_average_values(grad_keyed, value_layout).reshape(rows, width)
                    if need_value_weight:
                        value_contribution = dense_weight_gradient(
                            grad_rows,
                            normalized,
                            input_precision=input_precision,
                        )
                    if need_normalized:
                        assert grad_normalized is not None
                        triton_strided_bmm(grad_rows, value_weight, out=normalized, precision=input_precision)
                        grad_normalized = _merge_normalized_gradient(grad_normalized, normalized)
                    del grad_keyed, grad_rows
                del incoming
            projection_gradients.add(value_contribution, gate_contribution, output_contribution)
            del keyed, grad_averaged, gate_input, value_contribution, gate_contribution, output_contribution, normalized

            if need_normalized:
                assert grad_normalized is not None
                if reorder and grad_msa is not None:
                    destination = torch.empty_like(msa_tile)
                norm_grads = _normalization_backward(
                    grad_normalized.to(msa.dtype),
                    msa_tile,
                    norm_weight,
                    norm_bias,
                    eps,
                    destination,
                    need_norm_weight,
                    need_norm_bias,
                )
                if destination is not None and norm_grads[0] is not destination:
                    destination.copy_(cast(Tensor, norm_grads[0]))
                if destination is not None and reorder:
                    _wave_storage(destination, wave, metadata, groups=groups, msa_order=msa_order, destination=grad_msa)
                grad_norm_weight = _accumulate_shared_gradient(grad_norm_weight, norm_grads[1])
                grad_norm_bias = _accumulate_shared_gradient(grad_norm_bias, norm_grads[2])
                del norm_grads
            del grad_normalized, msa_tile, upstream_tile

        grad_norm_weight = _finish_shared_gradient(grad_norm_weight, norm_weight, need_norm_weight)
        grad_norm_bias = _finish_shared_gradient(grad_norm_bias, norm_bias, need_norm_bias)
        grad_logits = (
            _segmented_softmax_backward(
                probabilities,
                grad_probabilities,
                logits,
                None if additive_mask else mask,
                pair_row_offsets,
                pair_cell_offsets,
                problem,
            )
            if grad_probabilities is not None
            else None
        )
        return (
            grad_msa,
            None if grad_norm_weight is None else grad_norm_weight.to(norm_weight.dtype),
            None if grad_norm_bias is None else grad_norm_bias.to(norm_bias.dtype),
            grad_logits,
            *projection_gradients.finish(),
        )
