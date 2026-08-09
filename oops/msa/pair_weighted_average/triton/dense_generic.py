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

import math
from collections.abc import Iterator
from itertools import product
from typing import cast

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    can_collapse_as_view,
    cuda_device_caps,
    cuda_device_context,
    triton_dot_precision,
)
from oops.runtime.weight_gradient import dense_weight_gradient

from ..execution import (
    _accumulate_shared_gradient,
    _can_view_keyed_average,
    _finish_shared_gradient,
    _keyed_average_values,
    _normalization_backward,
    _normalization_forward,
    _restore_average_values,
    _view_average_values,
)
from ..layout import _broadcast_prefix, _resolve_average_layout
from ..precision import _require_pair_weighted_average_native_matmul_state
from .dispatch import _select_gate_output, _select_value_projection_rows
from .generic import (
    _dense_softmax_backward,
    _gate_output_products,
    _merge_normalized_gradient,
    _project_rows,
    triton_strided_bmm,
    weighted_average_softmax_weights,
)
from .profiles import _dense_average_layout_config, dense_tile_elements
from .projection import ProjectionGradients


def _prefix_tiling(
    msa: Tensor, logits: Tensor, mask: Tensor | None, width: int, budget: int, storage_tokens: int
) -> tuple[int, int]:
    prefix = tuple(msa.shape[:-3])
    probability_prefix = _broadcast_prefix(tuple(logits.shape[:-3]), () if mask is None else tuple(mask.shape[:-2]))
    probability_prefix = (1,) * (len(prefix) - len(probability_prefix)) + probability_prefix
    msa_limit = max(1, budget // (storage_tokens * max(msa.shape[-1], width)))
    probability_limit = max(1, budget // (storage_tokens * storage_tokens * logits.shape[-1]))
    msa_suffix = probability_suffix = 1
    for axis in range(len(prefix) - 1, -1, -1):
        span = msa_limit // msa_suffix
        if probability_prefix[axis] != 1:
            span = min(span, probability_limit // probability_suffix)
        if prefix[axis] > span:
            return axis, span
        msa_suffix *= prefix[axis]
        probability_suffix *= probability_prefix[axis]
    return -1, 1


def _prefix_tiles(prefix: tuple[int, ...], axis: int, span: int) -> Iterator[tuple[slice, ...]]:
    if axis == -1:
        yield ()
    else:
        trailing = (slice(None),) * (len(prefix) - axis - 1)
        for leading in product(*(range(size) for size in prefix[:axis])):
            leading_slices = tuple(slice(index, index + 1) for index in leading)
            for start in range(0, prefix[axis], span):
                yield (*leading_slices, slice(start, min(start + span, prefix[axis])), *trailing)


def _operand_tile(tensor: Tensor, indices: tuple[slice, ...], tail: int) -> tuple[slice, ...]:
    prefix = tensor.shape[:-tail]
    if not prefix or not indices:
        return ()
    return tuple(
        slice(None) if size == 1 else index for size, index in zip(prefix, indices[-len(prefix) :], strict=True)
    )


def _sequence_tile_size(
    msa: Tensor,
    width: int,
    tile_elements: int,
    storage_tokens: int,
    *,
    head_degree: int | None = None,
) -> int:
    batch = math.prod(msa.shape[:-3])
    seqs, _, channels = msa.shape[-3:]
    elements_per_sequence = batch * storage_tokens * max(channels, width)
    tile = min(seqs, max(1, tile_elements // elements_per_sequence))
    if head_degree is None or tile == seqs:
        return tile
    alignment = 16 // math.gcd(head_degree, 16)
    aligned = tile - tile % alignment
    return aligned if aligned and _ceil_div(seqs, aligned) == _ceil_div(seqs, tile) else tile


def _project_keyed_values(
    normalized: Tensor,
    weight: Tensor,
    probabilities: Tensor,
    heads: int,
    row_tiles: tuple[int, int, int],
    input_precision: str,
) -> tuple[Tensor, tuple[tuple[int, ...], tuple[int, ...]]]:
    rows = normalized.view(-1, normalized.shape[-1])
    row_capacity, _, coordinate_sequences = row_tiles
    logical_tokens = normalized.shape[-2]
    storage_tokens = probabilities.shape[-1]
    degree = weight.shape[0] // heads
    prefix = tuple(probabilities.shape[:-3])
    _, shape, physical_layout = _resolve_average_layout((*normalized.shape[:-2], storage_tokens, heads, degree), prefix)
    logical_layout = physical_layout
    if logical_tokens != storage_tokens:
        _, _, logical_layout = _resolve_average_layout((*normalized.shape[:-2], logical_tokens, heads, degree), prefix)
    keyed = torch.empty(shape, device=normalized.device, dtype=normalized.dtype)
    layout_view = _view_average_values(keyed, physical_layout)
    _project_rows(
        rows,
        weight,
        keyed,
        input_precision,
        apply_gate=False,
        block_rows=row_capacity,
        coordinate_sequences=coordinate_sequences,
        average=layout_view,
        output_keyed=True,
        logical_tokens=logical_tokens,
    )
    return keyed, logical_layout


def _recompute_projection(
    normalized: Tensor,
    value_weight: Tensor,
    probabilities: Tensor,
    num_heads: int,
    input_precision: str,
    coordinate_projection: tuple[int, int, int],
    *,
    need_keyed_values: bool,
    need_averaged: bool = True,
    preserve_layout: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    if not (need_keyed_values or need_averaged):
        return None, None
    tokens = probabilities.shape[-1]
    keyed, layout = _project_keyed_values(
        normalized, value_weight, probabilities, num_heads, coordinate_projection, input_precision
    )
    if not need_averaged:
        return keyed, None
    averaged = triton_strided_bmm(
        probabilities.reshape(-1, tokens, tokens),
        keyed,
        precision=input_precision,
    )
    kept_keyed = keyed if need_keyed_values else None
    if preserve_layout:
        averaged_out = _view_average_values(averaged, layout)
    else:
        averaged_out = _restore_average_values(averaged, layout).reshape(*normalized.shape[:-1], value_weight.shape[0])
    return kept_keyed, averaged_out


def _run_dense_forward(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    with cuda_device_context(msa.device):
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        output = torch.empty((*msa.shape[:-1], output_weight.shape[0]), device=msa.device, dtype=value_weight.dtype)
        if msa.numel() == 0 or value_weight.shape[0] == 0:
            return output.zero_()
        if value_weight.is_neg():
            value_weight = value_weight.resolve_neg()
        target = cuda_device_caps(msa.device)
        gate_output, use_average_view = _select_gate_output(target, value_weight.dtype)
        coordinate_projection = _select_value_projection_rows(target, value_weight.dtype)
        budget = dense_tile_elements(target)
        tokens = msa.shape[-2]
        prefix = tuple(msa.shape[:-3])
        axis, span = _prefix_tiling(msa, logits, mask, value_weight.shape[0], budget, tokens)
        for indices in _prefix_tiles(prefix, axis, span):
            msa_tile, destination = msa[indices], output[indices]
            logits_tile = logits[_operand_tile(logits, indices, 3)]
            mask_tile = None if mask is None else mask[_operand_tile(mask, indices, 2)]
            probabilities = weighted_average_softmax_weights(
                logits_tile,
                mask_tile,
                value_weight.dtype,
                tokens,
                mask_value,
                additive_mask,
                mask_in_projection_dtype,
            )
            tile_size = _sequence_tile_size(
                msa_tile,
                value_weight.shape[0],
                budget,
                tokens,
                head_degree=value_weight.shape[0] // num_heads,
            )
            for start in range(0, msa_tile.shape[-3], tile_size):
                stop = min(start + tile_size, msa_tile.shape[-3])
                output_tile = destination[..., start:stop, :, :]
                normalized = _normalization_forward(
                    msa_tile[..., start:stop, :, :],
                    norm_weight,
                    norm_bias,
                    eps,
                    value_weight.dtype,
                    destination=output_tile,
                )
                _, average = _recompute_projection(
                    normalized,
                    value_weight,
                    probabilities,
                    num_heads,
                    input_precision,
                    coordinate_projection,
                    need_keyed_values=False,
                    preserve_layout=use_average_view,
                )
                assert average is not None
                gate_output(normalized, average, gate_weight, output_weight, input_precision, output_tile)
                del average, normalized
            del probabilities
        return output


def _add_probability_gradient(destination: Tensor, incoming: Tensor, keyed: Tensor, input_precision: str) -> bool:
    if not can_collapse_as_view(destination, 0, destination.ndim - 2):
        return False
    accumulator = destination.view(-1, *destination.shape[-2:])
    triton_strided_bmm(incoming, keyed.mT, out=accumulator, precision=input_precision, accumulate=True)
    return True


def _backward_projection(
    upstream: Tensor,
    prior_grad_probabilities: Tensor | None,
    normalized: Tensor,
    probabilities: Tensor,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    input_precision: str,
    fp32_precision: str,
    *,
    need_normalized: bool,
    need_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    coordinate_projection: tuple[int, int, int],
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    heads = probabilities.shape[-3]
    keyed, averaged = _recompute_projection(
        normalized,
        value_weight,
        probabilities,
        heads,
        input_precision,
        coordinate_projection,
        need_keyed_values=need_logits,
        need_averaged=need_normalized or need_gate_weight or need_output_weight,
    )
    prefix = tuple(normalized.shape[:-3])
    seqs, tokens = normalized.shape[-3:-1]
    head_size = value_weight.shape[0] // heads
    channels = normalized.shape[-1]
    width = value_weight.shape[0]
    need_values = need_normalized or need_value_weight
    need_averaged = need_values or need_logits
    need_gate = need_normalized or need_gate_weight
    grad_normalized = grad_probabilities = grad_value_weight = grad_gate_weight = upstream_weight = None

    normalized_rows = normalized.reshape(-1, channels)
    averaged_rows = None if averaged is None else averaged.reshape(-1, width)
    upstream_rows = upstream.reshape(-1, output_weight.shape[0])
    gate_logits = triton_strided_bmm(
        normalized_rows, gate_weight.transpose(0, 1), out_dtype=torch.float32, precision=input_precision
    )
    grad_gated = (
        triton_strided_bmm(upstream_rows, output_weight, out_dtype=torch.float32, precision=input_precision)
        if need_gate or need_averaged
        else None
    )
    probability_prefix = tuple(probabilities.shape[:-3])
    storage_tokens = probabilities.shape[-1]
    incoming = keyed_view = value_layout = layout_config = None
    if need_averaged:
        layout_config = _dense_average_layout_config(cuda_device_caps(normalized.device))
        assert grad_gated is not None
        shape = (*prefix, seqs, tokens, heads, head_size)
        permutation, keyed_shape, value_layout = _resolve_average_layout(shape, probability_prefix)
        ordinary_view = grad_gated.view(shape).permute(permutation)
        if not _can_view_keyed_average(ordinary_view, value_layout[1][-3], storage_tokens):
            incoming = torch.empty(
                (keyed_shape[0], storage_tokens, keyed_shape[2]),
                dtype=normalized.dtype,
                device=normalized.device,
            )
            keyed_view = _view_average_values(incoming, value_layout)
        del ordinary_view
    grad_gate, grad_averaged_rows, gated = _gate_output_products(
        gate_logits,
        averaged_rows,
        grad_gated,
        normalized.dtype,
        keyed_view=keyed_view,
        storage_tokens=storage_tokens,
        layout_config=layout_config,
        need_grad_gate=need_gate,
        need_grad_averaged=need_averaged,
        need_gated=need_output_weight,
    )
    del grad_gated, gate_logits, averaged, averaged_rows
    if gated is not None:
        upstream_weight = dense_weight_gradient(upstream_rows, gated, input_precision=input_precision)
        del gated
    if need_gate or need_averaged:
        grad_value_rows = None
        if need_averaged:
            assert grad_averaged_rows is not None
            if incoming is None:
                grad_averaged = grad_averaged_rows.reshape(*prefix, seqs, tokens, heads, head_size)
                incoming, value_layout = _keyed_average_values(grad_averaged, probability_prefix, storage_tokens)
                del grad_averaged
            del grad_averaged_rows, keyed_view
            assert value_layout is not None
            if need_logits:
                assert keyed is not None
                if prior_grad_probabilities is None or not _add_probability_gradient(
                    prior_grad_probabilities, incoming, keyed, input_precision
                ):
                    grad_probabilities = triton_strided_bmm(
                        incoming, keyed.mT, out_dtype=torch.float32, precision=input_precision
                    ).reshape_as(probabilities)
                del keyed
            gradients = (
                triton_strided_bmm(
                    probabilities.flatten(0, -3).transpose(-1, -2),
                    incoming,
                    precision=input_precision,
                )
                if need_values
                else None
            )
            del incoming
            if gradients is not None:
                grad_values = _restore_average_values(gradients, value_layout)
                del gradients
                grad_value_rows = grad_values.reshape(-1, width)
                del grad_values
                if need_value_weight:
                    grad_value_weight = dense_weight_gradient(
                        grad_value_rows,
                        normalized_rows,
                        input_precision=input_precision,
                    )
                if not need_normalized:
                    del grad_value_rows

        if need_gate_weight:
            assert grad_gate is not None
            grad_gate_weight = dense_weight_gradient(
                grad_gate,
                normalized_rows,
                dot_dtype=torch.float32,
                input_precision=fp32_precision,
            )
        if need_normalized:
            assert grad_gate is not None and grad_value_rows is not None
            grad_normalized = triton_strided_bmm(
                grad_gate,
                gate_weight,
                dot_dtype=torch.float32,
                out_dtype=torch.float32,
                precision=fp32_precision,
            )
            del grad_gate
            triton_strided_bmm(grad_value_rows, value_weight, out=normalized_rows, precision=input_precision)
            _merge_normalized_gradient(grad_normalized, normalized_rows)
            grad_normalized = normalized
    return (
        grad_normalized,
        grad_probabilities,
        grad_value_weight,
        grad_gate_weight,
        upstream_weight,
    )


def _run_prefix_backward(
    upstream: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    grad_logits_dtype: torch.dtype,
    projection_gradients: ProjectionGradients,
    budget: int,
    storage_tokens: int,
    *,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
    transpose_logits_gradient: bool,
    coordinate_projection: tuple[int, int, int],
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(msa.device):
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        need_normalized = need_msa or need_norm_weight or need_norm_bias
        if not (need_normalized or need_logits or need_value_weight or need_gate_weight or need_output_weight):
            return None, None, None, None
        if msa.numel() == 0:
            return (
                torch.zeros_like(msa) if need_msa else None,
                torch.zeros_like(norm_weight) if need_norm_weight else None,
                torch.zeros_like(norm_bias) if need_norm_bias else None,
                torch.zeros_like(logits) if need_logits else None,
            )
        input_precision = triton_dot_precision(value_weight.dtype, None, native_matmul_state)
        fp32_precision = triton_dot_precision(torch.float32, None, native_matmul_state)
        probabilities = weighted_average_softmax_weights(
            logits,
            mask,
            torch.float32 if need_logits else value_weight.dtype,
            storage_tokens,
            mask_value,
            additive_mask,
            mask_in_projection_dtype,
        )
        read_probabilities = need_normalized or need_value_weight or need_gate_weight or need_output_weight
        rounded_probabilities = probabilities.to(value_weight.dtype) if read_probabilities else probabilities
        grad_probabilities: Tensor | None = None
        grad_msa = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None
        grad_norm_weight: Tensor | None = None
        grad_norm_bias: Tensor | None = None
        tile_size = _sequence_tile_size(
            msa,
            value_weight.shape[0],
            budget,
            storage_tokens,
            head_degree=value_weight.shape[0] // num_heads,
        )

        for start in range(0, msa.shape[-3], tile_size):
            stop = min(start + tile_size, msa.shape[-3])
            msa_tile = msa[..., start:stop, :, :]
            destination = grad_msa[..., start:stop, :, :] if grad_msa is not None else None
            normalized = _normalization_forward(
                msa_tile, norm_weight, norm_bias, eps, value_weight.dtype, destination=destination
            )
            grad_normalized, prob_contrib, dv, dg, dout = _backward_projection(
                upstream[..., start:stop, :, :],
                grad_probabilities,
                normalized,
                rounded_probabilities,
                value_weight,
                gate_weight,
                output_weight,
                input_precision,
                fp32_precision,
                need_normalized=need_normalized,
                need_logits=need_logits,
                need_value_weight=need_value_weight,
                need_gate_weight=need_gate_weight,
                need_output_weight=need_output_weight,
                coordinate_projection=coordinate_projection,
            )
            projection_gradients.add(dv, dg, dout)
            grad_probabilities = _accumulate_shared_gradient(grad_probabilities, prob_contrib)
            if need_normalized:
                # Undo the projection cast before the input-dtype normalization VJP.
                assert grad_normalized is not None
                grad_normalized = grad_normalized.to(msa.dtype)
                norm_grads = _normalization_backward(
                    grad_normalized,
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
                grad_norm_weight = _accumulate_shared_gradient(grad_norm_weight, norm_grads[1])
                grad_norm_bias = _accumulate_shared_gradient(grad_norm_bias, norm_grads[2])
                del norm_grads
            del normalized, grad_normalized, prob_contrib, dv, dg, dout

        grad_logits = None
        if grad_probabilities is not None:
            grad_logits = _dense_softmax_backward(
                probabilities,
                grad_probabilities,
                logits,
                None if additive_mask else mask,
                grad_logits_dtype,
                transpose_output=transpose_logits_gradient,
            )
        elif need_logits:
            grad_logits = torch.zeros_like(logits, dtype=grad_logits_dtype)
        grad_norm_weight = _finish_shared_gradient(grad_norm_weight, norm_weight, need_norm_weight)
        grad_norm_bias = _finish_shared_gradient(grad_norm_bias, norm_bias, need_norm_bias)
        return (
            grad_msa,
            grad_norm_weight,
            grad_norm_bias,
            grad_logits,
        )


def _run_dense_backward(
    upstream: Tensor,
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    logits: Tensor,
    mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_norm_weight: bool,
    need_norm_bias: bool,
    need_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
    *,
    transpose_logits_gradient: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    def convert(gradient: Tensor | None, parameter: Tensor) -> Tensor | None:
        return None if gradient is None else gradient.to(parameter.dtype)

    dnorm_w: Tensor | None
    dnorm_b: Tensor | None
    with cuda_device_context(msa.device):
        if value_weight.shape[0] == 0:
            return (
                torch.zeros_like(msa) if need_msa else None,
                torch.zeros_like(norm_weight) if need_norm_weight else None,
                torch.zeros_like(norm_bias) if need_norm_bias else None,
                torch.zeros_like(logits) if need_logits else None,
                torch.zeros_like(value_weight) if need_value_weight else None,
                torch.zeros_like(gate_weight) if need_gate_weight else None,
                torch.zeros_like(output_weight) if need_output_weight else None,
            )
        prefix = tuple(msa.shape[:-3])
        target = cuda_device_caps(msa.device)
        coordinate_projection = _select_value_projection_rows(target, value_weight.dtype)
        budget = dense_tile_elements(target)
        tokens = msa.shape[-2]
        axis, span = (
            (-1, 1) if msa.numel() == 0 else _prefix_tiling(msa, logits, mask, value_weight.shape[0], budget, tokens)
        )
        parameters = value_weight, gate_weight, output_weight
        requested = need_value_weight, need_gate_weight, need_output_weight
        accumulate = (
            msa.numel() == 0
            or axis != -1
            or _sequence_tile_size(
                msa, value_weight.shape[0], budget, tokens, head_degree=value_weight.shape[0] // num_heads
            )
            < msa.shape[-3]
        )
        projection_gradients = ProjectionGradients(parameters, requested, accumulate)
        operands = (
            *parameters,
            num_heads,
            eps,
            native_matmul_state,
            need_msa,
            need_norm_weight,
            need_norm_bias,
            need_logits,
            need_value_weight,
            need_gate_weight,
            need_output_weight,
        )
        if axis == -1:
            dx, dnorm_w, dnorm_b, dlogits = _run_prefix_backward(
                upstream,
                msa,
                norm_weight,
                norm_bias,
                logits,
                mask,
                *operands,
                logits.dtype,
                projection_gradients,
                budget,
                tokens,
                mask_value=mask_value,
                additive_mask=additive_mask,
                mask_in_projection_dtype=mask_in_projection_dtype,
                transpose_logits_gradient=transpose_logits_gradient,
                coordinate_projection=coordinate_projection,
            )
        else:
            logits_prefix = (1,) * (len(prefix) - (logits.ndim - 3)) + tuple(logits.shape[:-3])
            shared = any(prefix[index] > 1 and logits_prefix[index] == 1 for index in range(axis + 1))
            logit_dtype = torch.float32 if shared else logits.dtype
            dx = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None
            dlogits = logits.new_empty(logits.shape, dtype=logit_dtype) if need_logits else None
            if shared and dlogits is not None:
                dlogits.zero_()
            dnorm_w = dnorm_b = None
            for indices in _prefix_tiles(prefix, axis, span):
                selection = _operand_tile(logits, indices, 3)
                local_mask = None if mask is None else mask[_operand_tile(mask, indices, 2)]
                tx, tw, tb, tl = _run_prefix_backward(
                    upstream[indices],
                    msa[indices],
                    norm_weight,
                    norm_bias,
                    logits[selection],
                    local_mask,
                    *operands,
                    logit_dtype,
                    projection_gradients,
                    budget,
                    tokens,
                    mask_value=mask_value,
                    additive_mask=additive_mask,
                    mask_in_projection_dtype=mask_in_projection_dtype,
                    transpose_logits_gradient=transpose_logits_gradient,
                    coordinate_projection=coordinate_projection,
                )
                if dx is not None and tx is not None:
                    dx[indices].copy_(tx)
                if dlogits is not None and tl is not None:
                    if shared:
                        dlogits[selection].add_(tl)
                    else:
                        dlogits[selection].copy_(tl)
                dnorm_w = _accumulate_shared_gradient(dnorm_w, tw)
                dnorm_b = _accumulate_shared_gradient(dnorm_b, tb)
        return (
            dx,
            convert(dnorm_w, norm_weight),
            convert(dnorm_b, norm_bias),
            convert(dlogits, logits),
            *projection_gradients.finish(),
        )
