# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import product
from typing import cast

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import (
    can_collapse_as_view,
    cuda_device_caps,
    cuda_device_context,
    triton_dot_precision,
)
from oops.runtime.strided_bmm import triton_strided_bmm
from oops.runtime.weight_gradient import dense_weight_gradient

from ..execution import (
    _accumulate_shared_gradient,
    _finish_shared_gradient,
    _normalization_backward,
    _normalization_forward,
    _restore_average_values,
    _view_average_values,
)
from ..layout import _broadcast_prefix, _resolve_average_layout
from ..precision import _require_pair_weighted_average_native_matmul_state
from .dense_gate import _gate_backward, _normalized_backward
from .dense_layout import copy_msa_rows
from .generic import (
    _dense_softmax_backward,
    _gate_output,
    _project_rows,
    weighted_average_softmax_weights,
)
from .packed_contraction import packed_bmm, restore_rows
from .packed_layout import PackedBatch, PackedPanel
from .profiles import _dense_projection_rows, _dense_row_alignment, _dense_weight_gradient_config, dense_tile_elements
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
            # Split independent samples before splitting depth. This keeps MSA tiles
            # contiguous without repeating a shared softmax across prefix slices.
            span = min(max(1, span // msa.shape[-3]), probability_limit // probability_suffix)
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
    # Fill whole contraction tiles when possible without increasing the number of panels.
    panels = ceil_div(seqs, tile)
    for columns in (128, 16):
        alignment = columns // math.gcd(head_degree, columns)
        aligned = tile - tile % alignment
        if aligned and ceil_div(seqs, aligned) == panels:
            return aligned
    return tile


def _recompute_projection(
    normalized: Tensor,
    value_weight: Tensor,
    probabilities: Tensor,
    num_heads: int,
    input_precision: str,
    coordinate_projection: tuple[int, int, int],
    *,
    token_major: bool,
    need_keyed_values: bool,
    need_averaged: bool = True,
    panel: PackedPanel | None = None,
) -> tuple[Tensor | None, Tensor, tuple[tuple[int, ...], tuple[int, ...]] | None]:
    # Keep normalization, gates and shared weight reductions in the packed row
    # order. Only the value contraction needs a logical sequence/token layout.
    if panel is not None:
        storage = keyed = normalized.new_empty((panel.values,))
        layout = None
    else:
        logical = normalized.transpose(-3, -2) if token_major else normalized
        tokens = logical.shape[-2]
        shape = (*logical.shape[:-1], num_heads, value_weight.shape[0] // num_heads)
        _, (batch, _, width), layout = _resolve_average_layout(shape, tuple(probabilities.shape[:-3]))
        alignment = _dense_row_alignment(cuda_device_caps(normalized.device), normalized.dtype)
        pitch = ceil_div(width, alignment) * alignment
        storage = normalized.new_empty((batch, tokens, pitch))
        keyed = storage if pitch == width else storage[..., :width]
    if not (need_keyed_values or need_averaged):
        # A value-weight-only VJP still needs a destination for dAverage.
        return None, keyed, layout
    row_capacity, _, coordinate_sequences = coordinate_projection
    _project_rows(
        normalized.view(-1, normalized.shape[-1]),
        value_weight,
        storage,
        input_precision,
        apply_gate=False,
        block_rows=row_capacity,
        coordinate_sequences=coordinate_sequences,
        average=keyed if layout is None else _view_average_values(keyed, layout, token_major=token_major),
        output_keyed=True,
        panel=panel,
    )
    # Only the strides include the aligned tails. The contraction consumes
    # the logical matrix and never reads those columns.
    averaged = torch.empty_strided(keyed.shape, keyed.stride(), device=keyed.device, dtype=keyed.dtype)
    if need_averaged:
        if panel is not None:
            packed_bmm(panel, probabilities, keyed, averaged, input_precision)
        else:
            tokens = keyed.shape[1]
            probabilities = probabilities[..., :tokens, :tokens]
            triton_strided_bmm(
                probabilities.reshape(-1, tokens, tokens), keyed, out=averaged, precision=input_precision
            )
    return keyed if need_keyed_values else None, averaged, layout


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
        coordinate_projection = _dense_projection_rows(target, value_weight.dtype)
        budget = dense_tile_elements(target)
        alignment = _dense_row_alignment(target, value_weight.dtype)
        tokens = ceil_div(msa.shape[-2], alignment) * alignment
        prefix = tuple(msa.shape[:-3])
        axis, span = _prefix_tiling(msa, logits, mask, value_weight.shape[0], budget, tokens)
        for indices in _prefix_tiles(prefix, axis, span):
            _run_prefix_forward(
                msa[indices],
                norm_weight,
                norm_bias,
                logits[_operand_tile(logits, indices, 3)],
                None if mask is None else mask[_operand_tile(mask, indices, 2)],
                value_weight,
                gate_weight,
                output_weight,
                num_heads,
                eps,
                input_precision,
                mask_value,
                additive_mask,
                mask_in_projection_dtype,
                output[indices],
                budget,
                tokens,
                coordinate_projection,
            )
        return output


def _run_prefix_forward(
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
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
    destination: Tensor,
    budget: int,
    tokens: int,
    coordinate_projection: tuple[int, int, int],
    *,
    token_major: bool = False,
    packed: PackedBatch | None = None,
) -> None:
    tile_size = _sequence_tile_size(
        msa,
        value_weight.shape[0],
        budget,
        tokens,
        head_degree=value_weight.shape[0] // num_heads,
    )
    panel = None if packed is None else PackedPanel(packed, logits, mask, value_weight.shape[0], tile_size)
    probabilities = weighted_average_softmax_weights(
        logits,
        mask,
        value_weight.dtype,
        tokens,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
        panel=panel,
    )
    for start in range(0, msa.shape[-3], tile_size):
        stop = min(start + tile_size, msa.shape[-3])
        if packed is not None and stop - start != tile_size:
            panel = PackedPanel(packed, logits, mask, value_weight.shape[0], stop - start)
        output_tile = destination[..., start:stop, :, :]
        input_tile = msa[..., start:stop, :, :]
        if token_major:
            input_tile = input_tile.transpose(-3, -2)
            output_tile = output_tile.transpose(-3, -2)
        normalized = _normalization_forward(
            input_tile,
            norm_weight,
            norm_bias,
            eps,
            value_weight.dtype,
            destination=output_tile,
        )
        _, average, layout = _recompute_projection(
            normalized,
            value_weight,
            probabilities,
            num_heads,
            input_precision,
            coordinate_projection,
            token_major=token_major,
            need_keyed_values=False,
            panel=panel,
        )
        _gate_output(
            normalized,
            average if layout is None else _view_average_values(average, layout, token_major=token_major),
            gate_weight,
            output_weight,
            input_precision,
            output_tile,
            row_tiles=coordinate_projection,
            panel=panel,
        )
        del average, normalized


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
    token_major: bool,
    need_normalized: bool,
    need_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    coordinate_projection: tuple[int, int, int],
    panel: PackedPanel | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    heads = probabilities.shape[-3] if panel is None else panel.heads
    keyed, incoming, value_layout = _recompute_projection(
        normalized,
        value_weight,
        probabilities,
        heads,
        input_precision,
        coordinate_projection,
        token_major=token_major,
        need_keyed_values=need_logits,
        need_averaged=need_normalized or need_gate_weight or need_output_weight,
        panel=panel,
    )
    tokens = incoming.shape[1] if panel is None else panel.tokens
    channels = normalized.shape[-1]
    width = value_weight.shape[0]
    need_values = need_normalized or need_value_weight
    need_averaged = need_values or need_logits
    need_gate = need_normalized or need_gate_weight
    grad_normalized = grad_probabilities = grad_value_weight = grad_gate_weight = upstream_weight = None

    normalized_rows = normalized.reshape(-1, channels)
    if not upstream.is_contiguous() and not can_collapse_as_view(upstream, 0, upstream.ndim - 1):
        compact = torch.empty(upstream.shape, device=upstream.device, dtype=upstream.dtype)
        copy_msa_rows(upstream, compact)
        upstream = compact
    upstream_rows = upstream.view(-1, output_weight.shape[0])
    # The average already has the layout consumed by both probability and value VJPs.
    # The products kernel reads and overwrites each cell in the same program.
    grad_gate, gated = _gate_backward(
        normalized_rows,
        upstream_rows,
        gate_weight,
        output_weight,
        incoming if value_layout is None else _view_average_values(incoming, value_layout, token_major=token_major),
        input_precision,
        need_gate=need_gate,
        need_average=need_averaged,
        need_gated=need_output_weight,
        panel=panel,
    )
    if not need_averaged:
        del incoming
    target = cuda_device_caps(normalized.device)
    if gated is not None:
        upstream_weight = dense_weight_gradient(
            upstream_rows,
            gated,
            input_precision=input_precision,
            config=_dense_weight_gradient_config(target, normalized.dtype, input_precision, channels),
        )
        del gated
    if need_gate or need_averaged:
        grad_value_rows = None
        if need_averaged:
            if need_logits:
                assert keyed is not None
                destination = prior_grad_probabilities
                if destination is None:
                    destination = torch.empty_like(probabilities, dtype=torch.float32)
                    grad_probabilities = destination
                if panel is not None:
                    packed_bmm(
                        panel,
                        incoming,
                        keyed,
                        destination,
                        input_precision,
                        grad_probability=True,
                        accumulate=prior_grad_probabilities is not None,
                    )
                else:
                    triton_strided_bmm(
                        incoming,
                        keyed.mT,
                        out=destination.flatten(0, -3)[:, :tokens, :tokens],
                        precision=input_precision,
                        accumulate=prior_grad_probabilities is not None,
                    )
                del keyed
            gradients = None
            if need_values:
                gradients = torch.empty_strided(
                    incoming.shape, incoming.stride(), device=incoming.device, dtype=incoming.dtype
                )
                if panel is not None:
                    packed_bmm(panel, probabilities, incoming, gradients, input_precision, grad_value=True)
                else:
                    triton_strided_bmm(
                        probabilities.flatten(0, -3)[:, :tokens, :tokens].mT,
                        incoming,
                        out=gradients,
                        precision=input_precision,
                    )
            del incoming
            if gradients is not None:
                if panel is not None:
                    grad_values = restore_rows(panel, gradients, normalized_rows.shape[0])
                else:
                    assert value_layout is not None
                    grad_values = _restore_average_values(gradients, value_layout, token_major=token_major)
                del gradients
                grad_value_rows = grad_values.reshape(-1, width)
                del grad_values
                if need_value_weight:
                    grad_value_weight = dense_weight_gradient(
                        grad_value_rows,
                        normalized_rows,
                        input_precision=input_precision,
                        config=_dense_weight_gradient_config(target, normalized.dtype, input_precision, width),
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
                config=_dense_weight_gradient_config(target, torch.float32, fp32_precision, width),
            )
        if need_normalized:
            assert grad_gate is not None and grad_value_rows is not None
            _normalized_backward(
                grad_gate,
                grad_value_rows,
                gate_weight,
                value_weight,
                normalized_rows,
                fp32_precision,
                input_precision,
            )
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
    token_major: bool = False,
    grad_msa: Tensor | None = None,
    grad_logits: Tensor | None = None,
    packed: PackedBatch | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(msa.device):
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
        tile_size = _sequence_tile_size(
            msa,
            value_weight.shape[0],
            budget,
            storage_tokens,
            head_degree=value_weight.shape[0] // num_heads,
        )
        panel = None if packed is None else PackedPanel(packed, logits, mask, value_weight.shape[0], tile_size)
        probabilities = weighted_average_softmax_weights(
            logits,
            mask,
            torch.float32 if need_logits else value_weight.dtype,
            storage_tokens,
            mask_value,
            additive_mask,
            mask_in_projection_dtype,
            panel=panel,
        )
        read_probabilities = need_normalized or need_value_weight or need_gate_weight or need_output_weight
        rounded_probabilities = probabilities.to(value_weight.dtype) if read_probabilities else probabilities
        grad_probabilities: Tensor | None = None
        if need_msa and grad_msa is None:
            grad_msa = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype)
        grad_norm_weight: Tensor | None = None
        grad_norm_bias: Tensor | None = None

        for start in range(0, msa.shape[-3], tile_size):
            stop = min(start + tile_size, msa.shape[-3])
            if packed is not None and stop - start != tile_size:
                panel = PackedPanel(packed, logits, mask, value_weight.shape[0], stop - start)
            msa_tile = msa[..., start:stop, :, :]
            destination = grad_msa[..., start:stop, :, :] if grad_msa is not None else None
            upstream_tile = upstream[..., start:stop, :, :]
            if token_major:
                msa_tile = msa_tile.transpose(-3, -2)
                upstream_tile = upstream_tile.transpose(-3, -2)
                if destination is not None:
                    destination = destination.transpose(-3, -2)
            normalized = _normalization_forward(
                msa_tile, norm_weight, norm_bias, eps, value_weight.dtype, destination=destination
            )
            grad_normalized, prob_contrib, dv, dg, dout = _backward_projection(
                upstream_tile,
                grad_probabilities,
                normalized,
                rounded_probabilities,
                value_weight,
                gate_weight,
                output_weight,
                input_precision,
                fp32_precision,
                token_major=token_major,
                need_normalized=need_normalized,
                need_logits=need_logits,
                need_value_weight=need_value_weight,
                need_gate_weight=need_gate_weight,
                need_output_weight=need_output_weight,
                coordinate_projection=coordinate_projection,
                panel=panel,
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
                    copy_msa_rows(cast(Tensor, norm_grads[0]), destination)
                grad_norm_weight = _accumulate_shared_gradient(grad_norm_weight, norm_grads[1])
                grad_norm_bias = _accumulate_shared_gradient(grad_norm_bias, norm_grads[2])
                del norm_grads
            del normalized, grad_normalized, prob_contrib, dv, dg, dout

        if grad_probabilities is not None:
            grad_logits = _dense_softmax_backward(
                probabilities,
                grad_probabilities,
                logits,
                None if additive_mask else mask,
                grad_logits_dtype,
                transpose_output=transpose_logits_gradient,
                output=grad_logits,
                panel=panel,
            )
        elif need_logits:
            grad_logits = (
                torch.zeros_like(logits, dtype=grad_logits_dtype) if grad_logits is None else grad_logits.zero_()
            )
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
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        prefix = tuple(msa.shape[:-3])
        target = cuda_device_caps(msa.device)
        coordinate_projection = _dense_projection_rows(target, value_weight.dtype)
        budget = dense_tile_elements(target)
        alignment = _dense_row_alignment(target, value_weight.dtype)
        tokens = ceil_div(msa.shape[-2], alignment) * alignment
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
                _, tw, tb, tl = _run_prefix_backward(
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
                    grad_msa=None if dx is None else dx[indices],
                )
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
