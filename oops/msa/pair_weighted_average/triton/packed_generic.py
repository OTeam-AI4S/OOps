# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div
from oops.runtime import cuda_device_caps, cuda_device_context, resolve_neg_preserving_broadcast, unsupported

from ..execution import _accumulate_shared_gradient, _finish_shared_gradient
from ..precision import _require_pair_weighted_average_native_matmul_state
from .dense_generic import _run_prefix_backward, _run_prefix_forward
from .packed_layout import packed_batches
from .profiles import _dense_projection_rows, _dense_row_alignment, dense_tile_elements, packed_forward_tile_elements
from .projection import ProjectionGradients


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
    num_heads: int,
    eps: float,
    input_precision: str,
    native_matmul_state: int,
    msa_order: str,
    groups: int,
    pair_transposed: bool,
    mask_transposed: bool,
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
        output = torch.empty((msa.shape[0], output_weight.shape[0]), device=msa.device, dtype=value_weight.dtype)
        target = cuda_device_caps(msa.device)
        budget = packed_forward_tile_elements(target)
        coordinate_projection = _dense_projection_rows(target, value_weight.dtype)
        alignment = _dense_row_alignment(target, value_weight.dtype)
        value_weight = resolve_neg_preserving_broadcast(value_weight)
        if mask is not None:
            mask = resolve_neg_preserving_broadcast(mask)
        for batch in packed_batches(
            msa_sizes_cpu.tolist(),
            groups,
            msa_order,
            msa.shape[0],
            logits.shape[0],
            pair_transposed,
            mask_transposed,
            num_heads,
            msa.shape[-1],
            value_weight.shape[0],
            budget,
            alignment,
        ):
            tokens = ceil_div(batch.samples[0].tokens, alignment) * alignment
            _run_prefix_forward(
                batch.rows(msa),
                norm_weight,
                norm_bias,
                logits,
                mask,
                value_weight,
                gate_weight,
                output_weight,
                num_heads,
                eps,
                input_precision,
                mask_value,
                additive_mask,
                mask_in_projection_dtype,
                batch.rows(output),
                budget,
                tokens,
                coordinate_projection,
                token_major=batch.token_major,
                packed=batch,
            )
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
    msa_order: str,
    groups: int,
    pair_transposed: bool,
    mask_transposed: bool,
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
        _require_pair_weighted_average_native_matmul_state(native_matmul_state)
        # Saved tensor hooks can restore a strided view. Segment offsets count contiguous logit rows.
        logits = logits.contiguous()
        target = cuda_device_caps(msa.device)
        coordinate_projection = _dense_projection_rows(target, value_weight.dtype)
        # Keep the packed batch bound in backward. The larger sequence
        # workspace is for panels sharing one probability matrix.
        budget = dense_tile_elements(target)
        alignment = _dense_row_alignment(target, value_weight.dtype)
        value_weight = resolve_neg_preserving_broadcast(value_weight)
        if mask is not None:
            mask = resolve_neg_preserving_broadcast(mask)
        projection_gradients = ProjectionGradients(
            (value_weight, gate_weight, output_weight),
            (need_value_weight, need_gate_weight, need_output_weight),
            True,
        )
        grad_msa = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype) if need_msa else None
        grad_logits = torch.empty(logits.shape, device=logits.device, dtype=logits.dtype) if need_logits else None
        sizes = msa_sizes_cpu.tolist()
        if grad_logits is not None and any(not depth and tokens for depth, tokens, _ in sizes):
            grad_logits.zero_()
        grad_norm_weight = grad_norm_bias = None
        for batch in packed_batches(
            sizes,
            groups,
            msa_order,
            msa.shape[0],
            logits.shape[0],
            pair_transposed,
            mask_transposed,
            num_heads,
            msa.shape[-1],
            value_weight.shape[0],
            packed_forward_tile_elements(target),
            alignment,
        ):
            tokens = ceil_div(batch.samples[0].tokens, alignment) * alignment
            _, dw, db, _ = _run_prefix_backward(
                batch.rows(upstream),
                batch.rows(msa),
                norm_weight,
                norm_bias,
                logits,
                mask,
                value_weight,
                gate_weight,
                output_weight,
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
                logits.dtype,
                projection_gradients,
                budget,
                tokens,
                mask_value=mask_value,
                additive_mask=additive_mask,
                mask_in_projection_dtype=mask_in_projection_dtype,
                transpose_logits_gradient=False,
                coordinate_projection=coordinate_projection,
                token_major=batch.token_major,
                packed=batch,
                grad_msa=batch.rows(grad_msa) if grad_msa is not None else None,
                grad_logits=grad_logits,
            )
            grad_norm_weight = _accumulate_shared_gradient(grad_norm_weight, dw)
            grad_norm_bias = _accumulate_shared_gradient(grad_norm_bias, db)
        grad_norm_weight = _finish_shared_gradient(grad_norm_weight, norm_weight, need_norm_weight)
        grad_norm_bias = _finish_shared_gradient(grad_norm_bias, norm_bias, need_norm_bias)
        return (
            grad_msa,
            None if grad_norm_weight is None else grad_norm_weight.to(norm_weight.dtype),
            None if grad_norm_bias is None else grad_norm_bias.to(norm_bias.dtype),
            grad_logits,
            *projection_gradients.finish(),
        )
