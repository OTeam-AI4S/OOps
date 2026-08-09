# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.core.triton import paged_program_id

from .distogram_launch import _distogram_batch_tile, _launch_distogram_tiles
from .distogram_layout import _distogram_strides, _token_offset
from .kernel import _distogram_batch_scale, _distogram_row_ce
from .schedule import (
    DISTOGRAM_CLASS_BLOCK,
    DistogramCrossEntropyProblem,
    _distogram_class_tail,
    _distogram_needs_wide_offsets,
)

_MAX_PARTS = 128
_PARTIAL_BYTES = 16 << 20


@triton.jit(do_not_specialize=("program_start",))
def _distogram_mask_backward(
    logits,
    labels,
    weights,
    samples,
    upstream,
    denominator,
    partials,
    grad_logits,
    tokens,
    classes,
    batches,
    wide: tl.constexpr,
    parts: tl.constexpr,
    group: tl.constexpr,
    split_batch: tl.constexpr,
    reduction_mode: tl.constexpr,
    partner_block: tl.constexpr,
    class_block: tl.constexpr,
    class_tiles: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    mask_strides: tl.constexpr,
    negate_logits: tl.constexpr,
    negate_labels: tl.constexpr,
    tail_block: tl.constexpr,
    batch_start=None,
    program_start=None,
) -> None:
    pid = tl.program_id(0)
    if program_start is not None:
        pid = paged_program_id(program_start)
    batch = _distogram_batch_tile(split_batch, batch_start)
    if split_batch:
        if batch >= batches:
            return
    # Each block owns a rectangle of the pair matrix. Its row and column
    # sums contribute to both endpoints without recomputing the pair loss.
    q_part, k_part = pid // parts, pid % parts
    lanes = tl.arange(0, partner_block)
    if wide:
        q_part, k_part = q_part.to(tl.int64), k_part.to(tl.int64)
        batch, lanes = batch.to(tl.int64), lanes.to(tl.int64)
    sample = tl.load(samples + batch).to(tl.float32)
    scale = _distogram_batch_scale(upstream, denominator, batch, batches, reduction_mode)
    q_start = q_part * group
    q_end = tl.minimum(q_start + group, tokens)
    q_partials = partials + (batch * (2 * parts) + k_part) * tokens
    k_partials = partials + (batch * (2 * parts) + parts + q_part) * tokens
    for offset in range(0, group, partner_block):
        partner = k_part * group + offset + lanes
        live = partner < tokens
        wk = tl.load(weights + _token_offset(batch, partner, tokens, mask_strides), live, 0.0).to(tl.float32)
        columns = tl.full((partner_block,), 0.0, tl.float32)
        for query in range(q_start, q_end):
            query_vector = tl.full((partner_block,), 0, lanes.dtype) + query
            active = live & (partner != query)
            rows = (batch * tokens + query) * tokens + partner
            wq = tl.load(weights + _token_offset(batch, query, tokens, mask_strides)).to(tl.float32)
            ce = _distogram_row_ce(
                logits,
                labels,
                rows,
                batch,
                query_vector,
                partner,
                active,
                classes,
                class_block,
                class_tiles,
                logit_strides,
                label_strides,
                negate_logits,
                negate_labels,
                tail_block,
                grad_logits=grad_logits,
                scale=(scale * wq * wk)[:, None],
                live=live,
            )
            # Differentiating the denominator subtracts the sample loss.
            delta = (ce - sample) * scale
            row = tl.sum(tl.where(active, delta * wk, 0.0), 0)
            if group > partner_block:
                row += tl.load(q_partials + query, offset != 0, 0.0)
            tl.store(q_partials + query, row)
            columns += tl.where(active, delta * wq, 0.0)
        tl.store(k_partials + partner, columns, live)
        if group > partner_block:
            # Each row partial must be visible before the next key tile.
            tl.debug_barrier()


@triton.jit(do_not_specialize=("program_start",))
def _finish_mask(
    partials,
    grad_mask,
    tokens,
    batches,
    parts: tl.constexpr,
    split_batch: tl.constexpr,
    block: tl.constexpr,
    batch_start=None,
    program_start=None,
):
    token = paged_program_id(program_start)
    batch = _distogram_batch_tile(split_batch, batch_start)
    if split_batch:
        if batch >= batches:
            return
    chunk = tl.arange(0, block)
    base = batch.to(tl.int64) * (2 * parts)
    offset = (base + chunk) * tokens + token
    rows = tl.load(partials + offset, chunk < parts, 0.0)
    columns = tl.load(partials + offset + parts * tokens, chunk < parts, 0.0)
    tl.store(grad_mask + batch.to(tl.int64) * tokens + token, tl.sum(rows + columns, 0))


def _run_mask_backward(
    logits: Tensor,
    labels: Tensor,
    weights: Tensor,
    samples: Tensor,
    upstream: Tensor,
    denominator: Tensor,
    reduction_mode: int,
    problem: DistogramCrossEntropyProblem,
    need_logits: bool,
) -> tuple[Tensor | None, Tensor]:
    batches, tokens, _, classes = logits.shape
    samples = samples.resolve_neg().contiguous()
    grad_logits = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device) if need_logits else None
    grad_mask = torch.empty(weights.shape, dtype=weights.dtype, device=logits.device)
    class_block = min(DISTOGRAM_CLASS_BLOCK, next_power_of_two(classes))
    class_tiles = ceil_div(classes, class_block)
    partner_block = min(32, (256 if classes % 16 else 512) // class_block)
    # Use two FP32 partials per token and partner group. Increasing the
    # rectangle width bounds scratch even when the number of pairs is large.
    max_parts = min(_MAX_PARTS, max(1, _PARTIAL_BYTES // (2 * batches * tokens * torch.float32.itemsize)))
    group = ceil_div(tokens, max_parts * partner_block) * partner_block
    parts = ceil_div(tokens, group)
    partials = torch.empty((batches, 2 * parts, tokens), device=logits.device, dtype=torch.float32)
    _launch_distogram_tiles(
        _distogram_mask_backward,
        parts * parts,
        batches,
        logits,
        labels,
        weights,
        samples,
        upstream,
        denominator,
        partials,
        grad_logits,
        tokens,
        classes,
        batches,
        _distogram_needs_wide_offsets(problem, group, class_block),
        parts,
        group,
        reduction_mode=reduction_mode,
        partner_block=partner_block,
        class_block=class_block,
        class_tiles=class_tiles,
        tail_block=_distogram_class_tail(classes, class_block),
        logit_strides=_distogram_strides(logits),
        label_strides=_distogram_strides(labels),
        mask_strides=_distogram_strides(weights),
        negate_logits=logits.is_neg(),
        negate_labels=labels.is_neg(),
        num_warps=1,
        enable_fp_fusion=False,
    )
    _launch_distogram_tiles(
        _finish_mask,
        tokens,
        batches,
        partials,
        grad_mask,
        tokens,
        batches,
        parts,
        block=next_power_of_two(parts),
        num_warps=4 if parts >= 128 else 1,
    )
    return grad_logits, grad_mask
