# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import negate_float_bits, paged_program_id, row_offset, tile_loop_bound

from .distogram_launch import _distogram_batch_tile
from .distogram_layout import _pair_offset, _token_offset


@triton.jit
def _bounded_class(label, num_classes, negate: tl.constexpr = False):
    if negate:
        label = -label
    return tl.minimum(tl.maximum(label.to(tl.int64), 0), num_classes - 1)


@triton.jit
def _loss_tile(logits, row_base, row_live, classes, num_classes, class_stride: tl.constexpr, negate: tl.constexpr):
    live = row_live[:, None] & (classes < num_classes)[None, :]
    padding: tl.constexpr = float("inf") if negate else -float("inf")
    values = tl.load(logits + row_base[:, None] + classes[None, :] * class_stride, live, padding)
    if negate:
        values = negate_float_bits(values)
    return values.to(tl.float32)


@triton.jit
def _loss_statistics(
    logits,
    row_base,
    row_live,
    classes,
    num_classes,
    class_stride: tl.constexpr,
    block_classes: tl.constexpr,
    class_tiles: tl.constexpr,
    negate: tl.constexpr = False,
    has_smoothing: tl.constexpr = False,
    tail_values=None,
):
    first = _loss_tile(logits, row_base, row_live, classes, num_classes, class_stride, negate)
    maximum = tl.max(first, 1)
    if tail_values is not None:
        tl.static_assert(class_tiles == 1 and not has_smoothing)
        maximum = tl.maximum(maximum, tl.max(tail_values, 1))
    safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
    # Accumulate independent class lanes before the row reduction. This
    # avoids adding every small tile total directly to a dominant class.
    mass = tl.exp(first - safe_max[:, None])
    uniform_gap = 0.0
    if has_smoothing:
        inverse_classes = 1.0 / num_classes
        live = row_live[:, None] & (classes < num_classes)[None, :]
        uniform_gap = tl.sum(tl.where(live, (safe_max[:, None] - first) * inverse_classes, 0.0), 1)
    for start in range(block_classes, tile_loop_bound(class_tiles * block_classes, block_classes), block_classes):
        columns = start + classes
        values = _loss_tile(logits, row_base, row_live, columns, num_classes, class_stride, negate)
        next_max = tl.maximum(maximum, tl.max(values, 1))
        next_safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        mass = mass * tl.exp(maximum - next_safe_max)[:, None] + tl.exp(values - next_safe_max[:, None])
        if has_smoothing:
            live = row_live[:, None] & (columns < num_classes)[None, :]
            # Recenter the preceding classes before adding this tile's contribution.
            uniform_gap += (next_safe_max - safe_max) * (start * inverse_classes)
            uniform_gap += tl.sum(tl.where(live, (next_safe_max[:, None] - values) * inverse_classes, 0.0), 1)
        maximum = next_max
        safe_max = next_safe_max
    denominator = tl.sum(mass, 1)
    if tail_values is not None:
        denominator += tl.sum(tl.exp(tail_values - safe_max[:, None]), 1)
    return first, maximum, denominator, uniform_gap


@triton.jit(do_not_specialize=["label_smoothing", "label_mass"])
def _cross_entropy_forward(
    logits_ptr,
    labels_ptr,
    out_ptr,
    rows,
    num_classes,
    row_shape: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    block_rows: tl.constexpr,
    block_classes: tl.constexpr,
    class_tiles: tl.constexpr,
    row_waves: tl.constexpr,
    label_smoothing,
    label_mass,
    has_smoothing: tl.constexpr,
    negate_logits: tl.constexpr = False,
    negate_labels: tl.constexpr = False,
    statistics_ptr=None,
) -> None:
    class_stride: tl.constexpr = logit_strides[-1]
    for wave in range(row_waves):
        block = tl.program_id(0).to(tl.int64) + wave * tl.num_programs(0).to(tl.int64)
        row = block * block_rows + tl.arange(0, block_rows)
        row_live = row < rows
        classes = tl.arange(0, block_classes).to(tl.int64)
        row_base = row_offset(row, row_shape, logit_strides)
        label_row = row_offset(row, row_shape, label_strides)
        _, maximum, denominator, uniform_gap = _loss_statistics(
            logits_ptr,
            row_base,
            row_live,
            classes,
            num_classes,
            class_stride,
            block_classes,
            class_tiles,
            negate_logits,
            has_smoothing,
        )
        label = _bounded_class(tl.load(labels_ptr + label_row, row_live, 0), num_classes, negate_labels)
        target = tl.load(logits_ptr + row_base + label * class_stride, row_live, 0)
        if negate_logits:
            target = negate_float_bits(target)
        target = target.to(tl.float32)
        log_denominator = tl.log(denominator)
        loss = log_denominator - (target - maximum)
        if has_smoothing:
            smooth_loss = log_denominator + uniform_gap
            loss = tl.where(label_mass == 0.0, smooth_loss, label_mass * loss + label_smoothing * smooth_loss)
        tl.store(out_ptr + row, loss, row_live)
        if statistics_ptr is not None:
            tl.store(statistics_ptr + row, maximum, row_live)
            tl.store(statistics_ptr + row + rows, denominator, row_live)


@triton.jit
def _loss_store_vjp(
    output,
    row_base,
    row_live,
    classes,
    num_classes,
    values,
    maximum,
    denominator,
    label,
    upstream,
    label_smoothing,
    label_mass,
    has_smoothing: tl.constexpr,
):
    p = tl.exp(values - maximum[:, None]) / denominator[:, None]
    target = (classes[None, :] == label[:, None]).to(tl.float32)
    if has_smoothing:
        target = label_mass * target + label_smoothing / num_classes
    gradient = (p - target) * upstream[:, None]
    live = row_live[:, None] & (classes < num_classes)[None, :]
    tl.store(output + row_base[:, None] + classes[None, :], gradient, live)


@triton.jit(do_not_specialize=["label_smoothing", "label_mass"])
def _cross_entropy_backward(
    logits_ptr,
    labels_ptr,
    upstream_ptr,
    grad_logits_ptr,
    statistics_ptr,
    rows,
    num_classes,
    row_shape: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    upstream_shape: tl.constexpr,
    upstream_strides: tl.constexpr,
    block_rows: tl.constexpr,
    block_classes: tl.constexpr,
    class_tiles: tl.constexpr,
    row_waves: tl.constexpr,
    label_smoothing,
    label_mass,
    has_smoothing: tl.constexpr,
    negate_logits: tl.constexpr = False,
    negate_labels: tl.constexpr = False,
    negate_upstream: tl.constexpr = False,
) -> None:
    class_stride: tl.constexpr = logit_strides[-1]
    for wave in range(row_waves):
        block = tl.program_id(0).to(tl.int64) + wave * tl.num_programs(0).to(tl.int64)
        row = block * block_rows + tl.arange(0, block_rows)
        row_live = row < rows
        classes = tl.arange(0, block_classes).to(tl.int64)
        row_base = row_offset(row, row_shape, logit_strides)
        label_row = row_offset(row, row_shape, label_strides)
        label = _bounded_class(tl.load(labels_ptr + label_row, row_live, 0), num_classes, negate_labels)
        upstream_row = row_offset(row, upstream_shape, upstream_strides)
        upstream = tl.load(upstream_ptr + upstream_row, row_live, 0)
        if negate_upstream:
            upstream = negate_float_bits(upstream)
        upstream = upstream.to(tl.float32)
        destination = row * num_classes
        maximum = tl.load(statistics_ptr + row, row_live, 0.0)
        denominator = tl.load(statistics_ptr + row + rows, row_live, 1.0)
        first_tile = tl.program_id(1).to(tl.int64)
        tile_step = tl.num_programs(1).to(tl.int64)
        for tile in range(first_tile, class_tiles, tile_step):
            columns = tile * block_classes + classes
            values = _loss_tile(logits_ptr, row_base, row_live, columns, num_classes, class_stride, negate_logits)
            _loss_store_vjp(
                grad_logits_ptr,
                destination,
                row_live,
                columns,
                num_classes,
                values,
                maximum,
                denominator,
                label,
                upstream,
                label_smoothing,
                label_mass,
                has_smoothing,
            )


@triton.jit
def _distogram_row_ce(
    logits,
    labels,
    rows,
    batch,
    query,
    key,
    valid,
    classes,
    class_block: tl.constexpr,
    class_tiles: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    negate_logits: tl.constexpr,
    negate_labels: tl.constexpr,
    tail_block: tl.constexpr,
    grad_logits=None,
    scale=None,
    live=None,
    need_ce: tl.constexpr = True,
):
    first_block: tl.constexpr = class_block // 2 if tail_block else class_block
    column = tl.arange(0, first_block)
    row_base = _pair_offset(rows, batch, query, key, classes, logit_strides)
    label_offset = _pair_offset(rows, batch, query, key, 1, label_strides)
    class_stride: tl.constexpr = 1 if logit_strides is None else logit_strides[-1]
    tail_values = None
    if tail_block:
        tail = first_block + tl.arange(0, tail_block)
        tail_values = _loss_tile(logits, row_base, valid, tail, classes, class_stride, negate_logits)
    first, maximum, denominator, _ = _loss_statistics(
        logits,
        row_base,
        valid,
        column,
        classes,
        class_stride,
        first_block,
        class_tiles,
        negate_logits,
        tail_values=tail_values,
    )
    label = _bounded_class(tl.load(labels + label_offset, valid, 0), classes, negate_labels)
    if grad_logits is not None:
        destination = rows * classes
        _distogram_store_vjp(
            grad_logits, destination, live, valid, column, classes, first, maximum, denominator, label, scale
        )
        if tail_block:
            _distogram_store_vjp(
                grad_logits, destination, live, valid, tail, classes, tail_values, maximum, denominator, label, scale
            )
        for start in range(class_block, tile_loop_bound(class_tiles * class_block, class_block), class_block):
            columns = start + column
            values = _loss_tile(logits, row_base, valid, columns, classes, class_stride, negate_logits)
            _distogram_store_vjp(
                grad_logits, destination, live, valid, columns, classes, values, maximum, denominator, label, scale
            )
    if need_ce:
        target = tl.load(logits + row_base + label * class_stride, valid, 0.0)
        if negate_logits:
            target = negate_float_bits(target)
        return tl.log(denominator) - (target.to(tl.float32) - maximum)


@triton.jit
def _distogram_store_vjp(
    destination,
    row_base,
    live,
    active,
    classes,
    num_classes,
    logits,
    maximum,
    denominator,
    label,
    scale,
):
    probability = tl.exp(logits - maximum[:, None]) / denominator[:, None]
    delta = probability - (classes[None, :] == label[:, None]).to(tl.float32)
    tl.store(
        destination + row_base[:, None] + classes[None, :],
        tl.where(active[:, None], delta * scale, 0.0),
        live[:, None] & (classes[None, :] < num_classes),
    )


@triton.jit
def _distogram_batch_scale(
    upstream_ptr,
    denominator_ptr,
    batch,
    batch_size,
    reduction_mode: tl.constexpr,
):
    denominator = tl.load(denominator_ptr + batch).to(tl.float32)
    if reduction_mode == 0:
        upstream = tl.load(upstream_ptr + batch).to(tl.float32)
    else:
        upstream = tl.load(upstream_ptr).to(tl.float32)
        if reduction_mode == 1:
            upstream = upstream / batch_size
    return upstream / denominator


@triton.jit(do_not_specialize=("program_start",))
def _distogram_backward(
    logits_ptr,
    labels_ptr,
    token_mask_ptr,
    upstream_ptr,
    denominator_ptr,
    grad_logits_ptr,
    rows_per_batch,
    num_tokens,
    num_classes,
    batch_size,
    wide_offsets: tl.constexpr,
    split_batch: tl.constexpr,
    reduction_mode: tl.constexpr,
    block_rows: tl.constexpr,
    block_classes: tl.constexpr,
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
    row_pid = tl.program_id(0)
    if program_start is not None:
        row_pid = paged_program_id(program_start)
    batch = _distogram_batch_tile(split_batch, batch_start)
    if split_batch:
        if batch >= batch_size:
            return
    if wide_offsets:
        row_pid = row_pid.to(tl.int64)
        batch = batch.to(tl.int64)
    row_offsets = row_pid * block_rows + tl.arange(0, block_rows)
    row_mask = row_offsets < rows_per_batch
    query_offsets = row_offsets // num_tokens
    key_offsets = row_offsets - query_offsets * num_tokens
    query = _token_offset(batch, query_offsets, num_tokens, mask_strides)
    key = _token_offset(batch, key_offsets, num_tokens, mask_strides)
    query_mask = tl.load(token_mask_ptr + query, mask=row_mask, other=0.0)
    key_mask = tl.load(token_mask_ptr + key, mask=row_mask, other=0.0)
    boolean_mask: tl.constexpr = token_mask_ptr.dtype.element_ty == tl.int1
    active = row_mask & (query_offsets != key_offsets)
    if boolean_mask:
        active &= (query_mask != 0) & (key_mask != 0)
    row = batch * rows_per_batch + row_offsets
    scale = _distogram_batch_scale(upstream_ptr, denominator_ptr, batch, batch_size, reduction_mode)
    if not boolean_mask:
        scale = (scale * query_mask.to(tl.float32) * key_mask.to(tl.float32))[:, None]
    _distogram_row_ce(
        logits_ptr,
        labels_ptr,
        row,
        batch,
        query_offsets,
        key_offsets,
        active,
        num_classes,
        block_classes,
        class_tiles,
        logit_strides,
        label_strides,
        negate_logits,
        negate_labels,
        tail_block,
        grad_logits=grad_logits_ptr,
        scale=scale,
        live=row_mask,
        need_ce=False,
    )
