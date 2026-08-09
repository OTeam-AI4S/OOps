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
):
    first = _loss_tile(logits, row_base, row_live, classes, num_classes, class_stride, negate)
    maximum = tl.max(first, 1)
    safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
    denominator = tl.sum(tl.exp(first - safe_max[:, None]), 1)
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
        denominator = denominator * tl.exp(maximum - next_safe_max) + tl.sum(tl.exp(values - next_safe_max[:, None]), 1)
        if has_smoothing:
            live = row_live[:, None] & (columns < num_classes)[None, :]
            # Recenter the preceding classes before adding this tile's contribution.
            uniform_gap += (next_safe_max - safe_max) * (start * inverse_classes)
            uniform_gap += tl.sum(tl.where(live, (next_safe_max[:, None] - values) * inverse_classes, 0.0), 1)
        maximum = next_max
        safe_max = next_safe_max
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
        first, maximum, denominator, _ = _loss_statistics(
            logits_ptr,
            row_base,
            row_live,
            classes,
            num_classes,
            class_stride,
            block_classes,
            class_tiles,
            negate_logits,
        )
        label = _bounded_class(tl.load(labels_ptr + label_row, row_live, 0), num_classes, negate_labels)
        upstream_row = row_offset(row, upstream_shape, upstream_strides)
        upstream = tl.load(upstream_ptr + upstream_row, row_live, 0)
        if negate_upstream:
            upstream = negate_float_bits(upstream)
        upstream = upstream.to(tl.float32)
        destination = row * num_classes
        _loss_store_vjp(
            grad_logits_ptr,
            destination,
            row_live,
            classes,
            num_classes,
            first,
            maximum,
            denominator,
            label,
            upstream,
            label_smoothing,
            label_mass,
            has_smoothing,
        )
        for start in range(block_classes, tile_loop_bound(class_tiles * block_classes, block_classes), block_classes):
            columns = start + classes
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
):
    column = tl.arange(0, class_block)
    row_base = _pair_offset(rows, batch, query, key, classes, logit_strides)
    label_offset = _pair_offset(rows, batch, query, key, 1, label_strides)
    class_stride: tl.constexpr = 1 if logit_strides is None else logit_strides[-1]
    _, maximum, denominator, _ = _loss_statistics(
        logits, row_base, valid, column, classes, class_stride, class_block, class_tiles
    )
    label = _bounded_class(tl.load(labels + label_offset, valid, 0), classes).to(tl.int64)
    target = tl.load(logits + row_base + label * class_stride, valid, 0.0).to(tl.float32)
    return tl.log(denominator) - (target - maximum)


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
    boolean_mask: tl.constexpr,
):
    probability = tl.exp(logits - maximum[:, None]) / denominator[:, None]
    delta = probability - (classes[None, :] == label[:, None]).to(tl.float32)
    if boolean_mask:
        grad = delta * scale
    else:
        grad = delta * scale[:, None]
    tl.store(
        destination + row_base[:, None] + classes[None, :],
        tl.where(active[:, None], grad, 0.0),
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
    classes = tl.arange(0, block_classes)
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
    row_base = _pair_offset(row, batch, query_offsets, key_offsets, num_classes, logit_strides)
    label_offset = _pair_offset(row, batch, query_offsets, key_offsets, 1, label_strides)
    class_stride: tl.constexpr = 1 if logit_strides is None else logit_strides[-1]
    destination = row * num_classes
    first, maximum, denominator, _ = _loss_statistics(
        logits_ptr, row_base, active, classes, num_classes, class_stride, block_classes, class_tiles
    )
    label = _bounded_class(tl.load(labels_ptr + label_offset, active, 0), num_classes)
    scale = _distogram_batch_scale(upstream_ptr, denominator_ptr, batch, batch_size, reduction_mode)
    if not boolean_mask:
        scale = scale * query_mask.to(tl.float32) * key_mask.to(tl.float32)
    _distogram_store_vjp(
        grad_logits_ptr,
        destination,
        row_mask,
        active,
        classes,
        num_classes,
        first,
        maximum,
        denominator,
        label,
        scale,
        boolean_mask,
    )
    for start in range(block_classes, tile_loop_bound(class_tiles * block_classes, block_classes), block_classes):
        columns = start + classes
        logits = _loss_tile(logits_ptr, row_base, active, columns, num_classes, class_stride, False)
        _distogram_store_vjp(
            grad_logits_ptr,
            destination,
            row_mask,
            active,
            columns,
            num_classes,
            logits,
            maximum,
            denominator,
            label,
            scale,
            boolean_mask,
        )
