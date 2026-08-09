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

from oops.core.triton import round_tf32, tile_loop_bound

from ..mask import MASK_KEY, MASK_PAIR

LOG2E = tl.constexpr(1.4426950408889634)
MASKED_LOGIT = tl.constexpr(-float("inf"))


@triton.jit
def _pack_attention_pair(first, second):
    low = first.to(tl.uint32, bitcast=True).to(tl.uint64)
    high = second.to(tl.uint32, bitcast=True).to(tl.uint64)
    return (low | (high << 32)).to(tl.int64, bitcast=True)


@triton.jit
def pack_softmax_statistics(max_score, normalizer):
    # Keep the centered normalizer separate from the potentially large logit offset.
    empty = normalizer == 0.0
    center = tl.where(empty, 0.0, max_score)
    log_mass = tl.log2(tl.where(empty, float("inf"), normalizer))
    return _pack_attention_pair(center, log_mass)


@triton.jit
def _unpack_attention_pair(statistics):
    bits = statistics.to(tl.uint64, bitcast=True)
    center = bits.to(tl.uint32).to(tl.float32, bitcast=True)
    log_mass = (bits >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return center, log_mass


@triton.jit
def unpack_softmax_statistics(statistics):
    return _unpack_attention_pair(statistics)


@triton.jit
def attention_probabilities(scores, center, log_mass):
    return tl.exp2(tl.fma(scores - center, LOG2E, -log_mass))


@triton.jit
def _masked_attention_product(weights, values, allowed, input_precision: tl.constexpr, accumulator=None):
    rows: tl.constexpr = weights.shape[0]
    keys: tl.constexpr = weights.shape[1]
    channels: tl.constexpr = values.shape[1]
    if accumulator is None:
        accumulator = tl.zeros((rows, channels), tl.float32)
    weights = tl.where(allowed, weights, 0.0)
    finite_values = tl.abs(values) < float("inf")
    if tl.max((~finite_values).to(tl.int32)) > 0:
        product = tl.dot(
            tl.where(tl.abs(weights) < float("inf"), weights, 0.0),
            tl.where(finite_values, values, 0.0),
            accumulator,
            input_precision=input_precision,
        )
        # Reintroduce only the nonfinite terms belonging to kept pairs.
        for key in range(keys):
            left_index = tl.full((rows, 1), key, tl.int32)
            right_index = tl.full((1, channels), key, tl.int32)
            left = tl.gather(weights, left_index, 1).reshape(rows).to(tl.float32)
            right = tl.gather(values, right_index, 0).reshape(channels).to(tl.float32)
            keep = tl.gather(allowed, left_index, 1).reshape(rows)
            finite_term = (tl.abs(left) < float("inf"))[:, None] & (tl.abs(right) < float("inf"))[None, :]
            product += tl.where(keep[:, None] & ~finite_term, left[:, None] * right[None, :], 0.0)
    else:
        product = tl.dot(weights, values, accumulator, input_precision=input_precision)
    return product


@triton.jit
def attention_score_dot(
    scores,
    values,
    input_precision: tl.constexpr,
    accumulator=None,
    allowed=None,
):
    tf32_available: tl.constexpr = tl.target_info.cuda_capability_geq(8, 0)
    precision: tl.constexpr = ("tf32" if tf32_available else "ieee") if values.dtype == tl.float16 else input_precision
    if values.dtype == tl.float16:
        factors = round_tf32(scores) if tf32_available else scores
        operands = values.to(tl.float32)
    else:
        factors = scores.to(values.dtype)
        operands = values
    if allowed is None:
        product = tl.dot(factors, operands, accumulator, input_precision=precision)
    else:
        product = _masked_attention_product(factors, operands, allowed, precision, accumulator)
    return product


@triton.jit
def _probability_weights(probabilities, value_dtype: tl.constexpr):
    if value_dtype == tl.float16:
        # Probabilities are at most one, so they can use the full half subnormal range.
        probabilities *= 32768.0
    return probabilities.to(value_dtype)


@triton.jit
def _probability_product(weights, values, input_precision: tl.constexpr, accumulator=None, allowed=None):
    if values.dtype == tl.float16 and accumulator is not None:
        accumulator *= 32768.0
    if allowed is None:
        product = tl.dot(weights, values, accumulator, input_precision=input_precision)
    else:
        product = _masked_attention_product(weights, values, allowed, input_precision, accumulator)
    if values.dtype == tl.float16:
        product *= 1.0 / 32768.0
    return product


@triton.jit
def attention_probability_dot(probabilities, values, input_precision: tl.constexpr, accumulator=None, allowed=None):
    weights = _probability_weights(probabilities, values.dtype)
    return _probability_product(weights, values, input_precision, accumulator, allowed)


@triton.jit
def attention_value_weights(scores, max_score, normalizer, value_mass, value_dtype: tl.constexpr):
    new_max = tl.maximum(max_score, tl.max(scores, axis=1))
    # Clamp only the exponential reference to avoid -inf - -inf on fully masked rows.
    safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
    old_scale = tl.exp2((max_score - safe_max) * LOG2E)
    probabilities = tl.exp2((scores - safe_max[:, None]) * LOG2E)
    old_mass = normalizer * old_scale
    normalizer = old_mass + tl.sum(probabilities, axis=1)

    if value_dtype == tl.float32:
        inverse = 1.0 / tl.where(normalizer == 0.0, 1.0, normalizer)
        weights = probabilities * inverse[:, None]
        old_scale = old_mass * inverse
        value_mass = normalizer
    else:
        # Normalize PV by the mass of the weights actually used by the dot.
        # Otherwise even a constant V shifts the saved output and hence dO.O.
        # Keep the unrounded normalizer for the backward softmax probabilities.
        weights = _probability_weights(probabilities, value_dtype)
        block_mass = tl.sum(weights.to(tl.float32), axis=1)
        if value_dtype == tl.float16:
            block_mass *= 1.0 / 32768.0
        value_mass = value_mass * old_scale + block_mass
    return weights, old_scale, new_max, normalizer, value_mass


@triton.jit
def attention_value_update(
    accumulator,
    weights,
    old_weight,
    value,
    input_precision: tl.constexpr,
    fuse_value_accumulator: tl.constexpr = False,
    allowed=None,
):
    previous = accumulator * old_weight[:, None]
    if fuse_value_accumulator:
        return _probability_product(weights, value, input_precision, previous, allowed)
    return previous + _probability_product(weights, value, input_precision, allowed=allowed)


@triton.jit
def normalize_attention_output(accumulator, value_mass, value_dtype: tl.constexpr):
    empty = value_mass == 0.0
    if value_dtype != tl.float32:
        divisor = tl.where(empty, 1.0, value_mass)
        accumulator /= divisor[:, None]
    return tl.where(empty[:, None], 0.0, accumulator)


@triton.jit
def attention_score_gradient(scores, probabilities, grad_probabilities, delta):
    return tl.where(scores == MASKED_LOGIT, 0.0, probabilities * (grad_probabilities - delta))


@triton.jit
def softmax_backward_dscores(
    scores,
    statistics,
    grad_output,
    value,
    delta,
    input_precision: tl.constexpr,
):
    r"""Backpropagate the normalized attention scores."""
    center, log_mass = unpack_softmax_statistics(statistics)
    probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
    grad_probabilities = tl.dot(grad_output, tl.trans(value), input_precision=input_precision)
    grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])
    return probabilities, grad_scores


_MASK_KEY = tl.constexpr(MASK_KEY)
_MASK_PAIR = tl.constexpr(MASK_PAIR)


@triton.jit
def _load_tile(pointers, mask, other, even: tl.constexpr):
    if even:
        return tl.load(pointers)
    return tl.load(pointers, mask=mask, other=other)


@triton.jit
def attention_bias_tile(pointers, mask, other, even: tl.constexpr, key_stride):
    bias = _load_tile(pointers, mask, other, even).to(tl.float32)
    if key_stride == 0:
        # Cancel finite row shifts before they can round distinct scores together.
        bias = tl.where(tl.abs(bias) < float("inf"), 0.0, bias)
    return bias


# Widen roots before stride multiplication; widening a wrapped product is too late.


@triton.jit
def _mask_batch_offset(batch, stride, layout):
    if len(layout) == 0:
        return batch * stride
    offset = tl.full((), 0, tl.int64)
    for axis in tl.static_range(len(layout) - 1, -1, -1):
        extent, axis_stride = layout[axis]
        offset += batch % extent * axis_stride
        batch //= extent
    return offset


@triton.jit
def _program_index(axis: tl.constexpr, grid_offsets):
    index = tl.program_id(axis)
    if grid_offsets[axis] is not None:
        index = index.to(tl.int64) + tl.cast(grid_offsets[axis], tl.int64)
    return index


@triton.jit
def _token_block(split_token_grid: tl.constexpr, grid_offsets):
    tile = _program_index(1, grid_offsets)
    if split_token_grid:
        tile = tile + _program_index(2, grid_offsets).to(tl.int64) * tl.num_programs(1)
    return tile


@triton.jit
def masked_attention_has_nan(tile, active):
    return tl.max(((tile != tile) & active).to(tl.int32)) != 0


@triton.jit(noinline=True)
def _masked_attention_phase(phase: tl.constexpr, operands, config):
    phase(*operands, *config, handle_masked_nonfinite=True)


@triton.jit(repr=lambda specialization: specialization.constants["phase"].__name__)
def masked_attention_tile(phase: tl.constexpr, operands, config):
    if phase(*operands, *config, handle_masked_nonfinite=False):
        tl.debug_barrier()
        _masked_attention_phase(phase, operands, config)


@triton.jit
def attention_forward_scores(
    query,
    q_rows,
    k_base,
    b_base,
    m_base,
    key_start,
    key_offsets,
    query_offsets,
    query_mask,
    channel_offsets,
    channel_mask,
    key_length,
    scale,
    key_token_stride,
    key_channel_stride,
    query_channel_stride,
    bias_key_stride,
    mask_key_stride,
    mask_query_stride,
    head_size: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    staged_head: tl.constexpr,
    fuse_bias: tl.constexpr = True,
):
    keys = key_start + key_offsets
    key_mask = keys < key_length
    key_keep = key_mask
    if mask_kind == _MASK_KEY:
        key_keep &= _load_tile(m_base + keys * mask_key_stride, key_mask, 0, even_key).to(tl.int1)
    k_rows = k_base + key_start * key_token_stride
    kv_mask = key_keep[:, None] & channel_mask[None, :]
    even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)
    if not staged_head:
        key = _load_tile(k_rows + channel_offsets[None, :] * key_channel_stride, kv_mask, 0.0, even_kv)
        scores = tl.dot(query, tl.trans(key), input_precision=input_precision)
    else:
        scores = value_feature_dot(
            q_rows,
            k_rows,
            query_mask,
            key_keep,
            query_channel_stride,
            key_channel_stride,
            head_size,
            block_query,
            block_key,
            block_channel,
            input_precision,
        )

    if has_bias:
        bias = attention_bias_tile(
            b_base + key_start * bias_key_stride,
            query_mask[:, None] & key_mask[None, :],
            0.0,
            even_query & even_key,
            bias_key_stride,
        )
        scores = tl.fma(scores, scale, bias) if fuse_bias else scores * scale + bias
    else:
        scores = scores * scale

    allowed = tl.full((block_query, block_key), True, tl.int1)
    if mask_kind == _MASK_KEY:
        scores = tl.where(key_keep[None, :], scores, MASKED_LOGIT)
    elif mask_kind == _MASK_PAIR:
        keep = tl.load(
            m_base + query_offsets[:, None] * mask_query_stride + keys[None, :] * mask_key_stride,
            mask=query_mask[:, None] & key_mask[None, :],
            other=0,
        ).to(tl.int1)
        allowed = keep
        scores = tl.where(keep, scores, MASKED_LOGIT)

    # Out-of-range keys must not enter softmax; query tails are masked at stores.
    if not even_key:
        scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
    return scores, key_keep, allowed


@triton.jit
def _flash_attention_forward(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    output_ptr,
    lse_ptr,
    public_output_ptr,
    query_batch_stride,
    query_group_stride,
    query_token_stride,
    query_head_stride,
    query_channel_stride,
    key_batch_stride,
    key_group_stride,
    key_token_stride,
    key_head_stride,
    key_channel_stride,
    value_batch_stride,
    value_group_stride,
    value_token_stride,
    value_head_stride,
    value_channel_stride,
    mask_batch_stride,
    mask_group_stride,
    mask_head_stride,
    mask_query_stride,
    mask_key_stride,
    mask_batch_layout,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    output_batch_stride,
    output_group_stride,
    output_token_stride,
    output_head_stride,
    output_channel_stride,
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    bias_groups,
    scale,
    grid_offsets,
    head_size: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    write_lse: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    split_token_grid: tl.constexpr,
    wide_offsets: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    batch_group_head = _program_index(0, grid_offsets).to(tl.int64)
    staged_head: tl.constexpr = head_size > block_channel
    value_dtype: tl.constexpr = value_ptr.dtype.element_ty
    query_block = _token_block(split_token_grid, grid_offsets)
    if wide_offsets:
        query_block = query_block.to(tl.int64)
    if split_token_grid and query_block * block_query >= query_length:
        return False
    heads_per_batch = tl.cast(num_groups, tl.int64) * num_heads
    batch = batch_group_head // heads_per_batch
    group_head = batch_group_head - batch * heads_per_batch
    group = group_head // num_heads
    head = group_head - group * num_heads
    bias_group = tl.where(bias_groups == 1, 0, group)

    query_offsets = query_block * block_query + tl.arange(0, block_query).to(index_dtype)
    key_offsets = tl.arange(0, block_key).to(index_dtype)
    channel_offsets = tl.arange(0, block_channel).to(index_dtype)
    if staged_head:
        query_offsets = query_offsets.to(tl.int64)
        channel_offsets = channel_offsets.to(tl.int64)
    query_mask = query_offsets < query_length
    channel_mask = channel_offsets < head_size

    q_rows = (
        query_ptr
        + (batch * query_batch_stride + group * query_group_stride + head * query_head_stride)
        + query_offsets[:, None] * query_token_stride
    )
    query = None
    if not staged_head:
        query = _load_tile(
            q_rows + channel_offsets[None, :] * query_channel_stride,
            query_mask[:, None] & channel_mask[None, :],
            0.0,
            even_query & even_head_size,
        )

    k_base = (
        key_ptr
        + (batch * key_batch_stride + group * key_group_stride + head * key_head_stride)
        + key_offsets[:, None] * key_token_stride
    )
    v_base = (
        value_ptr
        + (batch * value_batch_stride + group * value_group_stride + head * value_head_stride)
        + key_offsets[:, None] * value_token_stride
    )
    o_rows = (
        output_ptr
        + (batch * output_batch_stride + group * output_group_stride + head * output_head_stride)
        + query_offsets[:, None] * output_token_stride
    )
    b_base = (
        bias_ptr
        + (batch * bias_batch_stride + bias_group * bias_group_stride + head * bias_head_stride)
        + query_offsets[:, None] * bias_query_stride
        + key_offsets[None, :] * bias_key_stride
    )
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )

    feature_bound = tile_loop_bound(head_size, block_channel)
    max_score = tl.full((block_query,), MASKED_LOGIT, tl.float32)
    normalizer = tl.zeros((block_query,), tl.float32)
    value_mass = tl.zeros((block_query,), tl.float32)
    accumulator = tl.zeros((block_query, block_channel), tl.float32)

    for key_start in range(0, tl.cast(key_length, index_dtype), block_key):
        key_start = tl.multiple_of(tl.cast(key_start, index_dtype), block_key)
        scores, key_keep, allowed = attention_forward_scores(
            query,
            q_rows,
            k_base,
            b_base,
            m_base,
            key_start,
            key_offsets,
            query_offsets,
            query_mask,
            channel_offsets,
            channel_mask,
            key_length,
            scale,
            key_token_stride,
            key_channel_stride,
            query_channel_stride,
            bias_key_stride,
            mask_key_stride,
            mask_query_stride,
            head_size,
            mask_kind,
            has_bias,
            even_query,
            even_key,
            even_head_size,
            block_query,
            block_key,
            block_channel,
            input_precision,
            staged_head,
        )
        allowed = allowed if mask_kind == _MASK_PAIR and handle_masked_nonfinite else None
        v_rows = v_base + key_start * value_token_stride
        kv_mask = key_keep[:, None] & channel_mask[None, :]
        even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)
        weights, old_weight, max_score, normalizer, value_mass = attention_value_weights(
            scores, max_score, normalizer, value_mass, value_dtype
        )
        if staged_head:
            for first in tl.range(0, feature_bound, block_channel, num_stages=1, loop_unroll_factor=1):
                channels = tl.cast(first, tl.int64) + channel_offsets
                active = channels < head_size
                o_ptrs = o_rows + channels[None, :] * output_channel_stride
                o_mask = query_mask[:, None] & active[None, :]
                previous = tl.load(o_ptrs, mask=o_mask & (key_start > 0), other=0.0)
                value = tl.load(
                    v_rows + channels[None, :] * value_channel_stride,
                    mask=key_keep[:, None] & active[None, :],
                    other=0.0,
                )
                partial = attention_value_update(
                    previous,
                    weights,
                    old_weight,
                    value,
                    input_precision,
                    allowed=allowed,
                )
                tl.store(o_ptrs, partial, mask=o_mask)
            tl.debug_barrier()
        else:
            v_ptrs = v_rows + channel_offsets[None, :] * value_channel_stride
            value = _load_tile(v_ptrs, kv_mask, 0.0, even_kv)
            accumulator = attention_value_update(
                accumulator, weights, old_weight, value, input_precision, allowed=allowed
            )

    if public_output_ptr is not None:
        public_rows = (
            public_output_ptr
            + (batch * output_batch_stride + group * output_group_stride + head * output_head_stride)
            + query_offsets[:, None] * output_token_stride
        )
    if staged_head:
        for first in tl.range(0, feature_bound, block_channel, num_stages=1, loop_unroll_factor=1):
            channels = tl.cast(first, tl.int64) + channel_offsets
            o_ptrs = o_rows + channels[None, :] * output_channel_stride
            o_mask = query_mask[:, None] & (channels[None, :] < head_size)
            partial = tl.load(o_ptrs, mask=o_mask, other=0.0)
            normalized = normalize_attention_output(partial, value_mass, value_dtype)
            if check_mask:
                mask_contaminated |= masked_attention_has_nan(normalized, o_mask)
            tl.store(o_ptrs, normalized, mask=o_mask)
            if public_output_ptr is not None:
                public_ptrs = public_rows + channels[None, :] * output_channel_stride
                tl.store(public_ptrs, normalized, mask=o_mask)
    else:
        output = normalize_attention_output(accumulator, value_mass, value_dtype)
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(output, query_mask[:, None] & channel_mask[None, :])
        o_base = o_rows + channel_offsets[None, :] * output_channel_stride
        if even_query & even_head_size:
            tl.store(o_base, output)
        elif even_head_size:
            tl.store(o_base, output, mask=query_mask[:, None])
        elif even_query:
            tl.store(o_base, output, mask=channel_mask[None, :])
        else:
            tl.store(o_base, output, mask=query_mask[:, None] & channel_mask[None, :])
        if public_output_ptr is not None:
            public_base = public_rows + channel_offsets[None, :] * output_channel_stride
            keep_query = True if even_query else query_mask[:, None]
            keep_channel = True if even_head_size else channel_mask[None, :]
            tl.store(public_base, output, mask=keep_query & keep_channel)
    if write_lse:
        lse_base = (
            lse_ptr
            + (batch * lse_batch_stride + group * lse_group_stride + head * lse_head_stride)
            + query_offsets * lse_token_stride
        )
        lse_value = pack_softmax_statistics(max_score, normalizer)
        if even_query:
            tl.store(lse_base, lse_value)
        else:
            tl.store(lse_base, lse_value, mask=query_mask)
    return mask_contaminated


@triton.jit
def _flash_attention_backward_preprocess(
    output_ptr,
    grad_output_ptr,
    delta_ptr,
    output_batch_stride,
    output_group_stride,
    output_token_stride,
    output_head_stride,
    output_channel_stride,
    grad_output_batch_stride,
    grad_output_group_stride,
    grad_output_token_stride,
    grad_output_head_stride,
    grad_output_channel_stride,
    delta_batch_stride,
    delta_group_stride,
    delta_head_stride,
    delta_token_stride,
    num_groups,
    query_length,
    num_heads,
    head_size: tl.constexpr,
    even_query: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_channel: tl.constexpr,
    split_token_grid: tl.constexpr,
    grid_offsets=(None, None, None),
) -> None:

    batch_group_head = _program_index(0, grid_offsets).to(tl.int64)
    query_block = _token_block(split_token_grid, grid_offsets).to(tl.int64)
    if split_token_grid and query_block * block_query >= query_length:
        return
    heads_per_batch = tl.cast(num_groups, tl.int64) * num_heads
    batch = batch_group_head // heads_per_batch
    group_head = batch_group_head - batch * heads_per_batch
    group = group_head // num_heads
    head = group_head - group * num_heads

    query_offsets = query_block * block_query + tl.arange(0, block_query).to(tl.int64)
    channel_offsets = tl.arange(0, block_channel).to(tl.int64)
    o_base = (
        output_ptr
        + batch * output_batch_stride
        + group * output_group_stride
        + head * output_head_stride
        + query_offsets[:, None] * output_token_stride
        + channel_offsets[None, :] * output_channel_stride
    )
    do_base = (
        grad_output_ptr
        + batch * grad_output_batch_stride
        + group * grad_output_group_stride
        + head * grad_output_head_stride
        + query_offsets[:, None] * grad_output_token_stride
        + channel_offsets[None, :] * grad_output_channel_stride
    )
    if even_query & even_head_size:
        output = tl.load(o_base).to(tl.float32)
        grad_output = tl.load(do_base).to(tl.float32)
    elif even_head_size:
        output = tl.load(o_base, mask=query_offsets[:, None] < query_length, other=0.0).to(tl.float32)
        grad_output = tl.load(do_base, mask=query_offsets[:, None] < query_length, other=0.0).to(tl.float32)
    else:
        load_mask = (query_offsets[:, None] < query_length) & (channel_offsets[None, :] < head_size)
        output = tl.load(o_base, mask=load_mask, other=0.0).to(tl.float32)
        grad_output = tl.load(do_base, mask=load_mask, other=0.0).to(tl.float32)
    delta = tl.sum(output * grad_output, axis=1)
    if head_size > block_channel:
        feature_bound = tile_loop_bound(head_size, block_channel)
        for start in range(block_channel, feature_bound, block_channel):
            channel_mask = tl.cast(start, tl.int64) + channel_offsets < head_size
            mask = (query_offsets < query_length)[:, None] & channel_mask[None, :]
            out_tile = tl.load(o_base + tl.cast(start, tl.int64) * output_channel_stride, mask, 0.0).to(tl.float32)
            grad_tile = tl.load(do_base + tl.cast(start, tl.int64) * grad_output_channel_stride, mask, 0.0).to(
                tl.float32
            )
            delta += tl.sum(out_tile * grad_tile, axis=1)
    delta_base = (
        delta_ptr
        + batch * delta_batch_stride
        + group * delta_group_stride
        + head * delta_head_stride
        + query_offsets * delta_token_stride
    )
    if even_query:
        tl.store(delta_base, delta)
    else:
        tl.store(delta_base, delta, mask=query_offsets < query_length)


@triton.jit
def _accumulate_feature_gradient(
    pointers,
    mask,
    scores,
    operand,
    first,
    scale,
    input_precision: tl.constexpr,
    allowed=None,
    keep_rows=None,
    score_gradient: tl.constexpr = False,
):
    previous = tl.load(pointers, mask & ~first, 0.0)
    if score_gradient:
        partial = attention_score_dot(scores, operand, input_precision, previous, allowed)
    else:
        partial = attention_probability_dot(scores, operand, input_precision, previous, allowed)
    scaled = partial * scale
    if keep_rows is not None:
        scaled = tl.where(keep_rows[:, None], scaled, 0.0)
    tl.store(pointers, scaled, mask)
    return scaled


@triton.jit
def _flash_attention_backward_query(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    grad_output_ptr,
    output_ptr,
    grad_query_ptr,
    grad_bias_ptr,
    query_batch_stride,
    query_group_stride,
    query_token_stride,
    query_head_stride,
    query_channel_stride,
    key_batch_stride,
    key_group_stride,
    key_token_stride,
    key_head_stride,
    key_channel_stride,
    value_batch_stride,
    value_group_stride,
    value_token_stride,
    value_head_stride,
    value_channel_stride,
    mask_batch_stride,
    mask_group_stride,
    mask_head_stride,
    mask_query_stride,
    mask_key_stride,
    mask_batch_layout,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    grad_output_batch_stride,
    grad_output_group_stride,
    grad_output_token_stride,
    grad_output_head_stride,
    grad_output_channel_stride,
    output_batch_stride,
    output_group_stride,
    output_token_stride,
    output_head_stride,
    output_channel_stride,
    grad_query_batch_stride,
    grad_query_group_stride,
    grad_query_token_stride,
    grad_query_head_stride,
    grad_query_channel_stride,
    grad_bias_batch_stride,
    grad_bias_group_stride,
    grad_bias_head_stride,
    grad_bias_query_stride,
    grad_bias_key_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    bias_groups,
    scale,
    grid_offsets,
    head_size: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    need_grad_query: tl.constexpr,
    need_grad_bias: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    split_token_grid: tl.constexpr,
    wide_offsets: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32

    batch_group_head = _program_index(0, grid_offsets).to(tl.int64)
    resident_head: tl.constexpr = head_size <= block_channel
    query_block = _token_block(split_token_grid, grid_offsets)
    if wide_offsets:
        query_block = query_block.to(tl.int64)
    if split_token_grid and query_block * block_query >= query_length:
        return False
    heads_per_batch = tl.cast(num_groups, tl.int64) * num_heads
    batch = batch_group_head // heads_per_batch
    group_head = batch_group_head - batch * heads_per_batch
    group = group_head // num_heads
    head = group_head - group * num_heads
    bias_group = tl.where(bias_groups == 1, 0, group)
    even_tile: tl.constexpr = even_query & even_head_size

    query_offsets = query_block * block_query + tl.arange(0, block_query).to(index_dtype)
    key_offsets = tl.arange(0, block_key).to(index_dtype)
    channel_offsets = tl.arange(0, block_channel).to(index_dtype)
    if head_size > block_channel:
        query_offsets = query_offsets.to(tl.int64)
    query_mask = query_offsets < query_length
    channel_mask = channel_offsets < head_size
    q_mask = query_mask[:, None] & channel_mask[None, :]

    q_rows = (
        query_ptr
        + (batch * query_batch_stride + group * query_group_stride + head * query_head_stride)
        + query_offsets[:, None] * query_token_stride
    )
    do_rows = (
        grad_output_ptr
        + (batch * grad_output_batch_stride + group * grad_output_group_stride + head * grad_output_head_stride)
        + query_offsets[:, None] * grad_output_token_stride
    )
    row_base = (batch * lse_batch_stride + group * lse_group_stride + head * lse_head_stride) + (
        query_offsets * lse_token_stride
    )
    saved_lse = _load_tile(lse_ptr + row_base, query_mask, 0, even_query)
    center, log_mass = unpack_softmax_statistics(saved_lse)
    query = None
    if resident_head:
        query = _load_tile(q_rows + channel_offsets[None, :] * query_channel_stride, q_mask, 0.0, even_tile)
        grad_output = _load_tile(
            do_rows + channel_offsets[None, :] * grad_output_channel_stride, q_mask, 0.0, even_tile
        )
        output = _load_tile(
            output_ptr
            + (batch * output_batch_stride + group * output_group_stride + head * output_head_stride)
            + query_offsets[:, None] * output_token_stride
            + channel_offsets[None, :] * output_channel_stride,
            q_mask,
            0.0,
            even_tile,
        )
        delta = tl.sum(output.to(tl.float32) * grad_output.to(tl.float32), axis=1)
        tl.store(delta_ptr + row_base, delta, mask=query_mask)
    else:
        delta = _load_tile(delta_ptr + row_base, query_mask, 0.0, even_query)
    if need_grad_query and resident_head:
        grad_query = tl.zeros((block_query, block_channel), tl.float32)

    k_base = (
        key_ptr
        + (batch * key_batch_stride + group * key_group_stride + head * key_head_stride)
        + key_offsets[:, None] * key_token_stride
    )
    v_group = value_ptr + batch * value_batch_stride + group * value_group_stride + head * value_head_stride
    v_base = v_group + key_offsets[:, None] * value_token_stride
    b_base = (
        bias_ptr
        + (batch * bias_batch_stride + bias_group * bias_group_stride + head * bias_head_stride)
        + query_offsets[:, None] * bias_query_stride
        + key_offsets[None, :] * bias_key_stride
    )
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )
    db_base = (
        grad_bias_ptr
        + (batch * grad_bias_batch_stride + bias_group * grad_bias_group_stride + head * grad_bias_head_stride)
        + query_offsets[:, None] * grad_bias_query_stride
        + key_offsets[None, :] * grad_bias_key_stride
    )

    dq_rows = (
        grad_query_ptr
        + (batch * grad_query_batch_stride + group * grad_query_group_stride + head * grad_query_head_stride)
        + query_offsets[:, None] * grad_query_token_stride
    )
    for key_start in range(0, tl.cast(key_length, index_dtype), block_key):
        key_start = tl.multiple_of(tl.cast(key_start, index_dtype), block_key)
        keys = key_start + key_offsets
        key_mask = keys < key_length
        key_keep = key_mask
        if mask_kind == _MASK_KEY:
            key_keep &= _load_tile(m_base + keys * mask_key_stride, key_mask, 0, even_key).to(tl.int1)
        kv_mask = key_keep[:, None] & channel_mask[None, :]
        even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)
        k_rows = k_base + key_start * key_token_stride
        v_rows = v_base + key_start * value_token_stride
        if resident_head:
            key = _load_tile(k_rows + channel_offsets[None, :] * key_channel_stride, kv_mask, 0.0, even_kv)
        if resident_head:
            scores = tl.dot(query, tl.trans(key), input_precision=input_precision)
        else:
            scores = value_feature_dot(
                q_rows,
                k_rows,
                query_mask,
                key_keep,
                query_channel_stride,
                key_channel_stride,
                head_size,
                block_query,
                block_key,
                block_channel,
                input_precision,
            )

        if has_bias:
            bias = attention_bias_tile(
                b_base + key_start * bias_key_stride,
                query_mask[:, None] & key_mask[None, :],
                MASKED_LOGIT,
                even_query & even_key,
                bias_key_stride,
            )
            scores = tl.fma(scores, scale, bias)
        else:
            scores = scores * scale
        allowed = None
        if mask_kind == _MASK_KEY:
            scores = tl.where(key_keep[None, :], scores, MASKED_LOGIT)
        elif mask_kind == _MASK_PAIR:
            keep = tl.load(
                m_base + query_offsets[:, None] * mask_query_stride + keys[None, :] * mask_key_stride,
                mask=query_mask[:, None] & key_mask[None, :],
                other=0,
            ).to(tl.int1)
            allowed = keep if handle_masked_nonfinite else None
            scores = tl.where(keep, scores, MASKED_LOGIT)
        if not even_key:
            scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
        probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
        if resident_head:
            value = _load_tile(v_rows + channel_offsets[None, :] * value_channel_stride, kv_mask, 0.0, even_kv)
            grad_probabilities = tl.dot(grad_output, tl.trans(value), input_precision=input_precision)
        else:
            grad_probabilities = value_feature_dot(
                do_rows,
                v_rows,
                query_mask,
                key_keep,
                grad_output_channel_stride,
                value_channel_stride,
                head_size,
                block_query,
                block_key,
                block_channel,
                input_precision,
            )
        grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])
        if need_grad_query:
            if resident_head:
                grad_query = attention_score_dot(
                    grad_scores,
                    key,
                    input_precision,
                    grad_query,
                    allowed,
                )
            else:
                feature_bound = tile_loop_bound(head_size, block_channel)
                for start in range(0, feature_bound, block_channel):
                    features = tl.cast(start, tl.int64) + channel_offsets
                    active = features < head_size
                    k_mask = key_keep[:, None] & active[None, :]
                    dq_mask = query_mask[:, None] & active[None, :]
                    dq_ptrs = dq_rows + features[None, :] * grad_query_channel_stride
                    key_tile = _load_tile(k_rows + features[None, :] * key_channel_stride, k_mask, 0.0, even_kv)
                    step_scale = tl.where(key_start + block_key >= key_length, scale, 1.0)
                    current_query_grad = _accumulate_feature_gradient(
                        dq_ptrs,
                        dq_mask,
                        grad_scores,
                        key_tile,
                        key_start == 0,
                        step_scale,
                        input_precision,
                        allowed,
                        score_gradient=True,
                    )
                    if check_mask and key_start + block_key >= key_length:
                        mask_contaminated |= masked_attention_has_nan(current_query_grad, dq_mask)
                # The next sequence tile reads the feature accumulators in this CTA's output rows.
                tl.debug_barrier()
        if need_grad_bias:
            tl.store(
                db_base + key_start * grad_bias_key_stride,
                grad_scores,
                mask=query_mask[:, None] & key_mask[None, :],
            )

    if need_grad_query and resident_head:
        grad_query *= scale
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(grad_query, q_mask)
        tl.store(
            dq_rows + channel_offsets[None, :] * grad_query_channel_stride,
            grad_query,
            mask=q_mask,
        )
    return mask_contaminated


@triton.jit
def _key_major_scores(
    key,
    query,
    k_rows,
    q_rows,
    bias_tile,
    m_base,
    queries,
    key_offsets,
    key_mask,
    key_keep,
    query_mask,
    scale,
    key_channel_stride,
    query_channel_stride,
    bias_key_stride,
    mask_key_stride,
    mask_query_stride,
    head_size: tl.constexpr,
    block_key: tl.constexpr,
    block_query: tl.constexpr,
    block_channel: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    bias_transposed: tl.constexpr,
    even_key: tl.constexpr,
    even_query: tl.constexpr,
    input_precision: tl.constexpr,
    resident_head: tl.constexpr,
    fuse_bias: tl.constexpr = True,
):
    if resident_head:
        scores_t = tl.dot(key, tl.trans(query), input_precision=input_precision)
    else:
        scores_t = value_feature_dot(
            k_rows,
            q_rows,
            key_keep,
            query_mask,
            key_channel_stride,
            query_channel_stride,
            head_size,
            block_key,
            block_query,
            block_channel,
            input_precision,
        )
    if has_bias & bias_transposed:
        bias_t = attention_bias_tile(
            bias_tile,
            key_mask[:, None] & query_mask[None, :],
            MASKED_LOGIT,
            even_query & even_key,
            bias_key_stride,
        )
        scores_t = tl.fma(scores_t, scale, bias_t) if fuse_bias else scores_t * scale + bias_t
    elif has_bias:
        bias = attention_bias_tile(
            bias_tile,
            query_mask[:, None] & key_mask[None, :],
            MASKED_LOGIT,
            even_query & even_key,
            bias_key_stride,
        )
        scores_t = tl.fma(scores_t, scale, tl.trans(bias)) if fuse_bias else scores_t * scale + tl.trans(bias)
    else:
        scores_t = scores_t * scale
    allowed = tl.full((block_key, block_query), True, tl.int1)
    if mask_kind == _MASK_KEY:
        scores_t = tl.where(key_keep[:, None], scores_t, MASKED_LOGIT)
    elif mask_kind == _MASK_PAIR:
        keep_pair = tl.load(
            m_base + queries[:, None] * mask_query_stride + key_offsets[None, :] * mask_key_stride,
            mask=query_mask[:, None] & key_mask[None, :],
            other=0,
        ).to(tl.int1)
        allowed = tl.trans(keep_pair)
        scores_t = tl.where(allowed, scores_t, MASKED_LOGIT)
    if not even_key:
        scores_t = tl.where(key_mask[:, None], scores_t, MASKED_LOGIT)
    return scores_t, allowed


@triton.jit
def _flash_attention_backward_key_value(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    grad_output_ptr,
    grad_key_ptr,
    grad_value_ptr,
    query_batch_stride,
    query_group_stride,
    query_token_stride,
    query_head_stride,
    query_channel_stride,
    key_batch_stride,
    key_group_stride,
    key_token_stride,
    key_head_stride,
    key_channel_stride,
    value_batch_stride,
    value_group_stride,
    value_token_stride,
    value_head_stride,
    value_channel_stride,
    mask_batch_stride,
    mask_group_stride,
    mask_head_stride,
    mask_query_stride,
    mask_key_stride,
    mask_batch_layout,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    grad_output_batch_stride,
    grad_output_group_stride,
    grad_output_token_stride,
    grad_output_head_stride,
    grad_output_channel_stride,
    grad_key_batch_stride,
    grad_key_group_stride,
    grad_key_token_stride,
    grad_key_head_stride,
    grad_key_channel_stride,
    grad_value_batch_stride,
    grad_value_group_stride,
    grad_value_token_stride,
    grad_value_head_stride,
    grad_value_channel_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    bias_groups,
    scale,
    grid_offsets,
    head_size: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    bias_transposed: tl.constexpr,
    need_grad_key: tl.constexpr,
    need_grad_value: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    split_token_grid: tl.constexpr,
    wide_offsets: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32

    batch_group_head = _program_index(0, grid_offsets).to(tl.int64)
    resident_head: tl.constexpr = head_size <= block_channel
    key_block = _token_block(split_token_grid, grid_offsets)
    if wide_offsets:
        key_block = key_block.to(tl.int64)
    if split_token_grid and key_block * block_key >= key_length:
        return False
    heads_per_batch = tl.cast(num_groups, tl.int64) * num_heads
    batch = batch_group_head // heads_per_batch
    group_head = batch_group_head - batch * heads_per_batch
    group = group_head // num_heads
    head = group_head - group * num_heads
    bias_group = tl.where(bias_groups == 1, 0, group)
    even_tile: tl.constexpr = even_query & even_head_size

    query_offsets = tl.arange(0, block_query).to(index_dtype)
    key_offsets = key_block * block_key + tl.arange(0, block_key).to(index_dtype)
    channel_offsets = tl.arange(0, block_channel).to(index_dtype)
    if head_size > block_channel:
        key_offsets = key_offsets.to(tl.int64)
    key_mask = key_offsets < key_length
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )
    key_keep = key_mask
    if mask_kind == _MASK_KEY:
        key_keep &= _load_tile(m_base + key_offsets * mask_key_stride, key_mask, 0, even_key).to(tl.int1)
    kv_load_mask = key_keep[:, None] & (channel_offsets[None, :] < head_size)
    even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)
    channel_mask = channel_offsets < head_size
    kv_mask = key_mask[:, None] & channel_mask[None, :]

    k_rows = (
        key_ptr
        + (batch * key_batch_stride + group * key_group_stride + head * key_head_stride)
        + key_offsets[:, None] * key_token_stride
    )
    key = None
    if resident_head:
        key = _load_tile(k_rows + channel_offsets[None, :] * key_channel_stride, kv_load_mask, 0.0, even_kv)
    v_group = value_ptr + batch * value_batch_stride + group * value_group_stride + head * value_head_stride
    v_rows = v_group + key_offsets[:, None] * value_token_stride
    if need_grad_key:
        if resident_head:
            value = _load_tile(v_rows + channel_offsets[None, :] * value_channel_stride, kv_load_mask, 0.0, even_kv)
        if resident_head:
            grad_key = tl.zeros((block_key, block_channel), tl.float32)
    if need_grad_value and resident_head:
        grad_value = tl.zeros((block_key, block_channel), tl.float32)

    q_base = (
        query_ptr
        + (batch * query_batch_stride + group * query_group_stride + head * query_head_stride)
        + query_offsets[:, None] * query_token_stride
    )
    do_base = (
        grad_output_ptr
        + (batch * grad_output_batch_stride + group * grad_output_group_stride + head * grad_output_head_stride)
        + query_offsets[:, None] * grad_output_token_stride
    )
    row_base = (batch * lse_batch_stride + group * lse_group_stride + head * lse_head_stride) + (
        query_offsets * lse_token_stride
    )
    b_group = bias_ptr + (batch * bias_batch_stride + bias_group * bias_group_stride + head * bias_head_stride)
    if bias_transposed:
        b_base = b_group + key_offsets[:, None] * bias_key_stride + query_offsets[None, :] * bias_query_stride
    else:
        b_base = b_group + query_offsets[:, None] * bias_query_stride + key_offsets[None, :] * bias_key_stride

    dk_rows = (
        grad_key_ptr
        + (batch * grad_key_batch_stride + group * grad_key_group_stride + head * grad_key_head_stride)
        + key_offsets[:, None] * grad_key_token_stride
    )
    dv_rows = (
        grad_value_ptr
        + (batch * grad_value_batch_stride + group * grad_value_group_stride + head * grad_value_head_stride)
        + key_offsets[:, None] * grad_value_token_stride
    )
    for query_start in range(0, tl.cast(query_length, index_dtype), block_query):
        query_start = tl.multiple_of(tl.cast(query_start, index_dtype), block_query)
        queries = query_start + query_offsets
        query_mask = queries < query_length
        q_mask = query_mask[:, None] & channel_mask[None, :]
        q_rows = q_base + query_start * query_token_stride
        do_rows = do_base + query_start * grad_output_token_stride
        query = None
        if resident_head:
            query = _load_tile(q_rows + channel_offsets[None, :] * query_channel_stride, q_mask, 0.0, even_tile)
        if resident_head:
            grad_output = _load_tile(
                do_rows + channel_offsets[None, :] * grad_output_channel_stride, q_mask, 0.0, even_tile
            )
        rows = row_base + query_start * lse_token_stride
        if need_grad_key:
            delta = _load_tile(delta_ptr + rows, query_mask, 0.0, even_query)
        statistics = _load_tile(lse_ptr + rows, query_mask, 0, even_query)
        center, log_mass = unpack_softmax_statistics(statistics)

        scores_t, allowed = _key_major_scores(
            key,
            query,
            k_rows,
            q_rows,
            b_base + query_start * bias_query_stride,
            m_base,
            queries,
            key_offsets,
            key_mask,
            key_keep,
            query_mask,
            scale,
            key_channel_stride,
            query_channel_stride,
            bias_key_stride,
            mask_key_stride,
            mask_query_stride,
            head_size,
            block_key,
            block_query,
            block_channel,
            mask_kind,
            has_bias,
            bias_transposed,
            even_key,
            even_query,
            input_precision,
            resident_head,
        )
        allowed = allowed if mask_kind == _MASK_PAIR and handle_masked_nonfinite else None
        probabilities_t = attention_probabilities(scores_t, center[None, :], log_mass[None, :])
        if need_grad_key:
            if resident_head:
                grad_probabilities_t = tl.dot(value, tl.trans(grad_output), input_precision=input_precision)
            else:
                grad_probabilities_t = value_feature_dot(
                    v_rows,
                    do_rows,
                    key_keep,
                    query_mask,
                    value_channel_stride,
                    grad_output_channel_stride,
                    head_size,
                    block_key,
                    block_query,
                    block_channel,
                    input_precision,
                )
            grad_scores_t = attention_score_gradient(scores_t, probabilities_t, grad_probabilities_t, delta[None, :])
        if resident_head:
            if need_grad_value:
                grad_value = attention_probability_dot(
                    probabilities_t,
                    grad_output,
                    input_precision,
                    grad_value,
                    allowed,
                )
            if need_grad_key:
                grad_key = attention_score_dot(
                    grad_scores_t,
                    query,
                    input_precision,
                    grad_key,
                    allowed,
                )
        else:
            feature_bound = tile_loop_bound(head_size, block_channel)
            for start in range(0, feature_bound, block_channel):
                features = tl.cast(start, tl.int64) + channel_offsets
                active = features < head_size
                q_feature_mask = query_mask[:, None] & active[None, :]
                grad_mask = key_mask[:, None] & active[None, :]
                if need_grad_value:
                    do_tile = _load_tile(
                        do_rows + features[None, :] * grad_output_channel_stride, q_feature_mask, 0.0, even_tile
                    )
                    dv_ptrs = dv_rows + features[None, :] * grad_value_channel_stride
                    current_value_grad = _accumulate_feature_gradient(
                        dv_ptrs,
                        grad_mask,
                        probabilities_t,
                        do_tile,
                        query_start == 0,
                        1.0,
                        input_precision,
                        allowed,
                        keep_rows=key_keep if mask_kind == _MASK_KEY else None,
                    )
                    if check_mask and query_start + block_query >= query_length:
                        mask_contaminated |= masked_attention_has_nan(current_value_grad, grad_mask)
                if need_grad_key:
                    q_tile = _load_tile(
                        q_rows + features[None, :] * query_channel_stride, q_feature_mask, 0.0, even_tile
                    )
                    dk_ptrs = dk_rows + features[None, :] * grad_key_channel_stride
                    step_scale = tl.where(query_start + block_query >= query_length, scale, 1.0)
                    current_key_grad = _accumulate_feature_gradient(
                        dk_ptrs,
                        grad_mask,
                        grad_scores_t,
                        q_tile,
                        query_start == 0,
                        step_scale,
                        input_precision,
                        allowed,
                        keep_rows=key_keep if mask_kind == _MASK_KEY else None,
                        score_gradient=True,
                    )
                    if check_mask and query_start + block_query >= query_length:
                        mask_contaminated |= masked_attention_has_nan(current_key_grad, grad_mask)
            tl.debug_barrier()

    if need_grad_key and resident_head:
        grad_key *= scale
        if mask_kind == _MASK_KEY:
            grad_key = tl.where(key_keep[:, None], grad_key, 0.0)
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(grad_key, kv_mask)
        tl.store(
            dk_rows + channel_offsets[None, :] * grad_key_channel_stride,
            grad_key,
            mask=kv_mask,
        )
    if need_grad_value and resident_head:
        if mask_kind == _MASK_KEY:
            grad_value = tl.where(key_keep[:, None], grad_value, 0.0)
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(grad_value, kv_mask)
        tl.store(
            dv_rows + channel_offsets[None, :] * grad_value_channel_stride,
            grad_value,
            mask=kv_mask,
        )
    return mask_contaminated


@triton.jit
def value_feature_dot(
    grad_output_rows,
    value_rows,
    query_mask,
    key_mask,
    grad_output_channel_stride,
    value_channel_stride,
    head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    value_feature: tl.constexpr,
    input_precision: tl.constexpr,
):
    lanes = tl.arange(0, value_feature).to(tl.int64)
    total = tl.zeros((block_query, block_key), tl.float32)
    feature_bound = tile_loop_bound(head_size, value_feature)
    for start in tl.range(0, feature_bound, value_feature, num_stages=1, loop_unroll_factor=1):
        channels = tl.cast(start, tl.int64) + lanes
        active = channels < head_size
        grad_output = tl.load(
            grad_output_rows + channels[None, :] * grad_output_channel_stride,
            mask=query_mask[:, None] & active[None, :],
            other=0.0,
        )
        value = tl.load(
            value_rows + channels[None, :] * value_channel_stride,
            mask=key_mask[:, None] & active[None, :],
            other=0.0,
        )
        total += tl.dot(grad_output, tl.trans(value), input_precision=input_precision)
    return total


@triton.jit
def _grad_bias_half(
    query,
    grad_output,
    delta,
    center,
    log_mass,
    k_ptrs,
    v_ptrs,
    m_ptrs,
    pair_m_ptrs,
    kv_mask,
    k_mask,
    q_mask,
    bias_tile,
    scale,
    accumulator,
    mask_kind: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    input_precision: tl.constexpr,
    grad_output_rows=None,
    head_size: tl.constexpr = 0,
    grad_output_channel_stride=0,
    value_channel_stride=0,
    value_feature: tl.constexpr = 0,
    keep_tile=None,
    query_rows=None,
    query_channel_stride=0,
    key_channel_stride=0,
    score_feature: tl.constexpr = 0,
):
    if score_feature:
        dot = value_feature_dot(
            query_rows,
            k_ptrs,
            q_mask,
            k_mask,
            query_channel_stride,
            key_channel_stride,
            head_size,
            bias_tile.shape[0],
            bias_tile.shape[1],
            score_feature,
            input_precision,
        )
    else:
        key = _load_tile(k_ptrs, kv_mask, 0.0, even_key & even_head_size)
        dot = tl.dot(query, tl.trans(key), input_precision=input_precision)
    if not value_feature:
        value = _load_tile(v_ptrs, kv_mask, 0.0, even_key & even_head_size)
    scores = tl.fma(dot, scale, bias_tile)
    if keep_tile is not None:
        scores = tl.where(keep_tile, scores, MASKED_LOGIT)
    elif mask_kind == _MASK_KEY:
        keep = _load_tile(m_ptrs, k_mask, 0, even_key).to(tl.int1)
        scores = tl.where(keep[None, :], scores, MASKED_LOGIT)
    elif mask_kind == _MASK_PAIR:
        keep = tl.load(pair_m_ptrs, mask=q_mask[:, None] & k_mask[None, :], other=0).to(tl.int1)
        scores = tl.where(keep, scores, MASKED_LOGIT)
    if not even_key:
        scores = tl.where(k_mask[None, :], scores, MASKED_LOGIT)
    probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
    if value_feature:
        grad_probabilities = value_feature_dot(
            grad_output_rows,
            v_ptrs,
            q_mask,
            k_mask,
            grad_output_channel_stride,
            value_channel_stride,
            head_size,
            bias_tile.shape[0],
            bias_tile.shape[1],
            value_feature,
            input_precision,
        )
    else:
        grad_probabilities = tl.dot(grad_output, tl.trans(value), input_precision=input_precision)
    grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])
    if not even_query:
        grad_scores = tl.where(q_mask[:, None], grad_scores, 0.0)
    return accumulator + grad_scores


@triton.jit
def _flash_attention_bias_tile(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    grad_output_ptr,
    grad_bias_ptr,
    query_batch_stride,
    query_group_stride,
    query_token_stride,
    query_head_stride,
    query_channel_stride,
    key_batch_stride,
    key_group_stride,
    key_token_stride,
    key_head_stride,
    key_channel_stride,
    value_batch_stride,
    value_group_stride,
    value_token_stride,
    value_head_stride,
    value_channel_stride,
    mask_batch_stride,
    mask_group_stride,
    mask_head_stride,
    mask_query_stride,
    mask_key_stride,
    mask_batch_layout,
    bias_batch_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    grad_output_batch_stride,
    grad_output_group_stride,
    grad_output_token_stride,
    grad_output_head_stride,
    grad_output_channel_stride,
    grad_bias_batch_stride,
    grad_bias_head_stride,
    grad_bias_query_stride,
    grad_bias_key_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    first_group,
    group_count,
    part,
    batch,
    head,
    q_block,
    k_block,
    head_size: tl.constexpr,
    scale,
    mask_kind: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    group_parts: tl.constexpr = 1,
    partial_stride: tl.constexpr = 0,
    staged_shared: tl.constexpr = False,
    value_feature: tl.constexpr = 0,
    compact_heads: tl.constexpr = False,
    compact_queries: tl.constexpr = False,
    query_part=0,
    batch_count=1,
    broadcast_batches: tl.constexpr = False,
    wide_offsets: tl.constexpr = False,
) -> None:
    score_feature: tl.constexpr = block_channel if head_size > block_channel else 0
    grad_feature: tl.constexpr = value_feature or score_feature
    tl.static_assert(not (grad_feature and staged_shared))
    grad_bias_ptr += part * partial_stride
    split: tl.constexpr = block_key >= 128
    half_key: tl.constexpr = block_key // 2 if split else block_key
    even_tile: tl.constexpr = even_query & even_head_size

    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    half_offset = tl.full((), half_key, index_dtype)
    if wide_offsets:
        q_block, k_block = q_block.to(tl.int64), k_block.to(tl.int64)
    q_offsets = q_block * block_query + tl.arange(0, block_query).to(index_dtype)
    k_offsets = k_block * block_key + tl.arange(0, half_key).to(index_dtype)
    channel_offsets = tl.arange(0, block_channel).to(index_dtype)
    q_mask = q_offsets < query_length
    k_mask0 = k_offsets < key_length
    k_mask1 = k_offsets + half_key < key_length
    channel_mask = channel_offsets < head_size
    q_load_mask = q_mask[:, None] & channel_mask[None, :]
    kv_mask0 = k_mask0[:, None] & channel_mask[None, :]
    kv_mask1 = k_mask1[:, None] & channel_mask[None, :]

    b_base = (
        bias_ptr
        + (batch * bias_batch_stride + head * bias_head_stride)
        + q_offsets[:, None] * bias_query_stride
        + k_offsets[None, :] * bias_key_stride
    )
    bias0 = attention_bias_tile(b_base, q_mask[:, None] & k_mask0[None, :], 0.0, even_query & even_key, bias_key_stride)
    if split:
        bias1 = attention_bias_tile(
            b_base + half_offset * bias_key_stride,
            q_mask[:, None] & k_mask1[None, :],
            0.0,
            even_query & even_key,
            bias_key_stride,
        )

    q_base = (
        query_ptr + (batch * query_batch_stride + head * query_head_stride) + q_offsets[:, None] * query_token_stride
    )
    k_base = key_ptr + (batch * key_batch_stride + head * key_head_stride) + k_offsets[:, None] * key_token_stride
    if grad_feature:
        v_base = (
            value_ptr
            + (batch * value_batch_stride + head * value_head_stride)
            + k_offsets[:, None] * value_token_stride
        )
        do_base = (
            grad_output_ptr
            + (batch * grad_output_batch_stride + head * grad_output_head_stride)
            + q_offsets[:, None] * grad_output_token_stride
        )
    else:
        v_base = (
            value_ptr
            + (batch * value_batch_stride + head * value_head_stride)
            + k_offsets[:, None] * value_token_stride
            + channel_offsets[None, :] * value_channel_stride
        )
        do_base = (
            grad_output_ptr
            + (batch * grad_output_batch_stride + head * grad_output_head_stride)
            + q_offsets[:, None] * grad_output_token_stride
            + channel_offsets[None, :] * grad_output_channel_stride
        )
    row_base = (batch * lse_batch_stride + head * lse_head_stride) + q_offsets * lse_token_stride
    mask_rows = mask_ptr + _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout) + head * mask_head_stride
    m_base = mask_rows + k_offsets * mask_key_stride
    pair_m_base = mask_rows + q_offsets[:, None] * mask_query_stride + k_offsets[None, :] * mask_key_stride

    work: tl.constexpr = tl.float32
    accumulator0 = tl.zeros((block_query, half_key), work)
    if split:
        accumulator1 = tl.zeros((block_query, half_key), work)
    keep_tile = None
    if staged_shared:
        score_mask = q_mask[:, None] & k_mask0[None, :]
        if mask_kind == _MASK_PAIR:
            keep_tile = tl.load(pair_m_base, mask=score_mask, other=0).to(tl.int1)
        elif mask_kind == _MASK_KEY:
            keep_keys = tl.load(m_base, mask=k_mask0, other=0).to(tl.int1)
            keep_tile = q_mask[:, None] & keep_keys[None, :]
        else:
            keep_tile = score_mask
    heads_per_owner = num_heads if compact_heads else 1
    members_per_batch = tl.cast(group_count, index_dtype) * heads_per_owner
    members = members_per_batch * batch_count
    for member in tl.range(
        part * members // group_parts,
        (part + 1) * members // group_parts,
        num_stages=2 if staged_shared else None,
    ):
        member = tl.cast(member, tl.int64)
        if broadcast_batches:
            local = member % members_per_batch
            batch_offset = member // members_per_batch
        else:
            local = member
            batch_offset = 0
        group = first_group + local // heads_per_owner
        head_offset = local % heads_per_owner
        q_rows = (
            q_base + batch_offset * query_batch_stride + group * query_group_stride + head_offset * query_head_stride
        )
        do_rows = (
            do_base
            + batch_offset * grad_output_batch_stride
            + group * grad_output_group_stride
            + head_offset * grad_output_head_stride
        )
        query = None
        if not score_feature:
            query = _load_tile(q_rows + channel_offsets[None, :] * query_channel_stride, q_load_mask, 0.0, even_tile)
        if grad_feature:
            grad_output = None
        else:
            grad_output = _load_tile(do_rows, q_load_mask, 0.0, even_tile)
        rows = row_base + batch_offset * lse_batch_stride + group * lse_group_stride + head_offset * lse_head_stride
        saved_lse = _load_tile(lse_ptr + rows, q_mask, 0, even_query)
        center, log_mass = unpack_softmax_statistics(saved_lse)
        delta = _load_tile(delta_ptr + rows, q_mask, 0.0, even_query)
        k_ptrs = k_base + batch_offset * key_batch_stride + group * key_group_stride + head_offset * key_head_stride
        if not score_feature:
            k_ptrs = k_ptrs + channel_offsets[None, :] * key_channel_stride
        v_ptrs = (
            v_base + batch_offset * value_batch_stride + group * value_group_stride + head_offset * value_head_stride
        )
        source_batch = batch + batch_offset
        member_mask = (
            _mask_batch_offset(source_batch, mask_batch_stride, mask_batch_layout)
            - _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
            + group * mask_group_stride
            + head_offset * mask_head_stride
        )
        m_ptrs = m_base + member_mask
        pair_m_ptrs = pair_m_base + member_mask
        accumulator0 = _grad_bias_half(
            query,
            grad_output,
            delta,
            center,
            log_mass,
            k_ptrs,
            v_ptrs,
            m_ptrs,
            pair_m_ptrs,
            kv_mask0,
            k_mask0,
            q_mask,
            bias0,
            scale,
            accumulator0,
            mask_kind,
            even_query,
            even_key,
            even_head_size,
            input_precision,
            grad_output_rows=do_rows,
            head_size=head_size,
            grad_output_channel_stride=grad_output_channel_stride,
            value_channel_stride=value_channel_stride,
            value_feature=grad_feature,
            query_rows=q_rows,
            query_channel_stride=query_channel_stride,
            key_channel_stride=key_channel_stride,
            score_feature=score_feature,
            keep_tile=keep_tile,
        )
        if split:
            accumulator1 = _grad_bias_half(
                query,
                grad_output,
                delta,
                center,
                log_mass,
                k_ptrs + half_offset * key_token_stride,
                v_ptrs + half_offset * value_token_stride,
                m_ptrs + half_offset * mask_key_stride,
                pair_m_ptrs + half_offset * mask_key_stride,
                kv_mask1,
                k_mask1,
                q_mask,
                bias1,
                scale,
                accumulator1,
                mask_kind,
                even_query,
                even_key,
                even_head_size,
                input_precision,
                grad_output_rows=do_rows,
                head_size=head_size,
                grad_output_channel_stride=grad_output_channel_stride,
                value_channel_stride=value_channel_stride,
                value_feature=grad_feature,
                query_rows=q_rows,
                query_channel_stride=query_channel_stride,
                key_channel_stride=key_channel_stride,
                score_feature=score_feature,
            )

    db_head = grad_bias_ptr + (batch * grad_bias_batch_stride + head * grad_bias_head_stride)
    if compact_queries:
        destination = (
            db_head + tl.cast(query_part, tl.int64) * grad_bias_query_stride + k_offsets * grad_bias_key_stride
        )
        accumulated = q_block != query_part
        _store_query_bias(destination, accumulator0, q_mask, k_mask0, accumulated)
        if split:
            _store_query_bias(
                destination + half_offset * grad_bias_key_stride, accumulator1, q_mask, k_mask1, accumulated
            )
    else:
        db_base = db_head + q_offsets[:, None] * grad_bias_query_stride + k_offsets[None, :] * grad_bias_key_stride
        tl.store(db_base, accumulator0, q_mask[:, None] & k_mask0[None, :])
        if split:
            tl.store(db_base + half_offset * grad_bias_key_stride, accumulator1, q_mask[:, None] & k_mask1[None, :])


@triton.jit
def _store_query_bias(destination, accumulator, q_mask, k_mask, accumulated):
    value = tl.sum(tl.where(q_mask[:, None], accumulator, 0.0), axis=0)
    if accumulated:
        value += tl.load(destination, mask=k_mask, other=0.0)
    tl.store(destination, value, mask=k_mask)


@triton.jit
def _flash_attention_grad_bias(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    grad_output_ptr,
    grad_bias_ptr,
    query_batch_stride,
    query_group_stride,
    query_token_stride,
    query_head_stride,
    query_channel_stride,
    key_batch_stride,
    key_group_stride,
    key_token_stride,
    key_head_stride,
    key_channel_stride,
    value_batch_stride,
    value_group_stride,
    value_token_stride,
    value_head_stride,
    value_channel_stride,
    mask_batch_stride,
    mask_group_stride,
    mask_head_stride,
    mask_query_stride,
    mask_key_stride,
    mask_batch_layout,
    bias_batch_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    grad_output_batch_stride,
    grad_output_group_stride,
    grad_output_token_stride,
    grad_output_head_stride,
    grad_output_channel_stride,
    grad_bias_batch_stride,
    grad_bias_head_stride,
    grad_bias_query_stride,
    grad_bias_key_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    head_size: tl.constexpr,
    scale,
    mask_kind: tl.constexpr,
    even_query: tl.constexpr,
    even_key: tl.constexpr,
    even_head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    group_parts: tl.constexpr = 1,
    partial_stride: tl.constexpr = 0,
    staged_shared: tl.constexpr = False,
    include_full_bias: tl.constexpr = False,
    bias_groups=1,
    tasks=0,
    bias_group_stride=0,
    grad_bias_group_stride=0,
    value_feature: tl.constexpr = 0,
    compact_heads: tl.constexpr = False,
    compact_queries: tl.constexpr = False,
    query_parts=1,
    batch_count=1,
    broadcast_batches: tl.constexpr = False,
    wide_offsets: tl.constexpr = False,
    grid_offsets=(None, None, None),
) -> None:
    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    query_blocks = tl.cdiv(tl.cast(query_length, index_dtype), block_query)
    query_owners = query_parts if compact_queries else query_blocks
    bias_heads = 1 if compact_heads else num_heads
    if include_full_bias:
        tile = tl.program_id(0).to(tl.int64)
        key_blocks = tl.cdiv(tl.cast(key_length, index_dtype), block_key)
        while tile < tasks:
            part = tile % group_parts
            local = tile // group_parts
            k_block = local % key_blocks
            local //= key_blocks
            query_part = local % query_owners
            local //= query_owners
            head = local % bias_heads
            owner = local // bias_heads
            bias_group = owner % bias_groups
            batch = owner // bias_groups
            query_stop = query_blocks if compact_queries else query_part + 1
            for q_block in range(query_part, query_stop, query_parts):
                _flash_attention_bias_tile(
                    query_ptr,
                    key_ptr,
                    value_ptr,
                    mask_ptr,
                    bias_ptr + bias_group * bias_group_stride,
                    lse_ptr,
                    delta_ptr,
                    grad_output_ptr,
                    grad_bias_ptr + bias_group * grad_bias_group_stride,
                    query_batch_stride,
                    query_group_stride,
                    query_token_stride,
                    query_head_stride,
                    query_channel_stride,
                    key_batch_stride,
                    key_group_stride,
                    key_token_stride,
                    key_head_stride,
                    key_channel_stride,
                    value_batch_stride,
                    value_group_stride,
                    value_token_stride,
                    value_head_stride,
                    value_channel_stride,
                    mask_batch_stride,
                    mask_group_stride,
                    mask_head_stride,
                    mask_query_stride,
                    mask_key_stride,
                    mask_batch_layout,
                    bias_batch_stride,
                    bias_head_stride,
                    bias_query_stride,
                    bias_key_stride,
                    lse_batch_stride,
                    lse_group_stride,
                    lse_head_stride,
                    lse_token_stride,
                    grad_output_batch_stride,
                    grad_output_group_stride,
                    grad_output_token_stride,
                    grad_output_head_stride,
                    grad_output_channel_stride,
                    grad_bias_batch_stride,
                    grad_bias_head_stride,
                    grad_bias_query_stride,
                    grad_bias_key_stride,
                    num_groups,
                    query_length,
                    key_length,
                    num_heads,
                    bias_group,
                    1,
                    part,
                    batch,
                    head,
                    q_block,
                    k_block,
                    head_size,
                    scale,
                    mask_kind,
                    even_query,
                    even_key,
                    even_head_size,
                    block_query,
                    block_key,
                    block_channel,
                    input_precision,
                    group_parts,
                    partial_stride,
                    staged_shared,
                    value_feature=value_feature,
                    compact_heads=compact_heads,
                    compact_queries=compact_queries,
                    query_part=query_part,
                    batch_count=batch_count,
                    broadcast_batches=broadcast_batches,
                    wide_offsets=wide_offsets,
                )
            tile += tl.num_programs(0)
    else:
        row = _program_index(0, grid_offsets).to(tl.int64)
        part = row % group_parts
        batch_head = row // group_parts
        batch = batch_head // bias_heads
        head = batch_head % bias_heads
        query_part = _program_index(1, grid_offsets).to(tl.int64)
        k_block = _program_index(2, grid_offsets)
        query_stop = query_blocks if compact_queries else query_part + 1
        for q_block in range(query_part, query_stop, query_parts):
            _flash_attention_bias_tile(
                query_ptr,
                key_ptr,
                value_ptr,
                mask_ptr,
                bias_ptr,
                lse_ptr,
                delta_ptr,
                grad_output_ptr,
                grad_bias_ptr,
                query_batch_stride,
                query_group_stride,
                query_token_stride,
                query_head_stride,
                query_channel_stride,
                key_batch_stride,
                key_group_stride,
                key_token_stride,
                key_head_stride,
                key_channel_stride,
                value_batch_stride,
                value_group_stride,
                value_token_stride,
                value_head_stride,
                value_channel_stride,
                mask_batch_stride,
                mask_group_stride,
                mask_head_stride,
                mask_query_stride,
                mask_key_stride,
                mask_batch_layout,
                bias_batch_stride,
                bias_head_stride,
                bias_query_stride,
                bias_key_stride,
                lse_batch_stride,
                lse_group_stride,
                lse_head_stride,
                lse_token_stride,
                grad_output_batch_stride,
                grad_output_group_stride,
                grad_output_token_stride,
                grad_output_head_stride,
                grad_output_channel_stride,
                grad_bias_batch_stride,
                grad_bias_head_stride,
                grad_bias_query_stride,
                grad_bias_key_stride,
                num_groups,
                query_length,
                key_length,
                num_heads,
                0,
                num_groups,
                part,
                batch,
                head,
                q_block,
                k_block,
                head_size,
                scale,
                mask_kind,
                even_query,
                even_key,
                even_head_size,
                block_query,
                block_key,
                block_channel,
                input_precision,
                group_parts,
                partial_stride,
                staged_shared,
                value_feature=value_feature,
                compact_heads=compact_heads,
                compact_queries=compact_queries,
                query_part=query_part,
                batch_count=batch_count,
                broadcast_batches=broadcast_batches,
                wide_offsets=wide_offsets,
            )


@triton.jit
def _reduce_attention_bias_parts(
    partials_ptr,
    output_ptr,
    size,
    group_parts: tl.constexpr,
    block_size: tl.constexpr,
    grid_offsets=(None, None, None),
) -> None:
    tile = _program_index(0, grid_offsets).to(tl.int64)
    offsets = tile * block_size + tl.arange(0, block_size)
    parts = tl.arange(0, group_parts).to(tl.int64)
    partials = tl.load(partials_ptr + parts[:, None] * size + offsets[None, :], offsets[None, :] < size, 0.0)
    tl.store(output_ptr + offsets, tl.sum(partials, axis=0), offsets < size)
