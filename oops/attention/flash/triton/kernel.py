# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl

from oops.core.triton import tile_loop_bound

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
    weights = tl.where(allowed, weights, 0.0)
    finite_values = tl.abs(values) < float("inf")
    finite_weights = tl.abs(weights) < float("inf")
    tile = tl.dot(
        tl.where(finite_weights, weights, 0.0),
        tl.where(finite_values, values, 0.0),
        input_precision=input_precision,
    )
    if (tl.max((~finite_values).to(tl.int32)) > 0) | (tl.max((~finite_weights).to(tl.int32)) > 0):
        lanes = tl.arange(0, weights.shape[1])
        for k in tl.range(0, weights.shape[1], loop_unroll_factor=1):
            sel = lanes == k
            allow_k = tl.sum(tl.where(sel[None, :], allowed.to(tl.int32), 0), axis=1) != 0
            w_k = tl.sum(tl.where(sel[None, :], weights.to(tl.float32), 0.0), axis=1)
            v_k = tl.sum(tl.where(sel[:, None], values.to(tl.float32), 0.0), axis=0)
            nonfinite_pair = ~((tl.abs(w_k) < float("inf"))[:, None] & (tl.abs(v_k) < float("inf"))[None, :])
            tile += tl.where(allow_k[:, None] & nonfinite_pair, w_k[:, None] * v_k[None, :], 0.0)
    return tile if accumulator is None else accumulator + tile


@triton.jit
def attention_score_dot(
    scores,
    values,
    input_precision: tl.constexpr,
    accumulator=None,
    allowed=None,
):
    if values.dtype == tl.float16:
        if allowed is None:
            pass
        else:
            scores = tl.where(allowed, scores, 0.0)
        row_max = tl.max(tl.abs(scores), axis=1)
        clamped = tl.maximum(row_max, 1.1754943508222875e-38)
        p2_scale = (clamped.to(tl.uint32, bitcast=True) & 0x7F800000).to(tl.float32, bitcast=True)
        scale = tl.where(
            (row_max > 0.0) & (row_max < float("inf")),
            tl.maximum(p2_scale * (1.0 / 16384.0), 1.1754943508222875e-38),
            1.0,
        )
        factors = (scores / scale[:, None]).to(tl.float16)
        if allowed is None:
            tile_product = tl.dot(factors, values, input_precision=input_precision, out_dtype=tl.float32)
        else:
            tile_product = _masked_attention_product(factors, values, allowed, input_precision)
        tile_product *= scale[:, None]
        product = tile_product if accumulator is None else accumulator + tile_product
    else:
        factors = scores.to(values.dtype)
        if allowed is None:
            product = tl.dot(factors, values, accumulator, input_precision=input_precision)
        else:
            product = _masked_attention_product(factors, values, allowed, input_precision, accumulator)
    return product


@triton.jit
def _probability_weights(probabilities, value_dtype: tl.constexpr):
    if value_dtype == tl.float16:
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
    upstream,
    value,
    delta,
    input_precision: tl.constexpr,
):
    r"""Backpropagate the normalized attention scores."""
    center, log_mass = unpack_softmax_statistics(statistics)
    probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
    grad_probabilities = tl.dot(upstream, tl.trans(value), input_precision=input_precision)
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
def _attention_bias_values(tile, key_stride):
    bias = tile.to(tl.float32)
    if key_stride == 0:
        bias = tl.where(tl.abs(bias) < float("inf"), 0.0, bias)
    return bias


@triton.jit
def attention_bias_tile(pointers, mask, other, even: tl.constexpr, key_stride):
    return _attention_bias_values(_load_tile(pointers, mask, other, even), key_stride)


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
def value_feature_dot(
    left_rows,
    right_rows,
    left_mask,
    right_mask,
    left_channel_stride,
    right_channel_stride,
    head_size: tl.constexpr,
    block_left: tl.constexpr,
    block_right: tl.constexpr,
    value_feature: tl.constexpr,
    input_precision: tl.constexpr,
):
    lanes = tl.arange(0, value_feature).to(tl.int64)
    total = tl.zeros((block_left, block_right), tl.float32)
    feature_bound = tile_loop_bound(head_size, value_feature)
    for start in tl.range(0, feature_bound, value_feature, num_stages=1, loop_unroll_factor=1):
        channels = tl.cast(start, tl.int64) + lanes
        active = channels < head_size
        left = tl.load(
            left_rows + channels[None, :] * left_channel_stride,
            mask=left_mask[:, None] & active[None, :],
            other=0.0,
        )
        right = tl.load(
            right_rows + channels[None, :] * right_channel_stride,
            mask=right_mask[:, None] & active[None, :],
            other=0.0,
        )
        total += tl.dot(left, tl.trans(right), input_precision=input_precision)
    return total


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
    padded_bias: tl.constexpr = False,
    bias_key_mask=None,
):
    keys = key_start + key_offsets
    key_mask = keys < key_length
    key_keep = key_mask
    if mask_kind == _MASK_KEY:
        key_keep &= _load_tile(m_base + keys * mask_key_stride, key_mask, 0, even_key).to(tl.int1)

    # Keep masked bias loads before the dot. Otherwise unaligned rows can
    # pull the softmax reductions into a second, scalar load layout.
    unmasked_bias: tl.constexpr = padded_bias or (even_query & even_key)
    if has_bias and not unmasked_bias:
        bias = tl.load(
            b_base + key_start * bias_key_stride,
            mask=query_mask[:, None] & (key_mask if bias_key_mask is None else bias_key_mask)[None, :],
            other=0.0,
        )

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
        if unmasked_bias:
            bias = tl.load(b_base + key_start * bias_key_stride)
        bias = _attention_bias_values(bias, bias_key_stride)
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

    if not even_key:
        scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
    return scores, key_keep, allowed


@triton.jit
def _flash_attention_forward(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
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
    bias_ptr,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    token_start,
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
    bias_offsets = query_offsets
    if token_start is not None:
        query_offsets += token_start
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
        + bias_offsets[:, None] * bias_query_stride
        + key_offsets[None, :] * bias_key_stride
    )
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )

    if public_output_ptr is not None:
        public_rows = (
            public_output_ptr
            + (batch * output_batch_stride + group * output_group_stride + head * output_head_stride)
            + query_offsets[:, None] * output_token_stride
        )

    feature_bound = tile_loop_bound(head_size, block_channel)
    even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)

    for first in range(0, feature_bound, block_channel):
        channels = (tl.cast(first, tl.int64) + channel_offsets) if staged_head else channel_offsets
        active_channels = (channels < head_size) if staged_head else channel_mask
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
                padded_bias=token_start is not None,
            )
            allowed = allowed if mask_kind == _MASK_PAIR and handle_masked_nonfinite else None
            v_rows = v_base + key_start * value_token_stride
            weights, old_weight, max_score, normalizer, value_mass = attention_value_weights(
                scores, max_score, normalizer, value_mass, value_dtype
            )
            v_ptrs = v_rows + channels[None, :] * value_channel_stride
            kv_mask = key_keep[:, None] & active_channels[None, :]
            value = _load_tile(v_ptrs, kv_mask, 0.0, False if staged_head else even_kv)
            accumulator = attention_value_update(
                accumulator, weights, old_weight, value, input_precision, allowed=allowed
            )

        output = normalize_attention_output(accumulator, value_mass, value_dtype)
        o_mask = query_mask[:, None] & active_channels[None, :]
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(output, o_mask)
        o_base = o_rows + channels[None, :] * output_channel_stride
        if not staged_head and (even_query & even_head_size):
            tl.store(o_base, output)
        elif not staged_head and even_head_size:
            tl.store(o_base, output, mask=query_mask[:, None])
        elif not staged_head and even_query:
            tl.store(o_base, output, mask=active_channels[None, :])
        else:
            tl.store(o_base, output, mask=o_mask)
        if public_output_ptr is not None:
            public_base = public_rows + channels[None, :] * output_channel_stride
            tl.store(public_base, output, mask=o_mask)
        if write_lse and first == 0:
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
    upstream_ptr,
    delta_ptr,
    output_batch_stride,
    output_group_stride,
    output_token_stride,
    output_head_stride,
    output_channel_stride,
    upstream_batch_stride,
    upstream_group_stride,
    upstream_token_stride,
    upstream_head_stride,
    upstream_channel_stride,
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
        upstream_ptr
        + batch * upstream_batch_stride
        + group * upstream_group_stride
        + head * upstream_head_stride
        + query_offsets[:, None] * upstream_token_stride
        + channel_offsets[None, :] * upstream_channel_stride
    )
    if even_query & even_head_size:
        output = tl.load(o_base).to(tl.float32)
        upstream = tl.load(do_base).to(tl.float32)
    elif even_head_size:
        output = tl.load(o_base, mask=query_offsets[:, None] < query_length, other=0.0).to(tl.float32)
        upstream = tl.load(do_base, mask=query_offsets[:, None] < query_length, other=0.0).to(tl.float32)
    else:
        load_mask = (query_offsets[:, None] < query_length) & (channel_offsets[None, :] < head_size)
        output = tl.load(o_base, mask=load_mask, other=0.0).to(tl.float32)
        upstream = tl.load(do_base, mask=load_mask, other=0.0).to(tl.float32)
    delta = tl.sum(output * upstream, axis=1)
    if head_size > block_channel:
        feature_bound = tile_loop_bound(head_size, block_channel)
        for start in range(block_channel, feature_bound, block_channel):
            channel_mask = tl.cast(start, tl.int64) + channel_offsets < head_size
            mask = (query_offsets < query_length)[:, None] & channel_mask[None, :]
            out_tile = tl.load(o_base + tl.cast(start, tl.int64) * output_channel_stride, mask, 0.0).to(tl.float32)
            up_tile = tl.load(do_base + tl.cast(start, tl.int64) * upstream_channel_stride, mask, 0.0).to(tl.float32)
            delta += tl.sum(out_tile * up_tile, axis=1)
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
def _flash_attention_backward_query(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_query_ptr,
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
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    upstream_batch_stride,
    upstream_group_stride,
    upstream_token_stride,
    upstream_head_stride,
    upstream_channel_stride,
    grad_query_batch_stride,
    grad_query_group_stride,
    grad_query_token_stride,
    grad_query_head_stride,
    grad_query_channel_stride,
    num_groups,
    query_length,
    key_length,
    num_heads,
    bias_groups,
    scale,
    bias_ptr,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    token_start,
    grid_offsets,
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
    if not resident_head:
        query_offsets = query_offsets.to(tl.int64)
        channel_offsets = channel_offsets.to(tl.int64)
    bias_offsets = query_offsets
    if token_start is not None:
        query_offsets += token_start
    query_mask = query_offsets < query_length
    channel_mask = channel_offsets < head_size
    q_mask = query_mask[:, None] & channel_mask[None, :]

    q_rows = (
        query_ptr
        + (batch * query_batch_stride + group * query_group_stride + head * query_head_stride)
        + query_offsets[:, None] * query_token_stride
    )
    do_rows = (
        upstream_ptr
        + (batch * upstream_batch_stride + group * upstream_group_stride + head * upstream_head_stride)
        + query_offsets[:, None] * upstream_token_stride
    )
    row_base = (batch * lse_batch_stride + group * lse_group_stride + head * lse_head_stride) + (
        query_offsets * lse_token_stride
    )
    saved_lse = _load_tile(lse_ptr + row_base, query_mask, 0, even_query)
    center, log_mass = unpack_softmax_statistics(saved_lse)
    delta = _load_tile(delta_ptr + row_base, query_mask, 0.0, even_query)

    query = None
    upstream = None
    if resident_head:
        query = _load_tile(q_rows + channel_offsets[None, :] * query_channel_stride, q_mask, 0.0, even_tile)
        upstream = _load_tile(do_rows + channel_offsets[None, :] * upstream_channel_stride, q_mask, 0.0, even_tile)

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
    b_base = (
        bias_ptr
        + (batch * bias_batch_stride + bias_group * bias_group_stride + head * bias_head_stride)
        + bias_offsets[:, None] * bias_query_stride
        + key_offsets[None, :] * bias_key_stride
    )
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )
    dq_rows = (
        grad_query_ptr
        + (batch * grad_query_batch_stride + group * grad_query_group_stride + head * grad_query_head_stride)
        + query_offsets[:, None] * grad_query_token_stride
    )

    feature_bound = tile_loop_bound(head_size, block_channel)
    even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)

    for start in range(0, feature_bound, block_channel):
        features = (tl.cast(start, tl.int64) + channel_offsets) if not resident_head else channel_offsets
        active_features = (features < head_size) if not resident_head else channel_mask
        grad_query = tl.zeros((block_query, block_channel), tl.float32)

        for key_start in range(0, tl.cast(key_length, index_dtype), block_key):
            key_start = tl.multiple_of(tl.cast(key_start, index_dtype), block_key)
            keys = key_start + key_offsets
            key_mask = keys < key_length
            key_keep = key_mask
            if mask_kind == _MASK_KEY:
                key_keep &= _load_tile(m_base + keys * mask_key_stride, key_mask, 0, even_key).to(tl.int1)
            kv_mask = key_keep[:, None] & active_features[None, :]
            k_rows = k_base + key_start * key_token_stride
            v_rows = v_base + key_start * value_token_stride
            key_tile = _load_tile(
                k_rows + features[None, :] * key_channel_stride,
                kv_mask,
                0.0,
                even_kv if resident_head else False,
            )
            if resident_head:
                scores = tl.dot(query, tl.trans(key_tile), input_precision=input_precision)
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
                    True if token_start is not None else even_query & even_key,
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
                value_tile = _load_tile(v_rows + features[None, :] * value_channel_stride, kv_mask, 0.0, even_kv)
                grad_probabilities = tl.dot(upstream, tl.trans(value_tile), input_precision=input_precision)
            else:
                grad_probabilities = value_feature_dot(
                    do_rows,
                    v_rows,
                    query_mask,
                    key_keep,
                    upstream_channel_stride,
                    value_channel_stride,
                    head_size,
                    block_query,
                    block_key,
                    block_channel,
                    input_precision,
                )
            grad_scores = attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])
            grad_query = attention_score_dot(
                grad_scores,
                key_tile,
                input_precision,
                grad_query,
                allowed,
            )

        grad_query *= scale
        dq_mask = query_mask[:, None] & active_features[None, :]
        if check_mask:
            mask_contaminated |= masked_attention_has_nan(grad_query, dq_mask)
        tl.store(
            dq_rows + features[None, :] * grad_query_channel_stride,
            grad_query,
            mask=dq_mask,
        )
    return mask_contaminated


@triton.jit
def attention_key_major_scores(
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
    even_key: tl.constexpr,
    even_query: tl.constexpr,
    input_precision: tl.constexpr,
    resident_head: tl.constexpr,
    fuse_bias: tl.constexpr = True,
    bias_key_mask=None,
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
    if has_bias:
        bias = attention_bias_tile(
            bias_tile,
            query_mask[:, None] & (key_mask if bias_key_mask is None else bias_key_mask)[None, :],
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
    lse_ptr,
    delta_ptr,
    upstream_ptr,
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
    lse_batch_stride,
    lse_group_stride,
    lse_head_stride,
    lse_token_stride,
    upstream_batch_stride,
    upstream_group_stride,
    upstream_token_stride,
    upstream_head_stride,
    upstream_channel_stride,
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
    bias_ptr,
    bias_batch_stride,
    bias_group_stride,
    bias_head_stride,
    bias_query_stride,
    bias_key_stride,
    token_start,
    grid_offsets,
    head_size: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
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
    if not resident_head:
        key_offsets = key_offsets.to(tl.int64)
        channel_offsets = channel_offsets.to(tl.int64)
    bias_offsets = key_offsets
    if token_start is not None:
        key_offsets += token_start
    key_mask = key_offsets < key_length
    m_base = mask_ptr + (
        _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout)
        + group * mask_group_stride
        + head * mask_head_stride
    )
    key_keep = key_mask
    if mask_kind == _MASK_KEY:
        key_keep &= _load_tile(m_base + key_offsets * mask_key_stride, key_mask, 0, even_key).to(tl.int1)
    even_kv: tl.constexpr = even_key & even_head_size & (mask_kind != _MASK_KEY)
    channel_mask = channel_offsets < head_size

    k_rows = (
        key_ptr
        + (batch * key_batch_stride + group * key_group_stride + head * key_head_stride)
        + key_offsets[:, None] * key_token_stride
    )
    v_rows = (
        value_ptr
        + (batch * value_batch_stride + group * value_group_stride + head * value_head_stride)
        + key_offsets[:, None] * value_token_stride
    )
    key = None
    value = None
    if resident_head:
        kv_load_mask = key_keep[:, None] & channel_mask[None, :]
        key = _load_tile(k_rows + channel_offsets[None, :] * key_channel_stride, kv_load_mask, 0.0, even_kv)
        if need_grad_key:
            value = _load_tile(v_rows + channel_offsets[None, :] * value_channel_stride, kv_load_mask, 0.0, even_kv)

    q_base = (
        query_ptr
        + (batch * query_batch_stride + group * query_group_stride + head * query_head_stride)
        + query_offsets[:, None] * query_token_stride
    )
    do_base = (
        upstream_ptr
        + (batch * upstream_batch_stride + group * upstream_group_stride + head * upstream_head_stride)
        + query_offsets[:, None] * upstream_token_stride
    )
    row_base = (batch * lse_batch_stride + group * lse_group_stride + head * lse_head_stride) + (
        query_offsets * lse_token_stride
    )
    b_base = (
        bias_ptr
        + (batch * bias_batch_stride + bias_group * bias_group_stride + head * bias_head_stride)
        + query_offsets[:, None] * bias_query_stride
        + bias_offsets[None, :] * bias_key_stride
    )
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

    feature_bound = tile_loop_bound(head_size, block_channel)
    for start in range(0, feature_bound, block_channel):
        features = (tl.cast(start, tl.int64) + channel_offsets) if not resident_head else channel_offsets
        active_features = (features < head_size) if not resident_head else channel_mask
        grad_key = tl.zeros((block_key, block_channel), tl.float32)
        grad_value = tl.zeros((block_key, block_channel), tl.float32)

        for query_start in range(0, tl.cast(query_length, index_dtype), block_query):
            query_start = tl.multiple_of(tl.cast(query_start, index_dtype), block_query)
            queries = query_start + query_offsets
            query_mask = queries < query_length
            q_feature_mask = query_mask[:, None] & active_features[None, :]
            q_rows = q_base + query_start * query_token_stride
            do_rows = do_base + query_start * upstream_token_stride

            q_tile = None
            do_tile = None
            if resident_head or need_grad_key:
                q_tile = _load_tile(
                    q_rows + features[None, :] * query_channel_stride,
                    q_feature_mask,
                    0.0,
                    even_tile if resident_head else False,
                )
            if resident_head or need_grad_value:
                do_tile = _load_tile(
                    do_rows + features[None, :] * upstream_channel_stride,
                    q_feature_mask,
                    0.0,
                    even_tile if resident_head else False,
                )

            rows = row_base + query_start * lse_token_stride
            if need_grad_key:
                delta = _load_tile(delta_ptr + rows, query_mask, 0.0, even_query)
            statistics = _load_tile(lse_ptr + rows, query_mask, 0, even_query)
            center, log_mass = unpack_softmax_statistics(statistics)

            scores_t, allowed = attention_key_major_scores(
                key,
                q_tile,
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
                even_key,
                even_query,
                input_precision,
                resident_head,
            )
            allowed = allowed if mask_kind == _MASK_PAIR and handle_masked_nonfinite else None
            probabilities_t = attention_probabilities(scores_t, center[None, :], log_mass[None, :])
            if need_grad_key:
                if resident_head:
                    grad_probabilities_t = tl.dot(value, tl.trans(do_tile), input_precision=input_precision)
                else:
                    grad_probabilities_t = value_feature_dot(
                        v_rows,
                        do_rows,
                        key_keep,
                        query_mask,
                        value_channel_stride,
                        upstream_channel_stride,
                        head_size,
                        block_key,
                        block_query,
                        block_channel,
                        input_precision,
                    )
                grad_scores_t = attention_score_gradient(
                    scores_t, probabilities_t, grad_probabilities_t, delta[None, :]
                )
            if need_grad_value:
                grad_value = attention_probability_dot(
                    probabilities_t,
                    do_tile,
                    input_precision,
                    grad_value,
                    allowed,
                )
            if need_grad_key:
                grad_key = attention_score_dot(
                    grad_scores_t,
                    q_tile,
                    input_precision,
                    grad_key,
                    allowed,
                )

        kv_out_mask = key_mask[:, None] & active_features[None, :]
        if need_grad_key:
            grad_key *= scale
            if mask_kind == _MASK_KEY:
                grad_key = tl.where(key_keep[:, None], grad_key, 0.0)
            if check_mask:
                mask_contaminated |= masked_attention_has_nan(grad_key, kv_out_mask)
            tl.store(
                dk_rows + features[None, :] * grad_key_channel_stride,
                grad_key,
                mask=kv_out_mask,
            )
        if need_grad_value:
            if mask_kind == _MASK_KEY:
                grad_value = tl.where(key_keep[:, None], grad_value, 0.0)
            if check_mask:
                mask_contaminated |= masked_attention_has_nan(grad_value, kv_out_mask)
            tl.store(
                dv_rows + features[None, :] * grad_value_channel_stride,
                grad_value,
                mask=kv_out_mask,
            )
    return mask_contaminated


@triton.jit
def _grad_bias_half(
    query,
    upstream,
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
    upstream_rows=None,
    head_size: tl.constexpr = 0,
    upstream_channel_stride=0,
    value_channel_stride=0,
    value_feature: tl.constexpr = 0,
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
    if mask_kind == _MASK_KEY:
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
            upstream_rows,
            v_ptrs,
            q_mask,
            k_mask,
            upstream_channel_stride,
            value_channel_stride,
            head_size,
            bias_tile.shape[0],
            bias_tile.shape[1],
            value_feature,
            input_precision,
        )
    else:
        grad_probabilities = tl.dot(upstream, tl.trans(value), input_precision=input_precision)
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
    upstream_ptr,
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
    upstream_batch_stride,
    upstream_group_stride,
    upstream_token_stride,
    upstream_head_stride,
    upstream_channel_stride,
    query_length,
    key_length,
    num_heads,
    first_group,
    group_count,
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
    value_feature: tl.constexpr = 0,
    compact_heads: tl.constexpr = False,
    batch_count=1,
    broadcast_batches: tl.constexpr = False,
    wide_offsets: tl.constexpr = False,
):
    score_feature: tl.constexpr = block_channel if head_size > block_channel else 0
    grad_feature: tl.constexpr = value_feature or score_feature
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
    bias1 = None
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
            upstream_ptr
            + (batch * upstream_batch_stride + head * upstream_head_stride)
            + q_offsets[:, None] * upstream_token_stride
        )
    else:
        v_base = (
            value_ptr
            + (batch * value_batch_stride + head * value_head_stride)
            + k_offsets[:, None] * value_token_stride
            + channel_offsets[None, :] * value_channel_stride
        )
        do_base = (
            upstream_ptr
            + (batch * upstream_batch_stride + head * upstream_head_stride)
            + q_offsets[:, None] * upstream_token_stride
            + channel_offsets[None, :] * upstream_channel_stride
        )
    row_base = (batch * lse_batch_stride + head * lse_head_stride) + q_offsets * lse_token_stride
    mask_rows = mask_ptr + _mask_batch_offset(batch, mask_batch_stride, mask_batch_layout) + head * mask_head_stride
    m_base = mask_rows + k_offsets * mask_key_stride
    pair_m_base = mask_rows + q_offsets[:, None] * mask_query_stride + k_offsets[None, :] * mask_key_stride

    accumulator0 = tl.zeros((block_query, half_key), tl.float32)
    accumulator1 = tl.zeros((block_query, half_key), tl.float32)
    heads_per_owner = num_heads if compact_heads else 1
    members_per_batch = tl.cast(group_count, index_dtype) * heads_per_owner
    members = members_per_batch * batch_count
    for member in range(0, members):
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
            + batch_offset * upstream_batch_stride
            + group * upstream_group_stride
            + head_offset * upstream_head_stride
        )
        query = None
        if not score_feature:
            query = _load_tile(q_rows + channel_offsets[None, :] * query_channel_stride, q_load_mask, 0.0, even_tile)
        upstream = None if grad_feature else _load_tile(do_rows, q_load_mask, 0.0, even_tile)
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
            upstream,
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
            upstream_rows=do_rows,
            head_size=head_size,
            upstream_channel_stride=upstream_channel_stride,
            value_channel_stride=value_channel_stride,
            value_feature=grad_feature,
            query_rows=q_rows,
            query_channel_stride=query_channel_stride,
            key_channel_stride=key_channel_stride,
            score_feature=score_feature,
        )
        if split:
            accumulator1 = _grad_bias_half(
                query,
                upstream,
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
                upstream_rows=do_rows,
                head_size=head_size,
                upstream_channel_stride=upstream_channel_stride,
                value_channel_stride=value_channel_stride,
                value_feature=grad_feature,
                query_rows=q_rows,
                query_channel_stride=query_channel_stride,
                key_channel_stride=key_channel_stride,
                score_feature=score_feature,
            )
    return accumulator0, accumulator1, q_offsets, k_offsets, q_mask, k_mask0, k_mask1, half_offset


@triton.jit
def _store_bias_result(
    accum_base,
    out_base,
    value0,
    value1,
    mask0,
    mask1,
    half_stride,
    split: tl.constexpr,
    accumulate: tl.constexpr,
    final_store: tl.constexpr,
):
    if accumulate:
        value0 += tl.load(accum_base, mask=mask0, other=0.0).to(tl.float32)
    if final_store:
        tl.store(out_base, value0, mask=mask0)
    else:
        tl.store(accum_base, value0, mask=mask0)
    if split:
        if accumulate:
            value1 += tl.load(accum_base + half_stride, mask=mask1, other=0.0).to(tl.float32)
        if final_store:
            tl.store(out_base + half_stride, value1, mask=mask1)
        else:
            tl.store(accum_base + half_stride, value1, mask=mask1)


@triton.jit
def _flash_attention_grad_bias(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    accum_ptr,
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
    upstream_batch_stride,
    upstream_group_stride,
    upstream_token_stride,
    upstream_head_stride,
    upstream_channel_stride,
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
    include_full_bias: tl.constexpr = False,
    bias_groups=1,
    tasks=0,
    bias_group_stride=0,
    grad_bias_group_stride=0,
    value_feature: tl.constexpr = 0,
    compact_heads: tl.constexpr = False,
    compact_queries: tl.constexpr = False,
    batch_count=1,
    broadcast_batches: tl.constexpr = False,
    accumulate: tl.constexpr = False,
    final_store: tl.constexpr = True,
    wide_offsets: tl.constexpr = False,
    grid_offsets=(None, None, None),
) -> None:
    index_dtype: tl.constexpr = tl.int64 if wide_offsets else tl.int32
    split: tl.constexpr = block_key >= 128
    half_key: tl.constexpr = block_key // 2 if split else block_key
    query_blocks = tl.cdiv(tl.cast(query_length, index_dtype), block_query)
    query_owners = 1 if compact_queries else query_blocks
    bias_heads = 1 if compact_heads else num_heads

    if include_full_bias:
        tile = tl.program_id(0).to(tl.int64)
        key_blocks = tl.cdiv(tl.cast(key_length, index_dtype), block_key)
        while tile < tasks:
            k_block = tile % key_blocks
            local = tile // key_blocks
            query_owner = local % query_owners
            local //= query_owners
            head = local % bias_heads
            owner = local // bias_heads
            bias_group = owner % bias_groups
            batch = owner // bias_groups
            head_offset = (
                bias_group * grad_bias_group_stride + batch * grad_bias_batch_stride + head * grad_bias_head_stride
            )
            if compact_queries:
                row0 = tl.zeros((half_key,), tl.float32)
                row1 = tl.zeros((half_key,), tl.float32)
                for q_block in range(0, query_blocks):
                    acc0, acc1, _qo, _ko, _qm, _km0, _km1, _ho = _flash_attention_bias_tile(
                        query_ptr,
                        key_ptr,
                        value_ptr,
                        mask_ptr,
                        bias_ptr + bias_group * bias_group_stride,
                        lse_ptr,
                        delta_ptr,
                        upstream_ptr,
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
                        upstream_batch_stride,
                        upstream_group_stride,
                        upstream_token_stride,
                        upstream_head_stride,
                        upstream_channel_stride,
                        query_length,
                        key_length,
                        num_heads,
                        bias_group,
                        1,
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
                        value_feature=value_feature,
                        compact_heads=compact_heads,
                        batch_count=batch_count,
                        broadcast_batches=broadcast_batches,
                        wide_offsets=wide_offsets,
                    )
                    row0 += tl.sum(acc0, axis=0)
                    if split:
                        row1 += tl.sum(acc1, axis=0)
                k_offsets = tl.cast(k_block, index_dtype) * block_key + tl.arange(0, half_key).to(index_dtype)
                k_mask0 = k_offsets < key_length
                k_mask1 = (k_offsets + half_key) < key_length
                col_off = head_offset + k_offsets * grad_bias_key_stride
                _store_bias_result(
                    accum_ptr + col_off,
                    grad_bias_ptr + col_off,
                    row0,
                    row1,
                    k_mask0,
                    k_mask1,
                    tl.full((), half_key, index_dtype) * grad_bias_key_stride,
                    split,
                    accumulate,
                    final_store,
                )
            else:
                acc0, acc1, q_offsets, k_offsets, q_mask, k_mask0, k_mask1, half_offset = _flash_attention_bias_tile(
                    query_ptr,
                    key_ptr,
                    value_ptr,
                    mask_ptr,
                    bias_ptr + bias_group * bias_group_stride,
                    lse_ptr,
                    delta_ptr,
                    upstream_ptr,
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
                    upstream_batch_stride,
                    upstream_group_stride,
                    upstream_token_stride,
                    upstream_head_stride,
                    upstream_channel_stride,
                    query_length,
                    key_length,
                    num_heads,
                    bias_group,
                    1,
                    batch,
                    head,
                    query_owner,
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
                    value_feature=value_feature,
                    compact_heads=compact_heads,
                    batch_count=batch_count,
                    broadcast_batches=broadcast_batches,
                    wide_offsets=wide_offsets,
                )
                tile_off = (
                    head_offset
                    + q_offsets[:, None] * grad_bias_query_stride
                    + k_offsets[None, :] * grad_bias_key_stride
                )
                _store_bias_result(
                    accum_ptr + tile_off,
                    grad_bias_ptr + tile_off,
                    acc0,
                    acc1,
                    q_mask[:, None] & k_mask0[None, :],
                    q_mask[:, None] & k_mask1[None, :],
                    half_offset * grad_bias_key_stride,
                    split,
                    accumulate,
                    final_store,
                )
            tile += tl.num_programs(0)
    else:
        batch_head = _program_index(0, grid_offsets).to(tl.int64)
        batch = batch_head // bias_heads
        head = batch_head % bias_heads
        query_owner = _program_index(1, grid_offsets).to(tl.int64)
        k_block = _program_index(2, grid_offsets)
        head_offset = batch * grad_bias_batch_stride + head * grad_bias_head_stride
        if compact_queries:
            row0 = tl.zeros((half_key,), tl.float32)
            row1 = tl.zeros((half_key,), tl.float32)
            for q_block in range(0, query_blocks):
                acc0, acc1, _qo, _ko, _qm, _km0, _km1, _ho = _flash_attention_bias_tile(
                    query_ptr,
                    key_ptr,
                    value_ptr,
                    mask_ptr,
                    bias_ptr,
                    lse_ptr,
                    delta_ptr,
                    upstream_ptr,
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
                    upstream_batch_stride,
                    upstream_group_stride,
                    upstream_token_stride,
                    upstream_head_stride,
                    upstream_channel_stride,
                    query_length,
                    key_length,
                    num_heads,
                    0,
                    num_groups,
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
                    value_feature=value_feature,
                    compact_heads=compact_heads,
                    batch_count=batch_count,
                    broadcast_batches=broadcast_batches,
                    wide_offsets=wide_offsets,
                )
                row0 += tl.sum(acc0, axis=0)
                if split:
                    row1 += tl.sum(acc1, axis=0)
            k_offsets = tl.cast(k_block, index_dtype) * block_key + tl.arange(0, half_key).to(index_dtype)
            k_mask0 = k_offsets < key_length
            k_mask1 = (k_offsets + half_key) < key_length
            col_off = head_offset + k_offsets * grad_bias_key_stride
            _store_bias_result(
                accum_ptr + col_off,
                grad_bias_ptr + col_off,
                row0,
                row1,
                k_mask0,
                k_mask1,
                tl.full((), half_key, index_dtype) * grad_bias_key_stride,
                split,
                accumulate,
                final_store,
            )
        else:
            acc0, acc1, q_offsets, k_offsets, q_mask, k_mask0, k_mask1, half_offset = _flash_attention_bias_tile(
                query_ptr,
                key_ptr,
                value_ptr,
                mask_ptr,
                bias_ptr,
                lse_ptr,
                delta_ptr,
                upstream_ptr,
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
                upstream_batch_stride,
                upstream_group_stride,
                upstream_token_stride,
                upstream_head_stride,
                upstream_channel_stride,
                query_length,
                key_length,
                num_heads,
                0,
                num_groups,
                batch,
                head,
                query_owner,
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
                value_feature=value_feature,
                compact_heads=compact_heads,
                batch_count=batch_count,
                broadcast_batches=broadcast_batches,
                wide_offsets=wide_offsets,
            )
            tile_off = (
                head_offset + q_offsets[:, None] * grad_bias_query_stride + k_offsets[None, :] * grad_bias_key_stride
            )
            _store_bias_result(
                accum_ptr + tile_off,
                grad_bias_ptr + tile_off,
                acc0,
                acc1,
                q_mask[:, None] & k_mask0[None, :],
                q_mask[:, None] & k_mask1[None, :],
                half_offset * grad_bias_key_stride,
                split,
                accumulate,
                final_store,
            )
