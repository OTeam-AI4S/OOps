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

from oops.core.triton import tile_loop_bound

from ...flash import MASK_KEY, MASK_PAIR
from ...flash.triton.kernel import (
    MASKED_LOGIT,
    attention_bias_tile,
    attention_forward_scores,
    attention_probabilities,
    attention_probability_dot,
    attention_score_dot,
    attention_score_gradient,
    attention_value_update,
    attention_value_weights,
    masked_attention_has_nan,
    normalize_attention_output,
    pack_softmax_statistics,
    softmax_backward_dscores,
    unpack_softmax_statistics,
    value_feature_dot,
)

_MASK_KEY = tl.constexpr(MASK_KEY)
_MASK_PAIR = tl.constexpr(MASK_PAIR)


@triton.jit
def _segmented_query_domain(query_offsets_ptr, sample, num_groups, packed_groups: tl.constexpr):
    prefix_groups = 1
    if packed_groups:
        row = query_offsets_ptr + sample.to(tl.int64) * packed_groups
        start = tl.load(row).to(tl.int64)
        end = tl.load(row + packed_groups).to(tl.int64)
        groups = tl.load(row + 1).to(tl.int64)
        packed_layout = tl.load(row + 2)
        length = (end - start) // tl.maximum(groups, 1)
        if packed_groups == 4:
            prefix_groups = tl.maximum(tl.load(row + 3), 1)
    else:
        start = tl.load(query_offsets_ptr + sample).to(tl.int64)
        end = tl.load(query_offsets_ptr + sample + 1).to(tl.int64)
        groups = tl.cast(num_groups, tl.int64)
        packed_layout = 0
        length = end - start
    return start, length, groups, packed_layout, prefix_groups


@triton.jit
def _segmented_sample_tensor(
    pointer,
    start,
    token_stride,
    group_stride,
    length,
    groups,
    packed_layout,
    packed_groups: tl.constexpr,
    separate_group_axis: tl.constexpr,
    prefix_groups,
):
    # Cell boundaries flatten groups and tokens even when storage retains an axis.
    if packed_groups == 4:
        sample_start = start // prefix_groups
        ragged_groups = groups // prefix_groups
        sample_token_stride = tl.where(packed_layout == 1, ragged_groups * token_stride, token_stride)
        ragged_stride = tl.where(packed_layout == 1, token_stride, length * token_stride)
        group_strides = (ragged_stride, group_stride, prefix_groups)
    elif packed_groups:
        if separate_group_axis:
            token_stride = tl.cast(token_stride, tl.int64)
            group_stride = tl.cast(group_stride, tl.int64)
            sample_start = start // tl.maximum(length, 1)
            sample_token_stride = group_stride
            group_strides = (token_stride, 0, 1)
        else:
            sample_start = start
            sample_token_stride = tl.where(packed_layout == 1, groups * token_stride, token_stride)
            group_strides = (tl.where(packed_layout == 1, token_stride, length * token_stride), 0, 1)
    else:
        sample_start = start
        sample_token_stride = token_stride
        group_strides = (group_stride, 0, 1)
    return pointer + sample_start * token_stride, sample_token_stride, group_strides


@triton.jit
def _segmented_group_offset(group, strides):
    return (group // strides[2]) * strides[0] + (group % strides[2]) * strides[1]


@triton.jit
def _bind_mask_layout(logical, physical, count, shape, strides, width, address_columns, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    offset = tl.load(logical + index, index < count, other=0)
    # Each entry is a flat logical offset or a step along one packed axis.
    # Decode it in row-major order, then apply the actual view's strides.
    remaining = offset
    address = tl.full((block,), 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, 0, -1):
        address += (remaining % shape[axis]) * strides[axis]
        remaining //= shape[axis]
    address += remaining * strides[0]
    # Factorized group extents are counts, not addresses.
    tl.store(physical + index, tl.where(index % width < address_columns, address, offset), index < count)


@triton.jit
def _segmented_mask_tensor(
    mask,
    offsets,
    sample_index,
    position_stride,
    group_stride,
    head_stride,
    key_length,
    mask_layout_width: tl.constexpr,
):
    if mask_layout_width:
        row = offsets + sample_index.to(tl.int64) * mask_layout_width
        start = tl.load(row)
        group_stride = tl.load(row + 1)
        head_stride = tl.load(row + 2)
        query_stride = tl.load(row + 3)
        key_stride = tl.load(row + 4)
        return mask + start, key_stride, query_stride, group_stride, head_stride
    start = tl.load(offsets + sample_index).to(tl.int64)
    position_stride = tl.cast(position_stride, tl.int64)
    return mask + start * position_stride, position_stride, key_length * position_stride, group_stride, head_stride


@triton.jit
def _segmented_mask_group_offset(layout, sample, group, stride, width: tl.constexpr, packed_groups: tl.constexpr):
    if width > 5:
        row = layout + sample.to(tl.int64) * width + 5
        if packed_groups == 4:
            return _factorized_group_offset(row, group, (width - 5) // 2)
        return tl.load(row + group)
    return group * stride


@triton.jit
def _factorized_group_offset(row, group, rank: tl.constexpr):
    offset = tl.full((), 0, tl.int64)
    for index in tl.static_range(0, rank):
        axis = rank - index - 1
        extent = tl.maximum(tl.load(row + rank + axis), 1)
        offset += (group % extent) * tl.load(row + axis)
        group //= extent
    return offset


@triton.jit
def _segmented_bias_domain(
    layout,
    sample,
    online_groups,
    online_heads,
    query_length,
    key_length,
    has_bias: tl.constexpr,
    bias_layout_width: tl.constexpr,
):
    if has_bias and bias_layout_width:
        row = layout + sample.to(tl.int64) * bias_layout_width
        start = tl.load(row)
        groups = tl.load(row + 1)
        heads = tl.load(row + 2)
        queries = tl.load(row + 3)
        keys = tl.load(row + 4)
        group_stride = tl.load(row + 5)
        head_stride = tl.load(row + 6)
        query_stride = tl.load(row + 7)
        key_stride = tl.load(row + 8)
    else:
        start = tl.load(layout + sample) if has_bias else 0
        groups = tl.cast(online_groups, tl.int64)
        heads, queries, keys = online_heads, query_length, key_length
        group_stride, head_stride, query_stride, key_stride = 0, 0, key_length, 1
    return start, groups, heads, queries, keys, group_stride, head_stride, query_stride, key_stride


@triton.jit
def _segmented_bias_group_offset(layout, sample, group, stride, width: tl.constexpr, packed_groups: tl.constexpr):
    if width > 9:
        row = layout + sample.to(tl.int64) * width + 9
        if packed_groups == 4:
            return _factorized_group_offset(row, group, (width - 9) // 3)
        return tl.load(row + group)
    return group * stride


@triton.jit
def _segmented_bias_attention_group(
    layout, sample, index, sample_groups, width: tl.constexpr, packed_groups: tl.constexpr
):
    if width > 9:
        row = layout + sample.to(tl.int64) * width
        if packed_groups == 4:
            rank: tl.constexpr = (width - 9) // 3
            owned_groups = tl.maximum(tl.load(row + 1), 1)
            share = tl.maximum(sample_groups // owned_groups, 1)
            owner, replica = index // share, index % share
            group = tl.full((), 0, tl.int64)
            stride = tl.full((), 1, tl.int64)
            for dim in tl.static_range(0, rank):
                axis = rank - dim - 1
                extent = tl.maximum(tl.load(row + 9 + rank + axis), 1)
                owned = tl.maximum(tl.load(row + 9 + 2 * rank + axis), 1)
                varies = owned != 1
                group += tl.where(varies, owner % owned, replica % extent) * stride
                owner //= owned
                replica //= tl.where(varies, 1, extent)
                stride *= extent
            return group
        return tl.load(row + 9 + sample_groups + index)
    return index


@triton.jit
def _segmented_bias_channel_offset(group, head, groups, heads, group_stride, head_stride, indexed_bias: tl.constexpr):
    offset = tl.full((), 0, tl.int64)
    if not indexed_bias:
        offset = tl.where(groups == 1, 0, group) * group_stride + tl.where(heads == 1, 0, head) * head_stride
    return offset


@triton.jit
def _segmented_rows(pointer, positions, token_stride, group, group_stride, head, head_stride):
    return (
        pointer + positions[:, None] * token_stride + _segmented_group_offset(group, group_stride) + head * head_stride
    )


@triton.jit
def _segmented_features(rows, mask, channels, channel_mask, channel_stride):
    return tl.load(rows + channels[None, :] * channel_stride, mask[:, None] & channel_mask[None, :], other=0.0)


@triton.jit
def _store_segmented_features(rows, value, mask, channels, channel_mask, channel_stride):
    tl.store(rows + channels[None, :] * channel_stride, value, mask[:, None] & channel_mask[None, :])


@triton.jit
def _segmented_delta_tile(
    output_rows,
    upstream_rows,
    query_mask,
    channels,
    channel_mask,
    output_channel_stride,
    upstream_channel_stride,
    gradient=None,
):
    output = _segmented_features(output_rows, query_mask, channels, channel_mask, output_channel_stride)
    if gradient is None:
        gradient = _segmented_features(upstream_rows, query_mask, channels, channel_mask, upstream_channel_stride)
    return tl.sum(output.to(tl.float32) * gradient.to(tl.float32), axis=1)


@triton.jit
def _segmented_delta(
    output_rows,
    upstream_rows,
    query_mask,
    output_channel_stride,
    upstream_channel_stride,
    head_size: tl.constexpr,
    block_channel: tl.constexpr,
    gradient=None,
):
    lanes = tl.arange(0, block_channel).to(tl.int64)
    delta = _segmented_delta_tile(
        output_rows,
        upstream_rows,
        query_mask,
        lanes,
        lanes < head_size,
        output_channel_stride,
        upstream_channel_stride,
        gradient,
    )
    for start in tl.range(
        block_channel, tile_loop_bound(head_size, block_channel), block_channel, num_stages=1, loop_unroll_factor=1
    ):
        channels = tl.cast(start, tl.int64) + lanes
        delta += _segmented_delta_tile(
            output_rows,
            upstream_rows,
            query_mask,
            channels,
            channels < head_size,
            output_channel_stride,
            upstream_channel_stride,
        )
    return delta


@triton.jit
def _segmented_tiled_dscores(
    scores,
    lse,
    delta,
    upstream_rows,
    value_rows,
    query_mask,
    key_mask,
    upstream_channel_stride,
    value_channel_stride,
    head_size: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
):
    grad_probabilities = value_feature_dot(
        upstream_rows,
        value_rows,
        query_mask,
        key_mask,
        upstream_channel_stride,
        value_channel_stride,
        head_size,
        block_query,
        block_key,
        block_channel,
        input_precision,
    )
    center, log_mass = unpack_softmax_statistics(lse)
    probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
    return probabilities, attention_score_gradient(scores, probabilities, grad_probabilities, delta[:, None])


@triton.jit
def _segmented_pair_bias_attention_forward(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    output_ptr,
    public_output_ptr,
    lse_ptr,
    query_sample_offsets_ptr,
    key_sample_offsets_ptr,
    mask_sample_offsets_ptr,
    bias_sample_offsets_ptr,
    query_token_stride,
    query_group_stride,
    query_head_stride,
    query_channel_stride,
    key_token_stride,
    key_group_stride,
    key_head_stride,
    key_channel_stride,
    value_token_stride,
    value_group_stride,
    value_head_stride,
    value_channel_stride,
    mask_position_stride,
    mask_group_stride,
    mask_head_stride,
    bias_position_stride,
    bias_group_stride,
    bias_head_stride,
    output_token_stride,
    output_group_stride,
    output_head_stride,
    output_channel_stride,
    lse_token_stride,
    lse_group_stride,
    lse_head_stride,
    num_samples,
    num_groups,
    num_heads,
    mask_groups,
    bias_groups,
    bias_heads,
    scale,
    head_size: tl.constexpr,
    num_programs: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    write_lse: tl.constexpr,
    write_public: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    packed_groups: tl.constexpr,
    separate_group_axes: tl.constexpr,
    input_precision: tl.constexpr,
    bias_layout_width: tl.constexpr,
    mask_layout_width: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    indexed_bias: tl.constexpr = bias_layout_width != 0
    value_dtype: tl.constexpr = value_ptr.dtype.element_ty
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)
    channel_lanes = tl.arange(0, block_channel).to(tl.int64)
    feature_bound = tile_loop_bound(head_size, block_channel)
    channel_mask = channel_lanes < head_size

    for sample_index in range(0, num_samples):
        sample = sample_index
        query_start, query_length, sample_groups, packed_layout, prefix_groups = _segmented_query_domain(
            query_sample_offsets_ptr, sample, num_groups, packed_groups
        )
        key_start = tl.load(key_sample_offsets_ptr + sample).to(tl.int64)
        key_end = tl.load(key_sample_offsets_ptr + sample + 1).to(tl.int64)
        key_length = key_end - key_start
        if packed_groups:
            key_length //= tl.maximum(sample_groups, 1)
        (
            bias_start,
            _bias_groups,
            _bias_heads,
            _bias_queries,
            _bias_keys,
            bias_group_cells,
            bias_head_cells,
            bias_query_cells,
            bias_key_cells,
        ) = _segmented_bias_domain(
            bias_sample_offsets_ptr,
            sample,
            bias_groups,
            bias_heads,
            query_length,
            key_length,
            has_bias,
            bias_layout_width,
        )
        sample_query_ptr, sample_query_token_stride, sample_query_group_stride = _segmented_sample_tensor(
            query_ptr,
            query_start,
            query_token_stride,
            query_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_key_ptr, sample_key_token_stride, sample_key_group_stride = _segmented_sample_tensor(
            key_ptr,
            key_start,
            key_token_stride,
            key_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 2) & 3,
            packed_groups,
            (separate_group_axes & 2) != 0,
            prefix_groups,
        )
        sample_value_ptr, sample_value_token_stride, sample_value_group_stride = _segmented_sample_tensor(
            value_ptr,
            key_start,
            value_token_stride,
            value_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 4) & 3,
            packed_groups,
            (separate_group_axes & 4) != 0,
            prefix_groups,
        )
        if write_public:
            sample_output_offset, sample_output_token_stride, sample_output_group_stride = _segmented_sample_tensor(
                0,
                query_start,
                output_token_stride,
                output_group_stride,
                query_length,
                sample_groups,
                packed_layout & 3,
                packed_groups,
                (separate_group_axes & 1) != 0,
                prefix_groups,
            )
        else:
            sample_output_ptr, sample_output_token_stride, sample_output_group_stride = _segmented_sample_tensor(
                output_ptr,
                query_start,
                output_token_stride,
                output_group_stride,
                query_length,
                sample_groups,
                packed_layout & 3,
                packed_groups,
                (separate_group_axes & 1) != 0,
                prefix_groups,
            )
        sample_lse_ptr, sample_lse_token_stride, sample_lse_group_stride = _segmented_sample_tensor(
            lse_ptr,
            query_start,
            lse_token_stride,
            lse_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        (
            sample_mask_ptr,
            sample_mask_position_stride,
            mask_query_stride,
            sample_mask_group_stride,
            sample_mask_head_stride,
        ) = _segmented_mask_tensor(
            mask_ptr,
            mask_sample_offsets_ptr,
            sample,
            mask_position_stride,
            mask_group_stride,
            mask_head_stride,
            key_length,
            mask_layout_width,
        )
        num_query_blocks = tl.cdiv(query_length, block_query)
        problem_end = last_problem_end + sample_groups * num_heads * num_query_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            channels = channel_lanes
            query_block = local_tile % num_query_blocks
            group_head = local_tile // num_query_blocks
            head = group_head % num_heads
            group = group_head // num_heads
            mask_group = tl.where(mask_groups == 1, 0, group)
            mask_group_offset = _segmented_mask_group_offset(
                mask_sample_offsets_ptr, sample, mask_group, sample_mask_group_stride, mask_layout_width, packed_groups
            )
            bias_group_offset = _segmented_bias_group_offset(
                bias_sample_offsets_ptr, sample, group, bias_group_cells, bias_layout_width, packed_groups
            )
            bias_base = bias_start + bias_group_offset + head * bias_head_cells
            bias_channels = _segmented_bias_channel_offset(
                group, head, bias_groups, bias_heads, bias_group_stride, bias_head_stride, indexed_bias
            )

            queries = query_block * block_query + query_lanes
            query_mask = queries < query_length
            query_rows = _segmented_rows(
                sample_query_ptr,
                queries,
                sample_query_token_stride,
                group,
                sample_query_group_stride,
                head,
                query_head_stride,
            )
            query = None
            if head_size <= block_channel:
                query = _segmented_features(query_rows, query_mask, channels, channel_mask, query_channel_stride)
            if write_public:
                output_offsets = _segmented_rows(
                    sample_output_offset,
                    queries,
                    sample_output_token_stride,
                    group,
                    sample_output_group_stride,
                    head,
                    output_head_stride,
                )
                output_rows = output_ptr + output_offsets
            else:
                output_rows = _segmented_rows(
                    sample_output_ptr,
                    queries,
                    sample_output_token_stride,
                    group,
                    sample_output_group_stride,
                    head,
                    output_head_stride,
                )
            max_score = tl.full((block_query,), MASKED_LOGIT, tl.float32)
            normalizer = tl.zeros((block_query,), tl.float32)
            value_mass = tl.zeros((block_query,), tl.float32)
            accumulator = tl.zeros((block_query, block_channel), tl.float32)
            k_base = _segmented_rows(
                sample_key_ptr,
                key_lanes,
                sample_key_token_stride,
                group,
                sample_key_group_stride,
                head,
                key_head_stride,
            )
            v_base = _segmented_rows(
                sample_value_ptr,
                key_lanes,
                sample_value_token_stride,
                group,
                sample_value_group_stride,
                head,
                value_head_stride,
            )
            b_base = (
                bias_ptr
                + bias_channels
                + (bias_base + queries[:, None] * bias_query_cells + key_lanes[None, :] * bias_key_cells)
                * bias_position_stride
            )
            m_base = sample_mask_ptr + mask_group_offset + head * sample_mask_head_stride

            if write_public:
                public_rows = public_output_ptr + output_offsets
            for first in tl.range(0, feature_bound, block_channel, loop_unroll_factor=1):
                features = tl.cast(first, tl.int64) + channel_lanes
                active = features < head_size
                max_score = tl.full((block_query,), MASKED_LOGIT, tl.float32)
                normalizer = tl.zeros((block_query,), tl.float32)
                value_mass = tl.zeros((block_query,), tl.float32)
                accumulator = tl.zeros((block_query, block_channel), tl.float32)

                for key_block_start in range(0, key_length, block_key):
                    key_block_start = tl.multiple_of(key_block_start, block_key)
                    scores, key_keep, keep_pairs = attention_forward_scores(
                        query,
                        query_rows,
                        k_base,
                        b_base,
                        m_base,
                        key_block_start,
                        key_lanes,
                        queries,
                        query_mask,
                        channels,
                        channel_mask,
                        key_length,
                        scale,
                        sample_key_token_stride,
                        key_channel_stride,
                        query_channel_stride,
                        bias_key_cells * bias_position_stride,
                        sample_mask_position_stride,
                        mask_query_stride,
                        head_size,
                        mask_kind,
                        has_bias,
                        False,
                        False,
                        False,
                        block_query,
                        block_key,
                        block_channel,
                        input_precision,
                        head_size > block_channel,
                        False,
                    )
                    value_rows = v_base + key_block_start * sample_value_token_stride
                    allowed = keep_pairs if mask_kind == _MASK_PAIR and handle_masked_nonfinite else None
                    weights, old_weight, max_score, normalizer, value_mass = attention_value_weights(
                        scores, max_score, normalizer, value_mass, value_dtype
                    )
                    value = _segmented_features(value_rows, key_keep, features, active, value_channel_stride)
                    accumulator = attention_value_update(
                        accumulator, weights, old_weight, value, input_precision, allowed=allowed
                    )

                normalized = normalize_attention_output(accumulator, value_mass, value_dtype)
                if check_mask:
                    mask_contaminated |= masked_attention_has_nan(normalized, query_mask[:, None] & active[None, :])
                _store_segmented_features(
                    output_rows,
                    normalized,
                    query_mask,
                    features,
                    active,
                    output_channel_stride,
                )
                if write_public:
                    _store_segmented_features(
                        public_rows, normalized, query_mask, features, active, output_channel_stride
                    )
                if write_lse and first == 0:
                    lse_value = pack_softmax_statistics(max_score, normalizer)
                    tl.store(
                        sample_lse_ptr
                        + queries * sample_lse_token_stride
                        + _segmented_group_offset(group, sample_lse_group_stride)
                        + head * lse_head_stride,
                        lse_value,
                        mask=query_mask,
                    )
            tile_index += num_programs

        last_problem_end = problem_end
    return mask_contaminated


@triton.jit
def _segmented_pair_bias_attention_backward_preprocess(
    output_ptr,
    upstream_ptr,
    delta_ptr,
    query_sample_offsets_ptr,
    output_token_stride,
    output_group_stride,
    output_head_stride,
    output_channel_stride,
    upstream_token_stride,
    upstream_group_stride,
    upstream_head_stride,
    upstream_channel_stride,
    delta_token_stride,
    delta_group_stride,
    delta_head_stride,
    num_samples,
    num_groups,
    num_heads,
    head_size: tl.constexpr,
    num_programs: tl.constexpr,
    block_query: tl.constexpr,
    block_channel: tl.constexpr,
    packed_groups: tl.constexpr,
    separate_group_axes: tl.constexpr,
) -> None:
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)

    for sample_index in range(0, num_samples):
        sample = sample_index
        query_start, query_length, sample_groups, packed_layout, prefix_groups = _segmented_query_domain(
            query_sample_offsets_ptr, sample, num_groups, packed_groups
        )
        sample_output_ptr, sample_output_token_stride, sample_output_group_stride = _segmented_sample_tensor(
            output_ptr,
            query_start,
            output_token_stride,
            output_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_delta_ptr, sample_delta_token_stride, sample_delta_group_stride = _segmented_sample_tensor(
            delta_ptr,
            query_start,
            delta_token_stride,
            delta_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_upstream_ptr, sample_upstream_token_stride, sample_upstream_group_stride = _segmented_sample_tensor(
            upstream_ptr,
            query_start,
            upstream_token_stride,
            upstream_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        num_query_blocks = tl.cdiv(query_length, block_query)
        problem_end = last_problem_end + sample_groups * num_heads * num_query_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            query_block = local_tile % num_query_blocks
            group_head = local_tile // num_query_blocks
            head = group_head % num_heads
            group = group_head // num_heads
            queries = query_block * block_query + query_lanes
            query_mask = queries < query_length
            output_rows = _segmented_rows(
                sample_output_ptr,
                queries,
                sample_output_token_stride,
                group,
                sample_output_group_stride,
                head,
                output_head_stride,
            )
            upstream_rows = _segmented_rows(
                sample_upstream_ptr,
                queries,
                sample_upstream_token_stride,
                group,
                sample_upstream_group_stride,
                head,
                upstream_head_stride,
            )
            delta = _segmented_delta(
                output_rows,
                upstream_rows,
                query_mask,
                output_channel_stride,
                upstream_channel_stride,
                head_size,
                block_channel,
            )
            tl.store(
                sample_delta_ptr
                + queries * sample_delta_token_stride
                + _segmented_group_offset(group, sample_delta_group_stride)
                + head * delta_head_stride,
                delta,
                mask=query_mask,
            )
            tile_index += num_programs

        last_problem_end = problem_end


@triton.jit
def _segmented_pair_bias_attention_backward_query(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_query_ptr,
    query_sample_offsets_ptr,
    key_sample_offsets_ptr,
    mask_sample_offsets_ptr,
    bias_sample_offsets_ptr,
    query_token_stride,
    query_group_stride,
    query_head_stride,
    query_channel_stride,
    key_token_stride,
    key_group_stride,
    key_head_stride,
    key_channel_stride,
    value_token_stride,
    value_group_stride,
    value_head_stride,
    value_channel_stride,
    mask_position_stride,
    mask_group_stride,
    mask_head_stride,
    bias_position_stride,
    bias_group_stride,
    bias_head_stride,
    lse_token_stride,
    lse_group_stride,
    lse_head_stride,
    delta_token_stride,
    delta_group_stride,
    delta_head_stride,
    upstream_token_stride,
    upstream_group_stride,
    upstream_head_stride,
    upstream_channel_stride,
    grad_query_token_stride,
    grad_query_group_stride,
    grad_query_head_stride,
    grad_query_channel_stride,
    num_samples,
    num_groups,
    num_heads,
    mask_groups,
    bias_groups,
    bias_heads,
    scale,
    head_size: tl.constexpr,
    num_programs: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    packed_groups: tl.constexpr,
    separate_group_axes: tl.constexpr,
    input_precision: tl.constexpr,
    bias_layout_width: tl.constexpr,
    mask_layout_width: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    indexed_bias: tl.constexpr = bias_layout_width != 0
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)
    channel_lanes = tl.arange(0, block_channel).to(tl.int64)
    feature_bound = tile_loop_bound(head_size, block_channel)
    channel_mask = channel_lanes < head_size

    for sample_index in range(0, num_samples):
        sample = sample_index
        query_start, query_length, sample_groups, packed_layout, prefix_groups = _segmented_query_domain(
            query_sample_offsets_ptr, sample, num_groups, packed_groups
        )
        key_start = tl.load(key_sample_offsets_ptr + sample).to(tl.int64)
        key_end = tl.load(key_sample_offsets_ptr + sample + 1).to(tl.int64)
        key_length = key_end - key_start
        if packed_groups:
            key_length //= tl.maximum(sample_groups, 1)
        (
            bias_start,
            _bias_groups,
            _bias_heads,
            _bias_queries,
            _bias_keys,
            bias_group_cells,
            bias_head_cells,
            bias_query_cells,
            bias_key_cells,
        ) = _segmented_bias_domain(
            bias_sample_offsets_ptr,
            sample,
            bias_groups,
            bias_heads,
            query_length,
            key_length,
            has_bias,
            bias_layout_width,
        )
        sample_query_ptr, sample_query_token_stride, sample_query_group_stride = _segmented_sample_tensor(
            query_ptr,
            query_start,
            query_token_stride,
            query_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_key_ptr, sample_key_token_stride, sample_key_group_stride = _segmented_sample_tensor(
            key_ptr,
            key_start,
            key_token_stride,
            key_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 2) & 3,
            packed_groups,
            (separate_group_axes & 2) != 0,
            prefix_groups,
        )
        sample_value_ptr, sample_value_token_stride, sample_value_group_stride = _segmented_sample_tensor(
            value_ptr,
            key_start,
            value_token_stride,
            value_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 4) & 3,
            packed_groups,
            (separate_group_axes & 4) != 0,
            prefix_groups,
        )
        sample_lse_ptr, sample_lse_token_stride, sample_lse_group_stride = _segmented_sample_tensor(
            lse_ptr,
            query_start,
            lse_token_stride,
            lse_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_delta_ptr, sample_delta_token_stride, sample_delta_group_stride = _segmented_sample_tensor(
            delta_ptr,
            query_start,
            delta_token_stride,
            delta_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_upstream_ptr, sample_upstream_token_stride, sample_upstream_group_stride = _segmented_sample_tensor(
            upstream_ptr,
            query_start,
            upstream_token_stride,
            upstream_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_grad_query_ptr, sample_grad_query_token_stride, sample_grad_query_group_stride = (
            _segmented_sample_tensor(
                grad_query_ptr,
                query_start,
                grad_query_token_stride,
                grad_query_group_stride,
                query_length,
                sample_groups,
                packed_layout & 3,
                packed_groups,
                (separate_group_axes & 1) != 0,
                prefix_groups,
            )
        )
        (
            sample_mask_ptr,
            sample_mask_position_stride,
            mask_query_stride,
            sample_mask_group_stride,
            sample_mask_head_stride,
        ) = _segmented_mask_tensor(
            mask_ptr,
            mask_sample_offsets_ptr,
            sample,
            mask_position_stride,
            mask_group_stride,
            mask_head_stride,
            key_length,
            mask_layout_width,
        )
        num_query_blocks = tl.cdiv(query_length, block_query)
        problem_end = last_problem_end + sample_groups * num_heads * num_query_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            channels = channel_lanes
            query_block = local_tile % num_query_blocks
            group_head = local_tile // num_query_blocks
            head = group_head % num_heads
            group = group_head // num_heads
            mask_group = tl.where(mask_groups == 1, 0, group)
            mask_group_offset = _segmented_mask_group_offset(
                mask_sample_offsets_ptr,
                sample,
                mask_group,
                sample_mask_group_stride,
                mask_layout_width,
                packed_groups,
            )
            bias_group_offset = _segmented_bias_group_offset(
                bias_sample_offsets_ptr, sample, group, bias_group_cells, bias_layout_width, packed_groups
            )
            bias_base = bias_start + bias_group_offset + head * bias_head_cells
            bias_channels = _segmented_bias_channel_offset(
                group, head, bias_groups, bias_heads, bias_group_stride, bias_head_stride, indexed_bias
            )
            queries = query_block * block_query + query_lanes
            query_mask = queries < query_length
            query_rows = _segmented_rows(
                sample_query_ptr,
                queries,
                sample_query_token_stride,
                group,
                sample_query_group_stride,
                head,
                query_head_stride,
            )
            if head_size <= block_channel:
                query = _segmented_features(query_rows, query_mask, channels, channel_mask, query_channel_stride)
            upstream_rows = _segmented_rows(
                sample_upstream_ptr,
                queries,
                sample_upstream_token_stride,
                group,
                sample_upstream_group_stride,
                head,
                upstream_head_stride,
            )
            if head_size <= block_channel:
                upstream = _segmented_features(
                    upstream_rows, query_mask, channels, channel_mask, upstream_channel_stride
                )
            lse = tl.load(
                sample_lse_ptr
                + queries * sample_lse_token_stride
                + _segmented_group_offset(group, sample_lse_group_stride)
                + head * lse_head_stride,
                mask=query_mask,
                other=0,
            )
            delta = tl.load(
                sample_delta_ptr
                + queries * sample_delta_token_stride
                + _segmented_group_offset(group, sample_delta_group_stride)
                + head * delta_head_stride,
                mask=query_mask,
                other=0.0,
            )
            grad_query_rows = _segmented_rows(
                sample_grad_query_ptr,
                queries,
                sample_grad_query_token_stride,
                group,
                sample_grad_query_group_stride,
                head,
                grad_query_head_stride,
            )

            for first in tl.range(0, feature_bound, block_channel, loop_unroll_factor=1):
                features = tl.cast(first, tl.int64) + channel_lanes
                active = features < head_size
                grad_query = tl.zeros((block_query, block_channel), tl.float32)

                for key_block_start in range(0, key_length, block_key):
                    key_block_start = tl.multiple_of(key_block_start, block_key)
                    keys = key_block_start + key_lanes
                    key_mask = keys < key_length
                    key_keep = key_mask
                    if mask_kind == _MASK_KEY:
                        key_keep &= tl.load(
                            sample_mask_ptr
                            + keys * sample_mask_position_stride
                            + mask_group_offset
                            + head * sample_mask_head_stride,
                            mask=key_mask,
                            other=0,
                        ).to(tl.int1)
                    key_rows = _segmented_rows(
                        sample_key_ptr,
                        keys,
                        sample_key_token_stride,
                        group,
                        sample_key_group_stride,
                        head,
                        key_head_stride,
                    )
                    key_tile = _segmented_features(key_rows, key_keep, features, active, key_channel_stride)
                    value_rows = _segmented_rows(
                        sample_value_ptr,
                        keys,
                        sample_value_token_stride,
                        group,
                        sample_value_group_stride,
                        head,
                        value_head_stride,
                    )
                    if head_size > block_channel:
                        scores = (
                            value_feature_dot(
                                query_rows,
                                key_rows,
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
                            * scale
                        )
                    else:
                        scores = tl.dot(query, tl.trans(key_tile), input_precision=input_precision) * scale
                    bias_positions = bias_base + queries[:, None] * bias_query_cells + keys[None, :] * bias_key_cells
                    if has_bias:
                        bias = attention_bias_tile(
                            bias_ptr + bias_channels + bias_positions * bias_position_stride,
                            query_mask[:, None] & key_mask[None, :],
                            0.0,
                            False,
                            bias_key_cells * bias_position_stride,
                        )
                        scores += bias
                    allowed = None
                    if mask_kind == _MASK_KEY:
                        scores = tl.where(key_keep[None, :], scores, MASKED_LOGIT)
                    elif mask_kind == _MASK_PAIR:
                        keep = tl.load(
                            sample_mask_ptr
                            + queries[:, None] * mask_query_stride
                            + keys[None, :] * sample_mask_position_stride
                            + mask_group_offset
                            + head * sample_mask_head_stride,
                            mask=query_mask[:, None] & key_mask[None, :],
                            other=0,
                        ).to(tl.int1)
                        allowed = keep if handle_masked_nonfinite else None
                        scores = tl.where(keep, scores, MASKED_LOGIT)
                    scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
                    if head_size > block_channel:
                        _probabilities, grad_scores = _segmented_tiled_dscores(
                            scores,
                            lse,
                            delta,
                            upstream_rows,
                            value_rows,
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
                    else:
                        value = _segmented_features(value_rows, key_keep, channels, channel_mask, value_channel_stride)
                        _probabilities, grad_scores = softmax_backward_dscores(
                            scores, lse, upstream, value, delta, input_precision
                        )
                    product = attention_score_dot(grad_scores, key_tile, input_precision, allowed=allowed)
                    grad_query += product * scale

                if check_mask:
                    mask_contaminated |= masked_attention_has_nan(grad_query, query_mask[:, None] & active[None, :])
                _store_segmented_features(
                    grad_query_rows, grad_query, query_mask, features, active, grad_query_channel_stride
                )
            tile_index += num_programs

        last_problem_end = problem_end
    return mask_contaminated


@triton.jit
def _segmented_pair_bias_attention_backward_key_value(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_key_ptr,
    grad_value_ptr,
    query_sample_offsets_ptr,
    key_sample_offsets_ptr,
    mask_sample_offsets_ptr,
    bias_sample_offsets_ptr,
    query_token_stride,
    query_group_stride,
    query_head_stride,
    query_channel_stride,
    key_token_stride,
    key_group_stride,
    key_head_stride,
    key_channel_stride,
    value_token_stride,
    value_group_stride,
    value_head_stride,
    value_channel_stride,
    mask_position_stride,
    mask_group_stride,
    mask_head_stride,
    bias_position_stride,
    bias_group_stride,
    bias_head_stride,
    lse_token_stride,
    lse_group_stride,
    lse_head_stride,
    delta_token_stride,
    delta_group_stride,
    delta_head_stride,
    upstream_token_stride,
    upstream_group_stride,
    upstream_head_stride,
    upstream_channel_stride,
    grad_key_token_stride,
    grad_key_group_stride,
    grad_key_head_stride,
    grad_key_channel_stride,
    grad_value_token_stride,
    grad_value_group_stride,
    grad_value_head_stride,
    grad_value_channel_stride,
    num_samples,
    num_groups,
    num_heads,
    mask_groups,
    bias_groups,
    bias_heads,
    scale,
    head_size: tl.constexpr,
    num_programs: tl.constexpr,
    mask_kind: tl.constexpr,
    has_bias: tl.constexpr,
    need_grad_key: tl.constexpr,
    need_grad_value: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    packed_groups: tl.constexpr,
    separate_group_axes: tl.constexpr,
    input_precision: tl.constexpr,
    bias_layout_width: tl.constexpr,
    mask_layout_width: tl.constexpr,
    handle_masked_nonfinite: tl.constexpr,
):
    mask_contaminated = False
    check_mask: tl.constexpr = mask_kind == _MASK_PAIR and not handle_masked_nonfinite
    indexed_bias: tl.constexpr = bias_layout_width != 0
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)
    channel_lanes = tl.arange(0, block_channel).to(tl.int64)
    feature_bound = tile_loop_bound(head_size, block_channel)
    channel_mask = channel_lanes < head_size

    for sample_index in range(0, num_samples):
        sample = sample_index
        query_start, query_length, sample_groups, packed_layout, prefix_groups = _segmented_query_domain(
            query_sample_offsets_ptr, sample, num_groups, packed_groups
        )
        key_start = tl.load(key_sample_offsets_ptr + sample).to(tl.int64)
        key_end = tl.load(key_sample_offsets_ptr + sample + 1).to(tl.int64)
        key_length = key_end - key_start
        if packed_groups:
            key_length //= tl.maximum(sample_groups, 1)
        (
            bias_start,
            _bias_groups,
            _bias_heads,
            _bias_queries,
            _bias_keys,
            bias_group_cells,
            bias_head_cells,
            bias_query_cells,
            bias_key_cells,
        ) = _segmented_bias_domain(
            bias_sample_offsets_ptr,
            sample,
            bias_groups,
            bias_heads,
            query_length,
            key_length,
            has_bias,
            bias_layout_width,
        )
        sample_query_ptr, sample_query_token_stride, sample_query_group_stride = _segmented_sample_tensor(
            query_ptr,
            query_start,
            query_token_stride,
            query_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_key_ptr, sample_key_token_stride, sample_key_group_stride = _segmented_sample_tensor(
            key_ptr,
            key_start,
            key_token_stride,
            key_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 2) & 3,
            packed_groups,
            (separate_group_axes & 2) != 0,
            prefix_groups,
        )
        sample_value_ptr, sample_value_token_stride, sample_value_group_stride = _segmented_sample_tensor(
            value_ptr,
            key_start,
            value_token_stride,
            value_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 4) & 3,
            packed_groups,
            (separate_group_axes & 4) != 0,
            prefix_groups,
        )
        sample_lse_ptr, sample_lse_token_stride, sample_lse_group_stride = _segmented_sample_tensor(
            lse_ptr,
            query_start,
            lse_token_stride,
            lse_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_delta_ptr, sample_delta_token_stride, sample_delta_group_stride = _segmented_sample_tensor(
            delta_ptr,
            query_start,
            delta_token_stride,
            delta_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_upstream_ptr, sample_upstream_token_stride, sample_upstream_group_stride = _segmented_sample_tensor(
            upstream_ptr,
            query_start,
            upstream_token_stride,
            upstream_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_grad_key_ptr, sample_grad_key_token_stride, sample_grad_key_group_stride = _segmented_sample_tensor(
            grad_key_ptr,
            key_start,
            grad_key_token_stride,
            grad_key_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 2) & 3,
            packed_groups,
            (separate_group_axes & 2) != 0,
            prefix_groups,
        )
        sample_grad_value_ptr, sample_grad_value_token_stride, sample_grad_value_group_stride = (
            _segmented_sample_tensor(
                grad_value_ptr,
                key_start,
                grad_value_token_stride,
                grad_value_group_stride,
                key_length,
                sample_groups,
                (packed_layout >> 4) & 3,
                packed_groups,
                (separate_group_axes & 4) != 0,
                prefix_groups,
            )
        )
        (
            sample_mask_ptr,
            sample_mask_position_stride,
            mask_query_stride,
            sample_mask_group_stride,
            sample_mask_head_stride,
        ) = _segmented_mask_tensor(
            mask_ptr,
            mask_sample_offsets_ptr,
            sample,
            mask_position_stride,
            mask_group_stride,
            mask_head_stride,
            key_length,
            mask_layout_width,
        )
        num_key_blocks = tl.cdiv(key_length, block_key)
        problem_end = last_problem_end + sample_groups * num_heads * num_key_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            channels = channel_lanes
            key_block = local_tile % num_key_blocks
            group_head = local_tile // num_key_blocks
            head = group_head % num_heads
            group = group_head // num_heads
            mask_group = tl.where(mask_groups == 1, 0, group)
            mask_group_offset = _segmented_mask_group_offset(
                mask_sample_offsets_ptr, sample, mask_group, sample_mask_group_stride, mask_layout_width, packed_groups
            )
            bias_group_offset = _segmented_bias_group_offset(
                bias_sample_offsets_ptr, sample, group, bias_group_cells, bias_layout_width, packed_groups
            )
            bias_base = bias_start + bias_group_offset + head * bias_head_cells
            bias_channels = _segmented_bias_channel_offset(
                group, head, bias_groups, bias_heads, bias_group_stride, bias_head_stride, indexed_bias
            )
            keys = key_block * block_key + key_lanes
            key_mask = keys < key_length
            key_keep = key_mask
            if mask_kind == _MASK_KEY:
                key_keep &= tl.load(
                    sample_mask_ptr
                    + keys * sample_mask_position_stride
                    + mask_group_offset
                    + head * sample_mask_head_stride,
                    mask=key_mask,
                    other=0,
                ).to(tl.int1)
            key_rows = _segmented_rows(
                sample_key_ptr,
                keys,
                sample_key_token_stride,
                group,
                sample_key_group_stride,
                head,
                key_head_stride,
            )
            if head_size <= block_channel:
                key = _segmented_features(key_rows, key_keep, channels, channel_mask, key_channel_stride)
            value_rows = _segmented_rows(
                sample_value_ptr,
                keys,
                sample_value_token_stride,
                group,
                sample_value_group_stride,
                head,
                value_head_stride,
            )
            if need_grad_key and head_size <= block_channel:
                value = _segmented_features(value_rows, key_keep, channels, channel_mask, value_channel_stride)
            grad_key_rows = _segmented_rows(
                sample_grad_key_ptr,
                keys,
                sample_grad_key_token_stride,
                group,
                sample_grad_key_group_stride,
                head,
                grad_key_head_stride,
            )
            grad_value_rows = _segmented_rows(
                sample_grad_value_ptr,
                keys,
                sample_grad_value_token_stride,
                group,
                sample_grad_value_group_stride,
                head,
                grad_value_head_stride,
            )
            for first in tl.range(0, feature_bound, block_channel, loop_unroll_factor=1):
                features = tl.cast(first, tl.int64) + channel_lanes
                active = features < head_size
                grad_key = tl.zeros((block_key, block_channel), tl.float32)
                grad_value = tl.zeros((block_key, block_channel), tl.float32)

                for query_block_start in range(0, query_length, block_query):
                    query_block_start = tl.multiple_of(query_block_start, block_query)
                    queries = query_block_start + query_lanes
                    query_mask = queries < query_length
                    query_rows = _segmented_rows(
                        sample_query_ptr,
                        queries,
                        sample_query_token_stride,
                        group,
                        sample_query_group_stride,
                        head,
                        query_head_stride,
                    )
                    q_tile = _segmented_features(query_rows, query_mask, features, active, query_channel_stride)
                    upstream_rows = _segmented_rows(
                        sample_upstream_ptr,
                        queries,
                        sample_upstream_token_stride,
                        group,
                        sample_upstream_group_stride,
                        head,
                        upstream_head_stride,
                    )
                    up_tile = _segmented_features(upstream_rows, query_mask, features, active, upstream_channel_stride)
                    lse = tl.load(
                        sample_lse_ptr
                        + queries * sample_lse_token_stride
                        + _segmented_group_offset(group, sample_lse_group_stride)
                        + head * lse_head_stride,
                        mask=query_mask,
                        other=0,
                    )
                    if head_size > block_channel:
                        scores = (
                            value_feature_dot(
                                query_rows,
                                key_rows,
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
                            * scale
                        )
                    else:
                        scores = tl.dot(q_tile, tl.trans(key), input_precision=input_precision) * scale
                    if has_bias:
                        bias_positions = (
                            bias_base + queries[:, None] * bias_query_cells + keys[None, :] * bias_key_cells
                        )
                        bias = attention_bias_tile(
                            bias_ptr + bias_channels + bias_positions * bias_position_stride,
                            query_mask[:, None] & key_mask[None, :],
                            0.0,
                            False,
                            bias_key_cells * bias_position_stride,
                        )
                        scores += bias
                    allowed = None
                    if mask_kind == _MASK_KEY:
                        scores = tl.where(key_keep[None, :], scores, MASKED_LOGIT)
                    elif mask_kind == _MASK_PAIR:
                        keep = tl.load(
                            sample_mask_ptr
                            + queries[:, None] * mask_query_stride
                            + keys[None, :] * sample_mask_position_stride
                            + mask_group_offset
                            + head * sample_mask_head_stride,
                            mask=query_mask[:, None] & key_mask[None, :],
                            other=0,
                        ).to(tl.int1)
                        allowed = tl.trans(keep) if handle_masked_nonfinite else None
                        scores = tl.where(keep, scores, MASKED_LOGIT)
                    scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
                    if need_grad_key:
                        delta = tl.load(
                            sample_delta_ptr
                            + queries * sample_delta_token_stride
                            + _segmented_group_offset(group, sample_delta_group_stride)
                            + head * delta_head_stride,
                            mask=query_mask,
                            other=0,
                        )
                        if head_size > block_channel:
                            probabilities, grad_scores = _segmented_tiled_dscores(
                                scores,
                                lse,
                                delta,
                                upstream_rows,
                                value_rows,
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
                        else:
                            probabilities, grad_scores = softmax_backward_dscores(
                                scores, lse, up_tile, value, delta, input_precision
                            )
                        product = attention_score_dot(grad_scores.T, q_tile, input_precision, allowed=allowed)
                        grad_key += product * scale
                    else:
                        center, log_mass = unpack_softmax_statistics(lse)
                        probabilities = attention_probabilities(scores, center[:, None], log_mass[:, None])
                    if need_grad_value:
                        grad_value += attention_probability_dot(
                            probabilities.T, up_tile, input_precision, allowed=allowed
                        )

                if need_grad_key:
                    if mask_kind == _MASK_KEY:
                        grad_key = tl.where(key_keep[:, None], grad_key, 0.0)
                    if check_mask:
                        mask_contaminated |= masked_attention_has_nan(grad_key, key_mask[:, None] & active[None, :])
                    _store_segmented_features(
                        grad_key_rows, grad_key, key_mask, features, active, grad_key_channel_stride
                    )
                if need_grad_value:
                    if mask_kind == _MASK_KEY:
                        grad_value = tl.where(key_keep[:, None], grad_value, 0.0)
                    if check_mask:
                        mask_contaminated |= masked_attention_has_nan(grad_value, key_mask[:, None] & active[None, :])
                    _store_segmented_features(
                        grad_value_rows, grad_value, key_mask, features, active, grad_value_channel_stride
                    )
            tile_index += num_programs

        last_problem_end = problem_end
    return mask_contaminated


@triton.jit
def _pair_bias_grad_scores_for_group_head(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    bias_base,
    bias_query_cells,
    bias_key_cells,
    group,
    head,
    query_length,
    key_length,
    queries,
    keys,
    channels,
    query_mask,
    key_mask,
    channel_mask,
    query_token_stride,
    query_group_stride,
    query_head_stride,
    query_channel_stride,
    key_token_stride,
    key_group_stride,
    key_head_stride,
    key_channel_stride,
    value_token_stride,
    value_group_stride,
    value_head_stride,
    value_channel_stride,
    mask_position_stride,
    mask_query_stride,
    mask_head_stride,
    bias_position_stride,
    lse_token_stride,
    lse_group_stride,
    lse_head_stride,
    delta_token_stride,
    delta_group_stride,
    delta_head_stride,
    upstream_token_stride,
    upstream_group_stride,
    upstream_head_stride,
    upstream_channel_stride,
    scale,
    mask_kind: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    input_precision: tl.constexpr,
    value_feature: tl.constexpr = 0,
    head_size: tl.constexpr = 0,
):
    query_rows = _segmented_rows(
        query_ptr, queries, query_token_stride, group, query_group_stride, head, query_head_stride
    )
    key_rows = _segmented_rows(key_ptr, keys, key_token_stride, group, key_group_stride, head, key_head_stride)
    if head_size > block_channel:
        score = value_feature_dot(
            query_rows,
            key_rows,
            query_mask,
            key_mask,
            query_channel_stride,
            key_channel_stride,
            head_size,
            block_query,
            block_key,
            block_channel,
            input_precision,
        )
    else:
        query = _segmented_features(query_rows, query_mask, channels, channel_mask, query_channel_stride)
        key = _segmented_features(key_rows, key_mask, channels, channel_mask, key_channel_stride)
        score = tl.dot(query, tl.trans(key), input_precision=input_precision)
    if not value_feature and head_size <= block_channel:
        value = tl.load(
            value_ptr
            + keys[:, None] * value_token_stride
            + _segmented_group_offset(group, value_group_stride)
            + head * value_head_stride
            + channels[None, :] * value_channel_stride,
            mask=key_mask[:, None] & channel_mask[None, :],
            other=0.0,
        )
    bias_positions = bias_base + queries[:, None] * bias_query_cells + keys[None, :] * bias_key_cells
    bias = attention_bias_tile(
        bias_ptr + bias_positions * bias_position_stride,
        query_mask[:, None] & key_mask[None, :],
        0.0,
        False,
        bias_key_cells * bias_position_stride,
    )
    scores = score * scale + bias
    if mask_kind == _MASK_KEY:
        keep = tl.load(
            mask_ptr + keys * mask_position_stride + head * mask_head_stride,
            mask=key_mask,
            other=0,
        ).to(tl.int1)
        scores = tl.where(keep[None, :], scores, MASKED_LOGIT)
    elif mask_kind == _MASK_PAIR:
        keep = tl.load(
            mask_ptr
            + queries[:, None] * mask_query_stride
            + keys[None, :] * mask_position_stride
            + head * mask_head_stride,
            mask=query_mask[:, None] & key_mask[None, :],
            other=0,
        ).to(tl.int1)
        scores = tl.where(keep, scores, MASKED_LOGIT)
    scores = tl.where(key_mask[None, :], scores, MASKED_LOGIT)
    lse = tl.load(
        lse_ptr
        + queries * lse_token_stride
        + _segmented_group_offset(group, lse_group_stride)
        + head * lse_head_stride,
        mask=query_mask,
        other=0,
    )
    delta_offset = (
        queries * delta_token_stride + _segmented_group_offset(group, delta_group_stride) + head * delta_head_stride
    )
    delta = tl.load(delta_ptr + delta_offset, mask=query_mask, other=0.0)
    if value_feature or head_size > block_channel:
        upstream_rows = _segmented_rows(
            upstream_ptr,
            queries,
            upstream_token_stride,
            group,
            upstream_group_stride,
            head,
            upstream_head_stride,
        )
        value_rows = _segmented_rows(
            value_ptr, keys, value_token_stride, group, value_group_stride, head, value_head_stride
        )
        _probabilities, grad_scores = _segmented_tiled_dscores(
            scores,
            lse,
            delta,
            upstream_rows,
            value_rows,
            query_mask,
            key_mask,
            upstream_channel_stride,
            value_channel_stride,
            head_size,
            block_query,
            block_key,
            value_feature or block_channel,
            input_precision,
        )
    else:
        upstream = tl.load(
            upstream_ptr
            + queries[:, None] * upstream_token_stride
            + _segmented_group_offset(group, upstream_group_stride)
            + head * upstream_head_stride
            + channels[None, :] * upstream_channel_stride,
            mask=query_mask[:, None] & channel_mask[None, :],
            other=0.0,
        )
        _probabilities, grad_scores = softmax_backward_dscores(
            scores,
            lse,
            upstream,
            value,
            delta,
            input_precision,
        )
    return tl.where(query_mask[:, None] & key_mask[None, :], grad_scores, 0.0)


@triton.jit
def _segmented_pair_bias_attention_grad_bias(
    query_ptr,
    key_ptr,
    value_ptr,
    mask_ptr,
    bias_ptr,
    lse_ptr,
    delta_ptr,
    upstream_ptr,
    grad_bias_ptr,
    query_sample_offsets_ptr,
    key_sample_offsets_ptr,
    mask_sample_offsets_ptr,
    bias_sample_offsets_ptr,
    query_token_stride,
    query_group_stride,
    query_head_stride,
    query_channel_stride,
    key_token_stride,
    key_group_stride,
    key_head_stride,
    key_channel_stride,
    value_token_stride,
    value_group_stride,
    value_head_stride,
    value_channel_stride,
    mask_position_stride,
    mask_group_stride,
    mask_head_stride,
    bias_position_stride,
    bias_group_stride,
    bias_head_stride,
    lse_token_stride,
    lse_group_stride,
    lse_head_stride,
    delta_token_stride,
    delta_group_stride,
    delta_head_stride,
    upstream_token_stride,
    upstream_group_stride,
    upstream_head_stride,
    upstream_channel_stride,
    grad_bias_position_stride,
    grad_bias_group_stride,
    grad_bias_head_stride,
    num_samples,
    num_groups,
    num_heads,
    mask_groups,
    bias_groups,
    bias_heads,
    head_size: tl.constexpr,
    num_programs: tl.constexpr,
    scale,
    mask_kind: tl.constexpr,
    shared_bias_group: tl.constexpr,
    shared_bias_head: tl.constexpr,
    block_query: tl.constexpr,
    block_key: tl.constexpr,
    block_channel: tl.constexpr,
    packed_groups: tl.constexpr,
    separate_group_axes: tl.constexpr,
    input_precision: tl.constexpr,
    bias_layout_width: tl.constexpr,
    mask_layout_width: tl.constexpr,
    value_feature: tl.constexpr = 0,
) -> None:
    indexed_bias: tl.constexpr = bias_layout_width != 0
    tile_index = tl.program_id(0).to(tl.int64)
    last_problem_end = tile_index * 0
    query_lanes = tl.arange(0, block_query).to(tl.int64)
    key_lanes = tl.arange(0, block_key).to(tl.int64)
    channels = tl.arange(0, block_channel).to(tl.int64)
    channel_mask = channels < head_size

    for sample_index in range(0, num_samples):
        sample = sample_index
        query_start, query_length, sample_groups, packed_layout, prefix_groups = _segmented_query_domain(
            query_sample_offsets_ptr, sample, num_groups, packed_groups
        )
        key_start = tl.load(key_sample_offsets_ptr + sample).to(tl.int64)
        key_end = tl.load(key_sample_offsets_ptr + sample + 1).to(tl.int64)
        key_length = key_end - key_start
        if packed_groups:
            key_length //= tl.maximum(sample_groups, 1)
        if not indexed_bias and packed_groups and sample_groups == 0:
            query_length = tl.full((), 1, tl.int64)
            key_length = tl.load(bias_sample_offsets_ptr + sample + 1) - tl.load(bias_sample_offsets_ptr + sample)
        (
            bias_start,
            bias_group_count,
            bias_head_count,
            bias_query_length,
            bias_key_length,
            bias_group_cells,
            bias_head_cells,
            bias_query_cells,
            bias_key_cells,
        ) = _segmented_bias_domain(
            bias_sample_offsets_ptr, sample, bias_groups, bias_heads, query_length, key_length, True, bias_layout_width
        )
        sample_query_ptr, sample_query_token_stride, sample_query_group_stride = _segmented_sample_tensor(
            query_ptr,
            query_start,
            query_token_stride,
            query_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_key_ptr, sample_key_token_stride, sample_key_group_stride = _segmented_sample_tensor(
            key_ptr,
            key_start,
            key_token_stride,
            key_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 2) & 3,
            packed_groups,
            (separate_group_axes & 2) != 0,
            prefix_groups,
        )
        sample_value_ptr, sample_value_token_stride, sample_value_group_stride = _segmented_sample_tensor(
            value_ptr,
            key_start,
            value_token_stride,
            value_group_stride,
            key_length,
            sample_groups,
            (packed_layout >> 4) & 3,
            packed_groups,
            (separate_group_axes & 4) != 0,
            prefix_groups,
        )
        sample_lse_ptr, sample_lse_token_stride, sample_lse_group_stride = _segmented_sample_tensor(
            lse_ptr,
            query_start,
            lse_token_stride,
            lse_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_delta_ptr, sample_delta_token_stride, sample_delta_group_stride = _segmented_sample_tensor(
            delta_ptr,
            query_start,
            delta_token_stride,
            delta_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        sample_upstream_ptr, sample_upstream_token_stride, sample_upstream_group_stride = _segmented_sample_tensor(
            upstream_ptr,
            query_start,
            upstream_token_stride,
            upstream_group_stride,
            query_length,
            sample_groups,
            packed_layout & 3,
            packed_groups,
            (separate_group_axes & 1) != 0,
            prefix_groups,
        )
        (
            sample_mask_ptr,
            sample_mask_position_stride,
            mask_query_stride,
            sample_mask_group_stride,
            sample_mask_head_stride,
        ) = _segmented_mask_tensor(
            mask_ptr,
            mask_sample_offsets_ptr,
            sample,
            mask_position_stride,
            mask_group_stride,
            mask_head_stride,
            key_length,
            mask_layout_width,
        )
        num_query_blocks = tl.cdiv(bias_query_length, block_query)
        num_key_blocks = tl.cdiv(bias_key_length, block_key)
        problem_end = last_problem_end + bias_group_count * bias_head_count * num_query_blocks * num_key_blocks

        while tile_index >= last_problem_end and tile_index < problem_end:
            local_tile = tile_index - last_problem_end
            key_block = local_tile % num_key_blocks
            query_head = local_tile // num_key_blocks
            query_block = query_head % num_query_blocks
            bias_group_head = query_head // num_query_blocks
            bias_head = bias_group_head % bias_head_count
            bias_group = bias_group_head // bias_head_count
            bias_channels = bias_group * bias_group_stride + bias_head * bias_head_stride if not indexed_bias else 0
            bias_grad_channels = (
                bias_group * grad_bias_group_stride + bias_head * grad_bias_head_stride if not indexed_bias else 0
            )
            group_start = tl.where(bias_group_count == 1, 0, bias_group)
            group_count = tl.where(bias_group_count == 1, sample_groups, 1)
            if bias_layout_width > 9:
                group_count = sample_groups // tl.maximum(bias_group_count, 1)
                group_start = bias_group * group_count
            first_group = _segmented_bias_attention_group(
                bias_sample_offsets_ptr, sample, group_start, sample_groups, bias_layout_width, packed_groups
            )
            bias_group_offset = _segmented_bias_group_offset(
                bias_sample_offsets_ptr,
                sample,
                first_group if bias_layout_width > 9 else bias_group,
                bias_group_cells,
                bias_layout_width,
                packed_groups,
            )
            bias_base = bias_start + bias_group_offset + bias_head * bias_head_cells
            head_start = tl.where(bias_head_count == 1, 0, bias_head)
            head_count = tl.where(bias_head_count == 1, num_heads, 1)
            query_repeats = (
                tl.where(bias_query_length == 1, tl.cdiv(query_length, block_query), 1) if indexed_bias else 1
            )
            key_repeats = tl.where(bias_key_length == 1, tl.cdiv(key_length, block_key), 1) if indexed_bias else 1

            work: tl.constexpr = tl.float32
            grad_bias = tl.zeros((block_query, block_key), work)

            bias_queries = query_block * block_query + query_lanes
            bias_keys = key_block * block_key + key_lanes
            positions = bias_base + bias_queries[:, None] * bias_query_cells + bias_keys[None, :] * bias_key_cells
            owned = (bias_queries[:, None] < bias_query_length) & (bias_keys[None, :] < bias_key_length)
            sensitive = owned
            need_scores = True
            if indexed_bias and bias_key_length == 1:
                bias = tl.load(bias_ptr + positions * bias_position_stride, owned, 0.0)
                # A finite shift of every key in one row has exactly zero adjoint.
                sensitive &= ~(tl.abs(bias) < float("inf"))
                need_scores = tl.max(sensitive.to(tl.int32)) != 0

            if need_scores:
                for group_offset in range(group_count):
                    group = _segmented_bias_attention_group(
                        bias_sample_offsets_ptr,
                        sample,
                        group_start + group_offset,
                        sample_groups,
                        bias_layout_width,
                        packed_groups,
                    )
                    mask_group = tl.where(mask_groups == 1, 0, group)
                    mask_group_offset = _segmented_mask_group_offset(
                        mask_sample_offsets_ptr,
                        sample,
                        mask_group,
                        sample_mask_group_stride,
                        mask_layout_width,
                        packed_groups,
                    )
                    for head_offset in range(head_count):
                        head = head_start + head_offset
                        for query_repeat in range(query_repeats):
                            queries = (query_block + query_repeat) * block_query + query_lanes
                            query_mask = queries < query_length
                            for key_repeat in range(key_repeats):
                                keys = (key_block + key_repeat) * block_key + key_lanes
                                key_mask = keys < key_length
                                contribution = _pair_bias_grad_scores_for_group_head(
                                    sample_query_ptr,
                                    sample_key_ptr,
                                    sample_value_ptr,
                                    sample_mask_ptr + mask_group_offset,
                                    bias_ptr + bias_channels,
                                    sample_lse_ptr,
                                    sample_delta_ptr,
                                    sample_upstream_ptr,
                                    bias_base,
                                    bias_query_cells,
                                    bias_key_cells,
                                    group,
                                    head,
                                    query_length,
                                    key_length,
                                    queries,
                                    keys,
                                    channels,
                                    query_mask,
                                    key_mask,
                                    channel_mask,
                                    sample_query_token_stride,
                                    sample_query_group_stride,
                                    query_head_stride,
                                    query_channel_stride,
                                    sample_key_token_stride,
                                    sample_key_group_stride,
                                    key_head_stride,
                                    key_channel_stride,
                                    sample_value_token_stride,
                                    sample_value_group_stride,
                                    value_head_stride,
                                    value_channel_stride,
                                    sample_mask_position_stride,
                                    mask_query_stride,
                                    sample_mask_head_stride,
                                    bias_position_stride,
                                    sample_lse_token_stride,
                                    sample_lse_group_stride,
                                    lse_head_stride,
                                    sample_delta_token_stride,
                                    sample_delta_group_stride,
                                    delta_head_stride,
                                    sample_upstream_token_stride,
                                    sample_upstream_group_stride,
                                    upstream_head_stride,
                                    upstream_channel_stride,
                                    scale,
                                    mask_kind,
                                    block_query,
                                    block_key,
                                    block_channel,
                                    input_precision,
                                    value_feature=value_feature,
                                    head_size=head_size,
                                )
                                grad_bias += contribution

            if indexed_bias and bias_query_length == 1:
                grad_bias = tl.broadcast_to(tl.sum(grad_bias, 0)[None, :], (block_query, block_key))
            if indexed_bias and bias_key_length == 1:
                grad_bias = tl.broadcast_to(tl.sum(grad_bias, 1)[:, None], (block_query, block_key))
            if indexed_bias and bias_key_length == 1:
                grad_bias = tl.where(sensitive, grad_bias, 0.0)
            tl.store(grad_bias_ptr + bias_grad_channels + positions * grad_bias_position_stride, grad_bias, owned)
            tile_index += num_programs

        last_problem_end = problem_end
