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

from oops.core.triton import feature_tile_id, negate_float_bits, paged_program_id, row_offset


@triton.jit
def _normalized_masked_atom_gradient(gradient, weight, denominator):
    return gradient * (weight / denominator.to(weight.dtype))[:, None]


@triton.jit
def _atom_mean_count_vjp(gradient, numerator, denominator):
    return -gradient * ((numerator / denominator) / denominator)


@triton.jit
def _atom_segment_sources(start, positions, length, stride, permutation_ptr, has_permutation: tl.constexpr):
    sources = start + positions * stride
    if has_permutation:
        sources = tl.load(permutation_ptr + sources, positions < length, other=0).to(tl.int64)
    return sources


@triton.jit
def _add_unsigned_count_parts(lo_left, hi_left, lo_right, hi_right):
    low = lo_left + lo_right
    high = hi_left + hi_right + (low < lo_left).to(tl.int64)
    return low, high


@triton.jit
def _add_unsigned_count_weights(low, high, weights, block_atoms: tl.constexpr):
    part_low, part_high = tl.reduce(
        (weights.to(tl.uint64), tl.full((block_atoms,), 0, tl.int64)), 0, _add_unsigned_count_parts
    )
    return _add_unsigned_count_parts(low, high, part_low, part_high)


@triton.jit
def _unsigned_count_to_float(low, high, work: tl.constexpr):
    return high.to(work) * float(1 << 64) + low.to(work)


@triton.jit
def _atom_segment_count(
    mask_ptr,
    mask_row_stride,
    start,
    length,
    stride,
    accum_dtype: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
):
    mask_dtype: tl.constexpr = mask_ptr.dtype.element_ty
    integer_count: tl.constexpr = mask_dtype.is_int() and (
        mask_dtype.primitive_bitwidth <= 32 or mask_dtype == tl.int64
    )
    work: tl.constexpr = tl.int64 if integer_count else tl.float64 if mask_dtype == tl.float64 else accum_dtype
    wide: tl.constexpr = mask_dtype == tl.uint64
    count = tl.full((), 0, tl.uint64 if wide else work)
    count_high = tl.full((), 0, tl.int64)
    for first in range(0, length, block_atoms):
        positions = first + tl.arange(0, block_atoms).to(tl.int64)
        sources = _atom_segment_sources(start, positions, length, stride, permutation_ptr, has_permutation)
        weights = tl.load(mask_ptr + sources * mask_row_stride, positions < length, other=0)
        if wide:
            count, count_high = _add_unsigned_count_weights(count, count_high, weights, block_atoms)
        else:
            count += tl.sum(weights.to(work), 0, dtype=work)
    if wide:
        count = _unsigned_count_to_float(count, count_high, work)
    return count


@triton.jit
def _atom_segment_reduce(
    atom_ptr,
    mask_ptr,
    atom_row_stride,
    mask_row_stride,
    start,
    length,
    stride,
    channel_offsets,
    channel_mask,
    has_atom_mask: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    need_count: tl.constexpr = True,
    count_words: tl.constexpr = 0,
    accum_dtype: tl.constexpr = tl.float32,
):
    mask_dtype: tl.constexpr = mask_ptr.dtype.element_ty
    work: tl.constexpr = tl.float64 if has_atom_mask and mask_dtype == tl.float64 else accum_dtype
    integer_count: tl.constexpr = (
        has_atom_mask and mask_dtype.is_int() and (mask_dtype.primitive_bitwidth <= 32 or mask_dtype == tl.int64)
    )
    count_dtype: tl.constexpr = tl.int64 if integer_count else work
    wide: tl.constexpr = count_words == 2 or (has_atom_mask and mask_dtype == tl.uint64)
    numerator = tl.zeros((block_channels,), work)
    count = tl.full((), 0, tl.uint64 if wide else count_dtype)
    count_high = tl.full((), 0, tl.int64)
    for first in range(0, length, block_atoms):
        positions = first + tl.arange(0, block_atoms).to(tl.int64)
        sources = _atom_segment_sources(start, positions, length, stride, permutation_ptr, has_permutation)
        active = positions < length
        values = tl.load(
            atom_ptr + sources[:, None] * atom_row_stride + channel_offsets[None, :],
            active[:, None] & channel_mask[None, :],
            other=0,
        ).to(work)
        if has_atom_mask:
            raw_weights = tl.load(mask_ptr + sources * mask_row_stride, active, other=0)
            weights = raw_weights.to(work)
            weighted_values = tl.where(raw_weights[:, None] != 0, values * weights[:, None], 0)
            numerator += tl.sum(weighted_values, 0, dtype=work)
            if need_count:
                if wide:
                    count, count_high = _add_unsigned_count_weights(count, count_high, raw_weights, block_atoms)
                elif integer_count:
                    count += tl.sum(raw_weights, 0, dtype=count_dtype)
                else:
                    count += tl.sum(weights, 0, dtype=count_dtype)
        else:
            numerator += tl.sum(values, 0, dtype=work)
    if not has_atom_mask:
        count = tl.cast(length, work)
    if wide and count_words == 0:
        count = _unsigned_count_to_float(count, count_high, work)
    return numerator, count, count_high


@triton.jit
def _atom_segment_reduce_for_tile(
    operands,
    permutation,
    count_active,
    has_atom_mask: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    has_permutation: tl.constexpr,
    count_words: tl.constexpr,
):
    if count_active:
        result = _atom_segment_reduce(
            *operands,
            has_atom_mask=has_atom_mask,
            block_atoms=block_atoms,
            block_channels=block_channels,
            permutation_ptr=permutation,
            has_permutation=has_permutation,
            need_count=True,
            count_words=count_words,
        )
    else:
        result = _atom_segment_reduce(
            *operands,
            has_atom_mask=has_atom_mask,
            block_atoms=block_atoms,
            block_channels=block_channels,
            permutation_ptr=permutation,
            has_permutation=has_permutation,
            need_count=False,
            count_words=count_words,
        )
    return result


@triton.jit
def _store_atom_partial_count(
    partial,
    partial_count,
    base,
    segment,
    part,
    channels,
    count,
    count_high,
    parts: tl.constexpr,
    count_words: tl.constexpr,
    active,
):
    if count_words:
        offset = segment * (count_words * parts) + part
        tl.store(partial_count + offset, tl.cast(count, tl.int64), active)
        if count_words == 2:
            tl.store(partial_count + offset + parts, count_high, active)
    else:
        tl.store(partial + base + channels * parts, count, active)


@triton.jit
def _merge_atom_partial_count(
    partial,
    partial_count,
    base,
    segment,
    part,
    channels,
    parts: tl.constexpr,
    count_words: tl.constexpr,
    work: tl.constexpr,
):
    active = part < parts
    if count_words:
        offset = segment * (count_words * parts) + part
        low = tl.load(partial_count + offset, active, 0)
        if count_words == 2:
            high = tl.load(partial_count + offset + parts, active, 0)
            low, high = tl.reduce((low.to(tl.uint64, bitcast=True), high), 0, _add_unsigned_count_parts)
            count = _unsigned_count_to_float(low, high, work)
        else:
            count = tl.sum(low, 0, dtype=tl.int64)
    else:
        count = tl.sum(tl.load(partial + base + channels * parts + part, active, 0), 0).to(work)
    return count


@triton.jit
def _atom_segment_denominator(count, length, offset: tl.constexpr, dtype: tl.constexpr, use_length: tl.constexpr):
    if use_length:
        count = length.to(dtype)
    elif count.dtype.is_int():
        count = count.to(dtype)
    return tl.where(count > 0, count + tl.full((), offset, count.dtype), 1.0)


@triton.jit
def _atom_segment_forward(
    atom_ptr,
    mask_ptr,
    out_ptr,
    channels,
    atom_row_stride,
    mask_row_stride,
    start,
    length,
    stride,
    has_atom_mask: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    statistics_numerator_ptr=None,
    statistics_count_ptr=None,
):
    channel_tile = feature_tile_id()
    channel_offsets = channel_tile * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < channels
    accum_dtype: tl.constexpr = tl.float32 if accumulate_fp32 else out_ptr.dtype.element_ty
    numerator, count, _ = _atom_segment_reduce(
        atom_ptr,
        mask_ptr,
        atom_row_stride,
        mask_row_stride,
        start,
        length,
        stride,
        channel_offsets,
        channel_mask,
        has_atom_mask,
        block_atoms,
        block_channels,
        permutation_ptr,
        has_permutation,
        need_count=normalize or statistics_count_ptr is not None,
        accum_dtype=accum_dtype,
    )
    if statistics_numerator_ptr is not None:
        tl.store(statistics_numerator_ptr + channel_offsets, numerator, channel_mask)
    if statistics_count_ptr is not None:
        tl.store(statistics_count_ptr, count, mask=channel_tile == 0)
    if normalize:
        denominator = _atom_segment_denominator(count, length, denominator_offset, accum_dtype, not has_atom_mask)
        result = numerator / denominator
    else:
        result = numerator
    tl.store(out_ptr + channel_offsets, result, channel_mask)


@triton.jit
def _atom_segment_backward(
    grad_out_ptr,
    mask_ptr,
    grad_atom_ptr,
    channels,
    atom_row_stride,
    mask_row_stride,
    start,
    length,
    stride,
    has_atom_mask: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
):
    channel_offsets = feature_tile_id() * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < channels
    atom_work: tl.constexpr = tl.float32 if accumulate_fp32 else grad_atom_ptr.dtype.element_ty
    accum_dtype: tl.constexpr = tl.float64 if has_atom_mask and mask_ptr.dtype.element_ty == tl.float64 else atom_work
    grad = tl.load(grad_out_ptr + channel_offsets * grad_channel_stride, channel_mask, other=0)
    if grad_negative:
        grad = negate_float_bits(grad)
    grad = grad.to(accum_dtype)
    if normalize:
        if has_atom_mask:
            count = _atom_segment_count(
                mask_ptr,
                mask_row_stride,
                start,
                length,
                stride,
                accum_dtype,
                block_atoms,
                permutation_ptr,
                has_permutation,
            )
        else:
            count = tl.cast(length, accum_dtype)
        denominator = _atom_segment_denominator(count, length, denominator_offset, accum_dtype, not has_atom_mask)
    for first in range(0, length, block_atoms):
        positions = first + tl.arange(0, block_atoms).to(tl.int64)
        sources = _atom_segment_sources(start, positions, length, stride, permutation_ptr, has_permutation)
        active = positions < length
        if has_atom_mask:
            weights = tl.load(mask_ptr + sources * mask_row_stride, active, other=0).to(accum_dtype)
            if normalize:
                values = _normalized_masked_atom_gradient(grad[None, :], weights, denominator)
            else:
                values = (grad[None, :] * weights[:, None]).to(accum_dtype)
        else:
            values = (grad[None, :] / denominator).to(accum_dtype) if normalize else grad[None, :]
        tl.store(
            grad_atom_ptr + sources[:, None] * atom_row_stride + channel_offsets[None, :],
            values,
            active[:, None] & channel_mask[None, :],
        )


@triton.jit
def _atom_segment_vjp(
    atom_ptr,
    mask_ptr,
    grad_out_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    atoms,
    tokens,
    channels,
    token,
    batch,
    start,
    length,
    stride,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    need_grad_atom: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
):
    work: tl.constexpr = tl.float64 if mask_ptr.dtype.element_ty == tl.float64 else tl.float32
    if normalize:
        count = _atom_segment_count(
            mask_ptr + (batch // mask_batch_repeat) * atoms,
            1,
            start,
            length,
            stride,
            work,
            block_atoms,
            permutation_ptr,
            has_permutation,
        )
        denominator = _atom_segment_denominator(count, length, denominator_offset, work, False)
        correction = tl.full((), 0.0, work)
        for channel_start in range(0, channels, block_channels):
            channel_offsets = channel_start + tl.arange(0, block_channels)
            active_channels = channel_offsets < channels
            gradient = tl.load(
                grad_out_ptr + (batch * tokens + token) * channels + channel_offsets, active_channels, other=0
            ).to(work)
            numerator, _, _ = _atom_segment_reduce(
                atom_ptr + batch * atoms * channels,
                mask_ptr + (batch // mask_batch_repeat) * atoms,
                channels,
                1,
                start,
                length,
                stride,
                channel_offsets,
                active_channels,
                True,
                block_atoms,
                block_channels,
                permutation_ptr,
                has_permutation,
            )
            correction += tl.sum(_atom_mean_count_vjp(gradient, numerator, denominator), 0)
    for first in range(0, length, block_atoms):
        positions = first + tl.arange(0, block_atoms).to(tl.int64)
        sources = _atom_segment_sources(start, positions, length, stride, permutation_ptr, has_permutation)
        active_atoms = positions < length
        weights = tl.load(mask_ptr + (batch // mask_batch_repeat) * atoms + sources, active_atoms, other=0).to(work)
        if normalize and need_grad_atom:
            weights = weights / denominator
        mask_gradient = tl.zeros((block_atoms,), work)
        for channel_start in range(0, channels, block_channels):
            channel_offsets = channel_start + tl.arange(0, block_channels)
            active_channels = channel_offsets < channels
            gradient = tl.load(
                grad_out_ptr + (batch * tokens + token) * channels + channel_offsets, active_channels, other=0
            ).to(work)
            atom = tl.load(
                atom_ptr + (batch * atoms + sources[:, None]) * channels + channel_offsets[None, :],
                active_atoms[:, None] & active_channels[None, :],
                other=0,
            ).to(work)
            signal = gradient / denominator if normalize else gradient
            mask_gradient += tl.sum(atom * signal[None, :], 1)
            if need_grad_atom:
                grad_atom = gradient[None, :] * weights[:, None]
                tl.store(
                    grad_atom_ptr + (batch * atoms + sources[:, None]) * channels + channel_offsets[None, :],
                    grad_atom,
                    active_atoms[:, None] & active_channels[None, :],
                )
        if normalize:
            mask_gradient += tl.where(count > 0, correction, 0.0)
        tl.store(grad_mask_ptr + batch * atoms + sources, mask_gradient, active_atoms)


@triton.jit
def _reduction_program_id(axis: tl.constexpr, program_offsets):
    program = tl.program_id(axis).to(tl.int64)
    if program_offsets is not None:
        program += tl.cast(program_offsets[axis], tl.int64)
    return program


@triton.jit
def _atom_to_token_reduce_regular_forward(
    atom_ptr,
    atom_mask_ptr,
    out_ptr,
    atoms,
    tokens,
    channels,
    atoms_per_token: tl.constexpr,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    _atom_segment_forward(
        atom_ptr + batch * atoms * channels,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        out_ptr + (batch * tokens + token) * channels,
        channels,
        channels,
        1,
        token * atoms_per_token,
        atoms_per_token,
        1,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
    )


@triton.jit
def _atom_to_token_reduce_regular_backward(
    grad_out_ptr,
    atom_mask_ptr,
    grad_atom_ptr,
    atoms,
    tokens,
    channels,
    atoms_per_token: tl.constexpr,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    program_offsets=None,
    grad_batch_stride=None,
    grad_token_stride=None,
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    if grad_batch_stride is None:
        grad_offset = (batch * tokens + token) * channels
    else:
        grad_offset = batch * grad_batch_stride + token * grad_token_stride
    _atom_segment_backward(
        grad_out_ptr + grad_offset,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        grad_atom_ptr + batch * atoms * channels,
        channels,
        channels,
        1,
        token * atoms_per_token,
        atoms_per_token,
        1,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
        grad_channel_stride=grad_channel_stride,
        grad_negative=grad_negative,
    )


@triton.jit
def _atom_to_token_reduce_regular_vjp(
    atom_ptr,
    atom_mask_ptr,
    grad_out_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    atoms,
    tokens,
    channels,
    atoms_per_token: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    _atom_segment_vjp(
        atom_ptr,
        atom_mask_ptr,
        grad_out_ptr,
        grad_atom_ptr,
        grad_mask_ptr,
        atoms,
        tokens,
        channels,
        token,
        batch,
        token * atoms_per_token,
        atoms_per_token,
        1,
        mask_batch_repeat,
        normalize,
        denominator_offset,
        True,
        block_channels,
        block_atoms,
    )


@triton.jit
def _atom_to_token_sorted_lower_bound(
    atom_to_token_ptr,
    atoms,
    token,
    max_iters: tl.constexpr,
):
    lo = tl.full((), 0, tl.int64)
    hi = tl.cast(atoms, tl.int64)
    for _ in range(max_iters):
        mid = (lo + hi) // 2
        active = mid < atoms
        value = tl.load(atom_to_token_ptr + mid, mask=active, other=0).to(tl.int64)
        move_right = active & (value < token)
        lo = tl.where(move_right, mid + 1, lo)
        hi = tl.where(move_right, hi, mid)
    return lo


@triton.jit
def _atom_to_token_reduce_mask_state(
    atom_ptr,
    atom_mask_ptr,
    atom_to_token_ptr,
    numerator_ptr,
    raw_denominator_ptr,
    atoms,
    tokens,
    channels,
    plan_kind: tl.constexpr,
    width: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    max_iters: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    program_offsets=None,
) -> None:

    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    if plan_kind == 0:
        start, length, stride = token * width, width, 1
    elif plan_kind == 1:
        start, length, stride = token, width, tokens
    else:
        start = _atom_to_token_sorted_lower_bound(atom_to_token_ptr, atoms, token, max_iters)
        end = _atom_to_token_sorted_lower_bound(atom_to_token_ptr, atoms, token + 1, max_iters)
        length, stride = end - start, 1
    channel_pid = feature_tile_id()
    channel_offsets = channel_pid * block_channels + tl.arange(0, block_channels)
    channel_mask = channel_offsets < channels
    numerator, count, _ = _atom_segment_reduce(
        atom_ptr + batch * atoms * channels,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        channels,
        1,
        start,
        length,
        stride,
        channel_offsets,
        channel_mask,
        True,
        block_atoms,
        block_channels,
        permutation_ptr,
        has_permutation,
    )
    tl.store(numerator_ptr + pid * channels + channel_offsets, numerator, channel_mask)
    tl.store(raw_denominator_ptr + pid, count, channel_pid == 0)


@triton.jit
def _atom_to_token_reduce_mask_backward(
    atom_ptr,
    atom_to_token_ptr,
    numerator_ptr,
    raw_denominator_ptr,
    grad_out_ptr,
    grad_mask_ptr,
    atoms,
    tokens,
    channels,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    plan_kind: tl.constexpr,
    width: tl.constexpr,
    block_channels: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    program_offsets=None,
) -> None:

    pid = _reduction_program_id(0, program_offsets)
    atom_index = pid % atoms
    batch = pid // atoms
    if plan_kind == 0:
        token = atom_index // width
    elif plan_kind == 1:
        token = atom_index % tokens
    else:
        token = tl.load(atom_to_token_ptr + atom_index).to(tl.int64)

    if has_permutation:
        atom_index = tl.load(permutation_ptr + atom_index).to(tl.int64)
    accum_dtype: tl.constexpr = tl.float64 if grad_mask_ptr.dtype.element_ty == tl.float64 else tl.float32
    if normalize:
        raw_denominator = tl.load(raw_denominator_ptr + batch * tokens + token)
        active = raw_denominator > 0
        denominator = _atom_segment_denominator(raw_denominator, 0, denominator_offset, accum_dtype, False)
    atom_dot = tl.zeros((), dtype=accum_dtype)
    if normalize:
        denominator_correction = tl.zeros((), dtype=accum_dtype)

    for channel_start in range(0, channels, block_channels):
        channel_offsets = channel_start + tl.arange(0, block_channels)
        channel_mask = channel_offsets < channels
        grad = tl.load(
            grad_out_ptr + (batch * tokens + token) * channels + channel_offsets,
            mask=channel_mask,
            other=0.0,
        ).to(accum_dtype)
        atom = tl.load(
            atom_ptr + (batch * atoms + atom_index) * channels + channel_offsets,
            mask=channel_mask,
            other=0.0,
        ).to(accum_dtype)
        if normalize:
            numerator = tl.load(
                numerator_ptr + (batch * tokens + token) * channels + channel_offsets,
                mask=channel_mask,
                other=0.0,
            ).to(accum_dtype)
            denominator_correction += tl.sum(_atom_mean_count_vjp(grad, numerator, denominator), axis=0)
        signal = grad / denominator if normalize else grad
        atom_dot += tl.sum(atom * signal, axis=0)

    if normalize:
        atom_dot += tl.where(active, denominator_correction, 0.0)
    tl.store(grad_mask_ptr + batch * atoms + atom_index, atom_dot)


@triton.jit
def _atom_group_bounds(
    atom_to_token_ptr,
    token_offsets_ptr,
    atoms,
    token,
    max_iters: tl.constexpr,
    token_offsets_stride: tl.constexpr,
    has_token_offsets: tl.constexpr,
    uniform_width: tl.constexpr,
):
    if uniform_width:
        start = token * uniform_width
        end = start + uniform_width
    elif has_token_offsets:
        start = tl.load(token_offsets_ptr + token * token_offsets_stride).to(tl.int64)
        end = tl.load(token_offsets_ptr + (token + 1) * token_offsets_stride).to(tl.int64)
    else:
        start = _atom_to_token_sorted_lower_bound(atom_to_token_ptr, atoms, token, max_iters)
        end = _atom_to_token_sorted_lower_bound(atom_to_token_ptr, atoms, token + 1, max_iters)
    return start, end


@triton.jit
def _atom_to_token_reduce_sorted_forward(
    atom_ptr,
    atom_to_token_ptr,
    atom_mask_ptr,
    out_ptr,
    atoms,
    tokens,
    channels,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    max_iters: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    token_offsets_ptr=None,
    token_offsets_stride: tl.constexpr = 1,
    has_token_offsets: tl.constexpr = False,
    uniform_width: tl.constexpr = 0,
    statistics_ptr=None,
    statistics_rows=0,
    save_statistics: tl.constexpr = False,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    start, end = _atom_group_bounds(
        atom_to_token_ptr,
        token_offsets_ptr,
        atoms,
        token,
        max_iters,
        token_offsets_stride,
        has_token_offsets,
        uniform_width,
    )
    _atom_segment_forward(
        atom_ptr + batch * atoms * channels,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        out_ptr + (batch * tokens + token) * channels,
        channels,
        channels,
        1,
        start,
        end - start,
        1,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
        permutation_ptr,
        has_permutation,
        statistics_numerator_ptr=statistics_ptr + pid * channels if save_statistics else None,
        statistics_count_ptr=statistics_ptr + statistics_rows * channels + pid if save_statistics else None,
    )


@triton.jit
def _atom_to_token_reduce_sorted_backward(
    grad_out_ptr,
    atom_to_token_ptr,
    atom_mask_ptr,
    grad_atom_ptr,
    atoms,
    tokens,
    channels,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    max_iters: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    permutation_ptr=None,
    has_permutation: tl.constexpr = False,
    token_offsets_ptr=None,
    token_offsets_stride: tl.constexpr = 1,
    has_token_offsets: tl.constexpr = False,
    uniform_width: tl.constexpr = 0,
    grad_batch_stride=None,
    grad_token_stride=None,
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    start, end = _atom_group_bounds(
        atom_to_token_ptr,
        token_offsets_ptr,
        atoms,
        token,
        max_iters,
        token_offsets_stride,
        has_token_offsets,
        uniform_width,
    )
    if grad_batch_stride is None:
        grad_row = (batch * tokens + token) * channels
    else:
        grad_row = batch * grad_batch_stride + token * grad_token_stride
    _atom_segment_backward(
        grad_out_ptr + grad_row,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        grad_atom_ptr + batch * atoms * channels,
        channels,
        channels,
        1,
        start,
        end - start,
        1,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
        permutation_ptr,
        has_permutation,
        grad_channel_stride=grad_channel_stride,
        grad_negative=grad_negative,
    )


@triton.jit
def _atom_to_token_reduce_interleaved_forward(
    atom_ptr,
    atom_mask_ptr,
    out_ptr,
    atoms,
    tokens,
    channels,
    atoms_per_token: tl.constexpr,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    _atom_segment_forward(
        atom_ptr + batch * atoms * channels,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        out_ptr + (batch * tokens + token) * channels,
        channels,
        channels,
        1,
        token,
        atoms_per_token,
        tokens,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
    )


@triton.jit
def _atom_to_token_reduce_interleaved_backward(
    grad_out_ptr,
    atom_mask_ptr,
    grad_atom_ptr,
    atoms,
    tokens,
    channels,
    atoms_per_token: tl.constexpr,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    accumulate_fp32: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    _atom_segment_backward(
        grad_out_ptr + (batch * tokens + token) * channels,
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
        grad_atom_ptr + batch * atoms * channels,
        channels,
        channels,
        1,
        token,
        atoms_per_token,
        tokens,
        has_atom_mask,
        normalize,
        denominator_offset,
        accumulate_fp32,
        block_channels,
        block_atoms,
    )


@triton.jit
def _batched_segment_offsets(
    token_offsets_ptr,
    batch,
    token,
    atoms,
    tokens,
    mapping_batch_repeat: tl.constexpr,
):
    mapping_batch = batch // mapping_batch_repeat
    offset = mapping_batch * (tokens + 1) + token
    start = tl.load(token_offsets_ptr + offset)
    end = tl.load(token_offsets_ptr + offset + 1)
    return mapping_batch * atoms, start, end - start


@triton.jit
def _atom_to_token_reduce_batched_forward(
    atom_ptr,
    atom_mask_ptr,
    token_offsets_ptr,
    permutation_ptr,
    out_ptr,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    channels: tl.constexpr,
    mapping_batch_repeat: tl.constexpr,
    has_atom_mask: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    statistics_ptr=None,
    statistics_count_offset=0,
    save_statistics: tl.constexpr = False,
    save_numerator: tl.constexpr = False,
    partial=None,
    partial_count=None,
    count_words: tl.constexpr = 0,
    partitions: tl.constexpr = 1,
    uniform_width: tl.constexpr = 0,
    program_offsets=None,
) -> None:
    program = _reduction_program_id(0, program_offsets)
    segment = program // partitions
    token = segment % tokens
    batch = segment // tokens
    if uniform_width:
        start = token * uniform_width
        scan_count = uniform_width
        permutation = None
    else:
        mapping_start, start, scan_count = _batched_segment_offsets(
            token_offsets_ptr, batch, token, atoms, tokens, mapping_batch_repeat
        )
        permutation = permutation_ptr + mapping_start
    if partitions > 1:
        partition = program % partitions
        partition_length = tl.cdiv(scan_count, partitions)
        begin = partition * partition_length
        length = tl.maximum(0, tl.minimum(scan_count - begin, partition_length))
        tile = feature_tile_id()
        columns = tile * block_channels + tl.arange(0, block_channels)
        keep_count: tl.constexpr = save_statistics or (normalize and has_atom_mask)
        operands = (
            atom_ptr + batch * atoms * channels,
            atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
            channels,
            1,
            start + begin,
            length,
            1,
            columns,
            columns < channels,
        )
        numerator, count, count_high = _atom_segment_reduce_for_tile(
            operands,
            permutation if uniform_width == 0 else token_offsets_ptr,
            keep_count and (channels <= block_channels or tile == 0),
            has_atom_mask,
            block_atoms,
            block_channels,
            uniform_width == 0,
            count_words,
        )
        partial_width = channels + (1 if keep_count and not count_words else 0)
        base = segment * partial_width * partitions + partition
        tl.store(partial + base + columns * partitions, numerator, columns < channels)
        if keep_count and tile == 0:
            _store_atom_partial_count(
                partial,
                partial_count,
                base,
                segment,
                partition,
                channels,
                count,
                count_high,
                partitions,
                count_words,
                True,
            )
    else:
        _atom_segment_forward(
            atom_ptr + batch * atoms * channels,
            atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
            out_ptr + (batch * tokens + token) * channels,
            channels,
            channels,
            1,
            start,
            scan_count,
            1,
            has_atom_mask,
            normalize,
            denominator_offset,
            True,
            block_channels,
            block_atoms,
            permutation,
            uniform_width == 0,
            statistics_numerator_ptr=statistics_ptr + segment * channels if save_numerator else None,
            statistics_count_ptr=statistics_ptr + statistics_count_offset + segment if save_statistics else None,
        )


@triton.jit
def _atom_to_token_reduce_batched_finish(
    partial,
    partial_count,
    token_offsets,
    output,
    statistics,
    statistics_count_offset,
    tokens: tl.constexpr,
    channels: tl.constexpr,
    mapping_batch_repeat: tl.constexpr,
    partitions: tl.constexpr,
    block_parts: tl.constexpr,
    block_channels: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    save_statistics: tl.constexpr,
    save_numerator: tl.constexpr,
    use_length: tl.constexpr,
    count_words: tl.constexpr = 0,
    uniform_width: tl.constexpr = 0,
):
    segment = tl.program_id(0).to(tl.int64)
    tile = feature_tile_id()
    columns = tile * block_channels + tl.arange(0, block_channels)
    lanes = tl.arange(0, block_parts)
    keep_count: tl.constexpr = save_statistics or (normalize and not use_length)
    partial_width = channels + (1 if keep_count and not count_words else 0)
    base = segment * partial_width * partitions
    values = tl.load(
        partial + base + columns[:, None] * partitions + lanes[None, :],
        (columns < channels)[:, None] & (lanes < partitions)[None, :],
        0,
    )
    dtype: tl.constexpr = partial.dtype.element_ty
    numerator = tl.sum(values, 1)
    if keep_count:
        count = _merge_atom_partial_count(
            partial, partial_count, base, segment, lanes, channels, partitions, count_words, dtype
        )
    else:
        count = tl.full((), 0, dtype)
    if save_numerator:
        tl.store(statistics + segment * channels + columns, numerator, columns < channels)
    if save_statistics:
        tl.store(statistics + statistics_count_offset + segment, count, mask=tile == 0)
    if normalize:
        if uniform_width:
            length = tl.cast(uniform_width, tl.int64)
        else:
            token = segment % tokens
            mapping_batch = segment // tokens // mapping_batch_repeat
            index = mapping_batch * (tokens + 1) + token
            length = tl.load(token_offsets + index + 1) - tl.load(token_offsets + index)
        denominator = _atom_segment_denominator(count, length, denominator_offset, tl.float32, use_length)
        numerator = numerator / denominator
    tl.store(output + segment * channels + columns, numerator, columns < channels)


@triton.jit
def _token_grad_address(row, channels, grad_prefix: tl.constexpr, grad_row_strides: tl.constexpr):
    if len(grad_prefix):
        return row_offset(row, grad_prefix, grad_row_strides)
    else:
        return row * channels


@triton.jit
def _atom_to_token_reduce_batched_backward(
    grad_out,
    mask,
    mapping,
    token_offsets,
    statistics,
    grad_atom,
    atom_count,
    statistics_count_offset,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    channels: tl.constexpr,
    mapping_batch_repeat: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    has_atom_mask: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    grad_prefix: tl.constexpr = (),
    grad_row_strides: tl.constexpr = (),
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
):
    work: tl.constexpr = tl.float64 if has_atom_mask and mask.dtype.element_ty == tl.float64 else tl.float32
    worker = tl.program_id(0).to(tl.int64)
    feature = feature_tile_id() * block_channels + tl.arange(0, block_channels)
    channel_mask = feature < channels
    for start in range(worker * block_atoms, atom_count, tl.num_programs(0).to(tl.int64) * block_atoms):
        row = start + tl.arange(0, block_atoms)
        active = row < atom_count
        batch = row // atoms
        mapping_batch = batch // mapping_batch_repeat
        token = tl.load(mapping + mapping_batch * atoms + row % atoms, active, 0).to(tl.int64)
        token = tl.maximum(0, tl.minimum(token, tokens - 1))
        source = batch * tokens + token
        grad_base = _token_grad_address(source, channels, grad_prefix, grad_row_strides)
        gradient = tl.load(
            grad_out + grad_base[:, None] + feature[None, :] * grad_channel_stride,
            active[:, None] & channel_mask[None, :],
            0,
        )
        if grad_negative:
            gradient = negate_float_bits(gradient)
        gradient = gradient.to(work)
        if has_atom_mask:
            weight = tl.load(mask + batch // mask_batch_repeat * atoms + row % atoms, active, 0).to(work)
            if normalize:
                count = tl.load(statistics + statistics_count_offset + source, active, 0)
                denominator = _atom_segment_denominator(count, 0, denominator_offset, tl.float32, False)
                gradient = _normalized_masked_atom_gradient(gradient, weight, denominator)
            else:
                gradient *= weight[:, None]
        elif normalize:
            index = mapping_batch * (tokens + 1) + token
            length = tl.load(token_offsets + index + 1, active, 0) - tl.load(token_offsets + index, active, 0)
            denominator = _atom_segment_denominator(length.to(tl.float32), length, denominator_offset, tl.float32, True)
            gradient = gradient / denominator[:, None]
        tl.store(
            grad_atom + row[:, None] * channels + feature[None, :], gradient, active[:, None] & channel_mask[None, :]
        )


@triton.jit
def _atom_to_token_reduce_batched_mask_correction(
    numerator,
    counts,
    grad_out,
    state,
    normalization,
    channels: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    program_offsets=None,
    grad_prefix: tl.constexpr = (),
    grad_row_strides: tl.constexpr = (),
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
):
    work: tl.constexpr = counts.dtype.element_ty
    segment = _reduction_program_id(0, program_offsets)
    base = segment * channels
    grad_base = _token_grad_address(segment, channels, grad_prefix, grad_row_strides)
    count = tl.load(counts + segment)
    denominator = _atom_segment_denominator(count, 0, denominator_offset, work, False)
    correction = tl.full((), 0, work)
    for start in range(0, channels, block_channels):
        columns = start + tl.arange(0, block_channels)
        value = tl.load(numerator + base + columns, columns < channels, 0)
        gradient = tl.load(grad_out + grad_base + columns * grad_channel_stride, columns < channels, 0)
        if grad_negative:
            gradient = negate_float_bits(gradient)
        correction += tl.sum(_atom_mean_count_vjp(gradient.to(work), value, denominator), 0)
    tl.store(normalization + segment, denominator)
    tl.store(state + segment, tl.where(count > 0, correction, 0.0))


@triton.jit
def _atom_token_mask_gradient(
    atom_ptr,
    state_ptr,
    normalization_ptr,
    grad_out_ptr,
    atom_row,
    token_row,
    active_atoms,
    channels,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    accum_dtype: tl.constexpr,
    precomputed_correction: tl.constexpr,
    grad_atom_ptr=None,
    weights_ptr=None,
    weight_row=None,
    grad_base=None,
    grad_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
):
    if normalize:
        saved = tl.load(normalization_ptr + token_row, mask=active_atoms, other=0)
        if precomputed_correction:
            denominator = saved
            correction = tl.load(state_ptr + token_row, mask=active_atoms, other=0)
        else:
            active = saved > 0
            denominator = _atom_segment_denominator(saved, 0, denominator_offset, accum_dtype, False)
            denominator_correction = tl.zeros((block_atoms,), dtype=accum_dtype)
    if grad_atom_ptr is not None:
        weight = tl.load(weights_ptr + weight_row, active_atoms, 0.0).to(accum_dtype)
    atom_dot = tl.zeros((block_atoms,), dtype=accum_dtype)
    if grad_base is None:
        grad_base = token_row * channels
    for channel_start in range(0, channels, block_channels):
        channel_offsets = channel_start + tl.arange(0, block_channels)
        channel_mask = channel_offsets < channels
        grad = tl.load(
            grad_out_ptr + grad_base[:, None] + channel_offsets[None, :] * grad_stride,
            mask=active_atoms[:, None] & channel_mask[None, :],
            other=0.0,
        )
        if grad_negative:
            grad = negate_float_bits(grad)
        grad = grad.to(accum_dtype)
        if grad_atom_ptr is not None:
            if normalize:
                grad_atom = _normalized_masked_atom_gradient(grad, weight, denominator)
            else:
                grad_atom = grad * weight[:, None]
            tl.store(
                grad_atom_ptr + atom_row[:, None] * channels + channel_offsets[None, :],
                grad_atom,
                active_atoms[:, None] & channel_mask[None, :],
            )
        atom = tl.load(
            atom_ptr + atom_row[:, None] * channels + channel_offsets[None, :],
            mask=active_atoms[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(accum_dtype)
        if normalize and not precomputed_correction:
            numerator = tl.load(
                state_ptr + token_row[:, None] * channels + channel_offsets[None, :],
                mask=active_atoms[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(accum_dtype)
            terms = _atom_mean_count_vjp(grad, numerator, denominator[:, None])
            denominator_correction += tl.sum(terms, axis=1)
        signal = grad / denominator[:, None] if normalize else grad
        atom_dot += tl.sum(atom * signal, axis=1)
    if normalize:
        gradient = atom_dot + (correction if precomputed_correction else tl.where(active, denominator_correction, 0.0))
    else:
        gradient = atom_dot
    return gradient


@triton.jit
def _atom_to_token_reduce_batched_mask_backward(
    atom_ptr,
    atom_to_token_ptr,
    state_ptr,
    normalization_ptr,
    grad_out_ptr,
    grad_mask_ptr,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    channels: tl.constexpr,
    mapping_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    block_atoms: tl.constexpr,
    total_atoms,
    program_offsets=None,
    grad_prefix: tl.constexpr = (),
    grad_row_strides: tl.constexpr = (),
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
) -> None:
    pid = _reduction_program_id(0, program_offsets) * block_atoms + tl.arange(0, block_atoms).to(tl.int64)
    atom_mask = pid < total_atoms
    atom_index = pid % atoms
    batch = pid // atoms
    mapping_batch = batch // mapping_batch_repeat
    source_token = tl.load(atom_to_token_ptr + mapping_batch * atoms + atom_index, mask=atom_mask, other=0).to(tl.int64)
    token = tl.maximum(tl.minimum(source_token, tokens - 1), 0)
    row = batch * tokens + token
    grad_base = _token_grad_address(row, channels, grad_prefix, grad_row_strides)
    gradient = _atom_token_mask_gradient(
        atom_ptr,
        state_ptr,
        normalization_ptr,
        grad_out_ptr,
        pid,
        row,
        atom_mask,
        channels,
        normalize,
        denominator_offset,
        block_channels,
        block_atoms,
        tl.float64 if grad_mask_ptr.dtype.element_ty == tl.float64 else tl.float32,
        precomputed_correction=True,
        grad_base=grad_base,
        grad_stride=grad_channel_stride,
        grad_negative=grad_negative,
    )
    tl.store(grad_mask_ptr + pid, gradient.to(grad_mask_ptr.dtype.element_ty), mask=atom_mask)


@triton.jit
def _atom_to_token_reduce_sorted_vjp(
    atom_ptr,
    atom_mask_ptr,
    atom_to_token_ptr,
    permutation_ptr,
    grad_out_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    atoms,
    tokens,
    channels: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    normalize: tl.constexpr,
    denominator_offset: tl.constexpr,
    need_grad_atom: tl.constexpr,
    has_permutation: tl.constexpr,
    max_iters: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    token_offsets_ptr=None,
    token_offsets_stride: tl.constexpr = 1,
    has_token_offsets: tl.constexpr = False,
    uniform_width: tl.constexpr = 0,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    token = pid % tokens
    batch = pid // tokens
    start, end = _atom_group_bounds(
        atom_to_token_ptr,
        token_offsets_ptr,
        atoms,
        token,
        max_iters,
        token_offsets_stride,
        has_token_offsets,
        uniform_width,
    )
    _atom_segment_vjp(
        atom_ptr,
        atom_mask_ptr,
        grad_out_ptr,
        grad_atom_ptr,
        grad_mask_ptr,
        atoms,
        tokens,
        channels,
        token,
        batch,
        start,
        end - start,
        1,
        mask_batch_repeat,
        normalize,
        denominator_offset,
        need_grad_atom,
        block_channels,
        block_atoms,
        permutation_ptr,
        has_permutation,
    )


@triton.jit
def _atom_to_token_reduce_sorted_sum_vjp(
    atom_ptr,
    atom_mask_ptr,
    atom_to_token_ptr,
    inverse_permutation_ptr,
    grad_out_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    atoms,
    tokens,
    channels: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    need_grad_atom: tl.constexpr,
    has_inverse_permutation: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    atom_tiles: tl.constexpr,
    program_offsets=None,
) -> None:
    pid = _reduction_program_id(0, program_offsets)
    batch = pid // atom_tiles
    atom_tile = pid % atom_tiles
    atom_offsets = atom_tile * block_atoms + tl.arange(0, block_atoms)
    active_atoms = atom_offsets < atoms
    if has_inverse_permutation:
        positions = tl.load(inverse_permutation_ptr + atom_offsets, mask=active_atoms, other=0).to(tl.int64)
    else:
        positions = atom_offsets
    positions = tl.minimum(tl.maximum(positions, 0), atoms - 1)
    token = tl.load(atom_to_token_ptr + positions, mask=active_atoms, other=0).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), tokens - 1)
    work: tl.constexpr = tl.float64 if atom_mask_ptr.dtype.element_ty == tl.float64 else tl.float32
    weights = tl.load(
        atom_mask_ptr + (batch // mask_batch_repeat) * atoms + atom_offsets,
        mask=active_atoms,
        other=0.0,
    ).to(work)
    mask_gradient = tl.zeros((block_atoms,), work)
    for channel_start in range(0, channels, block_channels):
        channel_offsets = channel_start + tl.arange(0, block_channels)
        active = active_atoms[:, None] & (channel_offsets[None, :] < channels)
        gradient = tl.load(
            grad_out_ptr + (batch * tokens + token[:, None]) * channels + channel_offsets[None, :],
            mask=active,
            other=0.0,
        ).to(work)
        atom = tl.load(
            atom_ptr + (batch * atoms + atom_offsets[:, None]) * channels + channel_offsets[None, :],
            mask=active,
            other=0.0,
        ).to(work)
        mask_gradient += tl.sum(atom * gradient, axis=1)
        if need_grad_atom:
            tl.store(
                grad_atom_ptr + (batch * atoms + atom_offsets[:, None]) * channels + channel_offsets[None, :],
                gradient * weights[:, None],
                mask=active,
            )
    tl.store(grad_mask_ptr + batch * atoms + atom_offsets, mask_gradient, mask=active_atoms)


@triton.jit(do_not_specialize=("atoms", "mapping_stride", "first_atom"))
def _nested_token_to_atom_indices(
    mapping,
    token_offsets,
    atom_offsets,
    indices,
    atoms,
    mapping_stride,
    batch: tl.constexpr,
    steps: tl.constexpr,
    block: tl.constexpr,
    program_start=None,
):
    atom = paged_program_id(program_start) * block + tl.arange(0, block)
    active = atom < atoms
    low = tl.full((block,), 0, tl.int64)
    high = tl.full((block,), batch, tl.int64)
    # Use upper bounds so repeated offsets skip empty segments.
    for _ in tl.static_range(steps):
        middle = low + (high - low) // 2
        boundary = tl.load(atom_offsets + middle + 1, active & (middle < batch), 0)
        above = active & (middle < batch) & (atom >= boundary)
        low = tl.where(above, middle + 1, low)
        high = tl.where(above, high, middle)
    start = tl.load(token_offsets + low, active, 0)
    limit = tl.load(token_offsets + low + 1, active, 0) - start - 1
    value = tl.load(mapping + atom * mapping_stride, active, 0)
    tl.store(indices + atom, start + tl.minimum(tl.maximum(value, 0), limit), active)


@triton.jit
def _decode_graph_offset_page(values, lane, block: tl.constexpr):
    packed = tl.full((block,), 0, tl.uint64)
    for index in tl.static_range(block):
        packed = tl.where(lane == index, tl.cast(values[index], tl.uint64), packed)
    half: tl.constexpr = block // 2
    low_bits = tl.where(lane < half, tl.cast(values[block], tl.uint64), tl.cast(values[block + 1], tl.uint64))
    low_bit = (low_bits >> ((lane % half) + 1)) & 1
    return ((packed & ((1 << 63) - 2)) | low_bit).to(tl.int64)


@triton.jit(
    do_not_specialize=("token_values", "atom_values", "length", "start"),
    do_not_specialize_on_alignment=("token_values", "atom_values", "length", "start"),
)
def _graph_nested_offset_page(output, token_values, atom_values, length, start, block: tl.constexpr):
    lane = tl.arange(0, block)
    tokens = _decode_graph_offset_page(token_values, lane, block)
    atoms = _decode_graph_offset_page(atom_values, lane, block)
    offset = tl.cast(start, tl.int64) + lane
    tl.store(output + offset, tokens, offset < length)
    tl.store(output + tl.cast(length, tl.int64) + offset, atoms, offset < length)


@triton.jit
def _atom_mean_mask_fragment_from_forward(
    atom_ptr,
    atom_mask_ptr,
    grad_out_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    permutation_ptr,
    numerator_ptr,
    count_ptr,
    start,
    length,
    fragment,
    channels,
    atom_stride,
    mask_stride,
    dm_stride,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    has_permutation: tl.constexpr,
    need_grad_atom: tl.constexpr,
    grad_stride: tl.constexpr,
    grad_negative: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if grad_mask_ptr.dtype.element_ty == tl.float64 else tl.float32
    if fragment * 16 < length:
        count = tl.load(count_ptr)
        denom = _atom_segment_denominator(count, length, denominator_offset, work, False)
        correction = tl.full((), 0.0, work)
        for first_c in range(0, channels, block_channels):
            c = first_c + tl.arange(0, block_channels)
            numerator = tl.load(numerator_ptr + c, c < channels, 0.0).to(work)
            upstream = tl.load(grad_out_ptr + c * grad_stride, c < channels, 0.0)
            if grad_negative:
                upstream = negate_float_bits(upstream)
            upstream = upstream.to(work)
            correction += tl.sum(_atom_mean_count_vjp(upstream, numerator, denom), 0)
        correction = tl.where(count > 0, correction, 0.0)
        for first_a in range(fragment * 16, length, 8 * 16):
            pos = first_a + tl.arange(0, 16).to(tl.int64)
            live = pos < length
            sources = _atom_segment_sources(start, pos, length, 1, permutation_ptr, has_permutation)
            if need_grad_atom:
                weight = tl.load(atom_mask_ptr + sources * mask_stride, live, 0.0).to(work)
            atom_dot = tl.full((16,), 0.0, work)
            for first_c in range(0, channels, block_channels):
                c = first_c + tl.arange(0, block_channels)
                lanes = live[:, None] & (c[None, :] < channels)
                upstream = tl.load(grad_out_ptr + c * grad_stride, c < channels, 0.0)
                if grad_negative:
                    upstream = negate_float_bits(upstream)
                upstream = upstream.to(work)
                offsets = sources[:, None] * atom_stride + c[None, :]
                values = tl.load(atom_ptr + offsets, lanes, 0.0).to(work)
                atom_dot += tl.sum(values * (upstream / denom)[None, :], 1)
                if need_grad_atom:
                    atom_grad = _normalized_masked_atom_gradient(upstream[None, :], weight, denom)
                    tl.store(grad_atom_ptr + offsets, atom_grad, lanes)
            result = atom_dot + correction
            tl.store(grad_mask_ptr + sources * dm_stride, result, live)


@triton.jit
def _atom_to_token_mean_dense_saved_fragment_vjp(
    atom_ptr,
    atom_mask_ptr,
    grad_out_ptr,
    offsets,
    permutation_ptr,
    grad_atom_ptr,
    grad_mask_ptr,
    sample_rows,
    statistics_ptr,
    sorted_mapping_ptr,
    atoms: tl.constexpr,
    tokens: tl.constexpr,
    channels: tl.constexpr,
    mapping_batch_repeat: tl.constexpr,
    mask_batch_repeat: tl.constexpr,
    uniform_width: tl.constexpr,
    denominator_offset: tl.constexpr,
    block_channels: tl.constexpr,
    has_permutation: tl.constexpr,
    need_grad_atom: tl.constexpr,
    has_offsets: tl.constexpr,
    offset_stride: tl.constexpr,
    max_iters: tl.constexpr,
    grad_prefix: tl.constexpr = (),
    grad_row_strides: tl.constexpr = (),
    grad_channel_stride: tl.constexpr = 1,
    grad_negative: tl.constexpr = False,
):
    for job in range(
        tl.program_id(0).to(tl.int64), tl.cast(sample_rows, tl.int64) * 8, tl.num_programs(0).to(tl.int64)
    ):
        segment = job // 8
        fragment = job % 8
        batch = segment // tokens
        token = segment % tokens
        grad_base = _token_grad_address(segment, channels, grad_prefix, grad_row_strides)
        mapping = batch // mapping_batch_repeat
        if uniform_width:
            first = token * uniform_width
            length = uniform_width
            source = None
        else:
            if has_offsets:
                base = (mapping * (tokens + 1) + token) * offset_stride
                first = tl.load(offsets + base).to(tl.int64)
                end = tl.load(offsets + base + offset_stride).to(tl.int64)
            else:
                first, end = _atom_group_bounds(sorted_mapping_ptr, None, atoms, token, max_iters, 1, False, 0)
            length = end - first
            if has_permutation:
                source = permutation_ptr + mapping * atoms
            else:
                source = None
        if need_grad_atom:
            output_atom = grad_atom_ptr + batch * atoms * channels
        else:
            output_atom = None
        _atom_mean_mask_fragment_from_forward(
            atom_ptr + batch * atoms * channels,
            atom_mask_ptr + (batch // mask_batch_repeat) * atoms,
            grad_out_ptr + grad_base,
            output_atom,
            grad_mask_ptr + batch * atoms,
            source,
            statistics_ptr + segment * channels,
            statistics_ptr + tl.cast(sample_rows, tl.int64) * channels + segment,
            first,
            length,
            fragment,
            channels,
            channels,
            1,
            1,
            denominator_offset,
            block_channels,
            has_permutation,
            need_grad_atom,
            grad_channel_stride,
            grad_negative,
        )
