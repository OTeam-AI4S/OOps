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


@triton.jit
def negate_float_bits(value):
    # Match a logical negative view, including signed zero and subnormals.
    width: tl.constexpr = value.dtype.primitive_bitwidth
    integer: tl.constexpr = tl.uint16 if width == 16 else tl.uint32 if width == 32 else tl.uint64
    sign = tl.full((), 1 << (width - 1), integer)
    bits = value.to(integer, bitcast=True) ^ sign
    return bits.to(value.dtype, bitcast=True)


@triton.jit
def round_tf32(value):
    # TF32 dot lowering can truncate inputs unless they are rounded explicitly.
    bits = tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", "=r,f", [value], dtype=tl.int32, is_pure=True, pack=1)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def decode_runtime_index(low, high):
    low = (low.to(tl.int64) >> 1) & 0xFFFFFFFF
    high = (high.to(tl.int64) >> 1) & 0xFFFFFFFF
    return low | (high << 32)


@triton.jit
def paged_program_id(program_start):
    program = tl.program_id(0).to(tl.int64)
    if program_start is not None:
        program += tl.cast(program_start, tl.int64)
    return program


@triton.jit
def feature_tile_id():
    return tl.program_id(1) + tl.program_id(2).to(tl.int64) * tl.num_programs(1)


@triton.jit
def row_offset(row, shape, strides):
    offset = tl.full(row.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, 0, -1):
        offset += (row % shape[axis]) * strides[axis]
        row //= shape[axis]
    if len(shape):
        offset += row * strides[0]
    return offset


@triton.jit
def maximum_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def divide_rn(numerator, denominator):
    if numerator.dtype == tl.float32:
        return tl.div_rn(numerator, denominator)
    return numerator / denominator


@triton.jit
def atomic_add_gradient(bank, offset, value, active):
    tl.atomic_add(bank + offset, value.to(bank.dtype.element_ty), active & (value != 0.0), sem="relaxed")


@triton.jit
def segmented_scan_add(left_start, left_value, right_start, right_value):
    return left_start | right_start, tl.where(right_start, right_value, left_value + right_value)


@triton.jit
def keyed_scan_add(left_key, left_value, right_key, right_value):
    return right_key, tl.where(left_key == right_key, left_value + right_value, right_value)


@triton.jit
def has_dominant_weight(mass):
    # A unique majority weight keeps the centered mean inside the adjoint range.
    return (mass >= 1.0) & (mass < 2.0)


@triton.jit
def convex_sum(previous, previous_weight, values, weights, output_dtype: tl.constexpr = tl.float32):
    result = previous * previous_weight + tl.sum(values * weights, 0)
    overflow = tl.abs(result) == float("inf")
    if output_dtype != tl.float32:
        # A finite partial mean can exceed the storage range before FP32 overflows.
        limit: tl.constexpr = (2.0 - 2.0**-output_dtype.fp_mantissa_width) * 2.0**output_dtype.exponent_bias
        return tl.where(overflow, result, tl.clamp(result, -limit, limit, tl.PropagateNan.ALL))
    overflowed = tl.max(overflow.to(tl.int32)) != 0 if len(result.shape) else overflow
    if overflowed:
        # Rounded normalized weights can make a finite convex combination overshoot.
        bound = tl.maximum(tl.abs(previous), tl.max(tl.abs(values), 0))
        result = tl.where(overflow, tl.where(result > 0, bound, -bound), result)
    return result


@triton.jit
def add_rn(left, right):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[left, right], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def tile_loop_bound(size: tl.constexpr, block_size: tl.constexpr):
    # Include the increment after the last partial tile in the induction width.
    index_type: tl.constexpr = tl.int64 if size > (1 << 31) - block_size else tl.int32
    return tl.cast(size, index_type)


@triton.jit
def centered_variance(centered, count):
    r"""Masked lanes in centered must be zero."""
    return tl.sum(centered * centered, axis=1) / count
