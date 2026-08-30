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
def stable_better(score, identifier, column, other_score, other_identifier, other_column):
    return (score > other_score) | (
        (score == other_score)
        & ((identifier < other_identifier) | ((identifier == other_identifier) & (column < other_column)))
    )


@triton.jit
def _maximum(score, identifier, column, other_score, other_identifier, other_column):
    take = stable_better(other_score, other_identifier, other_column, score, identifier, column)
    return (
        tl.where(take, other_score, score),
        tl.where(take, other_identifier, identifier),
        tl.where(take, other_column, column),
    )


@triton.jit
def _indicator(DIMENSIONS: tl.constexpr, AXIS: tl.constexpr):
    return tl.reshape(tl.arange(0, 2), [1] * (DIMENSIONS - AXIS - 1) + [2] + [1] * AXIS)


@triton.jit
def _compare_swap(score, identifier, column, flip, AXIS: tl.constexpr, DIMENSIONS: tl.constexpr):
    bit_type: tl.constexpr = tl.int64 if score.dtype == tl.float64 else tl.int32
    bits = score.to(bit_type, bitcast=True)
    # XOR across a two-element axis exchanges keys without changing float bits.
    other_score = (bits ^ tl.xor_sum(bits, DIMENSIONS - 1 - AXIS, keep_dims=True)).to(score.dtype, bitcast=True)
    other_identifier = identifier ^ tl.xor_sum(identifier, DIMENSIONS - 1 - AXIS, keep_dims=True)
    other_column = column ^ tl.xor_sum(column, DIMENSIONS - 1 - AXIS, keep_dims=True)
    swap = stable_better(score, identifier, column, other_score, other_identifier, other_column) != (
        flip ^ _indicator(DIMENSIONS, AXIS)
    )
    return (
        tl.where(swap, other_score, score),
        tl.where(swap, other_identifier, identifier),
        tl.where(swap, other_column, column),
    )


@triton.jit
def _bitonic_merge(score, identifier, column, STAGE: tl.constexpr, ORDER: tl.constexpr, DIMENSIONS: tl.constexpr):
    flip = _indicator(DIMENSIONS, STAGE) if ORDER == 2 else ORDER
    for axis in tl.static_range(STAGE - 1, -1, -1):
        score, identifier, column = _compare_swap(score, identifier, column, flip, axis, DIMENSIONS)
    return score, identifier, column


@triton.jit
def stable_topk(score, identifier, column, LOG_BLOCK: tl.constexpr, LOG_KEEP: tl.constexpr):
    cube: tl.constexpr = [2] * LOG_BLOCK if LOG_BLOCK else [1]
    score, identifier, column = tl.reshape(score, cube), tl.reshape(identifier, cube), tl.reshape(column, cube)
    for stage in tl.static_range(1, LOG_KEEP + 1):
        score, identifier, column = _bitonic_merge(
            score, identifier, column, stage, 2 if stage < LOG_BLOCK else 1, LOG_BLOCK
        )
    for stage in tl.static_range(LOG_KEEP + 1, LOG_BLOCK + 1):
        score, identifier, column = tl.reduce((score, identifier, column), LOG_BLOCK - stage, _maximum)
        score, identifier, column = _bitonic_merge(
            score, identifier, column, LOG_KEEP, 2 if stage < LOG_BLOCK else 1, LOG_BLOCK - stage + LOG_KEEP
        )
    if LOG_KEEP == 0:
        score = tl.expand_dims(score, 0)
        identifier = tl.expand_dims(identifier, 0)
        column = tl.expand_dims(column, 0)
    return (
        tl.reshape(score, (1 << LOG_KEEP,)),
        tl.reshape(identifier, (1 << LOG_KEEP,)),
        tl.reshape(column, (1 << LOG_KEEP,)),
    )
