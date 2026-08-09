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

from .kernel import (
    _atom_segment_denominator,
    _atom_segment_reduce_for_tile,
    _atom_token_mask_gradient,
    _merge_atom_partial_count,
    _normalized_masked_atom_gradient,
    _store_atom_partial_count,
)
from .stable_radix import _global_token_key


@triton.jit
def _segment_bounds(starts, token, active=True):
    first = tl.load(starts + token, active, 0)
    last = tl.load(starts + token + 1, active, 0)
    return first, last - first


@triton.jit
def _store_segment(
    output,
    statistics,
    segment,
    columns,
    channels,
    rows,
    numerator,
    count,
    length,
    normalize: tl.constexpr,
    offset: tl.constexpr,
    use_length: tl.constexpr,
    save_statistics: tl.constexpr,
    save_numerator: tl.constexpr,
    write_count,
):
    active = columns < channels
    if save_numerator:
        tl.store(statistics + segment * channels + columns, numerator, active)
    if save_statistics and write_count:
        count_offset = rows * channels if save_numerator else 0
        tl.store(statistics + count_offset + segment, count)
    if normalize:
        divisor = _atom_segment_denominator(count, length, offset, tl.float32, use_length)
        numerator = numerator / divisor
    tl.store(output + segment * channels + columns, numerator, active)


@triton.jit
def _reduce_segment(
    atom,
    mask,
    order,
    output,
    partial,
    partial_count,
    statistics,
    segment,
    first,
    length,
    columns,
    rows,
    channels,
    tile,
    part,
    samples: tl.constexpr,
    mask_samples: tl.constexpr,
    parts: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    has_mask: tl.constexpr,
    normalize: tl.constexpr,
    offset: tl.constexpr,
    save_statistics: tl.constexpr,
    save_numerator: tl.constexpr,
    count_words: tl.constexpr,
    has_order: tl.constexpr = True,
):
    group = segment % samples
    if parts > 1:
        span = tl.cdiv(length, parts)
        position = part * span
        first += position
        size = tl.maximum(0, tl.minimum(length - position, span))
    else:
        size = length
    keep_count: tl.constexpr = save_statistics or (normalize and has_mask)
    operands = (
        atom + group * channels,
        mask + group % mask_samples,
        samples * tl.cast(channels, tl.int64),
        mask_samples,
        first,
        size,
        1,
        columns,
        columns < channels,
    )
    numerator, count = _atom_segment_reduce_for_tile(
        operands,
        order,
        keep_count and (parts == 1 or tile == 0),
        has_mask,
        block_atoms,
        block_channels,
        has_order,
        count_words,
    )
    if parts > 1:
        partial_width = channels + (1 if keep_count and not count_words else 0)
        base = segment * partial_width * parts + part
        tl.store(partial + base + columns * parts, numerator, columns < channels)
        if keep_count and tile == 0:
            _store_atom_partial_count(
                partial, partial_count, base, segment, part, channels, count, parts, count_words, True
            )
    else:
        _store_segment(
            output,
            statistics,
            segment,
            columns,
            channels,
            rows,
            numerator,
            count,
            length,
            normalize,
            offset,
            not has_mask,
            save_statistics,
            save_numerator,
            tile == 0,
        )


@triton.jit
def _atom_to_token_reduce_nested_segment_forward(
    atom,
    mask,
    order,
    starts,
    output,
    partial,
    partial_count,
    statistics,
    tasks,
    rows,
    channels,
    feature_tiles,
    samples: tl.constexpr,
    mask_samples: tl.constexpr,
    parts: tl.constexpr,
    block_rows: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    has_mask: tl.constexpr,
    normalize: tl.constexpr,
    offset: tl.constexpr,
    save_statistics: tl.constexpr,
    save_numerator: tl.constexpr,
    count_words: tl.constexpr,
    has_order: tl.constexpr = True,
):
    keep_count: tl.constexpr = save_statistics or (normalize and has_mask)
    worker = tl.program_id(0).to(tl.int64)
    for task in range(worker, tl.cast(tasks, tl.int64), tl.num_programs(0).to(tl.int64)):
        tile = task % feature_tiles
        part = task // feature_tiles % parts
        row_base = task // feature_tiles // parts * block_rows
        columns = tile * block_channels + tl.arange(0, block_channels)
        if block_rows == 1:
            first, length = _segment_bounds(starts, row_base // samples)
            _reduce_segment(
                atom,
                mask,
                order,
                output,
                partial,
                partial_count,
                statistics,
                row_base,
                first,
                length,
                columns,
                rows,
                channels,
                tile,
                part,
                samples,
                mask_samples,
                parts,
                block_atoms,
                block_channels,
                has_mask,
                normalize,
                offset,
                save_statistics,
                save_numerator,
                count_words,
                has_order,
            )
        else:
            lanes = tl.arange(0, block_rows)
            segment = row_base + lanes
            first, length = _segment_bounds(starts, segment // samples, segment < rows)
            empty = (segment < rows) & (length == 0)
            active = empty[:, None] & (columns < channels)[None, :]
            if parts > 1:
                partial_width = channels + (1 if keep_count and not count_words else 0)
                base = segment * partial_width * parts + part
                tl.store(partial + base[:, None] + columns[None, :] * parts, 0.0, active)
                if keep_count and tile == 0:
                    _store_atom_partial_count(
                        partial, partial_count, base, segment, part, channels, 0, parts, count_words, empty
                    )
            else:
                tl.store(output + segment[:, None] * channels + columns[None, :], 0.0, active)
                if save_numerator:
                    tl.store(statistics + segment[:, None] * channels + columns[None, :], 0.0, active)
                if save_statistics and tile == 0:
                    count_offset = rows * channels if save_numerator else 0
                    tl.store(statistics + count_offset + segment, 0.0, empty)
            lane = tl.min(tl.where((segment < rows) & (length > 0), lanes, block_rows), 0)
            while lane < block_rows:
                segment_id = row_base + lane
                _reduce_segment(
                    atom,
                    mask,
                    order,
                    output,
                    partial,
                    partial_count,
                    statistics,
                    segment_id,
                    tl.sum(tl.where(lanes == lane, first, 0), 0),
                    tl.sum(tl.where(lanes == lane, length, 0), 0),
                    columns,
                    rows,
                    channels,
                    tile,
                    part,
                    samples,
                    mask_samples,
                    parts,
                    block_atoms,
                    block_channels,
                    has_mask,
                    normalize,
                    offset,
                    save_statistics,
                    save_numerator,
                    count_words,
                    has_order,
                )
                lane = tl.min(tl.where((segment < rows) & (length > 0) & (lanes > lane), lanes, block_rows), 0)


@triton.jit
def _atom_to_token_reduce_nested_segment_finish(
    partial,
    partial_count,
    starts,
    output,
    statistics,
    rows,
    channels,
    feature_tiles,
    samples: tl.constexpr,
    parts: tl.constexpr,
    part_block: tl.constexpr,
    block_channels: tl.constexpr,
    normalize: tl.constexpr,
    offset: tl.constexpr,
    use_length: tl.constexpr,
    save_statistics: tl.constexpr,
    save_numerator: tl.constexpr,
    count_words: tl.constexpr,
    unsigned_count: tl.constexpr = False,
):
    keep_count: tl.constexpr = save_statistics or (normalize and not use_length)
    partial_width = channels + (1 if keep_count and not count_words else 0)
    dtype: tl.constexpr = partial.dtype.element_ty
    worker = tl.program_id(0).to(tl.int64)
    for task in range(worker, tl.cast(rows, tl.int64) * feature_tiles, tl.num_programs(0).to(tl.int64)):
        segment = task // feature_tiles
        tile = task % feature_tiles
        columns = tile * block_channels + tl.arange(0, block_channels)
        part = tl.arange(0, part_block)
        base = segment * partial_width * parts
        active = part < parts
        partials = tl.load(
            partial + base + columns[:, None] * parts + part[None, :],
            (columns < channels)[:, None] & active[None, :],
            0.0,
        )
        numerator = tl.sum(partials, 1)
        if keep_count:
            count = _merge_atom_partial_count(
                partial, partial_count, base, segment, part, channels, parts, count_words, dtype, unsigned_count
            )
        else:
            count = tl.full((), 0, dtype)
        _, length = _segment_bounds(starts, segment // samples)
        _store_segment(
            output,
            statistics,
            segment,
            columns,
            channels,
            rows,
            numerator,
            count,
            length,
            normalize,
            offset,
            use_length,
            save_statistics,
            save_numerator,
            tile == 0,
        )


@triton.jit
def _atom_to_token_reduce_nested_atom_vjp(
    grad_out,
    weights,
    mapping,
    metadata,
    starts,
    statistics,
    grad_atom,
    atoms,
    tokens,
    channels,
    feature_tiles,
    samples: tl.constexpr,
    mask_samples: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    has_mask: tl.constexpr,
    normalize: tl.constexpr,
    offset: tl.constexpr,
):
    work: tl.constexpr = tl.float64 if has_mask and weights.dtype.element_ty == tl.float64 else tl.float32
    atom_rows = tl.cast(atoms, tl.int64) * samples
    atom_tiles = tl.cdiv(atom_rows, block_atoms)
    worker = tl.program_id(0).to(tl.int64)
    for task in range(worker, atom_tiles * feature_tiles, tl.num_programs(0).to(tl.int64)):
        columns = task % feature_tiles * block_channels + tl.arange(0, block_channels)
        row = task // feature_tiles * block_atoms + tl.arange(0, block_atoms)
        live = row < atom_rows
        atom = row // samples
        sample = row % samples
        token = _global_token_key(mapping, atom, live, tokens, metadata)
        segment = token * samples + sample
        active = live[:, None] & (columns < channels)[None, :]
        grad = tl.load(grad_out + segment[:, None] * channels + columns[None, :], active, 0.0).to(work)
        if normalize:
            if has_mask:
                # Only the mask adjoint needs the numerator. Here the saved state holds counts alone.
                count = tl.load(statistics + segment, live, 0.0)
                divisor = _atom_segment_denominator(count, 0, offset, tl.float32, False)
            else:
                _, length = _segment_bounds(starts, token, live)
                divisor = _atom_segment_denominator(length.to(tl.float32), length, offset, tl.float32, True)
        if has_mask:
            weight = tl.load(weights + atom * mask_samples + sample % mask_samples, live, 0.0).to(work)
            if normalize:
                grad = _normalized_masked_atom_gradient(grad, weight, divisor)
            else:
                grad = grad * weight[:, None]
        elif normalize:
            grad = grad / divisor[:, None]
        tl.store(grad_atom + row[:, None] * channels + columns[None, :], grad, active)


@triton.jit
def _atom_to_token_reduce_nested_mask_vjp(
    atom_values,
    mapping,
    metadata,
    statistics,
    grad_out,
    grad_mask,
    atoms,
    tokens,
    channels,
    samples: tl.constexpr,
    mask_samples: tl.constexpr,
    block_atoms: tl.constexpr,
    block_channels: tl.constexpr,
    normalize: tl.constexpr,
    offset: tl.constexpr,
    grad_atom=None,
    weights=None,
):
    work: tl.constexpr = tl.float64 if grad_mask.dtype.element_ty == tl.float64 else tl.float32
    rows = tl.cast(atoms, tl.int64) * mask_samples
    if normalize:
        counts = statistics + tl.cast(tokens, tl.int64) * samples * channels
    else:
        counts = None
    worker = tl.program_id(0).to(tl.int64)
    for base in range(worker * block_atoms, rows, tl.num_programs(0).to(tl.int64) * block_atoms):
        row = base + tl.arange(0, block_atoms)
        active = row < rows
        atom = row // mask_samples
        group = row % mask_samples
        token = _global_token_key(mapping, atom, active, tokens, metadata)
        total = tl.full((block_atoms,), 0.0, work)
        for sample_offset in range(samples // mask_samples):
            sample = group + sample_offset * mask_samples
            value = _atom_token_mask_gradient(
                atom_values,
                statistics,
                counts,
                grad_out,
                atom * samples + sample,
                token * samples + sample,
                active,
                channels,
                normalize,
                offset,
                block_channels,
                block_atoms,
                work,
                False,
                grad_atom,
                weights,
                row,
            )
            total += value
        tl.store(grad_mask + row, total, active)
