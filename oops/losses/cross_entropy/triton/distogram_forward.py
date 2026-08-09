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

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core._math import _ceil_div, _next_power_of_two
from oops.core.triton import paged_program_id
from oops.runtime.cuda import launch_program_tiles

from .distogram_launch import _distogram_batch_tile, _launch_distogram_tiles
from .distogram_layout import _distogram_strides, _token_offset
from .kernel import _distogram_row_ce
from .schedule import DistogramCrossEntropyPlan, DistogramCrossEntropyProblem

_MAX_TILE_ELEMENTS = 1024
_MAX_PARTS = 4096
_PARTIAL_BYTES = 16 << 20


@triton.jit(do_not_specialize=("program_start",))
def _pair_partials(
    logits,
    labels,
    mask,
    numerator,
    mass,
    tokens,
    classes,
    rows_per_batch,
    tiles,
    batches,
    parts: tl.constexpr,
    row_block: tl.constexpr,
    class_block: tl.constexpr,
    class_tiles: tl.constexpr,
    wide: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    mask_strides: tl.constexpr,
    split_batch: tl.constexpr,
    batch_start=None,
    program_start=None,
):
    part = tl.program_id(0)
    if program_start is not None:
        part = paged_program_id(program_start)
    batch = _distogram_batch_tile(split_batch, batch_start)
    if split_batch:
        if batch >= batches:
            return
    if wide:
        part, batch = part.to(tl.int64), batch.to(tl.int64)
    boolean: tl.constexpr = mask.dtype.element_ty == tl.int1
    lanes = tl.arange(0, row_block)
    whole, remainder = tiles // parts, tiles % parts
    lower = part * whole + part * remainder // parts
    upper = (part + 1) * whole + (part + 1) * remainder // parts
    subtotal = tl.full((row_block,), 0.0, tl.float32)
    weights = tl.full((row_block,), 0, tl.int64 if boolean else tl.float32)
    for tile in range(lower, upper):
        row = tile * row_block + lanes
        valid = row < rows_per_batch
        query, key = row // tokens, row % tokens
        active = valid & (query != key)
        if boolean:
            active &= tl.load(mask + _token_offset(batch, query, tokens, mask_strides), valid, False)
            active &= tl.load(mask + _token_offset(batch, key, tokens, mask_strides), valid, False)
        ce = _distogram_row_ce(
            logits,
            labels,
            batch * rows_per_batch + row,
            batch,
            query,
            key,
            active,
            classes,
            class_block,
            class_tiles,
            logit_strides,
            label_strides,
        )
        if boolean:
            subtotal += tl.where(active, ce, 0.0)
            weights += active.to(tl.int64)
        else:
            wi = tl.load(mask + _token_offset(batch, query, tokens, mask_strides), active, 0).to(tl.float32)
            wj = tl.load(mask + _token_offset(batch, key, tokens, mask_strides), active, 0).to(tl.float32)
            pair_weight = wi * wj
            subtotal += tl.where(active, ce * pair_weight, 0.0)
            weights += tl.where(active, pair_weight, 0.0)
    tl.store(numerator + batch * parts + part, tl.sum(subtotal, 0))
    tl.store(mass + batch * parts + part, tl.sum(weights, 0))


@triton.jit
def _finish_samples(
    numerator,
    mass,
    denominator,
    samples,
    output,
    batches,
    eps,
    parts: tl.constexpr,
    mode: tl.constexpr,
    save_samples: tl.constexpr,
    block_batch: tl.constexpr,
    block_parts: tl.constexpr,
    program_start=None,
):
    boolean: tl.constexpr = mass.dtype.element_ty == tl.int64
    batch_lanes = tl.arange(0, block_batch).to(tl.int64)
    part_lanes = tl.arange(0, block_parts).to(tl.int64)
    batch_limit = tl.cast(batches, tl.int64)
    eps_f32 = tl.cast(eps, tl.float32)

    if mode == 0:
        batch = paged_program_id(program_start) * block_batch + batch_lanes
        b_live = batch < batch_limit
        total = tl.full((block_batch,), 0.0, tl.float32)
        weight = tl.full((block_batch,), 0, tl.int64 if boolean else tl.float32)
        for p_start in range(0, parts, block_parts):
            part = p_start + part_lanes
            active = b_live[:, None] & (part < parts)[None, :]
            offsets = batch[:, None] * parts + part[None, :]
            total += tl.sum(tl.load(numerator + offsets, active, 0.0), 1)
            weight += tl.sum(tl.load(mass + offsets, active, 0), 1)
        divisor = weight.to(tl.float32) + eps_f32
        value = total / divisor
        tl.store(denominator + batch, divisor, b_live)
        if save_samples:
            tl.store(samples + batch, value, b_live)
        tl.store(output + batch, value, b_live)
    else:
        batch_total = tl.full((), 0.0, tl.float32)
        for b_start in range(0, batch_limit, block_batch):
            batch = b_start + batch_lanes
            b_live = batch < batch_limit
            total = tl.full((block_batch,), 0.0, tl.float32)
            weight = tl.full((block_batch,), 0, tl.int64 if boolean else tl.float32)
            for p_start in range(0, parts, block_parts):
                part = p_start + part_lanes
                active = b_live[:, None] & (part < parts)[None, :]
                offsets = batch[:, None] * parts + part[None, :]
                total += tl.sum(tl.load(numerator + offsets, active, 0.0), 1)
                weight += tl.sum(tl.load(mass + offsets, active, 0), 1)
            divisor = weight.to(tl.float32) + eps_f32
            value = total / divisor
            tl.store(denominator + batch, divisor, b_live)
            if save_samples:
                tl.store(samples + batch, value, b_live)
            batch_total += tl.sum(tl.where(b_live, value, 0.0), 0)
        reduced = batch_total / batches if mode == 1 else batch_total
        tl.store(output, reduced)


def _run_forward(
    logits: Tensor,
    labels: Tensor,
    mask: Tensor,
    eps: float,
    mode: int,
    output_float32: bool,
    problem: DistogramCrossEntropyProblem,
    plan: DistogramCrossEntropyPlan,
) -> tuple[Tensor, Tensor, Tensor]:
    batches, tokens = problem.batch, problem.num_tokens
    device = logits.device
    boolean = mask.dtype is torch.bool
    dtype = torch.float32 if output_float32 else logits.dtype
    row_block = min(plan.block_rows, _MAX_TILE_ELEMENTS // plan.block_classes)
    tiles = _ceil_div(problem.rows_per_batch, row_block)
    mass_dtype = torch.int64 if boolean else torch.float32
    bytes_per_part = batches * (torch.float32.itemsize + mass_dtype.itemsize)
    parts = min(tiles, _MAX_PARTS, max(1, _PARTIAL_BYTES // bytes_per_part))
    numerator = torch.empty((batches, parts), dtype=torch.float32, device=device)
    mass = torch.empty((batches, parts), dtype=mass_dtype, device=device)
    denominator = torch.empty((batches,), dtype=torch.float32, device=device)
    save_samples = not boolean
    samples = torch.empty((batches,) if save_samples else (0,), dtype=torch.float32, device=device)
    output = torch.empty((batches,) if mode == 0 else (), dtype=dtype, device=device)

    _launch_distogram_tiles(
        _pair_partials,
        parts,
        batches,
        logits,
        labels,
        mask,
        numerator,
        mass,
        tokens,
        problem.num_classes,
        problem.rows_per_batch,
        tiles,
        batches,
        parts,
        row_block,
        plan.block_classes,
        _ceil_div(problem.num_classes, plan.block_classes),
        plan.wide_offsets,
        _distogram_strides(logits),
        _distogram_strides(labels),
        _distogram_strides(mask),
        num_warps=4,
        enable_fp_fusion=False,
    )

    block_parts = min(1024, _next_power_of_two(parts))
    block_batch = min(32, max(1, 1024 // block_parts), _next_power_of_two(batches))
    finish_programs = _ceil_div(batches, block_batch) if mode == 0 else 1
    finish_warps = 4 if block_batch * block_parts >= 256 else 1
    launch_program_tiles(
        _finish_samples,
        finish_programs,
        numerator,
        mass,
        denominator,
        samples if save_samples else denominator,
        output,
        batches,
        eps,
        parts,
        mode,
        save_samples,
        block_batch,
        block_parts,
        num_warps=finish_warps,
        enable_fp_fusion=False,
    )
    return output, denominator, samples
