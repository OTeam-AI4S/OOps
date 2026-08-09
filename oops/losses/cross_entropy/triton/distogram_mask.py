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

from .distogram_launch import _distogram_batch_tile, _launch_distogram_tiles
from .distogram_layout import _distogram_strides, _token_offset
from .kernel import _distogram_batch_scale, _distogram_row_ce
from .schedule import DISTOGRAM_CLASS_BLOCK, DistogramCrossEntropyProblem


@triton.jit(do_not_specialize=("program_start",))
def _distogram_mask_backward(
    logits_ptr,
    labels_ptr,
    weights_ptr,
    samples_ptr,
    upstream_ptr,
    denominator_ptr,
    grad_mask_ptr,
    tokens,
    classes,
    batches,
    wide_offsets: tl.constexpr,
    split_batch: tl.constexpr,
    reduction_mode: tl.constexpr,
    partner_block: tl.constexpr,
    class_block: tl.constexpr,
    class_tiles: tl.constexpr,
    logit_strides: tl.constexpr,
    label_strides: tl.constexpr,
    mask_strides: tl.constexpr,
    batch_start=None,
    program_start=None,
) -> None:
    token_i = tl.program_id(0)
    if program_start is not None:
        token_i = paged_program_id(program_start)
    if token_i >= tokens:
        return
    batch = _distogram_batch_tile(split_batch, batch_start)
    if split_batch:
        if batch >= batches:
            return
    lanes = tl.arange(0, partner_block)
    if wide_offsets:
        token_i = token_i.to(tl.int64)
        batch = batch.to(tl.int64)
        lanes = lanes.to(tl.int64)
    sample_loss = tl.load(samples_ptr + batch).to(tl.float32)
    batch_scale = _distogram_batch_scale(upstream_ptr, denominator_ptr, batch, batches, reduction_mode)
    i_vec = tl.full((partner_block,), 0, lanes.dtype) + token_i
    total = tl.full((partner_block,), 0.0, tl.float32)
    for start in range(0, tokens, partner_block):
        partner = start + lanes
        active = (partner < tokens) & (partner != token_i)
        out_row = (batch * tokens + token_i) * tokens + partner
        in_row = (batch * tokens + partner) * tokens + token_i
        ce_out = _distogram_row_ce(
            logits_ptr,
            labels_ptr,
            out_row,
            batch,
            i_vec,
            partner,
            active,
            classes,
            class_block,
            class_tiles,
            logit_strides,
            label_strides,
        )
        ce_in = _distogram_row_ce(
            logits_ptr,
            labels_ptr,
            in_row,
            batch,
            partner,
            i_vec,
            active,
            classes,
            class_block,
            class_tiles,
            logit_strides,
            label_strides,
        )
        weight_offset = _token_offset(batch, partner, tokens, mask_strides)
        partner_weight = tl.load(weights_ptr + weight_offset, active, 0.0).to(tl.float32)
        contribution = (((ce_out - sample_loss) + (ce_in - sample_loss)) * batch_scale) * partner_weight
        total += tl.where(active, contribution, 0.0)
    tl.store(grad_mask_ptr + batch * tokens + token_i, tl.sum(total, 0))


def _run_mask_backward(
    logits: Tensor,
    labels: Tensor,
    weights: Tensor,
    samples: Tensor,
    upstream: Tensor,
    denominator: Tensor,
    reduction_mode: int,
    problem: DistogramCrossEntropyProblem,
) -> Tensor:
    batches, tokens, _, classes = logits.shape
    samples = samples.resolve_neg().contiguous()
    grad_mask = torch.empty(weights.shape, dtype=weights.dtype, device=logits.device)
    class_block = min(DISTOGRAM_CLASS_BLOCK, _next_power_of_two(classes))
    class_tiles = _ceil_div(classes, class_block)
    partner_block = min(32, max(1, 1024 // class_block))
    wide_offsets = problem.batch * problem.rows_per_batch * problem.num_classes > (1 << 31) - 1
    num_warps = 4 if partner_block * class_block >= 256 else 2
    _launch_distogram_tiles(
        _distogram_mask_backward,
        tokens,
        batches,
        logits,
        labels,
        weights,
        samples,
        upstream,
        denominator,
        grad_mask,
        tokens,
        classes,
        batches,
        wide_offsets,
        reduction_mode=reduction_mode,
        partner_block=partner_block,
        class_block=class_block,
        class_tiles=class_tiles,
        logit_strides=_distogram_strides(logits),
        label_strides=_distogram_strides(labels),
        mask_strides=_distogram_strides(weights),
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return grad_mask
