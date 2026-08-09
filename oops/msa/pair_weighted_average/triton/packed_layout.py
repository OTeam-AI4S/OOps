# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps
from oops.runtime.capture import copy_captured_metadata
from oops.runtime.strided_bmm import gemm_blocks

from .kernel import SEGMENT_FIELDS
from .packed_contraction import contraction_tile
from .profiles import SCHEDULES, _dense_projection_rows, _dense_row_alignment
from .schedule import WeightsPlan, WeightsProblem


@dataclass(frozen=True, slots=True)
class PackedBatch:
    samples: tuple[_Sample, ...]
    groups: int
    order: str
    pair_transposed: bool
    mask_transposed: bool
    group_range: range | None = None

    @property
    def token_major(self) -> bool:
        return self.order in ("token", "transposed")

    def rows(self, packed: Tensor) -> Tensor:
        first, last = self.samples[0], self.samples[-1]
        end = last.row + self.groups * last.depth * last.tokens
        span = packed.narrow(0, first.row, end - first.row)
        if self.group_range is None:
            # Complete samples form one physical run, irrespective of axis order.
            return span.view(1, 1, -1, packed.shape[-1])
        depth, tokens, groups, channels = first.depth, first.tokens, self.groups, packed.shape[-1]
        section = slice(self.group_range.start, self.group_range.stop)
        if self.order == "token":
            return span.view(tokens, groups, depth, channels)[:, section].permute(1, 2, 0, 3)
        if self.order == "depth":
            return span.view(depth, groups, tokens, channels)[:, section].transpose(0, 1)
        if self.order == "transposed":
            return span.view(tokens, depth, groups, channels)[:, :, section].permute(2, 1, 0, 3)
        return span.view(depth, tokens, groups, channels)[:, :, section].permute(2, 0, 1, 3)

    def row_strides(self, sample: _Sample, depth: int) -> tuple[int, int, int]:
        # Normalization compacts a sliced group in its original physical order.
        if self.group_range is not None:
            count = depth * sample.tokens
            return (1, depth, count) if self.token_major else (sample.tokens, 1, count)
        groups = self.groups
        if self.order == "token":
            return 1, groups * depth, depth
        if self.order == "depth":
            return groups * sample.tokens, 1, sample.tokens
        if self.order == "transposed":
            return groups, groups * depth, 1
        return groups * sample.tokens, groups, 1


def packed_batches(
    sizes: list[list[int]],
    groups: int,
    order: str,
    rows: int,
    cells: int,
    pair_transposed: bool,
    mask_transposed: bool,
    heads: int,
    channels: int,
    width: int,
    budget: int,
    alignment: int,
) -> Iterator[PackedBatch]:
    row = cell = msa_size = pair_size = 0
    pending: list[_Sample] = []
    for depth, tokens, _ in sizes:
        sample = _Sample(row, cell, depth, tokens)
        row += groups * depth * tokens
        cell += groups * tokens * tokens
        if not tokens or not depth:
            continue
        pitch = ceil_div(tokens, alignment) * alignment
        value_pitch = ceil_div(depth * (width // heads), alignment) * alignment
        msa_cost = groups * max(pitch * depth * max(width, channels), heads * tokens * value_pitch)
        # Each 64-bit field fits in four half elements. Bound the table as
        # well as the matrix workspace when a batch has many tiny segments.
        pair_cost = groups * max(heads * tokens * pitch, 4 * SEGMENT_FIELDS)
        if pending and max(msa_size + msa_cost, pair_size + pair_cost) > budget:
            yield PackedBatch(tuple(pending), groups, order, pair_transposed, mask_transposed)
            pending.clear()
            msa_size = pair_size = 0
        if max(msa_cost, pair_cost) > budget:
            # Slice the static prefix first. A single over-budget group is
            # tiled over depth while reusing its complete N reduction.
            group_size = max(1, budget // (max(msa_cost, pair_cost) // groups))
            for start in range(0, groups, group_size):
                section = range(start, min(start + group_size, groups))
                yield PackedBatch((sample,), groups, order, pair_transposed, mask_transposed, section)
        else:
            pending.append(sample)
            msa_size += msa_cost
            pair_size += pair_cost
    if row != rows or cell != cells:
        raise ValueError("pair_weighted_average packed dimensions disagree with element sizes")
    if pending:
        yield PackedBatch(tuple(pending), groups, order, pair_transposed, mask_transposed)


class PackedPanel:
    r"""Offsets and cumulative launch domains for one bounded projection panel.

    Each segment is one sample and static prefix coordinate. Its values
    are laid out as [head, token, sequence * degree] with aligned row pitch.
    """

    def __init__(
        self,
        batch: PackedBatch,
        logits: Tensor,
        mask: Tensor | None,
        width: int,
        sequences: int,
    ) -> None:
        target = cuda_device_caps(logits.device)
        alignment = _dense_row_alignment(target, logits.dtype)
        self.heads = heads = logits.shape[1]
        self.degree = degree = width // heads
        self.tokens = tokens = max(sample.tokens for sample in batch.samples)
        self.depth = depth = max(sample.depth for sample in batch.samples) if batch.group_range is None else sequences
        self.pair_stride = heads if batch.order == "depth" else heads * batch.groups
        self.mask_stride = 0 if mask is None else mask.stride(0)
        self.pair_transposed = batch.pair_transposed
        self.mask_transposed = batch.mask_transposed
        group_ids = range(batch.groups) if batch.group_range is None else batch.group_range
        self.weights: WeightsPlan = SCHEDULES.resolve_weights(
            WeightsProblem(len(batch.samples) * len(group_ids), tokens, heads), target=target
        )
        block_rows, _, seq_limit = _dense_projection_rows(target, logits.dtype)
        self.block_seqs = min(block_rows if batch.token_major else seq_limit, next_power_of_two(depth))
        self.average_tile = contraction_tile(tokens, depth * degree, tokens, logits.dtype, target)
        self.probability_tile = contraction_tile(tokens, tokens, depth * degree, logits.dtype, target)
        am, an, _ = gemm_blocks(tokens, depth * degree, tokens, self.average_tile)
        pm, pn, _ = gemm_blocks(tokens, tokens, depth * degree, self.probability_tile)
        probabilities = values = weights = projections = averages = grad_probabilities = 0
        records = []
        regular = aligned_tokens = aligned_features = True
        for sample in batch.samples:
            n = sample.tokens
            s = sample.depth if batch.group_range is None else sequences
            row = sample.row - batch.samples[0].row
            seq_stride, token_stride, group_stride = batch.row_strides(sample, s)
            p_pitch = ceil_div(n, alignment) * alignment
            v_pitch = ceil_div(s * degree, alignment) * alignment
            regular &= n == tokens and s == depth
            aligned_tokens &= n % 16 == p_pitch % 16 == 0
            aligned_features &= (s * degree) % 16 == v_pitch % 16 == 0
            for local, group in enumerate(group_ids):
                cell = sample.cell + group * (n * n if batch.order == "depth" else 1)
                mask_offset = _mask_offset(mask, sample.cell // batch.groups, group)
                weights += ceil_div(n * self.weights.head_blocks, self.weights.block_rows)
                projections += ceil_div(s, self.block_seqs) * ceil_div(n, block_rows // self.block_seqs)
                averages += heads * ceil_div(n, am) * ceil_div(s * degree, an)
                grad_probabilities += heads * ceil_div(n, pm) * ceil_div(n, pn)
                records.append(
                    (
                        n,
                        s,
                        row + local * group_stride,
                        seq_stride,
                        token_stride,
                        cell * heads,
                        mask_offset,
                        probabilities,
                        values,
                        p_pitch,
                        v_pitch,
                        weights,
                        projections,
                        averages,
                        grad_probabilities,
                    )
                )
                probabilities += heads * n * p_pitch
                values += heads * n * v_pitch
        self.matrix_shape = (tokens, depth * degree, p_pitch, v_pitch) if regular else None
        self.aligned_tokens, self.aligned_features = aligned_tokens, aligned_features
        self.probabilities, self.values = probabilities, values
        self.weights = replace(
            self.weights, grid=(min(weights, CUDA_MAX_GRID_X),), logical_rows=weights * self.weights.block_rows
        )
        self.projection_tiles = projections
        self.average_tiles, self.probability_tiles = averages, grad_probabilities
        capturing = torch.cuda.is_current_stream_capturing()
        table = torch.tensor(records, dtype=torch.int64, device="cpu", pin_memory=not capturing)
        self.table = (
            copy_captured_metadata(table, logits.device) if capturing else table.to(logits.device, non_blocking=True)
        )

    def softmax_layout(self) -> tuple[Tensor, int, bool, bool]:
        return self.table, self.table.shape[0], self.pair_transposed, self.mask_transposed


@dataclass(frozen=True, slots=True)
class _Sample:
    row: int
    cell: int
    depth: int
    tokens: int


def _mask_offset(mask: Tensor | None, cell: int, group: int) -> int:
    if mask is None:
        return 0
    offset = cell * mask.stride(0)
    for axis in range(mask.ndim - 1, 0, -1):
        group, index = divmod(group, mask.shape[axis])
        offset += index * mask.stride(axis)
    return offset
