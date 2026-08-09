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

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum

import torch

from oops.core import (
    LaunchProfile,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    select_target_profile,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import COMPENSATED_FLOAT32_DOTS, MIN_DOT_BLOCK, dot_tile_shared_bytes, halved_dot_blocks
from oops.runtime.tiles import _require_dot_block

PROFILED_HEAD_TILE = 256
_OPERAND_BUDGET_BYTES = 16384
_WIDE_FLOAT_TILE = 32


class TriangleAttentionPhase(Enum):

    FORWARD = "forward"
    INFERENCE = "inference"
    BACKWARD_QUERY = "backward_query"
    BACKWARD_KEY_VALUE = "backward_key_value"
    BACKWARD_SHARED_BIAS = "backward_shared_bias"


@dataclass(frozen=True, slots=True)
class AttentionTile:

    block_query: int
    block_key: int
    num_warps: int
    num_stages: int
    programs_per_multiprocessor: int = 1
    head_alignment: int = 1
    maxnreg: int | None = None
    key_major: bool = False
    short_live_bias: bool = False

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            programs_per_multiprocessor=self.programs_per_multiprocessor,
            head_alignment=self.head_alignment,
            maxnreg=self.maxnreg,
        )
        _require_dot_block("block_query", self.block_query)
        _require_dot_block("block_key", self.block_key)

    def fit(self, block_channel: int, element_size: int, shared_memory_bytes: int) -> AttentionTile | None:
        bound = _operand_rows(block_channel, element_size)
        for block_key in halved_dot_blocks(min(self.block_key, bound)):
            for block_query in halved_dot_blocks(min(self.block_query, bound)):
                staged = _staged_bytes(block_query, block_key, block_channel, element_size, self.num_stages)
                if staged <= shared_memory_bytes:
                    return (
                        self
                        if block_query == self.block_query and block_key == self.block_key
                        else replace(self, block_query=block_query, block_key=block_key)
                    )
        return None


TileKey = tuple[TriangleAttentionPhase, torch.dtype, int]


@dataclass(frozen=True, slots=True)
class TriangleLaunchProblem:

    phase: TriangleAttentionPhase
    dtype: torch.dtype
    head_size: int
    block_channel: int
    columns: int
    aligned: bool


@dataclass(frozen=True, slots=True)
class TriangleTileRule:

    config: AttentionTile
    key: TileKey
    kind: str = "default"
    base_block_query: int | None = None

    def can_implement(self, problem: TriangleLaunchProblem) -> bool:
        bucket = min(problem.block_channel, PROFILED_HEAD_TILE) if self.kind == "default" else problem.block_channel
        if (problem.phase, problem.dtype, bucket) != self.key:
            return False
        if self.kind != "default" and problem.head_size % self.config.head_alignment != 0:
            return False
        if self.kind == "ragged":
            return problem.columns == 0
        if self.kind == "dense":
            return problem.columns > 0
        if self.kind == "unaligned":
            return problem.columns > 0 and not problem.aligned
        if self.kind == "tail":
            if problem.columns == 0 or problem.aligned or self.base_block_query is None:
                return False
            tail_padded = _ceil_div(problem.columns, self.config.block_query) * self.config.block_query
            base_padded = _ceil_div(problem.columns, self.base_block_query) * self.base_block_query
            return tail_padded < base_padded
        return True

    def is_preferred(self, problem: TriangleLaunchProblem) -> bool:
        return self.can_implement(problem)


@dataclass(frozen=True, slots=True)
class TileTable:

    defaults: Mapping[TileKey, AttentionTile]
    dense: Mapping[TileKey, AttentionTile] = field(default_factory=dict)
    ragged: Mapping[TileKey, AttentionTile] = field(default_factory=dict)
    unaligned: Mapping[TileKey, AttentionTile] = field(default_factory=dict)
    tail: Mapping[TileKey, AttentionTile] = field(default_factory=dict)
    wide_head_maxnreg: int | None = None
    wide_half_num_warps: int | None = None
    compensated_kv_wide_warps: int = 8
    profile: LaunchProfile[TriangleLaunchProblem, AttentionTile] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for entries in (self.defaults, self.dense, self.ragged, self.unaligned, self.tail):
            for phase, _dtype, _block_channel in entries:
                if phase is TriangleAttentionPhase.INFERENCE:
                    raise ValueError(
                        "triangle attention INFERENCE launches with the FORWARD tile and takes no entry of its own"
                    )
        rules: list[TriangleTileRule] = []
        for key, tile in self.tail.items():
            base = self.unaligned.get(key) or self.dense.get(key) or self.defaults.get(key)
            if base is not None:
                rules.append(TriangleTileRule(tile, key, kind="tail", base_block_query=base.block_query))
        for key, tile in self.unaligned.items():
            rules.append(TriangleTileRule(tile, key, kind="unaligned"))
        for key, tile in self.ragged.items():
            rules.append(TriangleTileRule(tile, key, kind="ragged"))
        for key, tile in self.dense.items():
            rules.append(TriangleTileRule(tile, key, kind="dense"))
        for key, tile in self.defaults.items():
            rules.append(TriangleTileRule(tile, key, kind="default"))
        fallback = next(iter(self.defaults.values()))
        object.__setattr__(
            self,
            "profile",
            LaunchProfile[TriangleLaunchProblem, AttentionTile](default=fallback, rules=tuple(rules)),
        )

    def tile(
        self,
        phase: TriangleAttentionPhase,
        dtype: torch.dtype,
        head_size: int,
        shared_memory_bytes: int,
        *,
        columns: int,
        aligned: bool,
        precision: str = "ieee",
        need_both_kv: bool = False,
    ) -> AttentionTile | None:
        if phase is TriangleAttentionPhase.INFERENCE:
            phase = TriangleAttentionPhase.FORWARD
        block_channel = _channel_tile(head_size, dtype, shared_memory_bytes)
        problem = TriangleLaunchProblem(phase, dtype, head_size, block_channel, columns, aligned)
        tile = select_launch_config(problem, self.profile)
        if head_size > PROFILED_HEAD_TILE:
            warps = self.wide_half_num_warps if dtype.itemsize == 2 else None
            tile = replace(
                tile,
                num_warps=warps or tile.num_warps,
                num_stages=1,
                maxnreg=self.wide_head_maxnreg,
            )
        if dtype == torch.float32 and head_size > PROFILED_HEAD_TILE:
            tile = replace(
                tile,
                block_query=min(tile.block_query, _WIDE_FLOAT_TILE),
                block_key=min(tile.block_key, _WIDE_FLOAT_TILE),
                num_warps=max(tile.num_warps, 4),
            )
        if (
            phase is TriangleAttentionPhase.BACKWARD_KEY_VALUE
            and dtype == torch.float32
            and precision in COMPENSATED_FLOAT32_DOTS
            and need_both_kv
        ):
            wide_warps = self.compensated_kv_wide_warps
            tile = replace(tile, num_warps=max(tile.num_warps, wide_warps if block_channel >= 256 else 4))
        return tile.fit(block_channel, dtype.itemsize, shared_memory_bytes)


def _select_tile_table(
    generic: TileTable,
    targets: tuple[TargetProfile[TileTable], ...],
    target: TargetDescriptor | None,
) -> TileTable:
    return select_target_profile(generic, target=target, profiles=targets)


def _full_width(channels: int) -> int:
    return max(16, _next_power_of_two(channels))


def _channel_tile(channels: int, dtype: torch.dtype, shared_memory_bytes: int) -> int:
    if dtype == torch.float32 and channels > PROFILED_HEAD_TILE:
        return _WIDE_FLOAT_TILE
    block_channel = _full_width(channels)
    while (
        block_channel > MIN_DOT_BLOCK
        and 2 * _staged_bytes(MIN_DOT_BLOCK, MIN_DOT_BLOCK, block_channel, torch.float32.itemsize, 1)
        > shared_memory_bytes
    ):
        block_channel //= 2
    return block_channel


def _operand_rows(block_channel: int, element_size: int) -> int:
    bound = max(MIN_DOT_BLOCK, _OPERAND_BUDGET_BYTES // (block_channel * element_size))
    return 1 << (bound.bit_length() - 1)


def _staged_bytes(
    block_query: int,
    block_key: int,
    block_channel: int,
    element_size: int,
    num_stages: int,
) -> int:
    scores = dot_tile_shared_bytes(block_query, block_channel, block_key, element_size, 1, buffers=num_stages)
    values = dot_tile_shared_bytes(block_query, block_key, block_channel, element_size, 1, buffers=num_stages)
    return max(scores, values)
