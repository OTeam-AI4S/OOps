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

from dataclasses import dataclass, replace

import torch

from oops.core import (
    LaunchProfile,
    TargetDescriptor,
    TargetProfile,
    select_launch_config,
    select_target_profile,
    validate_positive_parameters,
)
from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_YZ
from oops.runtime.tiles import _require_dot_block

ROW_EXPERT_BLOCK = 64
_DEFAULT_WEIGHT_FINISH_ELEMENTS = 1024


@dataclass(frozen=True, slots=True)
class GroupedMMProblem:
    rows: int
    groups: int
    inputs: int
    outputs: int
    dtype: torch.dtype
    unit_or_broadcast_channels: bool = True


@dataclass(frozen=True, slots=True)
class GroupedMMConfig:
    block_rows: int
    block_outputs: int
    block_inputs: int
    weight_block_outputs: int
    weight_block_inputs: int
    reduction_rows: int
    max_splits: int
    split_rows: int
    target_weight_elements: int
    workspace_bytes: int
    num_warps: int
    num_stages: int
    project_num_stages: int = 2
    weight_num_warps: int = 4
    weight_experts_per_wave: int = 1024
    weight_direct_finish_elements: int | None = _DEFAULT_WEIGHT_FINISH_ELEMENTS

    def __post_init__(self) -> None:
        validate_positive_parameters(**{name: getattr(self, name) for name in self.__dataclass_fields__})
        for name in (
            "block_rows",
            "block_outputs",
            "block_inputs",
            "weight_block_outputs",
            "weight_block_inputs",
            "reduction_rows",
        ):
            _require_dot_block(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class GroupedMMRule:
    config: GroupedMMConfig
    min_rows_per_group: int
    min_input_tiles: int = 1
    dtypes: tuple[torch.dtype, ...] | None = None
    input_alignment: int = 1
    require_unit_or_broadcast_channels: bool = False

    def can_implement(self, problem: GroupedMMProblem) -> bool:
        return (
            (self.dtypes is None or problem.dtype in self.dtypes)
            and (not self.require_unit_or_broadcast_channels or problem.unit_or_broadcast_channels)
            and problem.inputs % self.input_alignment == 0
            and problem.outputs >= self.config.block_outputs
            and problem.outputs % self.config.block_outputs == 0
            and problem.inputs >= self.config.block_inputs * self.min_input_tiles
        )

    def is_preferred(self, problem: GroupedMMProblem) -> bool:
        return self.can_implement(problem) and problem.rows >= problem.groups * self.min_rows_per_group


@dataclass(frozen=True, slots=True)
class GroupedMMProjectionPlan:
    config: GroupedMMConfig
    tile_count: int


@dataclass(frozen=True, slots=True)
class GroupedMMWeightPlan:
    config: GroupedMMConfig
    experts_per_wave: int
    weight_tiles_per_group: int
    split_cap: int
    target_splits: int
    partial_rows_bound: int
    scratch_rows_bound: int
    finish_groups_bound: int
    batch_tiles: int
    store_single_split: bool
    finish_block_elements: int


@dataclass(frozen=True, slots=True)
class GroupedMMSchedule:
    generic: LaunchProfile[GroupedMMProblem, GroupedMMConfig]
    targets: tuple[TargetProfile[LaunchProfile[GroupedMMProblem, GroupedMMConfig]], ...] = ()

    def projection(self, problem: GroupedMMProblem, target: TargetDescriptor | None) -> GroupedMMProjectionPlan:
        config = self._config(problem, target)
        tile_count = (
            (problem.rows // config.block_rows + problem.groups) * _ceil_div(problem.outputs, config.block_outputs)
            if problem.rows
            else 0
        )
        return GroupedMMProjectionPlan(config, tile_count)

    def weight_gradient(
        self,
        problem: GroupedMMProblem,
        target: TargetDescriptor | None = None,
        *,
        weight_tma: bool = False,
        store_single_split: bool = True,
    ) -> GroupedMMWeightPlan:
        config = self._config(problem, target)
        store_single_split = store_single_split or config.weight_direct_finish_elements is not None
        multiprocessors = target.resources.multiprocessor_count if target is not None else None
        active_groups = max(1, min(problem.rows, problem.groups, config.weight_experts_per_wave))
        if (
            weight_tma
            and config.weight_block_outputs >= 64
            and multiprocessors is not None
            and problem.inputs % 128 == problem.outputs % 128 == 0
        ):
            tile_elements = 128 * 128
            wide_tiles = _ceil_div(problem.outputs, 128) * _ceil_div(problem.inputs, 128)
            split_cap = config.workspace_bytes // (active_groups * tile_elements * 4)
            splits = min(
                split_cap,
                config.max_splits,
                _ceil_div(config.target_weight_elements, wide_tiles * tile_elements),
                _ceil_div(problem.rows, config.split_rows),
            )
            # Widen the TMA output tile only when even a single long expert can fill a wave.
            if wide_tiles * splits >= multiprocessors:
                config = replace(config, weight_block_outputs=128, weight_block_inputs=128)
        tiles = _ceil_div(problem.outputs, config.weight_block_outputs) * _ceil_div(
            problem.inputs, config.weight_block_inputs
        )
        tile_elements = config.weight_block_outputs * config.weight_block_inputs
        tile_bytes = tile_elements * 4
        target_splits = _ceil_div(config.target_weight_elements, tiles * tile_elements)
        experts_per_wave = min(
            problem.groups,
            config.weight_experts_per_wave,
            config.workspace_bytes // tile_bytes,
            CUDA_MAX_GRID_YZ - target_splits + 1,
        )
        if experts_per_wave <= 0:
            raise ValueError("grouped_mm cannot fit one weight-gradient tile within its launch limits")
        active_groups = max(1, min(problem.rows, experts_per_wave))
        split_cap = min(config.max_splits, config.workspace_bytes // (active_groups * tile_bytes))
        split_rows = max(config.split_rows, _ceil_div(problem.rows, target_splits))
        if (
            weight_tma
            and multiprocessors is not None
            and config.weight_block_inputs > config.weight_block_outputs >= 64
        ):
            transposed_tiles = _ceil_div(problem.outputs, config.weight_block_inputs) * _ceil_div(
                problem.inputs, config.weight_block_outputs
            )
            # Swap equal-area tiles only to remove padding and keep one useful
            # wave for a single long expert. Keep the original split schedule.
            single_expert_splits = min(split_cap, _ceil_div(problem.rows, split_rows))
            if transposed_tiles < tiles and transposed_tiles * single_expert_splits >= multiprocessors:
                config = replace(
                    config,
                    weight_block_outputs=config.weight_block_inputs,
                    weight_block_inputs=config.weight_block_outputs,
                )
                tiles = transposed_tiles
        # Each segment rounds up independently; empty groups contribute no work.
        partial_rows = (
            min(
                problem.rows,
                experts_per_wave * split_cap,
                _ceil_div(problem.rows, split_rows) + experts_per_wave - 1,
            )
            if problem.rows
            else 0
        )
        # With direct single-split writes, a q-split expert using scratch needs at least
        # (q - 1) * split_rows + 1 input rows, with the highest scratch/row ratio at q == 2.
        if problem.rows:
            scratch_rows = (
                max(1, min(partial_rows, 2 * problem.rows // (split_rows + 1))) if store_single_split else partial_rows
            )
            finish_groups = (
                max(1, min(experts_per_wave, problem.rows // (split_rows + 1)))
                if store_single_split
                else experts_per_wave
            )
        else:
            scratch_rows = 0
            finish_groups = 0
        bytes_per_tile = max(1, scratch_rows) * tile_bytes
        batch_tiles = min(tiles, config.workspace_bytes // bytes_per_tile, CUDA_MAX_GRID_YZ)
        finish_block_elements = (
            min(tile_elements, config.weight_direct_finish_elements or _DEFAULT_WEIGHT_FINISH_ELEMENTS)
            if store_single_split
            else tile_elements
        )
        if partial_rows > CUDA_MAX_GRID_YZ or batch_tiles == 0:
            raise ValueError("grouped_mm has no launchable plan within its workspace/grid limits")
        return GroupedMMWeightPlan(
            config,
            experts_per_wave,
            tiles,
            split_cap,
            target_splits,
            partial_rows,
            scratch_rows,
            finish_groups,
            batch_tiles,
            store_single_split,
            finish_block_elements,
        )

    def _config(self, problem: GroupedMMProblem, target: TargetDescriptor | None) -> GroupedMMConfig:
        profile = select_target_profile(self.generic, target=target, profiles=self.targets)
        return select_launch_config(problem, profile)
