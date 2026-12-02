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

from math import prod

import torch
from torch import Tensor

from oops.core import TargetDescriptor
from oops.runtime import cuda_device_caps, cuda_device_context, unsupported
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import resolve_schedule
from .schedule import SearchPlan, SearchProblem


def _run_gdt_paths(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    seeds: int,
    width: int,
    iterations: int,
) -> tuple[Tensor, Tensor]:
    device = predicted.device
    target = _require_nvidia("gdt_paths", device)
    size = paired.shape[-1]
    batch_shape = paired.shape[:-1]
    rows = prod(batch_shape)
    shape = (*batch_shape, 4, seeds)
    paths_per_row = 4 * seeds
    paths = paths_per_row * rows
    with cuda_device_context(device):
        counts = torch.empty(shape, device=device, dtype=torch.int64)
        sensitive = torch.empty(shape, device=device, dtype=torch.bool)
        if not paths or size < width:
            return counts.zero_(), sensitive.zero_()

        problem = SearchProblem(
            rows=rows,
            size=size,
            paths_per_row=paths_per_row,
            return_fit=False,
            single_mask_buffer=True,
        )
        schedule = resolve_schedule(target)
        plan = schedule.resolve(problem, target=target)

        coordinates, available, extent, _, _, _ = _prepare_points(
            predicted,
            reference,
            paired,
            0,
            rows,
            plan=plan,
        )
        weights = torch.empty((plan.path_wave, plan.words), device=device, dtype=torch.int32)
        for first_path in range(0, paths, plan.path_wave):
            launch_program_tiles(
                kernel._gdt_paths,
                min(plan.path_wave, paths - first_path),
                coordinates,
                available,
                extent,
                weights,
                counts,
                sensitive,
                size,
                seeds,
                width,
                iterations,
                first_path,
                BLOCK_POSITIONS=plan.block_positions,
                MULTI_WARP=plan.num_warps > 1,
                num_warps=plan.num_warps,
                num_stages=plan.num_stages,
            )
    return counts, sensitive


def _run_tm_search(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
) -> tuple[Tensor, Tensor]:
    return _run_tm("tm_search", predicted, reference, paired, scale, None)


def _run_tm_fit_weights(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor,
) -> tuple[Tensor, Tensor]:
    return _run_tm("tm_fit_weights", predicted, reference, paired, scale, search_cutoff)


def _require_nvidia(operator: str, device: torch.device) -> TargetDescriptor:
    if torch.version.cuda is None:
        raise unsupported(operator, "requires NVIDIA CUDA compute capability 8.0 or newer")
    target = cuda_device_caps(device)
    if "cp_async" not in target.features:
        raise unsupported(operator, "requires NVIDIA CUDA compute capability 8.0 or newer")
    return target


def _fragment_count(size: int) -> int:
    count = 1
    for divisor in (2, 4, 8, 16):
        width = size // divisor
        count += size - max(width, 4) + 1
        if width <= 4:
            return count
    return count + size - 3


def _batch_layout(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor | None = None,
    search_cutoff: Tensor | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    batch_shape = tuple(int(extent) for extent in paired.shape[:-1])
    if not batch_shape:
        zero = (0,)
        return (1,), zero, zero, zero, zero, zero
    predicted_batch_strides = tuple(int(stride) for stride in predicted.stride()[:-2])
    reference_batch_strides = tuple(int(stride) for stride in reference.stride()[:-2])
    paired_batch_strides = tuple(int(stride) for stride in paired.stride()[:-1])
    scale_batch_strides = (
        tuple(int(stride) for stride in scale.stride()) if scale is not None else (0,) * len(batch_shape)
    )
    search_cutoff_batch_strides = (
        tuple(int(stride) for stride in search_cutoff.stride())
        if search_cutoff is not None
        else (0,) * len(batch_shape)
    )
    return (
        batch_shape,
        predicted_batch_strides,
        reference_batch_strides,
        paired_batch_strides,
        scale_batch_strides,
        search_cutoff_batch_strides,
    )


def _prepare_points(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    row_start: int,
    row_count: int,
    *,
    plan: SearchPlan,
    scale: Tensor | None = None,
    search_cutoff: Tensor | None = None,
    store_ranks: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    device = predicted.device
    size = paired.shape[-1]
    (
        batch_shape,
        predicted_batch_strides,
        reference_batch_strides,
        paired_batch_strides,
        scale_batch_strides,
        search_cutoff_batch_strides,
    ) = _batch_layout(predicted, reference, paired, scale, search_cutoff)
    coordinates = torch.empty((row_count, 6, size), device=device, dtype=torch.float64)
    available = torch.empty((row_count,), device=device, dtype=torch.int64)
    metadata_rows = 1 + int(scale is not None) + int(search_cutoff is not None)
    metadata = torch.empty((metadata_rows, row_count), device=device, dtype=torch.float64)
    extent = metadata[0]
    slot = 1
    prepared_scale = None
    if scale is not None:
        prepared_scale = metadata[slot]
        slot += 1
    prepared_search_cutoff = None
    if search_cutoff is not None:
        prepared_search_cutoff = metadata[slot]
    ranks = torch.empty((row_count, size), device=device, dtype=torch.int32) if store_ranks else None

    launch_program_tiles(
        kernel._prepare_points,
        row_count,
        predicted,
        reference,
        paired,
        scale,
        search_cutoff,
        coordinates,
        available,
        extent,
        prepared_scale,
        prepared_search_cutoff,
        ranks,
        size,
        row_start,
        batch_shape,
        predicted_batch_strides,
        reference_batch_strides,
        paired_batch_strides,
        scale_batch_strides,
        search_cutoff_batch_strides,
        predicted.stride(-2),
        predicted.stride(-1),
        reference.stride(-2),
        reference.stride(-1),
        paired.stride(-1),
        NEGATE_PREDICTED=predicted.is_neg(),
        NEGATE_REFERENCE=reference.is_neg(),
        HAS_SCALE=scale is not None,
        NEGATE_SCALE=scale.is_neg() if scale is not None else False,
        HAS_SEARCH_CUTOFF=search_cutoff is not None,
        NEGATE_SEARCH_CUTOFF=search_cutoff.is_neg() if search_cutoff is not None else False,
        STORE_RANKS=store_ranks,
        BLOCK_POSITIONS=plan.prepare_block_positions,
        num_warps=plan.prepare_warps,
    )
    return coordinates, available, extent, prepared_scale, prepared_search_cutoff, ranks


def _run_tm_wave(
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor | None,
    output: Tensor,
    sensitive: Tensor,
    row_start: int,
    row_count: int,
    plan: SearchPlan,
) -> None:
    return_fit = search_cutoff is not None
    device = paired.device
    coordinates, available, extent, prepared_scale, prepared_search_cutoff, ranks = _prepare_points(
        predicted,
        reference,
        paired,
        row_start,
        row_count,
        plan=plan,
        scale=scale,
        search_cutoff=search_cutoff,
        store_ranks=return_fit,
    )
    assert prepared_scale is not None
    size = plan.problem.size
    paths = plan.problem.paths_per_row
    path_wave = plan.path_wave
    words = plan.words
    max_wave_items = row_count * path_wave

    weights = torch.empty((max_wave_items, 2 * words), device=device, dtype=torch.int32)
    score_buffer = coordinates.new_empty(max_wave_items)
    path_sensitive_buffer = paired.new_empty(max_wave_items)
    lower_bound_buffer: Tensor | None = None
    runner_up_buffer: Tensor | None = None
    masks_buffer: Tensor | None = None
    state_scalars: Tensor | None = None
    state_flags: Tensor | None = None
    state_masks: Tensor | None = None
    if return_fit:
        lower_bound_buffer = coordinates.new_empty(max_wave_items)
        runner_up_buffer = coordinates.new_empty(max_wave_items)
        masks_buffer = torch.empty((max_wave_items * words,), device=device, dtype=torch.int32)
        state_scalars = coordinates.new_empty((row_count, 5))
        state_flags = torch.empty((row_count,), device=device, dtype=torch.int8)
        state_masks = torch.empty((row_count, 2, words), device=device, dtype=torch.int32)

    for first_path in range(0, paths, path_wave):
        wave_paths = min(path_wave, paths - first_path)
        wave_items = row_count * wave_paths
        is_last = int(first_path + wave_paths >= paths)
        score = score_buffer[:wave_items]
        path_sensitive = path_sensitive_buffer[:wave_items]
        lower_bound = lower_bound_buffer[:wave_items] if lower_bound_buffer is not None else None
        runner_up = runner_up_buffer[:wave_items] if runner_up_buffer is not None else None
        masks = masks_buffer[: wave_items * words] if masks_buffer is not None else None

        launch_program_tiles(
            kernel._tm_paths,
            wave_items,
            coordinates,
            available,
            extent,
            prepared_scale,
            prepared_search_cutoff,
            weights,
            score,
            path_sensitive,
            lower_bound,
            runner_up,
            masks,
            size,
            first_path,
            wave_paths,
            BLOCK_POSITIONS=plan.block_positions,
            RETURN_FIT=return_fit,
            MULTI_WARP=plan.num_warps > 1,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
        )
        if not return_fit:
            launch_program_tiles(
                kernel._finalize_tm_search,
                row_count,
                available,
                score,
                path_sensitive,
                output,
                sensitive,
                first_path,
                wave_paths,
                is_last,
                BLOCK_ITEMS=plan.finalize_block_items,
                num_warps=plan.finalize_warps,
            )
        else:
            assert (
                lower_bound is not None
                and runner_up is not None
                and masks is not None
                and ranks is not None
                and state_scalars is not None
                and state_flags is not None
                and state_masks is not None
            )
            launch_program_tiles(
                kernel._finalize_tm_fit,
                row_count,
                available,
                ranks,
                score,
                path_sensitive,
                lower_bound,
                runner_up,
                masks,
                state_scalars,
                state_flags,
                state_masks,
                output,
                sensitive,
                size,
                first_path,
                wave_paths,
                words,
                is_last,
                BLOCK_ITEMS=plan.finalize_block_items,
                num_warps=plan.finalize_warps,
            )


def _run_tm(
    operator: str,
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    scale: Tensor,
    search_cutoff: Tensor | None,
) -> tuple[Tensor, Tensor]:
    device = predicted.device
    size = paired.shape[-1]
    target = _require_nvidia(operator, device)
    return_fit = search_cutoff is not None
    rows = scale.numel()
    with cuda_device_context(device):
        result = torch.empty(
            paired.shape if return_fit else scale.shape,
            device=device,
            dtype=paired.dtype if return_fit else scale.dtype,
        )
        sensitive = torch.empty(scale.shape, device=device, dtype=torch.bool)
        if not rows:
            return result, sensitive
        if size < 4:
            if return_fit:
                result.zero_()
            else:
                result.fill_(-1.0)
            sensitive.fill_(True)
            return result, sensitive

        paths = _fragment_count(size)
        problem = SearchProblem(
            rows=rows,
            size=size,
            paths_per_row=paths,
            return_fit=return_fit,
            single_mask_buffer=False,
        )
        schedule = resolve_schedule(target)
        plan = schedule.resolve(problem, target=target)
        output_rows = result.reshape(rows, size) if return_fit else result.reshape(rows)
        sensitive_rows = sensitive.reshape(rows)
        for row_start in range(0, rows, plan.row_wave):
            row_count = min(plan.row_wave, rows - row_start)
            row_slice = slice(row_start, row_start + row_count)
            _run_tm_wave(
                predicted,
                reference,
                paired,
                scale,
                search_cutoff,
                output_rows[row_slice],
                sensitive_rows[row_slice],
                row_start,
                row_count,
                plan,
            )
    return result, sensitive
