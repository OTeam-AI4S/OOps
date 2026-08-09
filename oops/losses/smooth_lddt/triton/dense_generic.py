# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from oops.core import TargetDescriptor
from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import (
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    cuda_device_context,
    is_compiling,
    require_shape_match,
    tensors_share_device,
)
from oops.runtime.cuda import CUDA_MAX_GRID_X, MAX_FEATURE_TILES, feature_grid, launch_program_tiles

from . import kernel
from .profiles import _dense_target_changes_plan, _resolve_dense_plan
from .schedule import (
    SmoothLddtDensePlan,
    SmoothLddtDenseProblem,
    _dense_finalize_num_warps,
    _shared_sample_block,
)

_DENSE_FINAL_ELEMENTS = 4096
# A power-of-two stride concentrates nearby tiles in a few groups on common square grids.
_DENSE_MAX_GROUPS = 1000
_DENSE_GROUP_BYTES = 256 * 1024
_SUPPORTED_FLOAT_DTYPES = STANDARD_FLOAT_DTYPES
_SUPPORTED_INDICATOR_DTYPES = (torch.bool, *_SUPPORTED_FLOAT_DTYPES)


def _make_dense_problem(
    batch: int,
    atoms: int,
    dtype: torch.dtype | None,
    target: TargetDescriptor | None = None,
) -> SmoothLddtDenseProblem:
    if target is None:
        return SmoothLddtDenseProblem(batch, atoms, dtype)
    res = target.resources
    return SmoothLddtDenseProblem(
        batch=batch,
        atoms=atoms,
        dtype=dtype,
        multiprocessor_count=res.multiprocessor_count or 1,
        max_threads_per_multiprocessor=res.max_threads_per_multiprocessor or 2048,
        warp_size=res.warp_size or 32,
    )


def supports_smooth_lddt_loss_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    multiplicity: int,
) -> bool:
    layout_supported = (
        predicted_coordinates.is_cuda
        and true_coordinates.is_cuda
        and is_nucleotide.is_cuda
        and coordinates_mask.is_cuda
        and tensors_share_device(predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask)
        and predicted_coordinates.dtype in _SUPPORTED_FLOAT_DTYPES
        and true_coordinates.dtype in _SUPPORTED_FLOAT_DTYPES
        and is_nucleotide.dtype in _SUPPORTED_INDICATOR_DTYPES
        and coordinates_mask.dtype in _SUPPORTED_INDICATOR_DTYPES
        and predicted_coordinates.dim() == 3
        and true_coordinates.dim() == 3
        and is_nucleotide.dim() == 2
        and coordinates_mask.dim() == 2
        and all(
            operand.layout == torch.strided
            for operand in (predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask)
        )
    )
    if not layout_supported:
        return False
    batch, atoms, channels = predicted_coordinates.shape
    truth_shape = (batch if multiplicity == 1 else true_coordinates.shape[0], atoms, 3)
    nucleotide_shape = (batch if multiplicity == 1 else is_nucleotide.shape[0], atoms)
    mask_shape = (batch if multiplicity == 1 else coordinates_mask.shape[0], atoms)
    if is_compiling() or any(
        isinstance(size, torch.SymInt)
        for operand in (predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask)
        for size in operand.shape
    ):
        require_shape_match(predicted_coordinates.shape[-1:], (3,), "coordinates must have a final width of 3")
        require_shape_match(
            true_coordinates.shape, truth_shape, "true_coordinates shape is incompatible with predictions"
        )
        require_shape_match(
            is_nucleotide.shape, nucleotide_shape, "is_nucleotide shape is incompatible with the coordinates"
        )
        require_shape_match(
            coordinates_mask.shape, mask_shape, "coordinates_mask shape is incompatible with the coordinates"
        )
        return True
    return (
        channels == 3
        and true_coordinates.shape == truth_shape
        and is_nucleotide.shape == nucleotide_shape
        and coordinates_mask.shape == mask_shape
    )


def _dense_operand_layout(predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity):
    batch = predicted_coordinates.shape[0]
    operands = predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask
    layouts = tuple(operand.stride() for operand in operands)
    repeats = tuple(1 if operand.shape[0] == batch else multiplicity for operand in operands[1:])
    negative = tuple(operand.is_neg() for operand in (predicted_coordinates, true_coordinates, coordinates_mask))
    return layouts, repeats, negative


def _build_reference_aabbs(
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    layouts: tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[bool, ...]],
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    block_aabb: int,
    num_warps: int = 2,
    *,
    packed_offsets: Tensor | None = None,
) -> tuple[Tensor, int]:
    if packed_offsets is None:
        true_batches, atoms = true_coordinates.shape[:2]
        num_aabb_tiles = ceil_div(atoms, block_aabb)
    else:
        atoms, true_batches = true_coordinates.shape[:2]
        # The box range for each packed structure starts at floor(start / B)
        # plus the structure index. One extra slot covers any partial tile.
        num_aabb_tiles = atoms // block_aabb + packed_offsets.numel() - 1
    aabbs = torch.empty((true_batches * num_aabb_tiles, 8), device=true_coordinates.device, dtype=torch.float32)
    strides, repeats, negative = layouts
    shared_nucleotide = repeats[1] == repeats[0]
    filter_bool_mask = coordinates_mask.dtype is torch.bool and repeats[2] == repeats[0]
    total_boxes = true_batches * num_aabb_tiles
    launch_program_tiles(
        kernel._build_smooth_lddt_reference_aabbs,
        total_boxes,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        aabbs,
        atoms,
        true_batches,
        num_aabb_tiles,
        strides[1],
        strides[2],
        strides[3],
        negative[1],
        negative[2],
        float(nucleic_acid_cutoff),
        float(other_cutoff),
        shared_nucleotide,
        filter_bool_mask,
        block_aabb,
        packed_offsets=packed_offsets,
        structures=packed_offsets.numel() - 1 if packed_offsets is not None else 0,
        num_warps=num_warps,
    )
    return aabbs, num_aabb_tiles


def _launch_atom_rows(entry, grid: tuple[int, int, int], batches: int, *operands, num_warps: int, **kwargs) -> None:
    row_tiles, batch_y, batch_z = grid
    for start in range(0, batches, MAX_FEATURE_TILES):
        _, page_y, page_z = (
            (row_tiles, batch_y, batch_z)
            if start == 0
            else feature_grid(row_tiles, min(batches - start, MAX_FEATURE_TILES))
        )
        launch_program_tiles(
            entry,
            row_tiles,
            *operands,
            grid_tail=(page_y, page_z),
            feature_start=start or None,
            num_warps=num_warps,
            **kwargs,
        )


def _sample_block(repeats: tuple[int, ...]) -> int:
    return _shared_sample_block(repeats[0]) if repeats[0] == repeats[1] == repeats[2] else 1


def _accumulate_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    plan: SmoothLddtDensePlan,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    *,
    packed_offsets: Tensor | None = None,
    packed_samples: int = 0,
    packed_layout: tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[bool, ...]] | None = None,
    return_pair_counts: bool = False,
) -> tuple[Tensor, Tensor, int, Tensor]:
    batch, atoms = int(plan.problem.batch), int(plan.problem.atoms)
    cfg = plan.config
    tile_columns = ceil_div(atoms, cfg.tile_atoms)
    tiles = tile_columns * (tile_columns + 1) // 2
    groups = min(tiles, _DENSE_MAX_GROUPS, max(1, _DENSE_GROUP_BYTES // (8 * batch)))
    accum = torch.empty((batch, 2), device=predicted_coordinates.device, dtype=torch.float32)
    partials = torch.empty((batch, groups, 2), device=predicted_coordinates.device, dtype=torch.float32)
    wide_tiles = tiles > INT32_MAX - groups
    entry = kernel._smooth_lddt_loss_accumulate_groups
    layouts = (
        _dense_operand_layout(predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity)
        if packed_layout is None
        else packed_layout
    )
    sample_block = _sample_block(layouts[1]) if not wide_tiles else 1
    launch_options: dict[str, object] = (
        {"packed_offsets": packed_offsets, "samples": packed_samples} if packed_offsets is not None else {}
    )
    aabbs, num_aabb_tiles = _build_reference_aabbs(
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        layouts,
        nucleic_acid_cutoff,
        other_cutoff,
        cfg.tile_atoms,
        num_warps=cfg.aabb_num_warps,
        packed_offsets=packed_offsets,
    )
    launch_options.update({"aabb_ptr": aabbs, "num_aabb_tiles": num_aabb_tiles})
    if sample_block > 1:
        launch_options["sample_block"] = sample_block
    group_counts = torch.empty(
        (batch, groups) if return_pair_counts else (0,),
        device=predicted_coordinates.device,
        dtype=torch.int64,
    )
    if return_pair_counts:
        launch_options["count_groups_ptr"] = group_counts
    operands: tuple[object, ...] = (
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        partials,
        atoms,
        batch,
        tile_columns,
        None if wide_tiles else tiles,
        groups,
        *layouts,
        nucleic_acid_cutoff,
        other_cutoff,
        cfg.tile_atoms,
    )
    batch_tiles = ceil_div(batch, sample_block)
    if batch_tiles <= MAX_FEATURE_TILES:
        entry[feature_grid(groups, batch_tiles)](*operands, num_warps=cfg.accumulate_num_warps, **launch_options)
    else:
        first_page = feature_grid(groups, MAX_FEATURE_TILES)
        _launch_atom_rows(
            entry, first_page, batch_tiles, *operands, num_warps=cfg.accumulate_num_warps, **launch_options
        )
    return accum, partials, groups, group_counts


def _run_smooth_lddt_loss_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    target: TargetDescriptor,
    accumulate: Callable[..., tuple[Tensor, Tensor, int, Tensor]],
    *,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    batch = predicted_coordinates.shape[0]
    device = predicted_coordinates.device
    loss_shape = (batch,) if per_sample else ()
    if predicted_coordinates.numel() == 0:
        return (
            torch.ones(loss_shape, device=device, dtype=torch.float32),
            (
                torch.zeros((batch, 2), device=device, dtype=torch.float32)
                if return_pair_weights
                else torch.empty((0, 2), device=device, dtype=torch.float32)
            ),
            (
                torch.zeros((batch,), device=device, dtype=torch.int64)
                if return_pair_counts
                else torch.empty((0,), device=device, dtype=torch.int64)
            ),
        )
    with cuda_device_context(device):
        problem = _make_dense_problem(
            predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype, target
        )
        plan = _resolve_dense_plan(problem, target=target, forward=True)
        accum, groups_buffer, groups, group_counts = accumulate(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            plan,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
            return_pair_counts=return_pair_counts,
        )
        out, counts = _finalize_loss(
            accum,
            groups_buffer,
            groups,
            loss_shape,
            plan,
            group_counts=group_counts,
            return_pair_counts=return_pair_counts,
        )
        return out, accum, counts


def _finalize_loss(
    accum: Tensor,
    groups_buffer: Tensor,
    groups: int,
    loss_shape: tuple[int, ...],
    plan: SmoothLddtDensePlan,
    *,
    group_counts: Tensor | None = None,
    return_pair_counts: bool = False,
) -> tuple[Tensor, Tensor]:
    batch, device = int(plan.problem.batch), accum.device
    per_sample = bool(loss_shape)
    out = torch.empty(loss_shape, device=device, dtype=torch.float32)
    counts = torch.empty((batch,) if return_pair_counts else (0,), device=device, dtype=torch.int64)
    block_groups = next_power_of_two(groups)
    block_items = min(
        plan.config.finalize_block_items,
        next_power_of_two(batch),
        max(1, _DENSE_FINAL_ELEMENTS // block_groups),
    )
    programs = ceil_div(batch, block_items) if per_sample else 1
    num_warps = 4 if groups > 1 else _dense_finalize_num_warps(block_items)
    count_source = counts if group_counts is None or not return_pair_counts else group_counts
    launch_program_tiles(
        kernel._smooth_lddt_loss_finalize,
        programs,
        accum,
        groups_buffer,
        count_source,
        counts,
        out,
        batch,
        groups,
        block_items,
        block_groups,
        per_sample,
        return_pair_counts,
        num_warps=num_warps,
    )
    return out, counts


def _run_smooth_lddt_loss_dense_backward(
    upstream: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    accum: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    need_grad_predicted: bool,
    need_grad_true: bool,
    need_grad_coordinates_mask: bool,
    plan: SmoothLddtDensePlan | None = None,
    *,
    multiplicity: int,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not need_grad_predicted and not need_grad_true and not need_grad_coordinates_mask:
        return None, None, None
    if predicted_coordinates.numel() == 0:
        return (
            (
                torch.zeros(
                    predicted_coordinates.shape, device=predicted_coordinates.device, dtype=predicted_coordinates.dtype
                )
                if need_grad_predicted
                else None
            ),
            (
                torch.zeros(true_coordinates.shape, device=true_coordinates.device, dtype=true_coordinates.dtype)
                if need_grad_true
                else None
            ),
            (
                torch.zeros(coordinates_mask.shape, device=coordinates_mask.device, dtype=coordinates_mask.dtype)
                if need_grad_coordinates_mask
                else None
            ),
        )
    with cuda_device_context(predicted_coordinates.device):
        accum = accum.resolve_neg().contiguous()
        if plan is None:
            target = cuda_device_caps(predicted_coordinates.device)
            problem = _make_dense_problem(
                predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype, target
            )
            plan = _resolve_dense_plan(problem, target=target)
        batch = int(plan.problem.batch)
        atoms = int(plan.problem.atoms)
        shared_true = true_coordinates.shape[0] != batch
        shared_mask = coordinates_mask.shape[0] != batch
        group_samples = multiplicity if (shared_true or shared_mask) else 1
        structures = batch // group_samples
        grad_predicted = (
            torch.empty_like(predicted_coordinates, memory_format=torch.contiguous_format)
            if need_grad_predicted
            else None
        )
        grad_true = (
            torch.empty(true_coordinates.shape, device=true_coordinates.device, dtype=true_coordinates.dtype)
            if need_grad_true
            else None
        )
        grad_coordinates_mask = (
            torch.empty(coordinates_mask.shape, device=coordinates_mask.device, dtype=coordinates_mask.dtype)
            if need_grad_coordinates_mask
            else None
        )
        layouts = _dense_operand_layout(
            predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity
        )
        aabbs, num_aabb_tiles = _build_reference_aabbs(
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            layouts,
            nucleic_acid_cutoff,
            other_cutoff,
            plan.config.row_block_atoms,
            num_warps=plan.config.aabb_num_warps,
        )
        entry = kernel._smooth_lddt_loss_backward
        operands = (
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            accum,
            upstream,
            predicted_coordinates if grad_predicted is None else grad_predicted,
            true_coordinates if grad_true is None else grad_true,
            coordinates_mask if grad_coordinates_mask is None else grad_coordinates_mask,
            atoms,
            batch,
            structures,
            group_samples,
            upstream.stride(0) if upstream.ndim == 1 else None,
            upstream.is_neg(),
            *layouts,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            need_grad_predicted,
            need_grad_true,
            need_grad_coordinates_mask,
            shared_true,
            shared_mask,
            plan.config.row_block_atoms,
        )
        num_warps = plan.config.num_warps
        wide_atoms = atoms > INT32_MAX - plan.config.row_block_atoms
        bwd_options: dict[str, object] = {
            "aabb_ptr": aabbs,
            "num_aabb_tiles": num_aabb_tiles,
            "sample_block": _sample_block(layouts[1]),
        }
        bwd_grid = feature_grid(atoms, min(structures, MAX_FEATURE_TILES))
        if atoms <= CUDA_MAX_GRID_X and structures <= MAX_FEATURE_TILES and not wide_atoms:
            entry[bwd_grid](*operands, num_warps=num_warps, **bwd_options)
        else:
            _launch_atom_rows(entry, bwd_grid, structures, *operands, wide_atoms, num_warps=num_warps, **bwd_options)
        return grad_predicted, grad_true, grad_coordinates_mask


def _resolve_smooth_lddt_dense_backward_plan(predicted_coordinates: Tensor) -> SmoothLddtDensePlan:
    problem = _make_dense_problem(
        predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype
    )
    target = cuda_device_caps_if_needed(predicted_coordinates.device, _dense_target_changes_plan(problem))
    if target is not None:
        problem = _make_dense_problem(
            predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype, target
        )
    return _resolve_dense_plan(problem, target=target)
