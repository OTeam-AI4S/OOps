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

from collections.abc import Callable

import torch
from torch import Tensor

from oops.core import TargetDescriptor
from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import (
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps_if_needed,
    cuda_device_context,
    is_compiling,
    require_shape_match,
    tensors_share_device,
)
from oops.runtime.cuda import CUDA_MAX_GRID_X, MAX_FEATURE_TILES, feature_grid, launch_program_tiles

from ...determinism import require_nondeterminism_allowed
from . import kernel
from .profiles import _dense_target_changes_plan, _resolve_dense_plan
from .schedule import SmoothLddtDensePlan, SmoothLddtDenseProblem, _dense_finalize_num_warps

_DENSE_FINAL_ELEMENTS = 4096
_SUPPORTED_FLOAT_DTYPES = STANDARD_FLOAT_DTYPES


_SUPPORTED_INDICATOR_DTYPES = (torch.bool, *_SUPPORTED_FLOAT_DTYPES)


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


def _run_smooth_lddt_loss_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    target: TargetDescriptor,
    accumulate: Callable[..., tuple[Tensor, Tensor, int]],
    *,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
) -> tuple[Tensor, Tensor]:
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
        )
    with cuda_device_context(device):
        problem = SmoothLddtDenseProblem(
            predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype
        )
        plan = _resolve_dense_plan(problem, target=target, forward=True)
        accum, groups_buffer, groups = accumulate(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            plan,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
        )
        return _finalize_loss(accum, groups_buffer, groups, loss_shape, plan), accum


def _finalize_loss(
    accum: Tensor, groups_buffer: Tensor, groups: int, loss_shape: tuple[int, ...], plan: SmoothLddtDensePlan
) -> Tensor:
    batch, device = int(plan.problem.batch), accum.device
    per_sample = bool(loss_shape)
    out = torch.empty(loss_shape, device=device, dtype=torch.float32)
    block_groups = _next_power_of_two(groups)
    # Bound each CTA's reduction tile across samples and groups.
    block_items = min(
        plan.config.finalize_block_items, _next_power_of_two(batch), _DENSE_FINAL_ELEMENTS // block_groups
    )
    num_partials = _ceil_div(batch, block_items)
    single_partial = num_partials == 1
    partials = out if per_sample or single_partial else torch.empty((num_partials,), device=device, dtype=torch.float32)
    finalize = kernel._smooth_lddt_loss_finalize_tiles
    operands = (
        accum,
        partials,
        out,
        batch,
        single_partial,
        block_items,
        groups_buffer,
        groups,
        block_groups,
        per_sample,
    )
    num_warps = 4 if groups > 1 else _dense_finalize_num_warps(block_items)
    launch_program_tiles(finalize, num_partials, *operands, num_warps=num_warps)
    if not per_sample and not single_partial:
        block_partials = min(plan.config.finalize_block_items, _next_power_of_two(num_partials))
        kernel._smooth_lddt_loss_finalize_partials[(1,)](
            partials,
            out,
            batch,
            num_partials,
            block_partials,
            num_warps=_dense_finalize_num_warps(block_partials),
        )
    return out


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


def _accumulate_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    plan: SmoothLddtDensePlan,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
) -> tuple[Tensor, Tensor, int]:
    tiles = plan.accumulate_grid[0]
    if tiles > 1:
        require_nondeterminism_allowed("smooth_lddt_loss")
    atoms, batch = int(plan.problem.atoms), int(plan.problem.batch)
    accum = _zero_accumulator((batch, 2), predicted_coordinates.device)
    entry = kernel._smooth_lddt_loss_accumulate
    block_pairs, num_warps = plan.config.block_pairs, plan.config.num_warps
    operands = predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, accum
    layouts = _dense_operand_layout(
        predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity
    )
    geometry = atoms, batch, *layouts, nucleic_acid_cutoff, other_cutoff, block_pairs
    if tiles <= CUDA_MAX_GRID_X and batch <= MAX_FEATURE_TILES:
        entry[plan.accumulate_grid](
            *operands, plan.pairs_per_batch, *geometry, num_warps=num_warps, enable_reflect_ftz=False
        )
    else:
        for feature_start in range(0, batch, MAX_FEATURE_TILES):
            _, y, z = feature_grid(1, min(batch - feature_start, MAX_FEATURE_TILES))
            for tile_start in range(0, tiles, CUDA_MAX_GRID_X):
                # Decompose the absolute start on the host, where A² need not fit in int64.
                row_start, column_start = divmod(tile_start * block_pairs, atoms)
                entry[(min(tiles - tile_start, CUDA_MAX_GRID_X), y, z)](
                    *operands,
                    0,
                    *geometry,
                    row_start=row_start,
                    column_start=column_start,
                    feature_start=feature_start or None,
                    num_warps=num_warps,
                    enable_reflect_ftz=False,
                )
    return accum, accum, 1


def _run_smooth_lddt_loss_dense_backward(
    grad_out: Tensor,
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
            problem = SmoothLddtDenseProblem(
                predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype
            )
            target = cuda_device_caps_if_needed(predicted_coordinates.device, _dense_target_changes_plan(problem))
            plan = _resolve_dense_plan(problem, target=target)
        batch = int(plan.problem.batch)
        atoms = int(plan.problem.atoms)
        shared_true = true_coordinates.shape[0] != batch
        shared_mask = coordinates_mask.shape[0] != batch
        grad_predicted = (
            torch.empty_like(predicted_coordinates, memory_format=torch.contiguous_format)
            if need_grad_predicted
            else None
        )
        grad_true = (
            torch.empty(
                predicted_coordinates.shape,
                device=true_coordinates.device,
                dtype=torch.float32 if shared_true else true_coordinates.dtype,
            )
            if need_grad_true
            else None
        )
        grad_coordinates_mask = (
            torch.empty(
                (batch, atoms),
                device=coordinates_mask.device,
                dtype=torch.float32 if shared_mask else coordinates_mask.dtype,
            )
            if need_grad_coordinates_mask
            else None
        )
        layouts = _dense_operand_layout(
            predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity
        )
        entry = kernel._smooth_lddt_loss_backward
        operands = (
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            accum,
            grad_out.contiguous(),
            predicted_coordinates if grad_predicted is None else grad_predicted,
            true_coordinates if grad_true is None else grad_true,
            coordinates_mask if grad_coordinates_mask is None else grad_coordinates_mask,
            atoms,
            batch,
            grad_out.stride(0) if grad_out.ndim == 1 else None,
            grad_out.is_neg(),
            *layouts,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            need_grad_predicted,
            need_grad_true,
            need_grad_coordinates_mask,
            plan.config.row_block_atoms,
        )
        num_warps = plan.config.num_warps
        wide_atoms = atoms > INT32_MAX - plan.config.row_block_atoms
        if atoms <= CUDA_MAX_GRID_X and batch <= MAX_FEATURE_TILES and not wide_atoms:
            entry[plan.backward_grid](*operands, num_warps=num_warps)
        else:
            first_page = feature_grid(atoms, min(batch, MAX_FEATURE_TILES))
            _launch_atom_rows(entry, first_page, batch, *operands, wide_atoms, num_warps=num_warps)
        if grad_true is not None and shared_true:
            grad_true = grad_true.reshape(true_coordinates.shape[0], multiplicity, atoms, 3).sum(dim=1)
            grad_true = grad_true.to(true_coordinates.dtype)
        if grad_coordinates_mask is not None and shared_mask:
            grad_coordinates_mask = grad_coordinates_mask.reshape(coordinates_mask.shape[0], multiplicity, atoms).sum(1)
            grad_coordinates_mask = grad_coordinates_mask.to(coordinates_mask.dtype)
        return grad_predicted, grad_true, grad_coordinates_mask


def _zero_accumulator(shape: tuple[int, ...], device: torch.device) -> Tensor:

    return torch.zeros(shape, device=device, dtype=torch.float32)


def _resolve_smooth_lddt_dense_backward_plan(predicted_coordinates: Tensor) -> SmoothLddtDensePlan:
    problem = SmoothLddtDenseProblem(
        predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype
    )
    target = cuda_device_caps_if_needed(predicted_coordinates.device, _dense_target_changes_plan(problem))
    return _resolve_dense_plan(problem, target=target)
