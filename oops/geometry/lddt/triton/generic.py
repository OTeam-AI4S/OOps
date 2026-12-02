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

import struct
from math import prod

import torch
from torch import Tensor

from oops.runtime import cuda_device_caps, cuda_device_context, resolve_neg_preserving_broadcast, unsupported
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import resolve_schedule
from .schedule import InterResidueLddtProblem


def _cutoff_ieee_words(cutoff: float, work_dtype: torch.dtype) -> tuple[int, int, int]:
    if work_dtype is torch.float64:
        cutoff_float64_low, cutoff_float64_high = struct.unpack("<ii", struct.pack("<d", cutoff))
        return 0, cutoff_float64_low, cutoff_float64_high
    try:
        cutoff_float32_bits = struct.unpack("<i", struct.pack("<f", cutoff))[0]
    except OverflowError:
        cutoff_float32_bits = 0x7F800000 if cutoff > 0.0 else -0x800000
    return cutoff_float32_bits, 0, 0


def _run_forward(
    predicted: Tensor,
    reference: Tensor,
    residue_index: Tensor,
    cutoff: float,
    thresholds: list[float] | tuple[float, ...],
) -> tuple[Tensor, Tensor]:
    device = reference.device
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
        raise unsupported("inter_residue_lddt_counts", "requires NVIDIA CUDA compute capability 8.0 or newer")

    frame_shape = tuple(predicted.shape[:-2])
    num_atoms = reference.shape[0]
    work_dtype = reference.dtype
    with cuda_device_context(device):
        if num_atoms < 2 or cutoff <= 0.0:
            return (
                torch.zeros(frame_shape, device=device, dtype=torch.int64),
                torch.zeros((), device=device, dtype=torch.int64),
            )

        frame_strides = predicted.stride()[:-2]
        num_frames = prod(frame_shape)
        launch_frame_shape: tuple[int, ...] = (1,) if predicted.is_contiguous() else frame_shape
        launch_frame_strides: tuple[int, ...] = (num_atoms * 3,) if predicted.is_contiguous() else frame_strides

        target = cuda_device_caps(device)
        problem = InterResidueLddtProblem(num_atoms=num_atoms, num_frames=num_frames, work_dtype=work_dtype)
        schedule = resolve_schedule(target)
        plan = schedule.resolve(problem, target=target)
        config = plan.config

        block_atoms = config.block_atoms
        atom_blocks = plan.atom_blocks
        num_tiles = plan.num_tiles
        thresholds = tuple(thresholds)
        residue_index = resolve_neg_preserving_broadcast(residue_index)
        double = work_dtype is torch.float64
        negate_predicted = predicted.is_neg()
        negate_reference = reference.is_neg()
        cutoff_float32_bits, cutoff_float64_low, cutoff_float64_high = _cutoff_ieee_words(cutoff, work_dtype)

        reference_bounds = torch.empty((atom_blocks, 6), device=device, dtype=work_dtype)
        block_active = torch.empty((atom_blocks,), device=device, dtype=torch.int8)
        launch_program_tiles(
            kernel._compute_reference_aabbs,
            atom_blocks,
            reference,
            reference_bounds,
            block_active,
            num_atoms,
            *reference.stride(),
            double,
            negate_reference,
            block_atoms,
            num_warps=config.bounds_num_warps,
            enable_fp_fusion=False,
        )

        record_active = num_frames > 0
        # Slot num_frames holds total contacts; slot num_frames + 1 holds active tile count.
        totals = torch.zeros(num_frames + (2 if record_active else 1), device=device, dtype=torch.int64)
        tile_capacity = plan.tile_capacity
        if record_active:
            words_per_tile = (block_atoms * block_atoms) // 32
            active_tiles = torch.empty((tile_capacity,), device=device, dtype=torch.int64)
            active_masks = torch.empty((tile_capacity, words_per_tile), device=device, dtype=torch.int32)
        else:
            active_tiles = totals
            active_masks = totals

        for tile_start in range(0, num_tiles, tile_capacity):
            tiles = min(tile_capacity, num_tiles - tile_start)
            if record_active and tile_start > 0:
                totals[num_frames + 1 :].zero_()
            launch_program_tiles(
                kernel._mark_reference_contacts,
                tiles,
                reference,
                residue_index,
                reference_bounds,
                block_active,
                totals,
                active_tiles,
                active_masks,
                num_atoms,
                atom_blocks,
                tile_start,
                num_frames,
                cutoff_float32_bits,
                cutoff_float64_low,
                cutoff_float64_high,
                *reference.stride(),
                residue_index.stride(0),
                record_active,
                double,
                negate_reference,
                block_atoms,
                num_warps=config.mark_num_warps,
                enable_fp_fusion=False,
            )
            if record_active:
                tile_programs, frame_programs = plan.count_grid(tiles)
                kernel._count_active_tiles[(tile_programs, frame_programs)](
                    predicted,
                    reference,
                    active_tiles,
                    active_masks,
                    totals,
                    num_atoms,
                    num_frames,
                    plan.frame_blocks,
                    *predicted.stride()[-2:],
                    *reference.stride(),
                    launch_frame_shape,
                    launch_frame_strides,
                    thresholds,
                    double,
                    negate_predicted,
                    negate_reference,
                    block_atoms,
                    plan.block_frames,
                    num_warps=config.count_num_warps,
                    enable_fp_fusion=False,
                )

    preserved = (
        totals[:num_frames].reshape(frame_shape)
        if num_frames
        else torch.zeros(frame_shape, device=device, dtype=torch.int64)
    )
    contacts = totals[num_frames].clone()
    return preserved, contacts
