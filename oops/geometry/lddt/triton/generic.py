# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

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

        totals = torch.zeros(num_frames + 1, device=device, dtype=torch.int64)
        launch_program_tiles(
            kernel._count_contacts,
            plan.num_tiles,
            reference,
            residue_index,
            reference_bounds,
            block_active,
            totals,
            predicted,
            num_atoms,
            atom_blocks,
            num_frames,
            cutoff_float32_bits,
            cutoff_float64_low,
            cutoff_float64_high,
            *reference.stride(),
            residue_index.stride(0),
            *predicted.stride()[-2:],
            launch_frame_shape,
            launch_frame_strides,
            thresholds,
            double,
            negate_reference,
            negate_predicted,
            block_atoms,
            config.group_columns,
            grid_tail=(plan.frame_programs,),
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
