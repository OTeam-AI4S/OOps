# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""CUDA device capabilities and launch-grid validation."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from functools import cache

import torch

from oops.core import TargetDescriptor, TargetResources
from oops.core.math import ceil_div

# CUDA launch-grid limits from the CUDA Programming Guide.
CUDA_MAX_GRID_X = (1 << 31) - 1
CUDA_MAX_GRID_YZ = (1 << 16) - 1
INT32_MAX = (1 << 31) - 1
MAX_FEATURE_TILES = CUDA_MAX_GRID_YZ * CUDA_MAX_GRID_YZ


def can_map_tma_matrix(matrix: torch.Tensor) -> bool:
    r"""Check the base address, extents and byte strides of a row-major matrix or matrix batch."""
    if matrix.ndim not in (2, 3) or matrix.is_neg() or matrix.data_ptr() % 16:
        return False
    shape, strides = matrix.shape, matrix.stride()
    if strides[-1] != 1 or strides[-2] < shape[-1]:
        return False
    if any(size <= 0 or size > INT32_MAX for size in shape):
        return False
    if matrix.ndim == 3 and shape[0] > 1 and strides[0] < shape[1] * strides[1]:
        return False
    for stride in strides[:-1]:
        size_bytes = stride * matrix.element_size()
        if size_bytes % 16 or not 0 < size_bytes < 1 << 40:
            return False
    return True


def launch_program_tiles(kernel_entry, programs: int, *args, grid_tail: tuple[int, ...] = (), **kwargs) -> None:
    r"""Run disjoint pages along grid X while preserving the other launch axes."""
    if 0 < programs <= CUDA_MAX_GRID_X:
        kernel_entry.run(*args, grid=(programs, *grid_tail), program_start=None, warmup=False, **kwargs)
        return
    for start in range(0, programs, CUDA_MAX_GRID_X):
        kernel_entry.run(
            *args,
            program_start=start,
            grid=(min(programs - start, CUDA_MAX_GRID_X), *grid_tail),
            warmup=False,
            **kwargs,
        )


def feature_grid(rows: int, tiles: int) -> tuple[int, int, int]:
    planes = ceil_div(tiles, CUDA_MAX_GRID_YZ)
    return rows, ceil_div(tiles, planes), planes


def cuda_device_context(device: torch.device) -> AbstractContextManager[None]:
    r"""Run CUDA launches on the operand device and restore the caller's device."""
    return nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)


def cuda_device_caps(device: torch.device) -> TargetDescriptor:
    r"""Return device capabilities for an explicit or current CUDA device."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if torch.compiler.is_compiling():
        return _read_cuda_device_caps(index)
    return _cuda_device_caps(index)


def cuda_device_caps_if_needed(device: torch.device, needed: bool) -> TargetDescriptor | None:
    r"""Resolve a CUDA target only when a launch phase has device-specific deltas."""
    return cuda_device_caps(device) if needed else None


def tiled_grid_dim_fits(length: int, block: int, limit: int) -> bool:
    r"""Return whether ``ceil(length / block)`` is a valid non-negative grid dimension."""
    if block <= 0 or limit < 0:
        return False
    # Keep symbolic lengths in an expression; Python branching would specialize them.
    return (length >= 0) & (length <= limit * block)


def grid_3d_fits(grid: tuple[int, int, int]) -> bool:
    return (
        (0 < grid[0])
        & (grid[0] <= CUDA_MAX_GRID_X)
        & (0 < grid[1])
        & (grid[1] <= CUDA_MAX_GRID_YZ)
        & (0 < grid[2])
        & (grid[2] <= CUDA_MAX_GRID_YZ)
    )


@cache
def _cuda_device_caps(index: int) -> TargetDescriptor:
    return _read_cuda_device_caps(index)


def _read_cuda_device_caps(index: int) -> TargetDescriptor:
    properties = torch.cuda.get_device_properties(index)
    optin = properties.shared_memory_per_block_optin  # type: ignore[attr-defined]
    shared_memory_per_block = int(optin or properties.shared_memory_per_block)
    major = int(properties.major)
    minor = int(properties.minor)
    return TargetDescriptor(
        backend="cuda",
        architecture=f"sm{major}{minor}",
        # Runtime compute capability does not identify accelerated variants such as sm90a.
        variant=None,
        features=_cuda_architecture_features(major, minor),
        resources=TargetResources(
            shared_memory_per_block=shared_memory_per_block,
            shared_memory_per_multiprocessor=int(properties.shared_memory_per_multiprocessor),
            registers_per_multiprocessor=int(properties.regs_per_multiprocessor),  # type: ignore[attr-defined]
            max_threads_per_block=int(properties.max_threads_per_block),  # type: ignore[attr-defined]
            max_threads_per_multiprocessor=int(properties.max_threads_per_multi_processor),
            warp_size=int(properties.warp_size),
            multiprocessor_count=int(properties.multi_processor_count),
        ),
    )


def _cuda_architecture_features(major: int, minor: int) -> frozenset[str]:
    r"""Return only CUDA ISA-family capabilities established by compute capability."""
    capability = (major, minor)
    features: set[str] = set()
    if capability >= (7, 0):
        features.add("tensor_core")
    if capability >= (8, 0):
        features.update(("bf16_tensor_core", "cp_async", "tf32_tensor_core"))
    return frozenset(features)
