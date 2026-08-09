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

r"""Shared-memory and tiled-launch validation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

from oops.core import TargetDescriptor

from .cuda import cuda_device_caps


def shared_memory_budget(target: torch.device | TargetDescriptor) -> int:
    r"""Return the available per-block shared-memory budget."""
    descriptor = target if isinstance(target, TargetDescriptor) else cuda_device_caps(target)
    hardware_limit = descriptor.resources.shared_memory_per_block
    if hardware_limit is None:
        raise RuntimeError("target descriptor is missing shared_memory_per_block")
    return max(hardware_limit - _SHARED_MEMORY_RESERVE_BYTES, 0)


def dot_tile_shared_bytes(
    rows: int,
    reduction: int,
    columns: int,
    element_size: int,
    operands: int = 2,
    *,
    buffers: int = 1,
) -> int:
    r"""Estimate shared-memory bytes for an activation tile and ``operands`` weight tiles.

    ``element_size`` is the operand storage width; ``buffers`` is the staging count.
    """
    activation = buffers * rows * reduction
    weights = operands * max(buffers - 1, 1) * reduction * columns
    padding = operands * (buffers - 1) * reduction
    return element_size * (activation + weights + padding) + 4 * rows * columns


_SHARED_MEMORY_RESERVE_BYTES = 1024


# NVIDIA MMA requires a reduction granularity of 16.
MIN_DOT_REDUCTION = 16


MIN_DOT_BLOCK = 16


def halved_dot_blocks(block: int, floor: int = MIN_DOT_BLOCK) -> Iterator[int]:
    r"""Yield ``block`` and each halving of it down to ``floor``, widest first."""
    while block >= floor:
        yield block
        block //= 2


def narrowed_dot_tile(
    candidates: Iterable[tuple[int, int]],
    reduction: int,
    element_size: int,
    budget: int,
    operands: int = 2,
    *,
    buffers: int = 1,
) -> tuple[int, int] | None:
    r"""Return the first legal ``(rows, columns)`` candidate fitting ``budget``, or ``None``."""
    if reduction < MIN_DOT_REDUCTION:
        return None
    for rows, columns in candidates:
        if dot_tile_shared_bytes(rows, reduction, columns, element_size, operands, buffers=buffers) <= budget:
            return rows, columns
    return None


def _require_dot_block(name: str, value: int) -> None:
    if value < MIN_DOT_BLOCK or value & (value - 1):
        raise ValueError(f"{name} must be a power of two at least {MIN_DOT_BLOCK}; got {value}")


def _require_num_warps(name: str, value: int) -> None:
    if value not in (1, 2, 4, 8):
        raise ValueError(f"{name} must be one of 1, 2, 4, or 8; got {value}")
