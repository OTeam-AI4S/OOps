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

from collections.abc import Sequence
from functools import lru_cache

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import cuda_device_context
from oops.runtime.cuda import launch_program_tiles

from .._abi import PACKED_PAIR_MASK_BLOCK_TOKENS
from .._metadata import _validate_token_offsets
from . import kernel

_PAIR_LAYOUT_CACHE_SAMPLES = 256


def _copy_layout(device: torch.device, *tables: Sequence[tuple[int, ...]]) -> Tensor:
    fields = [field for table in tables for record in table for field in record]
    # The capture's host allocator pool retains pinned metadata for replay.
    return torch.tensor(fields, device="cpu", dtype=torch.int64, pin_memory=True).to(device=device, non_blocking=True)


def _make_pair_layout(
    lengths: Sequence[int],
) -> tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]]:
    block = PACKED_PAIR_MASK_BLOCK_TOKENS**2
    layout = []
    begin = out_begin = tile_begin = 0
    for n in lengths:
        if n > 3_037_000_499:
            raise ValueError("pair_mask_from_token_mask token length overflows int64 square storage")
        if n:
            tile_end = tile_begin + _ceil_div(n * n, block)
            layout.append((begin, out_begin, n, tile_begin, tile_end))
            tile_begin = tile_end
        begin += n
        out_begin += n * n
    return begin, out_begin, tile_begin, tuple(layout)


# Both the key and the descriptor have at most one entry per cached sample.
_cached_pair_layout = lru_cache(maxsize=32)(_make_pair_layout)


def _pair_layout(lengths: list[int]) -> tuple[int, int, int, tuple[tuple[int, int, int, int, int], ...]]:
    if len(lengths) <= _PAIR_LAYOUT_CACHE_SAMPLES:
        return _cached_pair_layout(tuple(lengths))
    return _make_pair_layout(lengths)


def _pair(values: Tensor, lengths: list[int]) -> Tensor:
    tokens, pairs, tiles, layout = _pair_layout(lengths)
    out = torch.empty(pairs, device=values.device, dtype=torch.bool)
    if tiles:
        launch_program_tiles(
            kernel._pair_mask_multi,
            tiles,
            values,
            out,
            _copy_layout(values.device, layout),
            len(layout),
            PACKED_PAIR_MASK_BLOCK_TOKENS**2,
            max(tokens, pairs) >= 2**31,
            num_warps=4,
        )
    return out


def _pair_impl(values: Tensor, offsets: Tensor) -> Tensor:
    with cuda_device_context(values.device):
        bounds = _validate_token_offsets(offsets, values.shape[0])
        lengths = [right - left for left, right in zip(bounds, bounds[1:])]
        if values.ndim == 2:
            if any(length != 1 for length in lengths):
                raise ValueError("pair_mask_from_token_mask rectangular offsets must cover one element per sample")
            lengths = [values.shape[1]] * len(lengths)
        return _pair(values, lengths)
