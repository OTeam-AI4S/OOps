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
from typing import Any

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_context,
    empty_contiguous,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import kernel
from .schedule import launch_channel_block

INDEXED_FLOAT_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def _aligned_batch_strides(
    shape: tuple[int, ...], strides: tuple[int, ...], target_prefix: tuple[int, ...]
) -> tuple[int, ...]:
    rank = len(target_prefix)
    pad = rank - len(shape)
    padded_shape = (1,) * pad + tuple(shape)
    padded_strides = (0,) * pad + tuple(strides)
    return tuple(0 if size == 1 else step for size, step in zip(padded_shape, padded_strides, strict=True))


def _dense_mapping_layout(mapping: Tensor, atom_batch: tuple[int, ...], mapping_batch_repeat: int) -> dict[str, Any]:
    if mapping.dim() == 1:
        return {
            "MAP_BATCH_REPEAT": max(1, prod(atom_batch)),
            "MAP_PREFIX": (),
            "MAP_PREFIX_STRIDES": (),
            "MAP_ATOM_STRIDE": mapping.stride(0),
            "NEG_MAP": mapping.is_neg(),
        }
    omits_samples = len(atom_batch) >= 2 and mapping.ndim == len(atom_batch)
    target_prefix = atom_batch[:-1] if omits_samples else atom_batch
    resolved_repeat = max(1, atom_batch[-1]) if omits_samples else max(1, mapping_batch_repeat)
    map_strides = _aligned_batch_strides(tuple(mapping.shape[:-1]), mapping.stride()[:-1], target_prefix)
    return {
        "MAP_BATCH_REPEAT": resolved_repeat,
        "MAP_PREFIX": tuple(target_prefix),
        "MAP_PREFIX_STRIDES": map_strides,
        "MAP_ATOM_STRIDE": mapping.stride(-1),
        "NEG_MAP": mapping.is_neg(),
    }


def _run_dense_token_to_atom_gather(
    token: Tensor,
    mapping: Tensor,
    regular_width: int,
    mapping_batch_repeat: int,
) -> Tensor:
    batch_shape = tuple(token.shape[:-2])
    tokens, channels = token.shape[-2], token.shape[-1]
    atoms = mapping.shape[-1]
    batches = prod(batch_shape)
    out_shape = (*batch_shape, atoms, channels)
    if batches == 0 or atoms == 0 or channels == 0:
        return empty_contiguous(out_shape, device=token.device, dtype=token.dtype)

    from .reduce_generic import _select_indexed_config

    total_atom_rows = batches * atoms
    config = _select_indexed_config(
        token.device,
        total_atom_rows,
        atoms,
        max(1, tokens),
        channels,
        token.dtype,
        has_mask=False,
        normalize=False,
        backward=True,
        nested=False,
    )
    block_c = launch_channel_block(channels, config.block_channels)
    block_a = config.gather_block_atoms
    _, gy, gz = feature_grid(1, _ceil_div(channels, block_c))
    out = torch.empty(out_shape, device=token.device, dtype=token.dtype)
    tok_strides = token.stride()
    map_kwargs = _dense_mapping_layout(mapping, batch_shape, mapping_batch_repeat)
    with cuda_device_context(token.device):
        launch_program_tiles(
            kernel.token_to_atom_gather,
            _ceil_div(total_atom_rows, block_a),
            token,
            mapping,
            mapping,
            mapping,
            out,
            total_atom_rows,
            atoms,
            tokens,
            channels,
            0,
            block_a,
            block_c,
            NESTED=False,
            REGULAR_WIDTH=regular_width,
            TOK_PREFIX=batch_shape,
            TOK_PREFIX_STRIDES=tok_strides[:-2],
            TOK_ROW_STRIDE=tok_strides[-2],
            TOK_COL_STRIDE=tok_strides[-1],
            NEG_TOKEN=token.is_neg(),
            grid_tail=(gy, gz),
            num_warps=config.num_warps,
            **map_kwargs,
        )
    return out


def _nested_point_strides(
    view: Tensor, rect_points: int, *, has_samples: bool, has_channels: bool
) -> tuple[int, int, int, int]:
    if rect_points > 0:
        batch_stride, point_stride = view.stride(0), view.stride(1)
        tail_strides = view.stride()[2:]
    else:
        batch_stride, point_stride = 0, view.stride(0)
        tail_strides = view.stride()[1:]
    if has_samples and has_channels:
        return batch_stride, point_stride, tail_strides[0], tail_strides[1]
    if has_samples:
        return batch_stride, point_stride, tail_strides[0], 0
    if has_channels:
        return batch_stride, point_stride, 0, tail_strides[0]
    return batch_stride, point_stride, 0, 0


def _run_nested_token_to_atom_gather(
    token_view: Tensor,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    total_atoms: int,
    samples: int,
    tok_rect_points: int,
    map_rect_points: int,
) -> Tensor:
    channels = token_view.shape[-1]
    out_shape = (total_atoms, channels) if samples == 0 else (total_atoms, samples, channels)
    sample_count = max(1, samples)
    total_atom_rows = total_atoms * sample_count
    if total_atom_rows == 0 or channels == 0:
        return empty_contiguous(out_shape, device=token_view.device, dtype=token_view.dtype)

    from .reduce_generic import _select_indexed_config

    total_tokens = token_view.shape[0] * token_view.shape[1] if tok_rect_points > 0 else token_view.shape[0]
    config = _select_indexed_config(
        token_view.device,
        total_atom_rows,
        total_atoms,
        max(1, total_tokens),
        channels,
        token_view.dtype,
        has_mask=False,
        normalize=False,
        backward=True,
        nested=True,
    )
    block_c = launch_channel_block(channels, config.block_channels)
    block_a = config.gather_block_atoms
    _, gy, gz = feature_grid(1, _ceil_div(channels, block_c))
    out = torch.empty(out_shape, device=token_view.device, dtype=token_view.dtype)

    tok_b_st, tok_r_st, tok_s_st, tok_c_st = _nested_point_strides(
        token_view, tok_rect_points, has_samples=samples > 0, has_channels=True
    )
    map_b_st, map_a_st, _, _ = _nested_point_strides(
        mapping_view, map_rect_points, has_samples=False, has_channels=False
    )
    batch_samples = atom_offsets.shape[0] - 1
    steps = max(1, batch_samples.bit_length())
    atom_offsets_c = atom_offsets.resolve_neg().contiguous()
    token_offsets_c = token_offsets.resolve_neg().contiguous()

    with cuda_device_context(token_view.device):
        launch_program_tiles(
            kernel.token_to_atom_gather,
            _ceil_div(total_atom_rows, block_a),
            token_view,
            mapping_view,
            atom_offsets_c,
            token_offsets_c,
            out,
            total_atom_rows,
            total_atoms,
            total_tokens,
            channels,
            batch_samples,
            block_a,
            block_c,
            NESTED=True,
            SAMPLES=sample_count,
            STEPS=steps,
            MAP_RECT_POINTS=map_rect_points,
            MAP_BATCH_STRIDE=map_b_st,
            MAP_ATOM_STRIDE=map_a_st,
            TOK_RECT_POINTS=tok_rect_points,
            TOK_BATCH_STRIDE=tok_b_st,
            TOK_ROW_STRIDE=tok_r_st,
            TOK_SAMPLE_STRIDE=tok_s_st,
            TOK_COL_STRIDE=tok_c_st,
            NEG_TOKEN=token_view.is_neg(),
            NEG_MAP=mapping_view.is_neg(),
            grid_tail=(gy, gz),
            num_warps=config.num_warps,
        )
    return out
