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

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context

from . import kernel


@torch.library.custom_op("oops::_pair_weighted_average_metadata", mutates_args=(), device_types="cuda")
def _expand_metadata(
    msa_outer: Tensor,
    msa_packed: Tensor,
    pair_rows: Tensor,
    pair_cells: Tensor,
    groups: int,
    token_major: bool,
    depth: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if groups == 0:
        return tuple(msa_outer.new_zeros((1,)) for _ in range(4))
    msa_outer, msa_packed, pair_rows, pair_cells = (
        value.resolve_neg().contiguous() for value in (msa_outer, msa_packed, pair_rows, pair_cells)
    )
    count = (msa_outer.shape[0] - 1) * groups + 1
    outputs = tuple(msa_outer.new_empty((count,)) for _ in range(4))
    with cuda_device_context(msa_outer.device):
        kernel._pair_weighted_average_expand_metadata[(min(_ceil_div(count, 128), CUDA_MAX_GRID_X),)](
            msa_outer,
            msa_packed,
            pair_rows,
            pair_cells,
            *outputs,
            count,
            groups,
            token_major,
            depth,
            128,
            num_warps=4,
        )
    return outputs


def _launch_layout(
    values: Tensor,
    output: Tensor,
    outer: Tensor,
    packed: Tensor,
    pair_rows: Tensor,
    row_start: int,
    rows: int,
    groups: int,
    msa_order: str,
    scatter: bool,
) -> None:
    channels = values.shape[-1]
    block_rows, block_channels = 16, 128
    tiles = _ceil_div(rows, block_rows) * _ceil_div(channels, block_channels)
    kernel._packed_pair_weighted_average_layout[(min(tiles, CUDA_MAX_GRID_X),)](
        values,
        output,
        outer,
        packed,
        pair_rows,
        row_start,
        rows,
        channels,
        *values.stride(),
        values.is_neg(),
        outer.shape[0] - 1,
        groups,
        msa_order,
        scatter,
        block_rows,
        block_channels,
        num_warps=4,
    )


@_expand_metadata.register_fake
def _expand_metadata_fake(msa_outer, msa_packed, pair_rows, pair_cells, groups, token_major, depth):
    del msa_packed, pair_rows, pair_cells, token_major, depth
    count = (msa_outer.shape[0] - 1) * groups + 1
    return tuple(msa_outer.new_empty((count,)) for _ in range(4))


@torch.library.custom_op("oops::_pair_weighted_average_layout", mutates_args=(), device_types="cuda")
def _permute_values(
    values: Tensor,
    outer: Tensor,
    packed: Tensor,
    pair_rows: Tensor,
    groups: int,
    msa_order: str,
    scatter: bool,
) -> Tensor:
    outer, packed, pair_rows = (value.resolve_neg().contiguous() for value in (outer, packed, pair_rows))
    output = torch.empty_like(values, memory_format=torch.contiguous_format)
    if values.numel():
        with cuda_device_context(values.device):
            _launch_layout(
                values,
                output,
                outer,
                packed,
                pair_rows,
                0,
                values.shape[0],
                groups,
                msa_order,
                scatter,
            )
    return output


@_permute_values.register_fake
def _permute_values_fake(values, outer, packed, pair_rows, groups, msa_order, scatter):
    del outer, packed, pair_rows, groups, msa_order, scatter
    return torch.empty_like(values, memory_format=torch.contiguous_format)


def _setup_context(ctx, inputs, output):
    del output
    ctx.save_for_backward(*inputs[1:4])
    ctx.groups, ctx.msa_order, ctx.scatter = inputs[4:]


def _backward(ctx, upstream):
    return (
        _permute_values(upstream, *ctx.saved_tensors, ctx.groups, ctx.msa_order, not ctx.scatter),
        None,
        None,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(_permute_values, _backward, setup_context=_setup_context)
