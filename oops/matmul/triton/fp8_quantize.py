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
import triton
import triton.language as tl
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_YZ, cuda_device_context
from oops.runtime.cuda import feature_grid, launch_program_tiles

from . import fp8_quantize_kernel as kernel
from .fp8_layout import FP8Operand, FP8Rows, FP8Weight, aligned_fp8_channels

FP8_PRODUCER_ROWS = 32
_FP32_TINY = torch.finfo(torch.float32).tiny
_E4M3 = torch.float8_e4m3fn
_ROW_QUANTIZE_BLOCK = 1024
_ROW_AMAX_BLOCK = 4096
_MAX_ROW_PARTIALS = 1024
_WEIGHT_AMAX_BLOCK = 4096
_MAX_WEIGHT_PARTIALS = 1024
_WEIGHT_ENCODE_BLOCK = 1024


def quantize_rows(
    values: Tensor, dtype: torch.dtype, *, scale: Tensor | None = None, scale_out: Tensor | None = None
) -> FP8Operand:
    r"""Encode an aligned E4M3 input window, optionally using or filling its scalar scale."""
    rows, channels = values.shape
    quantized = torch.empty((rows, aligned_fp8_channels(channels)), device=values.device, dtype=_E4M3)
    assert scale is None or scale_out is None
    if values.numel() == 0:
        if scale is None:
            scale = (
                torch.ones((), device=values.device, dtype=torch.float32) if scale_out is None else scale_out.fill_(1)
            )
        return FP8Operand(quantized, scale)

    programs = triton.cdiv(quantized.numel(), _ROW_QUANTIZE_BLOCK)
    maximum = torch.finfo(_E4M3).max
    prepared = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16
    use_saved_scale = scale is not None
    negative_input = values.is_neg()
    with cuda_device_context(values.device):
        if scale is None:
            parts = min(_MAX_ROW_PARTIALS, triton.cdiv(values.numel(), _ROW_AMAX_BLOCK))
            partials = torch.empty((parts,), device=values.device, dtype=torch.float32)
            kernel._row_amax[(parts,)](
                values,
                partials,
                rows,
                channels,
                *values.stride(),
                prepared,
                parts,
                _ROW_AMAX_BLOCK,
                num_warps=4,
            )
            scale = torch.empty((), device=values.device, dtype=torch.float32) if scale_out is None else scale_out
            partial_block = triton.next_power_of_2(parts)
        else:
            partials = None
            parts = 0
            partial_block = 1
        launch_program_tiles(
            kernel._quantize_fp8,
            programs,
            values,
            partials,
            scale,
            quantized,
            quantized.numel(),
            channels,
            quantized.shape[1],
            *values.stride(),
            prepared,
            maximum,
            _FP32_TINY,
            _ROW_QUANTIZE_BLOCK,
            parts,
            partial_block,
            use_saved_scale,
            negative_input,
        )
    return FP8Operand(quantized, scale)


def prepare_weight(
    w: Tensor,
    paired: Tensor | None,
    *,
    dtype: torch.dtype,
    rowwise: bool,
    columnwise: bool,
    scale: Tensor | None = None,
    scale_out: Tensor | None = None,
) -> FP8Weight:
    r"""Encode one weight bank or two matching banks with a shared per-expert scale."""
    banks = 1 if paired is None else 2
    second = w if paired is None else paired
    experts, outputs, inputs = w.shape
    parts = min(_MAX_WEIGHT_PARTIALS, triton.cdiv(outputs * inputs, _WEIGHT_AMAX_BLOCK))
    packed_outputs, packed_inputs = aligned_fp8_channels(outputs), aligned_fp8_channels(inputs)
    tiles = triton.cdiv(packed_outputs * packed_inputs, _WEIGHT_ENCODE_BLOCK)
    paged_experts = experts > CUDA_MAX_GRID_YZ

    maximum = torch.finfo(_E4M3).max
    prepared = tl.bfloat16 if dtype == torch.bfloat16 else tl.float16
    assert scale is None or scale_out is None
    compute_scale = scale is None
    if scale is None:
        scale = torch.empty((experts,), device=w.device, dtype=torch.float32) if scale_out is None else scale_out
    shape = torch.Size((experts, banks * packed_outputs, packed_inputs))
    row = torch.empty(shape, device=w.device, dtype=_E4M3) if rowwise else None
    column = (
        torch.empty((experts, packed_inputs, banks * packed_outputs), device=w.device, dtype=_E4M3)
        if columnwise
        else None
    )
    assert row is not None or column is not None
    with cuda_device_context(w.device):
        if compute_scale:
            partials = torch.empty((experts, banks * parts), device=w.device, dtype=torch.float32)
            grid = feature_grid(parts, experts * banks) if paged_experts else (parts, experts, banks)
            kernel._weight_amax[grid](
                w,
                second,
                partials,
                *w.stride(),
                *second.stride(),
                outputs,
                inputs,
                banks,
                parts,
                prepared,
                _WEIGHT_AMAX_BLOCK,
                experts,
                paged_experts,
                num_warps=4,
            )
            kernel._expert_scales[(experts,)](
                partials, scale, banks * parts, triton.next_power_of_2(banks * parts), maximum, _FP32_TINY, num_warps=4
            )
        grid = feature_grid(1, experts * banks) if paged_experts else (1, experts, banks)
        launch_program_tiles(
            kernel._weight_encode,
            tiles,
            w,
            second,
            scale,
            row if row is not None else column,
            column,
            *w.stride(),
            *second.stride(),
            outputs,
            inputs,
            packed_outputs,
            packed_inputs,
            banks,
            prepared,
            maximum,
            rowwise,
            columnwise,
            _WEIGHT_ENCODE_BLOCK,
            experts,
            paged_experts,
            w.is_neg(),
            second.is_neg(),
            grid_tail=grid[1:],
            num_warps=4,
        )
    storage = FP8Rows(
        packed_inputs,
        dtype,
        row.view(torch.uint8) if row is not None else None,
        column.view(torch.uint8) if column is not None else None,
        scale if row is not None else None,
        scale if column is not None else None,
    )
    return FP8Weight(storage, shape)
