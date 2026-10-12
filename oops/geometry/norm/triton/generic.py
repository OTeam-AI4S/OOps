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
from torch import Tensor

from oops.runtime import CUDA_MAX_GRID_X, cuda_device_caps, cuda_device_context
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import SMOOTHED_VECTOR_NORM_SCHEDULE
from .schedule import SmoothedVectorNormProblem


def _row_layout(shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    axes: list[tuple[int, int]] = []
    for size, stride in zip(shape, strides, strict=True):
        if size == 1:
            continue
        if axes and axes[-1][1] == size * stride:
            size *= axes.pop()[0]
        axes.append((size, stride))
    return tuple(size for size, _ in axes), tuple(stride for _, stride in axes)


def dense_forward(vectors: Tensor, eps: float, rows: int) -> Tensor:
    shape = vectors.shape[:-1]
    width = vectors.shape[-1]
    target = cuda_device_caps(vectors.device)
    config = SMOOTHED_VECTOR_NORM_SCHEDULE.resolve_dense_forward(
        SmoothedVectorNormProblem(rows=rows, width=width, dtype=vectors.dtype),
        target=target,
    )
    with cuda_device_context(vectors.device):
        output = torch.empty(shape, device=vectors.device, dtype=vectors.dtype)
        vector_shape, vector_strides = _row_layout(shape, vectors.stride()[:-1])
        launch_program_tiles(
            kernel._smoothed_vector_norm_dense_forward,
            triton.cdiv(rows, config.block_rows),
            vectors,
            output,
            rows,
            width,
            float(eps),
            config.block_channels,
            config.block_rows,
            vectors.dtype is torch.float64,
            VEC_SHAPE=vector_shape,
            VEC_STRIDES=vector_strides,
            CHANNEL_STRIDE=vectors.stride(-1),
            num_warps=config.num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return output


def dense_backward(vectors: Tensor, upstream: Tensor, eps: float, rows: int) -> Tensor:
    width = vectors.shape[-1]
    target = cuda_device_caps(vectors.device)
    config = SMOOTHED_VECTOR_NORM_SCHEDULE.resolve_dense_backward(
        SmoothedVectorNormProblem(rows=rows, width=width, dtype=vectors.dtype),
        target=target,
    )
    with cuda_device_context(vectors.device):
        gradient = torch.empty(vectors.shape, device=vectors.device, dtype=vectors.dtype)
        vector_shape, vector_strides = _row_layout(vectors.shape[:-1], vectors.stride()[:-1])
        upstream_shape, upstream_strides = _row_layout(upstream.shape, upstream.stride())
        launch_program_tiles(
            kernel._smoothed_vector_norm_dense_backward,
            triton.cdiv(rows, config.block_rows),
            vectors,
            upstream,
            gradient,
            rows,
            width,
            float(eps),
            config.block_channels,
            config.block_rows,
            vectors.dtype is torch.float64,
            VEC_SHAPE=vector_shape,
            VEC_STRIDES=vector_strides,
            CHANNEL_STRIDE=vectors.stride(-1),
            UPSTREAM_SHAPE=upstream_shape,
            UPSTREAM_STRIDES=upstream_strides,
            NEGATE_VECTORS=vectors.is_neg(),
            NEGATE_UPSTREAM=upstream.is_neg(),
            num_warps=config.num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return gradient


def _packed_layout(value: Tensor) -> tuple[int | None, tuple[int, ...], tuple[int, ...]]:
    if value.is_contiguous():
        return None, (), ()
    shape, strides = _row_layout(value.shape[1:], value.stride()[1:])
    return value.stride(0), shape, strides


def ragged_norm(
    vectors: Tensor,
    geometry: Tensor,
    eps: float,
    result: Tensor,
    upstream: Tensor | None,
    rows: int,
    static_volume: int,
) -> None:
    max_width = max(1, int(geometry[:, 2].max()))
    target = cuda_device_caps(vectors.device)
    config = SMOOTHED_VECTOR_NORM_SCHEDULE.resolve_ragged(
        SmoothedVectorNormProblem(rows=rows, width=max_width, dtype=vectors.dtype, ragged=True),
        target=target,
    )
    with cuda_device_context(vectors.device):
        if torch.cuda.is_current_stream_capturing():
            geometry = geometry.pin_memory()
        geometry = geometry.to(vectors.device, non_blocking=True, memory_format=torch.contiguous_format)
        vector_row, vector_shape, vector_strides = _packed_layout(vectors)
        upstream_row, upstream_shape, upstream_strides = (
            (None, (), ()) if upstream is None else _packed_layout(upstream)
        )
        kernel._smoothed_vector_norm_ragged[(min(triton.cdiv(rows, config.block_rows), CUDA_MAX_GRID_X),)](
            vectors,
            result,
            vectors if upstream is None else upstream,
            geometry,
            rows,
            geometry.shape[0] - 1,
            static_volume,
            float(eps),
            config.block_channels,
            config.block_rows,
            vectors.dtype is torch.float64,
            upstream is not None,
            VECTOR_ROW_STRIDE=vector_row,
            VECTOR_TAIL_SHAPE=vector_shape,
            VECTOR_TAIL_STRIDES=vector_strides,
            UPSTREAM_ROW_STRIDE=upstream_row,
            UPSTREAM_TAIL_SHAPE=upstream_shape,
            UPSTREAM_TAIL_STRIDES=upstream_strides,
            NEGATE_VECTORS=upstream is not None and vectors.is_neg(),
            NEGATE_UPSTREAM=upstream is not None and upstream.is_neg(),
            num_warps=config.num_warps,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
