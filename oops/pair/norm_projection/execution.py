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

from typing import Literal

import torch
from torch import Tensor
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    copy_cuda_operand,
    cuda_autocast_target_dtype,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
    unsupported,
)

from .triton import (
    prepare_eager_norm_projection,
    resolve_norm_projection_precision,
    supports_prepared_norm_projection,
    triton_norm_projection,
)
from .triton.generic import _flat_norm_projection_shape, _norm_projection_output_shape

PairProjectionLayout = Literal["head_last", "head_major"]


def _project_pairs(
    pair: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor | None,
    projection_weight: Tensor,
    eps: float,
    *,
    output_layout: PairProjectionLayout,
    packed: bool = False,
) -> Tensor:
    _check_shapes(pair, pair_norm_weight, pair_norm_bias, projection_weight, packed=packed)
    if output_layout not in ("head_last", "head_major"):
        raise ValueError("output_layout must be 'head_last' or 'head_major'")
    require_no_forward_mode("norm_projection", pair, pair_norm_weight, pair_norm_bias, projection_weight)
    require_same_device("norm_projection", pair, pair_norm_weight, pair_norm_bias, projection_weight)

    projection_dtype = _require_precision_layout(pair, pair_norm_weight, pair_norm_bias, projection_weight)
    heads = projection_weight.shape[0]
    output_shape = _norm_projection_output_shape(pair, heads, output_layout, packed=packed)
    empty = (heads == 0) | (pair.numel() == 0)
    empty_projection = statically_known_true(empty) or (not pair.is_cuda and empty is not False)
    if empty_projection:
        require_shape(empty, "norm_projection requires CUDA operands for nonempty projections")

    compiling = is_compiling()
    tracing = is_tracing(pair)
    input_precision = resolve_norm_projection_precision(projection_dtype)
    if empty_projection or (pair.is_cuda and tracing and not statically_known_true((heads > 0) & (pair.numel() > 0))):
        return triton_norm_projection(
            pair,
            pair_norm_weight,
            pair_norm_bias,
            projection_weight,
            eps,
            input_precision,
            compiling and not empty_projection,
            output_layout=output_layout,
            prepared_dtype=projection_dtype,
            packed=packed,
        )

    traced_preparation = tracing and pair.is_cuda
    prepared_pair = _prepare_traced_operand(pair, pair.dtype) if traced_preparation else pair
    flat_pair = prepared_pair
    if packed or pair.dim() != 4:
        flat_pair = flat_pair.reshape(_flat_norm_projection_shape(pair, packed=packed))
    if traced_preparation:
        pair_norm_weight = _prepare_traced_operand(pair_norm_weight, pair_norm_weight.dtype)
        pair_norm_bias = (
            None if pair_norm_bias is None else _prepare_traced_operand(pair_norm_bias, pair_norm_bias.dtype)
        )
        projection_weight = _prepare_traced_operand(projection_weight, projection_dtype)
    else:
        flat_pair = flat_pair.contiguous()
        pair_norm_weight = pair_norm_weight.contiguous()
        pair_norm_bias = None if pair_norm_bias is None else pair_norm_bias.contiguous()
        if projection_weight.dtype != projection_dtype:
            projection_weight = projection_weight.to(projection_dtype, memory_format=torch.contiguous_format)
        projection_weight = projection_weight.contiguous()
    transforms_active = False if tracing else functorch_transforms_active()
    prepared = None
    if tracing or transforms_active:
        supported = supports_prepared_norm_projection(
            flat_pair,
            pair_norm_weight,
            pair_norm_bias,
            projection_weight,
            input_precision,
            compiling=compiling,
        )
    else:
        prepared = prepare_eager_norm_projection(
            flat_pair,
            pair_norm_weight,
            pair_norm_bias,
            projection_weight,
            input_precision,
        )
        supported = prepared is not None
    if not supported:
        raise unsupported(
            "norm_projection",
            "requires CUDA float16/bfloat16/float32 tensors, affine parameters in "
            "float32 or the pair dtype, and a projection weight in the prepared projection "
            "dtype, with pair and projection channel counts and a row grid inside the kernel's "
            "limits",
            pair_dtype=flat_pair.dtype,
            device=flat_pair.device,
            pair_shape=tuple(flat_pair.shape),
            pair_norm_weight_dtype=pair_norm_weight.dtype,
            pair_norm_bias_dtype=None if pair_norm_bias is None else pair_norm_bias.dtype,
            projection_weight_dtype=projection_weight.dtype,
            projection_channels=projection_weight.shape[0],
        )

    preserve_pair = compiling and (packed or pair.dim() != 4)
    projected = triton_norm_projection(
        prepared_pair if preserve_pair else flat_pair,
        pair_norm_weight,
        pair_norm_bias,
        projection_weight,
        eps,
        input_precision,
        compiling,
        output_layout=output_layout,
        prepared=prepared,
        prepared_dtype=projection_dtype if preserve_pair else None,
        packed=packed and preserve_pair,
    )
    return projected if preserve_pair or (not packed and pair.dim() == 4) else projected.reshape(output_shape)


def _prepare_traced_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    if value.dtype == dtype and is_contiguous(value, false_if_dde=True):
        return value
    return copy_cuda_operand(value, dtype)


def _require_precision_layout(
    pair: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor | None,
    projection_weight: Tensor,
) -> torch.dtype:
    affine = (pair_norm_weight,) if pair_norm_bias is None else (pair_norm_weight, pair_norm_bias)
    require_strided("norm_projection", pair, *affine, projection_weight)
    if pair.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported("norm_projection", "requires a float16/bfloat16/float32 pair", pair_dtype=pair.dtype)
    amp_dtype = cuda_autocast_target_dtype(pair)
    projection_dtype = projection_weight.dtype
    if amp_dtype is not None and projection_dtype in STANDARD_FLOAT_DTYPES:
        projection_dtype = amp_dtype
    if (projection_dtype != pair.dtype and projection_dtype != amp_dtype) or any(
        weight.dtype not in (pair.dtype, torch.float32) for weight in affine
    ):
        raise unsupported(
            "norm_projection",
            "requires affine parameters in float32 or the pair dtype and a projection weight in "
            "the prepared projection dtype",
            pair_dtype=pair.dtype,
            affine_dtypes=tuple(weight.dtype for weight in affine),
            projection_weight_dtype=projection_dtype,
        )
    return projection_dtype


def _check_shapes(
    pair: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor | None,
    projection_weight: Tensor,
    *,
    packed: bool = False,
) -> tuple[int, int]:
    if not packed and pair.dim() < 3:
        raise ValueError("pair must have shape (..., Q, K, C)")
    channels = pair.shape[-1]
    require_shape_match(pair_norm_weight.shape, (channels,), "pair_norm_weight shape must match pair channels")
    if pair_norm_bias is not None:
        require_shape_match(pair_norm_bias.shape, (channels,), "pair_norm_bias shape must match pair channels")
    if projection_weight.dim() != 2:
        raise ValueError("projection_weight must have shape (H, C)")
    require_shape(projection_weight.shape[1] == channels, "projection_weight input width must match pair channels")
    return channels, projection_weight.shape[0]
