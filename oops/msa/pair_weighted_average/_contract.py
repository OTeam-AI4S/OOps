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

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    unsupported,
)

from .layout import _broadcast_prefix


def _require_dense_shapes(msa: Tensor, pair: Tensor, pair_mask: Tensor | None) -> None:
    msa_shape = msa.shape
    pair_shape = pair.shape
    if len(msa_shape) < 4 or len(pair_shape) < 3:
        raise ValueError("msa and pair require (*prefix, M, N, C) and (*prefix, N, N, P) axes")
    require_shape(msa_shape[-2] == pair_shape[-3], "msa and pair token axes must agree")
    require_shape(pair_shape[-3] == pair_shape[-2], "pair must be square over token dimensions")
    prefix = _broadcast_prefix(tuple(msa_shape[:-3]), tuple(pair_shape[:-3]))
    if pair_mask is not None:
        mask_shape = _broadcast_prefix(tuple(pair_mask.shape), (*prefix, pair_shape[-3], pair_shape[-2]))
        for actual, expected in zip(mask_shape, (*prefix, pair_shape[-3], pair_shape[-2]), strict=True):
            require_shape(actual == expected, "pair_mask must broadcast to the pair token axes")
    if len(prefix) != len(msa_shape) - 3:
        raise ValueError("pair batch prefix must broadcast to the msa batch prefix")
    for actual, expected in zip(prefix, msa_shape[:-3], strict=True):
        require_shape(actual == expected, "pair batch prefix must broadcast to the msa batch prefix")


def _validate_operands(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    weights: tuple[Tensor, ...],
    num_heads: int,
) -> None:
    msa_size = msa.shape[-1]
    pair_size = pair.shape[-1]
    if type(num_heads) is not int or num_heads <= 0:
        raise ValueError("num_heads must be a positive integer")
    value_weight = weights[4]
    if value_weight.dim() != 2:
        raise ValueError("value_weight must be a matrix")
    require_shape(value_weight.shape[0] % num_heads == 0, "value_weight output channels must be divisible by num_heads")
    width = value_weight.shape[0]
    expected = (
        (msa_size,),
        (msa_size,),
        (pair_size,),
        (pair_size,),
        (width, msa_size),
        (width, msa_size),
        (num_heads, pair_size),
        (msa_size, width),
    )
    names = (
        "msa_norm_weight",
        "msa_norm_bias",
        "pair_norm_weight",
        "pair_norm_bias",
        "value_weight",
        "gate_weight",
        "pair_logits_weight",
        "output_weight",
    )
    for name, weight, want in zip(names, weights, expected):
        require_shape_match(weight.shape, want, f"{name} has incompatible shape")
    require_no_forward_mode("pair_weighted_average", msa, pair, *weights)
    require_same_device("pair_weighted_average", msa, pair, pair_mask, *weights)


def _validate_precision(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    weights: tuple[Tensor, ...],
    mask_value: float,
    mask_in_projection_dtype: bool,
) -> torch.dtype:
    if not msa.is_cuda:
        raise unsupported(
            "pair_weighted_average",
            "requires CUDA operands",
            device=msa.device,
        )
    if msa.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "pair_weighted_average",
            "requires a float16, bfloat16, or float32 msa",
            msa_dtype=msa.dtype,
        )
    if pair.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "pair_weighted_average",
            "requires a float16, bfloat16, or float32 pair",
            pair_dtype=pair.dtype,
            msa_dtype=msa.dtype,
        )
    projection_dtype = _require_precision_layout(msa, pair, weights)
    _require_pair_mask(pair_mask, mask_value, projection_dtype if mask_in_projection_dtype else torch.float32)
    return projection_dtype


def _require_pair_mask(pair_mask: Tensor | None, mask_value: float, dtype: torch.dtype) -> None:
    if pair_mask is None:
        return
    if not abs(mask_value) <= torch.finfo(dtype).max:
        raise ValueError(f"pair_weighted_average mask_value must fit the finite range of {dtype}")
    if pair_mask.dtype != torch.bool and not pair_mask.is_floating_point():
        raise unsupported(
            "pair_weighted_average",
            "requires a boolean or floating-point pair_mask, which the kernel compares against zero",
            pair_mask_dtype=pair_mask.dtype,
        )


def _require_precision_layout(msa: Tensor, pair: Tensor, weights: tuple[Tensor, ...]) -> torch.dtype:
    amp_dtype = cuda_autocast_target_dtype(msa)
    projection_dtypes = tuple(
        amp_dtype if amp_dtype is not None and weight.dtype in STANDARD_FLOAT_DTYPES else weight.dtype
        for weight in weights[4:]
    )
    projection_dtype = projection_dtypes[0]
    autocast_projection = amp_dtype == projection_dtype
    activations_match = pair.dtype == msa.dtype or (autocast_projection and pair.dtype in STANDARD_FLOAT_DTYPES)
    projections_match = all(dtype == projection_dtype for dtype in projection_dtypes)
    if not activations_match or not projections_match or (projection_dtype != msa.dtype and not autocast_projection):
        raise unsupported(
            "pair_weighted_average",
            "requires msa, pair, and projection weights in one dtype outside autocast; inside "
            "CUDA float16/bfloat16 autocast the activations retain supported input dtypes while "
            "its target dtype governs the projections and output",
            msa_dtype=msa.dtype,
            pair_dtype=pair.dtype,
            projection_dtypes=projection_dtypes,
        )
    pair_affine_dtypes = tuple(
        torch.float32 if amp_dtype is not None and weight.dtype in HALF_DTYPES else weight.dtype
        for weight in weights[2:4]
    )
    norm_affine_dtypes = (weights[0].dtype, weights[1].dtype, *pair_affine_dtypes)
    affine_dtypes = (msa.dtype, torch.float32, projection_dtype) if autocast_projection else (msa.dtype, torch.float32)
    if any(dtype not in affine_dtypes for dtype in norm_affine_dtypes):
        raise unsupported(
            "pair_weighted_average",
            "requires each normalization affine in the activation dtype, float32, or the active "
            "CUDA autocast target dtype",
            msa_dtype=msa.dtype,
            norm_affine_dtypes=norm_affine_dtypes,
        )
    return projection_dtype
