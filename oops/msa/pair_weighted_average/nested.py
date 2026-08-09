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
from typing import cast

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._prims_common import is_contiguous_or_false
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.pair.norm_projection.norm_projection import norm_projection
from oops.pair.norm_projection.triton import resolve_norm_projection_precision, triton_norm_projection
from oops.runtime import (
    copy_cuda_operand,
    cuda_autocast_target_dtype,
    is_compiling,
    is_tracing,
    needs_grad,
    plain_tensor_call,
    prepare_cuda_autocast_operands,
    require_shape,
    unsupported,
)
from oops.runtime.nested import rectangular_values

from ._contract import _validate_operands, _validate_precision
from .execution import _empty_pair_weighted_average
from .layout import (
    _can_view_packed_rows,
    _fixed_square_values,
    _pack_nested_values,
    _packed_mask_values,
    _packed_msa_values,
    _packed_offsets,
    _packed_pair_values,
)
from .packed import _pair_weighted_average_packed
from .precision import _prepare_msa_norm_operand, _prepare_pair_norm_affine, _resolve_pair_weighted_average_precisions
from .triton import supports_segmented_pair_weighted_average
from .triton.packed_layout import _expand_metadata, _permute_values


def _pair_weighted_average_nested(
    msa: NestedTensor,
    pair: NestedTensor,
    pair_mask: NestedTensor | None,
    weights: tuple[Tensor, ...],
    *,
    num_heads: int,
    msa_norm_eps: float,
    pair_norm_eps: float,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> NestedTensor:
    prefix_rank = msa.dim() - 4
    if prefix_rank < 0 or pair.dim() != msa.dim():
        raise ValueError("nested MSA and pair require matching static prefixes before (M_i,N_i,C)/(N_i,N_i,P)")
    prefix_axes = tuple(range(prefix_rank))
    msa_packed, restore_axes, msa_order = _packed_msa_values(msa, prefix_axes)
    token_major = msa_order == "token"
    depth_ragged = msa_order == "depth"
    tokens = msa_packed.shape[-2] if depth_ragged else None
    pair_packed, pair_transposed = _packed_pair_values(pair, prefix_axes, tokens)
    pair_prefix = pair_packed.shape[1:-3] if depth_ragged else pair_packed.shape[1:-1]
    prefix = tuple(msa_packed.shape[1:-2] if token_major or depth_ragged else msa_packed.shape[1:-1])
    if len(prefix) != prefix_rank or len(pair_prefix) != prefix_rank:
        raise ValueError("nested packed values must retain the declared static prefix")
    for actual, expected in zip(pair_prefix, prefix, strict=True):
        require_shape(actual == expected, "nested MSA and pair static prefixes must match")
    groups = prod(prefix)
    mask_transposed = False
    if pair_mask is None:
        mask_values = None
    else:
        mask_values, mask_transposed = _packed_mask_values(pair_mask, prefix_axes, tokens)
        mask_prefix = mask_values.shape[1:-2] if depth_ragged else mask_values.shape[1:]
        for actual, expected in zip(mask_prefix, prefix, strict=True):
            require_shape(actual == expected, "nested pair_mask static prefix must match the pair")
    msa_sizes = _validated_msa_element_sizes(msa, pair, pair_mask)

    _validate_operands(msa_packed, pair_packed, mask_values, weights, num_heads)
    projection_dtype = _validate_precision(
        msa_packed, pair_packed, mask_values, weights, mask_value, mask_in_projection_dtype
    )
    if statically_known_true(weights[4].shape[0] == 0) or statically_known_true(msa_packed.numel() == 0):
        output = _empty_pair_weighted_average(msa_packed, pair_packed, weights, projection_dtype)
        return msa.packed_like(output.permute(restore_axes) if restore_axes else output)

    tracing = is_tracing(msa_packed)
    rows_live = torch.sym_min(1, msa_packed.numel()) * torch.sym_min(1, weights[4].shape[0]) if tracing else 1
    defer_pair = not statically_known_true(rows_live == 1)
    num_pair_cells = prod(pair_packed.shape[:-1])
    if defer_pair and mask_values is not None:
        require_shape(mask_values.numel() == num_pair_cells, "nested pair_mask must match the packed pair cells")
        mask_values = mask_values.narrow(0, 0, mask_values.shape[0] * rows_live)
    if depth_ragged and mask_values is not None:
        mask_values = mask_values.permute(0, prefix_rank + 1, prefix_rank + 2, *(i + 1 for i in prefix_axes)).flatten(
            0, 2
        )

    msa_wave_gather = msa_order in ("token", "transposed") or statically_known_true(groups > 1)
    msa_row_view = msa_wave_gather and _can_view_packed_rows(msa_packed)
    if not msa_row_view:
        msa_packed = _pack_nested_values(msa_packed, tracing)
    if not defer_pair:
        pair_packed = _pack_nested_values(pair_packed, tracing)
    msa_values = (
        msa_packed if msa_packed.dim() == 2 else msa_packed.view(prod(msa_packed.shape[:-1]), msa_packed.shape[-1])
    )
    msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias = weights[:4]
    value_weight, gate_weight, pair_logits_weight, output_weight = weights[4:]
    pair_norm_weight, pair_norm_bias = _prepare_pair_norm_affine(pair_norm_weight, pair_norm_bias, tracing=tracing)
    if tracing and cuda_autocast_target_dtype(msa_values) is not None:
        if not defer_pair:
            value_weight, gate_weight, output_weight = (
                copy_cuda_operand(value, projection_dtype) if value.dtype != projection_dtype else value
                for value in (value_weight, gate_weight, output_weight)
            )
    else:
        value_weight, gate_weight, pair_logits_weight, output_weight = prepare_cuda_autocast_operands(
            msa_values, weights[4:]
        )
    msa_norm_weight, msa_norm_bias = (
        _prepare_msa_norm_operand(value, msa_values.dtype, tracing) for value in (msa_norm_weight, msa_norm_bias)
    )
    input_precision, native_matmul_state = _resolve_pair_weighted_average_precisions(projection_dtype)
    require_shape(
        pair_packed.shape[-1] == pair.shape[-1],
        "pair_weighted_average nested pair channels must agree with packed values",
    )
    if defer_pair:
        projected = triton_norm_projection(
            pair_packed,
            pair_norm_weight,
            pair_norm_bias,
            pair_logits_weight,
            pair_norm_eps,
            resolve_norm_projection_precision(projection_dtype),
            is_compiling(),
            prepared_dtype=projection_dtype,
            packed=True,
            rows_live=rows_live,
            save_prepared_pair=not is_contiguous_or_false(pair_packed)
            and needs_grad(pair_packed, pair_norm_weight, pair_logits_weight),
        )
    else:
        projected = cast(
            Tensor,
            norm_projection(
                pair_packed.reshape(1, num_pair_cells, 1, pair_packed.shape[-1]),
                pair_norm_weight=pair_norm_weight,
                pair_norm_bias=pair_norm_bias,
                projection_weight=pair_logits_weight,
                pair_norm_eps=pair_norm_eps,
            ),
        )
    logits = projected.reshape(num_pair_cells * rows_live, num_heads)
    device_metadata = _packed_offsets(msa, pair, msa_values, tokens)
    if mask_values is not None and mask_transposed:
        pair_rows, pair_cells = device_metadata[2:]
        mask_values = _permute_values(
            mask_values.reshape(mask_values.shape[0], groups),
            pair_rows,
            pair_cells,
            pair_rows,
            1,
            "transposed",
            False,
        ).reshape(mask_values.shape)
    expand_groups = not statically_known_true(groups == 1)
    if token_major or expand_groups:
        device_metadata = _expand_metadata(
            *device_metadata, groups, token_major, msa_packed.shape[-2] if token_major else 0
        )
    if pair_transposed or (expand_groups and not depth_ragged):
        pair_rows, pair_cells = device_metadata[2:]
        logits = _permute_values(
            logits, pair_rows, pair_cells, pair_rows, groups, "transposed" if pair_transposed else "cell", False
        )
    if expand_groups:
        msa_sizes = msa_sizes.repeat_interleave(groups, dim=0, output_size=msa_sizes.shape[0] * groups)
    if is_compiling():
        torch._dynamo.mark_static(msa_values, -1)
        torch._dynamo.mark_static(logits, -1)
    if not supports_segmented_pair_weighted_average(
        msa_values,
        logits,
        mask_values,
        value_weight,
        gate_weight,
        output_weight,
        *device_metadata,
        num_heads,
        allow_strided_msa=msa_row_view,
    ):
        raise unsupported(
            "pair_weighted_average",
            "requires CUDA float16/bfloat16/float32 canonical packed NestedTensor msa, pair, and "
            "optional boolean or floating pair_mask values, positive channel/head dimensions, "
            "and tensor-backed row splits",
            msa_shape=tuple(msa_values.shape),
            pair_shape=(num_pair_cells, pair_packed.shape[-1]),
            mask_shape=None if mask_values is None else tuple(mask_values.shape),
            num_heads=num_heads,
        )
    output = _pair_weighted_average_packed(
        msa_values,
        msa_norm_weight,
        msa_norm_bias,
        logits,
        mask_values,
        value_weight,
        gate_weight,
        output_weight,
        msa_sizes,
        *device_metadata,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        msa_order,
        groups,
        None if msa_packed.ndim == 2 else list(msa_packed.shape),
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    return msa.packed_like(output.permute(restore_axes) if restore_axes else output)


def _rectangular_pair_operands(
    msa: NestedTensor, pair: NestedTensor, mask: NestedTensor | None
) -> tuple[Tensor, Tensor | None]:
    if not pair.ragged_dims and (mask is None or not mask.ragged_dims):
        return rectangular_values(pair), None if mask is None else rectangular_values(mask)
    prefix_rank = msa.dim() - 4
    if prefix_rank < 0 or pair.dim() != msa.dim() or (mask is not None and mask.dim() != msa.dim() - 1):
        raise ValueError("nested MSA, pair, and pair_mask require matching static prefixes and token axes")
    _validated_msa_element_sizes(msa, pair, mask)
    tokens = msa.shape[-2]
    token_axes = (prefix_rank, prefix_rank + 1)
    pair_values = _fixed_square_values(pair, tokens, token_axes)
    mask_values = None if mask is None else _fixed_square_values(mask, tokens, token_axes)
    return pair_values, mask_values


def _validated_msa_element_sizes(msa: NestedTensor, pair: NestedTensor, mask: NestedTensor | None) -> Tensor:
    msa_sizes = msa.element_sizes(dtype=torch.int64)[:, -3:]
    pair_sizes = pair.element_sizes(dtype=torch.int64)[:, -3:]
    mask_sizes = None if mask is None else mask.element_sizes(dtype=torch.int64)[:, -2:]
    validation = _check_pair_weighted_average_nested_metadata(msa_sizes, pair_sizes, mask_sizes)
    if is_compiling():
        assert validation is not None
        torch._assert_async(validation, "invalid nested pair weighted average metadata")
    return msa_sizes


def _check_pair_weighted_average_nested_metadata(
    msa_sizes: Tensor, pair_sizes: Tensor, mask_sizes: Tensor | None
) -> Tensor | None:
    if not plain_tensor_call(msa_sizes, pair_sizes, mask_sizes):
        return _validate_pair_weighted_average_nested_metadata(msa_sizes, pair_sizes, mask_sizes)
    msa = _size_rows("msa", msa_sizes, 3)
    pair = _size_rows("pair", pair_sizes, 3)
    if len(pair) != len(msa):
        raise ValueError("pair_weighted_average nested msa and pair batches must match")
    if any(row[2] != msa[0][2] for row in msa):
        raise ValueError("pair_weighted_average requires one static msa channel size across nested samples")
    if any(row[2] != pair[0][2] for row in pair):
        raise ValueError("pair_weighted_average requires one static pair channel size across nested samples")
    if any(row[0] != row[1] for row in pair):
        raise ValueError("pair_weighted_average nested pair elements must be square over token dimensions")
    if any(a[1] != b[0] for a, b in zip(msa, pair, strict=True)):
        raise ValueError("pair_weighted_average nested msa and pair must match N for every sample")
    if mask_sizes is not None:
        mask = _size_rows("pair_mask", mask_sizes, 2)
        if len(mask) != len(msa):
            raise ValueError("pair_weighted_average nested pair_mask batch must match msa and pair")
        if any(a != b[:2] for a, b in zip(mask, pair, strict=True)):
            raise ValueError("pair_weighted_average nested pair_mask must match pair token sizes per sample")
    return None


def _require_size_matrix(name: str, sizes: Tensor, rank: int) -> None:
    if sizes.device.type != "cpu" or sizes.dtype is not torch.int64 or sizes.dim() != 2:
        raise ValueError(f"pair_weighted_average {name} element_sizes must be a two-dimensional CPU int64 tensor")
    if sizes.shape[1] != rank:
        raise ValueError(
            f"pair_weighted_average {name} elements must have rank {rank}; got element_sizes shape {tuple(sizes.shape)}"
        )


def _require_sizes(name: str, sizes: Tensor, rank: int) -> None:
    _require_size_matrix(name, sizes, rank)
    if bool(torch.any(sizes < 0)):
        raise ValueError(f"pair_weighted_average {name} element sizes must be nonnegative")


_PAIR_WEIGHTED_AVERAGE_NESTED_METADATA_SCHEMA = "(Tensor msa_sizes, Tensor pair_sizes, Tensor? mask_sizes) -> Tensor"


@torch.library.custom_op(
    "oops::_validate_pair_weighted_average_nested_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_PAIR_WEIGHTED_AVERAGE_NESTED_METADATA_SCHEMA,
)
def _validate_pair_weighted_average_nested_metadata(
    msa_sizes: Tensor,
    pair_sizes: Tensor,
    mask_sizes: Tensor | None,
) -> Tensor:
    _require_sizes("msa", msa_sizes, 3)
    _require_sizes("pair", pair_sizes, 3)
    if pair_sizes.shape[0] != msa_sizes.shape[0]:
        raise ValueError("pair_weighted_average nested msa and pair batches must match")
    if not bool(torch.all(msa_sizes[1:, 2] == msa_sizes[:-1, 2])):
        raise ValueError("pair_weighted_average requires one static msa channel size across nested samples")
    if not bool(torch.all(pair_sizes[1:, 2] == pair_sizes[:-1, 2])):
        raise ValueError("pair_weighted_average requires one static pair channel size across nested samples")

    pair_square = pair_sizes[:, 0] == pair_sizes[:, 1]
    if not bool(torch.all(pair_square)):
        raise ValueError("pair_weighted_average nested pair elements must be square over token dimensions")
    if not torch.equal(msa_sizes[:, 1], pair_sizes[:, 0]):
        raise ValueError("pair_weighted_average nested msa and pair must match N for every sample")

    if mask_sizes is not None:
        _require_sizes("pair_mask", mask_sizes, 2)
        if mask_sizes.shape[0] != msa_sizes.shape[0]:
            raise ValueError("pair_weighted_average nested pair_mask batch must match msa and pair")
        if not torch.equal(mask_sizes, pair_sizes[:, :2]):
            raise ValueError("pair_weighted_average nested pair_mask must match pair token sizes per sample")

    return torch.ones((), dtype=torch.bool)


@torch.library.register_fake(_validate_pair_weighted_average_nested_metadata)
def _validate_pair_weighted_average_nested_metadata_fake(
    msa_sizes: Tensor,
    pair_sizes: Tensor,
    mask_sizes: Tensor | None,
) -> Tensor:
    del pair_sizes, mask_sizes
    return torch.empty((), device=msa_sizes.device, dtype=torch.bool)


def _size_rows(name: str, sizes: Tensor, rank: int) -> tuple[tuple[int, ...], ...]:
    _require_size_matrix(name, sizes, rank)
    rows = tuple(tuple(row) for row in sizes.tolist())
    if any(value < 0 for row in rows for value in row):
        raise ValueError(f"pair_weighted_average {name} element sizes must be nonnegative")
    return rows
