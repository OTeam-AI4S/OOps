# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import require_no_forward_mode, require_same_device, unsupported
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.nested import flatten_packed_prefix, flatten_pair_mask, packed_pair_prefix

from .execution import _execute_layout
from .layout import _check_mask_broadcast
from .native import _canonicalize_nested_triangle_metadata
from .parameters import (
    TriangleMultiplicationBiases,
    TriangleMultiplicationWeights,
    _check_bias_shapes,
    _check_weight_shapes,
)

_OPERATOR = "triangle_multiplication"


def _triangle_multiplication_nested(
    pair: NestedTensor,
    pair_mask: NestedTensor | None,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    input_norm_eps: float,
    output_norm_eps: float,
) -> NestedTensor:
    reference = pair
    levels = packed_pair_prefix(pair, pair.dim() - 4)
    if levels:
        pair = flatten_packed_prefix(pair, levels)
        if pair_mask is not None:
            pair_mask = flatten_pair_mask(pair_mask, reference, pair, levels, 1)
    pair_values = pair.values()
    mask_values = None if pair_mask is None else pair_mask.values()
    require_no_forward_mode(_OPERATOR, pair_values, mask_values, *weights, *biases)
    (
        pair_values,
        mask_values,
        sample_row_offsets,
        packed_rank,
        mask_rank,
        pair_transposed,
        mask_transposed,
        restore_pair_axes,
    ) = _canonical_nested_inputs(pair, pair_mask, weights)
    _check_bias_shapes(pair_values.shape[-1], weights.left_value_weight.shape[0], biases)
    require_same_device(_OPERATOR, pair_values, mask_values, *weights, *biases)

    if pair_transposed:
        # (L R^T)^T = R L^T, with physical axes exchanged on both operands.
        direction = "incoming" if direction == "outgoing" else "outgoing"
        projections = weights.projections
        weights = weights.with_projections((*projections[2:4], *projections[:2], *projections[4:]))
        biases = TriangleMultiplicationBiases(*biases[2:4], *biases[:2], *biases[4:])

    batch = sample_row_offsets.numel() - 1
    width = pair.shape[-2]
    square = (batch, width, width)
    # The validated pair layout bounds each square by width. Only a full
    # rectangular batch can expose both token axes without repacking.
    if statically_known_true(prod(pair_values.shape[:packed_rank]) == batch * width * width):
        pair_values = pair_values.unflatten(0, square[: 4 - packed_rank])
        if mask_values is not None:
            mask_values = mask_values.unflatten(0, square[: 4 - mask_rank])
        packed_output = _execute_rectangular_nested(
            pair,
            pair_mask,
            pair_values,
            mask_values,
            direction,
            weights,
            biases,
            input_norm_eps,
            output_norm_eps,
            transpose=mask_transposed != pair_transposed,
        )
        packed_output = packed_output.flatten(0, 3 - packed_rank)
        if restore_pair_axes is not None:
            packed_output = packed_output.permute(restore_pair_axes)
        return reference.packed_like(packed_output)

    device = pair_values.device
    if statically_known_true(pair_values.numel() == 0):
        # Keep the CPU topology validation in the graph without copying a device table.
        base_row_offsets = sample_row_offsets
    elif needs_capture_safe_copy(pair_values):
        base_row_offsets = copy_cpu_geometry_to_cuda(sample_row_offsets, device)
    elif pair.ragged_dims:
        base_row_offsets = pair.ragged_level_offsets(0, device=pair_values.device, dtype=torch.int64)
    else:
        base_row_offsets = pair.packed_offsets(device=device, dtype=torch.int64) * pair_values.shape[1]
    packed_output = _execute_layout(
        pair_values,
        mask_values,
        direction,
        weights,
        biases,
        input_norm_eps,
        output_norm_eps,
        base_offsets=base_row_offsets,
        packed_rank=packed_rank,
        mask_rank=mask_rank,
        transpose=mask_transposed != pair_transposed,
    )
    if restore_pair_axes is not None:
        packed_output = packed_output.permute(restore_pair_axes)
    return reference.packed_like(packed_output)


def _execute_rectangular_nested(
    pair: NestedTensor,
    pair_mask: NestedTensor | None,
    pair_values: Tensor,
    mask_values: Tensor | None,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    input_norm_eps: float,
    output_norm_eps: float,
    *,
    transpose: bool,
) -> Tensor:
    prefix_rank = pair.dim() - 4
    dense_pair = (
        pair_values.permute(0, *range(3, 3 + prefix_rank), 1, 2, 3 + prefix_rank) if prefix_rank > 0 else pair_values
    )
    dense_mask = None
    if mask_values is not None:
        assert pair_mask is not None
        mask_prefix_rank = pair_mask.dim() - 3
        if transpose:
            mask_values = mask_values.transpose(1, 2)
        dense_mask = (
            mask_values.permute(0, *range(3, 3 + mask_prefix_rank), 1, 2) if mask_prefix_rank > 0 else mask_values
        )
        missing = prefix_rank - mask_prefix_rank
        if missing > 0:
            dense_mask = dense_mask.reshape(dense_mask.shape[0], *((1,) * missing), *dense_mask.shape[1:])
    dense_out = _execute_layout(
        dense_pair,
        dense_mask,
        direction,
        weights,
        biases,
        input_norm_eps,
        output_norm_eps,
    )
    if prefix_rank > 0:
        dense_out = dense_out.permute(0, 1 + prefix_rank, 2 + prefix_rank, *range(1, 1 + prefix_rank), 3 + prefix_rank)
    return dense_out


def _canonical_nested_inputs(
    pair: NestedTensor,
    pair_mask: NestedTensor | None,
    weights: TriangleMultiplicationWeights,
) -> tuple[Tensor, Tensor | None, Tensor, int, int, bool, bool, tuple[int, ...] | None]:
    if pair.dim() < 4:
        raise ValueError(
            "triangle_multiplication nested pair elements must have shape (*prefix, N_i, N_i, pair_size); "
            f"got logical rank {pair.dim()}"
        )
    prefix_rank = pair.dim() - 4
    packed, pair_transposed, restore_pair_axes = _nested_pair_layout(pair, prefix_rank, channels=True)
    packed_rank = packed.dim() - prefix_rank - 1
    _check_weight_shapes(packed.shape[-1], weights)
    pair_positions = prod(packed.shape[:packed_rank])
    prefix_shape = tuple(packed.shape[packed_rank:-1])
    pair_rows, pair_inner, pair_static_width = _nested_square_offsets(pair, packed, packed_rank)

    if pair_mask is None:
        mask_values = None
        mask_transposed = False
        mask_rows = None
        mask_inner = None
        mask_rank = 0
        mask_static_width = 0
        mask_total_positions = 0
    else:
        mask_prefix_rank = pair_mask.dim() - 3
        if not 0 <= mask_prefix_rank <= prefix_rank:
            raise ValueError(
                "triangle_multiplication nested pair_mask elements require two token axes "
                "and a broadcastable static prefix"
            )
        mask_values, mask_transposed, _ = _nested_pair_layout(pair_mask, mask_prefix_rank, channels=False)
        mask_rank = mask_values.dim() - mask_prefix_rank
        mask_total_positions = prod(mask_values.shape[:mask_rank])
        _check_mask_broadcast(
            mask_values.shape[mask_rank:], prefix_shape, "nested pair_mask static prefix must broadcast to the pair"
        )
        mask_rows, mask_inner, mask_static_width = _nested_square_offsets(pair_mask, mask_values, mask_rank)

    validated_row_offsets = _canonicalize_nested_triangle_metadata(
        pair.element_sizes(),
        packed.shape[-1],
        pair_rows,
        pair_inner,
        min(2, packed_rank),
        pair_static_width,
        pair_positions,
        None if pair_mask is None else pair_mask.element_sizes(),
        mask_rows,
        mask_inner,
        min(2, mask_rank),
        mask_static_width,
        mask_total_positions,
    )
    return (
        packed,
        mask_values,
        validated_row_offsets,
        packed_rank,
        mask_rank,
        pair_transposed,
        mask_transposed,
        restore_pair_axes,
    )


def _nested_pair_layout(
    operand: NestedTensor, prefix_rank: int, *, channels: bool
) -> tuple[Tensor, bool, tuple[int, ...] | None]:
    token_dims = (prefix_rank, prefix_rank + 1)
    if any(axis not in token_dims for axis in operand.ragged_dims):
        raise unsupported(
            _OPERATOR, "requires static nested pair prefixes and channels", ragged_dims=operand.ragged_dims
        )
    tail = (*range(prefix_rank), prefix_rank + 2) if channels else tuple(range(prefix_rank))
    order = operand.packed_dim_order
    token_order = tuple(axis for axis in order if axis in token_dims)
    values = operand.values()
    transposed = token_order != token_dims
    if not operand.ragged_dims:
        storage_order = (-1, *order)
        expected = (-1, *token_order, *tail)
    elif values.dim() == len(order) - 1:
        storage_order = (token_order[0], *order[2:])
        expected = (token_order[0], *tail)
    else:
        storage_order = order
        expected = (*token_order, *tail)
    if storage_order == expected:
        return values, transposed, None
    axes = tuple(storage_order.index(axis) for axis in expected)
    return values.permute(axes), transposed, tuple(axes.index(axis) for axis in range(values.dim()))


def _nested_square_offsets(
    operand: NestedTensor, values: Tensor, packed_rank: int
) -> tuple[Tensor, Tensor | None, int]:
    if not operand.ragged_dims:
        return operand.packed_offsets(dtype=torch.int64) * values.shape[1], None, values.shape[2]
    rows = operand.ragged_level_offsets(0, dtype=torch.int64)
    if packed_rank == 1:
        return rows, operand.ragged_level_offsets(1, dtype=torch.int64), 0
    return rows, None, values.shape[1]
