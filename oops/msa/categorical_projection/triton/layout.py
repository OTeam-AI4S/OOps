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

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import CUDA_MAX_GRID_X, compact_shape, cuda_device_context, plain_tensor_call, restore_compact_view


@triton.jit
def _packed_feature_indices(
    element_sizes,
    token_offsets,
    feature_offsets,
    output,
    rows,
    samples,
    search_steps,
    token_scale,
    feature_scale,
    token_order: tl.constexpr,
    feature_order: tl.constexpr,
    feature_to_token: tl.constexpr,
    feature_position: tl.constexpr,
    block: tl.constexpr,
):
    for start in range(tl.program_id(0).to(tl.int64) * block, rows, tl.num_programs(0).to(tl.int64) * block):
        row = start + tl.arange(0, block)
        live = row < rows
        lower = tl.full((block,), 0, tl.int64)
        upper = tl.full((block,), samples, tl.int64)
        for _ in range(search_steps):
            middle = lower + (upper - lower) // 2
            active = live & (lower < upper)
            end = tl.load(token_offsets + middle + 1, mask=active, other=0) * token_scale
            above = row >= end
            lower = tl.where(active & above, middle + 1, lower)
            upper = tl.where(active & ~above, middle, upper)

        remaining = row - tl.load(token_offsets + lower, mask=live, other=0) * token_scale
        sizes = element_sizes + lower * len(feature_order)
        widths = ()  # type: tuple
        coordinates = ()  # type: tuple
        for position in tl.static_range(len(token_order) - 1, -1, -1):
            width = tl.load(sizes + token_order[position], mask=live, other=1)
            coordinates = (remaining % width,) + coordinates
            widths = (width,) + widths
            remaining //= width

        index = tl.full((block,), 0, tl.int64)
        feature_stride = tl.full((block,), 1, tl.int64)
        for position in tl.static_range(len(feature_order)):
            if position == feature_position:
                index *= 2
            else:
                width = widths[feature_to_token[position]]
                index = index * width + coordinates[feature_to_token[position]]
                if position > feature_position:
                    feature_stride *= width
        index += tl.load(feature_offsets + lower, mask=live, other=0) * feature_scale

        if feature_position == len(token_order):
            tl.store(output + row, index // 2, mask=live)
        else:
            tl.store(output + 2 * row, index, mask=live)
            tl.store(output + 2 * row + 1, index + feature_stride, mask=live)


def _run_packed_continuous_alignment(
    features: Tensor,
    element_sizes: Tensor,
    token_offsets: Tensor,
    feature_offsets: Tensor,
    shape: list[int],
    live: int,
    token_scale: int,
    feature_scale: int,
    token_order: list[int],
    feature_order: list[int],
) -> tuple[Tensor, Tensor]:
    rows = prod(shape[:-1]) * live
    feature_axis = len(token_order)
    feature_position = feature_order.index(feature_axis)
    stride = 1 if feature_position == feature_axis else 2
    indices = torch.empty(rows * stride, device=features.device, dtype=torch.int64)
    if rows == 0:
        # The projection does not read aligned features on an empty domain.
        return torch.empty((1,) * len(shape), device=features.device, dtype=features.dtype), indices
    samples = token_offsets.numel() - 1
    feature_to_token = tuple(-1 if axis == feature_axis else token_order.index(axis) for axis in feature_order)
    block = 128
    with cuda_device_context(element_sizes.device):
        _packed_feature_indices[(min(triton.cdiv(rows, block), CUDA_MAX_GRID_X),)](
            element_sizes.contiguous(),
            token_offsets.contiguous(),
            feature_offsets.contiguous(),
            indices,
            rows,
            samples,
            samples.bit_length(),
            token_scale,
            feature_scale,
            tuple(token_order),
            tuple(feature_order),
            feature_to_token,
            feature_position,
            block,
            num_warps=4,
        )
    features = features.resolve_neg()
    flat = features.reshape(-1, 2) if stride == 1 else features.reshape(-1)
    return flat.index_select(0, indices).reshape(shape), indices


_align_packed_continuous = torch.library.custom_op(
    "oops::_align_categorical_continuous",
    _run_packed_continuous_alignment,
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor features, Tensor element_sizes, Tensor token_offsets, Tensor feature_offsets, "
        "SymInt[] shape, SymInt live, SymInt token_scale, SymInt feature_scale, "
        "int[] token_order, int[] feature_order) -> (Tensor, Tensor)"
    ),
)


def _align_continuous_features(
    features: Tensor,
    element_sizes: Tensor,
    token_offsets: Tensor,
    feature_offsets: Tensor,
    shape: list[int],
    live: int,
    token_scale: int,
    feature_scale: int,
    token_order: list[int],
    feature_order: list[int],
) -> Tensor:
    align = _run_packed_continuous_alignment if plain_tensor_call(features) and live == 1 else _align_packed_continuous
    return align(
        features,
        element_sizes,
        token_offsets,
        feature_offsets,
        shape,
        live,
        token_scale,
        feature_scale,
        token_order,
        feature_order,
    )[0]


@_align_packed_continuous.register_fake
def _align_packed_continuous_fake(
    features: Tensor,
    element_sizes: Tensor,
    token_offsets: Tensor,
    feature_offsets: Tensor,
    shape: list[int],
    live: int,
    token_scale: int,
    feature_scale: int,
    token_order: list[int],
    feature_order: list[int],
) -> tuple[Tensor, Tensor]:
    del element_sizes, token_offsets, feature_offsets, token_scale, feature_scale
    stride = 1 if feature_order[-1] == len(token_order) else 2
    indices = torch.empty(prod(shape[:-1]) * stride * live, device=features.device, dtype=torch.int64)
    aligned = torch.empty(compact_shape(tuple(shape), live), device=features.device, dtype=features.dtype)
    return aligned, indices


@torch.library.custom_op(
    "oops::_align_categorical_continuous_backward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor upstream, Tensor indices, SymInt[] shape, bool indexed_rows) -> Tensor",
)
def _align_packed_continuous_backward(
    upstream: Tensor, indices: Tensor, shape: list[int], indexed_rows: bool
) -> Tensor:
    if indices.numel() == 0:
        return torch.zeros((1,) * len(shape), device=upstream.device, dtype=upstream.dtype)
    flat_shape = (prod(shape) // 2, 2) if indexed_rows else (prod(shape),)
    result = torch.empty(flat_shape, device=upstream.device, dtype=upstream.dtype)
    # Matching layouts form a permutation of the logical feature cells.
    return result.index_copy_(0, indices, upstream.reshape(flat_shape)).reshape(shape)


@_align_packed_continuous_backward.register_fake
def _align_packed_continuous_backward_fake(upstream, indices, shape, indexed_rows):
    return torch.empty(
        compact_shape(tuple(shape), torch.sym_min(1, indices.numel())),
        device=upstream.device,
        dtype=upstream.dtype,
    )


def _align_setup(ctx, inputs, output):
    features, _, _, _, _, _, _, _, token_order, feature_order = inputs
    _, indices = output
    ctx.input_shape = tuple(features.shape)
    ctx.indexed_rows = feature_order[-1] == len(token_order)
    ctx.mark_non_differentiable(indices)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(indices)


def _align_backward(ctx, upstream, grad_indices):
    if upstream is None:
        return (None,) * 10
    (indices,) = ctx.saved_tensors
    live = torch.sym_min(1, indices.numel())
    gradient = _align_packed_continuous_backward(upstream, indices, list(ctx.input_shape), ctx.indexed_rows)
    if not statically_known_true(live == 1):
        gradient = restore_compact_view(gradient, ctx.input_shape, live)
    return gradient, None, None, None, None, None, None, None, None, None


_align_packed_continuous.register_autograd(_align_backward, setup_context=_align_setup)
_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_align_categorical_continuous", torch.library.fallthrough_kernel)
