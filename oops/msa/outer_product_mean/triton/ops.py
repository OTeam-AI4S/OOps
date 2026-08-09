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
from torch import Tensor

from oops.runtime import empty_contiguous, is_tracing, needs_grad, require_shape

from . import generic


def segmented_outer_product_mean(
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_offsets_cpu: Tensor,
    msa_sizes_cpu: Tensor,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    static_prefix: list[int],
) -> Tensor:
    concrete_inference = not is_tracing(left) and not needs_grad(left, right, mask, weight, bias)
    if concrete_inference:
        output = generic._forward(
            left,
            right,
            mask,
            weight,
            bias,
            msa_sizes_cpu,
            pair_offsets_cpu,
            input_precision,
            projection_precision,
            count_precision,
            native_matmul_state,
            divide_before_projection,
            denominator_eps,
            clamp_denominator,
        )
        return _packed_pair_output(output, static_prefix)

    return _segmented_outer_product_mean_forward(
        left,
        right,
        mask,
        weight,
        bias,
        pair_offsets_cpu,
        msa_sizes_cpu,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
        static_prefix,
    )


def _packed_pair_output(output: Tensor, static_prefix: list[int]) -> Tensor:
    if not static_prefix:
        return output
    pair_rows, remainder = divmod(output.shape[0], prod(static_prefix))
    require_shape(remainder == 0, "outer_product_mean output must preserve all static groups")
    return output.view(*static_prefix, pair_rows, output.shape[-1]).movedim(-2, 0)


_SEGMENTED_OUTER_PRODUCT_MEAN_SCHEMA = (
    "(Tensor left, Tensor right, Tensor mask, Tensor weight, Tensor? bias, "
    "Tensor pair_offsets_cpu, "
    "Tensor msa_sizes_cpu, str input_precision, str projection_precision, str count_precision, "
    "int native_matmul_state, bool divide_before_projection, float denominator_eps, bool clamp_denominator, "
    "SymInt[] static_prefix) -> Tensor"
)


@torch.library.custom_op(
    "oops::_segmented_outer_product_mean_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_SEGMENTED_OUTER_PRODUCT_MEAN_SCHEMA,
)
def _segmented_outer_product_mean_forward(
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_offsets_cpu: Tensor,
    msa_sizes_cpu: Tensor,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    static_prefix: list[int],
) -> Tensor:
    output = generic._forward(
        left,
        right,
        mask,
        weight,
        bias,
        msa_sizes_cpu,
        pair_offsets_cpu,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
    )
    return _packed_pair_output(output, static_prefix)


@torch.library.register_fake(_segmented_outer_product_mean_forward)
def _segmented_outer_product_mean_forward_fake(
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_offsets_cpu: Tensor,
    msa_sizes_cpu: Tensor,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    static_prefix: list[int],
) -> Tensor:
    del (
        right,
        mask,
        bias,
        pair_offsets_cpu,
        msa_sizes_cpu,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
    )
    pair_rows = torch.library.get_ctx().new_dynamic_size(min=0)
    output = empty_contiguous((*static_prefix, pair_rows, weight.shape[0]), device=left.device, dtype=weight.dtype)
    return output.movedim(-2, 0) if static_prefix else output


def _segmented_outer_product_mean_setup_context(ctx, inputs, output) -> None:
    del output
    (
        left,
        right,
        mask,
        weight,
        bias,
        pair_offsets_cpu,
        msa_sizes_cpu,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
        _static_prefix,
    ) = inputs
    need_left, need_right, need_mask, need_weight, need_bias = ctx.needs_input_grad[:5]
    ctx.need_left = need_left
    ctx.need_right = need_right
    ctx.need_mask = need_mask
    ctx.need_weight = need_weight
    ctx.need_bias = need_bias
    ctx.has_bias = bias is not None
    ctx.total_msa_rows = left.shape[0]
    ctx.hidden_channels = left.shape[1]
    ctx.output_channels = weight.shape[0]
    bias_only = need_bias and not (need_left or need_right or need_mask or need_weight) and divide_before_projection
    ctx.bias_only = bias_only
    save_left = need_right or need_weight or need_mask
    save_right = need_left or need_weight or need_mask
    save_weight = need_left or need_right or need_mask
    save_bias = need_mask and not divide_before_projection and bias is not None
    ctx.save_left = save_left
    ctx.save_right = save_right
    ctx.save_weight = save_weight
    ctx.save_bias = save_bias
    anchor = left.new_empty((0,))
    if bias_only:
        ctx.save_for_backward(anchor)
    else:
        saved = [
            anchor,
            mask,
            msa_sizes_cpu,
            pair_offsets_cpu,
        ]
        if save_left:
            saved.append(left)
        if save_right:
            saved.append(right)
        if save_weight:
            saved.append(weight)
        if save_bias:
            assert bias is not None
            saved.append(bias)
        ctx.save_for_backward(*saved)
    ctx.input_precision = input_precision
    ctx.projection_precision = projection_precision
    ctx.count_precision = count_precision
    ctx.native_matmul_state = native_matmul_state
    ctx.divide_before_projection = divide_before_projection
    ctx.denominator_eps = denominator_eps
    ctx.clamp_denominator = clamp_denominator


def _segmented_outer_product_mean_autograd_backward(ctx, upstream: Tensor):
    saved = iter(ctx.saved_tensors)
    anchor = next(saved)
    if ctx.bias_only:
        mask = msa_sizes = pair_offsets_cpu = anchor
        left = right = weight = anchor
        bias = None
    else:
        mask = next(saved)
        msa_sizes = next(saved)
        pair_offsets_cpu = next(saved)
        left = next(saved) if ctx.save_left else anchor
        right = next(saved) if ctx.save_right else anchor
        weight = next(saved) if ctx.save_weight else anchor
        bias = next(saved) if ctx.save_bias else None
    grads = _segmented_outer_product_mean_backward(
        upstream,
        left,
        right,
        mask,
        weight,
        bias,
        msa_sizes,
        pair_offsets_cpu,
        anchor,
        ctx.total_msa_rows,
        ctx.hidden_channels,
        ctx.output_channels,
        ctx.has_bias,
        ctx.input_precision,
        ctx.projection_precision,
        ctx.count_precision,
        ctx.native_matmul_state,
        ctx.divide_before_projection,
        ctx.denominator_eps,
        ctx.clamp_denominator,
        ctx.bias_only,
        ctx.need_left,
        ctx.need_right,
        ctx.need_mask,
        ctx.need_weight,
        ctx.need_bias and ctx.has_bias,
    )
    return (*grads, *((None,) * 10))


torch.library.register_autograd(
    _segmented_outer_product_mean_forward,
    _segmented_outer_product_mean_autograd_backward,
    setup_context=_segmented_outer_product_mean_setup_context,
)


_SEGMENTED_OUTER_PRODUCT_MEAN_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor left, Tensor right, Tensor mask, Tensor weight, Tensor? bias, "
    "Tensor msa_sizes_cpu, Tensor pair_offsets_cpu, Tensor anchor, SymInt total_msa_rows, "
    "SymInt hidden_channels, SymInt output_channels, bool has_bias, str input_precision, "
    "str projection_precision, str count_precision, int native_matmul_state, bool divide_before_projection, "
    "float denominator_eps, bool clamp_denominator, bool bias_only, bool need_left, bool need_right, "
    "bool need_mask, bool need_weight, bool need_bias) -> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_segmented_outer_product_mean_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_SEGMENTED_OUTER_PRODUCT_MEAN_BACKWARD_SCHEMA,
)
def _segmented_outer_product_mean_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    msa_sizes_cpu: Tensor,
    pair_offsets_cpu: Tensor,
    anchor: Tensor,
    total_msa_rows: int,
    hidden_channels: int,
    output_channels: int,
    has_bias: bool,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    bias_only: bool,
    need_left: bool,
    need_right: bool,
    need_mask: bool,
    need_weight: bool,
    need_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if not bias_only and upstream.ndim > 2:
        upstream = upstream.movedim(0, -2).flatten(0, -2)
    return generic._backward(
        upstream,
        left,
        right,
        mask,
        weight,
        bias,
        msa_sizes_cpu,
        pair_offsets_cpu,
        anchor,
        total_msa_rows,
        hidden_channels,
        output_channels,
        has_bias,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
        bias_only,
        need_left,
        need_right,
        need_mask,
        need_weight,
        need_bias,
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_segmented_outer_product_mean_backward", torch.library.fallthrough_kernel)


@torch.library.register_fake(_segmented_outer_product_mean_backward)
def _segmented_outer_product_mean_backward_fake(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    msa_sizes_cpu: Tensor,
    pair_offsets_cpu: Tensor,
    anchor: Tensor,
    total_msa_rows: int,
    hidden_channels: int,
    output_channels: int,
    has_bias: bool,
    input_precision: str,
    projection_precision: str,
    count_precision: str,
    native_matmul_state: int,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
    bias_only: bool,
    need_left: bool,
    need_right: bool,
    need_mask: bool,
    need_weight: bool,
    need_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del (
        left,
        right,
        weight,
        bias,
        msa_sizes_cpu,
        pair_offsets_cpu,
        input_precision,
        projection_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        denominator_eps,
        clamp_denominator,
        bias_only,
    )
    return (
        anchor.new_empty((total_msa_rows, hidden_channels)) if need_left else None,
        anchor.new_empty((total_msa_rows, hidden_channels)) if need_right else None,
        torch.empty_like(mask) if need_mask else None,
        upstream.new_empty((output_channels, hidden_channels * hidden_channels)) if need_weight else None,
        upstream.new_empty((output_channels,)) if need_bias and has_bias else None,
    )
