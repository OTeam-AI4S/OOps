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

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor

from oops.runtime import (
    autograd_function_active,
    compact_shape,
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
    is_tracing,
    native_matmul_fp16_accumulation_enabled,
    needs_grad,
    restore_compact_view,
    triton_dot_precision,
)

from . import triton as _triton
from .native import _native_segmented_factorized_linear_backward, _native_segmented_factorized_linear_jvp
from .precision import (
    _pair_weight,
    _require_factorized_linear_native_matmul_state,
)
from .triton.schedule import (
    SegmentedFactorizedLinearExecutionPlan,
    SegmentedFactorizedLinearProblem,
)

_EagerPlan = SegmentedFactorizedLinearExecutionPlan


def _layout_values(values: Tensor, axes: list[int]) -> Tensor:
    return values.permute(axes) if axes else values


def _layout_shape(values: Tensor, axes: Sequence[int]) -> tuple[int, ...]:
    return tuple(values.shape[axis] for axis in axes) if axes else tuple(values.shape)


def _restore_gradient_layout(gradient: Tensor | None, axes: list[int]) -> Tensor | None:
    if gradient is None or not axes:
        return gradient
    return gradient.permute(tuple(axes.index(axis) for axis in range(len(axes))))


_NESTED_FORWARD_SCHEMA = (
    "(Tensor pair_features, Tensor token_features, Tensor weight, Tensor? bias, "
    "Tensor token_offsets, Tensor pair_offsets, SymInt pair_prefix_size, str input_precision, "
    "int native_matmul_state, bool guard_native_matmul_state, ScalarType? prepared_dtype, "
    "int pair_packed_dims, int token_packed_dims, bool reverse_tokens, int[] pair_axes, int[] token_axes) -> Tensor"
)


@torch.library.custom_op(
    "oops::_segmented_factorized_linear_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_NESTED_FORWARD_SCHEMA,
)
def _segmented_factorized_linear_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
    pair_packed_dims: int,
    token_packed_dims: int,
    reverse_tokens: bool,
    pair_axes: list[int],
    token_axes: list[int],
) -> Tensor:
    return _triton.run_segmented_factorized_linear_forward(
        _layout_values(pair_features, pair_axes),
        _layout_values(token_features, token_axes),
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        guard_native_matmul_state=guard_native_matmul_state,
        prepared_dtype=prepared_dtype,
        pair_packed_dims=pair_packed_dims,
        token_packed_dims=token_packed_dims,
        reverse_tokens=reverse_tokens,
    )


@torch.library.register_fake(_segmented_factorized_linear_forward)
def _segmented_factorized_linear_forward_fake(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
    pair_packed_dims: int,
    token_packed_dims: int,
    reverse_tokens: bool,
    pair_axes: list[int],
    token_axes: list[int],
) -> Tensor:
    del (
        token_features,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        guard_native_matmul_state,
        token_packed_dims,
        reverse_tokens,
        token_axes,
    )
    pair_shape = _layout_shape(pair_features, pair_axes)
    rows = prod(pair_shape[:pair_packed_dims])
    shape = (rows, *pair_shape[pair_packed_dims:-1], weight.shape[0])
    return empty_contiguous(
        shape,
        device=pair_features.device,
        dtype=pair_features.dtype if prepared_dtype is None else prepared_dtype,
    )


def _segmented_factorized_linear_backward_impl(
    upstream: Tensor,
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    anchor: Tensor,
    *,
    pair_size: int,
    token_rows: int,
    token_size: int,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    has_bias: bool,
    needs: tuple[bool, bool, bool, bool],
    dtypes: tuple[torch.dtype, ...] = (),
    source_pair_shape: tuple[int, ...] = (),
    source_token_shape: tuple[int, ...] = (),
    reverse_tokens: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del input_precision
    channels = upstream.shape[-1]
    static_prefix = upstream.shape[1:-1]
    groups = prod(static_prefix)
    compute_dtype, pair_dtype, token_dtype, weight_dtype, bias_dtype = dtypes or (anchor.dtype,) * 5
    pair_shape = source_pair_shape or (*upstream.shape[:-1], pair_size)
    token_shape = source_token_shape or (token_rows, *static_prefix, token_size)
    needs_pair, needs_token, needs_weight, needs_bias = needs
    want_bias = has_bias and needs_bias
    if upstream.numel() == 0:
        live = int(not dtypes)
        shapes = pair_shape, token_shape, (channels, pair_size + 2 * token_size), (channels,)
        gradient_dtypes = pair_dtype, token_dtype, weight_dtype, bias_dtype
        requested = needs_pair, needs_token, needs_weight, want_bias
        grads = tuple(
            anchor.new_zeros(compact_shape(shape, live), dtype=dtype) if needed else None
            for shape, dtype, needed in zip(shapes, gradient_dtypes, requested, strict=True)
        )
        return grads[0], grads[1], grads[2], grads[3]

    dot_precision = triton_dot_precision(compute_dtype, None, native_matmul_state)
    fp16_accumulation = compute_dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)

    grad_left = grad_right = None
    if needs_token or needs_weight:
        problem = SegmentedFactorizedLinearProblem(
            num_samples=token_offsets.shape[0] - 1,
            total_pair_rows=upstream.shape[0] * groups,
            total_token_rows=token_rows * groups,
            pair_channels=pair_size,
            token_channels=token_size,
            output_channels=channels,
            dtype=compute_dtype,
            input_precision=dot_precision,
            groups=groups,
        )
        grad_left, grad_right, grad_left_fp32 = _triton.segmented_factorized_linear_token_reduce(
            upstream,
            token_offsets,
            pair_offsets,
            problem,
            compute_dtype,
            need_bias_fp32=want_bias,
        )
        grad_bias = (
            _triton.factorized_linear_grad_bias(
                grad_left_fp32,
                compute_dtype,
                bias_dtype,
                source_is_fp32_partial=True,
            )
            if want_bias and grad_left_fp32 is not None
            else None
        )
        del grad_left_fp32
    else:
        grad_bias = _triton.factorized_linear_grad_bias(upstream, compute_dtype, bias_dtype) if want_bias else None

    grad_pair = None
    if needs_pair:
        grad_pair = _triton.factorized_linear_grad_pair(
            upstream,
            weight,
            pair_shape,
            token_size,
            pair_prefix_size,
            compute_dtype,
            pair_dtype,
            input_precision=dot_precision,
            fp16_accumulation=fp16_accumulation,
        )

    grad_token = None
    if needs_token:
        assert grad_left is not None and grad_right is not None
        grad_token = _triton.factorized_linear_grad_token(
            grad_left,
            grad_right,
            weight,
            token_shape,
            pair_prefix_size,
            compute_dtype,
            token_dtype,
            input_precision=dot_precision,
            fp16_accumulation=fp16_accumulation,
            reverse_tokens=reverse_tokens,
        )

    grad_weight = None
    if needs_weight:
        assert grad_left is not None and grad_right is not None
        grad_weight = _triton.factorized_linear_grad_weight(
            upstream,
            pair_features,
            token_features,
            grad_left,
            grad_right,
            pair_prefix_size,
            compute_dtype,
            weight_dtype,
            input_precision=dot_precision,
            fp16_accumulation=fp16_accumulation,
            reverse_tokens=reverse_tokens,
        )

    return grad_pair, grad_token, grad_weight, grad_bias


_NESTED_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor pair_features, Tensor token_features, Tensor weight, "
    "Tensor token_offsets, Tensor pair_offsets, Tensor anchor, SymInt pair_size, "
    "SymInt token_rows, SymInt token_size, SymInt pair_prefix_size, str input_precision, "
    "bool has_bias, bool need_pair, bool need_token, bool need_weight, bool need_bias, "
    "int native_matmul_state, ScalarType[] dtypes, SymInt[] source_pair_shape, SymInt[] source_token_shape, "
    "bool reverse_tokens, int[] pair_axes, int[] token_axes)"
    " -> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_segmented_factorized_linear_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_NESTED_BACKWARD_SCHEMA,
)
def _segmented_factorized_linear_backward(
    upstream: Tensor,
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    anchor: Tensor,
    pair_size: int,
    token_rows: int,
    token_size: int,
    pair_prefix_size: int,
    input_precision: str,
    has_bias: bool,
    need_pair: bool,
    need_token: bool,
    need_weight: bool,
    need_bias: bool,
    native_matmul_state: int,
    dtypes: list[torch.dtype],
    source_pair_shape: list[int],
    source_token_shape: list[int],
    reverse_tokens: bool,
    pair_axes: list[int],
    token_axes: list[int],
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    _require_factorized_linear_native_matmul_state(native_matmul_state)
    if need_weight:
        pair_features = _layout_values(pair_features, pair_axes)
        token_features = _layout_values(token_features, token_axes)
    return _segmented_factorized_linear_backward_impl(
        upstream,
        pair_features,
        token_features,
        weight,
        token_offsets,
        pair_offsets,
        anchor,
        pair_size=pair_size,
        token_rows=token_rows,
        token_size=token_size,
        pair_prefix_size=pair_prefix_size,
        input_precision=input_precision,
        native_matmul_state=native_matmul_state,
        has_bias=has_bias,
        needs=(need_pair, need_token, need_weight, need_bias),
        dtypes=tuple(dtypes),
        source_pair_shape=tuple(source_pair_shape),
        source_token_shape=tuple(source_token_shape),
        reverse_tokens=reverse_tokens,
    )


@torch.library.register_fake(_segmented_factorized_linear_backward)
def _segmented_factorized_linear_backward_fake(
    upstream: Tensor,
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    anchor: Tensor,
    pair_size: int,
    token_rows: int,
    token_size: int,
    pair_prefix_size: int,
    input_precision: str,
    has_bias: bool,
    need_pair: bool,
    need_token: bool,
    need_weight: bool,
    need_bias: bool,
    native_matmul_state: int,
    dtypes: list[torch.dtype],
    source_pair_shape: list[int],
    source_token_shape: list[int],
    reverse_tokens: bool,
    pair_axes: list[int],
    token_axes: list[int],
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del (
        pair_features,
        token_features,
        weight,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        reverse_tokens,
        pair_axes,
        token_axes,
    )
    _, pair_dtype, token_dtype, weight_dtype, bias_dtype = dtypes or (anchor.dtype,) * 5
    pair_shape = tuple(source_pair_shape) if source_pair_shape else (*upstream.shape[:-1], pair_size)
    token_shape = tuple(source_token_shape) if source_token_shape else (token_rows, *upstream.shape[1:-1], token_size)
    channels = upstream.shape[-1]
    live = torch.sym_min(1, upstream.numel()) if dtypes else 1
    shapes = pair_shape, token_shape, (channels, pair_size + 2 * token_size), (channels,)
    gradient_dtypes = pair_dtype, token_dtype, weight_dtype, bias_dtype
    requested = need_pair, need_token, need_weight, has_bias and need_bias
    grads = tuple(
        anchor.new_empty(compact_shape(shape, live), dtype=dtype) if needed else None
        for shape, dtype, needed in zip(shapes, gradient_dtypes, requested, strict=True)
    )
    return grads[0], grads[1], grads[2], grads[3]


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_segmented_factorized_linear_forward", "_segmented_factorized_linear_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _save_selective_backward_tensors(
    ctx,
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    *,
    pair_axes: Sequence[int] = (),
    token_axes: Sequence[int] = (),
    token_packed_dims: int = 1,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    need_pair, need_token, need_weight, need_bias = ctx.needs_input_grad[:4]
    ctx.need_pair = need_pair
    ctx.need_token = need_token
    ctx.need_weight = need_weight
    ctx.need_bias = need_bias
    pair_shape = _layout_shape(pair_features, pair_axes)
    token_shape = _layout_shape(token_features, token_axes)
    ctx.pair_size = pair_shape[-1]
    ctx.token_rows = prod(token_shape[:token_packed_dims])
    ctx.token_size = token_shape[-1]

    anchor = torch.empty((0,), device=pair_features.device, dtype=pair_features.dtype)
    saved = [anchor]
    if need_weight:
        saved.extend((pair_features, token_features))
    if need_pair or need_token:
        saved.append(weight)
    if need_token or need_weight:
        saved.extend((token_offsets, pair_offsets))
    ctx.save_for_backward(*saved)
    return pair_shape, token_shape


def _unpack_selective_backward_tensors(
    ctx,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    saved = iter(ctx.saved_tensors)
    anchor = next(saved)
    pair_features = token_features = weight = token_offsets = pair_offsets = anchor
    if ctx.need_weight:
        pair_features = next(saved)
        token_features = next(saved)
    if ctx.need_pair or ctx.need_token:
        weight = next(saved)
    if ctx.need_token or ctx.need_weight:
        token_offsets = next(saved)
        pair_offsets = next(saved)
    return pair_features, token_features, weight, token_offsets, pair_offsets, anchor


def _segmented_setup_context(ctx, inputs, output) -> None:
    (
        pair_features,
        token_features,
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        guard_native_matmul_state,
        prepared_dtype,
        pair_packed_dims,
        token_packed_dims,
        reverse_tokens,
        pair_axes,
        token_axes,
    ) = inputs
    pair_shape, token_shape = _save_selective_backward_tensors(
        ctx,
        pair_features,
        token_features,
        weight,
        token_offsets,
        pair_offsets,
        pair_axes=pair_axes,
        token_axes=token_axes,
        token_packed_dims=token_packed_dims,
    )
    ctx.pair_prefix_size = pair_prefix_size
    ctx.input_precision = input_precision
    ctx.has_bias = bias is not None
    ctx.native_matmul_state = native_matmul_state
    ctx.compiled_forward = guard_native_matmul_state
    ctx.source_pair_shape = list(pair_shape) if pair_packed_dims != 1 else []
    ctx.source_token_shape = list(token_shape) if token_packed_dims != 1 else []
    ctx.pair_axes = pair_axes
    ctx.token_axes = token_axes
    ctx.reverse_tokens = reverse_tokens
    bias_dtype = weight.dtype if bias is None else bias.dtype
    ctx.dtypes = (
        [prepared_dtype, pair_features.dtype, token_features.dtype, weight.dtype, bias_dtype]
        if (prepared_dtype is not None)
        else []
    )
    if prepared_dtype is not None:
        ctx.live = torch.sym_min(1, output.numel())
        ctx.gradient_shapes = (
            pair_shape,
            token_shape,
            weight.shape,
            None if bias is None else bias.shape,
        )
    ctx.set_materialize_grads(False)


def _segmented_autograd_backward(ctx, upstream: Tensor):
    saved = _unpack_selective_backward_tensors(ctx)
    needs = (ctx.need_pair, ctx.need_token, ctx.need_weight, ctx.need_bias)
    if ctx.compiled_forward or ctx.dtypes or is_external_fake(upstream):
        gradients = _segmented_factorized_linear_backward(
            upstream,
            *saved,
            ctx.pair_size,
            ctx.token_rows,
            ctx.token_size,
            ctx.pair_prefix_size,
            ctx.input_precision,
            ctx.has_bias,
            *needs,
            ctx.native_matmul_state,
            ctx.dtypes,
            ctx.source_pair_shape,
            ctx.source_token_shape,
            ctx.reverse_tokens,
            ctx.pair_axes,
            ctx.token_axes,
        )
    elif torch.is_grad_enabled() or functorch_transforms_active():
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _native_segmented_factorized_linear_backward(
            upstream,
            *saved,
            pair_size=ctx.pair_size,
            token_rows=ctx.token_rows,
            token_size=ctx.token_size,
            pair_prefix_size=ctx.pair_prefix_size,
            has_bias=ctx.has_bias,
            needs=needs,
            source_pair_shape=ctx.source_pair_shape,
            source_token_shape=ctx.source_token_shape,
            reverse_tokens=ctx.reverse_tokens,
        )
    else:
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _segmented_factorized_linear_backward_impl(
            upstream,
            *saved,
            pair_size=ctx.pair_size,
            token_rows=ctx.token_rows,
            token_size=ctx.token_size,
            pair_prefix_size=ctx.pair_prefix_size,
            input_precision=ctx.input_precision,
            native_matmul_state=ctx.native_matmul_state,
            has_bias=ctx.has_bias,
            needs=needs,
        )
    if ctx.dtypes:
        gradients = tuple(
            None if grad is None else restore_compact_view(grad, shape, ctx.live)
            for grad, shape in zip(gradients, ctx.gradient_shapes, strict=True)
        )
    grad_pair, grad_token, grad_weight, grad_bias = gradients
    return (
        _restore_gradient_layout(grad_pair, ctx.pair_axes),
        _restore_gradient_layout(grad_token, ctx.token_axes),
        grad_weight,
        grad_bias,
        *((None,) * 12),
    )


torch.library.register_autograd(
    "oops::_segmented_factorized_linear_forward",
    _segmented_autograd_backward,
    setup_context=_segmented_setup_context,
)


def _eager_segmented_backward(ctx, upstream: Tensor):
    saved = _unpack_selective_backward_tensors(ctx)
    needs = (ctx.need_pair, ctx.need_token, ctx.need_weight, ctx.need_bias)
    if is_external_fake(upstream):
        gradients = _segmented_factorized_linear_backward(
            upstream,
            *saved,
            ctx.pair_size,
            ctx.token_rows,
            ctx.token_size,
            ctx.pair_prefix_size,
            ctx.input_precision,
            ctx.has_bias,
            *needs,
            ctx.native_matmul_state,
            [],
            [],
            [],
            False,
            [],
            [],
        )
    elif torch.is_grad_enabled() or functorch_transforms_active():
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _native_segmented_factorized_linear_backward(
            upstream,
            *saved,
            pair_size=ctx.pair_size,
            token_rows=ctx.token_rows,
            token_size=ctx.token_size,
            pair_prefix_size=ctx.pair_prefix_size,
            has_bias=ctx.has_bias,
            needs=needs,
        )
    else:
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _segmented_factorized_linear_backward_impl(
            upstream,
            *saved,
            pair_size=ctx.pair_size,
            token_rows=ctx.token_rows,
            token_size=ctx.token_size,
            pair_prefix_size=ctx.pair_prefix_size,
            input_precision=ctx.input_precision,
            native_matmul_state=ctx.native_matmul_state,
            has_bias=ctx.has_bias,
            needs=needs,
        )
    return (*gradients, None, None, None, None, None, None)


class _SegmentedFactorizedLinearReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        pair_features: Tensor,
        token_features: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        token_offsets: Tensor,
        pair_offsets: Tensor,
        pair_prefix_size: int,
        input_precision: str,
        native_matmul_state: int,
        plan: _EagerPlan | None,
    ) -> Tensor:
        return _triton.run_segmented_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            guard_native_matmul_state=False,
            plan=plan,
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        (
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            plan,
        ) = inputs
        del output, plan
        _save_selective_backward_tensors(
            ctx,
            pair_features,
            token_features,
            weight,
            token_offsets,
            pair_offsets,
        )
        ctx.pair_prefix_size = pair_prefix_size
        ctx.input_precision = input_precision
        ctx.has_bias = bias is not None
        ctx.native_matmul_state = native_matmul_state
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, upstream: Tensor):
        return _eager_segmented_backward(ctx, upstream)


class _SegmentedFactorizedLinearJvpFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        pair_features: Tensor,
        token_features: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        token_offsets: Tensor,
        pair_offsets: Tensor,
        pair_prefix_size: int,
        input_precision: str,
        native_matmul_state: int,
        plan: _EagerPlan | None,
    ) -> Tensor:
        return _triton.run_segmented_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            guard_native_matmul_state=False,
            plan=plan,
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        (
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            plan,
        ) = inputs
        del output, plan
        _save_selective_backward_tensors(
            ctx,
            pair_features,
            token_features,
            weight,
            token_offsets,
            pair_offsets,
        )
        ctx.save_for_forward(pair_features, token_features, weight, token_offsets, pair_offsets)
        ctx.pair_prefix_size = pair_prefix_size
        ctx.input_precision = input_precision
        ctx.has_bias = bias is not None
        ctx.native_matmul_state = native_matmul_state
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, upstream: Tensor):
        return _eager_segmented_backward(ctx, upstream)

    @staticmethod
    def jvp(
        ctx,
        grad_pair_features: Tensor | None,
        grad_token_features: Tensor | None,
        grad_weight: Tensor | None,
        grad_bias: Tensor | None,
        grad_token_offsets,
        grad_pair_offsets,
        grad_pair_prefix_size,
        grad_input_precision,
        grad_native_matmul_state,
        grad_plan,
    ) -> Tensor:
        del (
            grad_token_offsets,
            grad_pair_offsets,
            grad_pair_prefix_size,
            grad_input_precision,
            grad_native_matmul_state,
            grad_plan,
        )
        pair_features, token_features, weight, token_offsets, pair_offsets = ctx.saved_tensors
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        if torch.is_grad_enabled() or functorch_transforms_active():
            return _native_segmented_factorized_linear_jvp(
                pair_features,
                token_features,
                weight,
                token_offsets,
                pair_offsets,
                ctx.pair_prefix_size,
                grad_pair_features,
                grad_token_features,
                grad_weight,
                grad_bias,
            )
        prefix = ctx.pair_prefix_size
        token_size = token_features.shape[-1]
        left_end = prefix + token_size
        right_end = left_end + token_size
        channels = weight.shape[0]
        compute_dtype = torch.promote_types(pair_features.dtype, torch.float32)
        if grad_bias is not None and all(
            value is None for value in (grad_pair_features, grad_token_features, grad_weight)
        ):
            bias_tangent = (grad_bias.to(compute_dtype) + 0).to(pair_features.dtype)
            return bias_tangent.expand(*pair_features.shape[:-1], channels).contiguous()
        tangent = torch.zeros(
            (prod(pair_features.shape[:-1]), channels),
            device=pair_features.device,
            dtype=compute_dtype,
        )
        if grad_pair_features is not None:
            tangent = tangent + _triton.factorized_linear_fp32_mm(
                grad_pair_features.flatten(0, -2),
                _pair_weight(weight, prefix, right_end).transpose(0, 1),
            )
        if grad_weight is not None:
            tangent = tangent + _triton.factorized_linear_fp32_mm(
                pair_features.flatten(0, -2),
                _pair_weight(grad_weight, prefix, right_end).transpose(0, 1),
            )

        if grad_token_features is not None or grad_weight is not None:
            num_groups = prod(pair_features.shape[1:-1])

            def token_tangent(start: int, end: int) -> Tensor:
                projected = torch.zeros(
                    (prod(token_features.shape[:-1]), channels),
                    device=pair_features.device,
                    dtype=compute_dtype,
                )
                if grad_token_features is not None:
                    projected = projected + _triton.factorized_linear_fp32_mm(
                        grad_token_features.flatten(0, -2),
                        weight[:, start:end].transpose(0, 1),
                    )
                if grad_weight is not None:
                    projected = projected + _triton.factorized_linear_fp32_mm(
                        token_features.flatten(0, -2),
                        grad_weight[:, start:end].transpose(0, 1),
                    )
                return projected.to(pair_features.dtype).to(compute_dtype)

            left_tangent = token_tangent(prefix, left_end)
            right_tangent = token_tangent(left_end, right_end)
            tangent = _triton.factorized_linear_segmented_tangent_add(
                tangent,
                left_tangent,
                right_tangent,
                token_offsets,
                pair_offsets,
                num_groups,
            )
        if grad_bias is not None:
            tangent = tangent + grad_bias
        return tangent.to(pair_features.dtype).reshape(*pair_features.shape[:-1], channels)


def _segmented_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    eager_plan: _EagerPlan | None,
    *,
    prepared_dtype: torch.dtype | None = None,
    packed_dims: tuple[int, int] = (1, 1),
    reverse_tokens: bool = False,
    pair_axes: tuple[int, ...] = (),
    token_axes: tuple[int, ...] = (),
) -> Tensor:
    if is_tracing(pair_features) or prepared_dtype is not None:
        return _segmented_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            is_compiling(),
            prepared_dtype,
            *packed_dims,
            reverse_tokens,
            list(pair_axes),
            list(token_axes),
        )
    transforms_active = functorch_transforms_active()
    function_active = autograd_function_active(
        pair_features,
        token_features,
        weight,
        bias,
        transforms_active=transforms_active,
    )
    forward_active = forward_mode_active(pair_features, token_features, weight, bias)
    if transforms_active and not function_active:
        return _segmented_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            False,
            None,
            1,
            1,
            False,
            [],
            [],
        )
    function = _SegmentedFactorizedLinearJvpFunction if forward_active else _SegmentedFactorizedLinearReverseFunction
    if function_active or needs_grad(pair_features, token_features, weight, bias):
        return function.apply(
            pair_features,
            token_features,
            weight,
            bias,
            token_offsets,
            pair_offsets,
            pair_prefix_size,
            input_precision,
            native_matmul_state,
            None if transforms_active else eager_plan,
        )
    return _triton.run_segmented_factorized_linear_forward(
        pair_features,
        token_features,
        weight,
        bias,
        token_offsets,
        pair_offsets,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        guard_native_matmul_state=False,
        plan=eager_plan,
    )
