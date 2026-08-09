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

import torch
from torch import Tensor

from oops.runtime import (
    autograd_function_active,
    compact_shape,
    empty_contiguous,
    functorch_transforms_active,
    is_external_fake,
    is_tracing,
    native_matmul_fp16_accumulation_enabled,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import restore_compact_view, triton_dot_precision

from ..native import _native_factorized_linear_backward, _native_factorized_linear_jvp
from ..precision import _pair_weight, _require_factorized_linear_native_matmul_state
from .generic import (
    _run_factorized_linear_forward,
    eager_factorized_linear,
    factorized_linear_fp32_mm,
    factorized_linear_grad_bias,
    factorized_linear_grad_pair,
    factorized_linear_grad_token,
    factorized_linear_grad_weight,
    factorized_linear_token_reduce,
)
from .schedule import FactorizedLinearPlan

_FACTORIZED_LINEAR_FORWARD_SCHEMA = (
    "(Tensor pair_features, Tensor token_features, Tensor weight, Tensor? bias, "
    "SymInt pair_prefix_size, str input_precision, int native_matmul_state, "
    "bool guard_native_matmul_state, ScalarType? prepared_dtype) -> Tensor"
)


@torch.library.custom_op(
    "oops::_factorized_linear_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_FACTORIZED_LINEAR_FORWARD_SCHEMA,
)
def _factorized_linear_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    if guard_native_matmul_state:
        _require_factorized_linear_native_matmul_state(native_matmul_state)
    return _run_factorized_linear_forward(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        input_precision,
        prepared_dtype=prepared_dtype,
    )


def triton_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    graph_execution = is_tracing(pair_features)
    if (
        not graph_execution
        and prepared_dtype is None
        and not tensors_need_grad(pair_features, token_features, weight, bias)
        and not functorch_transforms_active()
        and not autograd_function_active(pair_features, token_features, weight, bias)
    ):
        return _run_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
        )
    return _factorized_linear_forward(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        input_precision,
        native_matmul_state,
        graph_execution,
        prepared_dtype,
    )


@torch.library.register_fake(_factorized_linear_forward)
def _factorized_linear_forward_fake(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    del token_features, bias, pair_prefix_size, input_precision, native_matmul_state, guard_native_matmul_state
    return empty_contiguous(
        (*pair_features.shape[:-1], weight.shape[0]),
        device=pair_features.device,
        dtype=pair_features.dtype if prepared_dtype is None else prepared_dtype,
    )


def _gradient_shapes(upstream: Tensor, pair_size: int, token_size: int) -> tuple[tuple[int, ...], ...]:
    return (
        (*upstream.shape[:-1], pair_size),
        (*upstream.shape[:-2], token_size),
        (upstream.shape[-1], pair_size + 2 * token_size),
    )


def _factorized_linear_backward_impl(
    upstream: Tensor,
    pair_features: Tensor | None,
    token_features: Tensor | None,
    weight: Tensor | None,
    *,
    pair_size: int,
    token_size: int,
    dtypes: Sequence[torch.dtype],
    pair_prefix_size: int,
    native_matmul_state: int,
    has_bias: bool,
    needs: tuple[bool, bool, bool, bool],
    prepared_dtype: torch.dtype | None = None,
    bias_dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    # The VJP crosses the same prepared-weight dtype boundary as native linear.
    shapes = _gradient_shapes(upstream, pair_size, token_size)
    pair_dtype, token_dtype, weight_dtype = dtypes
    need_features = any(needs[:3])
    compute_dtype = prepared_dtype or (weight_dtype if need_features else upstream.dtype)
    resolved_bias_dtype = compute_dtype if bias_dtype is None else bias_dtype
    needs_pair, needs_token, needs_weight, needs_bias = needs
    want_bias = has_bias and needs_bias
    if upstream.numel() == 0:
        live = int(prepared_dtype is None)
        gradients = tuple(
            (torch.zeros(compact_shape(shape, live), device=upstream.device, dtype=dtype) if needed else None)
            for shape, dtype, needed in zip(shapes, dtypes, needs[:3], strict=True)
        )
        grad_bias = (
            torch.zeros(compact_shape((upstream.shape[-1],), live), device=upstream.device, dtype=resolved_bias_dtype)
            if want_bias
            else None
        )
        return gradients[0], gradients[1], gradients[2], grad_bias
    if not need_features:
        grad_bias = factorized_linear_grad_bias(upstream, compute_dtype, resolved_bias_dtype) if want_bias else None
        return None, None, None, grad_bias

    input_precision = triton_dot_precision(compute_dtype, None, native_matmul_state)
    fp16_accumulation = compute_dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)

    grad_left = grad_right = None
    if needs_token or needs_weight:
        grad_left, grad_right, grad_left_fp32 = factorized_linear_token_reduce(
            upstream,
            compute_dtype,
            need_bias_fp32=want_bias,
        )
        grad_bias = (
            factorized_linear_grad_bias(
                grad_left_fp32,
                compute_dtype,
                resolved_bias_dtype,
                source_is_fp32_partial=True,
            )
            if want_bias and grad_left_fp32 is not None
            else None
        )
        del grad_left_fp32
    else:
        grad_bias = factorized_linear_grad_bias(upstream, compute_dtype, resolved_bias_dtype) if want_bias else None

    grad_pair = None
    if needs_pair:
        assert weight is not None
        grad_pair = factorized_linear_grad_pair(
            upstream,
            weight,
            shapes[0],
            token_size,
            pair_prefix_size,
            compute_dtype,
            pair_dtype,
            input_precision=input_precision,
            fp16_accumulation=fp16_accumulation,
        )

    grad_token = None
    if needs_token:
        assert grad_left is not None and grad_right is not None and weight is not None
        grad_token = factorized_linear_grad_token(
            grad_left,
            grad_right,
            weight,
            shapes[1],
            pair_prefix_size,
            compute_dtype,
            token_dtype,
            input_precision=input_precision,
            fp16_accumulation=fp16_accumulation,
        )

    grad_weight = None
    if needs_weight:
        assert grad_left is not None and grad_right is not None
        assert pair_features is not None and token_features is not None
        grad_weight = factorized_linear_grad_weight(
            upstream,
            pair_features,
            token_features,
            grad_left,
            grad_right,
            pair_prefix_size,
            compute_dtype,
            weight_dtype,
            input_precision=input_precision,
            fp16_accumulation=fp16_accumulation,
        )

    return grad_pair, grad_token, grad_weight, grad_bias


_FACTORIZED_LINEAR_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor? pair_features, Tensor? token_features, Tensor? weight,"
    " SymInt pair_size, SymInt token_size, ScalarType[] dtypes, SymInt pair_prefix_size, bool has_bias,"
    " bool need_pair, bool need_token, bool need_weight,"
    " bool need_bias, int native_matmul_state, ScalarType? prepared_dtype, ScalarType? bias_dtype)"
    " -> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_factorized_linear_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_FACTORIZED_LINEAR_BACKWARD_SCHEMA,
)
def _factorized_linear_backward(
    upstream: Tensor,
    pair_features: Tensor | None,
    token_features: Tensor | None,
    weight: Tensor | None,
    pair_size: int,
    token_size: int,
    dtypes: list[torch.dtype],
    pair_prefix_size: int,
    has_bias: bool,
    need_pair: bool,
    need_token: bool,
    need_weight: bool,
    need_bias: bool,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
    bias_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    _require_factorized_linear_native_matmul_state(native_matmul_state)
    return _factorized_linear_backward_impl(
        upstream,
        pair_features,
        token_features,
        weight,
        pair_size=pair_size,
        token_size=token_size,
        dtypes=dtypes,
        pair_prefix_size=pair_prefix_size,
        native_matmul_state=native_matmul_state,
        has_bias=has_bias,
        needs=(need_pair, need_token, need_weight, need_bias),
        prepared_dtype=prepared_dtype,
        bias_dtype=bias_dtype,
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_factorized_linear_forward", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_factorized_linear_backward", torch.library.fallthrough_kernel)


@torch.library.register_fake(_factorized_linear_backward)
def _factorized_linear_backward_fake(
    upstream: Tensor,
    pair_features: Tensor | None,
    token_features: Tensor | None,
    weight: Tensor | None,
    pair_size: int,
    token_size: int,
    dtypes: list[torch.dtype],
    pair_prefix_size: int,
    has_bias: bool,
    need_pair: bool,
    need_token: bool,
    need_weight: bool,
    need_bias: bool,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
    bias_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del pair_features, token_features, weight, pair_prefix_size, native_matmul_state
    live = 1 if prepared_dtype is None else torch.sym_min(1, upstream.numel())
    device = upstream.device
    shapes = _gradient_shapes(upstream, pair_size, token_size)
    gradients = tuple(
        torch.empty(compact_shape(shape, live), device=device, dtype=dtype) if needed else None
        for shape, dtype, needed in zip(shapes, dtypes, (need_pair, need_token, need_weight), strict=True)
    )
    grad_bias = (
        torch.empty(compact_shape((upstream.shape[-1],), live), device=device, dtype=bias_dtype or upstream.dtype)
        if has_bias and need_bias
        else None
    )
    return gradients[0], gradients[1], gradients[2], grad_bias


def _save_factorized_linear_backward(ctx, pair_features, token_features, weight, bias):
    need_pair, need_token, need_weight = ctx.needs_input_grad[:3]
    operands = pair_features, token_features, weight
    ctx.pair_size = pair_features.shape[-1]
    ctx.token_size = token_features.shape[-1]
    ctx.dtypes = tuple(value.dtype for value in operands)
    ctx.save_for_backward(
        pair_features if need_weight else None,
        token_features if need_weight else None,
        weight if need_pair or need_token else None,
    )
    ctx.has_bias = bias is not None
    ctx.set_materialize_grads(False)


def _factorized_linear_setup_context(ctx, inputs, output) -> None:
    (
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        _input_precision,
        native_matmul_state,
        guard_native_matmul_state,
        prepared_dtype,
    ) = inputs
    del output
    _save_factorized_linear_backward(ctx, pair_features, token_features, weight, bias)
    ctx.pair_prefix_size = pair_prefix_size
    ctx.native_matmul_state = native_matmul_state
    ctx.compiled_forward = guard_native_matmul_state
    ctx.prepared_dtype = prepared_dtype
    ctx.bias_dtype = None if bias is None else bias.dtype


def _factorized_linear_autograd_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * len(ctx.needs_input_grad)
    needs = ctx.needs_input_grad[:4]
    pair_features, token_features, weight = ctx.saved_tensors
    if ctx.compiled_forward or ctx.prepared_dtype is not None or is_external_fake(upstream):
        gradients = _factorized_linear_backward(
            upstream,
            pair_features,
            token_features,
            weight,
            ctx.pair_size,
            ctx.token_size,
            list(ctx.dtypes),
            ctx.pair_prefix_size,
            ctx.has_bias,
            *needs,
            ctx.native_matmul_state,
            ctx.prepared_dtype,
            ctx.bias_dtype,
        )
    elif torch.is_grad_enabled() or functorch_transforms_active():
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _native_factorized_linear_backward(
            upstream,
            pair_features,
            token_features,
            weight,
            pair_size=ctx.pair_size,
            token_size=ctx.token_size,
            dtypes=ctx.dtypes,
            pair_prefix_size=ctx.pair_prefix_size,
            has_bias=ctx.has_bias,
            needs=needs,
        )
    else:
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        gradients = _factorized_linear_backward_impl(
            upstream,
            pair_features,
            token_features,
            weight,
            pair_size=ctx.pair_size,
            token_size=ctx.token_size,
            dtypes=ctx.dtypes,
            pair_prefix_size=ctx.pair_prefix_size,
            native_matmul_state=ctx.native_matmul_state,
            has_bias=ctx.has_bias,
            needs=needs,
        )
    if ctx.prepared_dtype is not None:
        live = torch.sym_min(1, upstream.numel())
        shapes = (*_gradient_shapes(upstream, ctx.pair_size, ctx.token_size), (upstream.shape[-1],))
        gradients = tuple(
            None if grad is None else restore_compact_view(grad, shape, live)
            for grad, shape in zip(gradients, shapes, strict=True)
        )
    return (*gradients, None, None, None, None, None)


torch.library.register_autograd(
    "oops::_factorized_linear_forward",
    _factorized_linear_autograd_backward,
    setup_context=_factorized_linear_setup_context,
)


class _FactorizedPairLinear(torch.autograd.Function):

    @staticmethod
    def forward(
        pair_features: Tensor,
        token_features: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        pair_prefix_size: int,
        input_precision: str,
        native_matmul_state: int,
    ) -> Tensor:
        del native_matmul_state
        return _run_factorized_linear_forward(
            pair_features,
            token_features,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
        )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        pair_features, token_features, weight, bias, pair_prefix_size, _input_precision, native_matmul_state = inputs
        del output
        _save_factorized_linear_backward(ctx, pair_features, token_features, weight, bias)
        ctx.save_for_forward(pair_features, token_features, weight)
        ctx.pair_prefix_size = pair_prefix_size
        ctx.native_matmul_state = native_matmul_state

    @staticmethod
    def backward(ctx, upstream: Tensor | None):
        if upstream is None:
            return (None,) * len(ctx.needs_input_grad)
        pair_features, token_features, weight = ctx.saved_tensors
        needs = ctx.needs_input_grad[:4]
        if is_external_fake(upstream):
            gradients = _factorized_linear_backward(
                upstream,
                pair_features,
                token_features,
                weight,
                ctx.pair_size,
                ctx.token_size,
                list(ctx.dtypes),
                ctx.pair_prefix_size,
                ctx.has_bias,
                *needs,
                ctx.native_matmul_state,
                None,
                None,
            )
        elif torch.is_grad_enabled() or functorch_transforms_active():
            _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
            gradients = _native_factorized_linear_backward(
                upstream,
                pair_features,
                token_features,
                weight,
                pair_size=ctx.pair_size,
                token_size=ctx.token_size,
                dtypes=ctx.dtypes,
                pair_prefix_size=ctx.pair_prefix_size,
                has_bias=ctx.has_bias,
                needs=needs,
            )
        else:
            _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
            gradients = _factorized_linear_backward_impl(
                upstream,
                pair_features,
                token_features,
                weight,
                pair_size=ctx.pair_size,
                token_size=ctx.token_size,
                dtypes=ctx.dtypes,
                pair_prefix_size=ctx.pair_prefix_size,
                native_matmul_state=ctx.native_matmul_state,
                has_bias=ctx.has_bias,
                needs=needs,
            )
        return (*gradients, None, None, None)

    @staticmethod
    def jvp(
        ctx,
        grad_pair_features: Tensor | None,
        grad_token_features: Tensor | None,
        grad_weight: Tensor | None,
        grad_bias: Tensor | None,
        grad_pair_prefix_size,
        grad_input_precision,
        grad_native_matmul_state,
    ) -> Tensor:
        del grad_pair_prefix_size, grad_input_precision, grad_native_matmul_state
        pair_features, token_features, weight = ctx.saved_tensors
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        if torch.is_grad_enabled() or functorch_transforms_active():
            return _native_factorized_linear_jvp(
                pair_features,
                token_features,
                weight,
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
        batch, tokens, _, _ = pair_features.shape
        compute_dtype = torch.promote_types(pair_features.dtype, torch.float32)
        if grad_bias is not None and all(
            value is None for value in (grad_pair_features, grad_token_features, grad_weight)
        ):
            bias_tangent = (grad_bias.to(compute_dtype) + 0).to(pair_features.dtype)
            return bias_tangent.expand(*pair_features.shape[:-1], channels).contiguous()
        tangent = torch.zeros(
            (batch * tokens * tokens, channels),
            device=pair_features.device,
            dtype=compute_dtype,
        )

        if grad_pair_features is not None:
            tangent = tangent + factorized_linear_fp32_mm(
                grad_pair_features.flatten(0, -2),
                _pair_weight(weight, prefix, right_end).transpose(0, 1),
            )
        if grad_weight is not None:
            tangent = tangent + factorized_linear_fp32_mm(
                pair_features.flatten(0, -2),
                _pair_weight(grad_weight, prefix, right_end).transpose(0, 1),
            )

        token_rows = token_features.flatten(0, -2)

        def token_tangent(start: int, end: int) -> Tensor:
            projected = torch.zeros(
                (batch * tokens, channels),
                device=pair_features.device,
                dtype=compute_dtype,
            )
            if grad_token_features is not None:
                projected = projected + factorized_linear_fp32_mm(
                    grad_token_features.flatten(0, -2),
                    weight[:, start:end].transpose(0, 1),
                )
            if grad_weight is not None:
                projected = projected + factorized_linear_fp32_mm(
                    token_rows,
                    grad_weight[:, start:end].transpose(0, 1),
                )
            # Token-projection tangents cross the same storage-dtype boundary as the primal.
            return projected.to(pair_features.dtype).to(compute_dtype).reshape(batch, tokens, channels)

        tangent = tangent.reshape(batch, tokens, tokens, channels)
        if grad_token_features is not None or grad_weight is not None:
            tangent = tangent + token_tangent(prefix, left_end).unsqueeze(-2)
            tangent = tangent + token_tangent(left_end, right_end).unsqueeze(-3)
        if grad_bias is not None:
            tangent = tangent + grad_bias
        return tangent.to(pair_features.dtype)


class _EagerFactorizedPairLinear(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        pair_features: Tensor,
        token_features: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        pair_prefix_size: int,
        input_precision: str,
        native_matmul_state: int,
        plans: tuple[FactorizedLinearPlan, FactorizedLinearPlan],
    ) -> Tensor:
        output = eager_factorized_linear(
            pair_features,
            token_features,
            weight,
            bias,
            pair_prefix_size,
            input_precision,
            plans,
        )
        _save_factorized_linear_backward(ctx, pair_features, token_features, weight, bias)
        ctx.pair_prefix_size = pair_prefix_size
        ctx.native_matmul_state = native_matmul_state
        return output

    @staticmethod
    def backward(ctx, upstream: Tensor | None):
        if upstream is None:
            return (None,) * len(ctx.needs_input_grad)
        _require_factorized_linear_native_matmul_state(ctx.native_matmul_state)
        if torch.is_grad_enabled() or functorch_transforms_active():
            gradients = _native_factorized_linear_backward(
                upstream,
                *ctx.saved_tensors,
                pair_size=ctx.pair_size,
                token_size=ctx.token_size,
                dtypes=ctx.dtypes,
                pair_prefix_size=ctx.pair_prefix_size,
                has_bias=ctx.has_bias,
                needs=ctx.needs_input_grad[:4],
            )
        else:
            gradients = _factorized_linear_backward_impl(
                upstream,
                *ctx.saved_tensors,
                pair_size=ctx.pair_size,
                token_size=ctx.token_size,
                dtypes=ctx.dtypes,
                pair_prefix_size=ctx.pair_prefix_size,
                native_matmul_state=ctx.native_matmul_state,
                has_bias=ctx.has_bias,
                needs=ctx.needs_input_grad[:4],
            )
        return (*gradients, None, None, None, None)
