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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    autograd_function_active,
    compact_shape,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
    needs_grad,
    restore_compact_view,
)

from ..native import _native_categorical_msa_projection_backward
from ..precision import _require_categorical_msa_projection_native_matmul_state
from .generic import (
    _categorical_msa_projection_backward_impl,
    _run_categorical_msa_projection,
    prepare_eager_categorical_msa_projection,
)
from .schedule import CategoricalProjectionPlan

_CATEGORICAL_MSA_PROJECTION_SCHEMA = (
    "(Tensor tokens, Tensor continuous, Tensor weight, int native_matmul_state, "
    "bool guard_native_matmul_state, ScalarType? prepared_dtype) -> Tensor"
)


@torch.library.custom_op(
    "oops::_categorical_msa_projection_dynamic_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_CATEGORICAL_MSA_PROJECTION_SCHEMA,
)
def _categorical_msa_projection_forward(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    if guard_native_matmul_state:
        _require_categorical_msa_projection_native_matmul_state(native_matmul_state)
    return _run_categorical_msa_projection(tokens, continuous, weight, prepared_dtype=prepared_dtype)


@torch.library.register_fake(_categorical_msa_projection_forward)
def _categorical_msa_projection_forward_fake(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    del native_matmul_state, guard_native_matmul_state
    dtype = continuous.dtype if prepared_dtype is None else prepared_dtype
    return torch.empty((*tokens.shape, weight.shape[0]), device=continuous.device, dtype=dtype)


def _save_projection_inputs(ctx, tokens: Tensor, continuous: Tensor, weight: Tensor) -> None:
    need_continuous, need_weight = ctx.needs_input_grad[1:3]
    ctx.save_for_backward(
        tokens if need_weight else None, continuous if need_weight else None, weight if need_continuous else None
    )
    ctx.gradient_metadata = (
        weight.shape[1] - 2,
        continuous.dtype if need_continuous else None,
        weight.dtype if need_weight else None,
    )
    ctx.set_materialize_grads(False)


def _categorical_msa_projection_forward_setup_context(ctx, inputs, output) -> None:
    del output
    tokens, continuous, weight, native_matmul_state, guard_native_matmul_state, prepared_dtype = inputs
    _save_projection_inputs(ctx, tokens, continuous, weight)
    ctx.native_matmul_state = native_matmul_state
    ctx.compiled_forward = guard_native_matmul_state
    ctx.prepared_dtype = prepared_dtype
    ctx.continuous_shape = continuous.shape


def _categorical_msa_projection_forward_autograd_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return None, None, None, None, None, None
    tokens, continuous, weight = ctx.saved_tensors
    vocabulary_size, continuous_grad_dtype, weight_grad_dtype = ctx.gradient_metadata
    if not is_tracing(upstream) and (torch.is_grad_enabled() or functorch_transforms_active()):
        _require_categorical_msa_projection_native_matmul_state(ctx.native_matmul_state)
        grad_continuous, grad_weight = _native_categorical_msa_projection_backward(
            upstream,
            tokens,
            continuous,
            weight,
            vocabulary_size,
            continuous_grad_dtype,
            weight_grad_dtype,
            prepared_dtype=ctx.prepared_dtype,
            compact=True,
        )
    elif ctx.compiled_forward or ctx.prepared_dtype is not None or is_tracing(upstream):
        grad_continuous, grad_weight = _categorical_msa_projection_backward(
            upstream,
            tokens,
            continuous,
            weight,
            vocabulary_size,
            continuous_grad_dtype,
            weight_grad_dtype,
            ctx.native_matmul_state,
            ctx.prepared_dtype,
        )
    else:
        _require_categorical_msa_projection_native_matmul_state(ctx.native_matmul_state)
        grad_continuous, grad_weight = _categorical_msa_projection_backward_impl(
            upstream,
            tokens,
            continuous,
            weight,
            vocabulary_size,
            continuous_grad_dtype,
            weight_grad_dtype,
            ctx.native_matmul_state,
        )
    live = _projection_activity(upstream)
    if not statically_known_true(live == 1):
        if grad_continuous is not None:
            grad_continuous = restore_compact_view(grad_continuous, ctx.continuous_shape, live)
        if grad_weight is not None:
            grad_weight = restore_compact_view(grad_weight, (upstream.shape[-1], ctx.gradient_metadata[0] + 2), live)
    return None, grad_continuous, grad_weight, None, None, None


_CATEGORICAL_MSA_PROJECTION_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor? tokens, Tensor? continuous, Tensor? weight, SymInt vocabulary_size, "
    "ScalarType? continuous_grad_dtype, ScalarType? weight_grad_dtype, int native_matmul_state, "
    "ScalarType? prepared_dtype) -> (Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_categorical_msa_projection_dynamic_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_CATEGORICAL_MSA_PROJECTION_BACKWARD_SCHEMA,
)
def _categorical_msa_projection_backward(
    upstream: Tensor,
    tokens: Tensor | None,
    continuous: Tensor | None,
    weight: Tensor | None,
    vocabulary_size: int,
    continuous_grad_dtype: torch.dtype | None,
    weight_grad_dtype: torch.dtype | None,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None]:
    _require_categorical_msa_projection_native_matmul_state(native_matmul_state)
    return _categorical_msa_projection_backward_impl(
        upstream,
        tokens,
        continuous,
        weight,
        vocabulary_size,
        continuous_grad_dtype,
        weight_grad_dtype,
        native_matmul_state,
        prepared_dtype=prepared_dtype,
    )


@torch.library.register_fake(_categorical_msa_projection_backward)
def _categorical_msa_projection_backward_fake(
    upstream: Tensor,
    tokens: Tensor | None,
    continuous: Tensor | None,
    weight: Tensor | None,
    vocabulary_size: int,
    continuous_grad_dtype: torch.dtype | None,
    weight_grad_dtype: torch.dtype | None,
    native_matmul_state: int,
    prepared_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None]:
    del tokens, continuous, weight, native_matmul_state, prepared_dtype
    live = _projection_activity(upstream)
    return (
        (
            torch.empty(
                compact_shape((*upstream.shape[:-1], 2), live),
                device=upstream.device,
                dtype=continuous_grad_dtype,
            )
            if continuous_grad_dtype is not None
            else None
        ),
        (
            torch.empty(
                compact_shape((upstream.shape[-1], vocabulary_size + 2), live),
                device=upstream.device,
                dtype=weight_grad_dtype,
            )
            if weight_grad_dtype is not None
            else None
        ),
    )


def _projection_activity(upstream: Tensor) -> int:
    return torch.sym_min(1, prod(upstream.shape[:-1])) * torch.sym_min(1, upstream.shape[-1])


torch.library.register_autograd(
    _categorical_msa_projection_forward,
    _categorical_msa_projection_forward_autograd_backward,
    setup_context=_categorical_msa_projection_forward_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_categorical_msa_projection_dynamic_forward",
    "_categorical_msa_projection_dynamic_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _plain_projection_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return None, None, None, None, None
    _require_categorical_msa_projection_native_matmul_state(ctx.native_matmul_state)
    tokens, continuous, weight = ctx.saved_tensors
    vocabulary_size, continuous_grad_dtype, weight_grad_dtype = ctx.gradient_metadata
    if torch.is_grad_enabled() or functorch_transforms_active():
        grad_continuous, grad_weight = _native_categorical_msa_projection_backward(
            upstream,
            tokens,
            continuous,
            weight,
            vocabulary_size,
            continuous_grad_dtype,
            weight_grad_dtype,
        )
    else:
        grad_continuous, grad_weight = _categorical_msa_projection_backward_impl(
            upstream,
            tokens,
            continuous,
            weight,
            vocabulary_size,
            continuous_grad_dtype,
            weight_grad_dtype,
            ctx.native_matmul_state,
        )
    return None, grad_continuous, grad_weight, None, None


class _FunctionalCategoricalMsaProjection(torch.autograd.Function):

    @staticmethod
    def forward(
        tokens: Tensor,
        continuous: Tensor,
        weight: Tensor,
        native_matmul_state: int,
        plan: CategoricalProjectionPlan,
    ) -> Tensor:
        return _run_categorical_msa_projection(tokens, continuous, weight, plan)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        tokens, continuous, weight, native_matmul_state, _plan = inputs
        del output
        _save_projection_inputs(ctx, tokens, continuous, weight)
        ctx.native_matmul_state = native_matmul_state

    backward = staticmethod(_plain_projection_backward)


class _EagerCategoricalMsaProjection(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        tokens: Tensor,
        continuous: Tensor,
        weight: Tensor,
        native_matmul_state: int,
        plan: CategoricalProjectionPlan,
    ) -> Tensor:
        output = _run_categorical_msa_projection(tokens, continuous, weight, plan)
        _save_projection_inputs(ctx, tokens, continuous, weight)
        ctx.native_matmul_state = native_matmul_state
        return output

    backward = staticmethod(_plain_projection_backward)


def triton_categorical_msa_projection(
    tokens: Tensor,
    continuous: Tensor,
    weight: Tensor,
    native_matmul_state: int,
    plan: CategoricalProjectionPlan | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    if plan is None:
        if is_tracing(tokens) or prepared_dtype is not None:
            return _categorical_msa_projection_forward(
                tokens, continuous, weight, native_matmul_state, is_compiling(), prepared_dtype
            )
        plan = prepare_eager_categorical_msa_projection(tokens, continuous, weight)
        if plan is None:
            raise RuntimeError("categorical projection execution plan disappeared after admission")
    if functorch_transforms_active():
        if autograd_function_active(continuous, weight, transforms_active=True):
            return _FunctionalCategoricalMsaProjection.apply(tokens, continuous, weight, native_matmul_state, plan)
        return _categorical_msa_projection_forward(tokens, continuous, weight, native_matmul_state, False, None)
    if needs_grad(continuous, weight):
        return _EagerCategoricalMsaProjection.apply(tokens, continuous, weight, native_matmul_state, plan)
    return _run_categorical_msa_projection(tokens, continuous, weight, plan)
