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
import torch.autograd.forward_ad as forward_ad
from torch import Tensor
from torch._C import _functorch

from oops.runtime import (
    autograd_function_active,
    captured_native_matmul_precision_state,
    disable_functorch,
    forward_mode_active,
    functorch_transforms_active,
    needs_grad,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    triton_dot_precision,
    triton_matmul_domain,
    unwrap_functorch_tensor,
)
from oops.sparse.csr import canonical_segment_ids
from oops.sparse.csr.triton.backend import rows_per_edge

from ..adjoint import (
    _dense_tensor_product_adjoint,
    _empty_tensor_product_adjoint,
    _has_empty_tensor_product,
    _tensor_product_adjoint_fake,
    _tensor_product_adjoint_live,
)
from .generic import _resolve_plan, _run_backward, _run_forward
from .schedule import WeightedTensorProductPlan


def _require_csr_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    require_native_matmul_precision_state("weighted_tensor_product_csr_sum", native_matmul_state)
    require_triton_dot_precision("weighted_tensor_product_csr_sum", dtype, None, input_precision)


def triton_weighted_tensor_product_csr_sum(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    out_segments: int,
    inferred_segments: int,
    segment_ids: Tensor | None,
    *,
    tracing: bool,
    dtype: torch.dtype,
) -> Tensor:
    native_matmul_state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    input_precision = triton_dot_precision(dtype, None, native_matmul_state)
    if tracing:
        return _weighted_tensor_product_csr_sum_forward(
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            out_segments,
            inferred_segments,
            input_precision,
            native_matmul_state,
            dtype,
        )
    plan = _resolve_plan(features, basis, radial_weights.shape[1], out_segments, input_precision, dtype)
    if functorch_transforms_active():
        if autograd_function_active(features, basis, radial_weights, transforms_active=True):
            return _FunctionalWeightedTensorProductCsr.apply(
                features,
                basis,
                radial_weights,
                row_offsets,
                segment_ids,
                inferred_segments,
                plan,
                native_matmul_state,
            )
        return _weighted_tensor_product_csr_sum_forward(
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            out_segments,
            inferred_segments,
            input_precision,
            native_matmul_state,
            dtype,
        )
    if needs_grad(features, basis, radial_weights):
        return _EagerWeightedTensorProductCsr.apply(
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            inferred_segments,
            plan,
            native_matmul_state,
        )
    return _run_forward(features, basis, radial_weights, row_offsets, inferred_segments, plan)


def _save_operands(ctx, features, basis, radial_weights, row_offsets, segment_ids):
    # The radial VJP only reads features and basis. Empty autocast contractions
    # can still have different operand dtypes for the zero gradients.
    if not any(ctx.needs_input_grad[:2]) and radial_weights.dtype == features.dtype:
        radial_weights = None
    ctx.save_for_backward(features, basis, radial_weights, row_offsets, segment_ids)


def _unwrap_optional(value: Tensor | None) -> Tensor | None:
    while value is not None and _functorch.is_functorch_wrapped_tensor(value):
        value = unwrap_functorch_tensor(value)
    return value


def _csr_adjoint(grad_out, features, basis, radial_weights, row_offsets, segment_ids, needs):
    edges, channels, _ = features.shape
    row_offsets = _unwrap_optional(row_offsets)
    segment_ids = _unwrap_optional(segment_ids)
    if radial_weights is None:
        shape = (edges, grad_out.shape[1], channels * basis.shape[2])
        radial_weights = torch.empty((), device=features.device, dtype=features.dtype).expand(shape)
    if _has_empty_tensor_product(features, basis, (edges, *grad_out.shape[1:])):
        return _empty_tensor_product_adjoint((features, basis, radial_weights), needs, cotangent=grad_out)
    with disable_functorch():
        ids = canonical_segment_ids(row_offsets, edges, segment_ids)
    grad = rows_per_edge(grad_out, ids, row_offsets.numel() - 1)
    return _dense_tensor_product_adjoint(grad, features, basis, radial_weights, needs)


def _single_functorch_grad_active(
    functorch_level: int,
    *tensors: Tensor | None,
) -> bool:
    if functorch_level != 1 or forward_ad._current_level >= 0:
        return False
    stack = _functorch.get_interpreter_stack()
    if len(stack) != 1 or stack[0].key() != _functorch.TransformType.Grad:
        return False
    for tensor in tensors:
        if tensor is None:
            continue
        unwrapped = unwrap_functorch_tensor(tensor) if _functorch.is_functorch_wrapped_tensor(tensor) else tensor
        if _functorch.is_functorch_wrapped_tensor(unwrapped) or unwrapped.requires_grad:
            return False
    return True


class _CsrTensorProductAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, upstream, features, basis, weights, offsets, ids, plan, needs, state):
        ctx.save_for_backward(upstream, features, basis, weights, offsets, ids)
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.state = state
        return _run_backward(
            upstream,
            features,
            basis,
            weights,
            offsets,
            ids,
            plan,
            need_grad_features=needs[0],
            need_grad_basis=needs[1],
            need_grad_radial=needs[2],
        )

    @staticmethod
    def backward(ctx, *directions):
        upstream, features, basis, weights, offsets, ids = ctx.saved_tensors
        _require_csr_precision(ctx.plan.problem.dtype, ctx.plan.input_precision, ctx.state)
        needs = ctx.needs_input_grad
        gradients: list[Tensor | None] = [None] * 4
        # Each direction replaces one factor of the trilinear form. Its own
        # derivative vanishes, and the two cross terms use the original VJP.
        for factor, direction in enumerate(directions):
            if direction is None:
                continue
            operands = [features, basis, weights]
            operands[factor] = direction
            if needs[0]:
                value = _EagerWeightedTensorProductCsr.apply(
                    *operands, offsets, ids, offsets.numel() - 1, ctx.plan, ctx.state
                )
                gradients[0] = value if gradients[0] is None else gradients[0] + value
            wanted = tuple(i != factor and enabled for i, enabled in enumerate(needs[1:4]))
            if any(wanted):
                partials = _CsrTensorProductAdjoint.apply(
                    upstream, *operands, offsets, ids, ctx.plan, wanted, ctx.state
                )
                for index, partial in enumerate(partials, 1):
                    if partial is not None:
                        gradients[index] = partial if gradients[index] is None else gradients[index] + partial
        return *gradients, None, None, None, None, None


def _planned_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * 8
    _require_csr_precision(ctx.plan.problem.dtype, ctx.plan.input_precision, ctx.native_matmul_state)
    features, basis, radial_weights, row_offsets, segment_ids = ctx.saved_tensors
    needs = ctx.needs_input_grad[:3]
    if functorch_transforms_active():
        if _single_functorch_grad_active(ctx.functorch_level, upstream, features, basis, radial_weights):
            with disable_functorch():
                gradients = _run_backward(
                    _unwrap_optional(upstream),  # type: ignore[arg-type]
                    _unwrap_optional(features),  # type: ignore[arg-type]
                    _unwrap_optional(basis),  # type: ignore[arg-type]
                    _unwrap_optional(radial_weights),
                    _unwrap_optional(row_offsets),  # type: ignore[arg-type]
                    _unwrap_optional(segment_ids),
                    ctx.plan,
                    need_grad_features=needs[0],
                    need_grad_basis=needs[1],
                    need_grad_radial=needs[2],
                )
        else:
            gradients = _csr_adjoint(upstream, features, basis, radial_weights, row_offsets, segment_ids, needs)
    elif torch.is_grad_enabled() and not forward_mode_active(upstream) and features.dtype is torch.float32:
        gradients = _CsrTensorProductAdjoint.apply(
            upstream,
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            ctx.plan,
            needs,
            ctx.native_matmul_state,
        )
    elif torch.is_grad_enabled() or forward_mode_active(upstream):
        gradients = _csr_adjoint(upstream, features, basis, radial_weights, row_offsets, segment_ids, needs)
    else:
        gradients = _run_backward(
            upstream,
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            ctx.plan,
            need_grad_features=needs[0],
            need_grad_basis=needs[1],
            need_grad_radial=needs[2],
        )
    return *gradients, None, None, None, None, None


class _FunctionalWeightedTensorProductCsr(torch.autograd.Function):
    @staticmethod
    def forward(
        features: Tensor,
        basis: Tensor,
        radial_weights: Tensor,
        row_offsets: Tensor,
        segment_ids: Tensor | None,
        inferred_segments: int,
        plan: WeightedTensorProductPlan,
        native_matmul_state: int,
    ) -> Tensor:
        del segment_ids, native_matmul_state
        return _run_forward(features, basis, radial_weights, row_offsets, inferred_segments, plan)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        (
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            _inferred_segments,
            plan,
            native_matmul_state,
        ) = inputs
        del output
        _save_operands(ctx, features, basis, radial_weights, row_offsets, segment_ids)
        ctx.plan = plan
        ctx.native_matmul_state = native_matmul_state
        ctx.functorch_level = _functorch.current_level() if functorch_transforms_active() else 0
        ctx.set_materialize_grads(False)

    backward = staticmethod(_planned_backward)


class _EagerWeightedTensorProductCsr(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        features: Tensor,
        basis: Tensor,
        radial_weights: Tensor,
        row_offsets: Tensor,
        segment_ids: Tensor | None,
        inferred_segments: int,
        plan: WeightedTensorProductPlan,
        native_matmul_state: int,
    ) -> Tensor:
        output = _run_forward(features, basis, radial_weights, row_offsets, inferred_segments, plan)
        _save_operands(ctx, features, basis, radial_weights, row_offsets, segment_ids)
        ctx.plan = plan
        ctx.native_matmul_state = native_matmul_state
        ctx.functorch_level = 0
        ctx.set_materialize_grads(False)
        return output

    backward = staticmethod(_planned_backward)


@torch.library.custom_op("oops::_weighted_tensor_product_csr_sum_forward", mutates_args=(), device_types="cuda")
def _weighted_tensor_product_csr_sum_forward(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
) -> Tensor:
    del segment_ids
    _require_csr_precision(dtype, input_precision, native_matmul_state)
    plan = _resolve_plan(features, basis, radial_weights.shape[1], out_segments, input_precision, dtype)
    return _run_forward(features, basis, radial_weights, row_offsets, inferred_segments, plan)


@torch.library.register_fake(_weighted_tensor_product_csr_sum_forward)
def _weighted_tensor_product_csr_sum_forward_fake(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
) -> Tensor:
    del (
        row_offsets,
        segment_ids,
        inferred_segments,
        input_precision,
        native_matmul_state,
    )
    return torch.empty(
        (out_segments, radial_weights.shape[1], basis.shape[3]),
        device=features.device,
        dtype=dtype,
    )


_WEIGHTED_TENSOR_PRODUCT_CSR_SUM_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor features, Tensor basis, Tensor? radial_weights, Tensor row_offsets, "
    "Tensor? segment_ids, str input_precision, int native_matmul_state, ScalarType dtype, bool need_grad_features, "
    "bool need_grad_basis, bool need_grad_radial) -> (Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_weighted_tensor_product_csr_sum_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_WEIGHTED_TENSOR_PRODUCT_CSR_SUM_BACKWARD_SCHEMA,
)
def _weighted_tensor_product_csr_sum_backward(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor | None,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
    need_grad_features: bool,
    need_grad_basis: bool,
    need_grad_radial: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    _require_csr_precision(dtype, input_precision, native_matmul_state)
    plan = _resolve_plan(features, basis, upstream.shape[1], upstream.shape[0], input_precision, dtype)
    return _run_backward(
        upstream,
        features,
        basis,
        radial_weights,
        row_offsets,
        segment_ids,
        plan,
        need_grad_features=need_grad_features,
        need_grad_basis=need_grad_basis,
        need_grad_radial=need_grad_radial,
    )


@torch.library.register_fake(_weighted_tensor_product_csr_sum_backward)
def _weighted_tensor_product_csr_sum_backward_fake(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor | None,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    input_precision: str,
    native_matmul_state: int,
    dtype: torch.dtype,
    need_grad_features: bool,
    need_grad_basis: bool,
    need_grad_radial: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del row_offsets, segment_ids, input_precision, native_matmul_state, dtype
    live = _tensor_product_adjoint_live(features, basis, upstream.shape)
    radial_gradient = None
    if need_grad_radial:
        shape = (features.shape[0], upstream.shape[1], features.shape[1] * basis.shape[2])
        reference = features if radial_weights is None else radial_weights
        radial_gradient = _tensor_product_adjoint_fake(reference, live, shape)
    return (
        _tensor_product_adjoint_fake(features, live) if need_grad_features else None,
        _tensor_product_adjoint_fake(basis, live) if need_grad_basis else None,
        radial_gradient,
    )


def _weighted_tensor_product_csr_sum_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, int, int, str, int, torch.dtype],
    output: Tensor,
) -> None:
    (
        features,
        basis,
        radial_weights,
        row_offsets,
        segment_ids,
        _out_segments,
        _inferred_segments,
        precision,
        native_matmul_state,
        dtype,
    ) = inputs
    del output
    _save_operands(ctx, features, basis, radial_weights, row_offsets, segment_ids)
    ctx.input_precision = precision
    ctx.native_matmul_state = native_matmul_state
    ctx.dtype = dtype


def _weighted_tensor_product_csr_sum_forward_autograd_backward(
    ctx,
    upstream: Tensor,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None, None, None, None, None, None]:
    features, basis, radial_weights, row_offsets, segment_ids = ctx.saved_tensors
    needs = ctx.needs_input_grad[:3]
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        _require_csr_precision(ctx.dtype, ctx.input_precision, ctx.native_matmul_state)
        gradients = _csr_adjoint(upstream, features, basis, radial_weights, row_offsets, segment_ids, needs)
    else:
        gradients = _weighted_tensor_product_csr_sum_backward(
            upstream,
            features,
            basis,
            radial_weights,
            row_offsets,
            segment_ids,
            ctx.input_precision,
            ctx.native_matmul_state,
            ctx.dtype,
            needs[0],
            needs[1],
            needs[2],
        )
    return *gradients, None, None, None, None, None, None, None


torch.library.register_autograd(
    _weighted_tensor_product_csr_sum_forward,
    _weighted_tensor_product_csr_sum_forward_autograd_backward,
    setup_context=_weighted_tensor_product_csr_sum_forward_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _operator in ("_weighted_tensor_product_csr_sum_forward", "_weighted_tensor_product_csr_sum_backward"):
    _NEGATIVE_DISPATCH.impl(_operator, torch.library.fallthrough_kernel)
