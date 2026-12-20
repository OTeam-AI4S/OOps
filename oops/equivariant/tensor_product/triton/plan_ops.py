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

from collections import OrderedDict
from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch._C import _functorch

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    broadcast_shapes,
    empty_with_dependencies,
    forward_mode_active,
    functorch_transforms_active,
    independent_grad_views,
    is_compiling,
    native_autograd,
    needs_grad,
    plain_tensor_call,
    resolve_neg_for_layout,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda

from ..layout import _pack_plan_operand, _restore_plan_gradient
from ..native import _tensor_product_plan_native
from . import plan_generic

if TYPE_CHECKING:
    from ..plan import TensorProductPlan
    from ..plan_execution import _TensorProductPlanPayload

_SUPPORTED_CUDA_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)
_MAX_REGISTERED_PLANS = 512
_PLAN_REGISTRY: OrderedDict[int, TensorProductPlan] = OrderedDict()
_PLAN_TOKENS: dict[tuple[object, ...], int] = {}
_NEXT_PLAN_TOKEN = 0


def _register_plan_token(plan: TensorProductPlan) -> int:
    global _NEXT_PLAN_TOKEN
    key = (
        plan.irreps_in1,
        plan.irreps_in2,
        plan.irreps_out,
        tuple((p.i_in1, p.i_in2, p.i_out, p.connection_mode, p.has_weight, p.path_weight) for p in plan.instructions),
    )
    token = _PLAN_TOKENS.get(key)
    if token is not None and token in _PLAN_REGISTRY:
        _PLAN_REGISTRY.move_to_end(token)
        return token
    _NEXT_PLAN_TOKEN += 1
    token = _NEXT_PLAN_TOKEN
    if len(_PLAN_REGISTRY) >= _MAX_REGISTERED_PLANS:
        evicted_token, evicted_plan = _PLAN_REGISTRY.popitem(last=False)
        evicted_key = (
            evicted_plan.irreps_in1,
            evicted_plan.irreps_in2,
            evicted_plan.irreps_out,
            tuple(
                (p.i_in1, p.i_in2, p.i_out, p.connection_mode, p.has_weight, p.path_weight)
                for p in evicted_plan.instructions
            ),
        )
        if _PLAN_TOKENS.get(evicted_key) == evicted_token:
            _PLAN_TOKENS.pop(evicted_key, None)
    _PLAN_REGISTRY[token] = plan
    _PLAN_TOKENS[key] = token
    return token


def _higher_order_grad_active() -> bool:
    if not functorch_transforms_active():
        return torch.is_grad_enabled()
    return sum(item.key() == _functorch.TransformType.Grad for item in _functorch.get_interpreter_stack()) > 1


def supports_tensor_product_plan(left: Tensor, right: Tensor, weights: Tensor | None) -> bool:
    if not left.is_cuda:
        return False
    operands = (left, right) if weights is None else (left, right, weights)
    return all(operand.layout is torch.strided and operand.dtype in _SUPPORTED_CUDA_DTYPES for operand in operands)


def triton_tensor_product_plan_compiled(
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    *,
    plan_token: int,
    cpu_words64: Tensor,
    packed_offsets: tuple[int, ...],
    num_forward_tiles: int,
    output_total_dim: int,
    single_mode: int,
    has_dense_mode: bool,
    block_channels: int,
    max_output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    leading: tuple[int, ...],
) -> Tensor:
    operands = (left, right) if weights is None else (left, right, weights)
    if output_total_dim == 0 or num_forward_tiles == 0:
        zero = torch.zeros((), device=left.device, dtype=left.dtype)
        return empty_with_dependencies(zero, *operands).pow(len(operands)).expand(*leading, output_total_dim).clone()
    payload_words64 = copy_cpu_geometry_to_cuda(cpu_words64, left.device)
    weights_placeholder = left.new_empty(0) if weights is None else weights
    return _tensor_product_plan_forward(
        left,
        right,
        weights_placeholder,
        weights is not None,
        plan_token,
        payload_words64,
        list(packed_offsets),
        num_forward_tiles,
        output_total_dim,
        single_mode,
        has_dense_mode,
        block_channels,
        max_output_dim,
        input_precision,
        native_matmul_state,
    )


def triton_tensor_product_plan_eager(
    plan: TensorProductPlan,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    *,
    payload: _TensorProductPlanPayload,
    payload_words: Tensor,
    input_precision: str,
    native_matmul_state: int,
    leading: tuple[int, ...],
) -> Tensor:
    output_total_dim = int(plan.irreps_out.dim)
    operands = (left, right) if weights is None else (left, right, weights)
    if (
        output_total_dim == 0
        or payload.num_forward_tiles == 0
        or any(type(size) is int and size == 0 for size in leading)
    ):
        zero = torch.zeros((), device=left.device, dtype=left.dtype)
        return empty_with_dependencies(zero, *operands).pow(len(operands)).expand(*leading, output_total_dim).clone()

    if not plain_tensor_call(*operands):
        payload_words64 = copy_cpu_geometry_to_cuda(payload.cpu_words64, left.device)
        weights_placeholder = left.new_empty(0) if weights is None else weights
        return _tensor_product_plan_forward(
            left,
            right,
            weights_placeholder,
            weights is not None,
            _register_plan_token(plan),
            payload_words64,
            list(payload.packed_offsets(plan)),
            payload.num_forward_tiles,
            output_total_dim,
            payload.single_mode,
            payload.has_dense_mode,
            payload.block_channels_forward,
            payload.max_output_dim,
            input_precision,
            native_matmul_state,
        )

    if needs_grad(*operands):
        return _EagerTensorProductPlan.apply(
            plan,
            left,
            right,
            weights,
            payload,
            payload_words,
            input_precision,
            native_matmul_state,
            leading,
        )

    batches = prod(leading)
    packed_left = _pack_plan_operand(left, leading, batches)
    packed_right = _pack_plan_operand(right, leading, batches)
    packed_weights = _pack_plan_operand(weights, leading, batches) if weights is not None else None
    output = plan_generic._run_forward(
        packed_left,
        packed_right,
        packed_weights,
        payload_words,
        payload.offsets,
        payload.num_forward_tiles,
        output_total_dim,
        payload.single_mode,
        payload.has_dense_mode,
        payload.block_channels_forward,
        payload.max_output_dim,
        input_precision,
        native_matmul_state,
        verify_precision=False,
    )
    return output.reshape(*leading, output_total_dim)


@torch.library.custom_op("oops::_tensor_product_plan_forward", mutates_args=(), device_types="cuda")
def _tensor_product_plan_forward(
    left: Tensor,
    right: Tensor,
    weights: Tensor,
    has_weights: bool,
    plan_token: int,
    payload_words64: Tensor,
    offsets: list[int],
    num_forward_tiles: int,
    output_total_dim: int,
    single_mode: int,
    has_dense_mode: bool,
    block_channels: int,
    max_output_dim: int,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    del plan_token
    prefixes = (
        (left.shape[:-1], right.shape[:-1])
        if not has_weights
        else (left.shape[:-1], right.shape[:-1], weights.shape[:-1])
    )
    leading = tuple(torch.broadcast_shapes(*prefixes))
    batches = prod(leading)
    if batches == 0 or output_total_dim == 0 or num_forward_tiles == 0:
        if has_dense_mode and has_weights:
            plan_generic._require_plan_precision(left.dtype, input_precision, native_matmul_state)
        return torch.zeros((*leading, output_total_dim), dtype=left.dtype, device=left.device)
    packed_left = _pack_plan_operand(left, leading, batches)
    packed_right = _pack_plan_operand(right, leading, batches)
    packed_weights = _pack_plan_operand(weights, leading, batches) if has_weights else None
    offset_0, offset_1, offset_2, offset_3, offset_4, offset_5 = offsets[:6]
    output = plan_generic._run_forward(
        packed_left,
        packed_right,
        packed_weights,
        payload_words64.view(torch.int32),
        (offset_0, offset_1, offset_2, offset_3, offset_4, offset_5),
        num_forward_tiles,
        output_total_dim,
        single_mode,
        has_dense_mode,
        block_channels,
        max_output_dim,
        input_precision,
        native_matmul_state,
    )
    return output.reshape(*leading, output_total_dim)


@torch.library.register_fake(_tensor_product_plan_forward)
def _tensor_product_plan_forward_fake(
    left: Tensor,
    right: Tensor,
    weights: Tensor,
    has_weights: bool,
    plan_token: int,
    payload_words64: Tensor,
    offsets: list[int],
    num_forward_tiles: int,
    output_total_dim: int,
    single_mode: int,
    has_dense_mode: bool,
    block_channels: int,
    max_output_dim: int,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    del (
        plan_token,
        payload_words64,
        offsets,
        num_forward_tiles,
        single_mode,
        has_dense_mode,
        block_channels,
        max_output_dim,
        input_precision,
        native_matmul_state,
    )
    prefixes = (
        (left.shape[:-1], right.shape[:-1])
        if not has_weights
        else (left.shape[:-1], right.shape[:-1], weights.shape[:-1])
    )
    leading = broadcast_shapes(*prefixes, symbolic=True)
    return left.new_empty((*leading, output_total_dim))


_TENSOR_PRODUCT_PLAN_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor left, Tensor right, Tensor weights, bool has_weights, "
    "Tensor payload_words64, int[] offsets, int num_backward_tiles, int left_total_dim, int right_total_dim, "
    "int weight_numel, bool has_zero_weighted_slice, int single_mode, bool has_dense_mode, "
    "int block_left_channels, int max_left_dim, int max_right_dim, str input_precision, int native_matmul_state, "
    "bool need_left, bool need_right, bool need_weights) -> (Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_tensor_product_plan_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_TENSOR_PRODUCT_PLAN_BACKWARD_SCHEMA,
)
def _tensor_product_plan_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    weights: Tensor,
    has_weights: bool,
    payload_words64: Tensor,
    offsets: list[int],
    num_backward_tiles: int,
    left_total_dim: int,
    right_total_dim: int,
    weight_numel: int,
    has_zero_weighted_slice: bool,
    single_mode: int,
    has_dense_mode: bool,
    block_left_channels: int,
    max_left_dim: int,
    max_right_dim: int,
    input_precision: str,
    native_matmul_state: int,
    need_left: bool,
    need_right: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    leading = tuple(upstream.shape[:-1])
    batches = prod(leading)
    if batches == 0:
        if has_dense_mode and has_weights:
            plan_generic._require_plan_precision(left.dtype, input_precision, native_matmul_state)
        return (
            torch.zeros_like(left) if need_left else None,
            torch.zeros_like(right) if need_right else None,
            torch.zeros_like(weights) if (need_weights and has_weights) else None,
        )
    packed_left = _pack_plan_operand(left, leading, batches)
    packed_right = _pack_plan_operand(right, leading, batches)
    packed_weights = _pack_plan_operand(weights, leading, batches) if has_weights else None
    packed_upstream = resolve_neg_for_layout(upstream) if is_compiling() else upstream
    if len(leading) != 1:
        packed_upstream = packed_upstream.reshape(batches, upstream.shape[-1])
    offset_0, offset_1, offset_2, offset_3, offset_4, offset_5 = offsets[:6]
    packed_grad_left, packed_grad_right, packed_grad_weights = plan_generic._run_backward(
        packed_upstream,
        packed_left,
        packed_right,
        packed_weights,
        payload_words64.view(torch.int32),
        (offset_0, offset_1, offset_2, offset_3, offset_4, offset_5),
        num_backward_tiles,
        left_total_dim,
        right_total_dim,
        weight_numel,
        has_zero_weighted_slice,
        single_mode,
        has_dense_mode,
        block_left_channels,
        max_left_dim,
        max_right_dim,
        input_precision,
        native_matmul_state,
        need_left=need_left,
        need_right=need_right,
        need_weights=need_weights and has_weights,
    )
    grad_left = _restore_plan_gradient(packed_grad_left, left, leading)
    grad_right = _restore_plan_gradient(packed_grad_right, right, leading)
    grad_weights = (
        _restore_plan_gradient(packed_grad_weights, weights, leading) if (need_weights and has_weights) else None
    )
    return (
        None if grad_left is None else grad_left.contiguous(),
        None if grad_right is None else grad_right.contiguous(),
        None if grad_weights is None else grad_weights.contiguous(),
    )


@torch.library.register_fake(_tensor_product_plan_backward)
def _tensor_product_plan_backward_fake(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    weights: Tensor,
    has_weights: bool,
    payload_words64: Tensor,
    offsets: list[int],
    num_backward_tiles: int,
    left_total_dim: int,
    right_total_dim: int,
    weight_numel: int,
    has_zero_weighted_slice: bool,
    single_mode: int,
    has_dense_mode: bool,
    block_left_channels: int,
    max_left_dim: int,
    max_right_dim: int,
    input_precision: str,
    native_matmul_state: int,
    need_left: bool,
    need_right: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del (
        upstream,
        payload_words64,
        offsets,
        num_backward_tiles,
        left_total_dim,
        right_total_dim,
        weight_numel,
        has_zero_weighted_slice,
        single_mode,
        has_dense_mode,
        block_left_channels,
        max_left_dim,
        max_right_dim,
        input_precision,
        native_matmul_state,
    )
    return (
        torch.empty_like(left, memory_format=torch.contiguous_format) if need_left else None,
        torch.empty_like(right, memory_format=torch.contiguous_format) if need_right else None,
        torch.empty_like(weights, memory_format=torch.contiguous_format) if (need_weights and has_weights) else None,
    )


@torch.autocast("cuda", enabled=False)
def _plan_native_vjp(
    plan: TensorProductPlan,
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None,
    *,
    leading: tuple[int, ...],
    needs: tuple[bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    actual_needs = (needs[0], needs[1], needs[2] and weights is not None)
    if not any(actual_needs):
        return None, None, None
    operands = (left, right, weights)
    with native_autograd():
        leaves = tuple(
            value.detach().requires_grad_() if need and value is not None and not value.requires_grad else value
            for value, need in zip(operands, actual_needs, strict=True)
        )
        views = independent_grad_views(leaves, actual_needs)
        active = tuple(value for value, need in zip(views, actual_needs, strict=True) if need and value is not None)
        output = _tensor_product_plan_native(
            plan,
            views[0],  # type: ignore[arg-type]
            views[1],  # type: ignore[arg-type]
            views[2],
            leading,
        )
        if not output.requires_grad:
            return tuple(
                torch.zeros_like(value) if need and value is not None else None
                for value, need in zip(operands, actual_needs, strict=True)
            )  # type: ignore[return-value]
        grads = iter(
            torch.autograd.grad(
                output,
                active,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        )
    return tuple(next(grads) if need else None for need in actual_needs)  # type: ignore[return-value]


def _tensor_product_plan_setup_context(ctx, inputs, output) -> None:
    del output
    (
        left,
        right,
        weights,
        has_weights,
        plan_token,
        payload_words64,
        offsets,
        _num_forward_tiles,
        _output_total_dim,
        single_mode,
        has_dense_mode,
        _block_channels,
        _max_output_dim,
        input_precision,
        native_matmul_state,
    ) = inputs
    ctx.save_for_backward(left, right, weights, payload_words64)
    ctx.has_weights = has_weights
    ctx.plan_token = plan_token
    ctx.offsets = offsets
    ctx.single_mode = single_mode
    ctx.has_dense_mode = has_dense_mode
    ctx.input_precision = input_precision
    ctx.native_matmul_state = native_matmul_state


def _tensor_product_plan_autograd_backward(ctx, upstream: Tensor):
    left, right, weights, payload_words64 = ctx.saved_tensors
    needs = tuple(ctx.needs_input_grad[:3])
    if _higher_order_grad_active() or forward_mode_active(upstream):
        if ctx.has_dense_mode and ctx.has_weights:
            plan_generic._require_plan_precision(left.dtype, ctx.input_precision, ctx.native_matmul_state)
        plan = _PLAN_REGISTRY[ctx.plan_token]
        grad_left, grad_right, grad_weights = _plan_native_vjp(
            plan,
            upstream,
            left,
            right,
            weights if ctx.has_weights else None,
            leading=tuple(upstream.shape[:-1]),
            needs=needs,  # type: ignore[arg-type]
        )
        return (grad_left, grad_right, grad_weights) + (None,) * 12
    (
        offset_0,
        offset_1,
        offset_2,
        offset_3,
        offset_4,
        offset_5,
        num_backward_tiles,
        left_total_dim,
        right_total_dim,
        weight_numel,
        has_zero_weighted_slice,
        block_left_channels,
        max_left_dim,
        max_right_dim,
    ) = ctx.offsets
    grad_left, grad_right, grad_weights = _tensor_product_plan_backward(
        upstream,
        left,
        right,
        weights,
        ctx.has_weights,
        payload_words64,
        [offset_0, offset_1, offset_2, offset_3, offset_4, offset_5],
        num_backward_tiles,
        left_total_dim,
        right_total_dim,
        weight_numel,
        bool(has_zero_weighted_slice),
        ctx.single_mode,
        ctx.has_dense_mode,
        block_left_channels,
        max_left_dim,
        max_right_dim,
        ctx.input_precision,
        ctx.native_matmul_state,
        *needs,
    )
    return (grad_left, grad_right, grad_weights) + (None,) * 12


torch.library.register_autograd(
    _tensor_product_plan_forward,
    _tensor_product_plan_autograd_backward,
    setup_context=_tensor_product_plan_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _operator in ("_tensor_product_plan_forward", "_tensor_product_plan_backward"):
    _NEGATIVE_DISPATCH.impl(_operator, torch.library.fallthrough_kernel)


class _EagerTensorProductPlan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        plan: TensorProductPlan,
        left: Tensor,
        right: Tensor,
        weights: Tensor | None,
        payload: _TensorProductPlanPayload,
        payload_words: Tensor,
        input_precision: str,
        native_matmul_state: int,
        leading: tuple[int, ...],
    ) -> Tensor:
        batches = prod(leading)
        has_weights = weights is not None
        packed_left = _pack_plan_operand(left, leading, batches)
        packed_right = _pack_plan_operand(right, leading, batches)
        packed_weights = _pack_plan_operand(weights, leading, batches) if weights is not None else None
        ctx.save_for_backward(
            left,
            right,
            weights if has_weights else left.new_empty(0),
            payload_words,
            packed_left,
            packed_right,
            *(() if packed_weights is None else (packed_weights,)),
        )
        ctx.plan = plan
        ctx.has_weights = has_weights
        ctx.payload = payload
        ctx.input_precision = input_precision
        ctx.native_matmul_state = native_matmul_state
        ctx.leading = leading
        output = plan_generic._run_forward(
            packed_left,
            packed_right,
            packed_weights,
            payload_words,
            payload.offsets,
            payload.num_forward_tiles,
            plan.irreps_out.dim,
            payload.single_mode,
            payload.has_dense_mode,
            payload.block_channels_forward,
            payload.max_output_dim,
            input_precision,
            native_matmul_state,
            verify_precision=False,
        )
        return output.reshape(*leading, plan.irreps_out.dim)

    @staticmethod
    def backward(ctx, upstream: Tensor):
        saved = ctx.saved_tensors
        left, right, raw_weights, payload_words, packed_left, packed_right = saved[:6]
        packed_weights = saved[6] if ctx.has_weights else None
        weights = raw_weights if ctx.has_weights else None
        need_left, need_right, need_weights = ctx.needs_input_grad[1:4]
        plan: TensorProductPlan = ctx.plan
        payload: _TensorProductPlanPayload = ctx.payload

        if _higher_order_grad_active() or forward_mode_active(upstream):
            if payload.has_dense_mode and ctx.has_weights:
                plan_generic._require_plan_precision(left.dtype, ctx.input_precision, ctx.native_matmul_state)
            grad_left, grad_right, grad_weights = _plan_native_vjp(
                plan,
                upstream,
                left,
                right,
                weights,
                leading=ctx.leading,
                needs=(need_left, need_right, need_weights),
            )
            return None, grad_left, grad_right, grad_weights, None, None, None, None, None

        leading = ctx.leading
        batches = prod(leading)
        packed_upstream = upstream if len(leading) == 1 else upstream.reshape(batches, upstream.shape[-1])
        packed_grad_left, packed_grad_right, packed_grad_weights = plan_generic._run_backward(
            packed_upstream,
            packed_left,
            packed_right,
            packed_weights,
            payload_words,
            payload.offsets,
            payload.num_backward_tiles,
            plan.irreps_in1.dim,
            plan.irreps_in2.dim,
            plan.weight_numel,
            payload.has_zero_weighted_slice,
            payload.single_mode,
            payload.has_dense_mode,
            payload.block_left_channels_backward,
            payload.max_left_dim,
            payload.max_right_dim,
            ctx.input_precision,
            ctx.native_matmul_state,
            need_left=need_left,
            need_right=need_right,
            need_weights=need_weights and ctx.has_weights,
        )
        grad_left = _restore_plan_gradient(packed_grad_left, left, leading)
        grad_right = _restore_plan_gradient(packed_grad_right, right, leading)
        grad_weights = (
            _restore_plan_gradient(packed_grad_weights, weights, leading)
            if (need_weights and weights is not None)
            else None
        )
        return None, grad_left, grad_right, grad_weights, None, None, None, None, None
