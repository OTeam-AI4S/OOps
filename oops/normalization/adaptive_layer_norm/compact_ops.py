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
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    require_native_matmul_precision_state,
    triton_dot_precision,
    zeros_with_dependency,
)

from ..layer_norm.triton.backend import LAYER_NORM_STATE_FIELDS
from .layout import _prepare_adaptive_layer_norm_operands
from .native import native_adaptive_layer_norm_vjp
from .triton import bind_adaptive_layer_norm, compact, source_owned
from .triton.schedule import AdaptiveLayerNormBinding


@torch.library.custom_op("oops::_adaptive_layer_norm_compact_forward", mutates_args=(), device_types="cuda")
def _compact_forward(
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    bias: Tensor,
    norm: Tensor | None,
    input_eps: float,
    conditioning_eps: float,
    precision: str,
    native_state: int,
    guard_native_state: bool,
    needs: list[bool],
    deferred_dtype: torch.dtype | None,
) -> tuple[Tensor, Tensor, Tensor]:
    if guard_native_state:
        require_native_matmul_precision_state("adaptive_layer_norm", native_state)
    if input.numel() == 0:
        return _allocate_forward_outputs(input, conditioning, needs, deferred_dtype)
    if deferred_dtype is not None:
        input, conditioning, weight, bias, norm = _prepare_adaptive_layer_norm_operands(
            input, conditioning, weight, bias, norm, deferred_dtype
        )
    with cuda_device_context(input.device):
        plan = source_owned._training_plan(
            _binding(input, conditioning, precision),
            cast(source_owned.Needs, tuple(needs)),
            cuda_device_caps(input.device),
        )
        output, saved = compact._forward(input, conditioning, weight, bias, norm, input_eps, conditioning_eps, plan)
    if len(saved) == 2:
        return output, saved[0], saved[1]
    affine_shape = (prod(conditioning.shape[:-1]), conditioning.shape[-1]) if needs[2] else (0,)
    return output, saved[0], input.new_empty(affine_shape)


def _binding(input, conditioning, precision):
    binding = bind_adaptive_layer_norm(
        input, conditioning, input.dtype, precision, compiling=False, external_fake=False
    )
    if binding is None:
        raise RuntimeError("adaptive LayerNorm execution binding disappeared")
    return binding


def _allocate_forward_outputs(
    input: Tensor, conditioning: Tensor, needs: list[bool], dtype: torch.dtype | None
) -> tuple[Tensor, Tensor, Tensor]:
    c, k = input.shape[-1], conditioning.shape[-1]
    rows = prod(input.shape[:-1]) * torch.sym_min(c, 1)
    conditioned = prod(conditioning.shape[:-1]) * torch.sym_min(rows, 1)
    needs_statistics = torch.sym_min(k, 1) if needs[1] or needs[4] else 0
    elements = LAYER_NORM_STATE_FIELDS * rows + conditioned * (c + LAYER_NORM_STATE_FIELDS * needs_statistics)
    affine_shape = (conditioned, k) if needs[2] else (0,)
    output = empty_contiguous(input.shape, device=input.device, dtype=input.dtype if dtype is None else dtype)
    return output, input.new_empty((elements,), dtype=torch.float32), output.new_empty(affine_shape)


@torch.library.register_fake(_compact_forward)
def _forward_fake(
    input,
    conditioning,
    weight,
    bias,
    norm,
    input_eps,
    conditioning_eps,
    precision,
    native_state,
    guard_native_state,
    needs,
    deferred_dtype,
):
    return _allocate_forward_outputs(input, conditioning, needs, deferred_dtype)


@torch.library.custom_op(
    "oops::_adaptive_layer_norm_compact_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad, Tensor input, Tensor conditioning, Tensor weight, Tensor bias, Tensor? norm, "
        "Tensor cache, Tensor affine, str precision, int native_state, bool[] needs, ScalarType? deferred_dtype) "
        "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _compact_backward(
    grad: Tensor,
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    bias: Tensor,
    norm: Tensor | None,
    cache: Tensor,
    affine: Tensor,
    precision: str,
    native_state: int,
    needs: list[bool],
    deferred_dtype: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    original = (input, conditioning, weight, bias, norm)
    if input.numel() == 0:
        require_native_matmul_precision_state("adaptive_layer_norm", native_state)
        dx, dc, dw, db, dn = (
            (
                value.new_zeros(value.shape if deferred_dtype is None else (1,) * value.ndim)
                if needed and value is not None
                else None
            )
            for value, needed in zip(original, needs, strict=True)
        )
        return dx, dc, dw, db, dn
    if deferred_dtype is not None:
        condition_vjp = conditioning.shape[-1] != 0 and (needs[1] or needs[4])
        cast_input, cast_cond, cast_weight, _, cast_norm = _prepare_adaptive_layer_norm_operands(
            input,
            conditioning if condition_vjp else None,
            weight if condition_vjp else None,
            None,
            norm if condition_vjp and needs[1] else None,
            deferred_dtype,
        )
        input = cast_input
        if cast_cond is not None:
            conditioning = cast_cond
        if cast_weight is not None:
            weight = cast_weight
        if cast_norm is not None:
            norm = cast_norm
    output_dtypes = tuple(input.dtype if operand is None else operand.dtype for operand in original)
    plan = source_owned._training_plan(
        _binding(input, conditioning, precision), cast(source_owned.Needs, tuple(needs)), cuda_device_caps(input.device)
    )
    dx, dc, dw, db, dn = _run_backward(
        grad,
        input,
        conditioning,
        weight,
        norm,
        (cache, affine),
        plan,
        native_state,
        output_dtypes=cast(
            tuple[torch.dtype, torch.dtype, torch.dtype, torch.dtype, torch.dtype],
            output_dtypes,
        ),
    )
    return dx, dc, dw, db, dn


@torch.library.register_fake(_compact_backward)
def _backward_fake(
    grad, input, conditioning, weight, bias, norm, cache, affine, precision, native_state, needs, deferred_dtype
):
    live = 1 if deferred_dtype is None else torch.sym_min(1, input.numel())
    return tuple(
        value.new_empty(compact_shape(value.shape, live)) if needed and value is not None else None
        for value, needed in zip((input, conditioning, weight, bias, norm), needs, strict=True)
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_adaptive_layer_norm_compact_forward", "_adaptive_layer_norm_compact_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _setup(ctx, inputs, output):
    _, cache, affine = output
    ctx.eps = inputs[5:7]
    ctx.precision, ctx.native_state = inputs[7:9]
    ctx.needs, ctx.deferred_dtype = inputs[-2:]
    operands = inputs[:5]
    ctx.empty_gradient_metadata = None
    if statically_known_true(operands[0].numel() == 0):
        ctx.empty_gradient_metadata = tuple(
            (value.shape, value.dtype) if needed and value is not None else None
            for value, needed in zip(operands, ctx.needs, strict=True)
        )
    else:
        ctx.save_for_backward(*operands, cache, affine)
    ctx.mark_non_differentiable(cache, affine)
    ctx.set_materialize_grads(False)


def _autograd_backward(ctx, grad, _cache, _affine):
    if grad is None:
        return (None,) * 12
    if ctx.empty_gradient_metadata is not None:
        require_native_matmul_precision_state("adaptive_layer_norm", ctx.native_state)
        result = tuple(
            (
                None
                if meta is None
                else (
                    zeros_with_dependency(grad, meta[0], compact=True).to(meta[1])
                    if torch.is_grad_enabled()
                    else grad.new_zeros((), dtype=meta[1]).expand(meta[0])
                )
            )
            for meta in ctx.empty_gradient_metadata
        )
    else:
        input, conditioning, weight, bias, norm, cache, affine = ctx.saved_tensors
        if torch.is_grad_enabled():
            require_native_matmul_precision_state("adaptive_layer_norm", ctx.native_state)
            result = native_adaptive_layer_norm_vjp(
                grad,
                (input, conditioning, weight, bias, norm),
                *ctx.eps,
                ctx.needs,
                deferred_dtype=ctx.deferred_dtype,
            )
        else:
            saved = (input, conditioning, weight, bias, norm, cache, affine)
            result = _compact_backward(grad, *saved, ctx.precision, ctx.native_state, ctx.needs, ctx.deferred_dtype)
            if ctx.deferred_dtype is not None:
                live = torch.sym_min(1, input.numel())
                # Keep adjacent logical strides algebraically consistent when autograd removes a singleton axis.
                result = tuple(
                    (
                        None
                        if value is None or operand is None
                        else value.as_strided(
                            operand.shape,
                            tuple(live * stride for stride in make_contiguous_strides_for(operand.shape)),
                        )
                    )
                    for value, operand in zip(result, saved[:5], strict=True)
                )
    return (*result, None, None, None, None, None, None, None)


torch.library.register_autograd(_compact_forward, _autograd_backward, setup_context=_setup)


def _run_backward(
    grad: Tensor,
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    norm: Tensor | None,
    saved: tuple[Tensor, ...],
    plan: source_owned.CompactPlan,
    native_state: int,
    *,
    output_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype, torch.dtype, torch.dtype] | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    require_native_matmul_precision_state("adaptive_layer_norm", native_state)
    with cuda_device_context(input.device):
        return compact._backward(
            grad,
            input,
            conditioning,
            weight,
            norm,
            saved,
            plan,
            triton_dot_precision(input.dtype, None, native_state),
            output_dtypes=output_dtypes,
        )


class _EagerCompactAdaptiveLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: Tensor,
        conditioning: Tensor,
        weight: Tensor,
        bias: Tensor,
        norm: Tensor | None,
        input_eps: float,
        conditioning_eps: float,
        precision: str,
        native_state: int,
        binding: AdaptiveLayerNormBinding,
    ) -> Tensor:
        del precision
        needs = cast(source_owned.Needs, tuple(ctx.needs_input_grad[:5]))
        with cuda_device_context(input.device):
            plan = source_owned._training_plan(binding, needs, cuda_device_caps(input.device))
            output, saved = compact._forward(input, conditioning, weight, bias, norm, input_eps, conditioning_eps, plan)
        ctx.save_for_backward(input, conditioning, weight, bias, norm, *saved)
        ctx.eps = (input_eps, conditioning_eps)
        ctx.plan, ctx.native_state = plan, native_state
        return output

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return (None,) * 10
        input, conditioning, weight, bias, norm, *saved = ctx.saved_tensors
        if torch.is_grad_enabled():
            require_native_matmul_precision_state("adaptive_layer_norm", ctx.native_state)
            values = native_adaptive_layer_norm_vjp(
                grad,
                (input, conditioning, weight, bias, norm),
                *ctx.eps,
                ctx.needs_input_grad[:5],
            )
            return (*values, None, None, None, None, None)
        values = _run_backward(
            grad,
            input,
            conditioning,
            weight,
            norm,
            tuple(saved),
            ctx.plan,
            ctx.native_state,
        )
        return (*values, None, None, None, None, None)
