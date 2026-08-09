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

from typing import cast

import torch
from torch import Tensor
from torch._prims_common import make_contiguous_strides_for

from oops.normalization.layer_norm.triton import triton_layer_norm
from oops.normalization.layer_norm.triton.backend import layer_norm_forward_into
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    captured_native_matmul_precision_state,
    forward_mode_active,
    plain_tensor_call,
    triton_dot_precision,
    triton_matmul_domain,
)

from ..layout import _grouped_pair_shape
from ..parameters import TriangleMultiplicationBiases, TriangleMultiplicationWeights
from . import generic

type _TriangleOperands = tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]
type _TriangleArguments = tuple[*_TriangleOperands, str, int, float, str, int]


def resolve_triangle_multiplication_precisions(dtype: torch.dtype) -> tuple[str, int]:
    native_matmul_state = captured_native_matmul_precision_state(triton_matmul_domain(dtype))
    return triton_dot_precision(dtype, None, native_matmul_state), native_matmul_state


def supports_triangle_multiplication(pair: Tensor, sample_row_offsets: Tensor | None) -> bool:
    return (
        pair.is_cuda
        and pair.dim() >= 3
        and pair.dtype in STANDARD_FLOAT_DTYPES
        and (
            sample_row_offsets is None
            or (
                pair.dim() == 3
                and sample_row_offsets.device == pair.device
                and sample_row_offsets.dtype is torch.int64
                and sample_row_offsets.dim() == 1
                and sample_row_offsets.shape[0] > 0
                and sample_row_offsets.is_contiguous()
            )
        )
    )


def triton_triangle_multiplication(
    pair: Tensor,
    mask: Tensor | None,
    sample_row_offsets: Tensor | None,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    num_tokens: int,
    input_norm_eps: float,
    output_norm_eps: float,
    precision: str,
    native_matmul_state: int,
    semantic: bool,
    output_shape: list[int],
    packed_rank: int,
) -> Tensor:
    operands = (pair, mask, *weights, *biases.present)
    eager = not semantic and plain_tensor_call(*operands) and not forward_mode_active(*operands)
    lean = eager and not (
        torch.is_grad_enabled() and any(operand.requires_grad for operand in operands if operand is not None)
    )
    arguments = _triangle_multiplication_arguments(
        pair,
        mask,
        sample_row_offsets,
        direction,
        weights,
        biases,
        num_tokens,
        input_norm_eps,
        output_norm_eps,
        precision,
        native_matmul_state,
        direct=lean,
    )
    if lean:
        output, _combined = generic._forward(
            *arguments,
            guard_native_matmul_state=False,
            retain_combined=False,
            output_shape=output_shape,
            packed_rank=packed_rank,
        )
    else:
        retain_combined = torch.is_grad_enabled() and any(
            operand.requires_grad
            for index, operand in enumerate(arguments[:16])
            if index not in (7, 14) and operand is not None
        )
        if eager:
            output, _combined = _EagerTriangle.apply(*arguments, retain_combined, output_shape, packed_rank)
        else:
            output, _combined, _projections = _triangle_multiplication_forward(
                *arguments, semantic, retain_combined, output_shape, packed_rank
            )
    return output


def _triangle_multiplication_arguments(
    pair: Tensor,
    mask: Tensor | None,
    sample_row_offsets: Tensor | None,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    num_tokens: int,
    input_norm_eps: float,
    output_norm_eps: float,
    precision: str,
    native_matmul_state: int,
    *,
    direct: bool = False,
    normalized_pair: Tensor | None = None,
) -> _TriangleArguments:
    if normalized_pair is None:
        normalized_pair = _input_layer_norm(
            pair, weights.input_norm_weight, weights.input_norm_bias, input_norm_eps, direct=direct
        )
        # Round normalization output to the prepared projection dtype before the GEMM.
        if normalized_pair.dtype != pair.dtype:
            normalized_pair = normalized_pair.to(pair.dtype)
        if sample_row_offsets is None:
            normalized_pair = normalized_pair.reshape(_grouped_pair_shape(pair, packed_rank=0))
    if mask is not None and (
        mask.dtype.is_complex
        or (mask.dtype.is_floating_point and mask.dtype not in (*STANDARD_FLOAT_DTYPES, torch.float64))
    ):
        mask = mask.to(pair.dtype)
    return (
        normalized_pair,
        weights.left_value_weight,
        weights.left_gate_weight,
        weights.right_value_weight,
        weights.right_gate_weight,
        mask,
        weights.output_norm_weight,
        weights.output_norm_bias,
        weights.output_weight,
        weights.output_gate_weight,
        *biases,
        sample_row_offsets,
        direction,
        num_tokens,
        output_norm_eps,
        precision,
        native_matmul_state,
    )


def _input_layer_norm(pair: Tensor, weight: Tensor, bias: Tensor, eps: float, *, direct: bool) -> Tensor:
    if direct and type(eps) in (float, int):
        output = torch.empty(pair.shape, device=pair.device, dtype=pair.dtype)
        layer_norm_forward_into(pair, weight, bias, output, float(eps))
        return output
    return triton_layer_norm(pair, weight, bias, eps)


_TENSOR_ARGUMENTS = (
    "Tensor normalized_pair, Tensor left_value_weight, Tensor left_gate_weight, "
    "Tensor right_value_weight, Tensor right_gate_weight, Tensor? mask, "
    "Tensor output_norm_weight, Tensor output_norm_bias, Tensor output_weight, Tensor output_gate_weight, "
    "Tensor? left_value_bias, Tensor? left_gate_bias, Tensor? right_value_bias, Tensor? right_gate_bias, "
    "Tensor? output_bias, Tensor? output_gate_bias, Tensor? sample_row_offsets"
)


_FORWARD_SCHEMA = (
    f"({_TENSOR_ARGUMENTS}, str direction, SymInt num_tokens, float eps, str precision, "
    "int native_matmul_state, bool guard_native_matmul_state, bool retain_combined, "
    "SymInt[] output_shape, int packed_rank) "
    "-> (Tensor, Tensor?, Tensor?)"
)


_BACKWARD_SCHEMA = (
    f"(Tensor upstream, {_TENSOR_ARGUMENTS}, Tensor combined, str direction, SymInt num_tokens, float eps, "
    "str precision, int native_matmul_state, int packed_rank, bool need_grad_pair, "
    "bool need_grad_left_value_weight, bool need_grad_left_gate_weight, bool need_grad_right_value_weight, "
    "bool need_grad_right_gate_weight, "
    "bool need_grad_mask, bool need_grad_output_norm_weight, bool need_grad_output_norm_bias, "
    "bool need_grad_output_weight, bool need_grad_output_gate_weight, bool need_grad_left_value_bias, "
    "bool need_grad_left_gate_bias, bool need_grad_right_value_bias, bool need_grad_right_gate_bias, "
    "bool need_grad_output_bias, bool need_grad_output_gate_bias) -> "
    "(Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


_PROJECTION_SLOTS = (1, 2, 3, 4, *range(8, 16))


def _projection_cast_layout(tensors):
    pair = tensors[0]
    # Preserve alignment of each contiguous projection within the shared allocation.
    alignment = 256 // pair.dtype.itemsize
    layout = []
    offset = 0
    for slot in _PROJECTION_SLOTS:
        value = tensors[slot]
        if value is not None and value.dtype != pair.dtype:
            layout.append((slot, offset))
            offset += (value.numel() + alignment - 1) // alignment * alignment
    return layout, offset


def _projection_views(tensors, packed, layout):
    prepared = list(tensors)
    for slot, offset in layout:
        shape = tensors[slot].shape
        prepared[slot] = packed.as_strided(shape, make_contiguous_strides_for(shape), offset)
    return tuple(prepared)


def _pack_projection_casts(tensors: _TriangleOperands) -> tuple[_TriangleOperands, Tensor | None]:
    layout, size = _projection_cast_layout(tensors)
    if not layout:
        return tensors, None
    pair = tensors[0]
    packed = torch.empty((size,), device=pair.device, dtype=pair.dtype)
    prepared = _projection_views(tensors, packed, layout)
    sources, destinations = [], []
    for slot, _ in layout:
        value, destination = cast(Tensor, tensors[slot]), prepared[slot]
        if value.is_neg() or not value.is_contiguous():
            destination.copy_(value)
        else:
            sources.append(value)
            destinations.append(destination)
    if sources:
        torch._foreach_copy_(destinations, sources)
    return prepared, packed


@torch.library.custom_op(
    "oops::_triangle_multiplication_packed_projection_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_FORWARD_SCHEMA,
)
def _triangle_multiplication_forward(
    normalized_pair: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    mask: Tensor | None,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    sample_row_offsets: Tensor | None,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    retain_combined: bool,
    output_shape: list[int],
    packed_rank: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    tensors = (
        normalized_pair,
        left_value_weight,
        left_gate_weight,
        right_value_weight,
        right_gate_weight,
        mask,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
        left_value_bias,
        left_gate_bias,
        right_value_bias,
        right_gate_bias,
        output_bias,
        output_gate_bias,
        sample_row_offsets,
    )
    tensors, packed = _pack_projection_casts(tensors)
    result, combined = generic._forward(
        *tensors,
        direction,
        num_tokens,
        eps,
        precision,
        native_matmul_state,
        guard_native_matmul_state,
        retain_combined,
        output_shape=output_shape,
        packed_rank=packed_rank,
    )
    return result, combined, packed


@torch.library.register_fake(_triangle_multiplication_forward)
def _triangle_multiplication_forward_fake(
    normalized_pair: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    mask: Tensor | None,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    sample_row_offsets: Tensor | None,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    retain_combined: bool,
    output_shape: list[int],
    packed_rank: int,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    del sample_row_offsets, direction, num_tokens, eps, precision, native_matmul_state, guard_native_matmul_state
    num_groups, num_positions, pair_size = normalized_pair.shape
    hidden_size = left_value_weight.shape[0]
    tensors = (
        normalized_pair,
        left_value_weight,
        left_gate_weight,
        right_value_weight,
        right_gate_weight,
        mask,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
        left_value_bias,
        left_gate_bias,
        right_value_bias,
        right_gate_bias,
        output_bias,
        output_gate_bias,
    )
    layout, size = _projection_cast_layout(tensors)
    packed = torch.empty((size,), device=normalized_pair.device, dtype=normalized_pair.dtype) if layout else None
    combined = None
    if retain_combined:
        combined = normalized_pair.new_empty((num_groups, hidden_size, num_positions * torch.sym_min(pair_size, 1)))
    return (
        normalized_pair.new_empty(output_shape if packed_rank else (num_groups, num_positions, pair_size)),
        combined,
        packed,
    )


@torch.library.custom_op(
    "oops::_triangle_multiplication_prepared_backward", mutates_args=(), device_types="cuda", schema=_BACKWARD_SCHEMA
)
def _triangle_multiplication_backward(
    upstream: Tensor,
    normalized_pair: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    mask: Tensor | None,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    sample_row_offsets: Tensor | None,
    combined: Tensor,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    packed_rank: int,
    need_grad_pair: bool,
    need_grad_left_value_weight: bool,
    need_grad_left_gate_weight: bool,
    need_grad_right_value_weight: bool,
    need_grad_right_gate_weight: bool,
    need_grad_mask: bool,
    need_grad_output_norm_weight: bool,
    need_grad_output_norm_bias: bool,
    need_grad_output_weight: bool,
    need_grad_output_gate_weight: bool,
    need_grad_left_value_bias: bool,
    need_grad_left_gate_bias: bool,
    need_grad_right_value_bias: bool,
    need_grad_right_gate_bias: bool,
    need_grad_output_bias: bool,
    need_grad_output_gate_bias: bool,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    gradients = generic._backward(
        upstream,
        normalized_pair,
        left_value_weight,
        left_gate_weight,
        right_value_weight,
        right_gate_weight,
        mask,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
        left_value_bias,
        left_gate_bias,
        right_value_bias,
        right_gate_bias,
        output_bias,
        output_gate_bias,
        sample_row_offsets,
        combined,
        direction,
        num_tokens,
        eps,
        precision,
        native_matmul_state,
        (
            need_grad_pair,
            need_grad_left_value_weight,
            need_grad_left_gate_weight,
            need_grad_right_value_weight,
            need_grad_right_gate_weight,
            need_grad_mask,
            need_grad_output_norm_weight,
            need_grad_output_norm_bias,
            need_grad_output_weight,
            need_grad_output_gate_weight,
            need_grad_left_value_bias,
            need_grad_left_gate_bias,
            need_grad_right_value_bias,
            need_grad_right_gate_bias,
            need_grad_output_bias,
            need_grad_output_gate_bias,
        ),
        packed_rank=packed_rank,
    )
    return tuple(gradients)  # type: ignore[return-value]


@torch.library.register_fake(_triangle_multiplication_backward)
def _triangle_multiplication_backward_fake(
    upstream: Tensor,
    normalized_pair: Tensor,
    left_value_weight: Tensor,
    left_gate_weight: Tensor,
    right_value_weight: Tensor,
    right_gate_weight: Tensor,
    mask: Tensor | None,
    output_norm_weight: Tensor,
    output_norm_bias: Tensor,
    output_weight: Tensor,
    output_gate_weight: Tensor,
    left_value_bias: Tensor | None,
    left_gate_bias: Tensor | None,
    right_value_bias: Tensor | None,
    right_gate_bias: Tensor | None,
    output_bias: Tensor | None,
    output_gate_bias: Tensor | None,
    sample_row_offsets: Tensor | None,
    combined: Tensor,
    direction: str,
    num_tokens: int,
    eps: float,
    precision: str,
    native_matmul_state: int,
    packed_rank: int,
    need_grad_pair: bool,
    need_grad_left_value_weight: bool,
    need_grad_left_gate_weight: bool,
    need_grad_right_value_weight: bool,
    need_grad_right_gate_weight: bool,
    need_grad_mask: bool,
    need_grad_output_norm_weight: bool,
    need_grad_output_norm_bias: bool,
    need_grad_output_weight: bool,
    need_grad_output_gate_weight: bool,
    need_grad_left_value_bias: bool,
    need_grad_left_gate_bias: bool,
    need_grad_right_value_bias: bool,
    need_grad_right_gate_bias: bool,
    need_grad_output_bias: bool,
    need_grad_output_gate_bias: bool,
) -> tuple[Tensor | None, ...]:
    del upstream, sample_row_offsets, combined, direction, num_tokens, eps, precision, native_matmul_state, packed_rank
    needs = (
        need_grad_pair,
        need_grad_left_value_weight,
        need_grad_left_gate_weight,
        need_grad_right_value_weight,
        need_grad_right_gate_weight,
        need_grad_mask,
        need_grad_output_norm_weight,
        need_grad_output_norm_bias,
        need_grad_output_weight,
        need_grad_output_gate_weight,
        need_grad_left_value_bias,
        need_grad_left_gate_bias,
        need_grad_right_value_bias,
        need_grad_right_gate_bias,
        need_grad_output_bias,
        need_grad_output_gate_bias,
    )
    tensors = (
        normalized_pair,
        left_value_weight,
        left_gate_weight,
        right_value_weight,
        right_gate_weight,
        mask,
        output_norm_weight,
        output_norm_bias,
        output_weight,
        output_gate_weight,
        left_value_bias,
        left_gate_bias,
        right_value_bias,
        right_gate_bias,
        output_bias,
        output_gate_bias,
    )
    return tuple(
        torch.empty_like(tensor, memory_format=torch.contiguous_format) if needed and tensor is not None else None
        for tensor, needed in zip(tensors, needs, strict=True)
    )


def _setup_context(ctx, inputs, output) -> None:
    tensors = inputs[:17]
    direction, num_tokens, eps, precision, native_matmul_state = inputs[17:22]
    _guard, _retain_combined, _output_shape, ctx.packed_rank = inputs[22:]
    _result, combined, packed = output
    ctx.set_materialize_grads(False)
    ctx.input_dtypes = None
    ctx.mark_non_differentiable(*(value for value in (combined, packed) if value is not None))
    if packed is not None:
        ctx.input_dtypes = tuple(value.dtype if value is not None else None for value in tensors[:16])
        layout, _ = _projection_cast_layout(tensors)
        tensors = _projection_views(tensors, packed, layout)
    ctx.save_for_backward(*tensors, combined)
    ctx.direction = direction
    ctx.num_tokens = num_tokens
    ctx.eps = eps
    ctx.precision = precision
    ctx.native_matmul_state = native_matmul_state


def _autograd_backward(ctx, upstream: Tensor, _grad_combined: Tensor | None, _grad_packed: Tensor | None = None):
    *tensors, combined = ctx.saved_tensors
    ctx.maybe_clear_saved_tensors()
    gradients = _triangle_multiplication_backward(
        upstream,
        *tensors,
        tensors[0] if combined is None else combined,
        ctx.direction,
        ctx.num_tokens,
        ctx.eps,
        ctx.precision,
        ctx.native_matmul_state,
        ctx.packed_rank,
        *ctx.needs_input_grad[:16],
    )
    if ctx.input_dtypes is not None:
        gradients = tuple(
            gradient if gradient is None or gradient.dtype == dtype else gradient.to(dtype)
            for gradient, dtype in zip(gradients, ctx.input_dtypes, strict=True)
        )
    return (*gradients, *((None,) * (len(ctx.needs_input_grad) - len(gradients))))


class _EagerTriangle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *arguments):
        *tensors, retain_combined, output_shape, packed_rank = arguments
        output = generic._forward(
            *tensors,
            guard_native_matmul_state=False,
            retain_combined=retain_combined,
            output_shape=output_shape,
            packed_rank=packed_rank,
        )
        _setup_context(ctx, (*tensors, False, retain_combined, output_shape, packed_rank), (*output, None))
        return output

    @staticmethod
    def backward(ctx, upstream, grad_combined):
        if torch.is_grad_enabled():
            return _autograd_backward(ctx, upstream, grad_combined)
        *tensors, combined = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        gradients = generic._backward(
            upstream,
            *tensors,
            tensors[0] if combined is None else combined,
            ctx.direction,
            ctx.num_tokens,
            ctx.eps,
            ctx.precision,
            ctx.native_matmul_state,
            ctx.needs_input_grad[:16],
            packed_rank=ctx.packed_rank,
        )
        return (*gradients, *((None,) * (len(ctx.needs_input_grad) - len(gradients))))


torch.library.register_autograd(_triangle_multiplication_forward, _autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_triangle_multiplication_packed_projection_forward", "_triangle_multiplication_prepared_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
