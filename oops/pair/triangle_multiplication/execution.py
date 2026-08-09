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
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    compact_shape,
    copy_cuda_operand,
    cuda_autocast_target_dtype,
    describe_tensor,
    empty_contiguous,
    expand_to_shape,
    is_compiling,
    is_tracing,
    native_autograd,
    needs_grad,
    require_native_matmul_precision_state,
    require_strided,
    resolve_neg_for_layout,
    restore_compact_view,
    unsupported,
)

from .layout import _group_packed_pair, _grouped_pair_shape, _transpose_mask
from .parameters import TriangleMultiplicationBiases, TriangleMultiplicationWeights
from .triton import (
    generic,
    resolve_triangle_multiplication_precisions,
    supports_triangle_multiplication,
    triton_triangle_multiplication,
)
from .triton.ops import _triangle_multiplication_arguments

_OPERATOR = "triangle_multiplication"


def _execute_layout(
    pair: Tensor,
    mask: Tensor | None,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    input_norm_eps: float,
    output_norm_eps: float,
    *,
    base_offsets: Tensor | None = None,
    packed_rank: int = 0,
    mask_rank: int = 0,
    transpose: bool = False,
) -> Tensor:
    dtype = _projection_dtype(pair, mask, weights, biases)
    unresolved = is_tracing(pair) and not statically_known_true(pair.numel() > 0)
    if statically_known_true(pair.numel() == 0) or unresolved:
        return _deferred_triangle_multiplication(
            pair,
            mask,
            weights,
            biases,
            base_offsets,
            packed_rank,
            mask_rank,
            transpose,
            direction,
            input_norm_eps,
            output_norm_eps,
            dtype,
            semantic=is_compiling(),
        )
    prepared_pair, grouped_mask, weights, biases, row_offsets, tokens = _prepare_triangle_inputs(
        pair, mask, weights, biases, dtype, base_offsets, packed_rank, mask_rank, transpose
    )
    output = _dispatch(
        prepared_pair,
        grouped_mask,
        row_offsets,
        tokens,
        direction,
        weights,
        biases,
        input_norm_eps,
        output_norm_eps,
        list(pair.shape) if packed_rank else [],
        packed_rank,
    )
    return output if packed_rank else output.reshape(pair.shape)


def _dispatch(
    pair: Tensor,
    mask: Tensor | None,
    sample_row_offsets: Tensor | None,
    num_tokens: int,
    direction: str,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
    input_norm_eps: float,
    output_norm_eps: float,
    output_shape: list[int],
    packed_rank: int,
) -> Tensor:
    if not supports_triangle_multiplication(pair, sample_row_offsets):
        raise unsupported(
            _OPERATOR,
            "requires a CUDA float16/bfloat16/float32 pair and strided weights on the pair's device "
            "in the prepared projection or normalization dtype",
            pair=describe_tensor(pair),
            pair_mask=describe_tensor(mask),
            samples=None if sample_row_offsets is None else sample_row_offsets.shape[0] - 1,
            hidden_size=weights.left_value_weight.shape[0],
            weight_dtypes=tuple(sorted({str(weight.dtype) for weight in weights})),
            weight_devices=tuple(sorted({str(weight.device) for weight in weights})),
        )
    precision, native_matmul_state = resolve_triangle_multiplication_precisions(pair.dtype)
    return triton_triangle_multiplication(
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
        semantic=is_compiling(),
        output_shape=output_shape,
        packed_rank=packed_rank,
    )


def _projection_dtype(
    pair: Tensor,
    mask: Tensor | None,
    weights: TriangleMultiplicationWeights,
    biases: TriangleMultiplicationBiases,
) -> torch.dtype:
    require_strided(_OPERATOR, pair, mask, *weights, *biases)
    amp_dtype = cuda_autocast_target_dtype(pair)

    def effective(tensor):
        return amp_dtype if amp_dtype is not None and tensor.dtype in STANDARD_FLOAT_DTYPES else tensor.dtype

    dtype = effective(pair)
    affines = (
        (weights.input_norm_weight, weights.input_norm_bias),
        (weights.output_norm_weight, weights.output_norm_bias),
    )
    if (
        not pair.is_cuda
        or dtype not in STANDARD_FLOAT_DTYPES
        or any(effective(weight) != dtype for weight in weights.projections)
        or any(weight.dtype != bias.dtype or weight.dtype not in (dtype, torch.float32) for weight, bias in affines)
    ):
        raise unsupported(
            _OPERATOR,
            "requires a CUDA float16/bfloat16/float32 pair and strided weights on the pair's device "
            "in the prepared projection or normalization dtype",
            pair=describe_tensor(pair),
        )
    for name, bias in zip(biases._fields, biases, strict=True):
        if bias is not None and effective(bias) != dtype:
            raise unsupported(_OPERATOR, "requires projection biases in the pair's dtype", bias=name)
    return dtype


def _prepare_triangle_inputs(pair, mask, weights, biases, dtype, base_offsets, packed_rank, mask_rank, transpose):
    if not packed_rank:
        pair, weights, biases = _prepare_triangle_dtype(pair, weights, biases, dtype)
    prepared_pair = _group_packed_pair(pair, packed_rank, dtype) if packed_rank else pair
    grouped_mask, row_offsets, tokens = _prepare_triangle_metadata(
        pair, mask, base_offsets, packed_rank, mask_rank, transpose
    )
    if packed_rank:
        prepared_pair, weights, biases = _prepare_triangle_dtype(prepared_pair, weights, biases, dtype)
    return prepared_pair, grouped_mask, weights, biases, row_offsets, tokens


def _deferred_triangle_multiplication(
    pair,
    mask,
    weights,
    biases,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    *,
    semantic,
):
    values = [pair, *weights, *biases.present]
    if mask is not None:
        values.append(mask)
    retain_combined = needs_grad(pair, mask, *weights[:7], *weights[8:], *biases[:4], biases.output_gate_bias)
    precision, native_state = resolve_triangle_multiplication_precisions(dtype)
    return _deferred_forward(
        values,
        [bias is not None for bias in biases],
        base_offsets,
        packed_rank,
        mask_rank,
        transpose,
        direction,
        input_eps,
        output_eps,
        dtype,
        precision,
        native_state,
        retain_combined,
        semantic,
    )[0]


def _prepare_triangle_projections(weights, biases, dtype):
    def cast(value):
        return value if value.dtype == dtype else value.to(dtype)

    projections = weights.projections
    present_biases = biases.present
    if all(value.dtype == dtype for value in (*projections, *present_biases)):
        return weights, biases
    return (
        weights.with_projections(tuple(cast(value) for value in projections)),
        biases.replace_present(tuple(cast(value) for value in present_biases)),
    )


def _prepare_triangle_dtype(pair, weights, biases, dtype):
    if is_compiling():
        pair = pair if pair.dtype == dtype else copy_cuda_operand(pair, dtype)
        return pair, weights, biases
    pair = pair if pair.dtype == dtype else pair.to(dtype)
    return pair, *_prepare_triangle_projections(weights, biases, dtype)


def _prepare_triangle_metadata(pair, mask, base_offsets, packed_rank, mask_rank, transpose):
    if not packed_rank:
        if mask is not None:
            if is_compiling():
                mask = resolve_neg_for_layout(mask)
            mask = expand_to_shape(mask, pair.shape[:-1], "pair_mask shape must broadcast to pair[..., N, N]")
        return mask, None, pair.shape[-2]

    assert base_offsets is not None
    prefix = pair.shape[packed_rank:-1]
    positions = prod(pair.shape[:packed_rank])
    if mask is not None:
        order = (*range(mask_rank, mask.dim()), *range(mask_rank))
        mask = mask.permute(order)
        if is_compiling():
            mask = resolve_neg_for_layout(mask)
        mask = mask.flatten(mask.dim() - mask_rank)
        if transpose:
            mask = _transpose_mask(mask, base_offsets, positions)
        mask = expand_to_shape(
            mask.resolve_neg(),
            (*prefix, positions),
            "nested pair_mask static prefix must broadcast to the pair",
        )

    groups = prod(prefix)
    row_offsets = base_offsets
    if not is_compiling() and base_offsets.is_inference() and not torch.is_inference_mode_enabled():
        row_offsets = base_offsets.clone()
    return mask, row_offsets, max(1, groups)


def _projection_arguments(
    inputs,
    bias_present,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    precision,
    native_state,
    *,
    normalized_pair=None,
):
    pair, *parameters = inputs
    weights = TriangleMultiplicationWeights(*parameters[:10])
    remaining = iter(parameters[10:])
    biases = TriangleMultiplicationBiases(*(next(remaining) if present else None for present in bias_present))
    mask = next(remaining, None)
    if normalized_pair is None:
        prepared_pair, grouped_mask, weights, biases, row_offsets, tokens = _prepare_triangle_inputs(
            pair, mask, weights, biases, dtype, base_offsets, packed_rank, mask_rank, transpose
        )
    else:
        prepared_pair = normalized_pair
        weights, biases = _prepare_triangle_projections(weights, biases, dtype)
        grouped_mask, row_offsets, tokens = _prepare_triangle_metadata(
            pair, mask, base_offsets, packed_rank, mask_rank, transpose
        )
    return _triangle_multiplication_arguments(
        prepared_pair,
        grouped_mask,
        row_offsets,
        direction,
        weights,
        biases,
        tokens,
        input_eps,
        output_eps,
        precision,
        native_state,
        normalized_pair=normalized_pair,
    )


_REPLAY_ARGUMENTS = (
    "Tensor[] inputs, bool[] bias_present, Tensor? base_offsets, int packed_rank, int mask_rank, "
    "bool transpose, str direction, float input_eps, float output_eps, ScalarType dtype, "
    "str precision, int native_state"
)


def _forward_shapes(inputs, packed_rank, retain_combined):
    pair = inputs[0]
    live = torch.sym_min(1, pair.numel())
    groups, positions, channels = _grouped_pair_shape(pair, packed_rank, live)
    hidden = inputs[3].shape[0]
    return pair.shape, (groups, positions, channels), (groups, hidden, positions) if retain_combined else None


@torch.library.custom_op(
    "oops::_triangle_multiplication_deferred_forward",
    mutates_args=(),
    device_types="cuda",
    schema=f"({_REPLAY_ARGUMENTS}, bool retain_combined, bool semantic) -> (Tensor, Tensor, Tensor?)",
)
def _deferred_forward(
    inputs,
    bias_present,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    precision,
    native_state,
    retain_combined,
    semantic,
):
    if semantic:
        require_native_matmul_precision_state("triangle_multiplication", native_state)
    pair = inputs[0]
    if pair.numel() == 0:
        return tuple(
            empty_contiguous(shape, device=pair.device, dtype=dtype) if shape is not None else None
            for shape in _forward_shapes(inputs, packed_rank, retain_combined)
        )
    arguments = _projection_arguments(
        inputs,
        bias_present,
        base_offsets,
        packed_rank,
        mask_rank,
        transpose,
        direction,
        input_eps,
        output_eps,
        dtype,
        precision,
        native_state,
    )
    output, combined = generic._forward(
        *arguments,
        guard_native_matmul_state=False,
        retain_combined=retain_combined,
        output_shape=pair.shape,
        packed_rank=packed_rank,
    )
    return output.reshape(pair.shape), arguments[0], combined


@_deferred_forward.register_fake
def _deferred_forward_fake(
    inputs,
    bias_present,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    precision,
    native_state,
    retain_combined,
    semantic,
):
    del (
        bias_present,
        base_offsets,
        mask_rank,
        transpose,
        direction,
        input_eps,
        output_eps,
        precision,
        native_state,
        semantic,
    )
    return tuple(
        empty_contiguous(shape, device=inputs[0].device, dtype=dtype) if shape is not None else None
        for shape in _forward_shapes(inputs, packed_rank, retain_combined)
    )


def _contiguous_gradient(gradient: Tensor) -> Tensor:
    if not gradient.is_contiguous():
        return gradient.contiguous()
    shape = gradient.shape
    if 0 in shape or 1 in shape:
        strides = make_contiguous_strides_for(shape)
        if strides != gradient.stride():
            return gradient.as_strided(shape, strides)
    return gradient


@torch.library.custom_op(
    "oops::_triangle_multiplication_layout_backward",
    mutates_args=(),
    device_types="cuda",
    schema=f"(Tensor upstream, Tensor normalized, Tensor combined, {_REPLAY_ARGUMENTS}, bool[] needs) -> Tensor[]",
)
def _deferred_backward(
    upstream,
    normalized,
    combined,
    inputs,
    bias_present,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    precision,
    native_state,
    needs,
):
    require_native_matmul_precision_state("triangle_multiplication", native_state)
    if upstream.numel() == 0:
        return [
            torch.zeros((1,) * value.ndim, device=value.device, dtype=value.dtype)
            for value, need in zip(inputs, needs, strict=True)
            if need
        ]
    with native_autograd():
        leaves = [value.detach().requires_grad_(need) for value, need in zip(inputs, needs, strict=True)]
        active = tuple(value for value, need in zip(leaves, needs, strict=True) if need)
        arguments = _projection_arguments(
            leaves,
            bias_present,
            base_offsets,
            packed_rank,
            mask_rank,
            transpose,
            direction,
            input_eps,
            output_eps,
            dtype,
            precision,
            native_state,
            normalized_pair=None if any(needs[:3]) else normalized,
        )
        projected = arguments[:16]
        projected_needs = tuple(value is not None and value.requires_grad for value in projected)
        with torch.no_grad():
            updates = generic._backward(
                upstream,
                normalized,
                *arguments[1:17],
                combined,
                *arguments[17:],
                projected_needs,
                packed_rank=packed_rank,
            )
        targets = [(value, update) for value, update in zip(projected, updates, strict=True) if update is not None]
        if not targets:
            return [torch.zeros(value.shape, device=value.device, dtype=value.dtype) for value in active]
        outputs, seeds = zip(*targets, strict=True)
        gradients = torch.autograd.grad(outputs, active, seeds, materialize_grads=True)
    return [_contiguous_gradient(gradient) for gradient in gradients]


@_deferred_backward.register_fake
def _deferred_backward_fake(
    upstream,
    normalized,
    combined,
    inputs,
    bias_present,
    base_offsets,
    packed_rank,
    mask_rank,
    transpose,
    direction,
    input_eps,
    output_eps,
    dtype,
    precision,
    native_state,
    needs,
):
    del upstream, normalized, combined, bias_present, base_offsets, packed_rank, mask_rank, transpose
    del direction, input_eps, output_eps, dtype, precision, native_state
    live = torch.sym_min(1, inputs[0].numel())
    return [
        torch.empty(compact_shape(value.shape, live), device=value.device, dtype=value.dtype)
        for value, need in zip(inputs, needs, strict=True)
        if need
    ]


def _setup_deferred_context(ctx, inputs, output):
    values, bias_present, offsets, *options = inputs
    _, normalized, combined = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(normalized, *(() if combined is None else (combined,)))
    ctx.empty_metadata = None
    if statically_known_true(values[0].numel() == 0):
        ctx.empty_metadata = tuple((value.shape, value.dtype) for value in values)
    else:
        ctx.save_for_backward(normalized, combined, offsets, *values)
    ctx.bias_present = bias_present
    ctx.options = options[:-2]


def _deferred_autograd(ctx, upstream, _grad_normalized, _grad_combined):
    needs = ctx.needs_input_grad[0]
    if upstream is None:
        return ([None] * len(needs), *((None,) * 13))
    if ctx.empty_metadata is not None:
        require_native_matmul_precision_state("triangle_multiplication", ctx.options[-1])
        gradients = [
            torch.zeros((), dtype=dtype, device=upstream.device).expand(shape) if needed else None
            for (shape, dtype), needed in zip(ctx.empty_metadata, needs, strict=True)
        ]
        return (gradients, *((None,) * 13))
    normalized, combined, offsets, *values = ctx.saved_tensors
    updates = iter(
        _deferred_backward(
            upstream,
            normalized,
            normalized if combined is None else combined,
            values,
            ctx.bias_present,
            offsets,
            *ctx.options,
            needs,
        )
    )
    live = torch.sym_min(1, values[0].numel())
    gradients = [
        restore_compact_view(next(updates), value.shape, live) if need else None
        for value, need in zip(values, needs, strict=True)
    ]
    return (gradients, *((None,) * 13))


_deferred_forward.register_autograd(_deferred_autograd, setup_context=_setup_deferred_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_triangle_multiplication_deferred_forward", "_triangle_multiplication_layout_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
