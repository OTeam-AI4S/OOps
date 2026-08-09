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

from dataclasses import replace

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.feedforward.triton import (
    DenseFFNConfig,
    DenseFFNPhase,
    DenseFFNProblem,
    dense_mm,
    project_swiglu,
)
from oops.normalization.layer_norm.triton import (
    resolve_layer_norm_backward_plan,
    triton_layer_norm_backward_into,
)
from oops.normalization.layer_norm.triton.backend import layer_norm_forward_into
from oops.runtime import (
    captured_native_matmul_precision_state,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    resolve_neg_preserving_broadcast,
    triton_dot_precision,
    triton_matmul_domain,
)
from oops.runtime.weight_gradient import dense_weight_gradient

from .profiles import SCHEDULE

_WORKSPACE_BYTES = 1 << 30


def prepare_transition_operands(input: Tensor, weights: tuple[Tensor, ...], dtype: torch.dtype):
    norm_weight, norm_bias, gate, up, down = weights
    norm_weight, norm_bias = _prepare_norm_affine(norm_weight, norm_bias, dtype)
    return _cast_input(input, dtype), (norm_weight, norm_bias, gate.to(dtype), up.to(dtype), down.to(dtype))


def resolve_transition_precisions(dtype: torch.dtype) -> int:
    return captured_native_matmul_precision_state(triton_matmul_domain(dtype))


def _resolve_dot_policy(dtype: torch.dtype, native_matmul_state: int, *, guard: bool) -> tuple[str, bool]:
    if guard:
        require_native_matmul_precision_state("transition", native_matmul_state)
    precision = triton_dot_precision(dtype, None, native_matmul_state)
    if guard:
        require_triton_dot_precision("transition", dtype, None, precision)
    fp16_accum = dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(native_matmul_state)
    return precision, fp16_accum


def _select_tile(
    rows: int,
    outputs: int,
    inputs: int,
    dtype: torch.dtype,
    phase: DenseFFNPhase,
    device: torch.device,
    *,
    input_precision: str = "ieee",
) -> DenseFFNConfig:
    aligned = (inputs * dtype.itemsize) % 16 == 0 and (outputs * dtype.itemsize) % 16 == 0
    return SCHEDULE.select(
        DenseFFNProblem(rows, outputs, inputs, dtype, phase, aligned=aligned, input_precision=input_precision),
        cuda_device_caps(device),
    )


def _prepare_norm_affine(weight: Tensor, bias: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    if weight.dtype in (dtype, torch.float32):
        return weight, bias
    return (
        weight.to(torch.float32, memory_format=torch.contiguous_format),
        bias.to(torch.float32, memory_format=torch.contiguous_format),
    )


def _cast_input(input: Tensor, dtype: torch.dtype) -> Tensor:
    if input.dtype in (dtype, torch.float32):
        return input
    return resolve_neg_preserving_broadcast(input).to(dtype, memory_format=torch.contiguous_format)


def _prepare_vector(tensor: Tensor) -> Tensor:
    return resolve_neg_preserving_broadcast(tensor).contiguous()


def _prepare_weight(weight: Tensor, dtype: torch.dtype) -> Tensor:
    return weight if weight.dtype == dtype else weight.to(dtype)


def _chunk_rows(channels: int, hidden: int, dtype: torch.dtype) -> int:
    return max(1, _WORKSPACE_BYTES // ((channels + 3 * hidden) * dtype.itemsize + 8))


def _flatten_rows(value: Tensor) -> Tensor:
    return value.unsqueeze(0) if value.ndim == 1 else value.flatten(0, -2)


def _normalization_rows(value: Tensor) -> Tensor:
    return _flatten_rows(resolve_neg_preserving_broadcast(value))


def _transition_forward_impl(
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    guard_native_matmul_state: bool,
    deferred_dtype: torch.dtype | None,
) -> Tensor:
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        projection_dtype = deferred_dtype or gate_weight.dtype
        input_precision, fp16_accum = _resolve_dot_policy(
            projection_dtype, native_matmul_state, guard=guard_native_matmul_state
        )
        hidden = gate_weight.shape[0]
        if input.numel() == 0:
            return empty_contiguous(input.shape, device=input.device, dtype=projection_dtype)
        if hidden == 0:
            return torch.zeros(input.shape, device=input.device, dtype=projection_dtype)
        if deferred_dtype is not None:
            input = _cast_input(input, deferred_dtype)
            input_norm_weight, input_norm_bias = _prepare_norm_affine(
                input_norm_weight, input_norm_bias, deferred_dtype
            )
        input_shape = input.shape
        input = _normalization_rows(input)
        rows, channels = input.shape
        input_norm_weight = _prepare_vector(input_norm_weight)
        input_norm_bias = _prepare_vector(input_norm_bias)
        gate_w = _prepare_weight(gate_weight, projection_dtype)
        up_w = _prepare_weight(up_weight, projection_dtype)
        down_w = _prepare_weight(down_weight, projection_dtype)
        output = torch.empty_like(input, dtype=projection_dtype, memory_format=torch.contiguous_format)
        chunk_rows = _chunk_rows(channels, hidden, projection_dtype)
        for begin in range(0, rows, chunk_rows):
            chunk = input[begin : begin + chunk_rows]
            destination = output[begin : begin + chunk_rows]
            # The projection consumes the normalized slice before the down GEMM overwrites it.
            layer_norm_forward_into(chunk, input_norm_weight, input_norm_bias, destination, input_norm_eps)
            gate_up_cfg = _select_tile(
                chunk.shape[0],
                hidden,
                channels,
                projection_dtype,
                "gate_up_forward",
                chunk.device,
                input_precision=input_precision,
            )
            _, activation = project_swiglu(
                destination,
                gate_w,
                up_w,
                None,
                hidden,
                True,
                config=gate_up_cfg,
                input_precision=input_precision,
                fp16_accum=fp16_accum,
            )
            assert activation is not None
            down_cfg = _select_tile(chunk.shape[0], channels, hidden, projection_dtype, "gemm", chunk.device)
            dense_mm(
                activation,
                down_w.transpose(0, 1),
                config=down_cfg,
                input_precision=input_precision,
                fp16_accum=fp16_accum,
                out=destination,
            )
            del activation
        return output.reshape(input_shape)


def _transition_backward_impl(
    upstream: Tensor,
    input: Tensor,
    input_norm_weight: Tensor,
    input_norm_bias: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    input_norm_eps: float,
    native_matmul_state: int,
    deferred_dtype: torch.dtype | None,
    need_grad_input: bool,
    need_grad_norm_weight: bool,
    need_grad_norm_bias: bool,
    need_grad_gate_weight: bool,
    need_grad_up_weight: bool,
    need_grad_down_weight: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    needs = (
        need_grad_input,
        need_grad_norm_weight,
        need_grad_norm_bias,
        need_grad_gate_weight,
        need_grad_up_weight,
        need_grad_down_weight,
    )
    operands = (input, input_norm_weight, input_norm_bias, gate_weight, up_weight, down_weight)
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        projection_dtype = upstream.dtype
        input_precision, fp16_accum = _resolve_dot_policy(projection_dtype, native_matmul_state, guard=True)
        hidden = gate_weight.shape[0]
        if input.numel() == 0 or hidden == 0:
            z0, z1, z2, z3, z4, z5 = (
                torch.zeros((1,) * value.ndim, device=value.device, dtype=value.dtype) if need else None
                for value, need in zip(operands, needs, strict=True)
            )
            return z0, z1, z2, z3, z4, z5
        need_affine = any(needs[:3])
        need_gate = need_affine or need_grad_gate_weight
        need_up = need_affine or need_grad_up_weight
        gate_only = need_up and not (need_gate or need_grad_down_weight)
        if deferred_dtype is not None:
            input = _cast_input(input, deferred_dtype)
            input_norm_weight, input_norm_bias = _prepare_norm_affine(
                input_norm_weight, input_norm_bias, deferred_dtype
            )
        input = _normalization_rows(input)
        upstream = _flatten_rows(resolve_neg_preserving_broadcast(upstream))
        rows, channels = input.shape
        input_norm_weight = _prepare_vector(input_norm_weight)
        input_norm_bias = _prepare_vector(input_norm_bias)
        chunk_rows = _chunk_rows(channels, hidden, projection_dtype)
        whole_input = rows <= chunk_rows
        weight_gradient_dtype = projection_dtype if whole_input else torch.float32
        norm_plan = resolve_layer_norm_backward_plan(input[:chunk_rows]) if need_affine else None
        down_w = _prepare_weight(down_weight, projection_dtype) if (need_gate or need_up) else None
        gate_w = _prepare_weight(gate_weight, projection_dtype)
        up_w = gate_w if gate_only else _prepare_weight(up_weight, projection_dtype)

        grad_input: Tensor | None = None
        pair_weights = need_grad_gate_weight and need_grad_up_weight
        grad_pair: tuple[Tensor, Tensor] | None = None
        grad_single_weight: Tensor | None = None
        grad_down_weight: Tensor | None = None
        grad_norm_weight = (
            torch.empty_like(input_norm_weight, memory_format=torch.contiguous_format)
            if (whole_input and need_grad_norm_weight)
            else None
        )
        grad_norm_bias = (
            torch.empty_like(input_norm_bias, memory_format=torch.contiguous_format)
            if (whole_input and need_grad_norm_bias)
            else None
        )
        norm_accumulators: list[Tensor | None] = [None, None]

        for begin in range(0, rows, chunk_rows):
            chunk = input[begin : begin + chunk_rows]
            upstream_chunk = upstream[begin : begin + chunk_rows]
            grad_input_chunk = grad_input[begin : begin + chunk_rows] if grad_input is not None else None
            if grad_input_chunk is not None and input.dtype == projection_dtype:
                affine = grad_input_chunk
            else:
                affine = upstream.new_empty((chunk.shape[0], channels))

            layer_norm_forward_into(chunk, input_norm_weight, input_norm_bias, affine, input_norm_eps)
            da: Tensor | None = None
            if down_w is not None:
                da_cfg = _select_tile(chunk.shape[0], hidden, channels, projection_dtype, "gemm", chunk.device)
                da = dense_mm(
                    upstream_chunk,
                    down_w,
                    config=da_cfg,
                    input_precision=input_precision,
                    fp16_accum=fp16_accum,
                )
            gate_up_cfg = _select_tile(
                chunk.shape[0],
                hidden,
                channels,
                projection_dtype,
                "gate_up_backward",
                chunk.device,
                input_precision=input_precision,
            )
            grad_projection, activation = project_swiglu(
                affine,
                gate_w,
                up_w,
                da,
                hidden,
                need_grad_down_weight,
                need_gate,
                need_up,
                config=gate_up_cfg,
                input_precision=input_precision,
                fp16_accum=fp16_accum,
                activation_out=da if (need_grad_down_weight and da is not None) else None,
            )
            del da

            if need_grad_gate_weight or need_grad_up_weight:
                assert grad_projection is not None
                if pair_weights:
                    dw_cfg = _select_tile(
                        chunk.shape[0], 2 * hidden, channels, projection_dtype, "weight_gradient", chunk.device
                    )
                    grad_pair = dense_weight_gradient(
                        grad_projection,
                        affine,
                        config=dw_cfg,
                        input_precision=input_precision,
                        accumulator=grad_pair,
                        output_dtype=weight_gradient_dtype,
                        paired=True,
                    )
                else:
                    single_values = grad_projection
                    if need_gate and need_up:
                        single_values = (
                            grad_projection[:, :hidden] if need_grad_gate_weight else grad_projection[:, hidden:]
                        )
                    dw_cfg = _select_tile(
                        chunk.shape[0], hidden, channels, projection_dtype, "weight_gradient", chunk.device
                    )
                    grad_single_weight = dense_weight_gradient(
                        single_values,
                        affine,
                        config=dw_cfg,
                        input_precision=input_precision,
                        accumulator=grad_single_weight,
                        output_dtype=weight_gradient_dtype,
                    )

            if not need_affine:
                del grad_projection
            if need_grad_down_weight:
                assert activation is not None
                dw_down_cfg = _select_tile(
                    chunk.shape[0], channels, hidden, projection_dtype, "weight_gradient", chunk.device
                )
                grad_down_weight = dense_weight_gradient(
                    upstream_chunk,
                    activation,
                    config=dw_down_cfg,
                    input_precision=input_precision,
                    accumulator=grad_down_weight,
                    output_dtype=weight_gradient_dtype,
                )
            del activation

            if need_affine:
                assert grad_projection is not None
                grad_affine = affine
                dx_cfg = _select_tile(
                    chunk.shape[0],
                    channels,
                    hidden if gate_only else 2 * hidden,
                    projection_dtype,
                    "gemm",
                    chunk.device,
                )
                dense_mm(
                    grad_projection,
                    gate_w,
                    config=dx_cfg,
                    input_precision=input_precision,
                    fp16_accum=fp16_accum,
                    out=grad_affine,
                    right_tail=None if gate_only else up_w,
                )
                del grad_projection
                if need_grad_input and grad_input is None:
                    grad_input = torch.empty_like(input, memory_format=torch.contiguous_format)
                    grad_input_chunk = grad_input[begin : begin + chunk_rows]
                assert norm_plan is not None
                plan = replace(norm_plan, grid=(_ceil_div(chunk.shape[0], norm_plan.block_rows),))
                nw_update, nb_update = triton_layer_norm_backward_into(
                    grad_affine,
                    chunk,
                    input_norm_weight,
                    input_norm_bias,
                    None,
                    None,
                    input_norm_eps,
                    grad_input_chunk,
                    need_grad_norm_weight,
                    need_grad_norm_bias,
                    plan=plan,
                    grad_weight=grad_norm_weight,
                    grad_bias=grad_norm_bias,
                )
                if not whole_input:
                    for index, value in enumerate((nw_update, nb_update)):
                        if value is not None:
                            acc = norm_accumulators[index]
                            if acc is None:
                                norm_accumulators[index] = value.to(torch.float32)
                            else:
                                acc.add_(value)
                del grad_affine
            del affine

        if not whole_input:
            grad_norm_weight = (
                norm_accumulators[0].to(input_norm_weight.dtype) if norm_accumulators[0] is not None else None
            )
            grad_norm_bias = (
                norm_accumulators[1].to(input_norm_bias.dtype) if norm_accumulators[1] is not None else None
            )
        grad_gate_weight = grad_up_weight = None
        if grad_pair is not None:
            grad_gate_weight = grad_pair[0].to(projection_dtype)
            grad_up_weight = grad_pair[1].to(projection_dtype)
        elif grad_single_weight is not None:
            if need_grad_gate_weight:
                grad_gate_weight = grad_single_weight.to(projection_dtype)
            if need_grad_up_weight:
                grad_up_weight = grad_single_weight.to(projection_dtype)
        if grad_down_weight is not None:
            grad_down_weight = grad_down_weight.to(projection_dtype)
        if grad_input is not None:
            grad_input = grad_input.reshape(operands[0].shape)
        gradients = grad_input, grad_norm_weight, grad_norm_bias, grad_gate_weight, grad_up_weight, grad_down_weight
        if deferred_dtype is None:
            return gradients
        c0, c1, c2, c3, c4, c5 = (
            None if gradient is None else gradient.to(operand.dtype)
            for gradient, operand in zip(gradients, operands, strict=True)
        )
        return c0, c1, c2, c3, c4, c5
