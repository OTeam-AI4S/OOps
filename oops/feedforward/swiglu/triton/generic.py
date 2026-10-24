# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable
from math import prod

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.feedforward.triton import dense_mm, project_swiglu
from oops.feedforward.triton.swiglu_projection import projection_rows_aligned
from oops.matmul.triton import (
    grouped_mm_forward,
    grouped_mm_paired_weight_gradient,
    grouped_mm_weight_gradient,
)
from oops.runtime import (
    can_collapse_as_view,
    copy_cuda_operand,
    cuda_device_context,
    empty_contiguous,
    is_tracing,
    native_matmul_fp16_accumulation_enabled,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
    resolve_neg_preserving_broadcast,
)
from oops.runtime.weight_gradient import dense_weight_gradient

from .dispatch import _select_dense_tile
from .grouped import _grouped_activation

_WORKSPACE_BYTES = 256 * 1024 * 1024
ActivationConsumer = Callable[[int, Tensor, Tensor, str, int], None]
WeightAccumulators = tuple[Tensor | None, Tensor | None, Tensor | None]


def _cast_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    if value.dtype == dtype:
        return value
    # Expert banks support transposed weight descriptors. Cast 2D matrices into row-major storage.
    layout = torch.preserve_format if value.ndim == 3 else torch.contiguous_format
    return value.to(dtype, memory_format=layout)


def _prepare_input(input: Tensor, dtype: torch.dtype) -> Tensor:
    if input.dtype != dtype and input.ndim > 2:
        tracing = is_tracing(input)
        contiguous = is_contiguous(input, false_if_dde=True) if tracing else input.is_contiguous()
        if not contiguous and not can_collapse_as_view(input, 0, input.ndim - 1):
            input = (
                copy_cuda_operand(input, dtype)
                if tracing
                else resolve_neg_preserving_broadcast(input).to(dtype=dtype, memory_format=torch.contiguous_format)
            )
    return _cast_operand(input.reshape(prod(input.shape[:-1]), input.shape[-1]), dtype)


def _chunk_rows(
    hidden: int,
    dtype: torch.dtype,
    needs: tuple[bool, bool, bool, bool] | None = None,
) -> int:
    columns = hidden if needs is None else max(1, (3 * int(any(needs[:3])) + int(needs[3])) * hidden)
    return max(1, _WORKSPACE_BYTES // (dtype.itemsize * columns))


def _grouped_first_rows(rows: int, chunk_rows: int, gate_weight: Tensor, carry_slots: int) -> int:
    _, hidden, channels = gate_weight.shape
    element_size = gate_weight.element_size()
    row_bytes = hidden * element_size
    carry_bytes = 2 * hidden * channels * torch.float32.itemsize
    weight_bytes = 2 * gate_weight.numel() * element_size
    # dA is released before the gate and up gradients and their FP32 carry are allocated.
    # Keep both projection adjoints in scratch and all three hidden buffers within the original dW peak.
    peak_bytes = 2 * chunk_rows * row_bytes + carry_bytes + weight_bytes
    capacity = min(carry_bytes, _WORKSPACE_BYTES // 2, peak_bytes // 3) // row_bytes
    # A larger partial window needs the space reserved for the second live edge.
    if rows <= capacity or carry_slots == 2:
        return max(chunk_rows, min(rows, capacity))
    return chunk_rows


def _require_precision(operator: str, dtype: torch.dtype, precision: str, state: int) -> bool:
    require_native_matmul_precision_state(operator, state)
    require_triton_dot_precision(operator, dtype, None, precision)
    return dtype is torch.float16 and native_matmul_fp16_accumulation_enabled(state)


def _forward_impl(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None,
    precision: str,
    state: int,
    deferred_dtype: torch.dtype | None,
    *,
    owned_page: bool = False,
) -> Tensor:
    operator = "grouped_swiglu" if row_offsets is not None else "swiglu"
    dtype = deferred_dtype or input.dtype
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        fp16_accum = _require_precision(operator, dtype, precision, state)
        if not input.numel():
            return input if owned_page else empty_contiguous(input.shape, device=input.device, dtype=dtype)
        if not gate_weight.numel():
            return input.zero_() if owned_page else torch.zeros(input.shape, device=input.device, dtype=dtype)
        input_shape = input.shape
        if deferred_dtype is not None or input.ndim != 2:
            input = _prepare_input(input, dtype)
        if deferred_dtype is not None:
            gate_weight, up_weight, down_weight = (
                _cast_operand(value, dtype) for value in (gate_weight, up_weight, down_weight)
            )
        rows, channels = input.shape
        hidden = gate_weight.shape[-2]
        vectorized = row_offsets is None and projection_rows_aligned(input, gate_weight, up_weight)
        chunk_rows = _chunk_rows(hidden, input.dtype)
        whole_input = rows <= chunk_rows
        output = input if owned_page else torch.empty_like(input, memory_format=torch.contiguous_format)
        for start in range(0, rows, chunk_rows):
            chunk = input if whole_input else input[start : start + chunk_rows]
            destination = output if whole_input else output[start : start + chunk.shape[0]]
            if row_offsets is None:
                gate_up_cfg = _select_dense_tile(
                    chunk.shape[0],
                    hidden,
                    channels,
                    chunk.dtype,
                    "gate_up_forward",
                    chunk.device,
                    input_precision=precision,
                    vectorized=vectorized,
                )
                _, activation = project_swiglu(
                    chunk,
                    gate_weight,
                    up_weight,
                    None,
                    hidden,
                    True,
                    config=gate_up_cfg,
                    input_precision=precision,
                    fp16_accum=fp16_accum,
                )
                assert activation is not None
                down_cfg = _select_dense_tile(chunk.shape[0], channels, hidden, chunk.dtype, "gemm", chunk.device)
                dense_mm(
                    activation,
                    down_weight.transpose(0, 1),
                    config=down_cfg,
                    input_precision=precision,
                    fp16_accum=fp16_accum,
                    out=destination,
                )
            else:
                offsets = row_offsets if whole_input else (row_offsets - start).clamp(0, chunk.shape[0])
                activation, _ = _grouped_activation(
                    chunk, gate_weight, up_weight, offsets, precision, need_activation=True
                )
                assert activation is not None
                grouped_mm_forward(activation, down_weight, offsets, precision, state, out=destination)
            del destination, activation
        return output.reshape(input_shape)


def _weight_window(
    positions: Tensor, previous: Tensor | None, elements: int, slots: int
) -> tuple[Tensor, Tensor, Tensor] | None:
    r"""Reuse an edge slot when there is no other live expert at the opposite edge."""
    if not slots:
        return None
    if previous is not None and slots == 1:
        return positions, previous, previous
    following = torch.empty(elements, device=positions.device, dtype=torch.float32)
    return positions, previous if previous is not None else following, following


def _backward_impl(
    upstream: Tensor,
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    row_offsets: Tensor | None,
    precision: str,
    state: int,
    deferred_dtype: torch.dtype | None,
    needs: tuple[bool, bool, bool, bool],
    *,
    activation_consumer: ActivationConsumer | None = None,
    weight_adjoint_dtype: torch.dtype | None = None,
    weight_accumulators: WeightAccumulators | None = None,
    owned_page_rows: int | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    need_input, need_gate_weight, need_up_weight, need_down_weight = needs
    need_gate = need_input or need_gate_weight
    need_up = need_input or need_up_weight
    need_act = need_down_weight or activation_consumer is not None
    gate_only = need_up and not (need_gate or need_act)
    hidden = gate_weight.shape[-2]
    operator = "grouped_swiglu" if row_offsets is not None else "swiglu"
    dtype = deferred_dtype or input.dtype
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        fp16_accum = _require_precision(operator, dtype, precision, state)
        if not input.numel() or not gate_weight.numel():
            operands = input, gate_weight, up_weight, down_weight
            dtypes = (input.dtype, *(weight_adjoint_dtype or value.dtype for value in operands[1:]))
            dx, dg, du, dd = (
                torch.zeros((1,) * value.ndim, device=value.device, dtype=target) if needed else None
                for value, target, needed in zip(operands, dtypes, needs, strict=True)
            )
            return dx, dg, du, dd

        original = input, gate_weight, up_weight, down_weight
        if deferred_dtype is not None or input.ndim != 2:
            input = _prepare_input(input, dtype)
        if deferred_dtype is not None:
            gate_weight = _cast_operand(gate_weight, dtype)
            if not gate_only:
                up_weight = _cast_operand(up_weight, dtype)
            if need_gate or need_up:
                down_weight = _cast_operand(down_weight, dtype)
        if original[0].ndim != 2:
            upstream = resolve_neg_preserving_broadcast(upstream).reshape(input.shape)

        rows, channels = input.shape
        vectorized = row_offsets is None and projection_rows_aligned(
            input, gate_weight, gate_weight if gate_only else up_weight
        )
        if owned_page_rows is not None:
            chunk_rows = owned_page_rows
        else:
            chunk_rows = _chunk_rows(hidden, input.dtype, needs)
            if activation_consumer is not None:
                live_columns = hidden + channels
                chunk_rows = min(chunk_rows, max(1, _WORKSPACE_BYTES // (live_columns * input.element_size())))
        weight_gradient_dtype = weight_adjoint_dtype or (
            torch.float32 if row_offsets is None and rows > chunk_rows else input.dtype
        )
        pair_weights = need_gate_weight and need_up_weight
        first_rows = chunk_rows
        carry_slots = 0
        if row_offsets is not None and weight_gradient_dtype != torch.float32:
            # Each cut can split one expert. At most two edges of a window are live.
            carry_slots = min(2, gate_weight.shape[0], (rows - 1) // chunk_rows)
            if carry_slots and pair_weights and owned_page_rows is None and activation_consumer is None:
                first_rows = _grouped_first_rows(rows, chunk_rows, gate_weight, carry_slots)
        whole_input = rows <= first_rows
        down_carry: Tensor | None = None
        projection_carry: Tensor | None = None

        # A routed page owns its packed input. Each dX tile follows the final read by dW.
        grad_input: Tensor | None = input if owned_page_rows is not None and need_input else None
        grad_single_weight: Tensor | None = None
        grad_pair: tuple[Tensor, Tensor] | None = None
        grad_down_weight: Tensor | None = None
        if weight_accumulators is not None:
            gate_accumulator, up_accumulator, grad_down_weight = weight_accumulators
            if gate_accumulator is not None and up_accumulator is not None:
                grad_pair = gate_accumulator, up_accumulator
            else:
                grad_single_weight = gate_accumulator if need_gate_weight else up_accumulator

        def input_buffer() -> Tensor:
            nonlocal grad_input
            if grad_input is None:
                grad_input = torch.empty_like(input, memory_format=torch.contiguous_format)
            return grad_input

        borrow = row_offsets is None and need_input and any(needs[1:]) and not whole_input
        start = 0
        while start < rows:
            span = chunk_rows if start else first_rows
            projection_out = None
            if borrow:
                # The dX suffix holds both projection adjoints beyond the current dX rows.
                # Only dA remains in scratch, so it can use all three former hidden buffers.
                capacity = (rows - start) * channels // (channels + 2 * hidden)
                blocks = min(3, capacity // chunk_rows)
                if blocks > 1:
                    span *= blocks
                    tail = input_buffer()[start + span :].view(-1)
                    projection_out = tail[: span * 2 * hidden].view(span, 2 * hidden)
            chunk = input if whole_input else input[start : start + span]
            upstream_chunk = upstream if whole_input else upstream[start : start + span]

            if row_offsets is None:
                da: Tensor | None = None
                if need_gate or need_up:
                    da_cfg = _select_dense_tile(chunk.shape[0], hidden, channels, chunk.dtype, "gemm", chunk.device)
                    da = dense_mm(
                        upstream_chunk,
                        down_weight,
                        config=da_cfg,
                        input_precision=precision,
                        fp16_accum=fp16_accum,
                    )
                gate_up_cfg = _select_dense_tile(
                    chunk.shape[0],
                    hidden,
                    channels,
                    chunk.dtype,
                    "gate_up_backward",
                    chunk.device,
                    input_precision=precision,
                    vectorized=vectorized,
                )
                grad_projection, activation = project_swiglu(
                    chunk,
                    gate_weight,
                    gate_weight if gate_only else up_weight,
                    da,
                    hidden,
                    need_act,
                    need_gate,
                    need_up,
                    config=gate_up_cfg,
                    input_precision=precision,
                    fp16_accum=fp16_accum,
                    activation_out=da if (need_act and da is not None) else None,
                    projection_out=projection_out,
                )
                del da

                if need_down_weight:
                    assert activation is not None
                    dw_down_cfg = _select_dense_tile(
                        chunk.shape[0], channels, hidden, chunk.dtype, "weight_gradient", chunk.device
                    )
                    grad_down_weight = dense_weight_gradient(
                        upstream_chunk,
                        activation,
                        config=dw_down_cfg,
                        input_precision=precision,
                        accumulator=grad_down_weight,
                        output_dtype=weight_gradient_dtype,
                    )
                del activation

                if need_gate_weight or need_up_weight:
                    assert grad_projection is not None
                    if pair_weights:
                        dw_cfg = _select_dense_tile(
                            chunk.shape[0], 2 * hidden, channels, chunk.dtype, "weight_gradient", chunk.device
                        )
                        grad_pair = dense_weight_gradient(
                            grad_projection,
                            chunk,
                            config=dw_cfg,
                            input_precision=precision,
                            accumulator=grad_pair,
                            output_dtype=weight_gradient_dtype,
                            paired=True,
                        )
                    else:
                        single_values = grad_projection
                        if need_gate and need_up:
                            single_values = (
                                grad_projection[:, :hidden] if need_gate_weight else grad_projection[:, hidden:]
                            )
                        dw_cfg = _select_dense_tile(
                            chunk.shape[0], hidden, channels, chunk.dtype, "weight_gradient", chunk.device
                        )
                        grad_single_weight = dense_weight_gradient(
                            single_values,
                            chunk,
                            config=dw_cfg,
                            input_precision=precision,
                            accumulator=grad_single_weight,
                            output_dtype=weight_gradient_dtype,
                        )
                        del single_values

                if need_input:
                    assert grad_projection is not None
                    destination = input_buffer()
                    if not whole_input:
                        destination = destination[start : start + chunk.shape[0]]
                    dx_cfg = _select_dense_tile(
                        chunk.shape[0],
                        channels,
                        hidden if gate_only else 2 * hidden,
                        chunk.dtype,
                        "gemm",
                        chunk.device,
                    )
                    dense_mm(
                        grad_projection,
                        gate_weight,
                        config=dx_cfg,
                        input_precision=precision,
                        fp16_accum=fp16_accum,
                        out=destination,
                        right_tail=None if gate_only else up_weight,
                    )
                    del destination
                del grad_projection
            else:
                positions = row_offsets if whole_input else row_offsets - start
                offsets = positions if whole_input else positions.clamp(0, chunk.shape[0])
                slots = 0
                if not whole_input and carry_slots:
                    slots = carry_slots if start + span < rows else 1
                    positions = positions.contiguous()
                da = (
                    grouped_mm_forward(upstream_chunk, down_weight.transpose(-2, -1), offsets, precision, state)
                    if (need_gate or need_up)
                    else None
                )
                activation, grad_projection = _grouped_activation(
                    chunk,
                    gate_weight,
                    up_weight,
                    offsets,
                    precision,
                    da,
                    need_activation=need_act,
                    need_gate=need_gate,
                    need_up=need_up,
                )
                del da
                if need_down_weight:
                    assert activation is not None
                    window = _weight_window(positions, down_carry, hidden * channels, slots)
                    grad_down_weight = grouped_mm_weight_gradient(
                        upstream_chunk,
                        activation,
                        offsets,
                        precision,
                        state,
                        grad_down_weight,
                        output_dtype=weight_gradient_dtype,
                        window=window,
                    )
                    down_carry = window[2] if window is not None else None
                    del window
                if activation_consumer is not None:
                    assert activation is not None
                    activation_consumer(start, activation, offsets, precision, state)
                del activation
                if need_gate_weight or need_up_weight:
                    assert grad_projection is not None
                    elements = (1 + int(pair_weights)) * hidden * channels
                    window = _weight_window(positions, projection_carry, elements, slots)
                    if pair_weights:
                        grad_pair = grouped_mm_paired_weight_gradient(
                            grad_projection,
                            chunk,
                            offsets,
                            precision,
                            state,
                            grad_pair,
                            output_dtype=weight_gradient_dtype,
                            window=window,
                        )
                    else:
                        single_values = grad_projection
                        if need_gate and need_up:
                            single_values = (
                                grad_projection[:, :hidden] if need_gate_weight else grad_projection[:, hidden:]
                            )
                        grad_single_weight = grouped_mm_weight_gradient(
                            single_values,
                            chunk,
                            offsets,
                            precision,
                            state,
                            grad_single_weight,
                            output_dtype=weight_gradient_dtype,
                            window=window,
                        )
                        del single_values
                    projection_carry = window[2] if window is not None else None
                    del window
                if need_input:
                    assert grad_projection is not None
                    destination = input_buffer()
                    if not whole_input:
                        destination = destination[start : start + chunk.shape[0]]
                    grouped_mm_forward(
                        grad_projection,
                        gate_weight.transpose(-2, -1),
                        offsets,
                        precision,
                        state,
                        destination,
                        weight_tail=None if gate_only else up_weight.transpose(-2, -1),
                    )
                    del destination
                del grad_projection
            start += span

        del down_carry, projection_carry
        if need_input and grad_input is None:
            grad_input = input.new_empty(input.shape)
        grad_gate_weight = None
        grad_up_weight = None
        gate_dtype = weight_adjoint_dtype or gate_weight.dtype
        up_dtype = weight_adjoint_dtype or deferred_dtype or up_weight.dtype
        if grad_pair is not None:
            grad_gate_weight, grad_up_weight = grad_pair
            del grad_pair
            grad_gate_weight = grad_gate_weight.to(gate_dtype)
            grad_up_weight = grad_up_weight.to(up_dtype)
        else:
            if need_gate_weight:
                grad_gate_weight = (
                    torch.zeros_like(gate_weight, dtype=gate_dtype)
                    if grad_single_weight is None
                    else grad_single_weight.to(gate_dtype)
                )
            if need_up_weight:
                grad_up_weight = (
                    torch.zeros_like(up_weight, dtype=up_dtype)
                    if grad_single_weight is None
                    else grad_single_weight.to(up_dtype)
                )
        del grad_single_weight
        if need_down_weight:
            down_dtype = weight_adjoint_dtype or deferred_dtype or down_weight.dtype
            grad_down_weight = (
                torch.zeros_like(down_weight, dtype=down_dtype)
                if grad_down_weight is None
                else grad_down_weight.to(down_dtype)
            )
        if grad_input is not None:
            grad_input = grad_input.reshape(original[0].shape)
        gradients = grad_input, grad_gate_weight, grad_up_weight, grad_down_weight
        if deferred_dtype is None:
            return gradients
        dtypes = (original[0].dtype, *(weight_adjoint_dtype or value.dtype for value in original[1:]))
        dx, dg, du, dd = (
            None if gradient is None else gradient.to(target)
            for gradient, target in zip(gradients, dtypes, strict=True)
        )
        return dx, dg, du, dd
