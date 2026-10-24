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

from collections.abc import Callable
from math import prod

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.core._math import _ceil_div
from oops.feedforward.triton.swiglu_projection import project_swiglu
from oops.matmul.triton import (
    grouped_mm_forward,
    grouped_mm_paired_weight_gradient,
    grouped_mm_weight_gradient,
)
from oops.runtime import (
    HALF_DTYPES,
    can_collapse_as_view,
    copy_cuda_operand,
    cuda_device_context,
    empty_contiguous,
    float32_accumulating_matmul,
    is_compiling,
    is_external_fake,
    require_native_matmul_precision_state,
)

from .dispatch import _dense_projection_tile, _grouped_gradient_layout
from .grouped import _grouped_activation
from .kernel import _silu_product

_WORKSPACE_BYTES = 256 * 1024 * 1024


def _prepare_input(input: Tensor, dtype: torch.dtype) -> Tensor:
    if input.dtype != dtype and input.ndim > 2:
        tracing = is_compiling() or is_external_fake(input)
        contiguous = is_contiguous(input, false_if_dde=True) if tracing else input.is_contiguous()
        if not contiguous and not can_collapse_as_view(input, 0, input.ndim - 1):
            input = (
                copy_cuda_operand(input, dtype)
                if tracing
                else input.to(dtype=dtype, memory_format=torch.contiguous_format)
            )
    return input.reshape(prod(input.shape[:-1]), input.shape[-1]).to(dtype)


def _chunk_rows(
    hidden: int,
    dtype: torch.dtype,
    needs: tuple[bool, bool, bool, bool] | None = None,
    *,
    grouped: bool = False,
) -> int:
    if grouped:
        columns = hidden if needs is None else (3 * int(any(needs[:3])) + int(needs[3])) * hidden
    else:
        columns = 3 * hidden if needs is None else (2 + int(any(needs[:3])) + int(needs[3])) * hidden
    return max(1, _WORKSPACE_BYTES // (dtype.itemsize * columns))


def _activation(
    projections: Tensor,
    grad: Tensor | None = None,
    *,
    need_activation: bool = False,
    need_gate: bool = False,
    need_up: bool = False,
    gate_only: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    hidden = projections.shape[-1] if gate_only else projections.shape[-1] // 2
    count = projections.shape[0] * hidden
    activation = None
    if need_activation:
        if not need_gate:
            activation = projections[:, :hidden]
        elif not need_up:
            activation = projections[:, hidden:]
        else:
            # The fresh dActivation is read elementwise before it is overwritten.
            assert grad is not None
            activation = grad
    if count:
        _silu_product[(_ceil_div(count, 256),)](
            projections,
            grad if grad is not None else projections,
            activation if activation is not None else projections,
            count,
            hidden,
            activation.stride(0) if activation is not None else 0,
            need_activation,
            need_gate,
            need_up,
            gate_only,
            256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return activation, projections if need_gate or need_up else None


def _project(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor | None,
    precision: str,
    state: int,
    out: Tensor | None = None,
) -> Tensor:
    if offsets is None:
        return torch.mm(input, weight.transpose(0, 1), out=out)
    return grouped_mm_forward(input, weight, offsets, precision, state, out=out)


def _weight_gradient(
    grad: Tensor,
    input: Tensor,
    offsets: Tensor | None,
    precision: str,
    state: int,
    accumulator: Tensor | None,
    *,
    output_dtype: torch.dtype = torch.float32,
) -> Tensor:
    if offsets is None:
        gradient = float32_accumulating_matmul(grad.transpose(0, 1), input)
        if accumulator is None:
            return gradient
        return accumulator.add_(gradient)
    return grouped_mm_weight_gradient(grad, input, offsets, precision, state, accumulator, output_dtype=output_dtype)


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
    project: Callable[..., Tensor] = _project,
) -> Tensor:
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        require_native_matmul_precision_state("swiglu", state)
        if not input.numel():
            return empty_contiguous(input.shape, device=input.device, dtype=deferred_dtype or input.dtype)
        if not gate_weight.numel():
            return torch.zeros(input.shape, device=input.device, dtype=deferred_dtype or input.dtype)
        input_shape = input.shape
        if deferred_dtype is not None or input.ndim != 2:
            input = _prepare_input(input, deferred_dtype or input.dtype)
        if deferred_dtype is not None:
            gate_weight, up_weight, down_weight = (
                value.to(deferred_dtype) for value in (gate_weight, up_weight, down_weight)
            )
        if row_offsets is not None:
            row_offsets = row_offsets.contiguous()
        hidden = gate_weight.shape[-2]
        tile = _dense_projection_tile(input, hidden) if row_offsets is None else None
        chunk_rows = _chunk_rows(hidden, input.dtype, grouped=row_offsets is not None)
        whole_input = input.shape[0] <= chunk_rows
        if row_offsets is None:
            down_weight = down_weight.resolve_neg()
        projection_weight = torch.cat((gate_weight, up_weight), dim=-2) if row_offsets is None else None
        output = torch.empty_like(input, memory_format=torch.contiguous_format)
        for start in range(0, input.shape[0], chunk_rows):
            chunk = input if whole_input else input[start : start + chunk_rows]
            offsets = (
                row_offsets if row_offsets is None or whole_input else (row_offsets - start).clamp(0, chunk.shape[0])
            )
            if offsets is None:
                assert projection_weight is not None
                if tile is None:
                    projections = project(chunk, projection_weight, offsets, precision, state)
                    activation, _ = _activation(projections, need_activation=True)
                    del projections
                else:
                    bm, bn, bk, warps, stages = tile
                    _, activation = project_swiglu(
                        chunk,
                        projection_weight,
                        None,
                        hidden,
                        True,
                        block_m=bm,
                        block_n=bn,
                        block_k=bk,
                        num_warps=warps,
                        num_stages=stages,
                    )
            else:
                activation, _ = _grouped_activation(
                    chunk, gate_weight, up_weight, offsets, precision, need_activation=True
                )
            destination = output if whole_input else output[start : start + chunk.shape[0]]
            project(activation, down_weight, offsets, precision, state, destination)
            del destination
            del activation
        return output.reshape(input_shape)


def _backward_impl(
    grad: Tensor,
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
    project: Callable[..., Tensor] = _project,
    weight_gradient: Callable[..., Tensor] = _weight_gradient,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    need_input, need_gate_weight, need_up_weight, need_down_weight = needs
    need_gate = need_input or need_gate_weight
    need_up = need_input or need_up_weight
    gate_only = need_up and not (need_gate or need_down_weight)
    hidden = gate_weight.shape[-2]
    with cuda_device_context(input.device), torch.autocast("cuda", enabled=False):
        require_native_matmul_precision_state("swiglu", state)
        if not input.numel() or not gate_weight.numel():
            operands = input, gate_weight, up_weight, down_weight
            dx, dg, du, dd = (
                torch.zeros((1,) * value.ndim, device=value.device, dtype=value.dtype) if needed else None
                for value, needed in zip(operands, needs, strict=True)
            )
            return dx, dg, du, dd
        original = input, gate_weight, up_weight, down_weight
        if deferred_dtype is not None or input.ndim != 2:
            input = _prepare_input(input, deferred_dtype or input.dtype)
        if deferred_dtype is not None:
            gate_weight = gate_weight.to(deferred_dtype)
            if not gate_only:
                up_weight = up_weight.to(deferred_dtype)
            if need_gate or need_up:
                down_weight = down_weight.to(deferred_dtype)
        if row_offsets is not None:
            row_offsets = row_offsets.contiguous()
        grad = grad.resolve_neg()
        if original[0].ndim != 2:
            grad = grad.reshape(input.shape)
        chunk_rows = _chunk_rows(hidden, input.dtype, needs, grouped=row_offsets is not None)
        whole_input = input.shape[0] <= chunk_rows
        weight_gradient_dtype = input.dtype if whole_input and row_offsets is not None else torch.float32
        paired_input = pair_weights = False
        if row_offsets is not None and (need_input or (need_gate_weight and need_up_weight)):
            separate_input, prefer_paired_input, separate_weights = _grouped_gradient_layout(input.device)
            direct_input = (
                need_input
                and separate_input
                and input.dtype in HALF_DTYPES
                and all(weight.is_contiguous() and not weight.is_neg() for weight in (gate_weight, up_weight))
            )
            paired_input = direct_input or (need_input and prefer_paired_input)
            pair_weights = separate_weights and need_gate_weight and need_up_weight
        projection_weight = None
        if row_offsets is None or (need_input and not paired_input):
            projection_weight = gate_weight if gate_only else torch.cat((gate_weight, up_weight), dim=-2)
        grad_input = None
        grad_projection_weight = None
        grad_pair: tuple[Tensor, Tensor] | None = None
        grad_down_weight = None
        for start in range(0, input.shape[0], chunk_rows):
            chunk = input if whole_input else input[start : start + chunk_rows]
            dy = grad if whole_input else grad[start : start + chunk.shape[0]]
            offsets = (
                row_offsets if row_offsets is None or whole_input else (row_offsets - start).clamp(0, chunk.shape[0])
            )
            da = project(dy, down_weight.transpose(-2, -1), offsets, precision, state) if need_gate or need_up else None
            if offsets is None:
                assert projection_weight is not None
                projections = project(chunk, projection_weight, offsets, precision, state)
                activation, grad_projection = _activation(
                    projections,
                    da,
                    need_activation=need_down_weight,
                    need_gate=need_gate,
                    need_up=need_up,
                    gate_only=gate_only,
                )
                del projections
            else:
                activation, grad_projection = _grouped_activation(
                    chunk,
                    gate_weight,
                    up_weight,
                    offsets,
                    precision,
                    da,
                    need_activation=need_down_weight,
                    need_gate=need_gate,
                    need_up=need_up,
                )
            del da
            if need_down_weight:
                grad_down_weight = weight_gradient(
                    dy, activation, offsets, precision, state, grad_down_weight, output_dtype=weight_gradient_dtype
                )
            del activation
            if need_gate_weight or need_up_weight:
                assert grad_projection is not None
                weight_grad_values = grad_projection
                if need_input or (offsets is None and not gate_only):
                    if not need_up_weight:
                        weight_grad_values = grad_projection[:, :hidden]
                    elif not need_gate_weight:
                        weight_grad_values = grad_projection[:, hidden:]
                if pair_weights:
                    assert offsets is not None
                    grad_pair = grouped_mm_paired_weight_gradient(
                        weight_grad_values,
                        chunk,
                        offsets,
                        precision,
                        state,
                        grad_pair,
                        output_dtype=weight_gradient_dtype,
                    )
                else:
                    grad_projection_weight = weight_gradient(
                        weight_grad_values,
                        chunk,
                        offsets,
                        precision,
                        state,
                        grad_projection_weight,
                        output_dtype=weight_gradient_dtype,
                    )
                del weight_grad_values
            if need_input:
                assert grad_projection is not None
                if grad_input is None:
                    grad_input = torch.empty_like(input, memory_format=torch.contiguous_format)
                destination = grad_input if whole_input else grad_input[start : start + chunk.shape[0]]
                if paired_input:
                    assert offsets is not None
                    grouped_mm_forward(
                        grad_projection,
                        gate_weight.transpose(-2, -1),
                        offsets,
                        precision,
                        state,
                        destination,
                        weight_tail=up_weight.transpose(-2, -1),
                    )
                else:
                    assert projection_weight is not None
                    project(
                        grad_projection, projection_weight.transpose(-2, -1), offsets, precision, state, destination
                    )
                del destination
            del grad_projection
        del projection_weight
        if need_input and grad_input is None:
            grad_input = input.new_empty(input.shape)
        grad_gate_weight = None
        grad_up_weight = None
        if grad_pair is not None:
            grad_gate_weight = grad_pair[0].to(gate_weight.dtype)
            grad_up_weight = grad_pair[1].to(up_weight.dtype)
        else:
            if need_gate_weight:
                grad_gate_weight = (
                    torch.zeros_like(gate_weight)
                    if grad_projection_weight is None
                    else grad_projection_weight[..., :hidden, :].to(gate_weight.dtype, copy=need_up_weight)
                )
            if need_up_weight:
                up_dtype = deferred_dtype or up_weight.dtype
                grad_up_weight = (
                    torch.zeros_like(up_weight, dtype=up_dtype)
                    if grad_projection_weight is None
                    else grad_projection_weight[..., -hidden:, :].to(up_dtype, copy=need_gate_weight)
                )
        del grad_projection_weight
        if need_down_weight:
            down_dtype = down_weight.dtype if deferred_dtype is None else deferred_dtype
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
        dx, dg, du, dd = (
            None if gradient is None else gradient.to(operand.dtype)
            for gradient, operand in zip(gradients, original, strict=True)
        )
        return dx, dg, du, dd
