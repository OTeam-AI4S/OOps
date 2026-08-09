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

from contextlib import nullcontext
from math import prod

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    cuda_wide_matmul_requires_fp32,
    float32_accumulating_matmul,
    matmul_precision,
)

from . import kernel
from .dispatch import _launch_target_projection, _projection_config
from .profiles import SCHEDULES, requires_tf32_rounding
from .schedule import (
    GateMultiplyProblem,
    GatePhaseProfile,
    GateProjectionProblem,
    _gate_launch_grid,
)

_OPERATOR = "gate_attention_output"


def projection_operands(
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    attention_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, GateProjectionProblem] | None:
    amp_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    dtype = single.dtype if amp_dtype is None else amp_dtype
    if not (
        attention.is_cuda
        and dtype in STANDARD_FLOAT_DTYPES
        and (attention.dtype if attention_dtype is None else attention_dtype) == dtype
        and (weight.dtype == dtype or amp_dtype is not None)
        and single.dtype in STANDARD_FLOAT_DTYPES
        and weight.dtype in STANDARD_FLOAT_DTYPES
        and (bias is None or (bias.dtype in STANDARD_FLOAT_DTYPES and (bias.dtype == dtype or amp_dtype is not None)))
    ):
        return None
    heads, width = attention.shape[-2:]
    channels = single.shape[-1]
    problem = GateProjectionProblem(prod(single.shape[:-1]), channels, heads, width, dtype, matmul_precision(dtype))
    return (
        single if single.dtype == dtype else single.to(dtype),
        weight if weight.dtype == dtype else weight.to(dtype),
        bias,
        problem,
    )


def projection_bias_gradient(grad: Tensor) -> Tensor:
    dtype = torch.float32 if grad.dtype in HALF_DTYPES else grad.dtype
    return grad.sum(tuple(range(grad.ndim - 1)), dtype=dtype)


def _wide_projection_matmul(left: Tensor, right: Tensor) -> Tensor:
    if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        return _WideProjectionMatmul.apply(left, right)
    return float32_accumulating_matmul(left, right)


def _kernel_operand(tensor: Tensor) -> Tensor:
    # Raw pointer loads cannot observe logical view bits.
    if tensor.is_neg():
        tensor = tensor.resolve_neg()
    if tensor.is_conj():
        tensor = tensor.resolve_conj()
    return tensor


def _geometry(attention: Tensor) -> tuple[int, int, int, int, tuple[int, ...]]:
    shape = (*(1 for _ in range(5 - attention.dim())), *attention.shape)
    strides = (*(0 for _ in range(5 - attention.dim())), *attention.stride())
    return shape[1], shape[2], shape[3], shape[4], strides


def _multiply_launch(profile: GatePhaseProfile, problem: GateMultiplyProblem, device: torch.device):
    target = cuda_device_caps(device)
    tile = profile.select(problem, target)
    grid, flat = _gate_launch_grid(tile.grid(problem.rows, problem.gate_channels), tile.prefer_flat_grid)
    return tile, grid, flat


def _attention_gate_multiply_forward_impl(
    attention: Tensor, logits: Tensor, *, round_attention: bool = False
) -> Tensor:
    with cuda_device_context(attention.device):
        attention, logits = _kernel_operand(attention), _kernel_operand(logits)
        output = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
        groups, tokens, heads, width, strides = _geometry(attention)
        if logits.numel():
            rows = prod(logits.shape[:-1])
            problem = GateMultiplyProblem(rows, heads, width, logits.dtype)
            tile, grid, flat_grid = _multiply_launch(SCHEDULES.multiply_forward, problem, attention.device)
            block_rows, block_columns = tile.blocks(problem.gate_channels)
            kernel._gate_forward.run(
                attention,
                logits,
                output,
                rows,
                tokens,
                groups,
                strides[0],
                strides[1],
                strides[2],
                strides[3],
                strides[4],
                heads,
                width,
                block_rows,
                block_columns,
                flat_grid=flat_grid,
                round_attention=round_attention,
                num_warps=tile.num_warps,
                grid=grid,
                warmup=False,
            )
        return output


def _attention_gate_multiply_backward_impl(
    grad: Tensor,
    attention: Tensor,
    logits: Tensor,
    need_attention: bool,
    need_logits: bool,
    *,
    round_attention: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    with cuda_device_context(attention.device):
        grad, logits = _kernel_operand(grad), _kernel_operand(logits).contiguous()
        if need_logits:
            attention = _kernel_operand(attention)
        grad_attention = None
        if need_attention:
            dtype = logits.dtype if round_attention else attention.dtype
            grad_attention = torch.empty_like(attention, dtype=dtype, memory_format=torch.contiguous_format)
        grad_logits = torch.empty_like(logits) if need_logits else None
        groups, tokens, heads, width, strides = _geometry(attention)
        if logits.numel():
            rows = prod(logits.shape[:-1])
            problem = GateMultiplyProblem(rows, heads, width, logits.dtype)
            tile, grid, flat_grid = _multiply_launch(SCHEDULES.multiply_backward, problem, attention.device)
            block_rows, block_columns = tile.blocks(problem.gate_channels)
            kernel._gate_backward.run(
                attention,
                logits,
                grad.contiguous(),
                grad_attention if grad_attention is not None else logits,
                grad_logits if grad_logits is not None else logits,
                rows,
                tokens,
                groups,
                strides[0],
                strides[1],
                strides[2],
                strides[3],
                strides[4],
                heads,
                width,
                block_rows,
                block_columns,
                need_attention,
                need_logits,
                flat_grid=flat_grid,
                round_attention=round_attention,
                num_warps=tile.num_warps,
                grid=grid,
                warmup=False,
            )
        return grad_attention, grad_logits


def _projection_problem(attention: Tensor, single: Tensor, precision: str) -> GateProjectionProblem:
    heads, width = attention.shape[-2:]
    rows = prod(single.shape[:-1])
    return GateProjectionProblem(rows, single.shape[-1], heads, width, single.dtype, precision)


def _launch_projection(
    entry,
    problem: GateProjectionProblem,
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    output: Tensor | None,
    logits: Tensor | None,
    *,
    round_attention: bool = False,
) -> None:
    with cuda_device_context(attention.device):
        destination = logits if output is None else output
        assert destination is not None
        if destination.numel() == 0:
            return
        if output is not None:
            attention = _kernel_operand(attention)
        single, weight = _kernel_operand(single), _kernel_operand(weight)
        if bias is not None:
            bias = _kernel_operand(bias)
        groups, tokens, heads, width, strides = _geometry(attention)
        single_rows = single.reshape(problem.rows, problem.single_channels)
        target = cuda_device_caps(attention.device)
        config = _projection_config(problem, target)
        _launch_target_projection(
            entry,
            problem,
            config,
            target,
            single_rows,
            weight,
            bias,
            attention,
            output,
            *(() if logits is None else (logits,)),
            problem.rows,
            problem.single_channels,
            single_rows.stride(0),
            single_rows.stride(1),
            weight.stride(0),
            weight.stride(1),
            bias.stride(0) if bias is not None else 0,
            tokens,
            groups,
            *strides,
            heads,
            width,
            config.block_rows,
            config.block_gate,
            config.block_reduction,
            round_attention=round_attention,
        )


def _native_logits(single: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    # Ambient autocast must not recast already-prepared operands.
    autocast = torch.autocast("cuda", enabled=False) if torch.is_autocast_enabled("cuda") else nullcontext()
    with autocast:
        return F.linear(single, weight, None if bias is None else bias.to(single.dtype)).contiguous()


def _gated_shape(single: Tensor, weight: Tensor) -> tuple[int, ...]:
    return (*single.shape[:-1], weight.shape[0])


def _projection_forward_impl(
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    precision: str,
    problem: GateProjectionProblem | None = None,
    *,
    round_attention: bool = False,
) -> tuple[Tensor, Tensor]:
    if problem is None:
        problem = _projection_problem(attention, single, precision)
    output = torch.empty(_gated_shape(single, weight), dtype=single.dtype, device=single.device)
    logits = torch.empty_like(output)
    _launch_projection(
        kernel._gate_projection_forward,
        problem,
        attention,
        single,
        weight,
        bias,
        output,
        logits,
        round_attention=round_attention,
    )
    return output, logits


def _projection_inference_impl(
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    precision: str,
    problem: GateProjectionProblem | None = None,
    *,
    round_attention: bool = False,
) -> Tensor:
    if problem is None:
        problem = _projection_problem(attention, single, precision)
    output = torch.empty(_gated_shape(single, weight), dtype=single.dtype, device=single.device)
    _launch_projection(
        kernel._gate_projection_inference,
        problem,
        attention,
        single,
        weight,
        bias,
        output,
        None,
        round_attention=round_attention,
    )
    return output


class _WideProjectionMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left: Tensor, right: Tensor) -> Tensor:
        ctx.save_for_backward(left, right)
        return float32_accumulating_matmul(left, right)

    @staticmethod
    def backward(ctx, gradient: Tensor) -> tuple[Tensor | None, Tensor | None]:
        left, right = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            grad_left = gradient.mm(right.mH.to(gradient.dtype)).to(left.dtype) if ctx.needs_input_grad[0] else None
            grad_right = left.mH.to(gradient.dtype).mm(gradient).to(right.dtype) if ctx.needs_input_grad[1] else None
        return grad_left, grad_right


def _projection_linear_gradients(
    grad_logits, single, weight, need_single, need_weight, *, wide_weight=False, single_out: Tensor | None = None
):
    if single_out is not None and (single_out.dtype != grad_logits.dtype or not single_out.is_contiguous()):
        single_out = None
    autocast = torch.autocast("cuda", enabled=False) if torch.is_autocast_enabled("cuda") else nullcontext()
    with autocast:
        grad_single = torch.matmul(grad_logits, weight, out=single_out) if need_single else None
        grad_weight = None
        if need_weight:
            left, right = grad_logits.flatten(0, -2).t(), single.flatten(0, -2)
            grad_weight = _wide_projection_matmul(left, right) if wide_weight else left.mm(right)
    return grad_single, grad_weight


def _projection_backward_single_impl(
    grad: Tensor,
    attention: Tensor,
    weight: Tensor,
    logits: Tensor,
    need_attention: bool,
    *,
    round_attention: bool = False,
    single_out: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    with cuda_device_context(attention.device):
        grad = _kernel_operand(grad).contiguous()
        logits = _kernel_operand(logits).contiguous()
        attention = _kernel_operand(attention)
        weight = _kernel_operand(weight)
        grad_attention = None
        if need_attention:
            dtype = logits.dtype if round_attention else attention.dtype
            grad_attention = torch.empty_like(attention, dtype=dtype, memory_format=torch.contiguous_format)
        single_channels = weight.shape[1]
        single_shape = (*grad.shape[:-1], single_channels)
        if (
            single_out is not None
            and single_out.shape == single_shape
            and single_out.dtype == logits.dtype
            and single_out.is_contiguous()
        ):
            grad_single = single_out
        else:
            grad_single = torch.empty(single_shape, dtype=logits.dtype, device=logits.device)
        rows = prod(logits.shape[:-1])
        groups, tokens, heads, width, strides = _geometry(attention)
        if rows > 0 and single_channels > 0:
            precision = matmul_precision(logits.dtype)
            target = cuda_device_caps(attention.device)
            backward_problem = GateProjectionProblem(rows, heads * width, 1, single_channels, logits.dtype, precision)
            config = _projection_config(backward_problem, target)
            grid, flat_grid = _gate_launch_grid(config.grid(rows, single_channels), config.prefer_flat_grid)
            kernel._gate_projection_backward_single.run(
                attention,
                logits,
                grad,
                weight,
                grad_attention if grad_attention is not None else logits,
                grad_single,
                rows,
                single_channels,
                weight.stride(0),
                weight.stride(1),
                tokens,
                groups,
                strides[0],
                strides[1],
                strides[2],
                strides[3],
                strides[4],
                heads,
                width,
                config.block_rows,
                config.block_gate,
                config.block_reduction,
                input_precision=precision,
                round_tf32=precision == "tf32" and requires_tf32_rounding(target),
                need_attention=need_attention,
                flat_grid=flat_grid,
                round_attention=round_attention,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
                grid=grid,
                warmup=False,
            )
        return grad_attention, grad_single


def _can_fuse_backward_single(logits: Tensor, weight: Tensor) -> bool:
    gate_channels, single_channels = weight.shape
    return (
        gate_channels > 0
        and single_channels > 0
        and logits.dtype == weight.dtype
        and logits.dtype in STANDARD_FLOAT_DTYPES
        and not cuda_wide_matmul_requires_fp32(logits.dtype)
    )


def _projection_backward_impl(
    grad: Tensor,
    attention: Tensor,
    single: Tensor,
    weight: Tensor,
    logits: Tensor,
    need_attention: bool,
    need_single: bool,
    need_weight: bool,
    need_bias: bool,
    *,
    wide_weight: bool = False,
    round_attention: bool = False,
    single_out: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if need_single and not need_weight and not need_bias and _can_fuse_backward_single(logits, weight):
        grad_attention, grad_single = _projection_backward_single_impl(
            grad,
            attention,
            weight,
            logits,
            need_attention,
            round_attention=round_attention,
            single_out=single_out,
        )
        return grad_attention if need_attention else None, grad_single, None, None
    grad_attention, grad_logits = _attention_gate_multiply_backward_impl(
        grad,
        attention,
        logits,
        need_attention,
        need_single or need_weight or need_bias,
        round_attention=round_attention,
    )
    if grad_logits is None:
        return grad_attention, None, None, None
    grad_single, grad_weight = _projection_linear_gradients(
        grad_logits, single, weight, need_single, need_weight, wide_weight=wide_weight, single_out=single_out
    )
    grad_bias = projection_bias_gradient(grad_logits) if need_bias else None
    return grad_attention, grad_single, grad_weight, grad_bias
