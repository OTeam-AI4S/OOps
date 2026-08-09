# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
import triton.language as tl
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    can_collapse_as_view,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    matmul_precision,
    require_strided,
    unsupported,
)
from oops.runtime.weight_gradient import DEFAULT_WEIGHT_GRADIENT_CONFIG, WeightGradientConfig, dense_weight_gradient

from . import kernel
from .dispatch import _linear_config, _projection_config, _should_round_tf32
from .profiles import SCHEDULES
from .schedule import (
    GateLinearProblem,
    GateProjectionProblem,
    _gate_launch_grid,
)

_OPERATOR = "gate_attention_output"
_TRITON_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def try_resolve_gate_cuda_dtype(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    amp_dtype: torch.dtype | None = None,
) -> torch.dtype | None:
    if not attention.is_cuda:
        return None
    operands = (attention, single, gate_weight, output_weight, gate_bias, output_bias)
    if any(
        tensor is not None and (tensor.layout is not torch.strided or tensor.dtype not in STANDARD_FLOAT_DTYPES)
        for tensor in operands
    ):
        return None
    if amp_dtype is None and torch.is_autocast_enabled("cuda"):
        amp_dtype = torch.get_autocast_dtype("cuda")
    if amp_dtype is not None:
        return amp_dtype if amp_dtype in STANDARD_FLOAT_DTYPES else None
    target_dtype = single.dtype
    if (
        attention.dtype is not target_dtype
        or gate_weight.dtype is not target_dtype
        or output_weight.dtype is not target_dtype
        or (gate_bias is not None and gate_bias.dtype is not target_dtype)
        or (output_bias is not None and output_bias.dtype is not target_dtype)
    ):
        return None
    return target_dtype


def resolve_gate_cuda_dtype(
    operator: str,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    amp_dtype: torch.dtype | None = None,
) -> torch.dtype:
    require_strided(operator, attention, single, gate_weight, output_weight, gate_bias, output_bias)
    dtype = try_resolve_gate_cuda_dtype(
        attention, single, gate_weight, output_weight, gate_bias, output_bias, amp_dtype=amp_dtype
    )
    if dtype is not None:
        return dtype
    operands = (attention, single, gate_weight, output_weight, gate_bias, output_bias)
    if any(tensor is not None and tensor.dtype not in STANDARD_FLOAT_DTYPES for tensor in operands):
        raise unsupported(operator, "requires float16, bfloat16, or float32 operands on CUDA")
    if amp_dtype is None and torch.is_autocast_enabled("cuda"):
        amp_dtype = torch.get_autocast_dtype("cuda")
    if amp_dtype is not None and amp_dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(operator, "requires float16, bfloat16, or float32 CUDA autocast dtype", dtype=amp_dtype)
    raise unsupported(operator, "requires matching operand dtypes outside CUDA autocast")


def _kernel_operand(tensor: Tensor) -> Tensor:
    if tensor.is_neg():
        tensor = tensor.resolve_neg()
    if tensor.is_conj():
        tensor = tensor.resolve_conj()
    return tensor


def _projection_weight(weight: Tensor, dtype: torch.dtype) -> Tensor:
    # Cast a dense AMP weight once instead of converting it again in every input row tile.
    if weight.dtype != dtype and weight.is_contiguous():
        return weight.to(dtype)
    return _kernel_operand(weight)


def _matrix_2d(tensor: Tensor, rows: int, cols: int) -> Tensor:
    tensor = _kernel_operand(tensor)
    if tensor.ndim == 2:
        return tensor
    if tensor.is_contiguous() or can_collapse_as_view(tensor, 0, tensor.ndim - 1):
        return tensor.reshape(rows, cols)
    return tensor.contiguous().reshape(rows, cols)


def _attention_token_major(attention: Tensor) -> Tensor:
    # Input attention is (*prefix, H, Q, D); convert to (*prefix, Q, H, D) within rank <= 5.
    transposed = attention.transpose(-3, -2)
    if transposed.dim() == 3:
        return transposed.unsqueeze(0)
    if transposed.dim() > 5:
        if transposed.is_contiguous() or can_collapse_as_view(transposed, 0, transposed.dim() - 4):
            return transposed.flatten(0, -5)
        return _kernel_operand(transposed).contiguous().flatten(0, -5)
    return transposed


def _geometry(attention_qh: Tensor) -> tuple[int, int, int, int, tuple[int, ...]]:
    shape = (*(1 for _ in range(5 - attention_qh.dim())), *attention_qh.shape)
    strides = (*(0 for _ in range(5 - attention_qh.dim())), *attention_qh.stride())
    # A single prefix axis already identifies the sample. Keep the group axis singleton.
    if shape[0] == 1:
        return 1, shape[2], shape[3], shape[4], (strides[1], 0, *strides[2:])
    return shape[1], shape[2], shape[3], shape[4], strides


def _launch_gate_projection(
    attention_qh: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    gate_bias: Tensor | None,
    product: Tensor | None,
    logits: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
    *,
    round_attention: bool = False,
    att_dtype: torch.dtype = torch.float32,
) -> None:
    rows = prod(single.shape[:-1])
    single_channels = single.shape[-1]
    groups, tokens, heads, width, strides = _geometry(attention_qh)
    gate_channels = heads * width
    if rows == 0 or gate_channels == 0:
        return
    with cuda_device_context(single.device):
        single_2d = _matrix_2d(single, rows, single_channels)
        gate_weight_k = _projection_weight(gate_weight, proj_dtype)
        gate_bias_k = None if gate_bias is None else _kernel_operand(gate_bias)
        att_k = _kernel_operand(attention_qh) if product is not None else single_2d
        target = cuda_device_caps(single.device)
        problem = GateProjectionProblem(rows, single_channels, heads, width, proj_dtype, precision)
        config = _projection_config(problem, target)
        grid, flat_grid = _gate_launch_grid(config.grid(rows, gate_channels), config.prefer_flat_grid)
        placeholder = logits if product is None else product
        assert placeholder is not None
        kernel._gate_projection_forward.run(
            single_2d,
            gate_weight_k,
            placeholder if gate_bias_k is None else gate_bias_k,
            att_k,
            placeholder if product is None else product,
            placeholder if logits is None else logits,
            rows,
            single_channels,
            single_2d.stride(0),
            single_2d.stride(1),
            gate_weight_k.stride(0),
            gate_weight_k.stride(1),
            0 if gate_bias_k is None else gate_bias_k.stride(0),
            tokens,
            groups,
            *strides,
            heads,
            width,
            config.block_rows,
            config.block_gate,
            config.block_reduction,
            input_precision=precision,
            use_tf32_rounding=_should_round_tf32(precision, target),
            has_bias=gate_bias_k is not None,
            compute_product=product is not None,
            store_logits=logits is not None,
            flat_grid=flat_grid,
            round_attention=round_attention,
            att_dtype=_TRITON_DTYPES[att_dtype],
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            grid=grid,
            warmup=False,
        )


def _output_view_strides(output: Tensor, rows: int, cols: int) -> tuple[bool, int, int, int, int]:
    if output.ndim == 2:
        return False, max(1, rows), 0, output.stride(0), output.stride(1)
    if output.is_contiguous() or can_collapse_as_view(output, 0, output.ndim - 1):
        view = output.view(rows, cols)
        return False, max(1, rows), 0, view.stride(0), view.stride(1)
    if can_collapse_as_view(output, 1, output.ndim - 1):
        batches = output.shape[0]
        inner = rows // max(1, batches)
        view = output.view(batches, inner, cols)
        return True, max(1, inner), view.stride(0), view.stride(1), view.stride(2)
    raise unsupported(_OPERATOR, "requires collapsible output slice layout")


def _launch_linear_forward(
    inputs: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    output: Tensor,
    precision: str,
    *,
    transpose_weight: bool = True,
    add_output: bool = False,
    compute_dtype: torch.dtype | None = None,
) -> None:
    out_channels = weight.shape[0] if transpose_weight else weight.shape[1]
    in_channels = weight.shape[1] if transpose_weight else weight.shape[0]
    rows = prod(inputs.shape[:-1])
    if rows == 0 or out_channels == 0:
        return
    resolved_dtype = output.dtype if compute_dtype is None else compute_dtype
    with cuda_device_context(inputs.device):
        input_2d = _matrix_2d(inputs, rows, in_channels)
        split_batch, out_inner_rows, stride_out_batch, stride_out_row, stride_out_col = _output_view_strides(
            output, rows, out_channels
        )
        weight_k = _projection_weight(weight, resolved_dtype)
        bias_k = None if bias is None else _kernel_operand(bias)
        stride_wk = weight_k.stride(1) if transpose_weight else weight_k.stride(0)
        stride_wn = weight_k.stride(0) if transpose_weight else weight_k.stride(1)
        target = cuda_device_caps(inputs.device)
        problem = GateLinearProblem(rows, out_channels, in_channels, resolved_dtype, precision)
        config = _linear_config(SCHEDULES.linear_forward, problem, target)
        grid, flat_grid = _gate_launch_grid(config.grid(rows, out_channels), config.prefer_flat_grid)
        kernel._linear_forward.run(
            input_2d,
            weight_k,
            output if bias_k is None else bias_k,
            output,
            rows,
            out_channels,
            in_channels,
            out_inner_rows,
            input_2d.stride(0),
            input_2d.stride(1),
            stride_wk,
            stride_wn,
            0 if bias_k is None else bias_k.stride(0),
            stride_out_batch,
            stride_out_row,
            stride_out_col,
            config.block_rows,
            config.block_gate,
            config.block_reduction,
            compute_dtype=_TRITON_DTYPES[resolved_dtype],
            input_precision=precision,
            use_tf32_rounding=_should_round_tf32(precision, target),
            has_bias=bias_k is not None,
            add_output=add_output,
            flat_grid=flat_grid,
            split_output_batch=split_batch,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            grid=grid,
            warmup=False,
        )


def _launch_gated_output_backward_activation(
    upstream: Tensor,
    output_weight: Tensor,
    attention_qh: Tensor,
    logits: Tensor,
    grad_attention_qh: Tensor | None,
    grad_logits: Tensor | None,
    precision: str,
    *,
    round_attention: bool = False,
    att_dtype: torch.dtype = torch.float32,
) -> None:
    rows = prod(upstream.shape[:-1])
    out_channels = output_weight.shape[0]
    groups, tokens, heads, width, strides = _geometry(attention_qh)
    gate_channels = heads * width
    if rows == 0 or gate_channels == 0 or (grad_attention_qh is None and grad_logits is None):
        return
    g_strides = _geometry(grad_attention_qh)[4] if grad_attention_qh is not None else (0, 0, 0, 0, 0)
    with cuda_device_context(upstream.device):
        up_2d = _matrix_2d(upstream, rows, out_channels)
        weight_k = _projection_weight(output_weight, logits.dtype)
        logits_k = _kernel_operand(logits).contiguous()
        att_k = _kernel_operand(attention_qh) if grad_logits is not None else logits_k
        target = cuda_device_caps(upstream.device)
        problem = GateLinearProblem(rows, gate_channels, out_channels, logits_k.dtype, precision)
        config = _linear_config(SCHEDULES.backward_activation, problem, target)
        grid, flat_grid = _gate_launch_grid(config.grid(rows, gate_channels), config.prefer_flat_grid)
        kernel._gated_output_backward_activation.run(
            up_2d,
            weight_k,
            att_k,
            logits_k,
            logits_k if grad_attention_qh is None else grad_attention_qh,
            logits_k if grad_logits is None else grad_logits,
            rows,
            out_channels,
            up_2d.stride(0),
            up_2d.stride(1),
            weight_k.stride(0),
            weight_k.stride(1),
            tokens,
            groups,
            *strides,
            *g_strides,
            heads,
            width,
            config.block_rows,
            config.block_gate,
            config.block_reduction,
            input_precision=precision,
            use_tf32_rounding=_should_round_tf32(precision, target),
            need_attention=grad_attention_qh is not None,
            need_logits=grad_logits is not None,
            flat_grid=flat_grid,
            round_attention=round_attention,
            att_dtype=_TRITON_DTYPES[att_dtype],
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            grid=grid,
            warmup=False,
        )


def _linear_weight_gradient(
    upstream: Tensor,
    inputs: Tensor,
    weight: Tensor,
    proj_dtype: torch.dtype,
    precision: str,
    *,
    accumulator: Tensor | None = None,
    output: Tensor | None = None,
) -> Tensor:
    rows = prod(upstream.shape[:-1])
    with cuda_device_context(upstream.device):
        config = DEFAULT_WEIGHT_GRADIENT_CONFIG
        if proj_dtype in HALF_DTYPES:
            problem = GateLinearProblem(weight.shape[0], weight.shape[1], rows, proj_dtype, precision)
            tile = _linear_config(SCHEDULES.linear_forward, problem, cuda_device_caps(upstream.device))
            config = WeightGradientConfig(
                tile.block_rows, tile.block_gate, tile.block_reduction, tile.num_warps, tile.num_stages
            )
        grad = dense_weight_gradient(
            _matrix_2d(upstream, rows, weight.shape[0]),
            _matrix_2d(inputs, rows, weight.shape[1]),
            input_precision=precision,
            config=config,
            dot_dtype=proj_dtype,
            accumulator=accumulator,
            output_dtype=weight.dtype if output is None else output.dtype,
        )
        return grad if output is None or output is grad else output.copy_(grad)


def _launch_bias_backward(
    upstream: Tensor,
    accum: Tensor | None,
    output: Tensor | None,
    *,
    channels: int,
    accumulate: bool = False,
    final_store: bool = True,
) -> None:
    destination = output if final_store else accum
    assert destination is not None
    if channels == 0:
        return
    reduced = upstream.sum(tuple(range(upstream.ndim - 1)), dtype=torch.float32)
    if accumulate:
        assert accum is not None
        reduced.add_(accum)
    destination.copy_(reduced)


def projection_bias_gradient(grad: Tensor, *, output_dtype: torch.dtype | None = None) -> Tensor:
    if not grad.is_cuda:
        dtype = output_dtype or (torch.float32 if grad.dtype in HALF_DTYPES else grad.dtype)
        return grad.sum(tuple(range(grad.ndim - 1)), dtype=dtype)
    dtype = output_dtype or (torch.float32 if grad.dtype in HALF_DTYPES else grad.dtype)
    channels = grad.shape[-1]
    out = empty_contiguous((channels,), device=grad.device, dtype=dtype)
    _launch_bias_backward(grad, None, out, channels=channels, accumulate=False, final_store=True)
    return out


def _run_gate_output_inference(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
) -> Tensor:
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    if 0 in output_shape:
        return empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
    rows = prod(single.shape[:-1])
    gate_channels = gate_weight.shape[0]
    attention_qh = _attention_token_major(attention)
    product = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
    _launch_gate_projection(attention_qh, single, gate_weight, gate_bias, product, None, proj_dtype, precision)
    output = torch.empty(output_shape, device=single.device, dtype=proj_dtype)
    _launch_linear_forward(product, output_weight, output_bias, output, precision, transpose_weight=True)
    return output


def _run_gate_output_forward(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
    save_logits: bool,
    save_product: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    gate_channels = gate_weight.shape[0]
    if 0 in output_shape:
        output = empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
        empty_buf = empty_contiguous((0,), device=single.device, dtype=proj_dtype)
        return output, empty_buf, empty_buf
    attention_qh = _attention_token_major(attention)
    gate_shape = (*single.shape[:-1], gate_channels)
    product = torch.empty(gate_shape, device=single.device, dtype=proj_dtype)
    logits = torch.empty(gate_shape, device=single.device, dtype=proj_dtype) if save_logits else None
    _launch_gate_projection(attention_qh, single, gate_weight, gate_bias, product, logits, proj_dtype, precision)
    output = torch.empty(output_shape, device=single.device, dtype=proj_dtype)
    _launch_linear_forward(product, output_weight, output_bias, output, precision, transpose_weight=True)
    empty_buf = empty_contiguous((0,), device=single.device, dtype=proj_dtype)
    return (
        output,
        empty_buf if logits is None else logits,
        product if save_product else empty_buf,
    )


def _run_gate_output_backward(
    upstream: Tensor,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    activations: list[Tensor],
    proj_dtype: torch.dtype,
    precision: str,
    need_attention: bool,
    need_single: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    need_gate_bias: bool,
    need_output_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if upstream.numel() == 0:
        return (
            torch.zeros_like(attention) if need_attention else None,
            torch.zeros_like(single) if need_single else None,
            torch.zeros_like(gate_weight) if need_gate_weight else None,
            torch.zeros_like(output_weight) if need_output_weight else None,
            torch.zeros_like(gate_bias) if need_gate_bias and gate_bias is not None else None,
            torch.zeros_like(output_bias) if need_output_bias and output_bias is not None else None,
        )
    rows = prod(single.shape[:-1])
    gate_channels, single_channels = gate_weight.shape
    out_channels = output_weight.shape[0]
    need_logits = need_single or need_gate_weight or need_gate_bias

    grad_output_bias = None
    if need_output_bias and output_bias is not None:
        grad_output_bias = torch.empty_like(output_bias, memory_format=torch.contiguous_format)
        _launch_bias_backward(upstream, None, grad_output_bias, channels=out_channels)

    # Drop this backward's references as each saved activation reaches its last use.
    product = activations.pop()
    grad_output_weight = None
    if need_output_weight:
        grad_output_weight = _linear_weight_gradient(upstream, product, output_weight, proj_dtype, precision)
    del product

    grad_attention = None
    grad_logits = None
    if need_attention or need_logits:
        if gate_channels == 0:
            if need_attention:
                grad_attention = torch.zeros_like(attention, memory_format=torch.contiguous_format)
        else:
            attention_qh = _attention_token_major(attention)
            grad_attention = (
                torch.empty_like(attention, memory_format=torch.contiguous_format) if need_attention else None
            )
            grad_att_qh = _attention_token_major(grad_attention) if grad_attention is not None else None
            grad_logits = (
                torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype) if need_logits else None
            )
            _launch_gated_output_backward_activation(
                upstream,
                output_weight,
                attention_qh,
                activations.pop(),
                grad_att_qh,
                grad_logits,
                precision,
            )

    grad_gate_bias = None
    if need_gate_bias and gate_bias is not None:
        if gate_channels == 0:
            grad_gate_bias = empty_contiguous((0,), device=gate_bias.device, dtype=gate_bias.dtype)
        else:
            assert grad_logits is not None
            grad_gate_bias = torch.empty_like(gate_bias, memory_format=torch.contiguous_format)
            _launch_bias_backward(grad_logits, None, grad_gate_bias, channels=gate_channels)

    # Release the reduction workspace before allocating the single gradient.
    grad_gate_weight = None
    if need_gate_weight:
        if gate_channels == 0 or single_channels == 0:
            grad_gate_weight = torch.zeros_like(gate_weight, memory_format=torch.contiguous_format)
        else:
            assert grad_logits is not None
            grad_gate_weight = _linear_weight_gradient(grad_logits, single, gate_weight, proj_dtype, precision)

    grad_single = None
    if need_single:
        if gate_channels == 0 or single_channels == 0:
            grad_single = torch.zeros_like(single, memory_format=torch.contiguous_format)
        else:
            assert grad_logits is not None
            grad_single = torch.empty_like(single, memory_format=torch.contiguous_format)
            _launch_linear_forward(
                grad_logits,
                gate_weight,
                None,
                grad_single,
                precision,
                transpose_weight=False,
                compute_dtype=proj_dtype,
            )

    return (
        grad_attention,
        grad_single,
        grad_gate_weight,
        grad_output_weight,
        grad_gate_bias,
        grad_output_bias,
    )


def _run_gate_output_jvp(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    d_attention: Tensor | None,
    d_single: Tensor | None,
    d_gate: Tensor | None,
    d_output: Tensor | None,
    d_gate_bias: Tensor | None,
    d_output_bias: Tensor | None,
    *,
    primal_cache: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    proj_dtype = resolve_gate_cuda_dtype(
        _OPERATOR, attention, single, gate_weight, output_weight, gate_bias, output_bias
    )
    for tangent in (d_attention, d_single, d_gate, d_output, d_gate_bias, d_output_bias):
        if tangent is not None:
            require_strided(_OPERATOR, tangent)
            if tangent.dtype not in STANDARD_FLOAT_DTYPES:
                raise unsupported(_OPERATOR, "requires float16, bfloat16, or float32 JVP tangents on CUDA")
    precision = matmul_precision(proj_dtype)
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    if 0 in output_shape:
        empty = empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
        return empty, empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)

    rows = prod(single.shape[:-1])
    gate_channels, single_channels = gate_weight.shape
    out_channels = output_weight.shape[0]
    attention_qh = _attention_token_major(attention)
    if primal_cache is not None:
        result, logits, product = primal_cache
    else:
        product = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
        logits = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
        _launch_gate_projection(attention_qh, single, gate_weight, gate_bias, product, logits, proj_dtype, precision)
        result = torch.empty(output_shape, device=single.device, dtype=proj_dtype)
        _launch_linear_forward(product, output_weight, output_bias, result, precision, transpose_weight=True)

    d_logits: Tensor | None = None
    if d_single is not None and gate_channels > 0:
        d_logits = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
        _launch_linear_forward(d_single, gate_weight, None, d_logits, precision, transpose_weight=True)
    if d_gate is not None and gate_channels > 0:
        if d_logits is None:
            d_logits = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
            _launch_linear_forward(single, d_gate, None, d_logits, precision, transpose_weight=True)
        else:
            _launch_linear_forward(single, d_gate, None, d_logits, precision, transpose_weight=True, add_output=True)

    d_product: Tensor | None = None
    if (d_logits is not None or d_gate_bias is not None or d_attention is not None) and gate_channels > 0:
        d_product = torch.empty((rows, gate_channels), device=single.device, dtype=proj_dtype)
        groups, tokens, heads, width, strides = _geometry(attention_qh)
        d_att_qh = _attention_token_major(d_attention) if d_attention is not None else attention_qh
        _, _, _, _, d_att_strides = _geometry(d_att_qh)
        d_bias_k = None if d_gate_bias is None else _kernel_operand(d_gate_bias)
        with cuda_device_context(single.device):
            block_cols = min(64, max(16, next_power_of_two(gate_channels)))
            block_rows = 64 if block_cols <= 32 else 32
            grid, flat_grid = _gate_launch_grid((ceil_div(rows, block_rows), ceil_div(gate_channels, block_cols)), True)
            kernel._gate_jvp_product.run(
                _kernel_operand(attention_qh),
                _kernel_operand(d_att_qh),
                _kernel_operand(logits),
                logits if d_logits is None else d_logits,
                logits if d_bias_k is None else d_bias_k,
                d_product,
                rows,
                tokens,
                groups,
                *strides,
                *d_att_strides,
                0 if d_bias_k is None else d_bias_k.stride(0),
                heads,
                width,
                block_rows,
                block_cols,
                has_d_logits=d_logits is not None,
                has_d_bias=d_bias_k is not None,
                has_d_attention=d_attention is not None,
                flat_grid=flat_grid,
                num_warps=4,
                grid=grid,
                warmup=False,
            )

    has_direction_terms = d_product is not None or d_output is not None or d_output_bias is not None
    direction = (
        torch.empty(output_shape, device=single.device, dtype=proj_dtype)
        if has_direction_terms
        else torch.zeros(output_shape, device=single.device, dtype=proj_dtype)
    )
    wrote_direction = False
    if d_product is not None:
        _launch_linear_forward(
            d_product,
            output_weight,
            d_output_bias,
            direction,
            precision,
            transpose_weight=True,
            add_output=False,
        )
        wrote_direction = True
    if d_output is not None:
        _launch_linear_forward(
            product,
            d_output,
            None if wrote_direction else d_output_bias,
            direction,
            precision,
            transpose_weight=True,
            add_output=wrote_direction,
        )
        wrote_direction = True
    if not wrote_direction and d_output_bias is not None:
        zero_in = empty_contiguous((rows, 0), device=single.device, dtype=proj_dtype)
        zero_w = empty_contiguous((out_channels, 0), device=single.device, dtype=proj_dtype)
        _launch_linear_forward(zero_in, zero_w, d_output_bias, direction, precision, transpose_weight=True)
    return result, direction


def triton_gate_wave_forward(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    gate_bias: Tensor | None,
    *,
    proj_dtype: torch.dtype,
    precision: str,
    att_dtype: torch.dtype,
    need_product: bool = True,
    need_logits: bool = True,
) -> tuple[Tensor | None, Tensor | None]:
    shape = (*single.shape[:-1], gate_weight.shape[0])
    product = torch.empty(shape, device=single.device, dtype=proj_dtype) if need_product else None
    logits = torch.empty(shape, device=single.device, dtype=proj_dtype) if need_logits else None
    if need_product or need_logits:
        attention_qh = _attention_token_major(attention)
        _launch_gate_projection(
            attention_qh,
            single,
            gate_weight,
            gate_bias,
            product,
            logits,
            proj_dtype,
            precision,
            round_attention=attention.dtype != att_dtype,
            att_dtype=att_dtype,
        )
    return product, logits


def triton_gated_wave_backward(
    upstream: Tensor,
    product: Tensor | None,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    logits: Tensor | None,
    *,
    proj_dtype: torch.dtype,
    precision: str,
    att_dtype: torch.dtype,
    need_attention: bool,
    need_single: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    need_gate_bias: bool,
    single_out: Tensor | None = None,
    gate_weight_accum: Tensor | None = None,
    gate_weight_out: Tensor | None = None,
    output_weight_accum: Tensor | None = None,
    output_weight_out: Tensor | None = None,
    gate_bias_accum: Tensor | None = None,
    gate_bias_out: Tensor | None = None,
    accumulate_shared: bool = False,
    final_shared: bool = True,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    gate_channels, single_channels = gate_weight.shape
    need_logits = need_single or need_gate_weight or need_gate_bias

    grad_output_weight = None
    if need_output_weight:
        assert product is not None
        grad_output_weight = _linear_weight_gradient(
            upstream,
            product,
            output_weight,
            proj_dtype,
            precision,
            accumulator=output_weight_accum if accumulate_shared else None,
            output=output_weight_out if final_shared else output_weight_accum,
        )

    grad_attention = None
    grad_logits = None
    if need_attention or need_logits:
        assert logits is not None
        attention_qh = _attention_token_major(attention)
        if need_attention:
            grad_attention = torch.empty(attention.shape, device=attention.device, dtype=att_dtype)
        grad_att_qh = _attention_token_major(grad_attention) if grad_attention is not None else None
        if need_logits:
            grad_logits = torch.empty((*single.shape[:-1], gate_channels), device=single.device, dtype=proj_dtype)
        _launch_gated_output_backward_activation(
            upstream,
            output_weight,
            attention_qh,
            logits,
            grad_att_qh,
            grad_logits,
            precision,
            round_attention=attention.dtype != att_dtype,
            att_dtype=att_dtype,
        )

    grad_gate_bias = None
    if need_gate_bias:
        assert grad_logits is not None
        if final_shared and gate_bias_out is None:
            bias_dtype = torch.float32 if proj_dtype in HALF_DTYPES else proj_dtype
            gate_bias_out = empty_contiguous((gate_channels,), device=single.device, dtype=bias_dtype)
        _launch_bias_backward(
            grad_logits,
            gate_bias_accum,
            gate_bias_out,
            channels=gate_channels,
            accumulate=accumulate_shared,
            final_store=final_shared,
        )
        grad_gate_bias = gate_bias_out if final_shared else gate_bias_accum

    grad_single = None
    if need_single:
        assert grad_logits is not None
        grad_single = (
            single_out if single_out is not None else torch.empty_like(single, memory_format=torch.contiguous_format)
        )
        _launch_linear_forward(
            grad_logits,
            gate_weight,
            None,
            grad_single,
            precision,
            transpose_weight=False,
            compute_dtype=proj_dtype,
        )

    grad_gate_weight = None
    if need_gate_weight:
        assert grad_logits is not None
        grad_gate_weight = _linear_weight_gradient(
            grad_logits,
            single,
            gate_weight,
            proj_dtype,
            precision,
            accumulator=gate_weight_accum if accumulate_shared else None,
            output=gate_weight_out if final_shared else gate_weight_accum,
        )

    return grad_attention, grad_single, grad_gate_weight, grad_output_weight, grad_gate_bias


def _launch_permute_packed_rows(
    rows: Tensor,
    sizes: Tensor,
    source_order: tuple[int, ...],
    target_order: tuple[int, ...],
) -> Tensor:
    total_rows, heads, width = rows.shape
    feature_width = heads * width
    out = torch.empty((total_rows, heads, width), device=rows.device, dtype=rows.dtype)
    if total_rows == 0 or feature_width == 0:
        return out
    with cuda_device_context(rows.device):
        rows_k = _kernel_operand(rows)
        sizes_k = sizes.contiguous()
        block_features = min(128, max(16, next_power_of_two(feature_width)))
        grid = (min(total_rows, CUDA_MAX_GRID_X),)
        kernel._permute_packed_rows.run(
            rows_k,
            sizes_k,
            out,
            sizes_k.shape[0],
            total_rows,
            feature_width,
            rows_k.stride(0),
            rows_k.stride(1),
            rows_k.stride(2),
            D=width,
            RANK=len(target_order),
            SOURCE_ORDER=source_order,
            TARGET_ORDER=target_order,
            BLOCK_FEATURES=block_features,
            num_warps=4,
            grid=grid,
            warmup=False,
        )
    return out
