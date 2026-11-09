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

from typing import Literal

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    STANDARD_FLOAT_DTYPES,
    plain_tensor_call,
    require_cuda,
    require_finite_float,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .triton.fp8_swiglu import _launch_routed_swiglu_fp8, _require_fp8_target
from .triton.swiglu import _empty_routed_result, _launch_routed_swiglu


def routed_swiglu(
    input: Tensor,
    expert_indices: Tensor,
    weights: Tensor,
    *,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    shared: Tensor | None = None,
    scale: float = 1.0,
    precision: Literal["native", "fp8"] = "native",
) -> Tensor:
    r"""Compute and combine independent expert SwiGLU updates for each token.

    Args:
        input: CUDA token features ``(T, C)`` in float16, bfloat16 or float32.
        expert_indices: CUDA int32/int64 expert IDs ``(T, K)``.
            IDs must lie in ``[0, E)``. Repeated IDs are independent assignments.
            Index values are trusted.
        weights: CUDA float32 route weights ``(T, K)``. Signed weights are allowed.
        gate_weight: Expert gate projections ``(E, H, C)``.
        up_weight: Expert value projections ``(E, H, C)``.
        down_weight: Expert output projections ``(E, C, H)``.
        shared: Optional CUDA float32 initial accumulator ``(T, C)``.
        scale: Finite scalar multiplying only the routed contributions.
        precision: ``"native"`` uses the grouped SwiGLU precision policy.
            ``"fp8"`` uses Hopper FP8 training with float16 or bfloat16 prepared
            operands. CUDA half autocast also accepts float32 master operands.

    Returns:
        Float32 updates ``(T, C)``. Routed contributions are added to shared or
        zero in FP32, allowing fused multiply-add. The output and input gradient
        accumulate in original route-slot order, except for paged FP8 windows.

    Raises:
        ValueError: Shapes, index or route dtypes, scale, precision or devices disagree.
        OOpsUnsupportedError: Device, projection dtype, layout, expert or route count, or AD mode is unsupported.

    Notes:
        A zero expert count requires no assignments. Empty projection, token
        and route dimensions, strided inputs, first-order reverse mode and
        dynamic token counts under full-graph compilation are supported. Gradients preserve the
        original input dtypes. Resolve negative views with ``resolve_neg()``
        before passing them to a compiled call.
        Native routing uses bounded token windows and accumulates expert weight
        gradients across windows in FP32. The effective matmul precision,
        including the Triton FP32 dot mode, must match between forward and backward.

        FP8 uses dynamically scaled E4M3 operands and E5M2 cotangents, with
        FP32 accumulation of partial products. The VJPs approximate the
        corresponding half-precision VJPs, treating quantization scales and
        rounding as constants. The route-weight VJP uses the quantized
        cotangent of the down projection. The shared VJP is the upstream
        gradient. Empty experts receive zero weight gradients.
        FP8 weight-bank and per-page projection coordinates are signed 32-bit.
        When an FP8 window uses compact pages, its output and input gradient accumulate
        in stable expert-ID order across pages. Scales are shared across the window.

    Examples:
        >>> import torch
        >>> from oops import routed_swiglu
        >>> if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
        ...     x = torch.zeros(2, 16, device="cuda", dtype=torch.bfloat16)
        ...     ids = torch.tensor([[0], [1]], device="cuda")
        ...     weights = torch.ones(2, 1, device="cuda")
        ...     expert = torch.ones(2, 16, 16, device="cuda", dtype=torch.bfloat16)
        ...     result = routed_swiglu(x, ids, weights, gate_weight=expert, up_weight=expert,
        ...                            down_weight=expert, precision="fp8")
        ...     assert result.shape == x.shape and result.dtype == torch.float32
    """
    operator = "routed_swiglu"
    projections = gate_weight, up_weight, down_weight
    require_no_forward_mode(operator, input, weights, *projections, shared)
    require_cuda(operator, input, expert_indices, weights, *projections, shared)
    require_same_device(operator, input, expert_indices, weights, *projections, shared)
    require_strided(operator, input, expert_indices, weights, *projections, shared)
    if input.ndim != 2 or expert_indices.ndim != 2:
        raise ValueError("input and expert_indices must have shapes (T, C) and (T, K)")
    if any(weight.ndim != 3 for weight in projections):
        raise ValueError("gate_weight, up_weight and down_weight must have rank 3")
    experts, hidden, channels = gate_weight.shape
    tokens, top_k = expert_indices.shape
    require_shape(input.shape[0] == tokens, "input and expert_indices must have the same token count")
    require_shape(input.shape[1] == channels, "input and gate_weight must have the same channel count")
    require_shape(
        (experts != 0) | (expert_indices.numel() == 0), "routed_swiglu with no experts requires no assignments"
    )
    for weight, shape in zip((up_weight, down_weight), ((experts, hidden, channels), (experts, channels, hidden))):
        for actual, expected in zip(weight.shape, shape, strict=True):
            require_shape(actual == expected, "projection weight shape must match gate_weight")
    if expert_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert_indices must use int32 or int64")
    if weights.ndim != 2 or weights.dtype != torch.float32:
        raise ValueError("weights must have shape (T, K) and dtype float32")
    require_shape(weights.shape[0] == tokens, "weights and expert_indices must have the same token count")
    require_shape(weights.shape[1] == top_k, "weights and expert_indices must have the same route count")
    if shared is not None:
        if shared.ndim != 2 or shared.dtype != torch.float32:
            raise ValueError("shared must have shape (T, C) and dtype float32")
        require_shape(shared.shape[0] == tokens, "shared and input must have the same token count")
        require_shape(shared.shape[1] == channels, "shared and input must have the same channel count")
    if isinstance(scale, bool) or not isinstance(scale, (float, int)):
        raise ValueError("scale must be a finite scalar")
    scale = require_finite_float(scale, "scale must be a finite scalar")
    if precision not in ("native", "fp8"):
        raise ValueError("precision must be 'native' or 'fp8'")
    if any(operand.dtype not in STANDARD_FLOAT_DTYPES for operand in (input, *projections)):
        raise unsupported(operator, "requires float16, bfloat16 or float32 projections")
    autocast_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    dtype = autocast_dtype if autocast_dtype is not None and autocast_dtype in HALF_DTYPES else input.dtype
    if autocast_dtype not in HALF_DTYPES and any(weight.dtype != dtype for weight in projections):
        raise unsupported(operator, "requires matching projection dtypes outside CUDA half autocast")
    empty = statically_known_true(input.numel() == 0) or statically_known_true(expert_indices.numel() == 0)
    if precision == "fp8":
        if dtype not in HALF_DTYPES:
            raise unsupported(operator, "FP8 requires float16, bfloat16 or CUDA half autocast")
        if not empty or not plain_tensor_call(input, expert_indices, weights, *projections, shared):
            return _launch_routed_swiglu_fp8(input, expert_indices, weights, *projections, shared, dtype, scale)
        _require_fp8_target(input.device)
    if empty:
        return _EmptyRoutedSwiGLU.apply(input, weights, *projections, shared)
    return _launch_routed_swiglu(input, expert_indices, weights, *projections, shared, dtype, scale)


class _EmptyRoutedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weights, gate_weight, up_weight, down_weight, shared):
        operands = input, weights, gate_weight, up_weight, down_weight, shared
        ctx.gradient_metadata = tuple(
            (value.shape, value.dtype) if needed else None
            for value, needed in zip(operands, ctx.needs_input_grad, strict=True)
        )
        ctx.set_materialize_grads(False)
        return _empty_routed_result(input, shared)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * len(ctx.gradient_metadata)
        if torch.is_grad_enabled():
            raise unsupported("routed_swiglu", "supports first-order reverse mode only")
        gradients = []
        for metadata in ctx.gradient_metadata[:-1]:
            if metadata is None:
                gradients.append(None)
            else:
                shape, dtype = metadata
                zero = torch.zeros((), device=upstream.device, dtype=dtype)
                gradients.append(zero.as_strided(shape, (0,) * len(shape)))
        return *gradients, upstream if ctx.gradient_metadata[-1] is not None else None
