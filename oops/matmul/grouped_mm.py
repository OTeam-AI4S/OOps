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

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    INT32_MAX,
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    prepare_cuda_autocast_operands,
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from .triton import resolve_grouped_mm_precisions, triton_grouped_mm, triton_grouped_mm_amp


def grouped_mm(input: Tensor, weight: Tensor, row_offsets: Tensor) -> Tensor:
    r"""Project variable row groups with independent Linear weights.

    Group ``e`` computes ``input[start:end] @ weight[e].T``, with
    ``start=row_offsets[e]`` and ``end=row_offsets[e+1]``.

    Args:
        input: CUDA float16, bfloat16 or float32 matrix ``(M, K)``.
        weight: CUDA projection weights ``(E, N, K)``, in Linear orientation.
            Input and weights may be strided. An empty group set requires an empty input.
        row_offsets: Strided CUDA int32 or int64 vector ``(E+1,)`` on the
            operand device. Contents are trusted: boundaries start at zero,
            are nondecreasing, end at M, and fit their integer dtype. Repeated
            boundaries represent empty groups. Index values are not validated.

    Returns:
        Contiguous ``(M, N)`` projections in the prepared operand dtype.

    Raises:
        ValueError: Operand shapes, devices, or offset metadata disagree.
        OOpsUnsupportedError: CUDA, floating dtype, offset layout, first-order
            differentiation, or launch requirements are unsupported, or captured
            matmul precision settings change during execution.

    Notes:
        Outside autocast, floating operands share one supported dtype. CUDA
        FP16/BF16 autocast uses differentiable casts, preserving gradient edges
        and storage dtypes of master parameters. Products accumulate in FP32;
        results round to the prepared dtype. FP32 products follow PyTorch's
        scoped CUDA matmul precision setting. Relevant matmul settings must
        remain unchanged between forward and backward, including compiled calls.

        First-order reverse mode covers input and weight. Empty groups have
        zero weight gradients; an all-empty input preserves both gradient
        dependencies. Empty contraction axes produce zeros. Full-graph compilation
        supports dynamic row counts and offsets.
        Forward-mode and higher-order derivatives are unsupported.
        No reference fallback is used.

    Examples:
        >>> import torch
        >>> from oops import grouped_mm
        >>> if torch.cuda.is_available():
        ...     input = torch.ones(3, 4, device="cuda")
        ...     weight = torch.ones(2, 2, 4, device="cuda")
        ...     offsets = torch.tensor([0, 1, 3], device="cuda")
        ...     output = grouped_mm(input, weight, offsets)
        ...     assert output.shape == (3, 2)
        ...     assert output.eq(4).all()
    """
    require_no_forward_mode("grouped_mm", input, weight)
    _check_metadata(input, weight, row_offsets)
    require_cuda("grouped_mm", input, weight, row_offsets)
    require_same_device("grouped_mm", input, weight, row_offsets)
    autocast_dtype = cuda_autocast_target_dtype(input)
    if (
        input.dtype not in STANDARD_FLOAT_DTYPES
        or weight.dtype not in STANDARD_FLOAT_DTYPES
        or (autocast_dtype is None and weight.dtype != input.dtype)
    ):
        raise unsupported("grouped_mm", "requires matching float16/bfloat16/float32 prepared operands")
    require_strided("grouped_mm", input, weight, row_offsets)
    prepared_dtype = None
    if autocast_dtype is not None and (input.dtype != autocast_dtype or weight.dtype != autocast_dtype):
        if statically_known_true(input.numel() > 0) and statically_known_true(weight.numel() > 0):
            if is_compiling():
                precision, state = resolve_grouped_mm_precisions(autocast_dtype)
                return triton_grouped_mm_amp(input, weight, row_offsets, precision, state, autocast_dtype)
            if input.dtype != autocast_dtype and needs_grad(input) and plain_tensor_call(input, weight, row_offsets):
                weight = weight.to(autocast_dtype)
                prepared_dtype = autocast_dtype
            else:
                input, weight = prepare_cuda_autocast_operands(input, (input, weight))
        else:
            # Runtime empty projections do not need materialized autocast operands.
            prepared_dtype = autocast_dtype
    input_precision, native_matmul_state = resolve_grouped_mm_precisions(prepared_dtype or input.dtype)
    return triton_grouped_mm(input, weight, row_offsets, input_precision, native_matmul_state, prepared_dtype)


def _check_metadata(input: Tensor, weight: Tensor, row_offsets: Tensor) -> None:
    if input.dim() != 2 or weight.dim() != 3:
        raise ValueError("grouped_mm requires input (M, K) and weight (E, N, K)")
    groups, _, channels = weight.shape
    require_shape(input.shape[1] == channels, "grouped_mm input and weight K must match")
    require_shape((groups != 0) | (input.shape[0] == 0), "grouped_mm with no groups requires an empty input")
    if row_offsets.dim() != 1:
        raise ValueError("grouped_mm row_offsets must have shape (E+1,)")
    require_shape(row_offsets.shape[0] == groups + 1, "grouped_mm row_offsets must have shape (E+1,)")
    if row_offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("grouped_mm row_offsets must be an int32 or int64 vector")
    if row_offsets.dtype == torch.int32:
        require_shape(input.shape[0] <= INT32_MAX, "grouped_mm row count exceeds int32 offset capacity")
