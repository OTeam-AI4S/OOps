# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    require_cuda,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    require_strided,
    unsupported,
)


def _validate_search_inputs(
    operator: str,
    predicted: Tensor,
    reference: Tensor,
    paired: Tensor,
    *row_operands: Tensor,
    row_message: str = "",
) -> None:
    operands = (predicted, reference, paired, *row_operands)
    if not all(isinstance(operand, Tensor) for operand in operands):
        raise TypeError(f"{operator} operands must be tensors")
    if any(isinstance(operand, NestedTensor) or operand.is_nested for operand in operands):
        raise unsupported(operator, "requires strided tensor operands")
    if predicted.ndim < 2:
        raise ValueError(f"{operator} coordinates must have shape (..., N, 3)")
    require_shape(predicted.shape[-1] == 3, f"{operator} coordinates must have final width three")
    require_shape_match(reference.shape, predicted.shape, f"{operator} coordinate shapes must agree")
    require_shape_match(paired.shape, predicted.shape[:-1], f"{operator} mask must match the position axis")
    for row_operand in row_operands:
        require_shape_match(row_operand.shape, paired.shape[:-1], f"{operator} row inputs must match the batch shape")
    if paired.dtype != torch.bool:
        raise ValueError(f"{operator} paired must use a bool mask")
    if any(row_operand.dtype != torch.float64 for row_operand in row_operands):
        raise ValueError(row_message or f"{operator} row inputs must use float64")
    require_same_device(operator, predicted, *operands[1:])
    require_strided(operator, *operands)
    if predicted.dtype != torch.float64 or reference.dtype != torch.float64:
        raise unsupported(operator, "requires float64 coordinates")
    require_no_forward_mode(operator, predicted, reference, *row_operands)
    require_cuda(operator, *operands)
