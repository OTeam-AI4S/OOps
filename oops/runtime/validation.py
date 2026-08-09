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

r"""Shared argument and shape validation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from numbers import Real
from operator import index
from sys import float_info
from typing import SupportsFloat

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops._errors import OOpsUnsupportedError

from .predicates import is_compiling


def unsupported(operator: str, reason: str, **context: object) -> OOpsUnsupportedError:
    r"""Build a consistent unsupported-dispatch error."""
    suffix = ""
    separator = " ("
    for key, value in context.items():
        suffix = f"{suffix}{separator}{key}={value}"
        separator = ", "
    if context:
        suffix = f"{suffix})"
    return OOpsUnsupportedError(f"{operator} {reason}{suffix}")


def describe_tensor(tensor: Tensor | None) -> str | None:
    return None if tensor is None else f"{tuple(tensor.shape)} {tensor.dtype} {tensor.device}"


def require_integer(value: int, name: str) -> int:
    r"""Read an integer extent without specializing symbolic dimensions."""
    if isinstance(value, (int, torch.SymInt)):
        return torch.sym_int(value)
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def require_finite_float(value: SupportsFloat, message: str, *, nonnegative: bool = False) -> float:
    r"""Convert an admitted scalar and check its range without specializing symbolic values."""
    try:
        scalar = float(value)
    except OverflowError:
        raise ValueError(message) from None
    lower = 0.0 if nonnegative else -float_info.max
    if is_compiling():
        torch._check(scalar >= lower)
        torch._check(scalar <= float_info.max)
    elif not lower <= scalar <= float_info.max:
        raise ValueError(message)
    return scalar


def require_nonnegative_real(value: Real, message: str) -> float:
    r"""Validate a real scalar, including negatives that round to float zero."""
    scalar = require_finite_float(value, message, nonnegative=True)
    if isinstance(value, Fraction):
        require_shape(value.numerator >= 0, message)
    elif not is_compiling() and scalar == 0.0 and value < 0:
        raise ValueError(message)
    return scalar


def require_shape(condition: bool, message: str) -> None:
    r"""Validate a shape relation without specializing data-dependent dimensions."""
    if is_compiling() or isinstance(condition, torch.SymBool):
        torch._check(condition)
    elif not condition:
        raise ValueError(message)


def tensor_or_placeholder(tensor: Tensor | None, placeholder: Tensor) -> Tensor:
    r"""Provide a valid launch pointer for an operand disabled by the kernel flags."""
    return placeholder if tensor is None else tensor


def require_shape_match(actual: Sequence[int], expected: Sequence[int], message: str) -> None:
    r"""Check shape equality without evaluating symbolic dimensions in Python."""
    if len(actual) != len(expected):
        raise ValueError(message)
    for size, wanted in zip(actual, expected, strict=True):
        require_shape(size == wanted, message)


def require_broadcast_axes(actual: Sequence[int], target: Sequence[int], message: str) -> None:
    r"""Validate directional broadcasting across already aligned axes."""
    for size, extent in zip(actual, target, strict=True):
        if not (statically_known_true(size == 1) or statically_known_true(size == extent)):
            require_shape(torch.sym_ite((size == 1) | (size == extent), 1, 0) == 1, message)


def validate_cpu_packed_offsets(
    operator: str,
    offsets: Tensor,
    total: int,
    *,
    operand: str,
    total_mismatch_message: str | None = None,
) -> None:
    name = f"{operator} {operand} offsets"
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError(f"{name} must be a one-dimensional CPU int64 tensor")
    if offsets.numel() == 0:
        raise ValueError(f"{name} must include the initial zero")
    if int(offsets[0]) != 0 or bool(torch.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"{name} must be monotonic and start at zero")
    covered = int(offsets[-1])
    if covered != total:
        raise ValueError(
            total_mismatch_message or f"{name} cover {covered} packed values, but the packed tensor contains {total}"
        )


def tensors_share_device(reference: Tensor, *tensors: Tensor | None) -> bool:
    r"""Return whether every provided tensor lives on ``reference``'s device."""
    return all(tensor is None or tensor.device == reference.device for tensor in tensors)


def require_same_device(operator: str, reference: Tensor, *tensors: Tensor | None) -> None:
    r"""Raise ``ValueError`` if provided operands have different devices."""
    if not tensors_share_device(reference, *tensors):
        devices = (reference.device, *(tensor.device for tensor in tensors if tensor is not None))
        raise ValueError(f"{operator} operands must be on the same device, got {devices}")


def require_strided(operator: str, *tensors: Tensor | None) -> None:
    r"""Reject layouts without strided storage before reshaping or reading strides."""
    if any(tensor is not None and tensor.layout is not torch.strided for tensor in tensors):
        raise unsupported(operator, "requires strided tensor operands")


def require_cuda(operator: str, *tensors: Tensor | None) -> None:
    r"""Raise ``OOpsUnsupportedError`` unless all provided tensors are CUDA tensors."""
    for tensor in tensors:
        if tensor is not None and not tensor.is_cuda:
            raise unsupported(operator, "requires CUDA tensors")
