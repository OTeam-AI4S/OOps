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

r"""Logical operand layout, casting, broadcasting, and copy custom ops."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, cast, overload

import torch
from torch import Tensor
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import guard_or_false, statically_known_true

from .dtypes import HALF_DTYPES, STANDARD_FLOAT_DTYPES
from .predicates import is_tracing
from .validation import require_shape

if TYPE_CHECKING:
    from danling.tensors import NestedTensor


def empty_contiguous(shape: Sequence[int], *, device: torch.device, dtype: torch.dtype) -> Tensor:
    r"""Allocate a tensor with the default contiguous layout."""
    return torch.empty(tuple(shape), device=device, dtype=dtype)


def cast_floating_tensor(tensor: Tensor, dtype: torch.dtype, device: torch.device) -> Tensor:
    r"""Cast a floating tensor on ``device`` to ``dtype``; leave all other tensors unchanged."""
    if tensor.is_floating_point() and tensor.device == device and tensor.dtype != dtype:
        return tensor.to(dtype)
    return tensor


def cast_floating_tensors_like(reference: Tensor, tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    r"""Cast floating tensors on ``reference``'s device to ``reference``'s dtype."""
    return tuple(cast_floating_tensor(tensor, reference.dtype, reference.device) for tensor in tensors)


@torch.compiler.allow_in_graph
def resolve_neg_for_layout(value: Tensor) -> Tensor:
    r"""Preserve logical values before compiled layout preparation."""
    return _ResolveLogicalNegation.apply(value) if value.is_neg() else value


@torch.compiler.allow_in_graph
def resolve_neg_for_layout_forward_ad(value: Tensor) -> Tensor:
    return _ResolveLogicalNegationWithJVP.apply(value) if value.is_neg() else value


def can_collapse_as_view(tensor: Tensor, start: int, stop: int) -> bool:
    r"""Check collapsible strides over the half-open axis range [start, stop)."""
    expected_stride = None
    for axis in range(stop - 1, start - 1, -1):
        size = tensor.shape[axis]
        if guard_or_false(size == 1):
            continue
        stride = tensor.stride(axis)
        if expected_stride is not None and not guard_or_false(stride == expected_stride):
            return False
        expected_stride = stride * size
    return True


def flatten_cuda_operand(tensor: Tensor, start: int, stop: int) -> Tensor:
    r"""Flatten an axis range using a logical CUDA copy only when a view is unavailable."""
    rank = tensor.ndim
    if not (-rank <= start < rank and -rank <= stop < rank):
        return tensor.flatten(start, stop)
    start, stop = start % rank, stop % rank
    if (
        start < stop
        and tensor.is_cuda
        and is_tracing(tensor)
        and not is_contiguous(tensor, false_if_dde=True)
        and not can_collapse_as_view(tensor, start, stop + 1)
    ):
        # A copying flatten would consume logical view bits in the compiler.
        tensor = copy_cuda_operand(tensor, tensor.dtype)
    return tensor.flatten(start, stop)


def cuda_autocast_target_dtype(reference: Tensor) -> torch.dtype | None:
    r"""Return the prepared dtype for CUDA half autocast on the reference device."""
    if not reference.is_cuda or not torch.is_autocast_enabled("cuda"):
        return None
    target_dtype = torch.get_autocast_dtype("cuda")
    return target_dtype if target_dtype in HALF_DTYPES else None


def prepare_cuda_autocast_operands(reference: Tensor, operands: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    r"""Cast eligible same-device floating operands to the active CUDA half-autocast dtype.

    Operands outside that device/dtype domain remain unchanged.
    """
    target_dtype = cuda_autocast_target_dtype(reference)
    if target_dtype is None:
        return operands
    return tuple(
        (
            cast_floating_tensor(operand, target_dtype, reference.device)
            if operand.dtype in STANDARD_FLOAT_DTYPES
            else operand
        )
        for operand in operands
    )


def packed_static_axis(value: NestedTensor, element_axis: int) -> int:
    r"""Map a static element axis to its slot after the flattened ragged prefix."""
    return value.packed_dim_order.index(element_axis) - len(value.ragged_dims) + 1


def expand_to_shape(value: Tensor, shape: Sequence[int], message: str) -> Tensor:
    r"""Expand to a target shape, including runtime-dependent singleton axes."""
    target = tuple(shape)
    missing = len(target) - value.dim()
    if missing < 0:
        raise ValueError(message)
    if is_tracing(value):
        for axis, (size, extent) in enumerate(zip(value.shape, target[missing:], strict=True)):
            if statically_known_true(size == 1) or statically_known_true(size == extent):
                continue
            require_shape((size == 1) | (size == extent), message)
            # A runtime singleton and an equal-width axis need different strides.
            indices = torch.arange(extent, device=value.device) % torch.sym_max(size, 1)
            value = value.index_select(axis, indices)
    else:
        for size, extent in zip(value.shape, target[missing:], strict=True):
            if size != 1 and size != extent:
                raise ValueError(message)
    return value.expand(target)


def broadcast_shapes(*shapes: Sequence[int], symbolic: bool = False) -> tuple[int, ...]:
    r"""Resolve a broadcast shape, including independent data-dependent axes."""
    if not symbolic:
        return tuple(torch.broadcast_shapes(*shapes))
    result: tuple[int, ...] = ()
    for shape in shapes:
        result = tuple(
            _broadcast_extent(left, right)
            for left, right in zip_longest(reversed(result), reversed(shape), fillvalue=1)
        )[::-1]
    return result


def compact_shape(shape: tuple[int, ...], live: int) -> tuple[int, ...]:
    r"""Preserve the rank with one stored value when the computation is empty."""
    return tuple(1 + live * (size - 1) for size in shape)


def restore_compact_view(value: Tensor, shape: tuple[int, ...], live: int) -> Tensor:
    return value.as_strided(shape, tuple(live * stride for stride in value.stride()))


def restore_compact_gradients(
    gradients: Sequence[Tensor | None], operands: Sequence[Tensor | None], live: int
) -> tuple[Tensor | None, ...]:
    if statically_known_true(live == 1):
        return tuple(gradients)
    return tuple(
        None if gradient is None else restore_compact_view(gradient, cast(Tensor, operand).shape, live)
        for gradient, operand in zip(gradients, operands, strict=True)
    )


def resolve_neg_preserving_broadcast(value: Tensor) -> Tensor:
    if not value.is_neg():
        return value
    distinct = tuple(slice(None, 1) if stride == 0 else slice(None) for stride in value.stride())
    return torch.neg(torch._neg_view(value[distinct])).expand(value.shape)


@torch.library.custom_op(
    "oops::_copy_cuda_operand",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor value, ScalarType dtype) -> Tensor",
)
def copy_cuda_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    r"""Copy logical values directly into a contiguous CUDA operand of the requested dtype."""
    return torch.empty(value.shape, device=value.device, dtype=dtype).copy_(value)


@copy_cuda_operand.register_fake
def _copy_cuda_operand_fake(value, dtype):
    return torch.empty(value.shape, device=value.device, dtype=dtype)


def _copy_cuda_operand_setup(ctx, inputs, output):
    ctx.input_dtype = inputs[0].dtype


def _copy_cuda_operand_backward(ctx, gradient):
    return gradient.to(ctx.input_dtype), None


copy_cuda_operand.register_autograd(_copy_cuda_operand_backward, setup_context=_copy_cuda_operand_setup)


_OPERAND_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")


_OPERAND_NEGATIVE_DISPATCH.impl("_copy_cuda_operand", torch.library.fallthrough_kernel)


@torch.library.custom_op("oops::_copy_cpu_logical_operand", mutates_args=(), device_types="cpu")
def _copy_cpu_logical_operand(value: Tensor) -> Tensor:
    return torch.empty(value.shape, device=value.device, dtype=value.dtype).copy_(value)


@_copy_cpu_logical_operand.register_fake
def _copy_cpu_logical_operand_fake(value):
    return torch.empty(value.shape, device=value.device, dtype=value.dtype)


_OPERAND_NEGATIVE_DISPATCH.impl("_copy_cpu_logical_operand", torch.library.fallthrough_kernel)


class _ResolveLogicalNegation(torch.autograd.Function):
    @staticmethod
    def forward(value: Tensor) -> Tensor:
        distinct = tuple(
            slice(None, 1) if statically_known_true(stride == 0) else slice(None) for stride in value.stride()
        )
        source = value[distinct]
        if value.is_cuda:
            return copy_cuda_operand(source, value.dtype).expand(value.shape)
        return _copy_cpu_logical_operand(source).expand(value.shape)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        pass

    @staticmethod
    def backward(ctx, gradient: Tensor) -> Tensor:
        # The logical copy is an identity even when the input itself has broadcast storage.
        return gradient


class _ResolveLogicalNegationWithJVP(_ResolveLogicalNegation):
    @staticmethod
    def jvp(ctx, direction):
        return None if direction is None else resolve_neg_for_layout(direction)


def _broadcast_extent(left: int, right: int) -> int:
    if statically_known_true(left == 1):
        return right
    if statically_known_true(right == 1) or statically_known_true(left == right):
        return left
    compatible = (left == right) | (left == 1) | (right == 1)
    torch._check(torch.sym_ite(compatible, 1, 0) == 1, lambda: "input dimensions cannot broadcast")
    # Keep derived extents arithmetic so later broadcast checks can compose them.
    extent = torch.sym_max(left, right) * torch.sym_min(torch.sym_min(left, right), 1)
    torch._check(extent >= 0)
    return extent


@overload
def _kernel_operand(tensor: None) -> None: ...


@overload
def _kernel_operand(tensor: Tensor) -> Tensor: ...


def _kernel_operand(tensor: Tensor | None) -> Tensor | None:
    if tensor is None:
        return None
    return tensor.contiguous().resolve_neg()
