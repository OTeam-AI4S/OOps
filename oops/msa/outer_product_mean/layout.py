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

from typing import TypeVar

import torch
from torch import Tensor
from torch._prims_common import is_contiguous

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    copy_cuda_operand,
    cuda_autocast_target_dtype,
    is_compiling,
    require_shape_match,
    restore_compact_view,
    unsupported,
)

MSA_PROJECTION_WORKSPACE_BYTES = 1 << 30

_Operand = TypeVar("_Operand", bound=Tensor | None)


def _projection_preparation_rows(value: Tensor) -> int:
    row_bytes = value.shape[-1] * value.element_size() + value.dim() * torch.int64.itemsize
    return max(1, MSA_PROJECTION_WORKSPACE_BYTES // row_bytes)


def _projection_row_indices(shape: tuple[int, ...], start: int, stop: int, device: torch.device) -> tuple[Tensor, ...]:
    offset = torch.arange(start, stop, device=device, dtype=torch.int64)
    indices = []
    for extent in reversed(shape[1:]):
        indices.append(offset % extent)
        offset = offset // extent
    indices.append(offset)
    return tuple(reversed(indices))


def _copy_segment_metadata(value: Tensor, device: torch.device) -> Tensor:
    # Pinned metadata is retained by the capture's host allocator pool.
    return value.pin_memory().to(device=device, non_blocking=True)


def _require_projection_shapes(
    channels: int,
    weights: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    output_bias: Tensor | None,
) -> None:
    _, _, left_weight, _, output_weight = weights
    if left_weight.dim() != 2:
        raise ValueError("left_weight must have shape (hidden_size, msa_size)")
    if output_weight.dim() != 2:
        raise ValueError("output_weight must have shape (output_size, hidden_size**2)")
    hidden, outputs = left_weight.shape[0], output_weight.shape[0]
    expected = ((channels,), (channels,), (hidden, channels), (hidden, channels), (outputs, hidden * hidden))
    names = ("msa_norm_weight", "msa_norm_bias", "left_weight", "right_weight", "output_weight")
    for name, weight, shape in zip(names, weights, expected, strict=True):
        require_shape_match(weight.shape, shape, f"{name} shape must match the MSA and projection widths")
    for name, bias in (("left_bias", left_bias), ("right_bias", right_bias)):
        if bias is not None:
            require_shape_match(bias.shape, (hidden,), f"{name} shape must match the hidden width")
    if output_bias is not None:
        require_shape_match(output_bias.shape, (outputs,), "output_bias must match the output width")


def _resolve_projection_dtype(
    msa: Tensor, operands: tuple[Tensor | None, ...], *, outer_dtype: torch.dtype | None
) -> torch.dtype:
    provided = tuple(value for value in operands if value is not None)
    autocast_dtype = cuda_autocast_target_dtype(msa)
    if autocast_dtype is None:
        if any(value.dtype != msa.dtype for value in provided):
            raise unsupported(
                "outer_product_mean",
                "outside CUDA float16/bfloat16 autocast requires every projection operand in the msa dtype",
                msa_dtype=msa.dtype,
                projection_dtypes=tuple(value.dtype for value in provided),
            )
    elif any(value.dtype not in STANDARD_FLOAT_DTYPES for value in provided):
        raise unsupported(
            "outer_product_mean",
            "inside CUDA autocast requires float16/bfloat16/float32 projection operands",
            projection_dtypes=tuple(value.dtype for value in provided),
        )
    if outer_dtype is not None and outer_dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "outer_product_mean", "requires a float16, bfloat16, or float32 outer_dtype", dtype=outer_dtype
        )
    return msa.dtype if autocast_dtype is None else autocast_dtype


def _dense_output_live(output_shape: list[int]) -> int:
    batch, tokens, _, channels = output_shape
    return torch.sym_min(torch.sym_min(batch, tokens), torch.sym_min(channels, 1))


def _batch_operand_shape(shape: tuple[int, ...], live: int) -> tuple[int, ...]:
    return tuple(torch.sym_min(size, torch.sym_max(size * live, 1)) for size in shape)


def _compact_batch_adjoint(operand: Tensor | None, need: bool, live: int, *, fake: bool) -> Tensor | None:
    if not need or operand is None:
        return None
    shape = _batch_operand_shape(operand.shape, live)
    create = torch.empty if fake else torch.zeros
    return create(shape, device=operand.device, dtype=operand.dtype)


def _compact_work_operand(value: Tensor, live: int) -> Tensor:
    return _CompactWorkOperand.apply(value, live)


def _compact_projection_operand(value: _Operand, dtype: torch.dtype, live: int) -> _Operand:
    if value is None or (value.dtype == dtype and is_contiguous(value, false_if_dde=True)):
        return value
    return _compact_work_operand(value, live)


def _prepare_projection_operands(
    dtype: torch.dtype,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    output_bias: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    def prepare(value: Tensor) -> Tensor:
        if is_compiling() and value.is_cuda:
            return (
                value
                if value.dtype == dtype and is_contiguous(value, false_if_dde=True)
                else copy_cuda_operand(value, dtype)
            )
        if value.dtype != dtype:
            return value.to(dtype=dtype, memory_format=torch.contiguous_format)
        return value.contiguous()

    return (
        prepare(left_weight),
        prepare(right_weight),
        prepare(output_weight),
        None if left_bias is None else prepare(left_bias),
        None if right_bias is None else prepare(right_bias),
        None if output_bias is None else prepare(output_bias),
    )


@torch.compiler.allow_in_graph
class _CompactWorkOperand(torch.autograd.Function):
    @staticmethod
    def forward(value: Tensor, live: int) -> Tensor:
        # Bound inactive storage by slicing logical axes, without assuming physical strides.
        for axis, size in enumerate(_batch_operand_shape(value.shape, live)):
            value = torch.ops.aten.slice.Tensor(value, axis, 0, size)
        return value

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        value, ctx.live = inputs
        ctx.shape = value.shape

    @staticmethod
    def backward(ctx, upstream: Tensor) -> tuple[Tensor, None]:
        return restore_compact_view(upstream, ctx.shape, ctx.live), None
