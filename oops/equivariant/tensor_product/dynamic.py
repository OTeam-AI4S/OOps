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

from collections.abc import Sequence
from functools import lru_cache
from math import prod
from typing import cast

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_or_false

from oops.runtime import broadcast_shapes, independent_grad_views, native_autograd, unsupported

from .autocast import _cpu_autocast_context, _cpu_autocast_dtype, _deferred_autocast_dtype
from .instructions import _INSTRUCTION_FIELDS, TensorProductInstruction, _EncodedInstruction
from .native import _equivariant_tensor_product_native
from .native_plan import _evaluate_blocks, _plan_execution, _row_chunk

_OPERAND_TAILS = (2, 3, 2)


def _equivariant_tensor_product_dynamic(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    *,
    output_channels: int,
    output_dim: int,
    basis_origin: int,
) -> Tensor:
    if features.is_cuda:
        raise unsupported("equivariant_tensor_product", "native PyTorch execution is restricted to CPU")
    # Graph-internal sizes become concrete when the shared row tiler runs.
    encoded = [getattr(instruction, field) for instruction in instructions for field in _INSTRUCTION_FIELDS]
    if basis_origin:
        for start in range(_INSTRUCTION_FIELDS.index("basis_start"), len(encoded), len(_INSTRUCTION_FIELDS)):
            encoded[start] -= basis_origin
            stop = encoded[start + 1]
            if stop is not None:
                encoded[start + 1] = stop - basis_origin
    cpu_autocast = _cpu_autocast_dtype(features)
    return _forward(features, basis, weights, encoded, output_channels, output_dim, cpu_autocast)


def _crop_basis_before_autocast(
    features: Tensor, basis: Tensor, weights: Tensor, instructions: Sequence[TensorProductInstruction]
) -> tuple[Tensor, int]:
    dtype = _deferred_autocast_dtype(features, basis, weights, symbolic=True)
    if dtype is None or basis.dtype == dtype:
        return basis, 0
    starts = [instruction.basis_start for instruction in instructions]
    stops = [instruction.basis_stop for instruction in instructions]
    if any(type(start) is not int for start in starts) or any(
        stop is not None and type(stop) is not int for stop in stops
    ):
        return basis, 0
    start = min(starts)
    last_stop = max([0] + [stop for stop in stops if stop is not None])
    width = basis.shape[-2]
    # Invalid bounds must be validated against the original basis.
    if (
        start < 0
        or not guard_or_false(max(max(starts), last_stop) <= width)
        or any(stop is not None and stop < first for first, stop in zip(starts, stops, strict=True))
    ):
        return basis, 0
    stop = None if any(value is None for value in stops) else last_stop
    if start == 0 and (stop is None or guard_or_false(width <= stop)):
        return basis, 0
    return basis[..., start:stop, :], start


@lru_cache(maxsize=128)
def _decode_instructions(encoded: tuple[int | None, ...]) -> tuple[TensorProductInstruction, ...]:
    width = len(_INSTRUCTION_FIELDS)
    return tuple(
        TensorProductInstruction(*cast(_EncodedInstruction, encoded[start : start + width]))
        for start in range(0, len(encoded), width)
    )


@torch.library.custom_op(
    "oops::_equivariant_tensor_product_dynamic",
    mutates_args=(),
    schema=(
        "(Tensor features, Tensor basis, Tensor weights, SymInt?[] encoded,"
        " SymInt channels, SymInt dim, ScalarType? cpu_autocast) -> Tensor"
    ),
)
def _forward(features, basis, weights, encoded, channels, dim, cpu_autocast):
    if features.is_cuda:
        raise unsupported("equivariant_tensor_product", "native PyTorch execution is restricted to CPU")
    with _cpu_autocast_context(cpu_autocast):
        return _equivariant_tensor_product_native(
            features, basis, weights, _decode_instructions(tuple(encoded)), output_channels=channels, output_dim=dim
        ).contiguous()


@_forward.register_fake
def _forward_fake(features, basis, weights, encoded, channels, dim, cpu_autocast):
    leading = broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2], symbolic=True)
    dtype = features.dtype if cpu_autocast is None or features.dtype == torch.float64 else cpu_autocast
    return features.new_empty((*leading, channels, dim), dtype=dtype)


def _tile_vjp(output_shape, values, grad, blocks, runs, needs, *, create_graph):
    with native_autograd():
        if create_graph:
            values = independent_grad_views(values, needs)
        else:
            values = tuple(value.detach().requires_grad_(need) for value, need in zip(values, needs, strict=True))
        active = tuple(value for value, need in zip(values, needs, strict=True) if need)
        output = _evaluate_blocks(output_shape, *values, blocks, runs)
        requested_gradients = iter(
            torch.autograd.grad(output, active, grad, create_graph=create_graph, materialize_grads=True)
        )
    return tuple(next(requested_gradients) if need else None for need in needs)


@torch.library.custom_op(
    "oops::_equivariant_tensor_product_dynamic_backward",
    mutates_args=(),
    schema=(
        "(Tensor grad, Tensor features, Tensor basis, Tensor weights, SymInt?[] encoded,"
        " SymInt channels, ScalarType? cpu_autocast, bool[] needs) -> (Tensor?, Tensor?, Tensor?)"
    ),
)
def _backward(grad, features, basis, weights, encoded, channels, cpu_autocast, needs):
    if features.is_cuda:
        raise unsupported("equivariant_tensor_product", "native PyTorch execution is restricted to CPU")
    with _cpu_autocast_context(cpu_autocast):
        return _execute_vjp(grad, features, basis, weights, encoded, channels, needs)


def _execute_vjp(grad, features, basis, weights, encoded, channels, needs, *, create_graph=False):
    values = features, basis, weights
    prefix = grad.shape[:-2]
    blocks, runs, chunk_rows, _, _ = _plan_execution(*values, _decode_instructions(tuple(encoded)), channels)
    rows = prod(prefix)
    if rows <= chunk_rows:
        result = _tile_vjp(grad.shape, values, grad, blocks, runs, needs, create_graph=create_graph)
        return tuple(None if value is None else value.contiguous() for value in result)

    result = tuple(value.new_zeros(value.shape) if need else None for value, need in zip(values, needs, strict=True))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        tiles, indices = zip(
            *(_row_chunk(value, tail, prefix, start, stop) for value, tail in zip(values, _OPERAND_TAILS, strict=True)),
            strict=True,
        )
        grad_tile, _ = _row_chunk(grad, 2, prefix, start, stop)
        grads = _tile_vjp(grad_tile.shape, tiles, grad_tile, blocks, runs, needs, create_graph=create_graph)
        for dest, local, index, tail in zip(result, grads, indices, _OPERAND_TAILS, strict=True):
            if dest is None:
                continue
            if index is not None:
                dest.index_put_(index, local, accumulate=True)
            elif dest.ndim == tail:
                dest.add_(local.sum(dim=0))
            else:
                dest.flatten(0, dest.ndim - tail - 1)[start:stop].copy_(local)
    return result


@_backward.register_fake
def _backward_fake(grad, features, basis, weights, encoded, channels, cpu_autocast, needs):
    return tuple(
        value.new_empty(value.shape) if need else None
        for value, need in zip((features, basis, weights), needs, strict=True)
    )


def _setup_context(ctx, inputs, output):
    features, basis, weights, encoded, channels, dim, cpu_autocast = inputs
    ctx.save_for_backward(features, basis, weights)
    ctx.encoded = encoded
    ctx.channels = channels
    ctx.cpu_autocast = cpu_autocast


def _autograd_backward(ctx, grad):
    args = grad, *ctx.saved_tensors, ctx.encoded, ctx.channels
    needs = ctx.needs_input_grad[:3]
    if torch.is_grad_enabled():
        with _cpu_autocast_context(ctx.cpu_autocast):
            gradients = _execute_vjp(*args, needs, create_graph=True)
    else:
        gradients = _backward(*args, ctx.cpu_autocast, list(needs))
    return *gradients, None, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)
