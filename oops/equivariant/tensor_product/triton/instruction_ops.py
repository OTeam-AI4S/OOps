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
from math import prod

import torch
from torch import Tensor
from torch._C import _functorch

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    broadcast_shapes,
    empty_with_dependencies,
    forward_mode_active,
    functorch_transforms_active,
    independent_grad_views,
    is_compiling,
    native_autograd,
    needs_grad,
    plain_tensor_call,
    resolve_neg_for_layout,
)

from ..dynamic import _decode_instructions
from ..instructions import _INSTRUCTION_FIELDS, TensorProductInstruction, _EncodedInstruction
from ..layout import _pack_coupling_operand, _restore_coupling_gradient
from ..native import _equivariant_tensor_product_native
from . import instruction_generic
from .instruction_generic import (
    _cached_instruction_payload,
    _InstructionPayload,
    device_instruction_words,
    resolve_instruction_payload,
)

_SUPPORTED_CUDA_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)
_INSTRUCTION_WIDTH = len(_INSTRUCTION_FIELDS)


def _higher_order_grad_active() -> bool:
    if not functorch_transforms_active():
        return torch.is_grad_enabled()
    return sum(item.key() == _functorch.TransformType.Grad for item in _functorch.get_interpreter_stack()) > 1


def supports_equivariant_tensor_product(features: Tensor, basis: Tensor, weights: Tensor) -> bool:
    if not features.is_cuda:
        return False
    return all(
        operand.layout is torch.strided and operand.dtype in _SUPPORTED_CUDA_DTYPES
        for operand in (features, basis, weights)
    )


def _encode_instructions_flat(instructions: Sequence[TensorProductInstruction]) -> list[int | None]:
    return [getattr(item, field_name) for item in instructions for field_name in _INSTRUCTION_FIELDS]


def _payload_from_flat_encoded(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    flat_encoded: Sequence[int | None],
    output_channels: int,
    output_dim: int,
) -> _InstructionPayload:
    encoded: tuple[_EncodedInstruction, ...] = tuple(
        tuple(flat_encoded[start : start + _INSTRUCTION_WIDTH])  # type: ignore[misc]
        for start in range(0, len(flat_encoded), _INSTRUCTION_WIDTH)
    )
    return _cached_instruction_payload(
        (int(features.shape[-2]), int(features.shape[-1])),
        (int(basis.shape[-3]), int(basis.shape[-2]), int(basis.shape[-1])),
        (int(weights.shape[-2]), int(weights.shape[-1])),
        int(output_channels),
        int(output_dim),
        encoded,
        features.device,
    )


def triton_equivariant_tensor_product(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    *,
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    leading: tuple[int, ...],
) -> Tensor:
    operands = (features, basis, weights)
    if not plain_tensor_call(*operands):
        if output_channels == 0 or output_dim == 0:
            zero = torch.zeros((), device=features.device, dtype=features.dtype)
            return empty_with_dependencies(zero, *operands).pow(3).expand(*leading, output_channels, output_dim).clone()
        flat_encoded = _encode_instructions_flat(instructions)
        return _equivariant_tensor_product_forward(
            features,
            basis,
            weights,
            flat_encoded,
            output_channels,
            output_dim,
            input_precision,
            native_matmul_state,
        )

    payload = resolve_instruction_payload(features, basis, weights, instructions, output_channels, output_dim)
    if (
        output_channels == 0
        or output_dim == 0
        or payload.num_forward_tiles == 0
        or any(type(size) is int and size == 0 for size in leading)
    ):
        zero = torch.zeros((), device=features.device, dtype=features.dtype)
        return empty_with_dependencies(zero, *operands).pow(3).expand(*leading, output_channels, output_dim).clone()

    payload_words = device_instruction_words(payload, features)
    if needs_grad(*operands):
        return _EagerEquivariantTensorProduct.apply(
            features,
            basis,
            weights,
            tuple(instructions),
            payload,
            payload_words,
            int(output_channels),
            int(output_dim),
            input_precision,
            native_matmul_state,
            leading,
        )

    batches = prod(leading)
    packed_features = _pack_coupling_operand(features, 2, leading, batches)
    packed_basis = _pack_coupling_operand(basis, 3, leading, batches)
    packed_weights = _pack_coupling_operand(weights, 2, leading, batches)
    output = instruction_generic._run_forward(
        packed_features,
        packed_basis,
        packed_weights,
        payload_words,
        payload.offsets,
        payload.num_forward_tiles,
        int(output_channels),
        int(output_dim),
        payload.max_output_channels,
        payload.max_reduction,
        payload.block_out,
        payload.block_k,
        payload.block_dim,
        input_precision,
        native_matmul_state,
        verify_precision=False,
    )
    return output.reshape(*leading, output_channels, output_dim)


_EQUIVARIANT_TENSOR_PRODUCT_FORWARD_SCHEMA = (
    "(Tensor features, Tensor basis, Tensor weights, int?[] encoded, "
    "SymInt output_channels, SymInt output_dim, str input_precision, int native_matmul_state) -> Tensor"
)


@torch.library.custom_op(
    "oops::_equivariant_tensor_product_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_EQUIVARIANT_TENSOR_PRODUCT_FORWARD_SCHEMA,
)
def _equivariant_tensor_product_forward(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    encoded: list[int | None],
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    leading = tuple(torch.broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2]))
    batches = prod(leading)
    out_c = int(output_channels)
    out_d = int(output_dim)
    payload = _payload_from_flat_encoded(features, basis, weights, encoded, out_c, out_d)
    if batches == 0 or out_c == 0 or out_d == 0 or payload.num_forward_tiles == 0:
        instruction_generic._require_instruction_precision(features.dtype, input_precision, native_matmul_state)
        return torch.zeros((*leading, out_c, out_d), dtype=features.dtype, device=features.device)

    payload_words = device_instruction_words(payload, features)
    packed_features = _pack_coupling_operand(features, 2, leading, batches)
    packed_basis = _pack_coupling_operand(basis, 3, leading, batches)
    packed_weights = _pack_coupling_operand(weights, 2, leading, batches)
    output = instruction_generic._run_forward(
        packed_features,
        packed_basis,
        packed_weights,
        payload_words,
        payload.offsets,
        payload.num_forward_tiles,
        out_c,
        out_d,
        payload.max_output_channels,
        payload.max_reduction,
        payload.block_out,
        payload.block_k,
        payload.block_dim,
        input_precision,
        native_matmul_state,
    )
    return output.reshape(*leading, out_c, out_d)


@torch.library.register_fake(_equivariant_tensor_product_forward)
def _equivariant_tensor_product_forward_fake(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    encoded: list[int | None],
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
) -> Tensor:
    del encoded, input_precision, native_matmul_state
    leading = broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2], symbolic=True)
    return features.new_empty((*leading, output_channels, output_dim))


_EQUIVARIANT_TENSOR_PRODUCT_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor features, Tensor basis, Tensor weights, int?[] encoded, "
    "SymInt output_channels, SymInt output_dim, str input_precision, int native_matmul_state, "
    "bool need_features, bool need_basis, bool need_weights) -> (Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_equivariant_tensor_product_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_EQUIVARIANT_TENSOR_PRODUCT_BACKWARD_SCHEMA,
)
def _equivariant_tensor_product_backward(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    encoded: list[int | None],
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    need_features: bool,
    need_basis: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    leading = tuple(upstream.shape[:-2])
    batches = prod(leading)
    payload = _payload_from_flat_encoded(
        features,
        basis,
        weights,
        encoded,
        int(output_channels),
        int(output_dim),
    )
    if batches == 0 or payload.num_backward_tiles == 0:
        instruction_generic._require_instruction_precision(features.dtype, input_precision, native_matmul_state)
        return (
            torch.zeros_like(features) if need_features else None,
            torch.zeros_like(basis) if need_basis else None,
            torch.zeros_like(weights) if need_weights else None,
        )

    payload_words = device_instruction_words(payload, features)
    packed_features = _pack_coupling_operand(features, 2, leading, batches)
    packed_basis = _pack_coupling_operand(basis, 3, leading, batches)
    packed_weights = _pack_coupling_operand(weights, 2, leading, batches)
    packed_upstream = resolve_neg_for_layout(upstream) if is_compiling() else upstream
    if len(leading) != 1:
        packed_upstream = packed_upstream.reshape(batches, *upstream.shape[-2:])

    packed_df, packed_db, packed_dw = instruction_generic._run_backward(
        packed_upstream,
        packed_features,
        packed_basis,
        packed_weights,
        payload_words,
        payload.offsets,
        payload.num_backward_tiles,
        payload.max_output_channels,
        payload.max_reduction,
        payload.atomic_grad_weights,
        payload.weights_full_cover,
        payload.block_out,
        payload.block_k,
        payload.block_dim,
        input_precision,
        native_matmul_state,
        need_features=need_features,
        need_basis=need_basis,
        need_weights=need_weights,
    )
    df = _restore_coupling_gradient(packed_df, features, 2, leading)
    db = _restore_coupling_gradient(packed_db, basis, 3, leading)
    dw = _restore_coupling_gradient(packed_dw, weights, 2, leading)
    return (
        None if df is None else df.contiguous(),
        None if db is None else db.contiguous(),
        None if dw is None else dw.contiguous(),
    )


@torch.library.register_fake(_equivariant_tensor_product_backward)
def _equivariant_tensor_product_backward_fake(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    encoded: list[int | None],
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    need_features: bool,
    need_basis: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del upstream, encoded, output_channels, output_dim, input_precision, native_matmul_state
    return (
        torch.empty_like(features, memory_format=torch.contiguous_format) if need_features else None,
        torch.empty_like(basis, memory_format=torch.contiguous_format) if need_basis else None,
        torch.empty_like(weights, memory_format=torch.contiguous_format) if need_weights else None,
    )


def _equivariant_tensor_product_setup_context(ctx, inputs, output) -> None:
    del output
    (
        features,
        basis,
        weights,
        encoded,
        output_channels,
        output_dim,
        input_precision,
        native_matmul_state,
    ) = inputs
    ctx.save_for_backward(features, basis, weights)
    ctx.encoded = encoded
    ctx.output_channels = output_channels
    ctx.output_dim = output_dim
    ctx.input_precision = input_precision
    ctx.native_matmul_state = native_matmul_state


@torch.autocast("cuda", enabled=False)
def _equivariant_native_vjp(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    *,
    output_channels: int,
    output_dim: int,
    needs: tuple[bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not any(needs):
        return None, None, None
    operands = (features, basis, weights)
    with native_autograd():
        leaves = tuple(
            value.detach().requires_grad_() if need and not value.requires_grad else value
            for value, need in zip(operands, needs, strict=True)
        )
        views = independent_grad_views(leaves, needs)
        active = tuple(value for value, need in zip(views, needs, strict=True) if need and value is not None)
        output = _equivariant_tensor_product_native(
            views[0],  # type: ignore[arg-type]
            views[1],  # type: ignore[arg-type]
            views[2],  # type: ignore[arg-type]
            instructions,
            output_channels=output_channels,
            output_dim=output_dim,
        )
        if not output.requires_grad:
            return tuple(
                torch.zeros_like(value) if need else None for value, need in zip(operands, needs, strict=True)
            )  # type: ignore[return-value]
        grads = iter(
            torch.autograd.grad(
                output,
                active,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        )
    return tuple(next(grads) if need else None for need in needs)  # type: ignore[return-value]


def _equivariant_tensor_product_autograd_backward(ctx, upstream: Tensor):
    features, basis, weights = ctx.saved_tensors
    needs = tuple(ctx.needs_input_grad[:3])
    if _higher_order_grad_active() or forward_mode_active(upstream):
        instruction_generic._require_instruction_precision(features.dtype, ctx.input_precision, ctx.native_matmul_state)
        df, db, dw = _equivariant_native_vjp(
            upstream,
            features,
            basis,
            weights,
            _decode_instructions(tuple(ctx.encoded)),
            output_channels=int(ctx.output_channels),
            output_dim=int(ctx.output_dim),
            needs=needs,  # type: ignore[arg-type]
        )
        return df, db, dw, None, None, None, None, None
    df, db, dw = _equivariant_tensor_product_backward(
        upstream,
        features,
        basis,
        weights,
        ctx.encoded,
        ctx.output_channels,
        ctx.output_dim,
        ctx.input_precision,
        ctx.native_matmul_state,
        *needs,
    )
    return df, db, dw, None, None, None, None, None


torch.library.register_autograd(
    _equivariant_tensor_product_forward,
    _equivariant_tensor_product_autograd_backward,
    setup_context=_equivariant_tensor_product_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _operator in ("_equivariant_tensor_product_forward", "_equivariant_tensor_product_backward"):
    _NEGATIVE_DISPATCH.impl(_operator, torch.library.fallthrough_kernel)


class _EagerEquivariantTensorProduct(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        features: Tensor,
        basis: Tensor,
        weights: Tensor,
        instructions: tuple[TensorProductInstruction, ...],
        payload: _InstructionPayload,
        payload_words: Tensor,
        output_channels: int,
        output_dim: int,
        input_precision: str,
        native_matmul_state: int,
        leading: tuple[int, ...],
    ) -> Tensor:
        batches = prod(leading)
        packed_features = _pack_coupling_operand(features, 2, leading, batches)
        packed_basis = _pack_coupling_operand(basis, 3, leading, batches)
        packed_weights = _pack_coupling_operand(weights, 2, leading, batches)
        ctx.save_for_backward(
            features,
            basis,
            weights,
            payload_words,
            packed_features,
            packed_basis,
            packed_weights,
        )
        ctx.instructions = instructions
        ctx.output_channels = output_channels
        ctx.output_dim = output_dim
        ctx.payload = payload
        ctx.input_precision = input_precision
        ctx.native_matmul_state = native_matmul_state
        ctx.leading = leading
        output = instruction_generic._run_forward(
            packed_features,
            packed_basis,
            packed_weights,
            payload_words,
            payload.offsets,
            payload.num_forward_tiles,
            output_channels,
            output_dim,
            payload.max_output_channels,
            payload.max_reduction,
            payload.block_out,
            payload.block_k,
            payload.block_dim,
            input_precision,
            native_matmul_state,
            verify_precision=False,
        )
        return output.reshape(*leading, output_channels, output_dim)

    @staticmethod
    def backward(ctx, upstream: Tensor):
        (
            features,
            basis,
            weights,
            payload_words,
            packed_features,
            packed_basis,
            packed_weights,
        ) = ctx.saved_tensors
        need_features, need_basis, need_weights = ctx.needs_input_grad[:3]
        payload: _InstructionPayload = ctx.payload

        if _higher_order_grad_active() or forward_mode_active(upstream):
            instruction_generic._require_instruction_precision(
                features.dtype, ctx.input_precision, ctx.native_matmul_state
            )
            df, db, dw = _equivariant_native_vjp(
                upstream,
                features,
                basis,
                weights,
                ctx.instructions,
                output_channels=ctx.output_channels,
                output_dim=ctx.output_dim,
                needs=(need_features, need_basis, need_weights),
            )
            return df, db, dw, None, None, None, None, None, None, None, None

        leading = ctx.leading
        batches = prod(leading)
        packed_upstream = upstream if len(leading) == 1 else upstream.reshape(batches, *upstream.shape[-2:])
        packed_df, packed_db, packed_dw = instruction_generic._run_backward(
            packed_upstream,
            packed_features,
            packed_basis,
            packed_weights,
            payload_words,
            payload.offsets,
            payload.num_backward_tiles,
            payload.max_output_channels,
            payload.max_reduction,
            payload.atomic_grad_weights,
            payload.weights_full_cover,
            payload.block_out,
            payload.block_k,
            payload.block_dim,
            ctx.input_precision,
            ctx.native_matmul_state,
            need_features=need_features,
            need_basis=need_basis,
            need_weights=need_weights,
        )
        df = _restore_coupling_gradient(packed_df, features, 2, leading)
        db = _restore_coupling_gradient(packed_db, basis, 3, leading)
        dw = _restore_coupling_gradient(packed_dw, weights, 2, leading)
        return df, db, dw, None, None, None, None, None, None, None, None
