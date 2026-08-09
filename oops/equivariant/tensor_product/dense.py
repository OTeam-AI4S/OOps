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
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

from oops.runtime import (
    broadcast_shapes,
    forward_mode_active,
    needs_grad,
    plain_tensor_call,
    require_native_matmul_precision_state,
    unsupported,
)

from .adjoint import (
    _dense_tensor_product_adjoint,
    _empty_tensor_product_adjoint,
    _empty_tensor_product_output,
    _has_empty_tensor_product,
    _tensor_product_adjoint_fake,
    _tensor_product_adjoint_live,
    _tensor_product_adjoint_reads,
)
from .layout import _canonical_dense_tensor_product
from .replay import _make_symbolic_replay_adjoint
from .triton.dense_generic import _require_dense_precision, _triton_dense_backward, _triton_dense_forward


def _prepare_operands(
    operands: tuple[Tensor, Tensor, Tensor], dtype: torch.dtype | None
) -> tuple[Tensor, Tensor, Tensor]:
    if dtype is None:
        return operands
    features, basis, weights = operands
    return features.to(dtype), basis.to(dtype), weights.to(dtype)


@torch.library.custom_op("oops::_weighted_tensor_product_dense_forward", mutates_args=(), device_types="cuda")
def _forward(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    precision: str,
    state: int,
    symbolic: bool,
    prepared_dtype: torch.dtype | None,
) -> Tensor:
    if not symbolic:
        return _triton_dense_forward(features, basis, weights, precision, state)
    leading = torch.broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2])
    output_shape = (*leading, weights.shape[-2], basis.shape[-1])
    if _has_empty_tensor_product(features, basis, output_shape):
        dtype = features.dtype if prepared_dtype is None else prepared_dtype
        _require_dense_precision(dtype, precision, state)
        return torch.zeros(output_shape, dtype=dtype, device=features.device)
    prepared = _prepare_operands((features, basis, weights), prepared_dtype)
    packed = _canonical_dense_tensor_product(*prepared, leading)
    output = _triton_dense_forward(*packed, precision, state)
    return output.reshape(output_shape)


@_forward.register_fake
def _forward_fake(features, basis, weights, precision, state, symbolic, prepared_dtype):
    del precision, state
    leading = (
        broadcast_shapes(features.shape[:-2], basis.shape[:-3], weights.shape[:-2], symbolic=True)
        if symbolic
        else features.shape[:-2]
    )
    dtype = features.dtype if prepared_dtype is None else prepared_dtype
    return torch.empty((*leading, weights.shape[-2], basis.shape[-1]), dtype=dtype, device=features.device)


@torch.library.custom_op(
    "oops::_weighted_tensor_product_dense_vjp",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad, Tensor features, Tensor basis, Tensor weights, str precision, int state, "
        "bool need_features, bool need_basis, bool need_weights, bool symbolic, "
        "ScalarType? prepared_dtype, bool native_replay, ScalarType? replay_autocast) -> (Tensor?, Tensor?, Tensor?)"
    ),
)
def _backward(
    grad: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    precision: str,
    state: int,
    need_features: bool,
    need_basis: bool,
    need_weights: bool,
    symbolic: bool,
    prepared_dtype: torch.dtype | None,
    native_replay: bool,
    replay_autocast: torch.dtype | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    operands = features, basis, weights
    needs = need_features, need_basis, need_weights
    if _has_empty_tensor_product(features, basis, grad.shape):
        dtype = features.dtype if prepared_dtype is None else prepared_dtype
        _require_dense_precision(dtype, precision, state)
        df, db, dw = _empty_tensor_product_adjoint(operands, needs)
        return df, db, dw
    if not symbolic:
        return _triton_dense_backward(grad, *operands, precision, state, *needs)
    if native_replay:
        require_native_matmul_precision_state("weighted_tensor_product", state)
        with _native_cuda_autocast(replay_autocast):
            return _native_logical_replay((grad, *operands), needs, prepared_dtype, replay_autocast)
    leading = tuple(grad.shape[:-2])
    packed, packed_grad = _prepare_adjoint(operands, grad, prepared_dtype, read=_tensor_product_adjoint_reads(needs))
    gradients = _triton_dense_backward(packed_grad, *packed, precision, state, *needs)
    return _restore_gradient_layout(gradients, operands, leading, restore_dtype=prepared_dtype is not None)


def _prepare_adjoint(
    operands: tuple[Tensor, Tensor, Tensor],
    grad: Tensor,
    prepared_dtype: torch.dtype | None,
    *,
    read: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
    if not all(read):
        # An unread operand only supplies the destination's shape and prepared dtype.
        features, basis, weights = (
            (
                value
                if needed
                else torch.empty((), device=value.device, dtype=prepared_dtype or value.dtype).expand(value.shape)
            )
            for value, needed in zip(operands, read, strict=True)
        )
        operands = features, basis, weights
    prepared = _prepare_operands(operands, prepared_dtype)
    packed = _canonical_dense_tensor_product(*prepared, tuple(grad.shape[:-2]))
    return packed, grad.reshape(packed[0].shape[0], *grad.shape[-2:])


def _restore_gradient_layout(gradients, operands, leading, *, restore_dtype: bool):
    return tuple(
        (
            None
            if grad is None
            else grad.reshape(*leading, *value.shape[-tail:])
            .sum_to_size(value.shape)
            .contiguous()
            .to(value.dtype if restore_dtype else grad.dtype)
        )
        for grad, value, tail in zip(gradients, operands, (2, 3, 2), strict=True)
    )


@_backward.register_fake
def _backward_fake(
    grad,
    features,
    basis,
    weights,
    precision,
    state,
    need_features,
    need_basis,
    need_weights,
    symbolic,
    prepared_dtype,
    native_replay,
    replay_autocast,
):
    del precision, state, symbolic, prepared_dtype, native_replay, replay_autocast
    live = _tensor_product_adjoint_live(features, basis, grad.shape)
    return (
        _tensor_product_adjoint_fake(features, live) if need_features else None,
        _tensor_product_adjoint_fake(basis, live) if need_basis else None,
        _tensor_product_adjoint_fake(weights, live) if need_weights else None,
    )


def _setup_context(ctx, inputs, output) -> None:
    del output
    features, basis, weights, precision, state, symbolic, prepared_dtype = inputs
    operands = features, basis, weights
    reads = (True, True, True) if symbolic else _tensor_product_adjoint_reads(ctx.needs_input_grad[:3])
    ctx.operand_metadata = tuple(
        None if read else (value.shape, value.device, value.dtype) for value, read in zip(operands, reads, strict=True)
    )
    ctx.save_for_backward(*(value if read else None for value, read in zip(operands, reads, strict=True)))
    ctx.precision = precision
    ctx.state = state
    ctx.symbolic = symbolic
    ctx.prepared_dtype = prepared_dtype


def _saved_operands(ctx):
    return tuple(
        value if spec is None else torch.empty((), device=spec[1], dtype=spec[2]).expand(spec[0])
        for value, spec in zip(ctx.saved_tensors, ctx.operand_metadata, strict=True)
    )


def _logical_native_adjoint(grad, operands, needs, prepared_dtype, *, restore_dtype=False):
    packed, packed_grad = _prepare_adjoint(operands, grad, prepared_dtype)
    gradients = _dense_tensor_product_adjoint(packed_grad, *packed, needs)
    return _restore_gradient_layout(
        gradients, operands, grad.shape[:-2], restore_dtype=restore_dtype or prepared_dtype is not None
    )


def _native_cuda_autocast(dtype: torch.dtype | None):
    return torch.autocast("cuda", enabled=dtype is not None, dtype=dtype, cache_enabled=False)


def _native_logical_replay(inputs, needs, prepared_dtype, _autocast_dtype):
    grad, features, basis, weights = inputs
    return _logical_native_adjoint(grad, (features, basis, weights), needs, prepared_dtype, restore_dtype=True)


_replay_adjoint = _make_symbolic_replay_adjoint(
    "oops::_weighted_tensor_product_dense_mixed_vjp",
    _native_logical_replay,
    device_types="cuda",
    autocast_context=_native_cuda_autocast,
)


def _setup_replay_context(ctx, inputs, output):
    del output
    ctx.save_for_backward(*inputs[:4])
    ctx.vjp_needs = list(inputs[6:9])
    ctx.prepared_dtype, ctx.native_replay, ctx.replay_autocast = inputs[-3:]
    ctx.set_materialize_grads(False)


def _replay_backward(ctx, grad_features, grad_basis, grad_weights):
    if not ctx.native_replay:
        raise unsupported("weighted_tensor_product", "requires native replay for higher-order reverse mode")
    gradients = _replay_adjoint(
        ctx.saved_tensors,
        ctx.vjp_needs,
        (grad_features, grad_basis, grad_weights),
        ctx.needs_input_grad[:4],
        prepared_dtype=ctx.prepared_dtype,
        autocast_dtype=ctx.replay_autocast,
    )
    return (*gradients, *((None,) * 9))


torch.library.register_autograd(_backward, _replay_backward, setup_context=_setup_replay_context)


def _autograd_backward(ctx, grad):
    features, basis, weights = _saved_operands(ctx)
    needs = tuple(ctx.needs_input_grad[:3])
    if not (torch.is_grad_enabled() or forward_mode_active(grad)):
        gradients = _backward(
            grad,
            features,
            basis,
            weights,
            ctx.precision,
            ctx.state,
            *needs,
            ctx.symbolic,
            ctx.prepared_dtype,
            False,
            None,
        )
    elif not ctx.symbolic or _has_empty_tensor_product(features, basis, grad.shape):
        require_native_matmul_precision_state("weighted_tensor_product", ctx.state)
        gradients = _dense_tensor_product_adjoint(grad, features, basis, weights, needs)
    else:
        operands = features, basis, weights
        if any(has_free_unbacked_symbols(value) for value in (grad, *operands)):
            autocast = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
            gradients = _backward(
                grad, *operands, ctx.precision, ctx.state, *needs, True, ctx.prepared_dtype, True, autocast
            )
        else:
            require_native_matmul_precision_state("weighted_tensor_product", ctx.state)
            gradients = _logical_native_adjoint(grad, operands, needs, ctx.prepared_dtype)
    return (*gradients, None, None, None, None)


torch.library.register_autograd(_forward, _autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_weighted_tensor_product_dense_forward", "_weighted_tensor_product_dense_vjp"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _weighted_tensor_product_dense(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    precision: str,
    state: int,
    leading: tuple[int, ...],
    *,
    symbolic: bool = False,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    output_shape = (*leading, weights.shape[-2], basis.shape[-1])
    if _has_empty_tensor_product(features, basis, output_shape):
        return _empty_tensor_product_output(
            (features, basis, weights), output_shape, dtype=prepared_dtype or features.dtype
        )
    if symbolic or prepared_dtype is not None:
        return _forward(features, basis, weights, precision, state, True, prepared_dtype)
    features, basis, weights = _canonical_dense_tensor_product(features, basis, weights, leading)
    if not plain_tensor_call(features, basis, weights):
        output = _forward(features, basis, weights, precision, state, False, None)
    elif needs_grad(features, basis, weights):
        output = _DenseTensorProduct.apply(features, basis, weights, precision, state)
    else:
        output = _triton_dense_forward(features, basis, weights, precision, state)
    return output.reshape(output_shape)


class _DenseTensorProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features: Tensor, basis: Tensor, weights: Tensor, precision: str, state: int) -> Tensor:
        _setup_context(ctx, (features, basis, weights, precision, state, False, None), None)
        return _triton_dense_forward(features, basis, weights, precision, state)

    @staticmethod
    def backward(ctx, grad: Tensor):
        features, basis, weights = _saved_operands(ctx)
        needs = tuple(ctx.needs_input_grad[:3])
        if torch.is_grad_enabled() or forward_mode_active(grad):
            require_native_matmul_precision_state("weighted_tensor_product", ctx.state)
            return (*_dense_tensor_product_adjoint(grad, features, basis, weights, needs), None, None)
        return (*_triton_dense_backward(grad, features, basis, weights, ctx.precision, ctx.state, *needs), None, None)
