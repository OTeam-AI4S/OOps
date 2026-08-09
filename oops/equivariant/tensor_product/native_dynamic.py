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

from oops.runtime import independent_grad_views, native_autograd

from .adjoint import (
    _empty_tensor_product_adjoint,
    _empty_tensor_product_output,
    _has_empty_tensor_product,
    _tensor_product_adjoint_fake,
    _tensor_product_adjoint_live,
)
from .autocast import _cpu_autocast_context, _cpu_autocast_dtype
from .native import _weighted_tensor_product_native
from .replay import _make_symbolic_replay_adjoint


def _weighted_tensor_product_native_dynamic(features, basis, weights, *, leading):
    autocast = _cpu_autocast_dtype(features)
    output_shape = (*leading, weights.shape[-2], basis.shape[-1])
    if _has_empty_tensor_product(features, basis, output_shape):
        return _empty_tensor_product_output(
            (features, basis, weights), output_shape, dtype=_output_dtype(features, autocast)
        )
    return _forward(features, basis, weights, list(leading), autocast)


def _output_dtype(features: Tensor, autocast: torch.dtype | None) -> torch.dtype:
    return features.dtype if autocast is None or features.dtype == torch.float64 else autocast


def _autocast_context(features: Tensor, autocast: torch.dtype | None):
    if features.is_cuda:
        return torch.autocast("cuda", enabled=False)
    if features.device.type == "cpu" and autocast is None and torch.is_autocast_enabled("cpu"):
        return torch.autocast("cpu", enabled=False)
    return _cpu_autocast_context(autocast)


@torch.library.custom_op("oops::_weighted_tensor_product_native_forward", mutates_args=())
def _forward(
    features: Tensor, basis: Tensor, weights: Tensor, leading: list[int], autocast: torch.dtype | None
) -> Tensor:
    output_shape = (*leading, weights.shape[-2], basis.shape[-1])
    if _has_empty_tensor_product(features, basis, output_shape):
        return torch.zeros(output_shape, dtype=_output_dtype(features, autocast), device=features.device)
    with _autocast_context(features, autocast):
        return _weighted_tensor_product_native(features, basis, weights).contiguous()


@_forward.register_fake
def _forward_fake(features, basis, weights, leading, autocast):
    return torch.empty(
        (*leading, weights.shape[-2], basis.shape[-1]), dtype=_output_dtype(features, autocast), device=features.device
    )


def _vjp(grad, operands, autocast, needs, *, create_graph=False):
    features, basis, _ = operands
    if _has_empty_tensor_product(features, basis, grad.shape):
        return _empty_tensor_product_adjoint(operands, needs, cotangent=grad if create_graph else None)
    with native_autograd(), _autocast_context(features, autocast):
        if create_graph:
            leaves = tuple(
                value.detach().requires_grad_() if need and not value.requires_grad else value
                for value, need in zip(operands, needs, strict=True)
            )
            values = independent_grad_views(leaves, needs)
        else:
            values = tuple(value.detach().requires_grad_(need) for value, need in zip(operands, needs, strict=True))
        active = tuple(value for value, need in zip(values, needs, strict=True) if need)
        output = _weighted_tensor_product_native(*values)
        gradients = iter(torch.autograd.grad(output, active, grad, create_graph=create_graph, materialize_grads=True))
    return tuple(next(gradients).contiguous() if need else None for need in needs)


@torch.library.custom_op(
    "oops::_weighted_tensor_product_native_vjp",
    mutates_args=(),
    schema="(Tensor grad, Tensor features, Tensor basis, Tensor weights, ScalarType? autocast, bool[] needs) "
    "-> (Tensor?, Tensor?, Tensor?)",
)
def _backward(grad, features, basis, weights, autocast, needs):
    return _vjp(grad, (features, basis, weights), autocast, needs)


@_backward.register_fake
def _backward_fake(grad, features, basis, weights, autocast, needs):
    live = _tensor_product_adjoint_live(features, basis, grad.shape)
    return tuple(
        _tensor_product_adjoint_fake(value, live) if need else None
        for value, need in zip((features, basis, weights), needs, strict=True)
    )


def _replay(inputs, first_needs, prepared_dtype, autocast_dtype):
    del prepared_dtype
    grad, features, basis, weights = inputs
    return _vjp(grad, (features, basis, weights), autocast_dtype, first_needs, create_graph=True)


_replay_adjoint = _make_symbolic_replay_adjoint("oops::_weighted_tensor_product_native_mixed_vjp", _replay)


def _setup_backward_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.autocast, ctx.first_needs = inputs[4:]
    ctx.set_materialize_grads(False)


def _backward_adjoint(ctx, *directions):
    inputs = ctx.saved_tensors
    needs = ctx.needs_input_grad[:4]
    gradients = _replay_adjoint(inputs, ctx.first_needs, directions, needs, autocast_dtype=ctx.autocast)
    return *gradients, None, None


_backward.register_autograd(_backward_adjoint, setup_context=_setup_backward_context)


def _setup_context(ctx, inputs, output):
    features, basis, weights, leading, autocast = inputs
    ctx.save_for_backward(features, basis, weights)
    ctx.autocast = autocast


def _autograd_backward(ctx, grad):
    operands, needs = ctx.saved_tensors, ctx.needs_input_grad[:3]
    features, basis, _ = operands
    if torch.is_grad_enabled() and (
        _has_empty_tensor_product(features, basis, grad.shape)
        or all(statically_known_true(size > 0) for size in (*features.shape[-2:], basis.shape[-2], *grad.shape))
    ):
        gradients = _vjp(grad, operands, ctx.autocast, needs, create_graph=True)
    else:
        # Resolve unknown empty extents before replay can materialize a native projection.
        gradients = _backward(grad, *operands, ctx.autocast, list(needs))
    return *gradients, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_weighted_tensor_product_native_forward", "_weighted_tensor_product_native_vjp"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
