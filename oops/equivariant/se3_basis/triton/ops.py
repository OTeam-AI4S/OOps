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

from oops.runtime import (
    can_collapse_as_view,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    forward_mode_active,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from ..layout import _basis_outputs
from ..native import _se3_basis_vjp
from . import generic


def triton_se3_basis(
    relative_positions: Tensor,
    max_degree: int,
    *,
    use_pad_trick: bool,
    fully_fused: bool,
) -> dict[str, Tensor]:
    max_degree, use_pad_trick, fully_fused = int(max_degree), bool(use_pad_trick), bool(fully_fused)
    if needs_grad(relative_positions) or not plain_tensor_call(relative_positions):
        tensors = _se3_basis_forward(relative_positions, max_degree, use_pad_trick, fully_fused)
    else:
        tensors = generic._forward(relative_positions, max_degree, use_pad_trick, fully_fused)
    return {
        spec.key: tensor
        for spec, tensor in zip(_basis_outputs(max_degree, use_pad_trick, fully_fused), tensors, strict=True)
    }


@torch.library.custom_op("oops::_se3_basis_pack", mutates_args=(), device_types="cuda")
def _se3_basis_forward(
    relative_positions: Tensor, max_degree: int, use_pad_trick: bool, fully_fused: bool
) -> list[Tensor]:
    return generic._forward(relative_positions, max_degree, use_pad_trick, fully_fused)


@torch.library.register_fake(_se3_basis_forward)
def _se3_basis_forward_fake(
    relative_positions: Tensor, max_degree: int, use_pad_trick: bool, fully_fused: bool
) -> list[Tensor]:
    return generic._allocate_basis(relative_positions, max_degree, use_pad_trick, fully_fused)


@torch.library.custom_op("oops::_se3_basis_backward", mutates_args=(), device_types="cuda")
def _se3_basis_backward(
    grad_basis: list[Tensor | None],
    relative_positions: Tensor,
    max_degree: int,
    use_pad_trick: bool,
    fully_fused: bool,
) -> Tensor:
    if relative_positions.numel() == 0:
        return empty_contiguous(
            relative_positions.shape, device=relative_positions.device, dtype=relative_positions.dtype
        )
    edge_shape: tuple[int, ...] = ()
    if relative_positions.ndim != 2:
        edges = relative_positions.numel() // 3
        grad_basis = [
            (
                gradient.reshape(edges, *gradient.shape[-3:])
                if gradient is not None
                and gradient.ndim != 4
                and (gradient.is_contiguous() or can_collapse_as_view(gradient, 0, gradient.ndim - 3))
                else gradient
            )
            for gradient in grad_basis
        ]
        if any(gradient is not None and gradient.ndim > 4 for gradient in grad_basis):
            edge_shape = tuple(relative_positions.shape[:-1])
    with cuda_device_context(relative_positions.device):
        target = cuda_device_caps(relative_positions.device)
        plan = generic._prepare_se3_basis(relative_positions, max_degree, use_pad_trick, fully_fused, target=target)
        return generic._backward(grad_basis, relative_positions, plan, edge_shape)


@torch.library.register_fake(_se3_basis_backward)
def _se3_basis_backward_fake(
    grad_basis: list[Tensor | None],
    relative_positions: Tensor,
    max_degree: int,
    use_pad_trick: bool,
    fully_fused: bool,
) -> Tensor:
    del grad_basis, max_degree, use_pad_trick, fully_fused
    return empty_contiguous(relative_positions.shape, device=relative_positions.device, dtype=relative_positions.dtype)


def _se3_basis_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, int, bool, bool],
    output: list[Tensor],
) -> None:
    relative_positions, max_degree, use_pad_trick, fully_fused = inputs
    del output
    ctx.set_materialize_grads(False)
    ctx.max_degree = max_degree
    if max_degree == 0:
        ctx.shape, ctx.device, ctx.dtype = relative_positions.shape, relative_positions.device, relative_positions.dtype
        with torch.enable_grad():
            ctx.save_for_backward(zeros_with_dependency(relative_positions, (0,)))
        return
    ctx.save_for_backward(relative_positions)
    ctx.use_pad_trick = use_pad_trick
    ctx.fully_fused = fully_fused


def _se3_basis_forward_autograd_backward(ctx, grad_basis: list[Tensor | None]) -> tuple[Tensor, None, None, None]:
    higher_order = torch.is_grad_enabled() or forward_mode_active(*grad_basis)
    if ctx.max_degree == 0:
        if higher_order:
            (dependency,) = ctx.saved_tensors
            gradient = zeros_with_dependency(dependency)
            for grad in grad_basis:
                if grad is not None:
                    gradient = gradient + zeros_with_dependency(grad)
        else:
            gradient = torch.zeros((), device=ctx.device, dtype=ctx.dtype)
        return gradient.expand(ctx.shape), None, None, None
    (relative_positions,) = ctx.saved_tensors
    if higher_order:
        gradient = _se3_basis_vjp(relative_positions, grad_basis, ctx.max_degree, ctx.fully_fused)
        return gradient, None, None, None
    # The first pair uses only the constant degree-zero harmonic.
    cotangents = [None, *grad_basis[1:]]
    if all(gradient is None for gradient in cotangents):
        gradient = torch.zeros((), device=relative_positions.device, dtype=relative_positions.dtype)
        return gradient.expand(relative_positions.shape), None, None, None
    grad_relative_positions = _se3_basis_backward(
        cotangents,
        relative_positions,
        ctx.max_degree,
        ctx.use_pad_trick,
        ctx.fully_fused,
    )
    return grad_relative_positions, None, None, None


torch.library.register_autograd(
    _se3_basis_forward,
    _se3_basis_forward_autograd_backward,
    setup_context=_se3_basis_forward_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_se3_basis_pack", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_se3_basis_backward", torch.library.fallthrough_kernel)
