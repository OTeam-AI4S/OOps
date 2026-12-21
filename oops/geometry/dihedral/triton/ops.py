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

import warnings

import torch
import torch.autograd.forward_ad as forward_ad
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    native_autograd,
    plain_tensor_call,
    unsupported,
)

from ..native import _indexed_signed_dihedral_native, _indexed_signed_dihedral_with_gradient_native
from . import generic


def _check_backward_determinism(operator: str, coordinates: Tensor, index: Tensor, *, warn: bool) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        return
    active = (coordinates.numel() > 0) & (index.shape[1] > 0)
    if not statically_known_true(active):
        return
    message = f"{operator} CUDA gradients use nondeterministic floating-point atomics"
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise unsupported(operator, message)
    if warn:
        warnings.warn(message, UserWarning, stacklevel=3)


@torch.library.custom_op("oops::_indexed_signed_dihedral_forward", mutates_args=(), device_types="cuda")
def _indexed_signed_dihedral_forward(coordinates: Tensor, index: Tensor, eps: float) -> Tensor:
    return generic._run_forward(coordinates, index, eps)


@_indexed_signed_dihedral_forward.register_fake
def _indexed_signed_dihedral_forward_fake(coordinates: Tensor, index: Tensor, eps: float) -> Tensor:
    del eps
    return empty_contiguous(
        (*coordinates.shape[:-2], index.shape[1]), device=coordinates.device, dtype=coordinates.dtype
    )


@torch.library.custom_op("oops::_indexed_signed_dihedral_backward", mutates_args=(), device_types="cuda")
def _indexed_signed_dihedral_backward(coordinates: Tensor, index: Tensor, upstream: Tensor, eps: float) -> Tensor:
    _check_backward_determinism("indexed_signed_dihedral", coordinates, index, warn=True)
    return generic._run_backward(coordinates, index, upstream, eps)


@_indexed_signed_dihedral_backward.register_fake
def _indexed_signed_dihedral_backward_fake(coordinates: Tensor, index: Tensor, upstream: Tensor, eps: float) -> Tensor:
    del upstream, eps
    _check_backward_determinism("indexed_signed_dihedral", coordinates, index, warn=False)
    return empty_contiguous(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)


def _indexed_signed_dihedral_setup_context(ctx, inputs, output) -> None:
    del output
    coordinates, index, eps = inputs
    ctx.plain = False
    ctx.eps = eps
    ctx.set_materialize_grads(False)
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(coordinates, index)


def _indexed_signed_dihedral_autograd_backward(ctx, upstream: Tensor | None) -> tuple[Tensor | None, None, None]:
    if not ctx.needs_input_grad[0] or upstream is None:
        return None, None, None
    coordinates, index = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        _check_backward_determinism("indexed_signed_dihedral", coordinates, index, warn=True)
        with native_autograd():
            leaf = (
                coordinates.detach().requires_grad_()
                if not coordinates.requires_grad
                else coordinates.view_as(coordinates)
            )
            angle = _indexed_signed_dihedral_native(leaf, index, ctx.eps)
            if not angle.requires_grad:
                return torch.zeros_like(coordinates), None, None
            (grad_coordinates,) = torch.autograd.grad(
                angle,
                leaf,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return grad_coordinates, None, None
    if ctx.plain:
        _check_backward_determinism("indexed_signed_dihedral", coordinates, index, warn=True)
        grad_coordinates = generic._run_backward(coordinates, index, upstream, ctx.eps)
        return grad_coordinates, None, None
    grad_coordinates = _indexed_signed_dihedral_backward(coordinates, index, upstream, ctx.eps)
    return grad_coordinates, None, None


torch.library.register_autograd(
    _indexed_signed_dihedral_forward,
    _indexed_signed_dihedral_autograd_backward,
    setup_context=_indexed_signed_dihedral_setup_context,
)


@torch.library.custom_op(
    "oops::_indexed_signed_dihedral_with_gradient_forward",
    mutates_args=(),
    device_types="cuda",
)
def _indexed_signed_dihedral_with_gradient_forward(
    coordinates: Tensor, index: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    return generic._run_with_gradient_forward(coordinates, index, eps)


@_indexed_signed_dihedral_with_gradient_forward.register_fake
def _indexed_signed_dihedral_with_gradient_forward_fake(
    coordinates: Tensor, index: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    del eps
    leading = coordinates.shape[:-2]
    edges = index.shape[1]
    return (
        empty_contiguous((*leading, edges), device=coordinates.device, dtype=coordinates.dtype),
        empty_contiguous((*leading, 4, edges, 3), device=coordinates.device, dtype=coordinates.dtype),
    )


@torch.library.custom_op(
    "oops::_indexed_signed_dihedral_with_gradient_backward",
    mutates_args=(),
    device_types="cuda",
)
def _indexed_signed_dihedral_with_gradient_backward(
    coordinates: Tensor,
    index: Tensor,
    upstream_angle: Tensor | None,
    upstream_gradient: Tensor,
    eps: float,
) -> Tensor:
    _check_backward_determinism("indexed_signed_dihedral_with_gradient", coordinates, index, warn=True)
    return generic._run_with_gradient_backward(coordinates, index, upstream_angle, upstream_gradient, eps)


@_indexed_signed_dihedral_with_gradient_backward.register_fake
def _indexed_signed_dihedral_with_gradient_backward_fake(
    coordinates: Tensor,
    index: Tensor,
    upstream_angle: Tensor | None,
    upstream_gradient: Tensor,
    eps: float,
) -> Tensor:
    del upstream_angle, upstream_gradient, eps
    _check_backward_determinism("indexed_signed_dihedral_with_gradient", coordinates, index, warn=False)
    return empty_contiguous(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)


def _indexed_signed_dihedral_with_gradient_setup_context(ctx, inputs, output) -> None:
    del output
    coordinates, index, eps = inputs
    ctx.plain = False
    ctx.eps = eps
    ctx.set_materialize_grads(False)
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(coordinates, index)


def _indexed_signed_dihedral_with_gradient_autograd_backward(
    ctx,
    upstream_angle: Tensor | None,
    upstream_gradient: Tensor | None,
) -> tuple[Tensor | None, None, None]:
    if not ctx.needs_input_grad[0] or (upstream_angle is None and upstream_gradient is None):
        return None, None, None
    coordinates, index = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream_angle, upstream_gradient):
        _check_backward_determinism("indexed_signed_dihedral_with_gradient", coordinates, index, warn=True)
        with native_autograd():
            leaf = (
                coordinates.detach().requires_grad_()
                if not coordinates.requires_grad
                else coordinates.view_as(coordinates)
            )
            angle, gradient = _indexed_signed_dihedral_with_gradient_native(leaf, index, ctx.eps)
            pairs = [
                (out, up)
                for out, up in ((angle, upstream_angle), (gradient, upstream_gradient))
                if up is not None and out.requires_grad
            ]
            if not pairs:
                return torch.zeros_like(coordinates), None, None
            outputs, cotangents = zip(*pairs, strict=True)
            (grad_coordinates,) = torch.autograd.grad(
                outputs,
                leaf,
                cotangents,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return grad_coordinates, None, None
    if ctx.plain:
        _check_backward_determinism("indexed_signed_dihedral_with_gradient", coordinates, index, warn=True)
        grad_coordinates = generic._run_with_gradient_backward(
            coordinates, index, upstream_angle, upstream_gradient, ctx.eps
        )
        return grad_coordinates, None, None
    if upstream_gradient is None:
        assert upstream_angle is not None
        grad_coordinates = _indexed_signed_dihedral_backward(coordinates, index, upstream_angle, ctx.eps)
        return grad_coordinates, None, None
    grad_coordinates = _indexed_signed_dihedral_with_gradient_backward(
        coordinates, index, upstream_angle, upstream_gradient, ctx.eps
    )
    return grad_coordinates, None, None


torch.library.register_autograd(
    _indexed_signed_dihedral_with_gradient_forward,
    _indexed_signed_dihedral_with_gradient_autograd_backward,
    setup_context=_indexed_signed_dihedral_with_gradient_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_indexed_signed_dihedral_forward",
    "_indexed_signed_dihedral_backward",
    "_indexed_signed_dihedral_with_gradient_forward",
    "_indexed_signed_dihedral_with_gradient_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _IndexedSignedDihedral(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinates: Tensor, index: Tensor, eps: float) -> Tensor:
        angle = generic._run_forward(coordinates, index, eps)
        _indexed_signed_dihedral_setup_context(ctx, (coordinates, index, eps), angle)
        ctx.plain = True
        return angle

    backward = staticmethod(_indexed_signed_dihedral_autograd_backward)


class _IndexedSignedDihedralWithGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinates: Tensor, index: Tensor, eps: float) -> tuple[Tensor, Tensor]:
        outputs = generic._run_with_gradient_forward(coordinates, index, eps)
        _indexed_signed_dihedral_with_gradient_setup_context(ctx, (coordinates, index, eps), outputs)
        ctx.plain = True
        return outputs

    backward = staticmethod(_indexed_signed_dihedral_with_gradient_autograd_backward)


def triton_indexed_signed_dihedral(coordinates: Tensor, index: Tensor, eps: float) -> Tensor:
    if forward_ad._current_level < 0 and plain_tensor_call(coordinates, index):
        if coordinates.requires_grad and torch.is_grad_enabled():
            return _IndexedSignedDihedral.apply(coordinates, index, eps)
        return generic._run_forward(coordinates, index, eps)
    if forward_mode_active(coordinates) or (not is_compiling() and functorch_transforms_active()):
        return _indexed_signed_dihedral_native(coordinates, index, eps)
    return _indexed_signed_dihedral_forward(coordinates, index, eps)


def triton_indexed_signed_dihedral_with_gradient(
    coordinates: Tensor, index: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    if forward_ad._current_level < 0 and plain_tensor_call(coordinates, index):
        if coordinates.requires_grad and torch.is_grad_enabled():
            return _IndexedSignedDihedralWithGradient.apply(coordinates, index, eps)
        return generic._run_with_gradient_forward(coordinates, index, eps)
    if forward_mode_active(coordinates) or (not is_compiling() and functorch_transforms_active()):
        return _indexed_signed_dihedral_with_gradient_native(coordinates, index, eps)
    return _indexed_signed_dihedral_with_gradient_forward(coordinates, index, eps)
