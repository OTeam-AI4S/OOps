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

from ..native import _indexed_distance_native, _indexed_distance_with_gradient_native
from . import indexed_distance_generic as generic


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


@torch.library.custom_op("oops::_indexed_distance_forward", mutates_args=(), device_types="cuda")
def _indexed_distance_forward(coordinates: Tensor, index: Tensor, minimum: float) -> Tensor:
    return generic._run_forward(coordinates, index, minimum)


@_indexed_distance_forward.register_fake
def _indexed_distance_forward_fake(coordinates: Tensor, index: Tensor, minimum: float) -> Tensor:
    del minimum
    return empty_contiguous(
        (*coordinates.shape[:-2], index.shape[1]), device=coordinates.device, dtype=coordinates.dtype
    )


@torch.library.custom_op("oops::_indexed_distance_backward", mutates_args=(), device_types="cuda")
def _indexed_distance_backward(coordinates: Tensor, index: Tensor, upstream: Tensor, minimum: float) -> Tensor:
    _check_backward_determinism("indexed_distance", coordinates, index, warn=True)
    return generic._run_backward(coordinates, index, upstream, minimum)


@_indexed_distance_backward.register_fake
def _indexed_distance_backward_fake(coordinates: Tensor, index: Tensor, upstream: Tensor, minimum: float) -> Tensor:
    del upstream, minimum
    _check_backward_determinism("indexed_distance", coordinates, index, warn=False)
    return empty_contiguous(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)


def _indexed_distance_setup_context(ctx, inputs, output) -> None:
    del output
    coordinates, index, minimum = inputs
    ctx.plain = False
    ctx.minimum = minimum
    ctx.set_materialize_grads(False)
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(coordinates, index)


def _indexed_distance_autograd_backward(ctx, upstream: Tensor | None) -> tuple[Tensor | None, None, None]:
    if not ctx.needs_input_grad[0] or upstream is None:
        return None, None, None
    coordinates, index = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        _check_backward_determinism("indexed_distance", coordinates, index, warn=True)
        with native_autograd():
            leaf = (
                coordinates.detach().requires_grad_()
                if not coordinates.requires_grad
                else coordinates.view_as(coordinates)
            )
            distance = _indexed_distance_native(leaf, index, ctx.minimum)
            if not distance.requires_grad:
                return torch.zeros_like(coordinates), None, None
            (grad_coordinates,) = torch.autograd.grad(
                distance,
                leaf,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return grad_coordinates, None, None
    if ctx.plain:
        _check_backward_determinism("indexed_distance", coordinates, index, warn=True)
        grad_coordinates = generic._run_backward(coordinates, index, upstream, ctx.minimum)
        return grad_coordinates, None, None
    grad_coordinates = _indexed_distance_backward(coordinates, index, upstream, ctx.minimum)
    return grad_coordinates, None, None


torch.library.register_autograd(
    _indexed_distance_forward,
    _indexed_distance_autograd_backward,
    setup_context=_indexed_distance_setup_context,
)


@torch.library.custom_op("oops::_indexed_distance_with_gradient_forward", mutates_args=(), device_types="cuda")
def _indexed_distance_with_gradient_forward(
    coordinates: Tensor, index: Tensor, minimum: float
) -> tuple[Tensor, Tensor]:
    return generic._run_with_gradient_forward(coordinates, index, minimum)


@_indexed_distance_with_gradient_forward.register_fake
def _indexed_distance_with_gradient_forward_fake(
    coordinates: Tensor, index: Tensor, minimum: float
) -> tuple[Tensor, Tensor]:
    del minimum
    leading = coordinates.shape[:-2]
    edges = index.shape[1]
    return (
        empty_contiguous((*leading, edges), device=coordinates.device, dtype=coordinates.dtype),
        empty_contiguous((*leading, 2, edges, 3), device=coordinates.device, dtype=coordinates.dtype),
    )


@torch.library.custom_op("oops::_indexed_distance_with_gradient_backward", mutates_args=(), device_types="cuda")
def _indexed_distance_with_gradient_backward(
    coordinates: Tensor,
    index: Tensor,
    upstream_distance: Tensor | None,
    upstream_gradient: Tensor,
    minimum: float,
) -> Tensor:
    _check_backward_determinism("indexed_distance_with_gradient", coordinates, index, warn=True)
    return generic._run_with_gradient_backward(coordinates, index, upstream_distance, upstream_gradient, minimum)


@_indexed_distance_with_gradient_backward.register_fake
def _indexed_distance_with_gradient_backward_fake(
    coordinates: Tensor,
    index: Tensor,
    upstream_distance: Tensor | None,
    upstream_gradient: Tensor,
    minimum: float,
) -> Tensor:
    del upstream_distance, upstream_gradient, minimum
    _check_backward_determinism("indexed_distance_with_gradient", coordinates, index, warn=False)
    return empty_contiguous(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)


def _indexed_distance_with_gradient_setup_context(ctx, inputs, output) -> None:
    del output
    coordinates, index, minimum = inputs
    ctx.plain = False
    ctx.minimum = minimum
    ctx.set_materialize_grads(False)
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(coordinates, index)


def _indexed_distance_with_gradient_autograd_backward(
    ctx,
    upstream_distance: Tensor | None,
    upstream_gradient: Tensor | None,
) -> tuple[Tensor | None, None, None]:
    if not ctx.needs_input_grad[0] or (upstream_distance is None and upstream_gradient is None):
        return None, None, None
    coordinates, index = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream_distance, upstream_gradient):
        _check_backward_determinism("indexed_distance_with_gradient", coordinates, index, warn=True)
        with native_autograd():
            leaf = (
                coordinates.detach().requires_grad_()
                if not coordinates.requires_grad
                else coordinates.view_as(coordinates)
            )
            distance, gradient = _indexed_distance_with_gradient_native(leaf, index, ctx.minimum)
            pairs = [
                (out, up)
                for out, up in ((distance, upstream_distance), (gradient, upstream_gradient))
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
        _check_backward_determinism("indexed_distance_with_gradient", coordinates, index, warn=True)
        grad_coordinates = generic._run_with_gradient_backward(
            coordinates, index, upstream_distance, upstream_gradient, ctx.minimum
        )
        return grad_coordinates, None, None
    if upstream_gradient is None:
        assert upstream_distance is not None
        grad_coordinates = _indexed_distance_backward(coordinates, index, upstream_distance, ctx.minimum)
        return grad_coordinates, None, None
    grad_coordinates = _indexed_distance_with_gradient_backward(
        coordinates, index, upstream_distance, upstream_gradient, ctx.minimum
    )
    return grad_coordinates, None, None


torch.library.register_autograd(
    _indexed_distance_with_gradient_forward,
    _indexed_distance_with_gradient_autograd_backward,
    setup_context=_indexed_distance_with_gradient_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_indexed_distance_forward",
    "_indexed_distance_backward",
    "_indexed_distance_with_gradient_forward",
    "_indexed_distance_with_gradient_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _IndexedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinates: Tensor, index: Tensor, minimum: float) -> Tensor:
        distance = generic._run_forward(coordinates, index, minimum)
        _indexed_distance_setup_context(ctx, (coordinates, index, minimum), distance)
        ctx.plain = True
        return distance

    backward = staticmethod(_indexed_distance_autograd_backward)


class _IndexedDistanceWithGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coordinates: Tensor, index: Tensor, minimum: float) -> tuple[Tensor, Tensor]:
        outputs = generic._run_with_gradient_forward(coordinates, index, minimum)
        _indexed_distance_with_gradient_setup_context(ctx, (coordinates, index, minimum), outputs)
        ctx.plain = True
        return outputs

    backward = staticmethod(_indexed_distance_with_gradient_autograd_backward)


def triton_indexed_distance(coordinates: Tensor, index: Tensor, minimum: float) -> Tensor:
    if forward_ad._current_level < 0 and plain_tensor_call(coordinates, index):
        if coordinates.requires_grad and torch.is_grad_enabled():
            return _IndexedDistance.apply(coordinates, index, minimum)
        return generic._run_forward(coordinates, index, minimum)
    if forward_mode_active(coordinates) or (not is_compiling() and functorch_transforms_active()):
        return _indexed_distance_native(coordinates, index, minimum)
    return _indexed_distance_forward(coordinates, index, minimum)


def triton_indexed_distance_with_gradient(coordinates: Tensor, index: Tensor, minimum: float) -> tuple[Tensor, Tensor]:
    if forward_ad._current_level < 0 and plain_tensor_call(coordinates, index):
        if coordinates.requires_grad and torch.is_grad_enabled():
            return _IndexedDistanceWithGradient.apply(coordinates, index, minimum)
        return generic._run_with_gradient_forward(coordinates, index, minimum)
    if forward_mode_active(coordinates) or (not is_compiling() and functorch_transforms_active()):
        return _indexed_distance_with_gradient_native(coordinates, index, minimum)
    return _indexed_distance_with_gradient_forward(coordinates, index, minimum)
