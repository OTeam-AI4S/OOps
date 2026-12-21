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
import torch.autograd.forward_ad as forward_ad
from torch import Tensor

from oops.runtime import (
    broadcast_shapes,
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    independent_grad_views,
    is_compiling,
    native_autograd,
    needs_grad,
    plain_tensor_call,
)

from ..native import _linear_flat_bottom_derivative_native, _linear_flat_bottom_energy_native
from .generic import (
    _check_linear_flat_bottom_backward_determinism,
    _run_linear_flat_bottom_backward,
    _run_linear_flat_bottom_forward,
)


@torch.library.custom_op("oops::_linear_flat_bottom_energy_forward", mutates_args=(), device_types="cuda")
def _linear_flat_bottom_energy_forward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    return _run_linear_flat_bottom_forward(value, slope, lower_bound, upper_bound, is_derivative=False)


@_linear_flat_bottom_energy_forward.register_fake
def _linear_flat_bottom_energy_forward_fake(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    output_shape = broadcast_shapes(value.shape, slope.shape, lower_bound.shape, upper_bound.shape, symbolic=True)
    return empty_contiguous(output_shape, device=value.device, dtype=value.dtype)


@torch.library.custom_op(
    "oops::_linear_flat_bottom_energy_backward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor value, Tensor slope, Tensor lower_bound, Tensor upper_bound, Tensor upstream, "
    "bool need_value, bool need_slope, bool need_lower_bound, bool need_upper_bound) -> "
    "(Tensor?, Tensor?, Tensor?, Tensor?)",
)
def _linear_flat_bottom_energy_backward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
    need_value: bool,
    need_slope: bool,
    need_lower_bound: bool,
    need_upper_bound: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return _run_linear_flat_bottom_backward(
        value,
        slope,
        lower_bound,
        upper_bound,
        upstream,
        need_value,
        need_slope,
        need_lower_bound,
        need_upper_bound,
        is_derivative=False,
    )


@_linear_flat_bottom_energy_backward.register_fake
def _linear_flat_bottom_energy_backward_fake(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
    need_value: bool,
    need_slope: bool,
    need_lower_bound: bool,
    need_upper_bound: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    _check_linear_flat_bottom_backward_determinism(
        "linear_flat_bottom_energy",
        tuple(upstream.shape),
        (value, slope, lower_bound, upper_bound),
        (need_value, need_slope, need_lower_bound, need_upper_bound),
        warn=False,
    )
    return (
        empty_contiguous(value.shape, device=value.device, dtype=value.dtype) if need_value else None,
        empty_contiguous(slope.shape, device=slope.device, dtype=slope.dtype) if need_slope else None,
        (
            empty_contiguous(lower_bound.shape, device=lower_bound.device, dtype=lower_bound.dtype)
            if need_lower_bound
            else None
        ),
        (
            empty_contiguous(upper_bound.shape, device=upper_bound.device, dtype=upper_bound.dtype)
            if need_upper_bound
            else None
        ),
    )


def _linear_flat_bottom_energy_setup_context(ctx, inputs, output):
    del output
    value, slope, lower_bound, upper_bound = inputs
    ctx.save_for_backward(value, slope, lower_bound, upper_bound)
    ctx.set_materialize_grads(False)
    ctx.eager = False


def _linear_flat_bottom_energy_autograd_backward(ctx, upstream):
    if upstream is None:
        return None, None, None, None
    operands = ctx.saved_tensors
    needs = tuple(ctx.needs_input_grad[:4])
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        with native_autograd():
            leaves = tuple(
                operand.detach().requires_grad_() if need and not operand.requires_grad else operand
                for operand, need in zip(operands, needs, strict=True)
            )
            views = independent_grad_views(leaves, needs)
            active = tuple(view for view, need in zip(views, needs, strict=True) if need and view is not None)
            if not active:
                return None, None, None, None
            output = _linear_flat_bottom_energy_native(*(view for view in views if view is not None))
            if not output.requires_grad:
                return tuple(
                    torch.zeros_like(operand) if need else None for operand, need in zip(operands, needs, strict=True)
                )
            computed = iter(
                torch.autograd.grad(
                    output,
                    active,
                    upstream,
                    create_graph=torch.is_grad_enabled(),
                    allow_unused=True,
                    materialize_grads=True,
                )
            )
        return tuple(next(computed) if need else None for need in needs)
    value, slope, lower_bound, upper_bound = operands
    need_value, need_slope, need_lower_bound, need_upper_bound = needs
    if ctx.eager:
        return _run_linear_flat_bottom_backward(
            value,
            slope,
            lower_bound,
            upper_bound,
            upstream,
            need_value,
            need_slope,
            need_lower_bound,
            need_upper_bound,
            is_derivative=False,
            allow_shared_storage=True,
        )
    return _linear_flat_bottom_energy_backward(
        value,
        slope,
        lower_bound,
        upper_bound,
        upstream,
        need_value,
        need_slope,
        need_lower_bound,
        need_upper_bound,
    )


torch.library.register_autograd(
    _linear_flat_bottom_energy_forward,
    _linear_flat_bottom_energy_autograd_backward,
    setup_context=_linear_flat_bottom_energy_setup_context,
)


class _EagerLinearFlatBottomEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, lower_bound, upper_bound):
        output = _run_linear_flat_bottom_forward(value, slope, lower_bound, upper_bound, is_derivative=False)
        ctx.save_for_backward(value, slope, lower_bound, upper_bound)
        ctx.set_materialize_grads(False)
        ctx.eager = True
        return output

    backward = staticmethod(_linear_flat_bottom_energy_autograd_backward)


@torch.library.custom_op("oops::_linear_flat_bottom_derivative_forward", mutates_args=(), device_types="cuda")
def _linear_flat_bottom_derivative_forward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    return _run_linear_flat_bottom_forward(value, slope, lower_bound, upper_bound, is_derivative=True)


@_linear_flat_bottom_derivative_forward.register_fake
def _linear_flat_bottom_derivative_forward_fake(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    output_shape = broadcast_shapes(value.shape, slope.shape, lower_bound.shape, upper_bound.shape, symbolic=True)
    return empty_contiguous(output_shape, device=value.device, dtype=value.dtype)


@torch.library.custom_op("oops::_linear_flat_bottom_derivative_backward", mutates_args=(), device_types="cuda")
def _linear_flat_bottom_derivative_backward(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
) -> Tensor:
    _, grad_slope, _, _ = _run_linear_flat_bottom_backward(
        value,
        slope,
        lower_bound,
        upper_bound,
        upstream,
        False,
        True,
        False,
        False,
        is_derivative=True,
    )
    assert grad_slope is not None
    return grad_slope


@_linear_flat_bottom_derivative_backward.register_fake
def _linear_flat_bottom_derivative_backward_fake(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
    upstream: Tensor,
) -> Tensor:
    _check_linear_flat_bottom_backward_determinism(
        "linear_flat_bottom_derivative",
        tuple(upstream.shape),
        (value, slope, lower_bound, upper_bound),
        (False, True, False, False),
        warn=False,
    )
    return empty_contiguous(slope.shape, device=slope.device, dtype=slope.dtype)


def _linear_flat_bottom_derivative_setup_context(ctx, inputs, output):
    del output
    value, slope, lower_bound, upper_bound = inputs
    ctx.save_for_backward(value, slope, lower_bound, upper_bound)
    ctx.set_materialize_grads(False)
    ctx.eager = False


def _linear_flat_bottom_derivative_autograd_backward(ctx, upstream):
    if upstream is None or not ctx.needs_input_grad[1]:
        return None, None, None, None
    value, slope, lower_bound, upper_bound = ctx.saved_tensors
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        with native_autograd():
            leaf = slope.detach().requires_grad_() if not slope.requires_grad else slope.view_as(slope)
            output = _linear_flat_bottom_derivative_native(
                value.detach(), leaf, lower_bound.detach(), upper_bound.detach()
            )
            if not output.requires_grad:
                return None, torch.zeros_like(slope), None, None
            (grad_slope,) = torch.autograd.grad(
                output,
                leaf,
                upstream,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return None, grad_slope, None, None
    if ctx.eager:
        _, grad_slope, _, _ = _run_linear_flat_bottom_backward(
            value,
            slope,
            lower_bound,
            upper_bound,
            upstream,
            False,
            True,
            False,
            False,
            is_derivative=True,
        )
    else:
        grad_slope = _linear_flat_bottom_derivative_backward(value, slope, lower_bound, upper_bound, upstream)
    return None, grad_slope, None, None


torch.library.register_autograd(
    _linear_flat_bottom_derivative_forward,
    _linear_flat_bottom_derivative_autograd_backward,
    setup_context=_linear_flat_bottom_derivative_setup_context,
)


class _EagerLinearFlatBottomDerivative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, slope, lower_bound, upper_bound):
        output = _run_linear_flat_bottom_forward(value, slope, lower_bound, upper_bound, is_derivative=True)
        ctx.save_for_backward(value, slope, lower_bound, upper_bound)
        ctx.set_materialize_grads(False)
        ctx.eager = True
        return output

    backward = staticmethod(_linear_flat_bottom_derivative_autograd_backward)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_linear_flat_bottom_energy_forward",
    "_linear_flat_bottom_energy_backward",
    "_linear_flat_bottom_derivative_forward",
    "_linear_flat_bottom_derivative_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def triton_linear_flat_bottom_energy(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    operands = (value, slope, lower_bound, upper_bound)
    if forward_ad._current_level < 0 and plain_tensor_call(*operands):
        if needs_grad(*operands):
            return _EagerLinearFlatBottomEnergy.apply(*operands)
        return _run_linear_flat_bottom_forward(*operands, is_derivative=False)
    if forward_mode_active(*operands) or (not is_compiling() and functorch_transforms_active()):
        return _linear_flat_bottom_energy_native(*operands)
    return _linear_flat_bottom_energy_forward(*operands)


def triton_linear_flat_bottom_derivative(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    if forward_mode_active(value, slope, lower_bound, upper_bound) or (
        not is_compiling() and functorch_transforms_active()
    ):
        return _linear_flat_bottom_derivative_native(value, slope, lower_bound, upper_bound)
    operands = (value.detach(), slope, lower_bound.detach(), upper_bound.detach())
    if forward_ad._current_level < 0 and plain_tensor_call(*operands):
        if needs_grad(slope):
            return _EagerLinearFlatBottomDerivative.apply(*operands)
        return _run_linear_flat_bottom_forward(*operands, is_derivative=True)
    return _linear_flat_bottom_derivative_forward(*operands)
