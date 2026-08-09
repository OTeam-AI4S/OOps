# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import (
    can_collapse_as_view,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    forward_mode_active,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from ...spherical_harmonics.triton.backend import differentiable_harmonics_vjp
from ..layout import _basis_outputs
from ..native import _pack_harmonics_native, _se3_basis_vjp
from . import generic, packing
from .schedule import SE3BasisPlan


def triton_se3_basis(
    relative_positions: Tensor,
    max_degree: int,
    *,
    use_pad_trick: bool,
    fully_fused: bool,
) -> dict[str, Tensor]:
    max_degree, use_pad_trick, fully_fused = int(max_degree), bool(use_pad_trick), bool(fully_fused)
    if not plain_tensor_call(relative_positions):
        tensors = _se3_basis_forward(relative_positions, max_degree, use_pad_trick, fully_fused)
    elif needs_grad(relative_positions):
        tensors = _EagerSE3Basis.apply(relative_positions, max_degree, use_pad_trick, fully_fused)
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


def _flatten_cotangents(
    grad_basis: list[Tensor | None], relative_positions: Tensor
) -> tuple[list[Tensor | None], tuple[int, ...]]:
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
    return grad_basis, edge_shape


class _HarmonicCotangents(torch.autograd.Function):
    # The layout map is linear. Its adjoint's VJP is the original pack, with
    # no need to save basis tensors or build an autograd graph for every slice.
    @staticmethod
    def forward(ctx, positions: Tensor, plan: SE3BasisPlan, *gradients: Tensor | None) -> Tensor:
        ctx.plan = plan
        problem = plan.problem
        flattened, shape = _flatten_cotangents(list(gradients), positions)
        result = packing._harmonic_cotangents(
            flattened, positions, problem.max_degree, problem.fully_fused, shape, plan.config
        )
        return result.view(*positions.shape[:-1], result.shape[-1])

    @staticmethod
    def backward(ctx, direction: Tensor):
        plan = ctx.plan
        problem = plan.problem
        requested = ctx.needs_input_grad[2:]
        if (
            torch.is_grad_enabled()
            or not plain_tensor_call(direction)
            or forward_mode_active(direction)
            or torch._C._functorch.is_legacy_batchedtensor(direction)
        ):
            bands = [2 * degree + 1 for degree in range(2 * problem.max_degree + 1)]
            values = _pack_harmonics_native(
                list(direction.split(bands, dim=-1)),
                problem.max_degree,
                problem.dtype,
                problem.use_pad_trick,
                problem.fully_fused,
            )
            outputs = zip(values.values(), requested, strict=True)
            return None, None, *(value if need else None for value, need in outputs)

        selected = tuple(i for i, need in enumerate(requested) if need)
        with cuda_device_context(direction.device):
            packed = [
                torch.empty(
                    (*direction.shape[:-1], *plan.outputs[i].shape), device=direction.device, dtype=problem.dtype
                )
                for i in selected
            ]
            harmonics = direction.resolve_neg().contiguous().view(problem.edges, direction.shape[-1])
            packing._launch_pack_basis(harmonics, packed, plan, selected)
        result = iter(packed)
        return None, None, *(next(result) if need else None for need in requested)


def _se3_basis_backward_impl(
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
    grad_basis, edge_shape = _flatten_cotangents(grad_basis, relative_positions)
    with cuda_device_context(relative_positions.device):
        target = cuda_device_caps(relative_positions.device)
        plan = generic._prepare_se3_basis(relative_positions, max_degree, use_pad_trick, fully_fused, target=target)
        return generic._backward(grad_basis, relative_positions, plan, edge_shape)


_se3_basis_backward = torch.library.custom_op(
    "oops::_se3_basis_backward", _se3_basis_backward_impl, mutates_args=(), device_types="cuda"
)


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
    # The legacy vmap used by is_grads_batched cannot dispatch a list of cotangents.
    batched = not is_compiling() and any(
        grad is not None and torch._C._functorch.is_legacy_batchedtensor(grad) for grad in grad_basis
    )
    if (
        higher_order
        and not batched
        and plain_tensor_call(relative_positions, *grad_basis)
        and not forward_mode_active(*grad_basis)
        and relative_positions.numel()
    ):
        with cuda_device_context(relative_positions.device):
            plan = generic._prepare_se3_basis(
                relative_positions,
                ctx.max_degree,
                ctx.use_pad_trick,
                ctx.fully_fused,
                target=cuda_device_caps(relative_positions.device),
            )
            harmonics = _HarmonicCotangents.apply(relative_positions.detach(), plan, *grad_basis)
        gradient = differentiable_harmonics_vjp(relative_positions, harmonics, 2 * ctx.max_degree)
        return gradient, None, None, None
    if higher_order or batched:
        gradient = _se3_basis_vjp(relative_positions, grad_basis, ctx.max_degree, ctx.fully_fused)
        return gradient, None, None, None
    # The first pair uses only the constant degree-zero harmonic.
    cotangents = [None, *grad_basis[1:]]
    if all(gradient is None for gradient in cotangents):
        gradient = torch.zeros((), device=relative_positions.device, dtype=relative_positions.dtype)
        return gradient.expand(relative_positions.shape), None, None, None
    backward = _se3_basis_backward_impl if plain_tensor_call(relative_positions, *cotangents) else _se3_basis_backward
    grad_relative_positions = backward(
        cotangents,
        relative_positions,
        ctx.max_degree,
        ctx.use_pad_trick,
        ctx.fully_fused,
    )
    return grad_relative_positions, None, None, None


class _EagerSE3Basis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, relative_positions, max_degree, use_pad_trick, fully_fused):
        args = relative_positions, max_degree, use_pad_trick, fully_fused
        output = generic._forward(*args)
        _se3_basis_forward_setup_context(ctx, args, output)
        return tuple(output)

    @staticmethod
    def backward(ctx, *gradients):
        return _se3_basis_forward_autograd_backward(ctx, list(gradients))


torch.library.register_autograd(
    _se3_basis_forward,
    _se3_basis_forward_autograd_backward,
    setup_context=_se3_basis_forward_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_se3_basis_pack", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_se3_basis_backward", torch.library.fallthrough_kernel)
