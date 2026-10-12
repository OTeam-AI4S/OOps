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

import math

import torch
from torch import Tensor

from oops.runtime import (
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
    native_autograd,
    needs_grad,
    plain_tensor_call,
    unsupported,
)

from . import triton


def _smoothed_vector_norm_dense(vectors: Tensor, eps: float, keepdim: bool, *, axis: int = -1) -> Tensor:
    if not isinstance(vectors, Tensor):
        raise TypeError("smoothed_vector_norm vectors must be a Tensor or NestedTensor")
    if vectors.dim() == 0:
        raise ValueError("smoothed_vector_norm vectors must have at least one axis")
    _validate_vectors(vectors)
    output = _dense_norm(vectors, eps, axis=axis)
    return output.unsqueeze(axis) if keepdim else output


def _validate_vectors(vectors: Tensor) -> None:
    if (
        vectors.device.type not in ("cpu", "cuda")
        or vectors.layout != torch.strided
        or vectors.is_nested
        or vectors.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ):
        raise unsupported("smoothed_vector_norm", "requires strided CPU/CUDA floating-point vectors")


def _smoothed_vector_norm_native(vectors: Tensor, eps: float, axis: int = -1) -> Tensor:
    with torch.autocast(vectors.device.type, enabled=False):
        work = vectors.to(torch.float64 if vectors.dtype is torch.float64 else torch.float32)
        squared = work.square().sum(dim=axis, keepdim=True) + eps
        positive = squared > 0
        norm = torch.where(positive, squared.masked_fill(~positive, 1.0).sqrt(), 0.0)
        return norm.squeeze(axis).to(vectors.dtype)


def _dense_norm(vectors: Tensor, eps: float, *, axis: int = -1) -> Tensor:
    if axis == vectors.ndim - 1:
        axis = -1
    if forward_mode_active(vectors) or (not is_compiling() and functorch_transforms_active()):
        return _smoothed_vector_norm_native(vectors, eps, axis)
    if needs_grad(vectors):
        if plain_tensor_call(vectors):
            return _VectorNorm.apply(vectors, eps, axis)
        return _forward(vectors, eps, axis)
    if is_tracing(vectors):
        return _forward(vectors, eps, axis)
    return _run_forward(vectors, eps, axis)


def _run_forward(vectors: Tensor, eps: float, axis: int = -1) -> Tensor:
    if axis != -1:
        vectors = vectors.movedim(axis, -1)
    shape = vectors.shape[:-1]
    rows = math.prod(shape)
    width = vectors.shape[-1]
    if rows == 0:
        return empty_contiguous(shape, device=vectors.device, dtype=vectors.dtype)
    if width == 0:
        return torch.tensor(math.sqrt(eps), device=vectors.device, dtype=vectors.dtype).expand(shape).clone()
    if not vectors.is_cuda:
        if vectors.is_neg():
            vectors = torch._neg_view(vectors)
        work = vectors.to(torch.float64 if vectors.dtype is torch.float64 else torch.float32)
        return (work.square().sum(-1) + eps).sqrt().to(vectors.dtype).contiguous()
    return triton.dense_forward(vectors, eps, rows)


def _run_backward(vectors: Tensor, upstream: Tensor, eps: float, axis: int = -1) -> Tensor:
    if axis != -1:
        vectors = vectors.movedim(axis, -1)
    rows = math.prod(vectors.shape[:-1])
    width = vectors.shape[-1]
    if rows == 0 or width == 0:
        gradient = empty_contiguous(vectors.shape, device=vectors.device, dtype=vectors.dtype)
    elif vectors.is_cuda:
        gradient = triton.dense_backward(vectors, upstream, eps, rows)
    else:
        negate = vectors.is_neg() != upstream.is_neg()
        if vectors.is_neg():
            vectors = torch._neg_view(vectors)
        if upstream.is_neg():
            upstream = torch._neg_view(upstream)
        work = vectors.to(torch.float64 if vectors.dtype is torch.float64 else torch.float32)
        cotangent = upstream.to(work.dtype)
        if negate:
            cotangent = -cotangent
        norm = (work.square().sum(-1, keepdim=True) + eps).sqrt()
        scale = torch.where(norm > 0, cotangent.unsqueeze(-1) / norm, 0.0)
        gradient = (work * scale).to(vectors.dtype).contiguous()
    return gradient if axis == -1 else gradient.movedim(-1, axis)


@torch.library.custom_op("oops::_smoothed_vector_norm_dense_forward", mutates_args=())
def _forward(vectors: Tensor, eps: float, axis: int) -> Tensor:
    return _run_forward(vectors, eps, axis)


@_forward.register_fake
def _forward_fake(vectors: Tensor, eps: float, axis: int) -> Tensor:
    del eps
    if axis != -1:
        vectors = vectors.movedim(axis, -1)
    return empty_contiguous(vectors.shape[:-1], device=vectors.device, dtype=vectors.dtype)


def _setup_context(ctx, inputs, output):
    del output
    vectors, ctx.eps, ctx.axis = inputs
    ctx.save_for_backward(vectors)
    ctx.plain = False


def _autograd_backward(ctx, gradient):
    vectors = ctx.saved_tensors[0]
    if torch.is_grad_enabled() or forward_mode_active(gradient):
        with native_autograd():
            leaf = vectors.detach().requires_grad_() if not vectors.requires_grad else vectors.view_as(vectors)
            output = _smoothed_vector_norm_native(leaf, ctx.eps, ctx.axis)
            if not output.requires_grad:
                return torch.zeros_like(vectors), None, None
            (grad_vectors,) = torch.autograd.grad(
                output,
                leaf,
                gradient,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        return grad_vectors, None, None
    backward = _run_backward if ctx.plain else _backward
    return backward(vectors, gradient, ctx.eps, ctx.axis), None, None


torch.library.register_autograd(_forward, _autograd_backward, setup_context=_setup_context)


@torch.library.custom_op("oops::_smoothed_vector_norm_dense_backward", mutates_args=())
def _backward(vectors: Tensor, upstream: Tensor, eps: float, axis: int) -> Tensor:
    return _run_backward(vectors, upstream, eps, axis)


@_backward.register_fake
def _backward_fake(vectors: Tensor, upstream: Tensor, eps: float, axis: int) -> Tensor:
    del upstream, eps
    if axis != -1:
        vectors = vectors.movedim(axis, -1)
    gradient = empty_contiguous(vectors.shape, device=vectors.device, dtype=vectors.dtype)
    return gradient if axis == -1 else gradient.movedim(-1, axis)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smoothed_vector_norm_dense_forward", "_smoothed_vector_norm_dense_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _VectorNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, eps, axis):
        output = _run_forward(vectors, eps, axis)
        _setup_context(ctx, (vectors, eps, axis), output)
        ctx.plain = True
        return output

    backward = staticmethod(_autograd_backward)
