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
    empty_contiguous,
    forward_mode_active,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from ..native import spherical_harmonics_vjp
from .generic import _spherical_harmonics_backward_impl, _spherical_harmonics_forward_impl
from .schedule import SphericalHarmonicsPlan


def triton_spherical_harmonics(
    vectors: Tensor,
    lmax: int,
    *,
    normalize: bool,
    normalization: str,
    eps: float,
    plan: SphericalHarmonicsPlan | None = None,
) -> Tensor:
    if needs_grad(vectors) or not plain_tensor_call(vectors):
        return _spherical_harmonics_forward(vectors, int(lmax), bool(normalize), normalization, float(eps))
    return _spherical_harmonics_forward_impl(
        vectors,
        int(lmax),
        bool(normalize),
        normalization,
        float(eps),
        plan=plan,
    )


@torch.library.custom_op("oops::_project_spherical_harmonics", mutates_args=(), device_types="cuda")
def _spherical_harmonics_forward(vectors: Tensor, lmax: int, normalize: bool, normalization: str, eps: float) -> Tensor:
    return _spherical_harmonics_forward_impl(vectors, lmax, normalize, normalization, eps)


@torch.library.register_fake(_spherical_harmonics_forward)
def _spherical_harmonics_forward_fake(
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
) -> Tensor:
    del normalize, normalization, eps
    return empty_contiguous(
        (*vectors.shape[:-1], (lmax + 1) * (lmax + 1)),
        device=vectors.device,
        dtype=vectors.dtype,
    )


@torch.library.custom_op("oops::_spherical_harmonics_backward", mutates_args=(), device_types="cuda")
def _spherical_harmonics_backward(
    upstream: Tensor,
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
) -> Tensor:
    return _spherical_harmonics_backward_impl(
        upstream,
        vectors,
        lmax,
        normalize,
        normalization,
        eps,
    )


@torch.library.register_fake(_spherical_harmonics_backward)
def _spherical_harmonics_backward_fake(
    upstream: Tensor,
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
) -> Tensor:
    del upstream, lmax, normalize, normalization, eps
    return empty_contiguous(vectors.shape, device=vectors.device, dtype=vectors.dtype)


def _spherical_harmonics_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, int, bool, str, float],
    output: Tensor,
) -> None:
    vectors, lmax, normalize, normalization, eps = inputs
    del output
    ctx.lmax = lmax
    if lmax == 0:
        ctx.shape, ctx.device, ctx.dtype = vectors.shape, vectors.device, vectors.dtype
        with torch.enable_grad():
            ctx.save_for_backward(zeros_with_dependency(vectors, (0,)))
        return
    ctx.save_for_backward(vectors)
    ctx.normalize = normalize
    ctx.normalization = normalization
    ctx.eps = eps


def _spherical_harmonics_forward_autograd_backward(ctx, upstream: Tensor) -> tuple[Tensor, None, None, None, None]:
    higher_order = torch.is_grad_enabled() or forward_mode_active(upstream)
    if ctx.lmax == 0:
        if higher_order:
            (dependency,) = ctx.saved_tensors
            gradient = zeros_with_dependency(dependency) + zeros_with_dependency(upstream)
        else:
            gradient = torch.zeros((), device=ctx.device, dtype=ctx.dtype)
        return gradient.expand(ctx.shape), None, None, None, None
    (vectors,) = ctx.saved_tensors
    if higher_order:
        grad_vectors = spherical_harmonics_vjp(vectors, upstream, ctx.lmax, ctx.normalize, ctx.normalization, ctx.eps)
    else:
        grad_vectors = _spherical_harmonics_backward(
            upstream, vectors, ctx.lmax, ctx.normalize, ctx.normalization, ctx.eps
        )
    return grad_vectors, None, None, None, None


torch.library.register_autograd(
    _spherical_harmonics_forward,
    _spherical_harmonics_forward_autograd_backward,
    setup_context=_spherical_harmonics_forward_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_project_spherical_harmonics", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_spherical_harmonics_backward", torch.library.fallthrough_kernel)
