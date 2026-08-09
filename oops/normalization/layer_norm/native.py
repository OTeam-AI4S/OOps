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

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import independent_grad_views, native_autograd, zeros_with_dependency


def native_layer_norm_bias_vjp(
    grad_output: Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    normalized_ndim: int,
) -> Tensor:
    if grad_output.numel() == 0:
        return zeros_with_dependency(grad_output, shape, compact=True).to(dtype)
    reduce_dims = tuple(range(grad_output.ndim - normalized_ndim))
    acc_dtype = torch.float64 if dtype is torch.float64 else torch.float32
    with native_autograd(), torch.autocast("cuda", enabled=False):
        reduced = grad_output.to(acc_dtype).sum(dim=reduce_dims) if reduce_dims else grad_output.to(acc_dtype)
        return reduced.to(dtype).reshape(shape).contiguous()


def native_layer_norm_vjp(
    grad_output: Tensor,
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    eps: float,
    normalized_ndim: int,
    needs: Sequence[bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    operands = (input, weight, bias)
    effective_needs = tuple(bool(need and value is not None) for value, need in zip(operands, needs, strict=True))
    if not any(effective_needs):
        return (None, None, None)
    if input.numel() == 0:
        dx, dw, db = (
            (
                zeros_with_dependency(grad_output, value.shape, compact=True).to(value.dtype)
                if need and value is not None
                else None
            )
            for value, need in zip(operands, effective_needs, strict=True)
        )
        return dx, dw, db
    with native_autograd(), torch.autocast("cuda", enabled=False):
        leaves = tuple(
            value.detach().requires_grad_() if need and value is not None and not value.requires_grad else value
            for value, need in zip(operands, effective_needs, strict=True)
        )
        views = independent_grad_views(leaves, effective_needs)
        active = tuple(value for value, need in zip(views, effective_needs, strict=True) if need and value is not None)
        x, w, b = views
        assert x is not None
        g = grad_output
        if normalized_ndim != 1:
            x = x.flatten(-normalized_ndim)
            g = g.flatten(-normalized_ndim)
        norm_shape = (x.shape[-1],)
        same_dtype = (w is None or w.dtype is x.dtype) and (b is None or b.dtype is x.dtype)
        if same_dtype and x.dtype in (torch.float32, torch.float64):
            y = F.layer_norm(x, norm_shape, w, b, eps)
        else:
            compute_dtype = torch.float64 if x.dtype is torch.float64 else torch.float32
            y = F.layer_norm(
                x.to(compute_dtype),
                norm_shape,
                None if w is None else w.to(compute_dtype),
                None if b is None else b.to(compute_dtype),
                eps,
            ).to(x.dtype)
        gradients = iter(torch.autograd.grad(y, active, g, create_graph=True, materialize_grads=True))
    dx, dw, db = (next(gradients).contiguous() if need else None for need in effective_needs)
    return dx, dw, db
