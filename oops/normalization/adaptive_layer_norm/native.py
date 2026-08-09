# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import independent_grad_views, native_autograd


def native_adaptive_layer_norm_vjp(
    grad: Tensor,
    operands: tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None],
    input_norm_eps: float,
    conditioning_norm_eps: float,
    needs: Sequence[bool],
    *,
    deferred_dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    effective_needs = tuple(bool(need and value is not None) for value, need in zip(operands, needs, strict=True))
    if not any(effective_needs):
        return (None, None, None, None, None)
    with native_autograd(), torch.autocast("cuda", enabled=False):
        leaves = tuple(
            value.detach().requires_grad_() if need and value is not None and not value.requires_grad else value
            for value, need in zip(operands, effective_needs, strict=True)
        )
        views = independent_grad_views(leaves, effective_needs)
        active = tuple(value for value, need in zip(views, effective_needs, strict=True) if need and value is not None)
        x, c, w, b, n = views
        assert x is not None and c is not None and w is not None and b is not None
        if deferred_dtype is not None:
            x = x.to(deferred_dtype)
            c = c.to(deferred_dtype)
            w = w.to(deferred_dtype)
            b = b.to(deferred_dtype)
            n = None if n is None else n.to(deferred_dtype)
        hidden_size = x.shape[-1]
        normalized = F.layer_norm(x, (hidden_size,), eps=input_norm_eps)
        normalized_conditioning = F.layer_norm(c, (c.shape[-1],), n, eps=conditioning_norm_eps)
        scale, shift = F.linear(normalized_conditioning, w).split((hidden_size, hidden_size), dim=-1)
        output = torch.sigmoid(scale + b) * normalized + shift
        gradients = iter(torch.autograd.grad(output, active, grad, create_graph=True, materialize_grads=True))
    dx, dc, dw, db, dn = (next(gradients).contiguous() if need else None for need in effective_needs)
    return dx, dc, dw, db, dn
