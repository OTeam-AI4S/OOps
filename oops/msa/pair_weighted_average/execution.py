# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.normalization.layer_norm.triton import (
    resolve_layer_norm_backward_plan,
    triton_layer_norm_backward_into,
)
from oops.normalization.layer_norm.triton.backend import layer_norm_forward_into
from oops.runtime import (
    empty_contiguous,
    needs_grad,
    zeros_with_dependency,
)

from .triton.dense_layout import _launch_copy_average_layout


def _view_average_values(
    value: Tensor, layout: tuple[tuple[int, ...], tuple[int, ...]], *, token_major: bool
) -> Tensor:
    shape, permutation = layout
    view = value.reshape(shape).permute(permutation)
    return view.transpose(-4, -3) if token_major else view


def _restore_average_values(
    value: Tensor, layout: tuple[tuple[int, ...], tuple[int, ...]], *, token_major: bool
) -> Tensor:
    restored = _view_average_values(value, layout, token_major=token_major)
    if restored.is_contiguous():
        return restored
    unpacked = _launch_copy_average_layout(value, layout, token_major=token_major)
    return restored.contiguous() if unpacked is None else unpacked


def _normalization_forward(
    msa: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    projection_dtype: torch.dtype,
    *,
    destination: Tensor | None = None,
) -> Tensor:
    msa = msa.resolve_neg() if msa.is_neg() else msa
    weight = (weight.resolve_neg() if weight.is_neg() else weight).contiguous()
    bias = (bias.resolve_neg() if bias.is_neg() else bias).contiguous()
    # FP32 normalization can round at the projection store. Half inputs preserve their first rounding.
    storage_dtype = projection_dtype if msa.dtype is torch.float32 else msa.dtype
    if (
        destination is None
        or destination.shape != msa.shape
        or destination.dtype != storage_dtype
        or not destination.is_contiguous()
    ):
        destination = torch.empty(msa.shape, device=msa.device, dtype=storage_dtype)
    layer_norm_forward_into(msa, weight, bias, destination, eps)
    return destination if storage_dtype == projection_dtype else destination.to(projection_dtype)


def _normalization_backward(
    upstream: Tensor,
    msa: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    destination: Tensor | None,
    need_weight: bool,
    need_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    msa = msa.resolve_neg() if msa.is_neg() else msa
    upstream = upstream.resolve_neg() if upstream.is_neg() else upstream
    weight = (weight.resolve_neg() if weight.is_neg() else weight).contiguous()
    plan = resolve_layer_norm_backward_plan(msa)
    if destination is not None and not destination.is_contiguous():
        destination = torch.empty(msa.shape, device=msa.device, dtype=msa.dtype)
    grad_weight, grad_bias = triton_layer_norm_backward_into(
        upstream, msa, weight, bias, None, None, eps, destination, need_weight, need_bias, plan=plan
    )
    return destination, grad_weight, grad_bias


def _accumulate_shared_gradient(total: Tensor | None, contribution: Tensor | None) -> Tensor | None:
    if contribution is None:
        return total
    if total is None:
        return contribution.float()
    total.add_(contribution)
    return total


def _finish_shared_gradient(total: Tensor | None, parameter: Tensor, needed: bool) -> Tensor | None:
    if total is None and needed:
        return torch.zeros(parameter.shape, device=parameter.device, dtype=torch.float32)
    return total


def _empty_pair_weighted_average(msa: Tensor, pair: Tensor, weights: tuple[Tensor, ...], dtype: torch.dtype) -> Tensor:
    if needs_grad(msa, pair, *weights):
        return _EmptyPairWeightedAverage.apply(dtype, msa, pair, *weights)
    return empty_contiguous(msa.shape, device=msa.device, dtype=dtype).zero_()


class _EmptyPairWeightedAverage(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(dtype, msa, *operands):
        return empty_contiguous(msa.shape, device=msa.device, dtype=dtype).zero_()

    @staticmethod
    def setup_context(ctx, inputs, output):
        del output
        ctx.gradient_metadata = tuple((operand.shape, operand.dtype) for operand in inputs[1:])

    @staticmethod
    def backward(ctx, upstream):
        # A large virtual operand can use a one-element backing for its zero VJP.
        zero = zeros_with_dependency(upstream)
        return (
            None,
            *(
                zero.to(dtype, copy=True).expand(shape) if needed else None
                for (shape, dtype), needed in zip(ctx.gradient_metadata, ctx.needs_input_grad[1:], strict=True)
            ),
        )
