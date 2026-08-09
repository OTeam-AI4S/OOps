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

from oops.normalization.layer_norm.triton import (
    resolve_layer_norm_backward_plan,
    triton_layer_norm_backward_into,
)
from oops.normalization.layer_norm.triton.backend import layer_norm_forward_into
from oops.runtime import (
    can_collapse_as_view,
    empty_contiguous,
    needs_grad,
    zeros_with_dependency,
)

from .layout import _resolve_average_layout
from .triton.dense_layout import _launch_copy_average_layout


def _can_view_keyed_average(transposed: Tensor, tokens_axis: int, storage_tokens: int) -> bool:
    return (
        storage_tokens == transposed.shape[tokens_axis]
        and can_collapse_as_view(transposed, 0, tokens_axis)
        and can_collapse_as_view(transposed, tokens_axis + 1, transposed.ndim)
    )


def _keyed_average_values(
    value: Tensor, pair_prefix: tuple[int, ...], storage_tokens: int
) -> tuple[Tensor, tuple[tuple[int, ...], tuple[int, ...]]]:
    permutation, shape, layout = _resolve_average_layout(tuple(value.shape), pair_prefix)
    transposed = value.permute(permutation)
    if _can_view_keyed_average(transposed, layout[1][-3], storage_tokens):
        return transposed.reshape(shape), layout
    packed = _launch_copy_average_layout(value, layout, storage_tokens, unpack=False)
    if packed is not None:
        return packed, layout
    if storage_tokens == shape[1]:
        return transposed.reshape(shape), layout
    keyed = torch.empty((shape[0], storage_tokens, shape[2]), device=value.device, dtype=value.dtype)
    keyed[:, : shape[1]].view(layout[0]).copy_(transposed)
    keyed[:, shape[1] :].zero_()
    return keyed, layout


def _view_average_values(value: Tensor, layout: tuple[tuple[int, ...], tuple[int, ...]]) -> Tensor:
    shape, permutation = layout
    tokens = shape[permutation[-3]]
    logical = value if value.shape[1] == tokens else value[:, :tokens]
    return logical.reshape(shape).permute(permutation)


def _restore_average_values(value: Tensor, layout: tuple[tuple[int, ...], tuple[int, ...]]) -> Tensor:
    restored = _view_average_values(value, layout)
    if restored.is_contiguous():
        return restored
    unpacked = _launch_copy_average_layout(value, layout, value.shape[1], unpack=True)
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
