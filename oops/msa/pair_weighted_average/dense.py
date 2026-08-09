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

from typing import cast

import torch
from torch import Tensor
from torch._prims_common import is_contiguous_or_false
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.pair.norm_projection.norm_projection import norm_projection
from oops.pair.norm_projection.triton import resolve_norm_projection_precision
from oops.runtime import (
    copy_cuda_operand,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    prepare_cuda_autocast_operands,
    require_strided,
)

from .execution import _empty_pair_weighted_average
from .precision import _prepare_msa_norm_operand, _prepare_pair_norm_affine, _resolve_pair_weighted_average_precisions
from .projected_dense import _pair_weighted_average_dense_projected_forward
from .triton.dense_generic import _run_dense_backward, _run_dense_forward

_DENSE_PAIR_WEIGHTED_AVERAGE_SCHEMA = (
    "(Tensor msa, Tensor msa_norm_weight, Tensor msa_norm_bias, Tensor pair_logits, Tensor? pair_mask, "
    "Tensor value_weight, Tensor gate_weight, Tensor output_weight, SymInt num_heads, float msa_norm_eps, "
    "str input_precision, int native_matmul_state, float mask_value, bool additive_mask, "
    "bool mask_in_projection_dtype) -> Tensor"
)


def _pair_weighted_average_dense(
    msa: Tensor,
    pair: Tensor,
    pair_mask: Tensor | None,
    weights: tuple[Tensor, ...],
    *,
    num_heads: int,
    msa_norm_eps: float,
    pair_norm_eps: float,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
    projection_dtype: torch.dtype,
) -> Tensor:
    if statically_known_true(weights[4].shape[0] == 0) or statically_known_true(msa.numel() == 0):
        return _empty_pair_weighted_average(msa, pair, weights, projection_dtype)
    msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias = weights[:4]
    pair_logits_weight = weights[6]
    tracing = is_compiling()
    if tracing:
        require_strided("norm_projection", pair, pair_norm_weight, pair_norm_bias, pair_logits_weight)
    pair_norm_weight, pair_norm_bias = _prepare_pair_norm_affine(pair_norm_weight, pair_norm_bias, tracing=tracing)
    msa_norm_weight, msa_norm_bias = (
        _prepare_msa_norm_operand(value, msa.dtype, tracing) for value in (msa_norm_weight, msa_norm_bias)
    )
    input_precision, native_matmul_state = _resolve_pair_weighted_average_precisions(projection_dtype)
    mask = None if pair_mask is None else pair_mask.detach()
    reads_pair = needs_grad(pair, pair_norm_weight, pair_logits_weight)
    transpose_pair = False
    if pair.layout == torch.strided and not is_contiguous_or_false(pair):
        swapped = pair.transpose(-3, -2)
        if is_contiguous_or_false(swapped):
            pair = swapped
            transpose_pair = True
            if (
                reads_pair
                and not tracing
                and (type(pair) is not Tensor or pair.untyped_storage().nbytes() != pair.numel() * pair.element_size())
            ):
                pair = copy_cuda_operand(pair, pair.dtype)
    if tracing:
        pair_norm_weight, pair_norm_bias = (
            value if is_contiguous_or_false(value) else copy_cuda_operand(value, value.dtype)
            for value in (pair_norm_weight, pair_norm_bias)
        )
        save_prepared_pair = reads_pair and (transpose_pair or not is_contiguous_or_false(pair))
        return _pair_weighted_average_dense_projected_forward(
            [msa, pair, msa_norm_weight, msa_norm_bias, pair_norm_weight, pair_norm_bias, *weights[4:]],
            mask,
            num_heads,
            msa_norm_eps,
            pair_norm_eps,
            resolve_norm_projection_precision(projection_dtype),
            input_precision,
            native_matmul_state,
            projection_dtype,
            save_prepared_pair,
            not is_contiguous_or_false(pair_logits_weight),
            transpose_pair,
            mask_value,
            additive_mask,
            mask_in_projection_dtype,
        )[0]

    value_weight, gate_weight, pair_logits_weight, output_weight = prepare_cuda_autocast_operands(msa, weights[4:])
    logits = cast(
        Tensor,
        norm_projection(
            pair,
            pair_norm_weight=pair_norm_weight,
            pair_norm_bias=pair_norm_bias,
            projection_weight=pair_logits_weight,
            pair_norm_eps=pair_norm_eps,
        ),
    )
    if transpose_pair:
        logits = logits.transpose(-3, -2)
    return _average_with_logits(
        msa,
        msa_norm_weight,
        msa_norm_bias,
        logits,
        mask,
        value_weight,
        gate_weight,
        output_weight,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )


def _average_with_logits(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    arguments = (
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )

    if plain_tensor_call(
        msa, msa_norm_weight, msa_norm_bias, pair_logits, pair_mask, value_weight, gate_weight, output_weight
    ):
        if needs_grad(msa, msa_norm_weight, msa_norm_bias, pair_logits, value_weight, gate_weight, output_weight):
            return _DensePairWeightedAverage.apply(*arguments)
        return _run_dense_forward(*arguments)
    return _pair_weighted_average_dense_forward(*arguments)


@torch.library.custom_op(
    "oops::_pair_weighted_average_dense_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_DENSE_PAIR_WEIGHTED_AVERAGE_SCHEMA,
)
def _pair_weighted_average_dense_forward(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    return _run_dense_forward(
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )


@torch.library.register_fake(_pair_weighted_average_dense_forward)
def _pair_weighted_average_dense_forward_fake(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> Tensor:
    del (
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        gate_weight,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    return torch.empty((*msa.shape[:-1], output_weight.shape[0]), device=msa.device, dtype=value_weight.dtype)


_DENSE_PAIR_WEIGHTED_AVERAGE_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor msa, Tensor msa_norm_weight, Tensor msa_norm_bias, "
    "Tensor pair_logits, Tensor? pair_mask, "
    "Tensor value_weight, Tensor gate_weight, Tensor output_weight, SymInt num_heads, float msa_norm_eps, "
    "int native_matmul_state, bool need_msa, bool need_msa_norm_weight, "
    "bool need_msa_norm_bias, bool need_pair_logits, "
    "bool need_value_weight, bool need_gate_weight, bool need_output_weight, float mask_value, bool additive_mask, "
    "bool mask_in_projection_dtype) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_pair_weighted_average_dense_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_DENSE_PAIR_WEIGHTED_AVERAGE_BACKWARD_SCHEMA,
)
def _pair_weighted_average_dense_backward(
    upstream: Tensor,
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_msa_norm_weight: bool,
    need_msa_norm_bias: bool,
    need_pair_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return _run_dense_backward(
        upstream,
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        num_heads,
        msa_norm_eps,
        native_matmul_state,
        need_msa,
        need_msa_norm_weight,
        need_msa_norm_bias,
        need_pair_logits,
        need_value_weight,
        need_gate_weight,
        need_output_weight,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )


@torch.library.register_fake(_pair_weighted_average_dense_backward)
def _pair_weighted_average_dense_backward_fake(
    upstream: Tensor,
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    native_matmul_state: int,
    need_msa: bool,
    need_msa_norm_weight: bool,
    need_msa_norm_bias: bool,
    need_pair_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del upstream, pair_mask, num_heads, msa_norm_eps, native_matmul_state
    del mask_value, additive_mask, mask_in_projection_dtype

    def allocate(tensor: Tensor, needed: bool) -> Tensor | None:
        return torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype) if needed else None

    return (
        allocate(msa, need_msa),
        allocate(msa_norm_weight, need_msa_norm_weight),
        allocate(msa_norm_bias, need_msa_norm_bias),
        allocate(pair_logits, need_pair_logits),
        allocate(value_weight, need_value_weight),
        allocate(gate_weight, need_gate_weight),
        allocate(output_weight, need_output_weight),
    )


def _pair_weighted_average_dense_setup_context(ctx, inputs, output: Tensor) -> None:
    del output
    (
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        heads,
        msa_norm_eps,
        _precision,
        state,
        ctx.mask_value,
        ctx.additive_mask,
        ctx.mask_in_projection_dtype,
    ) = inputs
    ctx.save_for_backward(
        msa, msa_norm_weight, msa_norm_bias, pair_logits, pair_mask, value_weight, gate_weight, output_weight
    )
    ctx.num_heads = heads
    ctx.msa_norm_eps = msa_norm_eps
    ctx.native_matmul_state = state
    ctx.gradient_demand = (*ctx.needs_input_grad[:4], *ctx.needs_input_grad[5:8])
    ctx.set_materialize_grads(False)


def _pair_weighted_average_dense_autograd_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * 15
    direct = getattr(ctx, "direct", False) and not torch.is_grad_enabled()
    arguments = (
        upstream,
        *ctx.saved_tensors,
        ctx.num_heads,
        ctx.msa_norm_eps,
        ctx.native_matmul_state,
        *ctx.gradient_demand,
        ctx.mask_value,
        ctx.additive_mask,
        ctx.mask_in_projection_dtype,
    )
    if direct:
        gradients = _run_dense_backward(*arguments)
    else:
        gradients = _pair_weighted_average_dense_backward(*arguments)
    return (*gradients[:4], None, *gradients[4:], *((None,) * 7))


torch.library.register_autograd(
    _pair_weighted_average_dense_forward,
    _pair_weighted_average_dense_autograd_backward,
    setup_context=_pair_weighted_average_dense_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_pair_weighted_average_dense_forward", "_pair_weighted_average_dense_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _DensePairWeightedAverage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _run_dense_forward(*inputs)
        _pair_weighted_average_dense_setup_context(ctx, inputs, output)
        ctx.direct = True
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _pair_weighted_average_dense_autograd_backward(ctx, upstream)
