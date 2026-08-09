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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import compact_shape, empty_contiguous, needs_grad, plain_tensor_call, restore_compact_view

from .triton.packed_generic import _run_packed_backward, _run_packed_forward
from .triton.projection import _prepare_projections, _restore_projections

_PACKED_FORWARD_SCHEMA = (
    "(Tensor msa, Tensor msa_norm_weight, Tensor msa_norm_bias, Tensor pair_logits, Tensor? pair_mask, "
    "Tensor value_weight, Tensor gate_weight, Tensor output_weight, Tensor msa_sizes_cpu, "
    "Tensor msa_outer_offsets, Tensor msa_packed_offsets, Tensor pair_row_offsets, Tensor pair_cell_offsets, "
    "SymInt num_heads, float msa_norm_eps, str input_precision, int native_matmul_state, str msa_order, "
    "SymInt groups, SymInt[]? output_shape, float mask_value, bool additive_mask, "
    "bool mask_in_projection_dtype) -> (Tensor, Tensor?)"
)


def _pair_weighted_average_packed(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    msa_order: str,
    groups: int,
    output_shape: list[int] | None,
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
        msa_sizes_cpu,
        msa_outer_offsets,
        msa_packed_offsets,
        pair_row_offsets,
        pair_cell_offsets,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        msa_order,
        groups,
        output_shape,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    if plain_tensor_call(*arguments[:13]) and needs_grad(
        msa, msa_norm_weight, msa_norm_bias, pair_logits, value_weight, gate_weight, output_weight
    ):
        return _PackedPairWeightedAverage.apply(*arguments)
    return _pair_weighted_average_packed_forward(*arguments)[0]


def _live(msa: Tensor, width: int) -> int:
    return torch.sym_min(1, msa.shape[0]) * torch.sym_min(1, width)


def _projection_shapes(msa: Tensor, width: int) -> tuple[tuple[int, int], ...]:
    channels = msa.shape[-1]
    return (width, channels), (width, channels), (channels, width)


def _restore_packed_output(output: Tensor, shape: list[int] | None) -> Tensor:
    return output if shape is None else output.reshape(shape)


def _flatten_packed_output_gradient(upstream: Tensor, msa: Tensor) -> Tensor:
    return upstream if upstream.ndim == 2 else upstream.reshape(msa.shape)


@torch.library.custom_op(
    "oops::_pair_weighted_average_packed_forward", mutates_args=(), device_types="cuda", schema=_PACKED_FORWARD_SCHEMA
)
def _pair_weighted_average_packed_forward(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    msa_order: str,
    groups: int,
    output_shape: list[int] | None,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor, Tensor | None]:
    weights = [value_weight, gate_weight, output_weight]
    copies = tuple(weight.dtype != pair_logits.dtype for weight in weights)
    bank = None
    if any(copies):
        if msa.shape[0] and value_weight.shape[0]:
            (value_weight, gate_weight, output_weight), bank = _prepare_projections(weights, pair_logits.dtype, copies)
        else:
            bank = pair_logits.new_empty(0)
    output = _run_packed_forward(
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        msa_sizes_cpu,
        msa_outer_offsets,
        msa_packed_offsets,
        pair_row_offsets,
        pair_cell_offsets,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        msa_order,
        groups,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    return _restore_packed_output(output, output_shape), bank


@torch.library.register_fake(_pair_weighted_average_packed_forward)
def _pair_weighted_average_packed_forward_fake(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    msa_order: str,
    groups: int,
    output_shape: list[int] | None,
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor, Tensor | None]:
    del msa_norm_weight, msa_norm_bias, pair_mask, msa_sizes_cpu, msa_outer_offsets, msa_packed_offsets
    del (
        pair_row_offsets,
        pair_cell_offsets,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        msa_order,
        groups,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    shape = (msa.shape[0], output_weight.shape[0]) if output_shape is None else tuple(output_shape)
    copies = [weight for weight in (value_weight, gate_weight, output_weight) if weight.dtype != pair_logits.dtype]
    bank = (
        pair_logits.new_empty(_live(msa, value_weight.shape[0]) * sum(weight.numel() for weight in copies))
        if copies
        else None
    )
    return empty_contiguous(shape, device=msa.device, dtype=pair_logits.dtype), bank


_PACKED_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor msa, Tensor msa_norm_weight, Tensor msa_norm_bias, "
    "Tensor pair_logits, Tensor? pair_mask, "
    "Tensor? value_weight, Tensor? gate_weight, Tensor? output_weight, Tensor msa_sizes_cpu, "
    "Tensor msa_outer_offsets, Tensor msa_packed_offsets, Tensor pair_row_offsets, Tensor pair_cell_offsets, "
    "SymInt num_heads, float msa_norm_eps, str input_precision, int native_matmul_state, bool need_msa, "
    "bool need_msa_norm_weight, bool need_msa_norm_bias, bool need_pair_logits, bool need_value_weight, "
    "bool need_gate_weight, bool need_output_weight, str msa_order, SymInt groups, Tensor? bank, "
    "SymInt width, ScalarType[] dtypes, float mask_value, bool additive_mask, bool mask_in_projection_dtype) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_pair_weighted_average_packed_backward", mutates_args=(), device_types="cuda", schema=_PACKED_BACKWARD_SCHEMA
)
def _pair_weighted_average_packed_backward(
    upstream: Tensor,
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor | None,
    gate_weight: Tensor | None,
    output_weight: Tensor | None,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    need_msa: bool,
    need_msa_norm_weight: bool,
    need_msa_norm_bias: bool,
    need_pair_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    msa_order: str,
    groups: int,
    bank: Tensor | None,
    width: int,
    dtypes: list[torch.dtype],
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    if not msa.shape[0] or not width:
        needs = (
            need_msa,
            need_msa_norm_weight,
            need_msa_norm_bias,
            need_pair_logits,
            need_value_weight,
            need_gate_weight,
            need_output_weight,
        )
        shapes = (
            msa.shape,
            msa_norm_weight.shape,
            msa_norm_bias.shape,
            pair_logits.shape,
            *_projection_shapes(msa, width),
        )
        zeros = tuple(
            torch.zeros((1,) * len(shape), device=msa.device, dtype=dtype) if need else None
            for shape, dtype, need in zip(shapes, dtypes, needs, strict=True)
        )
        return zeros[0], zeros[1], zeros[2], zeros[3], zeros[4], zeros[5], zeros[6]
    if bank is not None:
        value_weight, gate_weight, output_weight = _restore_projections(
            (value_weight, gate_weight, output_weight), bank, _projection_shapes(msa, width)
        )
    assert value_weight is not None and gate_weight is not None and output_weight is not None
    gradients = _run_packed_backward(
        _flatten_packed_output_gradient(upstream, msa),
        msa,
        msa_norm_weight,
        msa_norm_bias,
        pair_logits,
        pair_mask,
        value_weight,
        gate_weight,
        output_weight,
        msa_sizes_cpu,
        msa_outer_offsets,
        msa_packed_offsets,
        pair_row_offsets,
        pair_cell_offsets,
        num_heads,
        msa_norm_eps,
        input_precision,
        native_matmul_state,
        need_msa,
        need_msa_norm_weight,
        need_msa_norm_bias,
        need_pair_logits,
        need_value_weight,
        need_gate_weight,
        need_output_weight,
        msa_order,
        groups,
        mask_value,
        additive_mask,
        mask_in_projection_dtype,
    )
    if bank is None:
        return gradients
    restored = tuple(
        gradient.to(dtype) if gradient is not None else None
        for gradient, dtype in zip(gradients[4:], dtypes[4:], strict=True)
    )
    return *gradients[:4], restored[0], restored[1], restored[2]


@torch.library.register_fake(_pair_weighted_average_packed_backward)
def _pair_weighted_average_packed_backward_fake(
    upstream: Tensor,
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_logits: Tensor,
    pair_mask: Tensor | None,
    value_weight: Tensor | None,
    gate_weight: Tensor | None,
    output_weight: Tensor | None,
    msa_sizes_cpu: Tensor,
    msa_outer_offsets: Tensor,
    msa_packed_offsets: Tensor,
    pair_row_offsets: Tensor,
    pair_cell_offsets: Tensor,
    num_heads: int,
    msa_norm_eps: float,
    input_precision: str,
    native_matmul_state: int,
    need_msa: bool,
    need_msa_norm_weight: bool,
    need_msa_norm_bias: bool,
    need_pair_logits: bool,
    need_value_weight: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    msa_order: str,
    groups: int,
    bank: Tensor | None,
    width: int,
    dtypes: list[torch.dtype],
    mask_value: float,
    additive_mask: bool,
    mask_in_projection_dtype: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del (
        upstream,
        pair_mask,
        msa_sizes_cpu,
        msa_outer_offsets,
        msa_packed_offsets,
        pair_row_offsets,
        pair_cell_offsets,
    )
    del num_heads, msa_norm_eps, input_precision, native_matmul_state, msa_order, groups
    del bank, mask_value, additive_mask, mask_in_projection_dtype
    needs = (
        need_msa,
        need_msa_norm_weight,
        need_msa_norm_bias,
        need_pair_logits,
        need_value_weight,
        need_gate_weight,
        need_output_weight,
    )
    del value_weight, gate_weight, output_weight
    shapes = (msa.shape, msa_norm_weight.shape, msa_norm_bias.shape, pair_logits.shape) + _projection_shapes(msa, width)
    live = _live(msa, width)
    gradients = tuple(
        torch.empty(compact_shape(shape, live), device=msa.device, dtype=dtype) if need else None
        for shape, dtype, need in zip(shapes, dtypes, needs, strict=True)
    )
    return gradients[0], gradients[1], gradients[2], gradients[3], gradients[4], gradients[5], gradients[6]


def _setup_context(ctx, inputs, bank: Tensor | None) -> None:
    saved = inputs[:13]
    if bank is not None:
        ctx.mark_non_differentiable(bank)
        msa, msa_norm_weight, msa_norm_bias, pair_logits, pair_mask, *weights = saved[:8]
        ctx.width = weights[0].shape[0]
        ctx.dtypes = [value.dtype for value in (msa, msa_norm_weight, msa_norm_bias, pair_logits, *weights)]
        snapshots = tuple(weight if weight.dtype == pair_logits.dtype else None for weight in weights)
        saved = (*saved[:5], *snapshots, *saved[8:])
    ctx.save_for_backward(*saved, bank)
    ctx.num_heads, ctx.msa_norm_eps, ctx.input_precision, ctx.native_matmul_state, ctx.msa_order, ctx.groups = inputs[
        13:19
    ]
    ctx.mask_policy = inputs[-3:]
    ctx.gradient_demand = (*ctx.needs_input_grad[:4], *ctx.needs_input_grad[5:8])
    ctx.set_materialize_grads(False)


def _pair_weighted_average_packed_setup_context(ctx, inputs, output) -> None:
    _setup_context(ctx, inputs, output[1])


def _pair_weighted_average_packed_autograd_backward(ctx, upstream: Tensor | None, _grad_bank: Tensor | None = None):
    if upstream is None:
        return (None,) * len(ctx.needs_input_grad)
    *saved, bank = ctx.saved_tensors
    direct = getattr(ctx, "direct", False) and not torch.is_grad_enabled()
    if direct:
        upstream = _flatten_packed_output_gradient(upstream, saved[0])
    arguments = (
        upstream,
        *saved,
        ctx.num_heads,
        ctx.msa_norm_eps,
        ctx.input_precision,
        ctx.native_matmul_state,
        *ctx.gradient_demand,
        ctx.msa_order,
        ctx.groups,
    )
    gradients: tuple[Tensor | None, ...]
    if direct:
        gradients = _run_packed_backward(*arguments, *ctx.mask_policy)
    else:
        if bank is None:
            width = saved[5].shape[0]
            dtypes = [operand.dtype for operand in (*saved[:4], *saved[5:8])]
        else:
            width, dtypes = ctx.width, ctx.dtypes
        gradients = _pair_weighted_average_packed_backward(*arguments, bank, width, dtypes, *ctx.mask_policy)
        live = _live(saved[0], width)
        if not statically_known_true(live == 1):
            shapes = tuple(value.shape for value in saved[:4]) + _projection_shapes(saved[0], width)
            gradients = tuple(
                restore_compact_view(gradient, shape, live) if gradient is not None else None
                for gradient, shape in zip(gradients, shapes, strict=True)
            )
    return (*gradients[:4], None, *gradients[4:], *((None,) * 15))


torch.library.register_autograd(
    _pair_weighted_average_packed_forward,
    _pair_weighted_average_packed_autograd_backward,
    setup_context=_pair_weighted_average_packed_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_pair_weighted_average_packed_forward", "_pair_weighted_average_packed_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


class _PackedPairWeightedAverage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        *operands, output_shape, mask_value, additive_mask, mask_in_projection_dtype = inputs
        output = _restore_packed_output(
            _run_packed_forward(*operands, mask_value, additive_mask, mask_in_projection_dtype), output_shape
        )
        _setup_context(ctx, inputs, None)
        ctx.direct = True
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _pair_weighted_average_packed_autograd_backward(ctx, upstream)
