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

from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_context,
    functorch_transforms_active,
    is_compiling,
    require_same_device,
    require_shape,
)
from oops.runtime.capture import copy_captured_metadata, copy_cpu_geometry_to_cuda

from .dense import _check_gate_projection_weights
from .native import (
    native_align_packed_rows,
    native_empty_gate_projection,
    native_gate_attention_values,
    use_native_empty_gate_projection,
)
from .packed import _unpack_gate_features, _wrap_nested_gate_output
from .triton import (
    can_use_triton_gate,
    triton_gate_attention_output,
    triton_permute_packed_rows,
    try_resolve_gate_cuda_dtype,
)


def _gate_attention_output_nested(
    attention: NestedTensor,
    single: NestedTensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
) -> NestedTensor:
    if gate_weight.dim() != 2 or output_weight.dim() != 2:
        raise ValueError("gate_weight and output_weight must be rank-2 matrices")
    parameters = gate_weight, output_weight, gate_bias, output_bias
    raw_operands = (attention.values(), single.values(), *parameters)
    proj_dtype = try_resolve_gate_cuda_dtype(*raw_operands) if can_use_triton_gate(*raw_operands) else None
    empty_projection = (
        proj_dtype is None
        and statically_known_true(output_weight.shape[0] == 0)
        and use_native_empty_gate_projection(*raw_operands)
    )
    attention_values, single_values, domain, channel_dim, repacked, flat_features = _canonicalize_nested_gate_attention(
        attention,
        single,
        gate_weight.shape[0],
        gate_weight.shape[1],
        prepare_values=not empty_projection,
        resolve_negative=is_compiling()
        and not statically_known_true((gate_weight.shape[0] == 0) | (output_weight.shape[0] == 0)),
    )
    num_heads, head_size = attention_values.shape[-2:]
    _check_gate_projection_weights(*parameters, num_heads, head_size, single_values.shape[-1])
    require_same_device("gate_attention_output", attention_values, single_values, *parameters)
    if proj_dtype is not None:
        output = triton_gate_attention_output(
            attention_values.transpose(-3, -2),
            single_values,
            gate_weight,
            output_weight,
            gate_bias,
            output_bias,
            proj_dtype=proj_dtype,
        )
    elif empty_projection:
        output = native_empty_gate_projection(attention.values(), single.values(), *parameters, (*domain, 0))
    else:
        if statically_known_true(gate_weight.shape[0] == 0):
            # The empty feature domain has no layout permutation to differentiate.
            attention_values = attention.values()
        output = native_gate_attention_values(attention_values, single_values, *parameters, flat_features=flat_features)
    return _wrap_nested_gate_output(
        single, output.reshape(*domain, output.shape[-1]).movedim(-1, channel_dim), repacked
    )


def _canonicalize_nested_gate_attention(
    attention: NestedTensor,
    single: NestedTensor,
    attention_width: int,
    single_width: int,
    *,
    prepare_values: bool,
    resolve_negative: bool,
) -> tuple[Tensor, Tensor, tuple[int, ...], int, bool, bool]:
    if attention.dim() < 4 or single.dim() != attention.dim() - 1:
        raise ValueError("gate_attention_output nested single and attention must share their prefix ranks")

    row_rank = single.dim() - 2
    attention_axes = (*range(row_rank - 1), row_rank)
    head_axis, channel_axis = row_rank - 1, row_rank + 1
    _check_nested_row_shapes(attention.element_sizes(), single.element_sizes())

    attention_values, attention_ragged, attention_order, _ = _unpack_gate_features(
        attention,
        (head_axis, channel_axis),
        attention_width,
        prepare_values=prepare_values,
        resolve_negative=resolve_negative,
    )
    target_order = tuple(axis for axis in single.packed_dim_order if axis != row_rank)
    ragged_order = tuple(attention_axes.index(axis) for axis in attention_ragged)
    static_order = tuple(axis for axis in target_order if axis not in ragged_order)
    source_order = (*ragged_order, *static_order)
    attention_tail = (*(attention_axes[axis] for axis in static_order), head_axis, channel_axis)
    attention_rank = len(ragged_order)
    attention_values = attention_values.permute(
        0, *(attention_order.index(axis) - attention_rank + 1 for axis in attention_tail)
    )
    if prepare_values and source_order != target_order:
        attention_values = _align_packed_rows(attention_values, single, source_order, target_order)
    attention_rows = prod(attention_values.shape[:-2])
    single_values, single_ragged, single_order, repacked = _unpack_gate_features(
        single,
        (row_rank,),
        single_width,
        prepare_values=prepare_values,
        resolve_negative=resolve_negative,
        total_rows=attention_rows,
    )
    flat_features = len(attention_ragged) != len(attention.ragged_dims) or len(single_ragged) != len(single.ragged_dims)
    if flat_features:
        attention_values = attention_values.reshape(*attention_values.shape[:-2], 1, attention_width)
    channel_dim = single_order.index(row_rank) - len(single_ragged) + 1
    single_values = single_values.movedim(channel_dim, -1)
    domain = single_values.shape[:-1]
    require_shape(attention_rows == prod(domain), "gate_attention_output packed row counts differ")
    aligned = attention_values.reshape(domain[0], prod(domain[1:]), *attention_values.shape[-2:])
    return (
        aligned,
        single_values.reshape(*aligned.shape[:2], single_values.shape[-1]),
        domain,
        channel_dim,
        repacked,
        flat_features,
    )


def _validate_row_shapes(attention_sizes: Tensor, single_sizes: Tensor) -> None:
    query_sizes = torch.cat((attention_sizes[:, :-3], attention_sizes[:, -2:-1]), dim=1)
    if not torch.equal(query_sizes, single_sizes[:, :-1]):
        raise ValueError("gate_attention_output nested single lengths must match attention query lengths and prefixes")


@torch.library.custom_op("oops::_validate_gate_row_shapes", mutates_args=(), device_types="cpu")
def _validate_gate_row_shapes(attention_sizes: Tensor, single_sizes: Tensor) -> Tensor:
    _validate_row_shapes(attention_sizes, single_sizes)
    return attention_sizes.new_ones((), dtype=torch.bool)


@_validate_gate_row_shapes.register_fake
def _validate_gate_row_shapes_fake(attention_sizes: Tensor, single_sizes: Tensor) -> Tensor:
    del single_sizes
    return attention_sizes.new_empty((), dtype=torch.bool)


def _check_nested_row_shapes(attention_sizes: Tensor, single_sizes: Tensor) -> None:
    if is_compiling():
        torch._check_tensor_all(_validate_gate_row_shapes(attention_sizes, single_sizes))
    elif is_in_torch_dispatch_mode() or functorch_transforms_active():
        _validate_gate_row_shapes(attention_sizes, single_sizes)
    else:
        _validate_row_shapes(attention_sizes, single_sizes)


def _row_sizes(single: NestedTensor, device: torch.device) -> Tensor:
    if device.type == "cuda":
        if is_compiling():
            return copy_cpu_geometry_to_cuda(single.element_sizes(dtype=torch.int64), device)
        if not is_in_torch_dispatch_mode() and not functorch_transforms_active():
            with cuda_device_context(device):
                if torch.cuda.is_current_stream_capturing():
                    return copy_captured_metadata(single.element_sizes(dtype=torch.int64), device)
    return single.element_sizes(device=device, dtype=torch.int64)


def _align_packed_rows(
    attention: Tensor, single: NestedTensor, source_order: tuple[int, ...], target_order: tuple[int, ...]
) -> Tensor:
    rows = attention.flatten(0, -3)
    sizes = _row_sizes(single, rows.device)[:, :-1]
    if (
        rows.is_cuda
        and rows.layout is torch.strided
        and rows.dtype in STANDARD_FLOAT_DTYPES
        and can_use_triton_gate(rows)
    ):
        return triton_permute_packed_rows(rows, sizes, source_order, target_order)
    return native_align_packed_rows(rows, sizes, source_order, target_order)
