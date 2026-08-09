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
from torch.fx.experimental.symbolic_shapes import guard_or_false, statically_known_true

from oops.runtime import (
    is_compiling,
    is_external_fake,
    needs_grad,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
    zeros_with_dependency,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.nested import rectangular_values
from oops.runtime.operands import packed_static_axis
from oops.runtime.validation import validate_cpu_packed_offsets

from . import native
from ._mapping import _active_atoms, _restore_atom_axis
from .triton import (
    INDEXED_FLOAT_DTYPES,
    triton_atom_to_token_reduce_nested,
    triton_token_to_atom_broadcast_nested,
)

_NESTED_TOKEN_ATOM_OFFSETS_SCHEMA = (
    "(str operator, Tensor token_offsets, Tensor atom_offsets, SymInt token_total, SymInt atom_total) -> Tensor"
)

_NESTED_ATOM_TO_TOKEN_REDUCTION_OFFSETS_SCHEMA = (
    "(Tensor token_offsets, Tensor atom_offsets, Tensor mapping_offsets, Tensor? mask_offsets, "
    "SymInt token_total, SymInt atom_total, SymInt mapping_total, SymInt mask_total) -> Tensor"
)


def _token_to_atom_broadcast_nested(token: NestedTensor, atom_to_token: NestedTensor) -> NestedTensor:
    # Batch alignment must remain checked even when no atom values are read.
    require_shape(
        token.packed_offsets().shape[0] == atom_to_token.packed_offsets().shape[0],
        "token_to_atom_broadcast token and atom_to_token NestedTensor batches must match",
    )
    operator = "token_to_atom_broadcast"
    if token.dim() not in (3, 4):
        raise ValueError("token_to_atom_broadcast nested token elements must have shape (N_i, C) or (S, N_i, C)")
    if atom_to_token.dim() != 2 or atom_to_token.dtype is not torch.long:
        raise ValueError("token_to_atom_broadcast nested atom_to_token requires (A_i,) long elements")

    token_axis = token.dim() - 3
    token_view, total_tokens, tok_rect_points = _point_view(token, token_axis, operator, "token")
    mapping_view, total_atoms, map_rect_points = _point_view(atom_to_token, 0, operator, "atom_to_token")
    require_same_device(operator, token_view, mapping_view)

    token_cpu_offsets = _nested_point_offsets(token, token_axis)
    atom_cpu_offsets = _nested_point_offsets(atom_to_token, 0)
    validation_token = _validate_nested_token_atom_offsets(
        operator,
        token_cpu_offsets,
        atom_cpu_offsets,
        total_tokens,
        total_atoms,
    )
    # Keep empty-output validation live and FakeTensor checks tensor-valued.
    if is_compiling() or not is_external_fake(validation_token):
        torch._check_tensor_all(validation_token)
    else:
        torch._assert_async(validation_token)

    if token_view.is_cuda and token_view.dtype in INDEXED_FLOAT_DTYPES:
        require_strided(operator, token_view, mapping_view)
        sampled = token.dim() == 4
        if sampled and statically_known_true(token_view.shape[-2] == 0):
            output = zeros_with_dependency(token_view, (total_atoms, 0, token_view.shape[-1]))
            return _wrap_nested_point_values(atom_to_token, output, 0, atom_cpu_offsets)
        samples = token_view.shape[-2] if sampled else 0
        token_offsets, atom_offsets = _nested_device_offsets(
            token, atom_to_token, token_axis, mapping_view, token_cpu_offsets, atom_cpu_offsets
        )
        output_values = triton_token_to_atom_broadcast_nested(
            token_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            total_atoms,
            samples,
            tok_rect_points,
            map_rect_points,
        )
        return _wrap_nested_point_values(atom_to_token, output_values, 0, atom_cpu_offsets)

    if token_view.device.type not in ("cpu", "cuda"):
        raise unsupported(operator, "requires CPU or CUDA NestedTensor features", device=token_view.device)

    tok_flat = token_view.flatten(0, 1) if tok_rect_points > 0 else token_view
    map_flat = mapping_view.flatten(0, 1) if map_rect_points > 0 else mapping_view
    live = torch.sym_min(prod(tok_flat.shape[1:]), 1)
    if statically_known_true(live * total_atoms == 0):
        if tok_flat.layout is map_flat.layout is torch.strided and needs_grad(tok_flat):
            output = zeros_with_dependency(tok_flat, (total_atoms, *tok_flat.shape[1:]))
            return _wrap_nested_point_values(atom_to_token, output, 0, atom_cpu_offsets)
        indices = map_flat.new_empty(0)
    else:
        token_offsets, atom_offsets = (
            _nested_device_offsets(token, atom_to_token, token_axis, mapping_view, token_cpu_offsets, atom_cpu_offsets)
            if token_view.is_cuda
            else (token_cpu_offsets, atom_cpu_offsets)
        )
        map_active = _active_atoms(map_flat, 0, live)
        scaled_atom_offsets = atom_offsets if statically_known_true(live == 1) else atom_offsets * live
        indices = native._cpu_nested_indices(map_active, token_offsets, scaled_atom_offsets)
    output_values = _restore_atom_axis(native._cpu_gather(tok_flat, indices, 0, True), 0, total_atoms)
    return _wrap_nested_point_values(atom_to_token, output_values, 0, atom_cpu_offsets)


def _nested_device_offsets(
    token: NestedTensor,
    atom_to_token: NestedTensor,
    token_axis: int,
    anchor: Tensor,
    token_cpu_offsets: Tensor,
    atom_cpu_offsets: Tensor,
) -> tuple[Tensor, Tensor]:
    device = anchor.device
    if needs_capture_safe_copy(anchor):
        offsets = torch.stack((token_cpu_offsets, atom_cpu_offsets))
        token_offsets, atom_offsets = copy_cpu_geometry_to_cuda(offsets, device).unbind()
        return token_offsets, atom_offsets
    return (
        _nested_point_offsets(token, token_axis, device=device),
        _nested_point_offsets(atom_to_token, 0, device=device),
    )


def _atom_to_token_reduce_nested(
    atom: NestedTensor,
    atom_to_token: NestedTensor,
    token_reference: NestedTensor,
    atom_mask: NestedTensor | None,
    normalize: bool,
    denominator_offset: float,
) -> NestedTensor:
    operator = "atom_to_token_mean" if normalize else "atom_to_token_sum"
    boundaries = atom.packed_offsets().shape[0]
    for operand in (atom_to_token, token_reference, atom_mask):
        if operand is not None:
            require_shape(
                operand.packed_offsets().shape[0] == boundaries,
                f"{operator} nested token, atom, mapping, and mask batches must match",
            )
    if atom.dim() not in (3, 4):
        raise ValueError(f"{operator} nested atom elements must have shape (A_i, C) or (S, A_i, C)")
    if atom_to_token.dim() != 2 or atom_to_token.dtype is not torch.long:
        raise ValueError(f"{operator} nested atom_to_token requires (A_i,) long elements")
    if token_reference.dim() not in (3, 4):
        raise ValueError(f"{operator} token_reference must contain (N_i, C_ref) or (S_ref, N_i, C_ref) elements")
    if atom.dim() == 3 and token_reference.dim() != 3:
        raise ValueError(f"{operator} unsampled atom requires an unsampled token_reference")

    atom_axis = atom.dim() - 3
    token_axis = token_reference.dim() - 3
    atom_view, total_atoms, atom_rect_points = _point_view(atom, atom_axis, operator, "atom")
    mapping_view, mapping_total, map_rect_points = _point_view(atom_to_token, 0, operator, "atom_to_token")
    token_shape = _packed_point_shape(token_reference, token_axis, operator, "token_reference")
    total_tokens = token_shape[0]

    sampled = atom.dim() == 4
    sample_size = atom_view.shape[-2] if sampled else 1
    if len(token_shape) == 3:
        _check_nested_reduce_sample_axis(operator, "token_reference", token_shape[1], sample_size)

    mask_view: Tensor | None = None
    mask_total = 0
    mask_rect_points = 0
    mask_samples = 0
    if atom_mask is not None:
        if atom_mask.dim() not in (2, 3) or atom_mask.dtype.is_complex:
            raise ValueError(f"{operator} nested atom_mask requires (A_i,) or (S_mask, A_i) non-complex elements")
        if atom.dim() == 3 and atom_mask.dim() != 2:
            raise ValueError(f"{operator} unsampled atom requires an unsampled atom_mask")
        mask_view, mask_total, mask_rect_points = _point_view(atom_mask, atom_mask.dim() - 2, operator, "atom_mask")
        if atom_mask.dim() == 3:
            mask_samples = mask_view.shape[-1]
            _check_nested_reduce_sample_axis(operator, "atom_mask", mask_samples, sample_size)

    require_no_forward_mode(operator, atom_view, mask_view)
    require_same_device(operator, atom_view, mapping_view, mask_view)
    require_strided(operator, atom_view, mapping_view, mask_view)

    token_cpu_offsets = _nested_point_offsets(token_reference, token_axis)
    atom_cpu_offsets = _nested_point_offsets(atom, atom_axis)
    mapping_cpu_offsets = _nested_point_offsets(atom_to_token, 0)
    mask_cpu_offsets = None if atom_mask is None else _nested_point_offsets(atom_mask, atom_mask.dim() - 2)
    validation = _validate_atom_to_token_reduce_nested_offsets(
        token_cpu_offsets,
        atom_cpu_offsets,
        mapping_cpu_offsets,
        mask_cpu_offsets,
        total_tokens,
        total_atoms,
        mapping_total,
        mask_total,
    )
    if not is_compiling():
        if is_external_fake(validation):
            torch._assert_async(validation)
        else:
            torch._check_tensor_all(validation)

    if not atom_view.is_cuda or atom_view.dtype not in INDEXED_FLOAT_DTYPES:
        raise unsupported(
            operator,
            "requires CUDA float16/bfloat16/float32/float64 NestedTensor atom/token layouts, "
            "a matching local-long mapping and optional non-complex atom mask",
            atom_shape=tuple(atom_view.shape),
            atom_dtype=atom_view.dtype,
            device=atom_view.device,
            mapping_shape=tuple(mapping_view.shape),
            mask_shape=None if mask_view is None else tuple(mask_view.shape),
            token_shape=token_shape,
        )

    if sampled and statically_known_true(sample_size == 0):
        output = zeros_with_dependency(atom_view, (total_tokens, 0, atom_view.shape[-1]))
        if mask_view is not None and needs_grad(mask_view):
            output = output + zeros_with_dependency(mask_view, (total_tokens, 0, atom_view.shape[-1])).to(output.dtype)
        return _wrap_nested_point_values(token_reference, output, token_axis, token_cpu_offsets)

    device = atom_view.device
    if needs_capture_safe_copy(atom_view):
        offsets = torch.stack((atom_cpu_offsets, token_cpu_offsets))
        atom_offsets, token_offsets = copy_cpu_geometry_to_cuda(offsets, device).unbind()
    else:
        atom_offsets = _nested_point_offsets(atom, atom_axis, device=device)
        token_offsets = _nested_point_offsets(token_reference, token_axis, device=device)

    samples = sample_size if sampled else 0
    output_values = triton_atom_to_token_reduce_nested(
        atom_view,
        mask_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        total_atoms,
        total_tokens,
        samples,
        mask_samples,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        float(denominator_offset),
        normalize,
        validation=validation,
    )
    return _wrap_nested_point_values(token_reference, output_values, token_axis, token_cpu_offsets)


def _check_nested_reduce_sample_axis(operator: str, operand: str, observed: int, sample_size: int) -> None:
    message = f"{operator} {operand} sample axis must be uniformly 1 or S"
    valid = (observed == 1) | (observed == sample_size)
    if is_compiling() or isinstance(valid, torch.SymBool):
        torch._check(valid, lambda: message)
    elif not valid:
        raise ValueError(message)


def _packed_point_shape(reference: NestedTensor, point_axis: int, operator: str, operand: str) -> tuple[int, ...]:
    shape = _point_major_values(reference, point_axis, operator, operand).shape
    return tuple(shape) if reference.ragged_dims else _rectangular_packed_shape(shape)


def _point_view(
    reference: NestedTensor,
    point_axis: int,
    operator: str,
    operand: str,
) -> tuple[Tensor, int, int]:
    values = _point_major_values(reference, point_axis, operator, operand)
    if reference.ragged_dims:
        return values, values.shape[0], 0
    total = values.shape[0] * values.shape[1]
    if _batch_points_alias(values):
        return values.flatten(0, 1), total, 0
    return values, total, values.shape[1]


def _nested_point_offsets(reference: NestedTensor, point_axis: int, *, device: torch.device | None = None) -> Tensor:
    if reference.ragged_dims:
        return reference.ragged_level_offsets(0, device=device, dtype=torch.int64)
    length = reference.values().shape[packed_static_axis(reference, point_axis)]
    return reference.packed_offsets(device=device, dtype=torch.int64) * length


def _wrap_nested_point_values(
    reference: NestedTensor, values: Tensor, point_axis: int, offsets: Tensor
) -> NestedTensor:
    sampled = values.ndim == 3
    ragged = bool(reference.ragged_dims)

    batch = offsets.shape[0] - 1
    packing: tuple[int, ...]
    if ragged:
        logical_point_axis = point_axis + int(reference.batch_first or point_axis > 0)
        extent = reference.shape[logical_point_axis]
        lengths = offsets[1:] - offsets[:-1]
        packed = values
        packing = (1, 0, 2) if sampled else (0, 1)
        output_offsets = offsets
    else:
        extent = reference.values().shape[packed_static_axis(reference, point_axis)]
        lengths = offsets.new_full((batch,), extent)
        packed = values.unflatten(0, (batch, extent))
        if sampled:
            packed = packed.transpose(1, 2)
        packing = tuple(range(values.ndim))
        output_offsets = reference.packed_offsets(dtype=torch.int64)

    element_shape = (values.shape[1], extent, values.shape[-1]) if sampled else (extent, values.shape[-1])
    sizes = torch.stack(
        tuple(
            lengths if axis == int(sampled) else offsets.new_full((batch,), size)
            for axis, size in enumerate(element_shape)
        ),
        dim=1,
    )
    shape = (batch, *element_shape) if reference.batch_first else (element_shape[0], batch, *element_shape[1:])
    return NestedTensor.from_packed(
        packed,
        output_offsets,
        sizes,
        permutation=packing,
        ragged_dims=(int(sampled),) if ragged else (),
        batch_first=reference.batch_first,
        padding_value=reference.padding_value,
        mask_value=reference.mask_value,
        outer_size=shape,
        ragged_offsets=(offsets,) if ragged else None,
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=False,
    )


@torch.library.custom_op(
    "oops::_validate_nested_token_atom_offsets",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_TOKEN_ATOM_OFFSETS_SCHEMA,
)
def _validate_nested_token_atom_offsets(
    operator: str,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    token_total: int,
    atom_total: int,
) -> Tensor:
    validate_cpu_packed_offsets(operator, token_offsets, token_total, operand="token")
    validate_cpu_packed_offsets(operator, atom_offsets, atom_total, operand="atom_to_token")
    if token_offsets.numel() != atom_offsets.numel():
        raise ValueError(f"{operator} token and atom_to_token NestedTensor batches must match")

    token_lengths = token_offsets[1:] - token_offsets[:-1]
    atom_lengths = atom_offsets[1:] - atom_offsets[:-1]
    if bool(torch.any((token_lengths == 0) & (atom_lengths > 0))):
        raise ValueError(f"{operator} each non-empty atom_to_token element requires at least one token")
    return torch.ones((), dtype=torch.bool, device=token_offsets.device)


def _point_major_order(reference: NestedTensor, point_axis: int) -> tuple[int, ...]:
    return (point_axis, *(axis for axis in range(reference.ndim - 1) if axis != point_axis))


def _point_major_values(reference: NestedTensor, point_axis: int, operator: str, operand: str) -> Tensor:
    if not reference.ragged_dims:
        return rectangular_values(reference).movedim(point_axis + 1, 1)
    if reference.ragged_dims != (point_axis,):
        raise ValueError(f"{operator} nested {operand} may only have a ragged point axis")
    values = reference.values()
    order = reference.packed_dim_order
    point_major = _point_major_order(reference, point_axis)
    if order != point_major:
        values = values.permute(*(order.index(axis) for axis in point_major))
    return values


def _rectangular_packed_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    batch, points, *tail = shape
    return batch * points, *tail


def _batch_points_alias(values: Tensor) -> bool:
    batch, points = values.shape[:2]
    batch_stride, point_stride = values.stride()[:2]
    return guard_or_false((batch <= 1) | (points <= 1) | (batch_stride == points * point_stride))


@torch.library.register_fake(_validate_nested_token_atom_offsets)
def _validate_nested_token_atom_offsets_fake(
    operator: str,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    token_total: int,
    atom_total: int,
) -> Tensor:
    del operator, atom_offsets, token_total, atom_total
    return torch.empty((), dtype=torch.bool, device=token_offsets.device)


@torch.library.custom_op(
    "oops::_validate_atom_to_token_reduce_nested_offsets",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_ATOM_TO_TOKEN_REDUCTION_OFFSETS_SCHEMA,
)
def _validate_atom_to_token_reduce_nested_offsets(
    token_offsets: Tensor,
    atom_offsets: Tensor,
    mapping_offsets: Tensor,
    mask_offsets: Tensor | None,
    token_total: int,
    atom_total: int,
    mapping_total: int,
    mask_total: int,
) -> Tensor:
    validate_cpu_packed_offsets("atom_to_token_mean", token_offsets, token_total, operand="token_reference")
    validate_cpu_packed_offsets("atom_to_token_mean", atom_offsets, atom_total, operand="atom")
    validate_cpu_packed_offsets("atom_to_token_mean", mapping_offsets, mapping_total, operand="atom_to_token")
    if token_offsets.numel() != atom_offsets.numel() or atom_offsets.numel() != mapping_offsets.numel():
        raise ValueError("atom_to_token_mean nested token, atom, and atom_to_token batches must match")
    if not torch.equal(atom_offsets, mapping_offsets):
        raise ValueError("atom_to_token_mean nested atom and atom_to_token layouts must match")
    if mask_offsets is not None:
        validate_cpu_packed_offsets("atom_to_token_mean", mask_offsets, mask_total, operand="atom_mask")
        if not torch.equal(atom_offsets, mask_offsets):
            raise ValueError("atom_to_token_mean nested atom and atom_mask layouts must match")

    token_lengths = token_offsets[1:] - token_offsets[:-1]
    atom_lengths = atom_offsets[1:] - atom_offsets[:-1]
    if bool(torch.any((token_lengths == 0) & (atom_lengths > 0))):
        raise ValueError("atom_to_token_mean each non-empty atom element requires at least one token")
    return torch.ones((), dtype=torch.bool, device=token_offsets.device)


@torch.library.register_fake(_validate_atom_to_token_reduce_nested_offsets)
def _validate_atom_to_token_reduce_nested_offsets_fake(
    token_offsets: Tensor,
    atom_offsets: Tensor,
    mapping_offsets: Tensor,
    mask_offsets: Tensor | None,
    token_total: int,
    atom_total: int,
    mapping_total: int,
    mask_total: int,
) -> Tensor:
    del (
        atom_offsets,
        mapping_offsets,
        mask_offsets,
        token_total,
        atom_total,
        mapping_total,
        mask_total,
    )
    return torch.empty((), dtype=torch.bool, device=token_offsets.device)
