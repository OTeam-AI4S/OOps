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
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import guard_or_false, statically_known_true

from oops.runtime import (
    copy_cuda_operand,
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

from ._mapping import _active_atoms, _gather, _pack_reduction_operand, _restore_atom_axis
from .triton import supports_atom_to_token_reduce_nested, triton_atom_to_token_reduce_nested
from .triton.nested_broadcast import _build_nested_token_to_atom_indices, _graph_nested_offsets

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
    token_values = _packed_point_values(token, token_axis, operator, "token")
    mapping_values = _point_major_values(atom_to_token, 0, operator, "atom_to_token")
    rectangular = len(atom_to_token.ragged_dims) == 0
    atoms = mapping_values.shape[0] * mapping_values.shape[1] if rectangular else mapping_values.shape[0]
    require_same_device(operator, token_values, mapping_values)

    token_cpu_offsets = _nested_point_offsets(token, token_axis)
    atom_cpu_offsets = _nested_point_offsets(atom_to_token, 0)
    validation_token = _validate_nested_token_atom_offsets(
        "token_to_atom_broadcast",
        token_cpu_offsets,
        atom_cpu_offsets,
        token_values.shape[0],
        atoms,
    )
    # Keep empty-output validation live and FakeTensor checks tensor-valued.
    if is_compiling() or not is_external_fake(validation_token):
        torch._check_tensor_all(validation_token)
    else:
        torch._assert_async(validation_token)
    live = torch.sym_min(prod(token_values.shape[1:]), 1)
    if statically_known_true(live * atoms == 0):
        if token_values.layout is mapping_values.layout is torch.strided and needs_grad(token_values):
            output = zeros_with_dependency(token_values, (atoms, *token_values.shape[1:]))
            return _wrap_nested_point_values(atom_to_token, output, 0, atom_cpu_offsets)
        indices = mapping_values.new_empty(0)
    else:
        token_offsets, atom_offsets = _nested_device_offsets(
            token, atom_to_token, token_axis, mapping_values, token_cpu_offsets, atom_cpu_offsets
        )
        mapping_values = _active_atoms(mapping_values, int(rectangular), live)
        if rectangular:
            mapping_values = _flatten_rectangular_points(mapping_values)
        if not mapping_values.is_cuda and not statically_known_true(live == 1):
            atom_offsets = atom_offsets * live
        indices = _nested_indices(mapping_values, token_offsets, atom_offsets)
    output_values = _restore_atom_axis(_gather(token_values, indices, 0, True), 0, atoms)
    return _wrap_nested_point_values(atom_to_token, output_values, 0, atom_cpu_offsets)


def _nested_device_offsets(
    token: NestedTensor,
    atom_to_token: NestedTensor,
    token_axis: int,
    mapping: Tensor,
    token_cpu_offsets: Tensor,
    atom_cpu_offsets: Tensor,
) -> tuple[Tensor, Tensor]:
    device = mapping.device
    if needs_capture_safe_copy(mapping):
        if is_compiling():
            offsets = torch.stack((token_cpu_offsets, atom_cpu_offsets))
            token_offsets, atom_offsets = copy_cpu_geometry_to_cuda(offsets, device).unbind()
            return token_offsets, atom_offsets
        return _graph_nested_offsets(token_cpu_offsets, atom_cpu_offsets, device)
    return (
        _nested_point_offsets(token, token_axis, device=device),
        _nested_point_offsets(atom_to_token, 0, device=device),
    )


def _nested_indices(mapping: Tensor, token_offsets: Tensor, atom_offsets: Tensor) -> Tensor:
    if mapping.is_cuda:
        return _build_nested_token_to_atom_indices(mapping, token_offsets, atom_offsets)
    atoms = mapping.shape[0]
    token_lengths = token_offsets[1:] - token_offsets[:-1]
    atom_lengths = atom_offsets[1:] - atom_offsets[:-1]
    sample_bounds = torch.stack((token_offsets[:-1], token_lengths - 1), dim=-1)
    atom_bounds = torch.repeat_interleave(sample_bounds, atom_lengths, dim=0, output_size=atoms)
    token_starts, token_limits = atom_bounds.unbind(-1)
    return token_starts + torch.minimum(mapping.clamp_min(0), token_limits)


def _atom_to_token_reduce_nested(
    atom: NestedTensor,
    atom_to_token: NestedTensor,
    token_reference: NestedTensor,
    atom_mask: NestedTensor | None,
    normalize: bool,
    denominator_offset: float,
) -> NestedTensor:
    operator = "atom_to_token_mean" if normalize else "atom_to_token_sum"
    (
        atom_values,
        mapping_values,
        token_shape,
        mask_values,
        empty,
        atom_shape,
        mapping_shape,
        mask_shape,
        copy_mapping,
        copy_mask,
    ) = _canonical_nested_reduce_inputs(atom, atom_to_token, token_reference, atom_mask, operator)
    require_no_forward_mode(operator, atom_values, mask_values)
    require_same_device(operator, atom_values, mapping_values, mask_values)

    if empty or atom_shape is not None or mapping_shape is not None or mask_shape is not None:
        require_strided(operator, atom_values, mapping_values, mask_values)
    if not empty:
        if atom_shape is None:
            atom_values = _pack_reduction_operand(atom_values)
        if mapping_shape is None:
            mapping_values = _pack_reduction_operand(mapping_values)
        if mask_values is not None and mask_shape is None:
            mask_values = _pack_reduction_operand(mask_values)

    token_axis, atom_axis = token_reference.dim() - 3, atom.dim() - 3
    token_cpu_offsets = _nested_point_offsets(token_reference, token_axis)
    atom_cpu_offsets = _nested_point_offsets(atom, atom_axis)
    mapping_cpu_offsets = _nested_point_offsets(atom_to_token, 0)
    mask_cpu_offsets = None if atom_mask is None else _nested_point_offsets(atom_mask, atom_mask.dim() - 2)
    validation = _validate_atom_to_token_reduce_nested_offsets(
        token_cpu_offsets,
        atom_cpu_offsets,
        mapping_cpu_offsets,
        mask_cpu_offsets,
        token_shape[0],
        atom_values.shape[0] if atom_shape is None else atom_shape[0],
        mapping_values.shape[0] if mapping_shape is None else mapping_shape[0],
        0 if mask_values is None else (mask_values.shape[0] if mask_shape is None else mask_shape[0]),
    )
    if not is_compiling():
        if is_external_fake(validation):
            torch._assert_async(validation)
        else:
            torch._check_tensor_all(validation)

    device = atom_values.device
    if needs_capture_safe_copy(atom_values):
        offsets = torch.stack((atom_cpu_offsets, token_cpu_offsets))
        atom_offsets, token_offsets = copy_cpu_geometry_to_cuda(offsets, device).unbind()
    else:
        atom_offsets = _nested_point_offsets(atom, atom_axis, device=device)
        token_offsets = _nested_point_offsets(token_reference, token_axis, device=device)
    if not supports_atom_to_token_reduce_nested(
        atom_values,
        mapping_values,
        mask_values,
        atom_offsets,
        token_offsets,
        empty=empty,
        atom_shape=atom_shape,
        mapping_shape=mapping_shape,
        mask_shape=mask_shape,
    ):
        raise unsupported(
            operator,
            "requires CUDA float16/bfloat16/float32 NestedTensor atom/token layouts, "
            "a matching local-long mapping and optional non-complex atom mask",
            atom_shape=tuple(atom_values.shape),
            atom_dtype=atom_values.dtype,
            device=atom_values.device,
            mapping_shape=tuple(mapping_values.shape),
            mask_shape=None if mask_values is None else tuple(mask_values.shape),
            token_shape=token_shape,
        )
    output_values = triton_atom_to_token_reduce_nested(
        atom_values,
        mask_values,
        mapping_values,
        atom_offsets,
        token_offsets,
        token_shape[0],
        float(denominator_offset),
        normalize,
        validation,
        atom_shape=atom_shape,
        mapping_shape=mapping_shape,
        mask_shape=mask_shape,
        copy_mapping=copy_mapping,
        copy_mask=copy_mask,
    )
    return _wrap_nested_point_values(token_reference, output_values, token_axis, token_cpu_offsets)


def _canonical_nested_reduce_inputs(
    atom: NestedTensor,
    atom_to_token: NestedTensor,
    token_reference: NestedTensor,
    atom_mask: NestedTensor | None,
    operator: str,
) -> tuple[
    Tensor,
    Tensor,
    tuple[int, ...],
    Tensor | None,
    bool,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    bool,
    bool,
]:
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
    raw_atom = atom.values()
    token_shape = _packed_point_shape(token_reference, token_reference.dim() - 3, operator, "token_reference")
    empty = statically_known_true((raw_atom.numel() == 0) | (token_shape[0] == 0))
    preserve_inputs = not empty and raw_atom.is_cuda and (is_compiling() or is_external_fake(raw_atom))
    atom_shape = None
    if preserve_inputs:
        atom_values, atom_shape, copy_atom = _deferred_point_operand(
            atom, atom_axis, operator, "atom", preserve_rectangle=True
        )
        if copy_atom:
            # A layout copy is already needed. Keep its prepared storage as the snapshot.
            require_no_forward_mode(operator, raw_atom)
            require_strided(operator, atom_values)
            assert atom_shape is not None
            atom_values = copy_cuda_operand(atom_values, atom_values.dtype).reshape(atom_shape)
            atom_shape = None
    else:
        atom_values = _packed_point_values(atom, atom_axis, operator, "atom", read_values=not empty)
    copy_mapping = False
    if preserve_inputs:
        mapping_values, mapping_shape, copy_mapping = _deferred_point_operand(
            atom_to_token, 0, operator, "atom_to_token", preserve_rectangle=True
        )
    else:
        mapping_values = _packed_point_values(atom_to_token, 0, operator, "atom_to_token", read_values=not empty)
        mapping_shape = None
    logical_atom = atom_values.shape if atom_shape is None else atom_shape
    sample_size = 1 if len(logical_atom) == 2 else logical_atom[1]
    if len(token_shape) == 3:
        _check_nested_reduce_sample_axis(operator, "token_reference", token_shape[1], sample_size)

    mask_values = None
    mask_shape = None
    copy_mask = False
    if atom_mask is not None:
        if atom_mask.dim() not in (2, 3) or atom_mask.dtype.is_complex:
            raise ValueError(f"{operator} nested atom_mask requires (A_i,) or (S_mask, A_i) non-complex elements")
        if atom.dim() == 3 and atom_mask.dim() != 2:
            raise ValueError(f"{operator} unsampled atom requires an unsampled atom_mask")
        if preserve_inputs:
            mask_values, mask_shape, copy_mask = _deferred_point_operand(
                atom_mask, atom_mask.dim() - 2, operator, "atom_mask", preserve_rectangle=True
            )
        else:
            mask_values = _packed_point_values(
                atom_mask, atom_mask.dim() - 2, operator, "atom_mask", read_values=not empty
            )
        logical_mask = mask_values.shape if mask_shape is None else mask_shape
        if len(logical_mask) == 2:
            _check_nested_reduce_sample_axis(operator, "atom_mask", logical_mask[1], sample_size)
    return (
        atom_values,
        mapping_values,
        token_shape,
        mask_values,
        empty,
        atom_shape,
        mapping_shape,
        mask_shape,
        copy_mapping,
        copy_mask,
    )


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


def _deferred_point_operand(
    reference: NestedTensor, point_axis: int, operator: str, operand: str, *, preserve_rectangle: bool = False
) -> tuple[Tensor, tuple[int, ...] | None, bool]:
    point_major = reference.packed_dim_order == _point_major_order(reference, point_axis)
    if reference.ragged_dims or not (point_major and preserve_rectangle):
        values = _point_major_values(reference, point_axis, operator, operand)
    else:
        values = reference.values()
    snapshot = preserve_rectangle and not point_major
    if snapshot:
        raw = reference.values()
        if is_contiguous(raw, false_if_dde=True) and is_contiguous(values, false_if_dde=True):
            shape = tuple(values.shape) if reference.ragged_dims else _rectangular_packed_shape(values.shape)
            return raw, shape, False
    if not reference.ragged_dims:
        affine = _batch_points_alias(values)
        if not affine or preserve_rectangle:
            copy = snapshot or not affine or not is_contiguous(values, false_if_dde=True)
            return values, _rectangular_packed_shape(values.shape), copy
        values = values.flatten(0, 1)
    copy = snapshot or not is_contiguous(values, false_if_dde=True)
    return values, tuple(values.shape) if copy else None, copy


def _packed_point_values(
    reference: NestedTensor, point_axis: int, operator: str, operand: str, *, read_values: bool = True
) -> Tensor:
    values = _point_major_values(reference, point_axis, operator, operand)
    if reference.ragged_dims:
        return values
    if not read_values:
        require_no_forward_mode(operator, values)
        require_strided(operator, values)
        return zeros_with_dependency(values, _rectangular_packed_shape(values.shape), compact=True)
    return _flatten_rectangular_points(values)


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


def _flatten_rectangular_points(values: Tensor) -> Tensor:
    if values.is_cuda and (is_compiling() or is_external_fake(values)) and not _batch_points_alias(values):
        values = copy_cuda_operand(values, values.dtype)
    return values.flatten(0, 1)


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
