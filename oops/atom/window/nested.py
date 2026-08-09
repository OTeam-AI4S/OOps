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

from oops.runtime import (
    is_compiling,
    is_external_fake,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    unsupported,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from .triton import supports_token_pair_to_atom_window_gather_nested, triton_token_pair_to_atom_window_gather_nested

_NESTED_ATOM_WINDOW_METADATA_SCHEMA = (
    "(Tensor pair_sizes, Tensor atom_sizes, Tensor? num_valid_atoms, "
    "SymInt pair_total, SymInt atom_total, int n_queries) -> "
    "(Tensor, Tensor, Tensor, Tensor)"
)

_NESTED_VALID_ATOM_EXTENTS_SCHEMA = "(Tensor num_valid_atoms, Tensor atom_offsets) -> Tensor"


def _token_pair_to_atom_window_gather_nested(
    token_pair: NestedTensor,
    atom_to_token: NestedTensor,
    num_query_atoms: int,
    num_key_atoms: int,
    num_valid_atoms: int | Tensor | None,
) -> NestedTensor:
    pair_values, mapping_values, transpose_pair, prefix, channels = _nested_atom_window_values(
        token_pair, atom_to_token
    )
    require_no_forward_mode("token_pair_to_atom_window_gather", pair_values)
    require_same_device("token_pair_to_atom_window_gather", pair_values, mapping_values)
    compiling = is_compiling()
    pair_type = type(pair_values)
    external_fake = (
        not compiling
        and pair_type is not Tensor
        and pair_type is not torch.nn.Parameter
        and is_external_fake(pair_values)
    )

    pair_sizes = token_pair.element_sizes(dtype=torch.int64)
    atom_sizes = atom_to_token.element_sizes(dtype=torch.int64)
    samples = atom_sizes.shape[0]
    normalized_valid = _normalize_nested_num_valid_atoms(num_valid_atoms, samples)
    has_num_valid_atoms = normalized_valid is not None
    valid_cpu = normalized_valid if normalized_valid is None or normalized_valid.device.type == "cpu" else None
    metadata_op = (
        _canonicalize_nested_atom_window_metadata
        if compiling or external_fake
        else _canonicalize_nested_atom_window_metadata_eager
    )
    packed_metadata, block_lengths, block_to_sample, validation = metadata_op(
        pair_sizes,
        atom_sizes,
        valid_cpu,
        pair_values.shape[0],
        mapping_values.numel(),
        num_query_atoms,
    )
    if compiling:
        torch._check_tensor_all(validation)
    elif external_fake:
        torch._assert_async(validation)

    device = pair_values.device
    metadata_extent = samples + 1
    if needs_capture_safe_copy(pair_values):
        size = packed_metadata.shape[0]
        geometry = copy_cpu_geometry_to_cuda(torch.cat((packed_metadata, block_to_sample)), device)
        packed_metadata, block_to_sample = geometry[:size], geometry[size:]
    else:
        packed_metadata = packed_metadata.to(device=device)
        block_to_sample = block_to_sample.to(device=device)
    token_offsets = packed_metadata[:metadata_extent]
    atom_offsets = packed_metadata[metadata_extent : 2 * metadata_extent]
    packed_metadata = packed_metadata[2 * metadata_extent :]
    if normalized_valid is not None and normalized_valid.device.type != "cpu":
        require_same_device("token_pair_to_atom_window_gather", pair_values, normalized_valid)
        valid_device = normalized_valid.to(dtype=torch.int64)
        extent_validation = _validate_nested_valid_atom_extents(valid_device, atom_offsets)
        torch._assert_async(extent_validation, "num_valid_atoms must be in [0, atom_length]")
        packed_metadata = torch.cat(
            (
                packed_metadata[: 2 * metadata_extent],
                valid_device,
                valid_device.new_zeros(1),
            )
        )
    if not supports_token_pair_to_atom_window_gather_nested(
        pair_values,
        mapping_values,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
    ):
        raise unsupported(
            "token_pair_to_atom_window_gather",
            "requires packed CUDA float16/bfloat16/float32/float64 pair and local-long atom mapping "
            "NestedTensors within segmented launch limits",
            pair_shape=tuple(pair_values.shape),
            pair_dtype=pair_values.dtype,
            mapping_shape=tuple(mapping_values.shape),
            device=pair_values.device,
            samples=len(token_pair),
        )
    output_values = triton_token_pair_to_atom_window_gather_nested(
        pair_values,
        mapping_values,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        num_query_atoms,
        num_key_atoms,
        has_num_valid_atoms,
        transpose_pair,
    )
    return _wrap_nested_atom_windows(atom_to_token, output_values, block_lengths, prefix, channels)


def _normalize_nested_num_valid_atoms(
    num_valid_atoms: int | Tensor | None,
    samples: int,
) -> Tensor | None:
    if num_valid_atoms is None:
        return None
    if isinstance(num_valid_atoms, bool):
        raise TypeError("num_valid_atoms must be an int, a CPU/CUDA integer tensor, or None")
    if isinstance(num_valid_atoms, (int, torch.SymInt)):
        return torch.full((samples,), num_valid_atoms, device="cpu", dtype=torch.int64)
    if isinstance(num_valid_atoms, NestedTensor) or not isinstance(num_valid_atoms, Tensor):
        raise TypeError("num_valid_atoms must be an int, a CPU/CUDA integer tensor, or None")
    if num_valid_atoms.device.type not in ("cpu", "cuda"):
        raise ValueError("nested num_valid_atoms must be a CPU or CUDA tensor")
    if (
        num_valid_atoms.dtype.is_floating_point
        or num_valid_atoms.dtype.is_complex
        or num_valid_atoms.dtype is torch.bool
    ):
        raise TypeError("nested num_valid_atoms must use an integer dtype")
    if num_valid_atoms.dim() != 1:
        raise ValueError("nested num_valid_atoms must contain one value per sample")
    require_shape(num_valid_atoms.shape[0] == samples, "nested num_valid_atoms must contain one value per sample")
    return num_valid_atoms.to(dtype=torch.int64)


def _nested_atom_window_values(
    pair: NestedTensor, mapping: NestedTensor
) -> tuple[Tensor, Tensor, bool, tuple[int, ...], int]:
    rank = pair.dim() - 1
    if rank < 3:
        raise ValueError("token_pair_to_atom_window_gather nested pair requires (*prefix, N_i, N_i, C)")
    token_axes = (rank - 3, rank - 2)
    ragged = pair.ragged_dims
    if any(axis not in token_axes for axis in ragged):
        raise ValueError("token_pair_to_atom_window_gather nested pair requires a static prefix and channels")
    if mapping.dim() != 2 or mapping.dtype is not torch.long:
        raise ValueError("token_pair_to_atom_window_gather nested atom_to_token requires (A_i,) long elements")

    order = pair.packed_dim_order
    static = order[len(ragged) :]
    token_tail = tuple(axis for axis in static if axis in token_axes)
    prefix_rank = rank - 3
    tail = (*token_tail, *range(prefix_rank), rank - 1)
    packed = pair.values()
    if static != tail:
        packed = packed.permute(0, *(static.index(axis) + 1 for axis in tail))
    cells = 1 + len(token_tail)
    prefix = tuple(packed.shape[cells:-1])
    channels = packed.shape[-1]
    pair_values = packed if packed.ndim == 2 else packed.reshape(prod(packed.shape[:cells]), prod(prefix) * channels)
    transpose_pair = tuple(axis for axis in order if axis in token_axes) == token_axes[::-1]
    return pair_values, mapping.values(), transpose_pair, prefix, channels


def _wrap_nested_atom_windows(
    mapping: NestedTensor, windows: Tensor, lengths: Tensor, prefix: tuple[int, ...], channels: int
) -> NestedTensor:
    if len(prefix) == 0:
        return mapping.packed_with_lengths(windows, lengths)
    windows = windows.unflatten(-1, (*prefix, channels))
    prefix_end = 3 + len(prefix)
    values = windows.permute(0, *range(3, prefix_end), 1, 2, prefix_end)
    result = mapping.packed_with_lengths(values, lengths)
    batch_dim = 0 if result.batch_first else 1
    element_dims = tuple(dim for dim in range(result.dim()) if dim != batch_dim)
    order = [*element_dims[1 : len(prefix) + 1], element_dims[0], *element_dims[len(prefix) + 1 :]]
    order.insert(batch_dim, batch_dim)
    return result.permute(*order)


@torch.library.custom_op(
    "oops::_canonicalize_nested_atom_window_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_ATOM_WINDOW_METADATA_SCHEMA,
)
def _canonicalize_nested_atom_window_metadata(
    pair_sizes: Tensor,
    atom_sizes: Tensor,
    num_valid_atoms: Tensor | None,
    pair_total: int,
    atom_total: int,
    n_queries: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _canonicalize_nested_atom_window_metadata_eager(
        pair_sizes,
        atom_sizes,
        num_valid_atoms,
        pair_total,
        atom_total,
        n_queries,
    )


def _canonicalize_nested_atom_window_metadata_eager(
    pair_sizes: Tensor,
    atom_sizes: Tensor,
    num_valid_atoms: Tensor | None,
    pair_total: int,
    atom_total: int,
    n_queries: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if pair_sizes.shape[0] != atom_sizes.shape[0]:
        raise ValueError("token_pair_to_atom_window_gather nested pair and atom_to_token batches must match")
    token_lengths = pair_sizes[:, -3]
    atom_lengths = atom_sizes[:, 0]
    if not torch.equal(token_lengths, pair_sizes[:, -2]):
        raise ValueError("token_pair_to_atom_window_gather nested pair token dimensions must be square (N_i, N_i)")
    if bool(torch.any((token_lengths == 0) & (atom_lengths > 0))):
        raise ValueError(
            "token_pair_to_atom_window_gather each non-empty atom_to_token element requires at least one token"
        )

    token_offsets = _length_offsets(token_lengths)
    pair_cell_offsets = _length_offsets(token_lengths.square())
    atom_offsets = _length_offsets(atom_lengths)
    if int(pair_cell_offsets[-1]) != pair_total or int(atom_offsets[-1]) != atom_total:
        raise ValueError("token_pair_to_atom_window_gather nested sizes must match packed pair and atom counts")
    block_lengths = torch.div(atom_lengths + n_queries - 1, n_queries, rounding_mode="floor")
    block_offsets = _length_offsets(block_lengths)
    total_blocks = int(block_offsets[-1])
    block_to_sample = torch.repeat_interleave(
        torch.arange(block_lengths.numel(), device=block_lengths.device, dtype=torch.long),
        block_lengths,
        output_size=total_blocks,
    )

    if num_valid_atoms is None:
        normalized_valid_atoms = atom_lengths.new_zeros((atom_lengths.numel() + 1,))
    else:
        if (
            num_valid_atoms.device.type != "cpu"
            or num_valid_atoms.dtype is not torch.int64
            or num_valid_atoms.dim() != 1
            or num_valid_atoms.shape != atom_lengths.shape
        ):
            raise ValueError(
                "token_pair_to_atom_window_gather num_valid_atoms must be a one-dimensional CPU int64 "
                "tensor with one value per sample"
            )
        if bool(torch.any((num_valid_atoms < 0) | (num_valid_atoms > atom_lengths))):
            raise ValueError("num_valid_atoms must lie in [0, A_i] for every nested sample")
        normalized_valid_atoms = torch.cat((num_valid_atoms, num_valid_atoms.new_zeros(1)))

    sample_metadata = torch.cat(
        (
            token_offsets,
            atom_offsets,
            pair_cell_offsets,
            block_offsets,
            normalized_valid_atoms,
        )
    ).contiguous()
    validation = torch.ones((), dtype=torch.bool, device=pair_sizes.device)
    return (
        sample_metadata,
        block_lengths.contiguous(),
        block_to_sample.contiguous(),
        validation,
    )


def _length_offsets(lengths: Tensor) -> Tensor:
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


@torch.library.register_fake(_canonicalize_nested_atom_window_metadata)
def _canonicalize_nested_atom_window_metadata_fake(
    pair_sizes: Tensor,
    atom_sizes: Tensor,
    num_valid_atoms: Tensor | None,
    pair_total: int,
    atom_total: int,
    n_queries: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del atom_total, pair_total, n_queries
    samples = atom_sizes.shape[0]
    total_blocks = torch.library.get_ctx().new_dynamic_size(min=0)
    del num_valid_atoms
    return (
        torch.empty((5 * (samples + 1),), dtype=torch.int64, device=atom_sizes.device),
        torch.empty((samples,), dtype=torch.int64, device=atom_sizes.device),
        torch.empty((total_blocks,), dtype=torch.int64, device=atom_sizes.device),
        torch.empty((), dtype=torch.bool, device=pair_sizes.device),
    )


@torch.library.custom_op(
    "oops::_validate_nested_valid_atom_extents",
    mutates_args=(),
    device_types="cuda",
    schema=_NESTED_VALID_ATOM_EXTENTS_SCHEMA,
)
def _validate_nested_valid_atom_extents(num_valid_atoms: Tensor, atom_offsets: Tensor) -> Tensor:
    atom_lengths = atom_offsets[1:] - atom_offsets[:-1]
    return torch.all((num_valid_atoms >= 0) & (num_valid_atoms <= atom_lengths))


@torch.library.register_fake(_validate_nested_valid_atom_extents)
def _validate_nested_valid_atom_extents_fake(num_valid_atoms: Tensor, atom_offsets: Tensor) -> Tensor:
    del atom_offsets
    return torch.empty((), dtype=torch.bool, device=num_valid_atoms.device)
