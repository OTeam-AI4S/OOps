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
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import is_compiling, plain_tensor_call, resolve_neg_for_layout, unsupported
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from .instructions import (
    _INSTRUCTION_FIELDS,
    TensorProductInstruction,
    _EncodedInstruction,
    _resolve_path,
    _TensorProductPath,
)

_GROUPED_PROJECTION_BYTES = 1 << 30


@dataclass(frozen=True)
class _TensorProductPlanKey:
    feature_shape: tuple[int, ...]
    basis_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    output_channels: int
    crop_basis: bool


@dataclass(frozen=True)
class _OutputBlock:
    start: int
    stop: int
    paths: tuple[_TensorProductPath, ...]
    projection_groups: tuple[tuple[tuple[tuple[int, _TensorProductPath], ...], int | None, int | None], ...]
    weight_slice: tuple[int, int] | None
    weight_parts: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...]


def _cast_projection_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    return (resolve_neg_for_layout(value) if is_compiling() else value).to(dtype)


def _plan_execution(features, basis, weights, instructions, output_channels, *, prepared_dtype=None):
    instruction_values = tuple(instructions)
    key = _TensorProductPlanKey(
        tuple(features.shape[-2:]),
        tuple(basis.shape[-3:]),
        tuple(weights.shape[-2:]),
        output_channels,
        prepared_dtype is not None and basis.dtype != prepared_dtype,
    )
    encoded = None
    if (
        not is_compiling()
        and all(type(instruction) is TensorProductInstruction for instruction in instruction_values)
        and all(
            type(size) is int for size in (*key.feature_shape, *key.basis_shape, *key.weight_shape, output_channels)
        )
    ):
        fields = tuple(
            tuple(getattr(instruction, field) for field in _INSTRUCTION_FIELDS) for instruction in instruction_values
        )
        if all(value is None or type(value) is int for instruction in fields for value in instruction):
            encoded = fields
    blocks, runs, elements_per_row, operand_slices, projection_live = (
        _resolve_cached_plan(key, encoded) if encoded is not None else _resolve_plan(key, instruction_values)
    )
    itemsize = features.element_size() if prepared_dtype is None else prepared_dtype.itemsize
    chunk_rows = max(1, _GROUPED_PROJECTION_BYTES // max(1, elements_per_row * itemsize))
    return blocks, runs, chunk_rows, operand_slices, projection_live


def _execute_paths(output_shape, features, basis, weights, blocks, runs, chunk_rows) -> Tensor:
    if features.is_cuda:
        raise unsupported("equivariant_tensor_product", "native PyTorch execution is restricted to CPU")
    leading_shape = output_shape[:-2]
    rows = prod(leading_shape)
    if rows <= chunk_rows:
        return _evaluate_blocks(output_shape, features, basis, weights, blocks, runs)
    tiles = []
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        x, _ = _row_chunk(features, 2, leading_shape, start, stop)
        b, _ = _row_chunk(basis, 3, leading_shape, start, stop)
        w, _ = _row_chunk(weights, 2, leading_shape, start, stop)
        tiles.append(_evaluate_blocks((stop - start, *output_shape[-2:]), x, b, w, blocks, runs))
    return torch.cat(tiles).reshape(tuple(output_shape))


def _evaluate_blocks(output_shape, features, basis, weights, blocks, runs) -> Tensor:
    run_sizes: list[list[int]] = [[] for _ in blocks]
    for start, stop, active in runs:
        for index in active:
            run_sizes[index].append(stop - start)
    values = []
    blocked_weights: dict[tuple[int, int, int], Tensor] = {}
    for block, widths in zip(blocks, run_sizes, strict=True):
        radial = _pack_weights(weights, block, blocked_weights)
        value = torch.matmul(radial, _project_paths(features, basis, block))
        # One split assembles the channel-run cotangents together in backward.
        values.append(torch.split(value, widths, dim=-2) if len(widths) > 1 else (value,))
    reference = values[0][0]
    if not any(active for _, _, active in runs):
        # Empty channel slices still participate in autograd.
        return reference.new_zeros(tuple(output_shape)) + reference.sum(dim=(-2, -1), keepdim=True)
    indices = [0] * len(values)
    pieces = []
    for start, stop, active in runs:
        value = None
        for index in active:
            local = values[index][indices[index]]
            indices[index] += 1
            if local.shape[-1] < output_shape[-1]:
                local = F.pad(local, (0, output_shape[-1] - local.shape[-1]))
            value = local if value is None else value + local
        if value is None:
            value = reference.new_zeros((*output_shape[:-2], stop - start, output_shape[-1]))
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def _pack_weights(weights: Tensor, block: _OutputBlock, blocked_weights: dict[tuple[int, int, int], Tensor]) -> Tensor:
    if block.start != 0 or block.stop != weights.shape[-2]:
        weights = weights[..., block.start : block.stop, :]
    if block.weight_slice is not None:
        start, stop = block.weight_slice
        return weights if start == 0 and stop == weights.shape[-1] else weights[..., start:stop]
    pieces = []
    for width, starts, indices in block.weight_parts:
        if len(starts) == 1:
            pieces.append(weights[..., starts[0] : starts[0] + width])
            continue
        if indices:
            key = (block.start, block.stop, width)
            blocks = blocked_weights.get(key)
            if blocks is None:
                count = weights.shape[-1] // width
                usable = count * width
                selected = weights if usable == weights.shape[-1] else weights[..., :usable]
                blocks = selected.unflatten(-1, (count, width))
                blocked_weights[key] = blocks
            blocks = blocks.index_select(-2, _weight_index_tensor(indices, weights))
        else:
            blocks = torch.stack([weights[..., start : start + width] for start in starts], dim=-2)
        # Every radial operand enters its projection product before the path sum.
        pieces.append(blocks.flatten(-2))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)


def _row_chunk(value, trailing, leading_shape, begin, end):
    prefix = value.shape[:-trailing]
    if not prefix:
        return value.expand(end - begin, *value.shape), None
    if tuple(prefix) == tuple(leading_shape):
        if len(prefix) == 1:
            return value[begin:end], None
        if value.is_contiguous():
            return value.view(-1, *value.shape[-trailing:])[begin:end], None
    row = torch.arange(begin, end, device=value.device)
    coordinates = []
    stride = 1
    for size in reversed(leading_shape):
        coordinates.append((row // stride) % size)
        stride *= size
    coordinates.reverse()
    shift = len(leading_shape) - len(prefix)
    index = tuple(torch.zeros_like(row) if size == 1 else coordinates[shift + axis] for axis, size in enumerate(prefix))
    return value[index], index


def _group_paths(paths: tuple[_TensorProductPath, ...]) -> tuple[tuple[_TensorProductPath, ...], ...]:
    groups: dict[tuple[int, ...], list[_TensorProductPath]] = {}
    for path in paths:
        key = (
            path.dim_in,
            path.dim_out,
            path.channels_in,
            path.num_basis,
            path.input_start,
            path.basis_start,
            path.output_start,
            path.output_stop,
        )
        groups.setdefault(key, []).append(path)
    return tuple(tuple(group) for group in groups.values())


@lru_cache(maxsize=128)
@torch.inference_mode(False)
@torch.no_grad()
def _weight_indices(indices: tuple[int, ...], device: torch.device) -> tuple[Tensor, torch.cuda.Stream | None]:
    table = torch.tensor(indices, device=device, dtype=torch.long)
    creator = torch.cuda.current_stream(device) if table.is_cuda else None
    return table, creator


def _weight_index_tensor(indices: tuple[int, ...], weights: Tensor) -> Tensor:
    if needs_capture_safe_copy(weights):
        table = torch.tensor(indices, device="cpu", dtype=torch.long)
        return copy_cpu_geometry_to_cuda(table, weights.device)
    if plain_tensor_call(weights):
        result, creator = _weight_indices(indices, weights.device)
        if creator is not None:
            stream = torch.cuda.current_stream(weights.device)
            if stream != creator:
                result.record_stream(stream)
        return result
    return torch.tensor(indices, device=weights.device, dtype=torch.long)


@lru_cache(maxsize=128)
def _resolve_cached_plan(key: _TensorProductPlanKey, encoded: tuple[_EncodedInstruction, ...]):
    return _resolve_plan(key, tuple(TensorProductInstruction(*values) for values in encoded))


def _resolve_plan(key: _TensorProductPlanKey, instructions: Sequence[TensorProductInstruction]):
    basis_start = min(instruction.basis_start for instruction in instructions) if key.crop_basis else 0
    paths = tuple(
        _resolve_path(
            key.output_channels, key.feature_shape, key.basis_shape, key.weight_shape, instruction, basis_start
        )
        for instruction in instructions
    )
    members: dict[tuple[int, int, int], list[tuple[_TensorProductPath, ...]]] = {}
    for group in _group_paths(paths):
        first = group[0]
        members.setdefault((first.output_start, first.output_stop, first.dim_out), []).append(group)
    blocks = tuple(_plan_block(tuple(groups)) for groups in members.values())
    elements_per_row = sum(
        len(group)
        * (
            path.channels_in * path.dim_in
            + path.dim_in * path.num_basis * path.dim_out
            + path.channels_in * path.num_basis * (path.dim_out + path.output_stop - path.output_start)
        )
        + (path.output_stop - path.output_start) * path.dim_out
        for groups in members.values()
        for group in groups
        for path in group[:1]
    )
    intervals = tuple((start, stop) for start, stop, _ in members)
    boundaries = sorted({0, key.output_channels, *(index for pair in intervals for index in pair)})
    runs = tuple(
        (start, stop, tuple(i for i, (lo, hi) in enumerate(intervals) if lo <= start and stop <= hi))
        for start, stop in zip(boundaries, boundaries[1:])
    )
    input_dim = max(path.dim_in for path in paths)
    output_dim = max(path.dim_out for path in paths)
    extents = (
        (max(path.input_start + path.channels_in for path in paths), input_dim),
        (input_dim, max(path.basis_start + path.num_basis for path in paths), output_dim),
        (max(path.output_stop for path in paths), max(path.weight_stop for path in paths)),
    )
    shapes = key.feature_shape, key.basis_shape, key.weight_shape
    starts = (0, 0), (0, basis_start, 0), (0, 0)
    operand_slices = tuple(
        (
            None
            if shape == extent
            else tuple(slice(start, start + size) for start, size in zip(origin, extent, strict=True))
        )
        for shape, extent, origin in zip(shapes, extents, starts, strict=True)
    )
    projection_live = any(path.channels_in and path.num_basis for path in paths)
    return blocks, runs, elements_per_row, operand_slices, projection_live


def _regular_step(starts: Sequence[int]) -> int | None:
    step = starts[1] - starts[0] if len(starts) > 1 else 0
    if step < 0 or any(start != starts[0] + index * step for index, start in enumerate(starts)):
        return None
    return step


def _path_blocks(tensor: Tensor, axis: int, start: int, width: int, step: int, count: int) -> Tensor:
    axis %= tensor.ndim
    if step == 0:
        block = tensor.narrow(axis, start, width).unsqueeze(axis)
        shape = list(block.shape)
        shape[axis] = count
        return block.expand(*shape)
    return tensor.narrow(axis, start, (count - 1) * step + width).unfold(axis, width, step).movedim(-1, axis + 1)


def _plan_block(block: tuple[tuple[_TensorProductPath, ...], ...]) -> _OutputBlock:
    # Separate projection slots keep cotangents distinct until after applying the feature and basis factors.
    paths = tuple(path for group in block for path in group)
    groups: dict[tuple[int, ...], list[tuple[int, _TensorProductPath]]] = {}
    for index, path in enumerate(paths):
        groups.setdefault((path.dim_in, path.dim_out, path.channels_in, path.num_basis), []).append((index, path))
    projection_groups = tuple(
        (
            tuple(group),
            _regular_step(tuple(path.input_start for _, path in group)),
            _regular_step(tuple(path.basis_start for _, path in group)),
        )
        for group in groups.values()
    )
    weight_parts: tuple[tuple[int, tuple[int, ...], tuple[int, ...]], ...]
    if all(left.weight_stop == right.weight_start for left, right in zip(paths, paths[1:])):
        weight_slice = (paths[0].weight_start, paths[-1].weight_stop)
        weight_parts = ()
    else:
        weight_slice = None
        parts = []
        for group in block:
            path = group[0]
            width = path.channels_in * path.num_basis
            starts = tuple(item.weight_start for item in group)
            indices = (
                tuple(start // width for start in starts)
                if len(starts) > 1 and width and all(start % width == 0 for start in starts)
                else ()
            )
            parts.append((width, starts, indices))
        weight_parts = tuple(parts)
    return _OutputBlock(
        paths[0].output_start,
        paths[0].output_stop,
        paths,
        projection_groups,
        weight_slice,
        weight_parts,
    )


def _project_paths(features: Tensor, basis: Tensor, block: _OutputBlock) -> Tensor:
    paths = block.paths
    if len(paths) == 1:
        path = paths[0]
        features = features[..., path.input_start : path.input_start + path.channels_in, : path.dim_in]
        basis = basis[..., : path.dim_in, path.basis_start : path.basis_start + path.num_basis, : path.dim_out]
        projected = torch.matmul(features, basis.flatten(-2))
        return projected.reshape((*projected.shape[:-2], path.channels_in * path.num_basis, path.dim_out))
    pieces: dict[int, Tensor] = {}
    dim_out = max(path.dim_out for path in paths)
    for group, input_step, basis_step in block.projection_groups:
        path = group[0][1]
        count = len(group)
        if input_step is None:
            feature_blocks = torch.stack(
                [
                    features[..., item.input_start : item.input_start + item.channels_in, : item.dim_in]
                    for _, item in group
                ],
                dim=-3,
            )
        else:
            feature_blocks = _path_blocks(features, -2, path.input_start, path.channels_in, input_step, count)[
                ..., : path.dim_in
            ]
        if basis_step is None:
            basis_blocks = torch.stack(
                [
                    basis[..., : item.dim_in, item.basis_start : item.basis_start + item.num_basis, : item.dim_out]
                    for _, item in group
                ],
                dim=-4,
            )
        else:
            basis_blocks = _path_blocks(basis, -2, path.basis_start, path.num_basis, basis_step, count).movedim(-4, -3)[
                ..., : path.dim_in, :, : path.dim_out
            ]
        projected = torch.matmul(feature_blocks, basis_blocks.flatten(-2))
        projected = projected.reshape(*projected.shape[:-2], path.channels_in * path.num_basis, path.dim_out)
        for (index, _), part in zip(group, projected.unbind(-3), strict=True):
            pieces[index] = F.pad(part, (0, dim_out - path.dim_out)) if path.dim_out < dim_out else part
    return torch.cat([pieces[index] for index in range(len(paths))], dim=-2)
