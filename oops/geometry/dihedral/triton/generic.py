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

import math

import torch
from torch import Tensor

from oops.runtime import cuda_device_caps, cuda_device_context, empty_contiguous, resolve_neg_preserving_broadcast
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import resolve_schedule
from .schedule import IndexedSignedDihedralProblem


def _batch_count(leading: tuple[int, ...]) -> int:
    rank = len(leading)
    if rank == 0:
        return 1
    if rank == 1:
        return leading[0]
    return math.prod(leading)


def _leading_layout(
    tensor: Tensor,
    leading: tuple[int, ...],
    batches: int,
    trailing_elements: int,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    if batches <= 1:
        return 0, (), ()
    if tensor.is_contiguous():
        return trailing_elements, (), ()
    leading_strides = tensor.stride()[: len(leading)]
    axes: list[tuple[int, int]] = []
    for size, stride in zip(leading, leading_strides, strict=True):
        if size == 1:
            continue
        if axes and axes[-1][1] == size * stride:
            size *= axes.pop()[0]
        axes.append((size, stride))
    if not axes:
        return 0, (), ()
    if len(axes) == 1:
        return axes[0][1], (), ()
    return 0, tuple(size for size, _ in axes), tuple(stride for _, stride in axes)


def _coordinates_and_index_layout(
    coordinates: Tensor,
    index: Tensor,
    leading: tuple[int, ...],
    batches: int,
    atoms: int,
    edges: int,
) -> tuple[Tensor, bool, bool, int, tuple[int, ...], tuple[int, ...], int, int, int, int, bool]:
    if index.is_neg():
        index = resolve_neg_preserving_broadcast(index)
    negate_coordinates = coordinates.is_neg()
    coordinates_contiguous = coordinates.is_contiguous() and not negate_coordinates
    coordinates_batch_shape: tuple[int, ...]
    coordinates_batch_strides: tuple[int, ...]
    if coordinates_contiguous:
        coordinates_batch_stride, coordinates_batch_shape, coordinates_batch_strides = 0, (), ()
        atom_stride, channel_stride = 3, 1
    else:
        coordinates_batch_stride, coordinates_batch_shape, coordinates_batch_strides = _leading_layout(
            coordinates, leading, batches, atoms * 3
        )
        atom_stride, channel_stride = coordinates.stride(-2), coordinates.stride(-1)
    index_row_stride, index_edge_stride = index.stride(0), index.stride(1)
    index_contiguous = index_edge_stride == 1 and index_row_stride == edges
    return (
        index,
        coordinates_contiguous,
        negate_coordinates,
        coordinates_batch_stride,
        coordinates_batch_shape,
        coordinates_batch_strides,
        atom_stride,
        channel_stride,
        index_row_stride,
        index_edge_stride,
        index_contiguous,
    )


def _launch_forward(
    coordinates: Tensor,
    index: Tensor,
    angle: Tensor,
    gradient: Tensor,
    eps: float,
    *,
    with_gradient: bool,
) -> None:
    leading = coordinates.shape[:-2]
    atoms = coordinates.shape[-2]
    edges = index.shape[1]
    batches = _batch_count(leading)
    problem = IndexedSignedDihedralProblem(batches, atoms, edges, coordinates.dtype, with_gradient=with_gradient)
    if not problem.total_edges:
        return
    target = cuda_device_caps(coordinates.device)
    plan = resolve_schedule(target).resolve(problem, target=target)
    (
        index,
        coordinates_contiguous,
        negate_coordinates,
        coordinates_batch_stride,
        coordinates_batch_shape,
        coordinates_batch_strides,
        atom_stride,
        channel_stride,
        index_row_stride,
        index_edge_stride,
        index_contiguous,
    ) = _coordinates_and_index_layout(coordinates, index, leading, batches, atoms, edges)
    launch_program_tiles(
        kernel._indexed_signed_dihedral_forward,
        plan.programs,
        coordinates,
        index,
        angle,
        gradient,
        problem.total_edges,
        atoms,
        edges,
        coordinates_batch_stride,
        atom_stride,
        channel_stride,
        index_row_stride,
        index_edge_stride,
        float(eps),
        WITH_GRADIENT=with_gradient,
        COORDINATES_CONTIGUOUS=coordinates_contiguous,
        INDEX_CONTIGUOUS=index_contiguous,
        SINGLE_BATCH=batches == 1,
        COORDINATES_BATCH_SHAPE=coordinates_batch_shape,
        COORDINATES_BATCH_STRIDES=coordinates_batch_strides,
        DOUBLE=coordinates.dtype is torch.float64,
        NEGATE_COORDINATES=negate_coordinates,
        BLOCK_EDGES=plan.block_edges,
        num_warps=plan.num_warps,
        enable_fp_fusion=False,
    )


def _run_forward(coordinates: Tensor, index: Tensor, eps: float) -> Tensor:
    leading = coordinates.shape[:-2]
    edges = index.shape[1]
    with cuda_device_context(coordinates.device):
        angle = empty_contiguous((*leading, edges), device=coordinates.device, dtype=coordinates.dtype)
        _launch_forward(coordinates, index, angle, angle, eps, with_gradient=False)
        return angle


def _run_with_gradient_forward(coordinates: Tensor, index: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    leading = coordinates.shape[:-2]
    edges = index.shape[1]
    with cuda_device_context(coordinates.device):
        angle = empty_contiguous((*leading, edges), device=coordinates.device, dtype=coordinates.dtype)
        gradient = empty_contiguous((*leading, 4, edges, 3), device=coordinates.device, dtype=coordinates.dtype)
        _launch_forward(coordinates, index, angle, gradient, eps, with_gradient=True)
        return angle, gradient


def _run_backward(coordinates: Tensor, index: Tensor, upstream: Tensor, eps: float) -> Tensor:
    leading = coordinates.shape[:-2]
    atoms = coordinates.shape[-2]
    edges = index.shape[1]
    batches = _batch_count(leading)
    problem = IndexedSignedDihedralProblem(batches, atoms, edges, coordinates.dtype, backward=True, second_order=False)
    with cuda_device_context(coordinates.device):
        if not (problem.total_edges and atoms):
            return torch.zeros(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)

        double = coordinates.dtype is torch.float64
        work_dtype = torch.float64 if double else torch.float32
        target = cuda_device_caps(coordinates.device)
        plan = resolve_schedule(target).resolve(problem, target=target)
        (
            index,
            coordinates_contiguous,
            negate_coordinates,
            coordinates_batch_stride,
            coordinates_batch_shape,
            coordinates_batch_strides,
            atom_stride,
            channel_stride,
            index_row_stride,
            index_edge_stride,
            index_contiguous,
        ) = _coordinates_and_index_layout(coordinates, index, leading, batches, atoms, edges)

        upstream_contiguous = upstream.is_contiguous()
        upstream_edge_stride = upstream.stride(-1)
        upstream_batch_shape: tuple[int, ...]
        upstream_batch_strides: tuple[int, ...]
        if upstream_contiguous:
            upstream_batch_stride, upstream_batch_shape, upstream_batch_strides = 0, (), ()
        else:
            upstream_batch_stride, upstream_batch_shape, upstream_batch_strides = _leading_layout(
                upstream, leading, batches, edges
            )

        grad_coordinates = torch.zeros(coordinates.shape, device=coordinates.device, dtype=work_dtype)
        launch_program_tiles(
            kernel._indexed_signed_dihedral_backward,
            plan.programs,
            coordinates,
            index,
            upstream,
            grad_coordinates,
            problem.total_edges,
            atoms,
            edges,
            coordinates_batch_stride,
            atom_stride,
            channel_stride,
            index_row_stride,
            index_edge_stride,
            upstream_batch_stride,
            upstream_edge_stride,
            float(eps),
            COORDINATES_CONTIGUOUS=coordinates_contiguous,
            INDEX_CONTIGUOUS=index_contiguous,
            UPSTREAM_CONTIGUOUS=upstream_contiguous,
            SINGLE_BATCH=batches == 1,
            COORDINATES_BATCH_SHAPE=coordinates_batch_shape,
            COORDINATES_BATCH_STRIDES=coordinates_batch_strides,
            UPSTREAM_BATCH_SHAPE=upstream_batch_shape,
            UPSTREAM_BATCH_STRIDES=upstream_batch_strides,
            DOUBLE=double,
            NEGATE_COORDINATES=negate_coordinates,
            NEGATE_UPSTREAM=upstream.is_neg(),
            COALESCE=plan.coalesce,
            BLOCK_EDGES=plan.block_edges,
            num_warps=plan.num_warps,
            enable_fp_fusion=False,
        )
        return grad_coordinates if coordinates.dtype is work_dtype else grad_coordinates.to(coordinates.dtype)


def _run_with_gradient_backward(
    coordinates: Tensor,
    index: Tensor,
    upstream_angle: Tensor | None,
    upstream_gradient: Tensor | None,
    eps: float,
) -> Tensor:
    if upstream_gradient is None:
        if upstream_angle is None:
            return torch.zeros(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)
        return _run_backward(coordinates, index, upstream_angle, eps)

    leading = coordinates.shape[:-2]
    atoms = coordinates.shape[-2]
    edges = index.shape[1]
    batches = _batch_count(leading)
    problem = IndexedSignedDihedralProblem(batches, atoms, edges, coordinates.dtype, backward=True, second_order=True)
    with cuda_device_context(coordinates.device):
        if not (problem.total_edges and atoms):
            return torch.zeros(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)

        double = coordinates.dtype is torch.float64
        work_dtype = torch.float64 if double else torch.float32
        target = cuda_device_caps(coordinates.device)
        plan = resolve_schedule(target).resolve(problem, target=target)
        (
            index,
            coordinates_contiguous,
            negate_coordinates,
            coordinates_batch_stride,
            coordinates_batch_shape,
            coordinates_batch_strides,
            atom_stride,
            channel_stride,
            index_row_stride,
            index_edge_stride,
            index_contiguous,
        ) = _coordinates_and_index_layout(coordinates, index, leading, batches, atoms, edges)

        upstream_batch_shape: tuple[int, ...]
        upstream_batch_strides: tuple[int, ...]
        has_upstream_angle = upstream_angle is not None
        if has_upstream_angle:
            assert upstream_angle is not None
            upstream_contiguous = upstream_angle.is_contiguous()
            negate_upstream = upstream_angle.is_neg()
            upstream_edge_stride = upstream_angle.stride(-1)
            if upstream_contiguous:
                upstream_batch_stride, upstream_batch_shape, upstream_batch_strides = 0, (), ()
            else:
                upstream_batch_stride, upstream_batch_shape, upstream_batch_strides = _leading_layout(
                    upstream_angle, leading, batches, edges
                )
            upstream_operand = upstream_angle
        else:
            upstream_contiguous, negate_upstream, upstream_edge_stride = True, False, 0
            upstream_batch_stride, upstream_batch_shape, upstream_batch_strides = 0, (), ()
            upstream_operand = coordinates

        upstream_gradient_batch_shape: tuple[int, ...]
        upstream_gradient_batch_strides: tuple[int, ...]
        negate_upstream_gradient = upstream_gradient.is_neg()
        upstream_gradient_contiguous = upstream_gradient.is_contiguous() and not negate_upstream_gradient
        if upstream_gradient_contiguous:
            upstream_gradient_slot_stride = 0
            upstream_gradient_edge_stride = 0
            upstream_gradient_channel_stride = 1
            upstream_gradient_batch_stride = 0
            upstream_gradient_batch_shape = ()
            upstream_gradient_batch_strides = ()
        else:
            upstream_gradient_slot_stride = upstream_gradient.stride(-3)
            upstream_gradient_edge_stride = upstream_gradient.stride(-2)
            upstream_gradient_channel_stride = upstream_gradient.stride(-1)
            (
                upstream_gradient_batch_stride,
                upstream_gradient_batch_shape,
                upstream_gradient_batch_strides,
            ) = _leading_layout(upstream_gradient, leading, batches, 4 * edges * 3)

        grad_coordinates = torch.zeros(coordinates.shape, device=coordinates.device, dtype=work_dtype)
        launch_program_tiles(
            kernel._indexed_signed_dihedral_with_gradient_backward,
            plan.programs,
            coordinates,
            index,
            upstream_operand,
            upstream_gradient,
            grad_coordinates,
            problem.total_edges,
            atoms,
            edges,
            coordinates_batch_stride,
            atom_stride,
            channel_stride,
            index_row_stride,
            index_edge_stride,
            upstream_batch_stride,
            upstream_edge_stride,
            upstream_gradient_batch_stride,
            upstream_gradient_slot_stride,
            upstream_gradient_edge_stride,
            upstream_gradient_channel_stride,
            float(eps),
            HAS_UPSTREAM_ANGLE=has_upstream_angle,
            COORDINATES_CONTIGUOUS=coordinates_contiguous,
            INDEX_CONTIGUOUS=index_contiguous,
            UPSTREAM_CONTIGUOUS=upstream_contiguous,
            UPSTREAM_GRADIENT_CONTIGUOUS=upstream_gradient_contiguous,
            SINGLE_BATCH=batches == 1,
            COORDINATES_BATCH_SHAPE=coordinates_batch_shape,
            COORDINATES_BATCH_STRIDES=coordinates_batch_strides,
            UPSTREAM_BATCH_SHAPE=upstream_batch_shape,
            UPSTREAM_BATCH_STRIDES=upstream_batch_strides,
            UPSTREAM_GRADIENT_BATCH_SHAPE=upstream_gradient_batch_shape,
            UPSTREAM_GRADIENT_BATCH_STRIDES=upstream_gradient_batch_strides,
            DOUBLE=double,
            NEGATE_COORDINATES=negate_coordinates,
            NEGATE_UPSTREAM=negate_upstream,
            NEGATE_UPSTREAM_GRADIENT=negate_upstream_gradient,
            COALESCE=plan.coalesce,
            BLOCK_EDGES=plan.block_edges,
            num_warps=plan.num_warps,
            enable_fp_fusion=False,
        )
        return grad_coordinates if coordinates.dtype is work_dtype else grad_coordinates.to(coordinates.dtype)
