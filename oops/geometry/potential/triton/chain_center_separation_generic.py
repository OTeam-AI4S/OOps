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
import warnings
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    MetadataCache,
    cuda_device_caps,
    cuda_device_context,
    empty_contiguous,
    unsupported,
)
from oops.runtime.cuda import launch_program_tiles

from ..layout import (
    aligned_broadcast_strides,
    collapse_joint_layout,
    collapse_single_layout,
    contiguous_strides,
    fast_broadcast_shapes,
)
from . import chain_center_separation_kernel as kernel
from .chain_center_separation_schedule import ChainCenterSeparationPlan, ChainCenterSeparationProblem
from .profiles import resolve_chain_center_separation_schedule


def _launch_accumulate_chain_centers(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    centers: Tensor,
    counts: Tensor,
    storage_chains: int,
    plan: ChainCenterSeparationPlan,
    *,
    write_counts: bool,
) -> None:
    batch_shape = coordinates.shape[:-2]
    batch_strides = coordinates.stride()[:-2]
    batches = math.prod(batch_shape)
    num_atoms = coordinates.shape[-2]
    if batches == 0 or num_atoms == 0:
        return

    collapsed_batch_shape, collapsed_batch_strides = collapse_single_layout(batch_shape, batch_strides)
    batch_contiguous = len(collapsed_batch_shape) == 1
    config = plan.config
    programs = batches * plan.atom_tiles

    launch_program_tiles(
        kernel._accumulate_chain_centers,
        programs,
        coordinates,
        atom_chain,
        atom_mask,
        centers,
        counts,
        num_atoms,
        storage_chains,
        plan.atom_tiles,
        collapsed_batch_strides[0] if batch_contiguous else 0,
        coordinates.stride(-2),
        coordinates.stride(-1),
        atom_chain.stride(0),
        atom_mask.stride(0),
        () if batch_contiguous else collapsed_batch_shape[1:],
        () if batch_contiguous else collapsed_batch_strides,
        len(collapsed_batch_shape),
        batch_contiguous,
        write_counts,
        coordinates.is_neg(),
        atom_chain.is_neg(),
        coordinates.dtype is torch.float64,
        config.block_atoms,
        num_warps=config.atom_warps,
        enable_fp_fusion=False,
    )


def _launch_scatter_chain_forces(
    center_gradient: Tensor,
    counts: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    output_shape: tuple[int, ...],
    coordinate_dtype: torch.dtype,
    storage_chains: int,
    plan: ChainCenterSeparationPlan,
) -> Tensor:
    batches = math.prod(output_shape[:-2])
    num_atoms = output_shape[-2]
    if batches == 0 or num_atoms == 0:
        return empty_contiguous(output_shape, device=center_gradient.device, dtype=coordinate_dtype)

    atom_gradient = torch.empty(output_shape, device=center_gradient.device, dtype=coordinate_dtype)
    config = plan.config
    launch_program_tiles(
        kernel._scatter_chain_forces,
        batches * plan.scatter_tiles,
        center_gradient,
        counts,
        atom_chain,
        atom_mask,
        atom_gradient,
        num_atoms * 3,
        storage_chains,
        plan.scatter_tiles,
        atom_chain.stride(0),
        atom_mask.stride(0),
        counts.stride(0),
        atom_chain.is_neg(),
        coordinate_dtype is torch.float64,
        config.block_scatter,
        num_warps=config.scatter_warps,
        enable_fp_fusion=False,
    )
    return atom_gradient


def _classify_pair_parameter_input(
    aligned: tuple[int, ...],
    energy_shape: tuple[int, ...],
) -> tuple[int, int, int, tuple[int, ...]]:
    batch_strides = aligned[:-1]
    pair_stride = aligned[-1]
    if all(stride == 0 for stride in aligned):
        return 0, 0, 0, batch_strides
    if all(stride == 0 for stride in batch_strides):
        return 1, 0, pair_stride, batch_strides
    collapsed_shape, collapsed_strides = collapse_single_layout(energy_shape, batch_strides)
    if len(collapsed_shape) == 1:
        return 2, collapsed_strides[0], pair_stride, batch_strides
    return 3, 0, pair_stride, batch_strides


def _classify_pair_parameter_reduction(
    needed: bool,
    parameter_shape: tuple[int, ...],
    pair_broadcast_shape: tuple[int, ...],
    total_elements: int,
) -> tuple[int, tuple[int, ...], int]:
    batch_rank = len(pair_broadcast_shape) - 1
    zero_batch_strides = (0,) * batch_rank
    if not needed:
        return 0, zero_batch_strides, 0
    parameter_numel = math.prod(parameter_shape)
    if parameter_numel == total_elements:
        return 1, zero_batch_strides, 0
    if parameter_numel == 1:
        return 2, zero_batch_strides, 0
    accumulator_aligned = aligned_broadcast_strides(
        parameter_shape, contiguous_strides(parameter_shape), pair_broadcast_shape
    )
    batch_strides = accumulator_aligned[:-1]
    pair_stride = accumulator_aligned[-1]
    if all(stride == 0 for stride in batch_strides) and pair_stride == 1:
        return 3, zero_batch_strides, 1
    if pair_stride == 0:
        return 4, batch_strides, 0
    return 5, batch_strides, pair_stride


@dataclass(frozen=True, slots=True)
class _ChainCenterSeparationForwardDispatchPlan:
    pair_broadcast_shape: tuple[int, ...]
    energy_shape: tuple[int, ...]
    batches: int
    num_atoms: int
    broadcast_pairs: int
    energy_rows: int
    storage_chains: int
    work_dtype: torch.dtype
    schedule_plan: ChainCenterSeparationPlan | None
    pair_args: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _ChainCenterSeparationBackwardDispatchPlan:
    batches: int
    num_atoms: int
    broadcast_pairs: int
    energy_rows: int
    total_pair_elements: int
    storage_chains: int
    work_dtype: torch.dtype
    schedule_plan: ChainCenterSeparationPlan | None
    reduce_lower_bound: int
    reduce_slope: int
    lower_bound_numel: int
    slope_numel: int
    pair_args: tuple[object, ...]


_CHAIN_CENTER_SEPARATION_FORWARD_CACHE: MetadataCache[tuple[object, ...], _ChainCenterSeparationForwardDispatchPlan] = (
    MetadataCache(256)
)
_CHAIN_CENTER_SEPARATION_BACKWARD_CACHE: MetadataCache[
    tuple[object, ...], _ChainCenterSeparationBackwardDispatchPlan
] = MetadataCache(256)


def _build_chain_center_separation_forward_plan(
    coordinates: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    compute_gradient: bool,
) -> _ChainCenterSeparationForwardDispatchPlan:
    device = coordinates.device
    coordinate_dtype = coordinates.dtype
    double = coordinate_dtype is torch.float64
    work_dtype = torch.float64 if double else torch.float32

    batch_shape = tuple(coordinates.shape[:-2])
    batches = math.prod(batch_shape)
    num_atoms = coordinates.shape[-2]
    num_pairs = chain_pair_index.shape[1]
    storage_chains = max(int(num_chains), 1)

    pair_broadcast_shape = fast_broadcast_shapes((*batch_shape, num_pairs), lower_bound.shape, slope.shape)
    energy_shape = pair_broadcast_shape[:-1]
    broadcast_pairs = pair_broadcast_shape[-1]
    energy_rows = math.prod(energy_shape)

    if energy_rows == 0 or broadcast_pairs == 0:
        return _ChainCenterSeparationForwardDispatchPlan(
            pair_broadcast_shape,
            energy_shape,
            batches,
            num_atoms,
            broadcast_pairs,
            energy_rows,
            storage_chains,
            work_dtype,
            None,
            (),
        )

    target = cuda_device_caps(device)
    schedule_plan = resolve_chain_center_separation_schedule(target).resolve(
        ChainCenterSeparationProblem(
            batches=batches,
            num_atoms=num_atoms,
            storage_chains=storage_chains,
            num_pairs=broadcast_pairs,
            energy_rows=energy_rows,
            dtype=coordinate_dtype,
        ),
        target=target,
    )

    identity_batch = energy_shape == batch_shape
    batch_aligned = aligned_broadcast_strides(batch_shape, contiguous_strides(batch_shape), energy_shape)
    lower_bound_aligned = aligned_broadcast_strides(lower_bound.shape, lower_bound.stride(), pair_broadcast_shape)
    slope_aligned = aligned_broadcast_strides(slope.shape, slope.stride(), pair_broadcast_shape)

    lower_bound_mode, lower_bound_row_stride, lower_bound_pair_stride, lower_bound_batch_strides = (
        _classify_pair_parameter_input(lower_bound_aligned, energy_shape)
    )
    slope_mode, slope_row_stride, slope_pair_stride, slope_batch_strides = _classify_pair_parameter_input(
        slope_aligned, energy_shape
    )
    collapsed_energy_shape, (
        collapsed_batch_strides,
        collapsed_lower_bound_strides,
        collapsed_slope_strides,
    ) = collapse_joint_layout(energy_shape, (batch_aligned, lower_bound_batch_strides, slope_batch_strides))
    energy_rank = len(collapsed_energy_shape)
    need_tail = energy_rank > 1 and (not identity_batch or lower_bound_mode == 3 or slope_mode == 3)

    pair_args: tuple[object, ...] = (
        energy_rows,
        broadcast_pairs,
        storage_chains,
        chain_pair_index.stride(0),
        chain_pair_index.stride(1),
        storage_chains * 3,
        3,
        1,
        1,
        lower_bound_row_stride,
        lower_bound_pair_stride,
        slope_row_stride,
        slope_pair_stride,
        collapsed_energy_shape[1:] if need_tail else (),
        () if identity_batch else collapsed_batch_strides,
        collapsed_lower_bound_strides if lower_bound_mode == 3 else (),
        collapsed_slope_strides if slope_mode == 3 else (),
        energy_rank,
        identity_batch,
        num_pairs == 1 and broadcast_pairs > 1,
        lower_bound_mode,
        slope_mode,
        chain_pair_index.is_neg(),
        lower_bound.is_neg(),
        slope.is_neg(),
        compute_gradient,
        double,
        schedule_plan.block_pairs,
    )
    return _ChainCenterSeparationForwardDispatchPlan(
        pair_broadcast_shape,
        energy_shape,
        batches,
        num_atoms,
        broadcast_pairs,
        energy_rows,
        storage_chains,
        work_dtype,
        schedule_plan,
        pair_args,
    )


def _check_chain_center_separation_forward_determinism(
    batches: int | torch.SymInt,
    num_atoms: int | torch.SymInt,
    energy_rows: int | torch.SymInt,
    broadcast_pairs: int | torch.SymInt,
    *,
    compute_gradient: bool,
    warn: bool,
) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        return
    pair_forces = (num_atoms > 0) & (broadcast_pairs > 1) if compute_gradient else False
    active = (energy_rows > 0) & (broadcast_pairs > 0) & (batches > 0) & ((num_atoms > 1) | pair_forces)
    if not statically_known_true(active):
        return
    message = "chain_center_separation CUDA forward uses nondeterministic floating-point atomics"
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise unsupported("chain_center_separation", message)
    if warn:
        warnings.warn(message, UserWarning, stacklevel=3)


def _check_chain_center_separation_backward_determinism(
    batches: int | torch.SymInt,
    num_atoms: int | torch.SymInt,
    energy_rows: int | torch.SymInt,
    broadcast_pairs: int | torch.SymInt,
    lower_bound_numel: int | torch.SymInt,
    slope_numel: int | torch.SymInt,
    *,
    has_upstream_atom_gradient: bool,
    need_coordinates: bool,
    need_lower_bound: bool,
    need_slope: bool,
    warn: bool,
) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        return
    total_pairs = energy_rows * broadcast_pairs
    upstream_atom_reduce = (batches > 0) & (num_atoms > 1) if has_upstream_atom_gradient else False
    coord_force_reduce = (
        (batches > 0) & (num_atoms > 0) & ((broadcast_pairs > 1) | (energy_rows > batches))
        if need_coordinates
        else False
    )
    lower_reduce = (total_pairs > 1) & (lower_bound_numel < total_pairs) if need_lower_bound else False
    slope_reduce = (total_pairs > 1) & (slope_numel < total_pairs) if need_slope else False
    active = (total_pairs > 0) & (upstream_atom_reduce | coord_force_reduce | lower_reduce | slope_reduce)
    if not statically_known_true(active):
        return
    message = "chain_center_separation CUDA gradients use nondeterministic floating-point atomics"
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise unsupported("chain_center_separation", message)
    if warn:
        warnings.warn(message, UserWarning, stacklevel=3)


def _run_chain_center_separation_forward(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    *,
    compute_gradient: bool,
    allow_shared_storage: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    device = coordinates.device
    coordinate_dtype = coordinates.dtype
    key = (
        device.index,
        coordinate_dtype,
        int(num_chains),
        compute_gradient,
        coordinates.shape,
        *((op.shape, op.stride(), op.is_neg()) for op in (chain_pair_index, lower_bound, slope)),
    )
    dispatch_plan = _CHAIN_CENTER_SEPARATION_FORWARD_CACHE.get(key)
    if dispatch_plan is None:
        dispatch_plan = _CHAIN_CENTER_SEPARATION_FORWARD_CACHE.store(
            key,
            _build_chain_center_separation_forward_plan(
                coordinates, num_chains, chain_pair_index, lower_bound, slope, compute_gradient
            ),
        )

    if dispatch_plan.energy_rows == 0 or dispatch_plan.broadcast_pairs == 0:
        centers = empty_contiguous((0, 0, 3), device=device, dtype=dispatch_plan.work_dtype)
        counts = empty_contiguous((0,), device=device, dtype=torch.int64)
        energy = (
            empty_contiguous(dispatch_plan.energy_shape, device=device, dtype=coordinate_dtype)
            if dispatch_plan.energy_rows == 0
            else torch.zeros(dispatch_plan.energy_shape, device=device, dtype=coordinate_dtype)
        )
        atom_gradient = (
            torch.zeros(coordinates.shape, device=device, dtype=coordinate_dtype) if compute_gradient else None
        )
        return energy, atom_gradient, centers, counts

    _check_chain_center_separation_forward_determinism(
        dispatch_plan.batches,
        dispatch_plan.num_atoms,
        dispatch_plan.energy_rows,
        dispatch_plan.broadcast_pairs,
        compute_gradient=compute_gradient,
        warn=True,
    )

    schedule_plan = dispatch_plan.schedule_plan
    assert schedule_plan is not None

    with cuda_device_context(device):
        if allow_shared_storage:
            count_words = (
                dispatch_plan.storage_chains
                if dispatch_plan.work_dtype is torch.float64
                else 2 * dispatch_plan.storage_chains
            )
            center_words = dispatch_plan.batches * dispatch_plan.storage_chains * 3
            total_words = count_words + (2 * center_words if compute_gradient else center_words)
            workspace = torch.zeros((total_words,), device=device, dtype=dispatch_plan.work_dtype)
            counts = workspace[:count_words].view(torch.int64)
            centers = workspace[count_words : count_words + center_words].view(
                dispatch_plan.batches, dispatch_plan.storage_chains, 3
            )
            center_gradient = (
                workspace[count_words + center_words :].view(dispatch_plan.batches, dispatch_plan.storage_chains, 3)
                if compute_gradient
                else centers
            )
        else:
            counts = torch.zeros((dispatch_plan.storage_chains,), device=device, dtype=torch.int64)
            if compute_gradient:
                center_workspace = torch.zeros(
                    (2, dispatch_plan.batches, dispatch_plan.storage_chains, 3),
                    device=device,
                    dtype=dispatch_plan.work_dtype,
                )
                centers = center_workspace[0]
                center_gradient = center_workspace[1]
            else:
                centers = torch.zeros(
                    (dispatch_plan.batches, dispatch_plan.storage_chains, 3),
                    device=device,
                    dtype=dispatch_plan.work_dtype,
                )
                center_gradient = centers

        _launch_accumulate_chain_centers(
            coordinates,
            atom_chain,
            atom_mask,
            centers,
            counts,
            dispatch_plan.storage_chains,
            schedule_plan,
            write_counts=True,
        )

        energy = torch.empty(dispatch_plan.energy_shape, device=device, dtype=coordinate_dtype)
        launch_program_tiles(
            kernel._chain_pair_forward,
            dispatch_plan.energy_rows,
            centers,
            counts,
            chain_pair_index,
            lower_bound,
            slope,
            energy,
            center_gradient,
            *dispatch_plan.pair_args,
            num_warps=schedule_plan.pair_warps,
            enable_fp_fusion=False,
        )

        atom_gradient = None
        if compute_gradient:
            atom_gradient = _launch_scatter_chain_forces(
                center_gradient,
                counts,
                atom_chain,
                atom_mask,
                tuple(coordinates.shape),
                coordinate_dtype,
                dispatch_plan.storage_chains,
                schedule_plan,
            )

    return energy, atom_gradient, centers, counts


def _build_chain_center_separation_backward_plan(
    centers: Tensor,
    counts: Tensor,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    upstream_energy: Tensor | None,
    has_upstream_atom_gradient: bool,
    coordinates_shape: tuple[int, ...],
    need_coordinates: bool,
    need_lower_bound: bool,
    need_slope: bool,
    pair_broadcast_shape: tuple[int, ...] | None,
) -> _ChainCenterSeparationBackwardDispatchPlan:
    device = lower_bound.device
    coordinate_dtype = lower_bound.dtype
    double = coordinate_dtype is torch.float64
    work_dtype = torch.float64 if double else torch.float32

    batch_shape = coordinates_shape[:-2]
    batches = math.prod(batch_shape)
    num_atoms = coordinates_shape[-2]
    num_pairs = chain_pair_index.shape[1]
    storage_chains = counts.shape[0]

    if pair_broadcast_shape is None:
        pair_broadcast_shape = fast_broadcast_shapes((*batch_shape, num_pairs), lower_bound.shape, slope.shape)
    energy_shape = pair_broadcast_shape[:-1]
    broadcast_pairs = pair_broadcast_shape[-1]
    energy_rows = math.prod(energy_shape)
    total_pair_elements = energy_rows * broadcast_pairs

    lower_bound_numel = lower_bound.numel()
    slope_numel = slope.numel()

    if total_pair_elements == 0:
        return _ChainCenterSeparationBackwardDispatchPlan(
            batches,
            num_atoms,
            broadcast_pairs,
            energy_rows,
            0,
            storage_chains,
            work_dtype,
            None,
            0,
            0,
            lower_bound_numel,
            slope_numel,
            (),
        )

    target = cuda_device_caps(device)
    schedule_plan = resolve_chain_center_separation_schedule(target).resolve(
        ChainCenterSeparationProblem(
            batches=batches,
            num_atoms=num_atoms,
            storage_chains=storage_chains,
            num_pairs=broadcast_pairs,
            energy_rows=energy_rows,
            dtype=coordinate_dtype,
        ),
        target=target,
    )

    identity_batch = energy_shape == batch_shape
    batch_aligned = aligned_broadcast_strides(batch_shape, contiguous_strides(batch_shape), energy_shape)
    lower_bound_aligned = aligned_broadcast_strides(lower_bound.shape, lower_bound.stride(), pair_broadcast_shape)
    slope_aligned = aligned_broadcast_strides(slope.shape, slope.stride(), pair_broadcast_shape)
    lower_bound_mode, lower_bound_row_stride, lower_bound_pair_stride, lower_bound_batch_strides = (
        _classify_pair_parameter_input(lower_bound_aligned, energy_shape)
    )
    slope_mode, slope_row_stride, slope_pair_stride, slope_batch_strides = _classify_pair_parameter_input(
        slope_aligned, energy_shape
    )

    if upstream_energy is not None:
        upstream_aligned = aligned_broadcast_strides(upstream_energy.shape, upstream_energy.stride(), energy_shape)
        if all(stride == 0 for stride in upstream_aligned):
            upstream_energy_mode, upstream_energy_row_stride = 0, 0
        else:
            collapsed_upstream_shape, collapsed_upstream_strides = collapse_single_layout(
                energy_shape, upstream_aligned
            )
            if len(collapsed_upstream_shape) == 1:
                upstream_energy_mode, upstream_energy_row_stride = 1, collapsed_upstream_strides[0]
            else:
                upstream_energy_mode, upstream_energy_row_stride = 2, 0
    else:
        upstream_aligned = (0,) * len(energy_shape)
        upstream_energy_mode, upstream_energy_row_stride = 0, 0

    reduce_lower_bound, grad_lower_bound_batch_strides, grad_lower_bound_pair_stride = (
        _classify_pair_parameter_reduction(
            need_lower_bound, tuple(lower_bound.shape), pair_broadcast_shape, total_pair_elements
        )
    )
    reduce_slope, grad_slope_batch_strides, grad_slope_pair_stride = _classify_pair_parameter_reduction(
        need_slope, tuple(slope.shape), pair_broadcast_shape, total_pair_elements
    )

    collapsed_energy_shape, (
        collapsed_batch_strides,
        collapsed_lower_bound_strides,
        collapsed_slope_strides,
        collapsed_upstream_strides_full,
        collapsed_grad_lower_bound_strides,
        collapsed_grad_slope_strides,
    ) = collapse_joint_layout(
        energy_shape,
        (
            batch_aligned,
            lower_bound_batch_strides,
            slope_batch_strides,
            upstream_aligned,
            grad_lower_bound_batch_strides,
            grad_slope_batch_strides,
        ),
    )
    energy_rank = len(collapsed_energy_shape)
    need_tail = energy_rank > 1 and (
        not identity_batch
        or lower_bound_mode == 3
        or slope_mode == 3
        or (upstream_energy is not None and upstream_energy_mode == 2)
        or reduce_lower_bound in (4, 5)
        or reduce_slope in (4, 5)
    )

    pair_args: tuple[object, ...] = (
        energy_rows,
        broadcast_pairs,
        storage_chains,
        chain_pair_index.stride(0),
        chain_pair_index.stride(1),
        centers.stride(0),
        centers.stride(1),
        centers.stride(2),
        counts.stride(0),
        lower_bound_row_stride,
        lower_bound_pair_stride,
        slope_row_stride,
        slope_pair_stride,
        upstream_energy_row_stride,
        grad_lower_bound_pair_stride,
        grad_slope_pair_stride,
        collapsed_energy_shape[1:] if need_tail else (),
        () if identity_batch else collapsed_batch_strides,
        collapsed_lower_bound_strides if lower_bound_mode == 3 else (),
        collapsed_slope_strides if slope_mode == 3 else (),
        collapsed_upstream_strides_full if (upstream_energy is not None and upstream_energy_mode == 2) else (),
        collapsed_grad_lower_bound_strides if reduce_lower_bound in (4, 5) else (),
        collapsed_grad_slope_strides if reduce_slope in (4, 5) else (),
        energy_rank,
        identity_batch,
        num_pairs == 1 and broadcast_pairs > 1,
        broadcast_pairs <= schedule_plan.block_pairs,
        lower_bound_mode,
        slope_mode,
        upstream_energy_mode,
        reduce_lower_bound,
        reduce_slope,
        need_coordinates and batches > 0 and num_atoms > 0,
        upstream_energy is not None,
        has_upstream_atom_gradient,
        centers.is_neg(),
        chain_pair_index.is_neg(),
        lower_bound.is_neg(),
        slope.is_neg(),
        upstream_energy is not None and upstream_energy.is_neg(),
        double,
        schedule_plan.block_pairs,
    )
    return _ChainCenterSeparationBackwardDispatchPlan(
        batches,
        num_atoms,
        broadcast_pairs,
        energy_rows,
        total_pair_elements,
        storage_chains,
        work_dtype,
        schedule_plan,
        reduce_lower_bound,
        reduce_slope,
        lower_bound_numel,
        slope_numel,
        pair_args,
    )


def _run_chain_center_separation_backward(
    centers: Tensor,
    counts: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    upstream_energy: Tensor | None,
    upstream_atom_gradient: Tensor | None,
    coordinates_shape: tuple[int, ...],
    need_coordinates: bool,
    need_lower_bound: bool,
    need_slope: bool,
    *,
    pair_broadcast_shape: tuple[int, ...] | None = None,
    allow_shared_storage: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if not (need_coordinates or need_lower_bound or need_slope) or (
        upstream_energy is None and upstream_atom_gradient is None
    ):
        return None, None, None

    device = lower_bound.device
    coordinate_dtype = lower_bound.dtype
    batches = math.prod(coordinates_shape[:-2])
    num_atoms = coordinates_shape[-2]
    has_upstream_atom_gradient = upstream_atom_gradient is not None and batches > 0 and num_atoms > 0

    key = (
        device.index,
        coordinate_dtype,
        coordinates_shape,
        need_coordinates,
        need_lower_bound,
        need_slope,
        has_upstream_atom_gradient,
        centers.shape,
        centers.stride(),
        centers.is_neg(),
        counts.shape,
        counts.stride(),
        *((op.shape, op.stride(), op.is_neg()) for op in (chain_pair_index, lower_bound, slope)),
        (
            None
            if upstream_energy is None
            else (upstream_energy.shape, upstream_energy.stride(), upstream_energy.is_neg())
        ),
    )
    dispatch_plan = _CHAIN_CENTER_SEPARATION_BACKWARD_CACHE.get(key)
    if dispatch_plan is None:
        dispatch_plan = _CHAIN_CENTER_SEPARATION_BACKWARD_CACHE.store(
            key,
            _build_chain_center_separation_backward_plan(
                centers,
                counts,
                chain_pair_index,
                lower_bound,
                slope,
                upstream_energy,
                has_upstream_atom_gradient,
                coordinates_shape,
                need_coordinates,
                need_lower_bound,
                need_slope,
                pair_broadcast_shape,
            ),
        )

    if dispatch_plan.total_pair_elements == 0:
        return (
            torch.zeros(coordinates_shape, device=device, dtype=coordinate_dtype) if need_coordinates else None,
            torch.zeros(lower_bound.shape, device=device, dtype=coordinate_dtype) if need_lower_bound else None,
            torch.zeros(slope.shape, device=device, dtype=coordinate_dtype) if need_slope else None,
        )

    _check_chain_center_separation_backward_determinism(
        dispatch_plan.batches,
        dispatch_plan.num_atoms,
        dispatch_plan.energy_rows,
        dispatch_plan.broadcast_pairs,
        dispatch_plan.lower_bound_numel,
        dispatch_plan.slope_numel,
        has_upstream_atom_gradient=has_upstream_atom_gradient,
        need_coordinates=need_coordinates,
        need_lower_bound=need_lower_bound,
        need_slope=need_slope,
        warn=True,
    )

    schedule_plan = dispatch_plan.schedule_plan
    assert schedule_plan is not None
    active_coordinate_gradient = need_coordinates and dispatch_plan.batches > 0 and dispatch_plan.num_atoms > 0
    center_elements = dispatch_plan.batches * dispatch_plan.storage_chains * 3
    need_lower_bound_accumulator = need_lower_bound and dispatch_plan.reduce_lower_bound != 1
    need_slope_accumulator = need_slope and dispatch_plan.reduce_slope != 1

    pack_parameters = allow_shared_storage or not (need_lower_bound_accumulator and need_slope_accumulator)
    slab_elements = (
        (center_elements if active_coordinate_gradient else 0)
        + (center_elements if has_upstream_atom_gradient else 0)
        + (
            (dispatch_plan.lower_bound_numel if need_lower_bound_accumulator else 0)
            + (dispatch_plan.slope_numel if need_slope_accumulator else 0)
            if pack_parameters
            else 0
        )
    )
    slab = torch.zeros((slab_elements,), device=device, dtype=dispatch_plan.work_dtype) if slab_elements > 0 else None
    cursor = 0

    if active_coordinate_gradient:
        assert slab is not None
        grad_centers = slab[cursor : cursor + center_elements].view(
            dispatch_plan.batches, dispatch_plan.storage_chains, 3
        )
        cursor += center_elements
    else:
        grad_centers = centers

    if has_upstream_atom_gradient:
        assert slab is not None
        upstream_centers = slab[cursor : cursor + center_elements].view(
            dispatch_plan.batches, dispatch_plan.storage_chains, 3
        )
        cursor += center_elements
    else:
        upstream_centers = centers

    parameter_accumulator_start = cursor
    if not need_lower_bound:
        grad_lower_bound_buffer = lower_bound
        lower_bound_slice: tuple[int, int] | None = None
    elif dispatch_plan.reduce_lower_bound == 1:
        grad_lower_bound_buffer = torch.empty(lower_bound.shape, device=device, dtype=coordinate_dtype)
        lower_bound_slice = None
    elif not pack_parameters:
        grad_lower_bound_buffer = torch.zeros(lower_bound.shape, device=device, dtype=dispatch_plan.work_dtype)
        lower_bound_slice = None
    else:
        assert slab is not None
        grad_lower_bound_buffer = slab[cursor : cursor + dispatch_plan.lower_bound_numel].view(lower_bound.shape)
        lower_bound_slice = (
            cursor - parameter_accumulator_start,
            cursor - parameter_accumulator_start + dispatch_plan.lower_bound_numel,
        )
        cursor += dispatch_plan.lower_bound_numel

    if not need_slope:
        grad_slope_buffer = slope
        slope_slice: tuple[int, int] | None = None
    elif dispatch_plan.reduce_slope == 1:
        grad_slope_buffer = torch.empty(slope.shape, device=device, dtype=coordinate_dtype)
        slope_slice = None
    elif not pack_parameters:
        grad_slope_buffer = torch.zeros(slope.shape, device=device, dtype=dispatch_plan.work_dtype)
        slope_slice = None
    else:
        assert slab is not None
        grad_slope_buffer = slab[cursor : cursor + dispatch_plan.slope_numel].view(slope.shape)
        slope_slice = (
            cursor - parameter_accumulator_start,
            cursor - parameter_accumulator_start + dispatch_plan.slope_numel,
        )
        cursor += dispatch_plan.slope_numel

    with cuda_device_context(device):
        if has_upstream_atom_gradient:
            assert upstream_atom_gradient is not None
            _launch_accumulate_chain_centers(
                upstream_atom_gradient,
                atom_chain,
                atom_mask,
                upstream_centers,
                counts,
                dispatch_plan.storage_chains,
                schedule_plan,
                write_counts=False,
            )

        kernel._chain_pair_backward.run(
            centers,
            counts,
            chain_pair_index,
            lower_bound,
            slope,
            lower_bound if upstream_energy is None else upstream_energy,
            upstream_centers,
            grad_centers,
            grad_lower_bound_buffer,
            grad_slope_buffer,
            *dispatch_plan.pair_args,
            grid=(schedule_plan.backward_programs,),
            warmup=False,
            num_warps=schedule_plan.pair_warps,
            enable_fp_fusion=False,
        )

        grad_coordinates = None
        if need_coordinates:
            grad_coordinates = _launch_scatter_chain_forces(
                grad_centers,
                counts,
                atom_chain,
                atom_mask,
                coordinates_shape,
                coordinate_dtype,
                dispatch_plan.storage_chains,
                schedule_plan,
            )

    parameter_tail = (
        slab[parameter_accumulator_start:cursor].to(coordinate_dtype)
        if (
            slab is not None
            and cursor > parameter_accumulator_start
            and dispatch_plan.work_dtype is not coordinate_dtype
        )
        else (
            slab[parameter_accumulator_start:cursor]
            if (slab is not None and cursor > parameter_accumulator_start)
            else None
        )
    )

    if not need_lower_bound:
        grad_lower_bound = None
    elif lower_bound_slice is not None:
        assert parameter_tail is not None
        grad_lower_bound = parameter_tail[lower_bound_slice[0] : lower_bound_slice[1]].view(lower_bound.shape)
    elif grad_lower_bound_buffer.dtype is not coordinate_dtype:
        grad_lower_bound = grad_lower_bound_buffer.to(coordinate_dtype)
    else:
        grad_lower_bound = grad_lower_bound_buffer

    if not need_slope:
        grad_slope = None
    elif slope_slice is not None:
        assert parameter_tail is not None
        grad_slope = parameter_tail[slope_slice[0] : slope_slice[1]].view(slope.shape)
    elif grad_slope_buffer.dtype is not coordinate_dtype:
        grad_slope = grad_slope_buffer.to(coordinate_dtype)
    else:
        grad_slope = grad_slope_buffer

    return grad_coordinates, grad_lower_bound, grad_slope
