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
from torch.utils.weak import WeakIdKeyDictionary

from oops.core._math import _next_power_of_two
from oops.runtime import (
    cuda_device_caps,
    cuda_device_caps_if_needed,
    cuda_device_context,
    tensors_share_device,
)
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .dense_generic import _SUPPORTED_FLOAT_DTYPES, _launch_atom_rows
from .pair_ops import invert_pair_list_cuda
from .profiles import (
    SMOOTH_LDDT_MASK,
    _mask_forward_target_changes_plan,
    _resolve_mask_forward,
    _resolve_pair_distance_forward,
    _resolve_pair_distance_plan,
    _resolve_sparse_plan,
)
from .schedule import (
    SmoothLddtMaskPlan,
    SmoothLddtMaskProblem,
    SmoothLddtPairDistanceForwardPlan,
    SmoothLddtPairDistancePlan,
    SmoothLddtPairDistanceProblem,
    SmoothLddtSparsePlan,
    SmoothLddtSparseProblem,
)

_SPARSE_MAX_PARTIALS = 1024


def _pair_distance_layout_supported(coordinates: Tensor, pair_indices: Tensor | None, pair_count: int = 0) -> bool:
    if not (coordinates.is_cuda and coordinates.dtype in _SUPPORTED_FLOAT_DTYPES and coordinates.dim() in (2, 3)):
        return False
    if pair_indices is None:
        return (coordinates.shape[-1] == 3) & ((coordinates.shape[-2] > 0) | (pair_count == 0))
    if not (
        pair_indices.is_cuda
        and tensors_share_device(coordinates, pair_indices)
        and pair_indices.dtype in (torch.int32, torch.int64)
        and pair_indices.dim() in (1, 2)
        and (pair_indices.dim() == 2 or pair_indices.is_contiguous())
    ):
        return False
    pairs_well_formed = pair_indices.numel() % 2 == 0 if pair_indices.dim() == 1 else pair_indices.shape[1] == 2
    return (
        (coordinates.shape[-1] == 3) & pairs_well_formed & ((coordinates.shape[-2] > 0) | (pair_indices.numel() == 0))
    )


def _supports_sparse_layout(
    predicted_coordinates: Tensor,
    pair_indices: Tensor | None,
    true_pair_distances: Tensor,
) -> bool:
    if not (
        predicted_coordinates.dim() == 3
        and true_pair_distances.is_cuda
        and tensors_share_device(predicted_coordinates, pair_indices, true_pair_distances)
        and true_pair_distances.dtype in _SUPPORTED_FLOAT_DTYPES
        and true_pair_distances.dim() in (1, 2)
        and true_pair_distances.layout is torch.strided
    ):
        return False
    batch = predicted_coordinates.shape[0]
    pairs = true_pair_distances.shape[-1] if pair_indices is None else pair_indices.numel() // 2
    layout = _pair_distance_layout_supported(predicted_coordinates, pair_indices, pairs)
    if layout is False:
        return False
    truth_shape = (
        true_pair_distances.shape[0] == pairs
        if true_pair_distances.dim() == 1
        else (true_pair_distances.shape[0] == batch) & (true_pair_distances.shape[1] == pairs)
    )
    return layout & truth_shape


def _supports_sparse_coordinates_layout(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    pair_indices: Tensor,
) -> bool:
    pred_layout = _pair_distance_layout_supported(predicted_coordinates, pair_indices)
    truth_layout = _pair_distance_layout_supported(true_coordinates, pair_indices)
    if pred_layout is False or truth_layout is False or predicted_coordinates.dim() != 3:
        return False
    if not tensors_share_device(predicted_coordinates, true_coordinates, pair_indices):
        return False
    batch, atoms = predicted_coordinates.shape[:2]
    return (
        pred_layout
        & truth_layout
        & (true_coordinates.shape[-2] == atoms)
        & (True if true_coordinates.dim() == 2 else true_coordinates.shape[0] == batch)
    )


def _supports_mask_layout(predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor) -> bool:
    if not (
        predicted_coordinates.is_cuda
        and true_coordinates.is_cuda
        and lddt_mask.is_cuda
        and tensors_share_device(predicted_coordinates, true_coordinates, lddt_mask)
        and predicted_coordinates.dtype in _SUPPORTED_FLOAT_DTYPES
        and true_coordinates.dtype in _SUPPORTED_FLOAT_DTYPES
        and lddt_mask.dtype == torch.bool
        and predicted_coordinates.dim() == 3
        and true_coordinates.dim() in (2, 3)
        and lddt_mask.dim() == 2
        and predicted_coordinates.layout is torch.strided
        and true_coordinates.layout is torch.strided
        and lddt_mask.layout is torch.strided
    ):
        return False
    batch, atoms = predicted_coordinates.shape[:2]
    return (
        (predicted_coordinates.shape[-1] == 3)
        & (true_coordinates.shape[-1] == 3)
        & (true_coordinates.shape[-2] == atoms)
        & (lddt_mask.shape[0] == atoms)
        & (lddt_mask.shape[1] == atoms)
        & (True if true_coordinates.dim() == 2 else true_coordinates.shape[0] == batch)
    )


def _coordinate_input_layout(coordinates: Tensor) -> tuple[tuple[int, ...] | None, bool]:
    strides = None
    if not coordinates.is_contiguous():
        strides = coordinates.stride()
        if coordinates.dim() == 2:
            strides = (0, *strides)
    return strides, coordinates.is_neg()


def _pair_value_input_layout(value: Tensor) -> tuple[int, int, bool] | None:
    negative = value.is_neg()
    if value.is_contiguous() and not negative:
        return None
    return (value.stride(0) if value.dim() == 2 else 0, value.stride(-1), negative)


def _run_smooth_lddt_loss_mask_forward(
    predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor
) -> tuple[Tensor, Tensor]:
    with cuda_device_context(predicted_coordinates.device):
        lddt_mask = lddt_mask.resolve_neg()
        problem = SmoothLddtMaskProblem(
            predicted_coordinates.shape[0],
            predicted_coordinates.shape[1],
            true_coordinates.dim() == 3,
            predicted_coordinates.dtype,
        )
        target = cuda_device_caps_if_needed(predicted_coordinates.device, _mask_forward_target_changes_plan(problem))
        plan = _resolve_mask_forward(problem, target=target)
        atoms = int(plan.problem.atoms)
        num_tiles = plan.forward_grid[0]
        num_groups = min(max(1, num_tiles), _SPARSE_MAX_PARTIALS)
        partials = torch.empty((num_groups,), device=predicted_coordinates.device, dtype=torch.float32)
        counts = torch.empty((num_groups,), device=predicted_coordinates.device, dtype=torch.int64)
        accum = torch.empty((1, 2), device=predicted_coordinates.device, dtype=torch.float32)
        out = torch.empty((), device=predicted_coordinates.device, dtype=torch.float32)
        kernel._smooth_lddt_mask_accumulate[(num_groups,)](
            predicted_coordinates,
            true_coordinates,
            lddt_mask,
            partials,
            counts,
            plan.total_pairs,
            plan.pairs_per_batch,
            atoms,
            num_tiles,
            num_groups,
            plan.problem.truth_batched,
            *_coordinate_input_layout(predicted_coordinates),
            *_coordinate_input_layout(true_coordinates),
            None if lddt_mask.is_contiguous() else lddt_mask.stride(),
            plan.config.block_pairs,
            num_warps=plan.config.num_warps,
        )
        kernel._smooth_lddt_single_finalize[plan.finalize_grid](
            partials, counts, accum, out, num_groups, _next_power_of_two(num_groups)
        )
        return out, accum


def _run_smooth_lddt_loss_mask_backward(
    upstream: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    lddt_mask: Tensor,
    accum: Tensor,
    need_grad_predicted: bool,
    need_grad_true: bool,
    plan: SmoothLddtMaskPlan | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    with cuda_device_context(predicted_coordinates.device):
        lddt_mask = lddt_mask.resolve_neg()
        accum = accum.contiguous().resolve_neg()
        upstream = upstream.contiguous().resolve_neg()
        if not need_grad_predicted and not need_grad_true:
            return None, None
        if plan is None:
            plan = SMOOTH_LDDT_MASK.resolve(
                SmoothLddtMaskProblem(
                    predicted_coordinates.shape[0],
                    predicted_coordinates.shape[1],
                    true_coordinates.dim() == 3,
                )
            )
        samples = int(plan.problem.batch)
        atoms = int(plan.problem.atoms)
        grad_predicted = (
            torch.empty(
                predicted_coordinates.shape, device=predicted_coordinates.device, dtype=predicted_coordinates.dtype
            )
            if need_grad_predicted
            else None
        )
        grad_true = (
            torch.empty(true_coordinates.shape, device=true_coordinates.device, dtype=true_coordinates.dtype)
            if need_grad_true
            else None
        )
        launch_batches = samples if plan.problem.truth_batched else 1
        _launch_atom_rows(
            kernel._smooth_lddt_mask_backward,
            plan.backward_grid,
            launch_batches,
            predicted_coordinates,
            true_coordinates,
            lddt_mask,
            accum,
            upstream,
            predicted_coordinates if grad_predicted is None else grad_predicted,
            true_coordinates if grad_true is None else grad_true,
            atoms,
            samples,
            *lddt_mask.stride(),
            plan.problem.truth_batched,
            *_coordinate_input_layout(predicted_coordinates),
            *_coordinate_input_layout(true_coordinates),
            need_grad_predicted,
            need_grad_true,
            plan.config.row_block_atoms,
            num_warps=plan.config.num_warps,
        )
        return grad_predicted, grad_true


def _run_smooth_lddt_loss_sparse_backward(
    upstream: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    true_coordinates: Tensor | None,
    need_predicted: bool,
    need_truth: bool,
    sparse_plan: SmoothLddtSparsePlan | None = None,
    pair_plan: SmoothLddtPairDistancePlan | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    if not need_predicted and not need_truth:
        return None, None
    if predicted_coordinates.numel() == 0 or pair_indices.numel() == 0:
        truth = true_pair_distances if true_coordinates is None else true_coordinates
        return (
            torch.zeros_like(predicted_coordinates) if need_predicted else None,
            torch.zeros_like(truth) if need_truth else None,
        )
    target = cuda_device_caps(predicted_coordinates.device)
    if sparse_plan is None:
        sparse_plan = _resolve_sparse_plan(
            _sparse_loss_problem(predicted_coordinates, pair_indices, true_pair_distances),
            target=target,
        )
    if true_coordinates is not None and pair_plan is None:
        pair_plan = _resolve_pair_distance_plan(_pair_distance_problem(true_coordinates, pair_indices), target=target)

    pair_indices = pair_indices.contiguous().resolve_neg()
    inversion = None
    need_inversion = need_predicted or (need_truth and true_coordinates is not None)
    if need_inversion:
        inv_dtype = sparse_plan.inversion_dtype
        if pair_plan is not None and pair_plan.inversion_dtype is torch.int64:
            inv_dtype = torch.int64
        inversion = _pair_list_inversion(pair_indices, int(sparse_plan.problem.atoms), inv_dtype)

    grad_predicted = None
    if need_predicted:
        assert inversion is not None
        grad_predicted = _launch_sparse_loss_backward(
            upstream,
            predicted_coordinates,
            pair_indices,
            true_pair_distances,
            sparse_plan,
            inversion,
        )

    if not need_truth:
        return grad_predicted, None

    distance_grad_dtype = torch.float32 if true_coordinates is not None else true_pair_distances.dtype
    grad_true_pair_distances = _run_sparse_loss_backward_truth(
        upstream,
        predicted_coordinates,
        pair_indices,
        true_pair_distances,
        sparse_plan,
        out_dtype=distance_grad_dtype,
    )
    if true_coordinates is None:
        return grad_predicted, grad_true_pair_distances
    assert pair_plan is not None and inversion is not None
    return (
        grad_predicted,
        _run_pair_distances_backward(
            grad_true_pair_distances,
            true_coordinates,
            pair_indices,
            pair_plan,
            inversion,
        ),
    )


def _run_smooth_lddt_loss_sparse_coordinates_forward(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    pair_indices: Tensor,
) -> tuple[Tensor, Tensor]:
    target = cuda_device_caps(predicted_coordinates.device)
    pair_plan = _resolve_pair_distance_forward(_pair_distance_problem(true_coordinates, pair_indices), target=target)
    true_pair_distances = _run_pair_distances(true_coordinates, pair_indices, pair_plan)
    sparse_plan = _resolve_sparse_plan(
        _sparse_loss_problem(predicted_coordinates, pair_indices, true_pair_distances),
        target=target,
    )
    return (
        _run_sparse_loss(predicted_coordinates, pair_indices, true_pair_distances, sparse_plan),
        true_pair_distances,
    )


def _pair_distance_problem(coordinates: Tensor, pair_indices: Tensor) -> SmoothLddtPairDistanceProblem:
    return SmoothLddtPairDistanceProblem(
        1 if coordinates.dim() == 2 else coordinates.shape[0],
        coordinates.shape[-2],
        pair_indices.numel() // 2,
        coordinates.dim() == 2,
    )


def _run_pair_distances(
    coordinates: Tensor,
    pair_indices: Tensor,
    plan: SmoothLddtPairDistanceForwardPlan | None = None,
) -> Tensor:
    if plan is None:
        plan = _resolve_pair_distance_forward(
            _pair_distance_problem(coordinates, pair_indices),
            target=cuda_device_caps(coordinates.device),
        )
    out = torch.empty(plan.output_shape, device=coordinates.device, dtype=torch.float32)
    if plan.forward_grid is None:
        return out
    with cuda_device_context(coordinates.device):
        pair_indices = pair_indices.contiguous().resolve_neg()
        atoms = int(plan.problem.atoms)
        pairs = int(plan.problem.pairs)
        launch_program_tiles(
            kernel._smooth_lddt_pair_distances,
            plan.forward_grid[0],
            coordinates,
            pair_indices,
            out,
            plan.total_pairs,
            pairs,
            atoms,
            plan.problem.unbatched,
            plan.forward_wide_offsets,
            *_coordinate_input_layout(coordinates),
            plan.config.forward_block_pairs,
            num_warps=plan.config.num_warps,
        )
        return out


def _run_pair_distances_backward(
    upstream: Tensor,
    coordinates: Tensor,
    pair_indices: Tensor,
    plan: SmoothLddtPairDistancePlan | None = None,
    inversion: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    if plan is None:
        plan = _resolve_pair_distance_plan(
            _pair_distance_problem(coordinates, pair_indices),
            target=cuda_device_caps(coordinates.device),
        )
    if plan.backward_grid is None:
        return torch.zeros((), device=coordinates.device, dtype=coordinates.dtype).expand(coordinates.shape)
    with cuda_device_context(coordinates.device):
        pair_indices = pair_indices.contiguous().resolve_neg()
        upstream_layout = _pair_value_input_layout(upstream)
        forward = plan.forward
        atoms = int(forward.problem.atoms)
        pairs = int(forward.problem.pairs)
        order, boundaries = (
            _pair_list_inversion(pair_indices, atoms, plan.inversion_dtype) if inversion is None else inversion
        )
        wide_offsets = plan.backward_wide_offsets or order.dtype is torch.int64
        grad_coordinates = torch.empty(coordinates.shape, device=coordinates.device, dtype=coordinates.dtype)
        _launch_atom_rows(
            kernel._smooth_lddt_pair_distances_backward,
            plan.backward_grid,
            forward.problem.batch,
            coordinates,
            pair_indices,
            order,
            boundaries,
            upstream,
            grad_coordinates,
            pairs,
            atoms,
            int(forward.problem.batch),
            forward.problem.unbatched,
            wide_offsets,
            *_coordinate_input_layout(coordinates),
            upstream_layout,
            forward.config.backward_block_pairs,
            plan.backward_block_rows,
            num_warps=forward.config.num_warps,
        )
        return grad_coordinates


def _sparse_loss_problem(
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
) -> SmoothLddtSparseProblem:
    return SmoothLddtSparseProblem(
        predicted_coordinates.shape[0],
        predicted_coordinates.shape[1],
        pair_indices.numel() // 2,
        true_pair_distances.dim() == 2,
    )


def _run_sparse_loss(
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    plan: SmoothLddtSparsePlan | None = None,
) -> Tensor:
    with cuda_device_context(predicted_coordinates.device):
        pair_indices = pair_indices.resolve_neg()
        plan = (
            _resolve_sparse_plan(
                _sparse_loss_problem(predicted_coordinates, pair_indices, true_pair_distances),
                target=cuda_device_caps(predicted_coordinates.device),
            )
            if plan is None
            else plan
        )
        if plan.forward_grid is None:
            return torch.ones((), device=predicted_coordinates.device, dtype=torch.float32)
        pairs = int(plan.problem.pairs)
        num_tiles = plan.forward_grid[0]
        num_groups = min(max(1, num_tiles), _SPARSE_MAX_PARTIALS)
        out = torch.empty((), device=predicted_coordinates.device, dtype=torch.float32)
        partials = torch.empty((num_groups,), device=predicted_coordinates.device, dtype=torch.float32)
        kernel._smooth_lddt_sparse_accumulate[(num_groups,)](
            predicted_coordinates,
            pair_indices,
            true_pair_distances,
            partials,
            plan.total_pairs,
            pairs,
            plan.problem.atoms,
            num_tiles,
            num_groups,
            plan.true_batch_stride,
            _pair_value_input_layout(true_pair_distances),
            plan.forward_wide_offsets,
            *_coordinate_input_layout(predicted_coordinates),
            plan.config.forward_block_pairs,
            num_warps=plan.config.num_warps,
        )
        if plan.finalize_grid is None:
            raise ValueError("sparse smooth-LDDT finalizer requires a non-empty plan")
        kernel._smooth_lddt_sparse_finalize[plan.finalize_grid](
            partials, out, num_groups, plan.total_pairs, _next_power_of_two(num_groups)
        )
        return out


def _run_sparse_loss_backward_truth(
    upstream: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    plan: SmoothLddtSparsePlan,
    *,
    out_dtype: torch.dtype,
) -> Tensor:
    with cuda_device_context(predicted_coordinates.device):
        upstream = upstream.contiguous().resolve_neg()
        if plan.truth_backward_grid is None:
            raise ValueError("sparse smooth-LDDT truth backward requires a non-empty plan")
        grad_true = torch.empty(
            true_pair_distances.shape,
            device=true_pair_distances.device,
            dtype=out_dtype,
        )
        launch_program_tiles(
            kernel._smooth_lddt_sparse_truth_backward,
            plan.truth_backward_grid[0],
            predicted_coordinates,
            pair_indices,
            true_pair_distances,
            upstream,
            grad_true,
            plan.total_pairs,
            int(plan.problem.pairs),
            int(plan.problem.atoms),
            int(plan.problem.batch),
            plan.true_batch_stride,
            _pair_value_input_layout(true_pair_distances),
            plan.problem.truth_batched,
            plan.forward_wide_offsets,
            *_coordinate_input_layout(predicted_coordinates),
            plan.config.truth_backward_block_pairs,
            num_warps=plan.config.num_warps,
        )
        return grad_true


def _launch_sparse_loss_backward(
    upstream: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    plan: SmoothLddtSparsePlan,
    inversion: tuple[Tensor, Tensor],
) -> Tensor:
    with cuda_device_context(predicted_coordinates.device):
        upstream = upstream.contiguous().resolve_neg()
        if plan.backward_grid is None:
            raise ValueError("sparse smooth-LDDT backward launcher requires a non-empty plan")
        atoms = int(plan.problem.atoms)
        order, boundaries = inversion
        wide_offsets = plan.backward_order_wide or order.dtype is torch.int64
        grad_predicted = torch.empty(
            predicted_coordinates.shape, device=predicted_coordinates.device, dtype=predicted_coordinates.dtype
        )
        _launch_atom_rows(
            kernel._smooth_lddt_sparse_backward,
            plan.backward_grid,
            plan.problem.batch,
            predicted_coordinates,
            pair_indices,
            order,
            boundaries,
            true_pair_distances,
            upstream,
            grad_predicted,
            plan.total_pairs,
            atoms,
            int(plan.problem.batch),
            plan.true_batch_stride,
            _pair_value_input_layout(true_pair_distances),
            wide_offsets,
            *_coordinate_input_layout(predicted_coordinates),
            plan.config.backward_block_pairs,
            plan.backward_block_rows,
            num_warps=plan.config.num_warps,
        )
        return grad_predicted


_PAIR_LIST_INVERSIONS: WeakIdKeyDictionary = WeakIdKeyDictionary()


def _pair_list_inversion(
    pair_indices: Tensor,
    atoms: int,
    index_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    r"""Return stable current-pair end order and atom-row boundaries via pure Triton CSR scan."""
    with torch.cuda.device(pair_indices.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing or torch.is_inference(pair_indices):
        return invert_pair_list_cuda(pair_indices, atoms, index_dtype)
    version = pair_indices._version
    stream = torch.cuda.current_stream(pair_indices.device).cuda_stream
    cached = _PAIR_LIST_INVERSIONS.get(pair_indices)
    if (
        cached is not None
        and cached[0] == version
        and cached[1] == atoms
        and cached[2] == index_dtype
        and cached[3] == stream
        and torch.equal(pair_indices, cached[4])
    ):
        return cached[5], cached[6]
    order, boundaries = invert_pair_list_cuda(pair_indices, atoms, index_dtype)
    with torch.inference_mode(False):
        snapshot = pair_indices.clone()
    _PAIR_LIST_INVERSIONS[pair_indices] = (version, atoms, index_dtype, stream, snapshot, order, boundaries)
    return order, boundaries


def _resolve_smooth_lddt_pair_distance_backward_plan(
    coordinates: Tensor, pair_indices: Tensor
) -> SmoothLddtPairDistancePlan | None:
    return _resolve_pair_distance_plan(
        _pair_distance_problem(coordinates, pair_indices),
        target=cuda_device_caps(coordinates.device),
    )


def _resolve_smooth_lddt_mask_backward_plan(
    predicted_coordinates: Tensor, true_coordinates: Tensor
) -> SmoothLddtMaskPlan | None:
    return SMOOTH_LDDT_MASK.resolve(
        SmoothLddtMaskProblem(
            predicted_coordinates.shape[0], predicted_coordinates.shape[1], true_coordinates.dim() == 3
        )
    )


def _resolve_smooth_lddt_sparse_backward_plan(
    predicted_coordinates: Tensor, pair_indices: Tensor, true_pair_distances: Tensor
) -> SmoothLddtSparsePlan | None:
    return _resolve_sparse_plan(
        _sparse_loss_problem(predicted_coordinates, pair_indices, true_pair_distances),
        target=cuda_device_caps(predicted_coordinates.device),
    )
