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

from oops.runtime import (
    compact_shape,
    empty_with_dependencies,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import restore_compact_gradients, restore_compact_view

from ..pairs import _prepare_mask_distance_indices
from . import backend, generic


def triton_smooth_lddt_loss_dense(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    if tensors_need_grad(predicted_coordinates, true_coordinates, coordinates_mask) or is_tracing(
        predicted_coordinates
    ):
        loss, accum, counts = _smooth_lddt_loss_dense_forward(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
            per_sample,
            return_pair_weights,
            return_pair_counts,
        )
    else:
        loss, accum, counts = backend._dense_forward(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
            per_sample,
            return_pair_weights,
            return_pair_counts,
        )
    if return_pair_counts:
        return loss, counts
    if return_pair_weights:
        return loss, accum[:, 1]
    return loss


def triton_smooth_lddt_pair_distances(coordinates: Tensor, pair_indices: Tensor) -> Tensor:
    shape = _pair_distance_shape(coordinates, pair_indices)
    if statically_known_true(shape[-1] == 0) or (len(shape) == 2 and statically_known_true(shape[0] == 0)):
        return empty_with_dependencies(torch.empty(shape, device=coordinates.device, dtype=torch.float32), coordinates)
    if tensors_need_grad(coordinates) or is_tracing(coordinates):
        return _smooth_lddt_pair_distances_forward(coordinates, pair_indices)
    return generic._run_pair_distances(coordinates, pair_indices)


def triton_smooth_lddt_loss_mask(predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor) -> Tensor:
    loss, _accum = _smooth_lddt_loss_mask_forward(predicted_coordinates, true_coordinates, lddt_mask)
    return loss


def triton_smooth_lddt_loss_sparse(
    predicted_coordinates: Tensor,
    pair_source: Tensor,
    true_pair_distances: Tensor,
) -> Tensor:
    compiled = is_compiling()
    forward = (
        _smooth_lddt_loss_sparse_forward
        if tensors_need_grad(predicted_coordinates, true_pair_distances) or is_tracing(predicted_coordinates)
        else _smooth_lddt_loss_sparse_forward_impl
    )
    loss, _indices = forward(predicted_coordinates, pair_source, true_pair_distances, compiled)
    return loss


def triton_smooth_lddt_loss_sparse_coordinates(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    pair_indices: Tensor,
) -> Tensor:
    loss, _true_pair_distances = _smooth_lddt_loss_sparse_coordinates_forward(
        predicted_coordinates, true_coordinates, pair_indices
    )
    return loss


@torch.library.custom_op("oops::_smooth_lddt_loss_dense_forward", mutates_args=(), device_types="cuda")
def _smooth_lddt_loss_dense_forward(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return backend._dense_forward(
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        nucleic_acid_cutoff,
        other_cutoff,
        multiplicity,
        per_sample,
        return_pair_weights,
        return_pair_counts,
    )


@torch.library.register_fake(_smooth_lddt_loss_dense_forward)
def _smooth_lddt_loss_dense_forward_fake(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del true_coordinates, is_nucleotide, coordinates_mask, nucleic_acid_cutoff, other_cutoff, multiplicity
    batch, atoms = predicted_coordinates.shape[:2]
    loss_shape = (batch,) if per_sample else ()
    accum_rows = batch if return_pair_weights else batch * torch.sym_min(atoms, 1)
    count_rows = batch if return_pair_counts else 0
    return (
        torch.empty(loss_shape, device=predicted_coordinates.device, dtype=torch.float32),
        torch.empty((accum_rows, 2), device=predicted_coordinates.device, dtype=torch.float32),
        torch.empty((count_rows,), device=predicted_coordinates.device, dtype=torch.int64),
    )


_DENSE_LOSS_BACKWARD_SCHEMA = (
    "(Tensor grad_out, Tensor predicted_coordinates, Tensor true_coordinates, Tensor is_nucleotide, "
    "Tensor coordinates_mask, Tensor accum, float nucleic_acid_cutoff, float other_cutoff, int multiplicity, "
    "bool need_grad_predicted, bool need_grad_true, bool need_grad_coordinates_mask) "
    "-> (Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_smooth_lddt_loss_dense_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_DENSE_LOSS_BACKWARD_SCHEMA,
)
def _smooth_lddt_loss_dense_backward(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    accum: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    need_grad_predicted: bool,
    need_grad_true: bool,
    need_grad_coordinates_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    return generic._run_smooth_lddt_loss_dense_backward(
        grad_out,
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        accum,
        nucleic_acid_cutoff,
        other_cutoff,
        need_grad_predicted,
        need_grad_true,
        need_grad_coordinates_mask,
        multiplicity=multiplicity,
    )


@torch.library.register_fake(_smooth_lddt_loss_dense_backward)
def _smooth_lddt_loss_dense_backward_fake(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    accum: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    multiplicity: int,
    need_grad_predicted: bool,
    need_grad_true: bool,
    need_grad_coordinates_mask: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del grad_out, is_nucleotide, accum, nucleic_acid_cutoff, other_cutoff, multiplicity
    return (
        (
            torch.empty(
                predicted_coordinates.shape, device=predicted_coordinates.device, dtype=predicted_coordinates.dtype
            )
            if need_grad_predicted
            else None
        ),
        (
            torch.empty(true_coordinates.shape, device=true_coordinates.device, dtype=true_coordinates.dtype)
            if need_grad_true
            else None
        ),
        (
            torch.empty(coordinates_mask.shape, device=coordinates_mask.device, dtype=coordinates_mask.dtype)
            if need_grad_coordinates_mask
            else None
        ),
    )


def _smooth_lddt_loss_dense_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, float, float, int, bool, bool, bool],
    output: tuple[Tensor, Tensor, Tensor],
) -> None:
    (
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        nucleic_acid_cutoff,
        other_cutoff,
        multiplicity,
        _per_sample,
        _return_pair_weights,
        _return_pair_counts,
    ) = inputs
    _loss, accum, counts = output
    ctx.mark_non_differentiable(accum, counts)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, accum)
    ctx.opaque_backward = is_tracing(predicted_coordinates) or functorch_transforms_active()
    if not ctx.opaque_backward:
        ctx.backward_plan = (
            generic._resolve_smooth_lddt_dense_backward_plan(predicted_coordinates)
            if predicted_coordinates.numel()
            else None
        )
    ctx.nucleic_acid_cutoff = nucleic_acid_cutoff
    ctx.other_cutoff = other_cutoff
    ctx.multiplicity = multiplicity


def _smooth_lddt_loss_dense_forward_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_accum: Tensor | None,
    grad_counts: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, None, Tensor | None, None, None, None, None, None, None]:
    del grad_accum, grad_counts
    if grad_out is None:
        return None, None, None, None, None, None, None, None, None, None
    predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, accum = ctx.saved_tensors
    need_grad_predicted, need_grad_true, _need_grad_is_nucleotide, need_grad_coordinates_mask = ctx.needs_input_grad[:4]
    if ctx.opaque_backward:
        grad_predicted, grad_true, grad_coordinates_mask = _smooth_lddt_loss_dense_backward(
            grad_out,
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            accum,
            ctx.nucleic_acid_cutoff,
            ctx.other_cutoff,
            ctx.multiplicity,
            need_grad_predicted,
            need_grad_true,
            need_grad_coordinates_mask,
        )
    else:
        grad_predicted, grad_true, grad_coordinates_mask = generic._run_smooth_lddt_loss_dense_backward(
            grad_out,
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            accum,
            ctx.nucleic_acid_cutoff,
            ctx.other_cutoff,
            need_grad_predicted,
            need_grad_true,
            need_grad_coordinates_mask,
            ctx.backward_plan,
            multiplicity=ctx.multiplicity,
        )
    return grad_predicted, grad_true, None, grad_coordinates_mask, None, None, None, None, None, None


torch.library.register_autograd(
    _smooth_lddt_loss_dense_forward,
    _smooth_lddt_loss_dense_forward_autograd_backward,
    setup_context=_smooth_lddt_loss_dense_forward_setup_context,
)


_DENSE_LOSS_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smooth_lddt_loss_dense_forward", "_smooth_lddt_loss_dense_backward"):
    _DENSE_LOSS_NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _pair_distance_shape(coordinates: Tensor, pair_indices: Tensor) -> tuple[int, ...]:
    pairs = pair_indices.shape[0] if pair_indices.dim() == 2 else pair_indices.shape[0] // 2
    return (pairs,) if coordinates.dim() == 2 else (coordinates.shape[0], pairs)


@torch.library.custom_op("oops::_smooth_lddt_strided_pair_distances_forward", mutates_args=(), device_types="cuda")
def _smooth_lddt_pair_distances_forward(coordinates: Tensor, pair_indices: Tensor) -> Tensor:
    return generic._run_pair_distances(coordinates, pair_indices)


@torch.library.register_fake(_smooth_lddt_pair_distances_forward)
def _smooth_lddt_pair_distances_forward_fake(coordinates: Tensor, pair_indices: Tensor) -> Tensor:
    return torch.empty(_pair_distance_shape(coordinates, pair_indices), device=coordinates.device, dtype=torch.float32)


@torch.library.custom_op("oops::_smooth_lddt_strided_pair_distances_backward", mutates_args=(), device_types="cuda")
def _smooth_lddt_pair_distances_backward(grad_out: Tensor, coordinates: Tensor, pair_indices: Tensor) -> Tensor:
    if grad_out.numel() == 0:
        return torch.zeros((1,) * coordinates.ndim, device=coordinates.device, dtype=coordinates.dtype)
    return backend._pair_distance_backward(grad_out, coordinates, pair_indices)


@torch.library.register_fake(_smooth_lddt_pair_distances_backward)
def _smooth_lddt_pair_distances_backward_fake(grad_out: Tensor, coordinates: Tensor, pair_indices: Tensor) -> Tensor:
    del pair_indices
    shape = compact_shape(coordinates.shape, torch.sym_min(1, grad_out.numel()))
    return torch.empty(shape, device=coordinates.device, dtype=coordinates.dtype)


def _smooth_lddt_pair_distances_forward_setup_context(ctx, inputs: tuple[Tensor, Tensor], output: Tensor) -> None:
    coordinates, pair_indices = inputs
    ctx.coordinate_shape = coordinates.shape
    ctx.live = torch.sym_min(1, output.numel())
    live = statically_known_true(ctx.live == 1)
    if not live:
        # Keep the original version counters without saving values for empty output.
        coordinates, pair_indices = (
            torch.ops.aten.slice.Tensor(operand.detach(), 0, 0, ctx.live * operand.shape[0])
            for operand in (coordinates, pair_indices)
        )
    ctx.save_for_backward(coordinates, pair_indices)
    ctx.direct_backward = live and not is_tracing(coordinates) and not functorch_transforms_active()
    if ctx.direct_backward:
        ctx.backward_plan = backend._pair_distance_backward_plan(coordinates, pair_indices)


def _smooth_lddt_pair_distances_forward_autograd_backward(ctx, grad_out: Tensor) -> tuple[Tensor, None]:
    coordinates, pair_indices = ctx.saved_tensors
    if ctx.direct_backward:
        grad_coordinates = backend._pair_distance_backward(grad_out, coordinates, pair_indices, ctx.backward_plan)
    else:
        grad_coordinates = _smooth_lddt_pair_distances_backward(grad_out, coordinates, pair_indices)
        if not statically_known_true(ctx.live == 1):
            grad_coordinates = restore_compact_view(grad_coordinates, ctx.coordinate_shape, ctx.live)
    return grad_coordinates, None


torch.library.register_autograd(
    _smooth_lddt_pair_distances_forward,
    _smooth_lddt_pair_distances_forward_autograd_backward,
    setup_context=_smooth_lddt_pair_distances_forward_setup_context,
)

_PAIR_DISTANCE_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smooth_lddt_strided_pair_distances_forward", "_smooth_lddt_strided_pair_distances_backward"):
    _PAIR_DISTANCE_NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _fake_loss_gradient(value: Tensor, needed: bool, live: int) -> Tensor | None:
    if not needed:
        return None
    return torch.empty(compact_shape(value.shape, live), device=value.device, dtype=value.dtype)


def _sparse_loss_activity(predicted_coordinates: Tensor, pair_indices: Tensor) -> int:
    return torch.sym_min(1, predicted_coordinates.numel()) * torch.sym_min(1, pair_indices.numel())


@torch.library.custom_op("oops::_smooth_lddt_mask_forward", mutates_args=(), device_types="cuda")
def _smooth_lddt_loss_mask_forward(
    predicted_coordinates: Tensor, true_coordinates: Tensor, lddt_mask: Tensor
) -> tuple[Tensor, Tensor]:
    return backend._mask_forward(
        predicted_coordinates,
        true_coordinates,
        lddt_mask,
    )


@torch.library.register_fake(_smooth_lddt_loss_mask_forward)
def _smooth_lddt_loss_mask_forward_fake(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    lddt_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    del true_coordinates, lddt_mask
    return (
        torch.empty((), device=predicted_coordinates.device, dtype=torch.float32),
        torch.empty((1, 2), device=predicted_coordinates.device, dtype=torch.float32),
    )


_MASK_LOSS_BACKWARD_SCHEMA = (
    "(Tensor grad_out, Tensor predicted_coordinates, Tensor true_coordinates, Tensor lddt_mask, Tensor accum, "
    "bool need_grad_predicted, bool need_grad_true) -> (Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_smooth_lddt_mask_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_MASK_LOSS_BACKWARD_SCHEMA,
)
def _smooth_lddt_loss_mask_backward(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    lddt_mask: Tensor,
    accum: Tensor,
    need_grad_predicted: bool,
    need_grad_true: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return backend._mask_backward(
        grad_out,
        predicted_coordinates,
        true_coordinates,
        lddt_mask,
        accum,
        need_grad_predicted,
        need_grad_true,
    )


@torch.library.register_fake(_smooth_lddt_loss_mask_backward)
def _smooth_lddt_loss_mask_backward_fake(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    lddt_mask: Tensor,
    accum: Tensor,
    need_grad_predicted: bool,
    need_grad_true: bool,
) -> tuple[Tensor | None, Tensor | None]:
    del grad_out, lddt_mask, accum
    live = torch.sym_min(1, predicted_coordinates.numel())
    return (
        _fake_loss_gradient(predicted_coordinates, need_grad_predicted, live),
        _fake_loss_gradient(true_coordinates, need_grad_true, live),
    )


def _smooth_lddt_loss_mask_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor],
    output: tuple[Tensor, Tensor],
) -> None:
    predicted_coordinates, true_coordinates, lddt_mask = inputs
    _loss, accum = output
    ctx.mark_non_differentiable(accum)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(predicted_coordinates, true_coordinates, lddt_mask, accum)
    ctx.direct_backward = not is_tracing(predicted_coordinates) and not functorch_transforms_active()
    if ctx.direct_backward:
        ctx.backward_plan = backend._mask_backward_plan(predicted_coordinates, true_coordinates)


def _smooth_lddt_loss_mask_forward_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_accum: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, None]:
    del grad_accum
    if grad_out is None:
        return None, None, None
    predicted_coordinates, true_coordinates, lddt_mask, accum = ctx.saved_tensors
    need_grad_predicted, need_grad_true = ctx.needs_input_grad[:2]
    if ctx.direct_backward:
        grad_predicted, grad_true = backend._mask_backward(
            grad_out,
            predicted_coordinates,
            true_coordinates,
            lddt_mask,
            accum,
            need_grad_predicted,
            need_grad_true,
            ctx.backward_plan,
        )
    else:
        grad_predicted, grad_true = _smooth_lddt_loss_mask_backward(
            grad_out,
            predicted_coordinates,
            true_coordinates,
            lddt_mask,
            accum,
            need_grad_predicted,
            need_grad_true,
        )
    grad_predicted, grad_true = restore_compact_gradients(
        (grad_predicted, grad_true),
        (predicted_coordinates, true_coordinates),
        torch.sym_min(1, predicted_coordinates.numel()),
    )
    return grad_predicted, grad_true, None


torch.library.register_autograd(
    _smooth_lddt_loss_mask_forward,
    _smooth_lddt_loss_mask_forward_autograd_backward,
    setup_context=_smooth_lddt_loss_mask_forward_setup_context,
)


def _smooth_lddt_loss_sparse_forward_impl(
    predicted_coordinates: Tensor,
    pair_source: Tensor,
    true_pair_distances: Tensor,
    compiled: bool,
) -> tuple[Tensor, Tensor | None]:
    selected = (
        _prepare_mask_distance_indices(
            pair_source, true_pair_distances.shape[-1], predicted_coordinates.numel() == 0, compiled
        )
        if pair_source.dtype == torch.bool
        else None
    )
    pair_indices = pair_source if selected is None else selected
    return backend._sparse_forward(predicted_coordinates, pair_indices, true_pair_distances), selected


_smooth_lddt_loss_sparse_forward = torch.library.custom_op(
    "oops::_smooth_lddt_sparse_distances_forward",
    _smooth_lddt_loss_sparse_forward_impl,
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor predicted_coordinates, Tensor pair_source, Tensor true_pair_distances, bool compiled)"
        " -> (Tensor, Tensor?)"
    ),
)


@torch.library.register_fake(_smooth_lddt_loss_sparse_forward)
def _smooth_lddt_loss_sparse_forward_fake(
    predicted_coordinates: Tensor,
    pair_source: Tensor,
    true_pair_distances: Tensor,
    compiled: bool,
) -> tuple[Tensor, Tensor | None]:
    loss = torch.empty((), device=predicted_coordinates.device, dtype=torch.float32)
    if pair_source.dtype != torch.bool:
        return loss, None
    pairs = true_pair_distances.shape[-1] * torch.sym_min(1, predicted_coordinates.numel())
    return loss, torch.empty((pairs, 2), device=pair_source.device, dtype=torch.int64)


_SPARSE_LOSS_BACKWARD_SCHEMA = (
    "(Tensor grad_out, Tensor predicted_coordinates, Tensor pair_indices, Tensor true_pair_distances, "
    "Tensor? true_coordinates, bool need_predicted, bool need_truth) -> (Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_smooth_lddt_sparse_loss_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_SPARSE_LOSS_BACKWARD_SCHEMA,
)
def _smooth_lddt_loss_sparse_backward(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    true_coordinates: Tensor | None,
    need_predicted: bool,
    need_truth: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return backend._sparse_backward(
        grad_out,
        predicted_coordinates,
        pair_indices,
        true_pair_distances,
        true_coordinates,
        need_predicted,
        need_truth,
    )


@torch.library.register_fake(_smooth_lddt_loss_sparse_backward)
def _smooth_lddt_loss_sparse_backward_fake(
    grad_out: Tensor,
    predicted_coordinates: Tensor,
    pair_indices: Tensor,
    true_pair_distances: Tensor,
    true_coordinates: Tensor | None,
    need_predicted: bool,
    need_truth: bool,
) -> tuple[Tensor | None, Tensor | None]:
    del grad_out
    live = _sparse_loss_activity(predicted_coordinates, pair_indices)
    truth = true_pair_distances if true_coordinates is None else true_coordinates
    return (
        _fake_loss_gradient(predicted_coordinates, need_predicted, live),
        _fake_loss_gradient(truth, need_truth, live),
    )


def _smooth_lddt_loss_sparse_forward_setup_context(
    ctx, inputs: tuple[Tensor, Tensor, Tensor, bool], output: tuple[Tensor, Tensor | None]
) -> None:
    predicted_coordinates, pair_source, true_pair_distances, _compiled = inputs
    _loss, selected = output
    if selected is not None:
        ctx.mark_non_differentiable(selected)
    ctx.set_materialize_grads(False)
    pair_indices = pair_source if selected is None else selected
    ctx.save_for_backward(predicted_coordinates, pair_indices, true_pair_distances)
    ctx.direct_backward = not is_tracing(predicted_coordinates) and not functorch_transforms_active()
    if ctx.direct_backward:
        ctx.backward_plan = backend._sparse_backward_plan(predicted_coordinates, pair_indices, true_pair_distances)


def _smooth_lddt_loss_sparse_forward_autograd_backward(
    ctx,
    grad_out: Tensor | None,
    grad_selected: Tensor | None,
) -> tuple[Tensor | None, None, Tensor | None, None]:
    if grad_out is None:
        return None, None, None, None
    predicted_coordinates, pair_indices, true_pair_distances = ctx.saved_tensors
    if ctx.direct_backward:
        grad_predicted, grad_true_pair_distances = backend._sparse_backward(
            grad_out,
            predicted_coordinates,
            pair_indices,
            true_pair_distances,
            None,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
            ctx.backward_plan,
        )
    else:
        grad_predicted, grad_true_pair_distances = _smooth_lddt_loss_sparse_backward(
            grad_out,
            predicted_coordinates,
            pair_indices,
            true_pair_distances,
            None,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
        )
    grad_predicted, grad_true_pair_distances = restore_compact_gradients(
        (grad_predicted, grad_true_pair_distances),
        (predicted_coordinates, true_pair_distances),
        _sparse_loss_activity(predicted_coordinates, pair_indices),
    )
    return grad_predicted, None, grad_true_pair_distances, None


torch.library.register_autograd(
    _smooth_lddt_loss_sparse_forward,
    _smooth_lddt_loss_sparse_forward_autograd_backward,
    setup_context=_smooth_lddt_loss_sparse_forward_setup_context,
)


@torch.library.custom_op("oops::_smooth_lddt_sparse_coordinates_forward", mutates_args=(), device_types="cuda")
def _smooth_lddt_loss_sparse_coordinates_forward(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    pair_indices: Tensor,
) -> tuple[Tensor, Tensor]:
    return backend._sparse_coordinates_forward(
        predicted_coordinates,
        true_coordinates,
        pair_indices,
    )


@torch.library.register_fake(_smooth_lddt_loss_sparse_coordinates_forward)
def _smooth_lddt_loss_sparse_coordinates_forward_fake(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    pair_indices: Tensor,
) -> tuple[Tensor, Tensor]:
    shape = backend._sparse_truth_distance_shape(predicted_coordinates, true_coordinates, pair_indices)
    return (
        torch.empty((), device=predicted_coordinates.device, dtype=torch.float32),
        torch.empty(shape, device=true_coordinates.device, dtype=torch.float32),
    )


def _smooth_lddt_loss_sparse_coordinates_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor],
    output: tuple[Tensor, Tensor],
) -> None:
    predicted_coordinates, true_coordinates, pair_indices = inputs
    _loss, true_pair_distances = output
    ctx.mark_non_differentiable(true_pair_distances)
    ctx.set_materialize_grads(False)
    saved_truth = true_coordinates if ctx.needs_input_grad[1] else None
    ctx.save_for_backward(predicted_coordinates, saved_truth, pair_indices, true_pair_distances)


def _smooth_lddt_loss_sparse_coordinates_forward_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_true_pair_distances: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, None]:
    del grad_true_pair_distances
    if grad_out is None:
        return None, None, None
    predicted_coordinates, true_coordinates, pair_indices, true_pair_distances = ctx.saved_tensors
    grad_predicted, grad_true = _smooth_lddt_loss_sparse_backward(
        grad_out,
        predicted_coordinates,
        pair_indices,
        true_pair_distances,
        true_coordinates,
        ctx.needs_input_grad[0],
        ctx.needs_input_grad[1],
    )
    grad_predicted, grad_true = restore_compact_gradients(
        (grad_predicted, grad_true),
        (predicted_coordinates, true_coordinates),
        _sparse_loss_activity(predicted_coordinates, pair_indices),
    )
    return grad_predicted, grad_true, None


torch.library.register_autograd(
    _smooth_lddt_loss_sparse_coordinates_forward,
    _smooth_lddt_loss_sparse_coordinates_forward_autograd_backward,
    setup_context=_smooth_lddt_loss_sparse_coordinates_forward_setup_context,
)

_SPARSE_LOSS_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_smooth_lddt_mask_forward",
    "_smooth_lddt_mask_backward",
    "_smooth_lddt_sparse_distances_forward",
    "_smooth_lddt_sparse_coordinates_forward",
    "_smooth_lddt_sparse_loss_backward",
):
    _SPARSE_LOSS_NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
