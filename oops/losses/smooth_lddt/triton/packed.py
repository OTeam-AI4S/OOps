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

from itertools import pairwise

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    cuda_device_caps,
    cuda_device_context,
    is_tracing,
    needs_grad,
)
from oops.runtime.capture import copy_captured_metadata
from oops.runtime.cuda import launch_program_tiles
from oops.runtime.operands import restore_compact_view
from oops.runtime.validation import validate_cpu_packed_offsets

from . import generic, kernel
from .profiles import _resolve_dense_plan

_OPERATOR = "smooth_lddt_loss"


def _packed_stride(value: Tensor) -> tuple[int, ...]:
    atom_stride, *tail = value.stride()
    sample_stride = 0 if value.ndim == 1 or value.shape[1] == 1 else tail[0]
    return sample_stride, atom_stride, *tail[1:]


def _operand_layout(
    predicted: Tensor, true: Tensor, nucleotide: Tensor, weights: Tensor
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], tuple[bool, ...]]:
    strides = tuple(_packed_stride(value) for value in (predicted, true, nucleotide, weights))
    negative = predicted.is_neg(), true.is_neg(), weights.is_neg()
    return strides, (1, 1, 1), negative


def _copy_geometry(table: Tensor, device: torch.device) -> Tensor:
    if torch.cuda.is_current_stream_capturing():
        return copy_captured_metadata(table, device)
    return table.to(device=device, non_blocking=True, memory_format=torch.contiguous_format)


def _run_forward(
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    true_offsets: Tensor,
    nucleotide_offsets: Tensor,
    weight_offsets: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    total_atoms, samples, _ = predicted.shape
    validate_cpu_packed_offsets(_OPERATOR, atom_offsets, total_atoms, operand="predicted_coordinates")
    for name, offsets in (
        ("true_coordinates", true_offsets),
        ("is_nucleotide", nucleotide_offsets),
        ("coordinates_mask", weight_offsets),
    ):
        if offsets is not atom_offsets and not torch.equal(offsets, atom_offsets):
            raise ValueError(f"{_OPERATOR} {name} atom lengths must match predicted_coordinates")

    structures = atom_offsets.numel() - 1
    batch = structures * samples
    device = predicted.device
    loss_shape = (structures, samples) if per_sample else ()
    if not total_atoms or not samples:
        return (
            torch.ones(loss_shape, device=device, dtype=torch.float32),
            torch.zeros((batch if return_pair_weights else 0, 2), device=device, dtype=torch.float32),
            torch.zeros((batch if return_pair_counts else 0,), device=device, dtype=torch.int64),
        )

    offset_values = atom_offsets.tolist()
    lengths = [end - start for start, end in pairwise(offset_values)]
    target = cuda_device_caps(device)
    problem = generic._make_dense_problem(batch, max(lengths), predicted.dtype, target)
    plan = _resolve_dense_plan(problem, target=target, forward=True)
    layouts = _operand_layout(predicted, true, nucleotide, weights)
    with cuda_device_context(device):
        device_offsets = _copy_geometry(atom_offsets, device)
        accum, groups_buffer, groups, group_counts = generic._accumulate_dense(
            predicted,
            true,
            nucleotide,
            weights,
            plan,
            nucleic_acid_cutoff,
            other_cutoff,
            1,
            packed_offsets=device_offsets,
            packed_samples=samples,
            packed_layout=layouts,
            return_pair_counts=return_pair_counts,
        )
        out, counts = generic._finalize_loss(
            accum,
            groups_buffer,
            groups,
            loss_shape,
            plan,
            group_counts=group_counts,
            return_pair_counts=return_pair_counts,
        )
        return out, accum, counts


@torch.library.custom_op("oops::_smooth_lddt_loss_packed_forward", mutates_args=(), device_types="cuda")
def _forward(
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    true_offsets: Tensor,
    nucleotide_offsets: Tensor,
    weight_offsets: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return _run_forward(
        predicted,
        true,
        nucleotide,
        weights,
        atom_offsets,
        true_offsets,
        nucleotide_offsets,
        weight_offsets,
        nucleic_acid_cutoff,
        other_cutoff,
        per_sample,
        return_pair_weights,
        return_pair_counts,
    )


@_forward.register_fake
def _forward_fake(
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    true_offsets: Tensor,
    nucleotide_offsets: Tensor,
    weight_offsets: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    structures = atom_offsets.shape[0] - 1
    atoms, samples, _ = predicted.shape
    loss_shape = (structures, samples) if per_sample else ()
    stats_rows = structures * samples * (1 if return_pair_weights else torch.sym_min(atoms, 1))
    count_rows = structures * samples if return_pair_counts else 0
    return (
        torch.empty(loss_shape, device=predicted.device, dtype=torch.float32),
        torch.empty((stats_rows, 2), device=predicted.device, dtype=torch.float32),
        torch.empty((count_rows,), device=predicted.device, dtype=torch.int64),
    )


def _gradient_buffer(value: Tensor, live: int, needed: bool) -> Tensor | None:
    if not needed:
        return None
    return torch.zeros(compact_shape(value.shape, live), device=value.device, dtype=value.dtype)


@torch.library.custom_op(
    "oops::_smooth_lddt_loss_packed_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor grad_out, Tensor predicted, Tensor true, Tensor nucleotide, Tensor weights, "
        "Tensor atom_offsets, Tensor accum, float nucleic_acid_cutoff, float other_cutoff, "
        "bool need_predicted, bool need_true, bool need_weights) -> (Tensor?, Tensor?, Tensor?)"
    ),
)
def _backward(
    upstream: Tensor,
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    accum: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    need_predicted: bool,
    need_true: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    total_atoms, samples, _ = predicted.shape
    device = predicted.device
    if not total_atoms or not samples:
        live = min(samples, 1)
        return (
            _gradient_buffer(predicted, live, need_predicted),
            _gradient_buffer(true, live, need_true),
            _gradient_buffer(weights, live, need_weights),
        )

    structures = atom_offsets.numel() - 1
    batch = structures * samples
    shared_true = true.shape[1] != samples
    shared_weights = samples > 1 and (weights.ndim == 1 or weights.shape[1] == 1)
    grad_predicted = torch.empty(predicted.shape, device=device, dtype=predicted.dtype) if need_predicted else None
    grad_true = torch.empty(true.shape, device=device, dtype=true.dtype) if need_true else None
    grad_weights = torch.empty(weights.shape, device=device, dtype=weights.dtype) if need_weights else None

    offsets = atom_offsets.tolist()
    atoms = max(end - start for start, end in pairwise(offsets))
    target = cuda_device_caps(device)
    plan = _resolve_dense_plan(generic._make_dense_problem(batch, atoms, predicted.dtype, target), target=target)
    vector_upstream = upstream.ndim == 2
    with cuda_device_context(device):
        device_offsets = _copy_geometry(atom_offsets, device)
        launch_program_tiles(
            kernel._smooth_lddt_loss_backward,
            total_atoms,
            predicted,
            true,
            nucleotide,
            weights,
            accum.contiguous().resolve_neg(),
            upstream,
            grad_predicted if grad_predicted is not None else predicted,
            grad_true if grad_true is not None else true,
            grad_weights if grad_weights is not None else weights,
            0,
            batch,
            structures,
            samples,
            upstream.stride(1) if vector_upstream else None,
            upstream.is_neg(),
            *_operand_layout(predicted, true, nucleotide, weights),
            nucleic_acid_cutoff,
            other_cutoff,
            need_predicted,
            need_true,
            need_weights,
            shared_true,
            shared_weights,
            plan.config.row_block_atoms,
            packed_offsets=device_offsets,
            upstream_structure_stride=upstream.stride(0) if vector_upstream else None,
            num_warps=plan.config.num_warps,
        )
    return grad_predicted, grad_true, grad_weights


@_backward.register_fake
def _backward_fake(
    grad_out: Tensor,
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    accum: Tensor,
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    need_predicted: bool,
    need_true: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    live = torch.sym_min(predicted.shape[1], 1)
    return (
        _gradient_buffer(predicted, live, need_predicted),
        _gradient_buffer(true, live, need_true),
        _gradient_buffer(weights, live, need_weights),
    )


def _setup_context(ctx, inputs, output):
    predicted, true, nucleotide, weights, offsets, _, _, _, ctx.nucleic_acid_cutoff, ctx.other_cutoff, _, _, _ = inputs
    _, accum, counts = output
    ctx.mark_non_differentiable(accum, counts)
    ctx.set_materialize_grads(False)
    ctx.live = torch.sym_min(predicted.shape[1], 1)
    if not statically_known_true(ctx.live == 1):
        ctx.shapes = predicted.shape, true.shape, weights.shape
        if statically_known_true(ctx.live == 0):
            ctx.dtypes = predicted.dtype, true.dtype, weights.dtype
            return
        true, nucleotide, weights, offsets, accum = (
            torch.ops.aten.slice.Tensor(value, 0, 0, value.shape[0] * ctx.live)
            for value in (true, nucleotide, weights, offsets, accum)
        )
    ctx.save_for_backward(predicted, true, nucleotide, weights, offsets, accum)


def _autograd_backward(ctx, upstream, grad_accum, grad_counts):
    del grad_accum, grad_counts
    if upstream is None:
        return (None,) * 13
    need_predicted, need_true, _, need_weights = ctx.needs_input_grad[:4]
    if statically_known_true(ctx.live == 0):
        gradients = (
            torch.zeros((), device=upstream.device, dtype=dtype).expand(shape) if need else None
            for shape, dtype, need in zip(
                ctx.shapes, ctx.dtypes, (need_predicted, need_true, need_weights), strict=True
            )
        )
    else:
        predicted, true, nucleotide, weights, offsets, accum = ctx.saved_tensors
        gradients = _backward(
            upstream,
            predicted,
            true,
            nucleotide,
            weights,
            offsets,
            accum,
            ctx.nucleic_acid_cutoff,
            ctx.other_cutoff,
            need_predicted,
            need_true,
            need_weights,
        )
        if not statically_known_true(ctx.live == 1):
            gradients = (
                None if value is None else restore_compact_view(value, shape, ctx.live)
                for value, shape in zip(gradients, ctx.shapes, strict=True)
            )
    grad_predicted, grad_true, grad_weights = gradients
    return grad_predicted, grad_true, None, grad_weights, None, None, None, None, None, None, None, None, None


torch.library.register_autograd(_forward, _autograd_backward, setup_context=_setup_context)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smooth_lddt_loss_packed_forward", "_smooth_lddt_loss_packed_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def _triton_smooth_lddt_loss_packed(
    predicted: Tensor,
    true: Tensor,
    nucleotide: Tensor,
    weights: Tensor,
    atom_offsets: Tensor,
    other_offsets: list[Tensor],
    nucleic_acid_cutoff: float,
    other_cutoff: float,
    *,
    per_sample: bool,
    return_pair_weights: bool,
    return_pair_counts: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    run = _forward if needs_grad(predicted, true, weights) or is_tracing(predicted) else _run_forward
    true_offsets, nucleotide_offsets, weight_offsets = other_offsets
    loss, accum, counts = run(
        predicted,
        true,
        nucleotide,
        weights,
        atom_offsets,
        true_offsets,
        nucleotide_offsets,
        weight_offsets,
        nucleic_acid_cutoff,
        other_cutoff,
        per_sample,
        return_pair_weights,
        return_pair_counts,
    )
    if return_pair_counts:
        return loss, counts.reshape(atom_offsets.shape[0] - 1, predicted.shape[1])
    if return_pair_weights:
        return loss, accum[:, 1].reshape(atom_offsets.shape[0] - 1, predicted.shape[1])
    return loss
