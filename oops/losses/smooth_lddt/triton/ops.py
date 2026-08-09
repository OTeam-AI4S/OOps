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

from oops.runtime import cuda_device_caps_if_needed, functorch_transforms_active, is_compiling, is_external_fake
from oops.runtime import needs_grad as tensors_need_grad

from . import backend, generic
from .profiles import _dense_target_changes_plan, _resolve_dense_plan
from .schedule import SmoothLddtDenseProblem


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
) -> Tensor | tuple[Tensor, Tensor]:

    if (
        tensors_need_grad(predicted_coordinates, true_coordinates, coordinates_mask)
        or is_compiling()
        or is_external_fake(predicted_coordinates)
    ):
        loss, accum = _smooth_lddt_loss_dense_forward(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
            per_sample,
            return_pair_weights,
        )
    else:
        loss, accum = backend._dense_forward(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            float(nucleic_acid_cutoff),
            float(other_cutoff),
            multiplicity,
            per_sample,
            return_pair_weights,
        )
    if return_pair_weights:
        return loss, accum[:, 1]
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
) -> tuple[Tensor, Tensor]:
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
) -> tuple[Tensor, Tensor]:
    del true_coordinates, is_nucleotide, coordinates_mask, nucleic_acid_cutoff, other_cutoff, multiplicity
    batch, atoms = predicted_coordinates.shape[:2]
    loss_shape = (batch,) if per_sample else ()
    accum_rows = batch if return_pair_weights else batch * torch.sym_min(atoms, 1)
    return (
        torch.empty(loss_shape, device=predicted_coordinates.device, dtype=torch.float32),
        torch.empty((accum_rows, 2), device=predicted_coordinates.device, dtype=torch.float32),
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
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, float, float, int, bool, bool],
    output: tuple[Tensor, Tensor],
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
    ) = inputs
    _loss, accum = output
    ctx.mark_non_differentiable(accum)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, accum)
    ctx.opaque_backward = is_compiling() or is_external_fake(predicted_coordinates) or functorch_transforms_active()
    if not ctx.opaque_backward:
        ctx.backward_plan = None
        if predicted_coordinates.numel():
            problem = SmoothLddtDenseProblem(
                predicted_coordinates.shape[0], predicted_coordinates.shape[1], predicted_coordinates.dtype
            )
            target = cuda_device_caps_if_needed(predicted_coordinates.device, _dense_target_changes_plan(problem))
            ctx.backward_plan = _resolve_dense_plan(problem, target=target)
    ctx.nucleic_acid_cutoff = nucleic_acid_cutoff
    ctx.other_cutoff = other_cutoff
    ctx.multiplicity = multiplicity


def _smooth_lddt_loss_dense_forward_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_accum: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, None, Tensor | None, None, None, None, None, None]:
    del grad_accum
    if grad_out is None:
        return None, None, None, None, None, None, None, None, None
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
    return grad_predicted, grad_true, None, grad_coordinates_mask, None, None, None, None, None


torch.library.register_autograd(
    _smooth_lddt_loss_dense_forward,
    _smooth_lddt_loss_dense_forward_autograd_backward,
    setup_context=_smooth_lddt_loss_dense_forward_setup_context,
)


_DENSE_LOSS_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_smooth_lddt_loss_dense_forward", "_smooth_lddt_loss_dense_backward"):
    _DENSE_LOSS_NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
