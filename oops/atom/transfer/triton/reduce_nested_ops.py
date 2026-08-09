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
    empty_contiguous,
    functorch_transforms_active,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from .. import native
from . import reduce_generic
from .broadcast_ops import triton_token_to_atom_broadcast_nested


@torch.library.custom_op(
    "oops::_nested_atom_to_token_reduce_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor atom_view, Tensor? mask_view, Tensor mapping_view, Tensor atom_offsets, Tensor token_offsets, "
        "Tensor? validation, SymInt total_atoms, SymInt total_tokens, SymInt samples, SymInt mask_samples, "
        "SymInt atom_rect_points, SymInt map_rect_points, SymInt mask_rect_points, "
        "float denominator_offset, bool normalize, bool save_counts, bool save_numerators) "
        "-> (Tensor, Tensor, Tensor)"
    ),
)
def _nested_atom_to_token_reduce_cuda(
    atom_view: Tensor,
    mask_view: Tensor | None,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    validation: Tensor | None,
    total_atoms: int,
    total_tokens: int,
    samples: int,
    mask_samples: int,
    atom_rect_points: int,
    map_rect_points: int,
    mask_rect_points: int,
    denominator_offset: float,
    normalize: bool,
    save_counts: bool,
    save_numerators: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del validation
    return reduce_generic._run_nested_indexed_forward(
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
        denominator_offset,
        normalize,
        save_counts,
        save_numerators,
    )


@_nested_atom_to_token_reduce_cuda.register_fake
def _nested_atom_to_token_reduce_cuda_fake(
    atom_view,
    mask_view,
    mapping_view,
    atom_offsets,
    token_offsets,
    validation,
    total_atoms,
    total_tokens,
    samples,
    mask_samples,
    atom_rect_points,
    map_rect_points,
    mask_rect_points,
    denominator_offset,
    normalize,
    save_counts,
    save_numerators,
):
    del (
        mapping_view,
        atom_offsets,
        token_offsets,
        validation,
        total_atoms,
        mask_samples,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        denominator_offset,
        normalize,
    )
    channels = atom_view.shape[-1]
    sample_count = torch.sym_max(samples, 1)
    segment_rows = total_tokens * sample_count
    double = reduce_generic._work_double_for_indexed(atom_view, mask_view)
    work_dtype = torch.float64 if double else torch.float32
    out_shape = (total_tokens, channels) if samples == 0 else (total_tokens, samples, channels)
    return (
        empty_contiguous(out_shape, device=atom_view.device, dtype=atom_view.dtype),
        empty_contiguous((segment_rows if save_counts else 0,), device=atom_view.device, dtype=work_dtype),
        empty_contiguous(
            (segment_rows if save_numerators else 0, channels if save_numerators else 0),
            device=atom_view.device,
            dtype=work_dtype,
        ),
    )


@torch.library.custom_op(
    "oops::_nested_atom_to_token_reduce_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor? atom_view, Tensor? mask_view, Tensor mapping_view, "
        "Tensor atom_offsets, Tensor token_offsets, Tensor? counts, Tensor? numerators, "
        "SymInt total_atoms, SymInt samples, SymInt mask_samples, "
        "SymInt atom_rect_points, SymInt map_rect_points, SymInt mask_rect_points, "
        "float denominator_offset, bool normalize, bool need_atom, bool need_mask) -> (Tensor?, Tensor?)"
    ),
)
def _nested_atom_to_token_reduce_backward_cuda(
    upstream: Tensor,
    atom_view: Tensor | None,
    mask_view: Tensor | None,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    counts: Tensor | None,
    numerators: Tensor | None,
    total_atoms: int,
    samples: int,
    mask_samples: int,
    atom_rect_points: int,
    map_rect_points: int,
    mask_rect_points: int,
    denominator_offset: float,
    normalize: bool,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return reduce_generic._run_nested_indexed_backward(
        upstream,
        atom_view,
        mask_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        counts,
        numerators,
        total_atoms,
        samples,
        mask_samples,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        denominator_offset,
        normalize,
        need_atom,
        need_mask,
    )


@_nested_atom_to_token_reduce_backward_cuda.register_fake
def _nested_atom_to_token_reduce_backward_cuda_fake(
    upstream,
    atom_view,
    mask_view,
    mapping_view,
    atom_offsets,
    token_offsets,
    counts,
    numerators,
    total_atoms,
    samples,
    mask_samples,
    atom_rect_points,
    map_rect_points,
    mask_rect_points,
    denominator_offset,
    normalize,
    need_atom,
    need_mask,
):
    del (
        atom_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        counts,
        numerators,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        denominator_offset,
        normalize,
    )
    channels = upstream.shape[-1]
    grad_atom_shape = (total_atoms, channels) if samples == 0 else (total_atoms, samples, channels)
    grad_mask_shape = (total_atoms,) if mask_samples == 0 else (total_atoms, mask_samples)
    return (
        empty_contiguous(grad_atom_shape, device=upstream.device, dtype=upstream.dtype) if need_atom else None,
        (
            empty_contiguous(grad_mask_shape, device=upstream.device, dtype=mask_view.dtype)
            if need_mask and mask_view is not None
            else None
        ),
    )


def _nested_reduce_setup_context(ctx, inputs, output):
    (
        atom_view,
        mask_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        _validation,
        total_atoms,
        _total_tokens,
        samples,
        mask_samples,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        denominator_offset,
        normalize,
        save_counts,
        save_numerators,
    ) = inputs
    _, counts, numerators = output
    ctx.mark_non_differentiable(counts, numerators)
    ctx.set_materialize_grads(False)
    need_atom = ctx.needs_input_grad[0]
    need_mask = mask_view is not None and mask_view.is_floating_point() and ctx.needs_input_grad[1]
    ctx.need_atom = need_atom
    ctx.need_mask = need_mask
    ctx.has_mask = mask_view is not None
    ctx.total_atoms = total_atoms
    ctx.samples = samples
    ctx.mask_samples = mask_samples
    ctx.atom_rect_points = atom_rect_points
    ctx.map_rect_points = map_rect_points
    ctx.mask_rect_points = mask_rect_points
    ctx.atom_view_shape = atom_view.shape
    ctx.mask_view_shape = None if mask_view is None else mask_view.shape
    ctx.mask_dtype = None if mask_view is None else mask_view.dtype
    ctx.denominator_offset = denominator_offset
    ctx.normalize = normalize
    ctx.empty_atoms = statically_known_true(atom_view.numel() == 0)
    if not ctx.empty_atoms and (need_atom or need_mask):
        ctx.save_for_backward(
            atom_view if need_mask else None,
            mask_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            counts if save_counts else None,
            numerators if save_numerators else None,
        )


def _nested_reduce_backward(ctx, upstream: Tensor | None, _grad_counts, _grad_nums):
    if upstream is None or not (ctx.need_atom or ctx.need_mask):
        return (None,) * 17
    if ctx.empty_atoms or statically_known_true(upstream.numel() == 0):
        if torch.is_grad_enabled():
            grad_atom = zeros_with_dependency(upstream, ctx.atom_view_shape, compact=True) if ctx.need_atom else None
            grad_mask = (
                zeros_with_dependency(upstream, ctx.mask_view_shape, compact=True).to(ctx.mask_dtype)
                if ctx.need_mask
                else None
            )
        else:
            grad_atom = (
                torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.atom_view_shape)
                if ctx.need_atom
                else None
            )
            grad_mask = (
                torch.zeros((), device=upstream.device, dtype=ctx.mask_dtype).expand(ctx.mask_view_shape)
                if ctx.need_mask
                else None
            )
        return (grad_atom, grad_mask) + (None,) * 15

    atom_view, mask_view, mapping_view, atom_offsets, token_offsets, counts, numerators = ctx.saved_tensors
    if not ctx.normalize and not ctx.has_mask:
        grad_atom = None
        if ctx.need_atom:
            grad_atom = triton_token_to_atom_broadcast_nested(
                upstream,
                mapping_view,
                atom_offsets,
                token_offsets,
                ctx.total_atoms,
                ctx.samples,
                0,
                ctx.map_rect_points,
            )
            if ctx.atom_rect_points > 0:
                grad_atom = grad_atom.reshape(ctx.atom_view_shape)
        return (grad_atom, None) + (None,) * 15

    if torch.is_grad_enabled():
        grad_atom, grad_mask = native._differentiable_nested_indexed_backward(
            upstream,
            atom_view,
            mask_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            counts,
            total_atoms=ctx.total_atoms,
            samples=ctx.samples,
            mask_samples=ctx.mask_samples,
            denominator_offset=ctx.denominator_offset,
            normalize=ctx.normalize,
            need_atom=ctx.need_atom,
            need_mask=ctx.need_mask,
        )
    elif plain_tensor_call(
        upstream, atom_view, mask_view, mapping_view, atom_offsets, token_offsets, counts, numerators
    ):
        grad_atom, grad_mask = reduce_generic._run_nested_indexed_backward(
            upstream,
            atom_view,
            mask_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            counts,
            numerators,
            ctx.total_atoms,
            ctx.samples,
            ctx.mask_samples,
            ctx.atom_rect_points,
            ctx.map_rect_points,
            ctx.mask_rect_points,
            ctx.denominator_offset,
            ctx.normalize,
            ctx.need_atom,
            ctx.need_mask,
        )
    else:
        grad_atom, grad_mask = _nested_atom_to_token_reduce_backward_cuda(
            upstream,
            atom_view,
            mask_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            counts,
            numerators,
            ctx.total_atoms,
            ctx.samples,
            ctx.mask_samples,
            ctx.atom_rect_points,
            ctx.map_rect_points,
            ctx.mask_rect_points,
            ctx.denominator_offset,
            ctx.normalize,
            ctx.need_atom,
            ctx.need_mask,
        )
    if grad_atom is not None and ctx.atom_rect_points > 0:
        grad_atom = grad_atom.reshape(ctx.atom_view_shape)
    if grad_mask is not None and ctx.mask_rect_points > 0:
        grad_mask = grad_mask.reshape(ctx.mask_view_shape)
    return (grad_atom, grad_mask) + (None,) * 15


torch.library.register_autograd(
    _nested_atom_to_token_reduce_cuda,
    _nested_reduce_backward,
    setup_context=_nested_reduce_setup_context,
)


def triton_atom_to_token_reduce_nested(
    atom_view: Tensor,
    mask_view: Tensor | None,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    total_atoms: int,
    total_tokens: int,
    samples: int,
    mask_samples: int,
    atom_rect_points: int,
    map_rect_points: int,
    mask_rect_points: int,
    denominator_offset: float,
    normalize: bool,
    validation: Tensor | None = None,
) -> Tensor:
    transforms = functorch_transforms_active()
    requires_grad = needs_grad(atom_view, mask_view) or transforms
    need_mask_grad = (
        requires_grad
        and mask_view is not None
        and mask_view.is_floating_point()
        and (mask_view.requires_grad or transforms)
    )
    save_counts = normalize and requires_grad
    save_numerators = normalize and need_mask_grad
    if plain_tensor_call(atom_view, mask_view, mapping_view, atom_offsets, token_offsets) and not requires_grad:
        return reduce_generic._run_nested_indexed_forward(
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
            False,
            False,
        )[0]
    return _nested_atom_to_token_reduce_cuda(
        atom_view,
        mask_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        validation,
        total_atoms,
        total_tokens,
        samples,
        mask_samples,
        atom_rect_points,
        map_rect_points,
        mask_rect_points,
        float(denominator_offset),
        normalize,
        save_counts,
        save_numerators,
    )[0]


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_nested_atom_to_token_reduce_cuda",
    "_nested_atom_to_token_reduce_backward_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
