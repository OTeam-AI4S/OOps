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
    is_compiling,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from .. import native
from . import reduce_generic
from .broadcast_ops import triton_token_to_atom_broadcast_dense


@torch.library.custom_op(
    "oops::_dense_atom_to_token_reduce_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor atom, Tensor? atom_mask, Tensor mapping, Tensor? sorted_offsets, Tensor? permutation, "
        "SymInt num_tokens, SymInt regular_width, SymInt mapping_batch_repeat, "
        "float denominator_offset, bool normalize, bool save_counts, bool save_numerators) "
        "-> (Tensor, Tensor, Tensor)"
    ),
)
def _dense_atom_to_token_reduce_cuda(
    atom: Tensor,
    atom_mask: Tensor | None,
    mapping: Tensor,
    sorted_offsets: Tensor | None,
    permutation: Tensor | None,
    num_tokens: int,
    regular_width: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
    save_counts: bool,
    save_numerators: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return reduce_generic._run_dense_indexed_forward(
        atom,
        atom_mask,
        mapping,
        sorted_offsets,
        permutation,
        num_tokens,
        regular_width,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
        save_counts,
        save_numerators,
    )


@_dense_atom_to_token_reduce_cuda.register_fake
def _dense_atom_to_token_reduce_cuda_fake(
    atom,
    atom_mask,
    mapping,
    sorted_offsets,
    permutation,
    num_tokens,
    regular_width,
    mapping_batch_repeat,
    denominator_offset,
    normalize,
    save_counts,
    save_numerators,
):
    del mapping, sorted_offsets, permutation, regular_width, mapping_batch_repeat, denominator_offset, normalize
    batch_shape = atom.shape[:-2]
    channels = atom.shape[-1]
    double = reduce_generic._work_double_for_indexed(atom, atom_mask)
    work_dtype = torch.float64 if double else torch.float32
    return (
        empty_contiguous((*batch_shape, num_tokens, channels), device=atom.device, dtype=atom.dtype),
        empty_contiguous(
            (*batch_shape, num_tokens if save_counts else 0),
            device=atom.device,
            dtype=work_dtype,
        ),
        empty_contiguous(
            (*batch_shape, num_tokens if save_numerators else 0, channels if save_numerators else 0),
            device=atom.device,
            dtype=work_dtype,
        ),
    )


@torch.library.custom_op(
    "oops::_dense_atom_to_token_reduce_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor? atom, Tensor? atom_mask, Tensor mapping, "
        "Tensor? counts, Tensor? numerators, SymInt atoms, SymInt regular_width, SymInt mapping_batch_repeat, "
        "float denominator_offset, bool normalize, bool need_atom, bool need_mask) -> (Tensor?, Tensor?)"
    ),
)
def _dense_atom_to_token_reduce_backward_cuda(
    upstream: Tensor,
    atom: Tensor | None,
    atom_mask: Tensor | None,
    mapping: Tensor,
    counts: Tensor | None,
    numerators: Tensor | None,
    atoms: int,
    regular_width: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return reduce_generic._run_dense_indexed_backward(
        upstream,
        atom,
        atom_mask,
        mapping,
        counts,
        numerators,
        atoms,
        regular_width,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
        need_atom,
        need_mask,
    )


@_dense_atom_to_token_reduce_backward_cuda.register_fake
def _dense_atom_to_token_reduce_backward_cuda_fake(
    upstream,
    atom,
    atom_mask,
    mapping,
    counts,
    numerators,
    atoms,
    regular_width,
    mapping_batch_repeat,
    denominator_offset,
    normalize,
    need_atom,
    need_mask,
):
    del atom, mapping, counts, numerators, regular_width, mapping_batch_repeat, denominator_offset, normalize
    grad_atom = (
        empty_contiguous(
            (*upstream.shape[:-2], atoms, upstream.shape[-1]), device=upstream.device, dtype=upstream.dtype
        )
        if need_atom
        else None
    )
    grad_mask = (
        empty_contiguous(atom_mask.shape, device=upstream.device, dtype=atom_mask.dtype)
        if need_mask and atom_mask is not None
        else None
    )
    return grad_atom, grad_mask


def _dense_reduce_setup_context(ctx, inputs, output):
    (
        atom,
        atom_mask,
        mapping,
        _sorted_offsets,
        _permutation,
        _num_tokens,
        regular_width,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
        save_counts,
        save_numerators,
    ) = inputs
    _, counts, numerators = output
    ctx.mark_non_differentiable(counts, numerators)
    ctx.set_materialize_grads(False)
    need_atom = ctx.needs_input_grad[0]
    need_mask = atom_mask is not None and atom_mask.is_floating_point() and ctx.needs_input_grad[1]
    ctx.need_atom = need_atom
    ctx.need_mask = need_mask
    ctx.has_mask = atom_mask is not None
    ctx.atoms = atom.shape[-2]
    ctx.atom_shape = atom.shape
    ctx.mask_shape = None if atom_mask is None else atom_mask.shape
    ctx.mask_dtype = None if atom_mask is None else atom_mask.dtype
    ctx.regular_width = regular_width
    ctx.mapping_batch_repeat = mapping_batch_repeat
    ctx.denominator_offset = denominator_offset
    ctx.normalize = normalize
    ctx.empty_atoms = statically_known_true(atom.numel() == 0)
    if not ctx.empty_atoms and (need_atom or need_mask):
        ctx.save_for_backward(
            atom if need_mask else None,
            atom_mask,
            mapping,
            counts if save_counts else None,
            numerators if save_numerators else None,
        )


def _dense_reduce_backward(ctx, upstream: Tensor | None, _grad_counts, _grad_nums):
    if upstream is None or not (ctx.need_atom or ctx.need_mask):
        return (None,) * 12
    if ctx.empty_atoms or statically_known_true(upstream.numel() == 0):
        if torch.is_grad_enabled():
            grad_atom = zeros_with_dependency(upstream, ctx.atom_shape, compact=True) if ctx.need_atom else None
            grad_mask = (
                zeros_with_dependency(upstream, ctx.mask_shape, compact=True).to(ctx.mask_dtype)
                if ctx.need_mask
                else None
            )
        else:
            grad_atom = (
                torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.atom_shape)
                if ctx.need_atom
                else None
            )
            grad_mask = (
                torch.zeros((), device=upstream.device, dtype=ctx.mask_dtype).expand(ctx.mask_shape)
                if ctx.need_mask
                else None
            )
        return (grad_atom, grad_mask) + (None,) * 10

    atom, atom_mask, mapping, counts, numerators = ctx.saved_tensors
    if not ctx.normalize and not ctx.has_mask:
        grad_atom = (
            triton_token_to_atom_broadcast_dense(upstream, mapping, ctx.regular_width, ctx.mapping_batch_repeat)
            if ctx.need_atom
            else None
        )
        return (grad_atom, None) + (None,) * 10

    if torch.is_grad_enabled():
        grad_atom, grad_mask = native._differentiable_dense_indexed_backward(
            upstream,
            atom,
            atom_mask,
            mapping,
            counts,
            atoms=ctx.atoms,
            regular_width=ctx.regular_width,
            denominator_offset=ctx.denominator_offset,
            normalize=ctx.normalize,
            need_atom=ctx.need_atom,
            need_mask=ctx.need_mask,
        )
        return (grad_atom, grad_mask) + (None,) * 10

    if plain_tensor_call(upstream, atom, atom_mask, mapping, counts, numerators):
        grad_atom, grad_mask = reduce_generic._run_dense_indexed_backward(
            upstream,
            atom,
            atom_mask,
            mapping,
            counts,
            numerators,
            ctx.atoms,
            ctx.regular_width,
            ctx.mapping_batch_repeat,
            ctx.denominator_offset,
            ctx.normalize,
            ctx.need_atom,
            ctx.need_mask,
        )
    else:
        grad_atom, grad_mask = _dense_atom_to_token_reduce_backward_cuda(
            upstream,
            atom,
            atom_mask,
            mapping,
            counts,
            numerators,
            ctx.atoms,
            ctx.regular_width,
            ctx.mapping_batch_repeat,
            ctx.denominator_offset,
            ctx.normalize,
            ctx.need_atom,
            ctx.need_mask,
        )
    return (grad_atom, grad_mask) + (None,) * 10


torch.library.register_autograd(
    _dense_atom_to_token_reduce_cuda,
    _dense_reduce_backward,
    setup_context=_dense_reduce_setup_context,
)


def _vmap_dense_reduce_impl(
    operation,
    info,
    in_dims,
    atom,
    atom_mask,
    mapping,
    sorted_offsets,
    permutation,
    num_tokens,
    regular_width,
    mapping_batch_repeat,
    denominator_offset,
    normalize,
    save_counts,
    save_numerators,
):
    a_dim, mask_dim, map_dim = in_dims[:3]
    batched_atom = atom.unsqueeze(0).expand(info.batch_size, *atom.shape) if a_dim is None else atom.movedim(a_dim, 0)
    if atom_mask is None:
        batched_mask = None
    elif mask_dim is None:
        batched_mask = atom_mask.unsqueeze(0).expand(info.batch_size, *atom_mask.shape)
    else:
        batched_mask = atom_mask.movedim(mask_dim, 0)

    if map_dim is not None:
        batched_map = mapping.movedim(map_dim, 0)
        new_offsets = None
        new_perm = None
        new_reg = 0
        new_rep = mapping_batch_repeat
    elif mapping.dim() == 1:
        batched_map = mapping
        new_offsets = sorted_offsets
        new_perm = permutation
        new_reg = regular_width
        new_rep = mapping_batch_repeat * info.batch_size
    else:
        batched_map = mapping.unsqueeze(0).expand(info.batch_size, *mapping.shape)
        new_offsets = None
        new_perm = None
        new_reg = 0
        new_rep = mapping_batch_repeat

    outputs = operation(
        batched_atom,
        batched_mask,
        batched_map,
        new_offsets,
        new_perm,
        num_tokens,
        new_reg,
        new_rep,
        denominator_offset,
        normalize,
        save_counts,
        save_numerators,
    )
    return outputs, (0, 0, 0)


@torch.library.register_vmap(_dense_atom_to_token_reduce_cuda)
def _vmap_dense_reduce(info, in_dims, *arguments):
    return _vmap_dense_reduce_impl(_dense_atom_to_token_reduce_cuda, info, in_dims, *arguments)


class _DenseAtomReduceAD(torch.autograd.Function):
    @staticmethod
    def forward(*arguments):
        return reduce_generic._run_dense_indexed_forward(*arguments)

    setup_context = staticmethod(_dense_reduce_setup_context)
    backward = staticmethod(_dense_reduce_backward)

    @staticmethod
    def vmap(info, in_dims, *arguments):
        return _vmap_dense_reduce_impl(_DenseAtomReduceAD.apply, info, in_dims, *arguments)


def triton_atom_to_token_reduce_dense(
    atom: Tensor,
    atom_mask: Tensor | None,
    mapping: Tensor,
    sorted_offsets: Tensor | None,
    permutation: Tensor | None,
    num_tokens: int,
    regular_width: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    transforms = functorch_transforms_active()
    requires_grad = needs_grad(atom, atom_mask) or transforms
    need_mask_grad = (
        requires_grad
        and atom_mask is not None
        and atom_mask.is_floating_point()
        and (atom_mask.requires_grad or transforms)
    )
    save_counts = normalize and requires_grad
    save_numerators = normalize and need_mask_grad
    if not is_compiling() and transforms:
        return _DenseAtomReduceAD.apply(
            atom,
            atom_mask,
            mapping,
            sorted_offsets,
            permutation,
            num_tokens,
            regular_width,
            mapping_batch_repeat,
            float(denominator_offset),
            normalize,
            save_counts,
            save_numerators,
        )[0]
    if plain_tensor_call(atom, atom_mask, mapping, sorted_offsets, permutation) and not requires_grad:
        return reduce_generic._run_dense_indexed_forward(
            atom,
            atom_mask,
            mapping,
            sorted_offsets,
            permutation,
            num_tokens,
            regular_width,
            mapping_batch_repeat,
            float(denominator_offset),
            normalize,
            False,
            False,
        )[0]
    return _dense_atom_to_token_reduce_cuda(
        atom,
        atom_mask,
        mapping,
        sorted_offsets,
        permutation,
        num_tokens,
        regular_width,
        mapping_batch_repeat,
        float(denominator_offset),
        normalize,
        save_counts,
        save_numerators,
    )[0]


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_dense_atom_to_token_reduce_cuda",
    "_dense_atom_to_token_reduce_backward_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
