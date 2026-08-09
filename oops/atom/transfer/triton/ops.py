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
from torch._prims_common import make_contiguous_strides_for
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    empty_with_dependencies,
    is_compiling,
    is_external_fake,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import restore_compact_view

from ...layout import AtomTokenPlan, AtomTokenPlanKind, atom_token_plan
from . import generic, nested_reduce
from .schedule import AtomToTokenReductionPlan


def _prepared_atom_to_token_reduce(
    atom: Tensor,
    atom_mask: Tensor | None,
    mapping: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    layout_plan: AtomTokenPlan,
    denominator_offset: float,
    normalize: bool,
    token_offsets: Tensor | None = None,
    original_mapping: Tensor | None = None,
) -> Tensor | None:
    if is_compiling() or not generic._plain_atom_call(
        atom, atom_mask, mapping, permutation, inverse_permutation, token_offsets, original_mapping
    ):
        return None
    launch_plan = generic._bind_prepared_atom_to_token_plan(atom, atom_mask, mapping, layout_plan, normalize)
    if launch_plan is None:
        return None
    offset = float(denominator_offset)
    if layout_plan.kind == "regular" and atom_mask is None and not normalize:
        return generic.regular_unweighted_reduce(atom, layout_plan.num_tokens, layout_plan.width, offset, normalize)
    if layout_plan.kind == "regular":
        if tensors_need_grad(atom, atom_mask):
            return _EagerRegularAtomToTokenReduction.apply(
                atom,
                atom_mask,
                layout_plan.num_tokens,
                layout_plan.width,
                offset,
                normalize,
                launch_plan,
            )
        return generic._launch_atom_to_token_reduce_regular_forward(atom, atom_mask, launch_plan, offset, normalize)
    assert isinstance(launch_plan, AtomToTokenReductionPlan)
    token_offsets = generic._compatible_atom_to_token_offsets(token_offsets, mapping, layout_plan.num_tokens)
    shape = atom.shape
    atom_flat = atom if atom.dim() == 3 else atom.reshape(launch_plan.flat_atom_shape)
    if tensors_need_grad(atom, atom_mask):
        out = _SortedAtomToTokenReduction.apply(
            atom_flat,
            atom_mask,
            mapping,
            permutation,
            inverse_permutation,
            layout_plan,
            offset,
            normalize,
            launch_plan,
            token_offsets,
        )
    else:
        out = generic._atom_to_token_reduce_sorted_forward(
            atom_flat,
            atom_mask,
            mapping,
            permutation,
            layout_plan.num_tokens,
            layout_plan.width,
            offset,
            normalize,
            launch_plan,
            token_offsets,
            uniform_width=layout_plan.uniform_width,
        )
    return out if len(shape) == 3 else out.reshape(*shape[:-2], layout_plan.num_tokens, shape[-1])


def triton_atom_to_token_reduce(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    plan: AtomTokenPlan | None,
    denominator_offset: float,
    normalize: bool,
    token_offsets: Tensor | None = None,
    original_mapping: Tensor | None = None,
) -> Tensor | None:
    if plan is None or not atom.is_cuda:
        return None
    if plan.kind == "regular":
        plan = atom_token_plan("sorted", plan.num_tokens, plan.width, uniform_width=plan.width)
    prepared = _prepared_atom_to_token_reduce(
        atom,
        atom_mask,
        atom_to_token,
        permutation,
        inverse_permutation,
        plan,
        denominator_offset,
        normalize,
        token_offsets,
        original_mapping,
    )
    if prepared is not None:
        return prepared
    if not generic._supports_atom_to_token_reduce(atom, atom_to_token, atom_mask, plan):
        return None
    if statically_known_true(atom.numel() == 0):
        output = atom.new_empty((*atom.shape[:-2], plan.num_tokens, atom.shape[-1]))
        return empty_with_dependencies(output, atom, atom_mask)
    if plan.kind == "interleaved":
        return _triton_atom_to_token_reduce_interleaved(
            atom,
            atom_mask,
            plan,
            float(denominator_offset),
            normalize,
        )
    return _triton_atom_to_token_reduce_sorted(
        atom,
        atom_mask,
        atom_to_token,
        permutation,
        inverse_permutation,
        plan,
        float(denominator_offset),
        normalize,
        generic._compatible_atom_to_token_offsets(token_offsets, atom_to_token, plan.num_tokens),
    )


def triton_atom_to_token_reduce_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    plan: AtomTokenPlan,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    atoms = atom_to_token.numel()
    if plan.kind == "regular":
        return _atom_to_token_reduce_regular_backward(
            grad_out,
            atom_mask,
            atoms,
            plan.width,
            float(denominator_offset),
            normalize,
        )
    grad_out_flat, _batch, output_shape = generic._flatten_grad_out(grad_out, plan.num_tokens, atoms)
    if plan.kind == "interleaved":
        grad_atom = generic._atom_to_token_reduce_interleaved_backward(
            grad_out_flat,
            atom_mask,
            plan.num_tokens,
            plan.width,
            float(denominator_offset),
            normalize,
        )
    else:
        grad_atom = generic._atom_to_token_reduce_sorted_backward(
            grad_out_flat,
            atom_mask,
            atom_to_token,
            permutation,
            inverse_permutation,
            plan.num_tokens,
            plan.width,
            float(denominator_offset),
            normalize,
            uniform_width=plan.uniform_width,
        )
    return grad_atom.reshape(output_shape)


@torch.library.custom_op("oops::_atom_to_token_reduce_mask_backward", mutates_args=(), device_types="cuda")
def _atom_to_token_reduce_mask_backward(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    plan_kind: int,
    width: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    return generic._run_atom_to_token_reduce_mask_backward(
        atom, atom_mask, atom_to_token, grad_out, num_tokens, plan_kind, width, denominator_offset, normalize
    )


@torch.library.register_fake(_atom_to_token_reduce_mask_backward)
def _atom_to_token_reduce_mask_backward_fake(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    plan_kind: int,
    width: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    del atom_to_token, grad_out, num_tokens, plan_kind, width, denominator_offset, normalize
    live = torch.sym_min(atom.numel(), 1)
    strides = tuple(live * stride for stride in make_contiguous_strides_for(atom_mask.shape))
    return torch.empty_strided(atom_mask.shape, strides, device=atom_mask.device, dtype=atom_mask.dtype)


def triton_atom_to_token_reduce_mask_backward(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor | None,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    kind: AtomTokenPlanKind,
    width: int,
    denominator_offset: float,
    normalize: bool,
    semantic: bool = True,
    launch_plan: AtomToTokenReductionPlan | None = None,
) -> Tensor:

    plan_kind = {
        "regular": generic._MASK_VJP_REGULAR,
        "interleaved": generic._MASK_VJP_INTERLEAVED,
        "sorted": generic._MASK_VJP_SORTED,
    }[kind]
    if kind != "sorted":
        atom_to_token = None
    if not semantic and not torch.is_grad_enabled():
        return generic._run_atom_to_token_reduce_mask_backward(
            atom,
            atom_mask,
            atom_to_token,
            grad_out,
            num_tokens,
            plan_kind,
            width,
            float(denominator_offset),
            normalize,
            permutation,
            launch_plan,
        )
    if permutation is not None:
        atom = atom.index_select(-2, permutation)
        atom_mask = generic._gather_atom_mask(atom_mask, permutation)
    backward = (
        _atom_to_token_reduce_mask_backward
        if semantic or torch.is_grad_enabled()
        else generic._run_atom_to_token_reduce_mask_backward
    )
    grad_mask = backward(
        atom,
        atom_mask,
        atom_to_token,
        grad_out,
        num_tokens,
        plan_kind,
        width,
        float(denominator_offset),
        normalize,
    )
    if inverse_permutation is None:
        return grad_mask
    return grad_mask.index_select(-1, inverse_permutation)


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_batched_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor atom, Tensor? atom_mask, Tensor atom_to_token, SymInt num_tokens, SymInt mapping_batch_repeat, "
        "float denominator_offset, bool normalize, bool save_statistics, bool save_numerator, "
        "bool save_prepared_atom, bool save_prepared_index) -> (Tensor, Tensor, Tensor?, Tensor?, Tensor?)"
    ),
)
def _atom_to_token_reduce_batched_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    num_tokens: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
    save_statistics: bool,
    save_numerator: bool,
    save_prepared_atom: bool,
    save_prepared_index: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    return generic._run_atom_to_token_reduce_batched_forward(
        atom,
        atom_mask,
        atom_to_token,
        num_tokens,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
        save_statistics,
        save_numerator,
        save_prepared_atom,
        save_prepared_index,
    )


@torch.library.register_fake(_atom_to_token_reduce_batched_forward)
def _atom_to_token_reduce_batched_forward_fake(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    num_tokens: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
    save_statistics: bool,
    save_numerator: bool,
    save_prepared_atom: bool,
    save_prepared_index: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
    del mapping_batch_repeat, denominator_offset, normalize
    live = torch.sym_min(atom.numel(), 1)
    mapping_shape = generic._batched_mapping_shape(atom, atom_to_token)
    mapping_batch = math.prod(mapping_shape[:-1]) * live
    return (
        torch.empty(
            (*atom.shape[:-2], num_tokens, atom.shape[-1]),
            device=atom.device,
            dtype=atom.dtype,
        ),
        torch.empty((mapping_batch, num_tokens * live + 1), device=atom.device, dtype=torch.int64),
        (
            generic._mean_forward_statistics(
                atom, math.prod(atom.shape[:-2]) * num_tokens * live, atom_mask, save_numerator=save_numerator
            )
            if save_statistics
            else None
        ),
        atom.new_empty(atom.shape) if save_prepared_atom else None,
        atom_to_token.new_empty((*mapping_shape[:-1], mapping_shape[-1] * live)) if save_prepared_index else None,
    )


@torch.library.custom_op("oops::_atom_to_token_reduce_batched_backward", mutates_args=(), device_types="cuda")
def _atom_to_token_reduce_batched_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    statistics: Tensor | None,
    atoms: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    return generic._run_atom_to_token_reduce_batched_backward(
        grad_out,
        atom_mask,
        atom_to_token,
        token_offsets,
        statistics,
        atoms,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
    )


@torch.library.register_fake(_atom_to_token_reduce_batched_backward)
def _atom_to_token_reduce_batched_backward_fake(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    statistics: Tensor | None,
    atoms: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    del atom_mask, atom_to_token, token_offsets, mapping_batch_repeat, denominator_offset, normalize
    return torch.empty(
        (*grad_out.shape[:-2], atoms, grad_out.shape[-1]),
        device=grad_out.device,
        dtype=grad_out.dtype,
    )


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_batched_mask_backward",
    mutates_args=(),
    device_types="cuda",
)
def _atom_to_token_reduce_batched_mask_backward(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor,
    statistics: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    return generic._run_atom_to_token_reduce_batched_mask_backward(
        atom,
        atom_mask,
        atom_to_token,
        statistics,
        grad_out,
        num_tokens,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
    )


@torch.library.register_fake(_atom_to_token_reduce_batched_mask_backward)
def _atom_to_token_reduce_batched_mask_backward_fake(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor,
    statistics: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    del (
        atom_to_token,
        statistics,
        grad_out,
        num_tokens,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
    )
    return atom_mask.new_empty(compact_shape(atom_mask.shape, torch.sym_min(atom.numel(), 1)))


@torch.library.custom_op(
    "oops::_atom_to_token_mean_fragment_vjp",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor atom, Tensor atom_mask, Tensor grad_out, Tensor statistics, "
        "Tensor? token_offsets, Tensor? permutation, "
        "Tensor? sorted_mapping, SymInt mapping_batch_repeat, "
        "SymInt uniform_width, float denominator_offset, bool need_grad_atom) -> (Tensor?, Tensor)"
    ),
)
def _atom_to_token_mean_fragment_vjp(
    atom: Tensor,
    atom_mask: Tensor,
    grad_out: Tensor,
    statistics: Tensor,
    token_offsets: Tensor | None,
    permutation: Tensor | None,
    sorted_mapping: Tensor | None,
    mapping_batch_repeat: int,
    uniform_width: int,
    denominator_offset: float,
    need_grad_atom: bool,
) -> tuple[Tensor | None, Tensor]:
    return generic._run_atom_to_token_mean_fragment_vjp(
        atom,
        atom_mask,
        grad_out,
        statistics,
        token_offsets,
        permutation,
        sorted_mapping,
        mapping_batch_repeat,
        uniform_width,
        denominator_offset,
        need_grad_atom,
    )


@torch.library.register_fake(_atom_to_token_mean_fragment_vjp)
def _atom_to_token_mean_fragment_vjp_fake(
    atom,
    atom_mask,
    grad_out,
    statistics,
    token_offsets,
    permutation,
    sorted_mapping,
    mapping_batch_repeat,
    uniform_width,
    denominator_offset,
    need_grad_atom,
):
    return atom.new_empty(atom.shape) if need_grad_atom else None, atom_mask.new_empty(atom_mask.shape)


def _atom_to_token_reduce_batched_setup_context(ctx, inputs, output) -> None:
    (
        atom,
        atom_mask,
        atom_to_token,
        num_tokens,
        mapping_batch_repeat,
        denominator_offset,
        normalize,
        _save_statistics,
        _save_numerator,
        _save_prepared_atom,
        _save_prepared_index,
    ) = inputs
    _result, token_offsets, statistics, prepared_atom, prepared_index = output
    ctx.semantic = True
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(
        *(value for value in (token_offsets, statistics, prepared_atom, prepared_index) if value is not None)
    )
    need_grad_mask = atom_mask is not None and ctx.needs_input_grad[1]
    ctx.save_for_backward(
        atom_mask,
        atom_to_token if prepared_index is None else prepared_index,
        (atom if prepared_atom is None else prepared_atom) if need_grad_mask else None,
        token_offsets,
        statistics,
    )
    ctx.need_grad_atom = ctx.needs_input_grad[0]
    ctx.need_grad_mask = need_grad_mask
    ctx.atoms = atom.shape[-2]
    ctx.num_tokens = num_tokens
    ctx.mapping_batch_repeat = mapping_batch_repeat
    ctx.denominator_offset = denominator_offset
    ctx.normalize = normalize


def _atom_to_token_reduce_batched_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_token_offsets: Tensor | None,
    grad_statistics: Tensor | None,
    grad_prepared_atom: Tensor | None,
    grad_prepared_index: Tensor | None,
):
    del grad_token_offsets, grad_statistics, grad_prepared_atom, grad_prepared_index
    atom_mask, atom_to_token, atom, token_offsets, statistics = ctx.saved_tensors
    semantic = ctx.semantic or torch.is_grad_enabled()
    atom_backward = (
        _atom_to_token_reduce_batched_backward if semantic else generic._run_atom_to_token_reduce_batched_backward
    )
    mask_backward = (
        _atom_to_token_reduce_batched_mask_backward
        if semantic
        else generic._run_atom_to_token_reduce_batched_mask_backward
    )
    grad_atom = None
    if ctx.need_grad_atom:
        grad_atom = atom_backward(
            grad_out,
            atom_mask,
            atom_to_token,
            token_offsets,
            statistics,
            ctx.atoms,
            ctx.mapping_batch_repeat,
            ctx.denominator_offset,
            ctx.normalize,
        )
    grad_mask = None
    if ctx.need_grad_mask:
        grad_mask = mask_backward(
            atom,
            atom_mask,
            atom_to_token,
            statistics,
            grad_out,
            ctx.num_tokens,
            ctx.mapping_batch_repeat,
            ctx.denominator_offset,
            ctx.normalize,
        )
        if not statically_known_true(atom.numel() > 0):
            grad_mask = restore_compact_view(grad_mask, atom_mask.shape, torch.sym_min(atom.numel(), 1))
    return grad_atom, grad_mask, None, None, None, None, None, None, None, None, None


torch.library.register_autograd(
    _atom_to_token_reduce_batched_forward,
    _atom_to_token_reduce_batched_autograd_backward,
    setup_context=_atom_to_token_reduce_batched_setup_context,
)


class _BatchedAtomToTokenReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *arguments):
        output = generic._run_atom_to_token_reduce_batched_forward(*arguments)
        _atom_to_token_reduce_batched_setup_context(ctx, arguments, output)
        ctx.semantic = False
        return output

    backward = staticmethod(_atom_to_token_reduce_batched_autograd_backward)


def _batched_operand_ready(value: Tensor, shape: tuple[int, ...]) -> bool:
    if not is_compiling() and value.is_neg():
        return False
    expected_stride = 1
    for size, wanted, stride in zip(reversed(value.shape), reversed(shape), reversed(value.stride()), strict=True):
        if not statically_known_true((size == wanted) & ((size == 1) | (stride == expected_stride))):
            return False
        expected_stride *= torch.sym_max(size, 1)
    return True


def triton_atom_to_token_reduce_batched(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    *,
    num_tokens: int,
    mapping_batch_repeat: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:

    compiling = is_compiling()
    atom_type = type(atom)
    external_fake = (
        not compiling and atom_type is not Tensor and atom_type is not torch.nn.Parameter and is_external_fake(atom)
    )
    requires_grad = tensors_need_grad(atom, atom_mask)
    need_grad_mask = requires_grad and atom_mask is not None and atom_mask.requires_grad
    save_atom = need_grad_mask and not _batched_operand_ready(atom, atom.shape)
    mapping_shape = generic._batched_mapping_shape(atom, atom_to_token)
    save_index = requires_grad and not _batched_operand_ready(atom_to_token, mapping_shape)
    arguments = (
        atom,
        atom_mask,
        atom_to_token,
        num_tokens,
        mapping_batch_repeat,
        float(denominator_offset),
        normalize,
        normalize and atom_mask is not None and requires_grad,
        normalize and need_grad_mask,
        save_atom,
        save_index,
    )
    if not compiling and not external_fake and generic._plain_atom_call(atom, atom_mask, atom_to_token):
        if requires_grad:
            return _BatchedAtomToTokenReduction.apply(*arguments)[0]
        return generic._run_atom_to_token_reduce_batched_forward(*arguments)[0]
    return _atom_to_token_reduce_batched_forward(*arguments)[0]


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_sorted_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor atom, Tensor? atom_mask, Tensor mapping, Tensor? permutation, Tensor? token_offsets, "
        "SymInt num_tokens, SymInt width, SymInt uniform_width, float denominator_offset, bool normalize, "
        "bool save_statistics) -> (Tensor, Tensor?)"
    ),
)
def _atom_to_token_reduce_sorted_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    mapping: Tensor,
    permutation: Tensor | None,
    token_offsets: Tensor | None,
    num_tokens: int,
    width: int,
    uniform_width: int,
    denominator_offset: float,
    normalize: bool,
    save_statistics: bool,
) -> tuple[Tensor, Tensor | None]:
    statistics = (
        generic._mean_forward_statistics(atom, atom.shape[0] * num_tokens, atom_mask) if save_statistics else None
    )
    output = generic._atom_to_token_reduce_sorted_forward(
        atom,
        atom_mask,
        mapping,
        permutation,
        num_tokens,
        width,
        denominator_offset,
        normalize,
        token_offsets=token_offsets,
        uniform_width=uniform_width,
        statistics=statistics,
    )
    return output, statistics


@torch.library.register_fake(_atom_to_token_reduce_sorted_forward)
def _atom_to_token_reduce_sorted_forward_fake(
    atom,
    atom_mask,
    mapping,
    permutation,
    token_offsets,
    num_tokens,
    width,
    uniform_width,
    denominator_offset,
    normalize,
    save_statistics,
):
    output = atom.new_empty((*atom.shape[:-2], num_tokens, atom.shape[-1]))
    statistics = (
        generic._mean_forward_statistics(atom, atom.shape[0] * num_tokens, atom_mask) if save_statistics else None
    )
    return output, statistics


def _triton_atom_to_token_reduce_sorted(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    plan: AtomTokenPlan,
    denominator_offset: float,
    normalize: bool,
    token_offsets: Tensor | None = None,
) -> Tensor:
    input_shape = tuple(atom.shape)
    atoms = input_shape[-2]
    channels = input_shape[-1]
    batch = math.prod(input_shape[:-2]) if len(input_shape) > 2 else 1
    atom_flat = atom.reshape(batch, atoms, channels)
    if tensors_need_grad(atom, atom_mask):
        out = _SortedAtomToTokenReduction.apply(
            atom_flat,
            atom_mask,
            atom_to_token,
            permutation,
            inverse_permutation,
            plan,
            float(denominator_offset),
            normalize,
            None,
            token_offsets,
        )
    elif is_compiling() or is_external_fake(atom):
        out, _ = _atom_to_token_reduce_sorted_forward(
            atom_flat,
            atom_mask,
            atom_to_token,
            permutation,
            token_offsets,
            plan.num_tokens,
            plan.width,
            plan.uniform_width,
            float(denominator_offset),
            normalize,
            False,
        )
    else:
        out = generic._atom_to_token_reduce_sorted_forward(
            atom_flat,
            atom_mask,
            atom_to_token,
            permutation,
            plan.num_tokens,
            plan.width,
            float(denominator_offset),
            normalize,
            None,
            token_offsets,
            uniform_width=plan.uniform_width,
        )
    return out.reshape(*input_shape[:-2], plan.num_tokens, channels)


def _triton_atom_to_token_reduce_interleaved(
    atom: Tensor,
    atom_mask: Tensor | None,
    plan: AtomTokenPlan,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    input_shape = tuple(atom.shape)
    atoms = input_shape[-2]
    channels = input_shape[-1]
    batch = math.prod(input_shape[:-2]) if len(input_shape) > 2 else 1
    atom_flat = atom.reshape(batch, atoms, channels)
    if tensors_need_grad(atom, atom_mask):
        out = _InterleavedAtomToTokenReduction.apply(
            atom_flat,
            atom_mask,
            plan,
            float(denominator_offset),
            normalize,
        )
    else:
        out = generic._atom_to_token_reduce_interleaved_forward(
            atom_flat,
            atom_mask,
            plan.num_tokens,
            plan.width,
            float(denominator_offset),
            normalize,
        )
    return out.reshape(*input_shape[:-2], plan.num_tokens, channels)


@torch.library.custom_op("oops::_atom_to_token_reduce_regular_forward", mutates_args=(), device_types="cuda")
def _atom_to_token_reduce_regular_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    num_tokens: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    return generic._run_atom_to_token_reduce_regular_forward(
        atom,
        atom_mask,
        num_tokens,
        atoms_per_token,
        denominator_offset,
        normalize,
    )


@torch.library.custom_op("oops::_atom_to_token_reduce_regular_backward", mutates_args=(), device_types="cuda")
def _atom_to_token_reduce_regular_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atoms: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    return generic._run_atom_to_token_reduce_regular_backward(
        grad_out, atom_mask, atoms, atoms_per_token, denominator_offset, normalize
    )


@torch.library.register_fake(_atom_to_token_reduce_regular_forward)
def _atom_to_token_reduce_regular_forward_fake(
    atom: Tensor,
    atom_mask: Tensor | None,
    num_tokens: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    del atom_mask, atoms_per_token, denominator_offset, normalize
    return torch.empty(
        (*atom.shape[:-2], num_tokens, atom.shape[-1]),
        device=atom.device,
        dtype=atom.dtype,
    )


@torch.library.register_fake(_atom_to_token_reduce_regular_backward)
def _atom_to_token_reduce_regular_backward_fake(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atoms: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    del atom_mask, atoms_per_token, denominator_offset, normalize
    return torch.empty(
        (*grad_out.shape[:-2], atoms, grad_out.shape[-1]),
        device=grad_out.device,
        dtype=grad_out.dtype,
    )


def _atom_to_token_reduce_regular_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor | None, int, int, float, bool],
    output: Tensor,
) -> None:
    atom, atom_mask, num_tokens, atoms_per_token, denominator_offset, normalize = inputs
    need_grad_mask = atom_mask is not None and ctx.needs_input_grad[1]
    ctx.save_for_backward(atom_mask, atom if need_grad_mask else None)
    ctx.need_grad_atom = ctx.needs_input_grad[0]
    ctx.need_grad_mask = need_grad_mask
    ctx.atoms = atom.shape[-2]
    ctx.num_tokens = num_tokens
    ctx.atoms_per_token = atoms_per_token
    ctx.denominator_offset = denominator_offset
    ctx.normalize = normalize


def _atom_to_token_reduce_regular_autograd_backward(ctx, grad_out: Tensor):
    atom_mask, atom = ctx.saved_tensors
    differentiable = torch.is_grad_enabled()
    semantic = getattr(ctx, "semantic", True) or differentiable
    launch_plan = None if semantic else getattr(ctx, "launch_plan", None)
    if (
        not semantic
        and ctx.need_grad_atom
        and ctx.need_grad_mask
        and launch_plan is not None
        and grad_out.dtype == launch_plan.problem.dtype
    ):
        grad_atom, grad_mask = generic._launch_atom_to_token_reduce_regular_vjp(
            atom, atom_mask, grad_out, launch_plan, ctx.denominator_offset, ctx.normalize
        )
        return grad_atom, grad_mask, None, None, None, None
    grad_atom = None
    if ctx.need_grad_atom:
        if atom_mask is None and differentiable and ctx.normalize:
            divisor = generic._unweighted_scalar_divisor(ctx.atoms_per_token, ctx.denominator_offset)
            per_token = (grad_out.float() / divisor).to(grad_out.dtype)
            grad_atom = per_token.unsqueeze(-2).expand(*per_token.shape[:-1], ctx.atoms_per_token, per_token.shape[-1])
            grad_atom = grad_atom.flatten(-3, -2)
        elif semantic:
            grad_atom = _atom_to_token_reduce_regular_backward(
                grad_out, atom_mask, ctx.atoms, ctx.atoms_per_token, ctx.denominator_offset, ctx.normalize
            )
        else:
            grad_atom = generic._run_atom_to_token_reduce_regular_backward(
                grad_out, atom_mask, ctx.atoms, ctx.atoms_per_token, ctx.denominator_offset, ctx.normalize, launch_plan
            )
    grad_mask = None
    if ctx.need_grad_mask:
        grad_mask = triton_atom_to_token_reduce_mask_backward(
            atom,
            atom_mask,
            None,
            None,
            None,
            grad_out,
            ctx.num_tokens,
            "regular",
            ctx.atoms_per_token,
            ctx.denominator_offset,
            ctx.normalize,
            semantic,
            launch_plan,
        )
    return grad_atom, grad_mask, None, None, None, None


torch.library.register_autograd(
    _atom_to_token_reduce_regular_forward,
    _atom_to_token_reduce_regular_autograd_backward,
    setup_context=_atom_to_token_reduce_regular_setup_context,
)


class _EagerRegularAtomToTokenReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, atom, atom_mask, num_tokens, atoms_per_token, denominator_offset, normalize, prepared_plan=None):
        if prepared_plan is None:
            layout = AtomTokenPlan("regular", num_tokens, atoms_per_token)
            launch = generic._resolve_atom_to_token_plan(atom, atom_mask, layout)
        else:
            launch = prepared_plan
        output = generic._launch_atom_to_token_reduce_regular_forward(
            atom, atom_mask, launch, denominator_offset, normalize
        )
        _atom_to_token_reduce_regular_setup_context(
            ctx, (atom, atom_mask, num_tokens, atoms_per_token, denominator_offset, normalize), output
        )
        ctx.semantic = False
        ctx.launch_plan = launch if isinstance(launch, AtomToTokenReductionPlan) else None
        return output

    @staticmethod
    def backward(ctx, grad_out):
        gradients = _atom_to_token_reduce_regular_autograd_backward(ctx, grad_out)
        return gradients + ((None,) if len(ctx.needs_input_grad) == 7 else ())


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_sorted_vjp",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor? atom, Tensor? atom_mask, Tensor mapping, Tensor? permutation, Tensor? inverse_permutation, "
        "Tensor grad_out, Tensor? token_offsets, SymInt num_tokens, SymInt width, SymInt uniform_width, "
        "float denominator_offset, bool normalize, bool need_grad_atom, bool need_grad_mask) -> (Tensor?, Tensor?)"
    ),
)
def _atom_to_token_reduce_sorted_vjp(
    atom: Tensor | None,
    atom_mask: Tensor | None,
    mapping: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    grad_out: Tensor,
    token_offsets: Tensor | None,
    num_tokens: int,
    width: int,
    uniform_width: int,
    denominator_offset: float,
    normalize: bool,
    need_grad_atom: bool,
    need_grad_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    if not need_grad_mask:
        grad_atom = generic._atom_to_token_reduce_sorted_backward(
            grad_out,
            atom_mask,
            mapping,
            permutation,
            inverse_permutation,
            num_tokens,
            width,
            denominator_offset,
            normalize,
            token_offsets=token_offsets,
            uniform_width=uniform_width,
        )
        return grad_atom, None
    assert atom is not None and atom_mask is not None
    return generic._run_atom_to_token_reduce_sorted_vjp(
        atom,
        atom_mask,
        mapping,
        permutation,
        inverse_permutation,
        grad_out,
        AtomTokenPlan("sorted", num_tokens, width, uniform_width=uniform_width),
        denominator_offset,
        normalize,
        need_grad_atom,
        token_offsets=token_offsets,
    )


@torch.library.register_fake(_atom_to_token_reduce_sorted_vjp)
def _atom_to_token_reduce_sorted_vjp_fake(
    atom,
    atom_mask,
    mapping,
    permutation,
    inverse_permutation,
    grad_out,
    token_offsets,
    num_tokens,
    width,
    uniform_width,
    denominator_offset,
    normalize,
    need_grad_atom,
    need_grad_mask,
):
    grad_atom = (
        grad_out.new_empty((*grad_out.shape[:-2], mapping.numel(), grad_out.shape[-1])) if need_grad_atom else None
    )
    return grad_atom, atom_mask.new_empty(atom_mask.shape) if need_grad_mask else None


class _SortedAtomToTokenReduction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        atom: Tensor,
        atom_mask: Tensor | None,
        atom_to_token: Tensor,
        permutation: Tensor | None,
        inverse_permutation: Tensor | None,
        plan: AtomTokenPlan,
        denominator_offset: float,
        normalize: bool,
        launch_plan: AtomToTokenReductionPlan | None = None,
        token_offsets: Tensor | None = None,
    ) -> Tensor:
        need_grad_mask = atom_mask is not None and ctx.needs_input_grad[1]
        semantic = launch_plan is None and (is_compiling() or not generic._plain_atom_call(atom, atom_mask))
        if launch_plan is None and not semantic:
            launch_plan = generic._resolve_atom_to_token_plan(atom, atom_mask, plan)
        save_statistics = normalize and need_grad_mask
        if semantic:
            output, statistics = _atom_to_token_reduce_sorted_forward(
                atom,
                atom_mask,
                atom_to_token,
                permutation,
                token_offsets,
                plan.num_tokens,
                plan.width,
                plan.uniform_width,
                denominator_offset,
                normalize,
                save_statistics,
            )
        else:
            statistics = (
                generic._mean_forward_statistics(atom, atom.shape[0] * plan.num_tokens, atom_mask)
                if save_statistics
                else None
            )
            output = generic._atom_to_token_reduce_sorted_forward(
                atom,
                atom_mask,
                atom_to_token,
                permutation,
                plan.num_tokens,
                plan.width,
                denominator_offset,
                normalize,
                launch_plan,
                token_offsets,
                uniform_width=plan.uniform_width,
                statistics=statistics,
            )
        ctx.save_for_backward(
            atom_mask,
            atom_to_token,
            permutation,
            inverse_permutation,
            atom if need_grad_mask else None,
            token_offsets,
            statistics,
        )
        ctx.need_grad_atom = ctx.needs_input_grad[0]
        ctx.need_grad_mask = need_grad_mask
        ctx.semantic = semantic
        ctx.launch_plan = launch_plan
        ctx.plan = plan
        ctx.denominator_offset = denominator_offset
        ctx.normalize = normalize
        return output

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        atom_mask, atom_to_token, permutation, inverse_permutation, atom, token_offsets, statistics = ctx.saved_tensors
        higher_order = torch.is_grad_enabled()
        if higher_order and atom_mask is None and ctx.need_grad_atom:
            # Keep the VJP differentiable with respect to the incoming cotangent.
            grad_atom = generic._differentiable_unweighted_sorted_backward(
                grad_out,
                atom_to_token,
                inverse_permutation,
                token_offsets,
                ctx.denominator_offset,
                ctx.normalize,
                uniform_width=ctx.plan.uniform_width,
            )
            return (grad_atom,) + (None,) * (len(ctx.needs_input_grad) - 1)
        if ctx.normalize and ctx.need_grad_mask and not higher_order:
            assert statistics is not None
            backward = (
                _atom_to_token_mean_fragment_vjp if ctx.semantic else generic._run_atom_to_token_mean_fragment_vjp
            )
            grad_atom, grad_mask = backward(
                atom,
                atom_mask,
                grad_out,
                statistics,
                token_offsets,
                permutation,
                atom_to_token,
                atom.shape[0],
                ctx.plan.uniform_width,
                ctx.denominator_offset,
                ctx.need_grad_atom,
            )
            return (grad_atom, grad_mask) + (None,) * (len(ctx.needs_input_grad) - 2)
        launch_plan = None if ctx.semantic or higher_order else ctx.launch_plan
        if ctx.need_grad_mask and not higher_order and grad_out.dtype == atom.dtype:
            operands = (atom, atom_mask, atom_to_token, permutation, inverse_permutation, grad_out)
            grad_atom, grad_mask = (
                _atom_to_token_reduce_sorted_vjp(
                    *operands,
                    token_offsets,
                    ctx.plan.num_tokens,
                    ctx.plan.width,
                    ctx.plan.uniform_width,
                    ctx.denominator_offset,
                    ctx.normalize,
                    ctx.need_grad_atom,
                    True,
                )
                if ctx.semantic
                else generic._run_atom_to_token_reduce_sorted_vjp(
                    *operands,
                    ctx.plan,
                    ctx.denominator_offset,
                    ctx.normalize,
                    ctx.need_grad_atom,
                    launch_plan,
                    token_offsets,
                )
            )
            gradients = (grad_atom, grad_mask, None, None, None, None, None, None)
            return gradients + (None,) * (len(ctx.needs_input_grad) - len(gradients))
        grad_atom = None
        if ctx.need_grad_atom:
            if ctx.semantic and not higher_order:
                grad_atom, _ = _atom_to_token_reduce_sorted_vjp(
                    None,
                    atom_mask,
                    atom_to_token,
                    permutation,
                    inverse_permutation,
                    grad_out,
                    token_offsets,
                    ctx.plan.num_tokens,
                    ctx.plan.width,
                    ctx.plan.uniform_width,
                    ctx.denominator_offset,
                    ctx.normalize,
                    True,
                    False,
                )
            else:
                grad_atom = generic._atom_to_token_reduce_sorted_backward(
                    grad_out,
                    atom_mask,
                    atom_to_token,
                    permutation,
                    inverse_permutation,
                    ctx.plan.num_tokens,
                    ctx.plan.width,
                    ctx.denominator_offset,
                    ctx.normalize,
                    launch_plan,
                    token_offsets,
                    uniform_width=ctx.plan.uniform_width,
                )
        grad_mask = None
        if ctx.need_grad_mask:
            grad_mask = triton_atom_to_token_reduce_mask_backward(
                atom,
                atom_mask,
                atom_to_token,
                permutation,
                inverse_permutation,
                grad_out,
                ctx.plan.num_tokens,
                ctx.plan.kind,
                ctx.plan.width,
                ctx.denominator_offset,
                ctx.normalize,
                ctx.semantic,
                launch_plan,
            )
        gradients = (grad_atom, grad_mask, None, None, None, None, None, None)
        return gradients + (None,) * (len(ctx.needs_input_grad) - len(gradients))


class _InterleavedAtomToTokenReduction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        atom: Tensor,
        atom_mask: Tensor | None,
        plan: AtomTokenPlan,
        denominator_offset: float,
        normalize: bool,
    ) -> Tensor:
        need_grad_mask = atom_mask is not None and ctx.needs_input_grad[1]
        output = generic._atom_to_token_reduce_interleaved_forward(
            atom,
            atom_mask,
            plan.num_tokens,
            plan.width,
            denominator_offset,
            normalize,
        )
        ctx.save_for_backward(atom_mask, atom if need_grad_mask else None)
        ctx.need_grad_atom = ctx.needs_input_grad[0]
        ctx.need_grad_mask = need_grad_mask
        ctx.semantic = is_compiling() or not generic._plain_atom_call(atom, atom_mask)
        ctx.plan = plan
        ctx.denominator_offset = denominator_offset
        ctx.normalize = normalize
        return output

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        atom_mask, atom = ctx.saved_tensors
        grad_atom = None
        if ctx.need_grad_atom:
            grad_atom = generic._atom_to_token_reduce_interleaved_backward(
                grad_out.contiguous(),
                atom_mask,
                ctx.plan.num_tokens,
                ctx.plan.width,
                ctx.denominator_offset,
                ctx.normalize,
            )

        grad_mask = None
        if ctx.need_grad_mask:
            grad_mask = triton_atom_to_token_reduce_mask_backward(
                atom,
                atom_mask,
                None,
                None,
                None,
                grad_out,
                ctx.plan.num_tokens,
                ctx.plan.kind,
                ctx.plan.width,
                ctx.denominator_offset,
                ctx.normalize,
                ctx.semantic,
            )
        return grad_atom, grad_mask, None, None, None


_NESTED_ATOM_TO_TOKEN_FORWARD_SCHEMA = (
    "(Tensor atom, Tensor? atom_mask, Tensor atom_to_token, Tensor atom_offsets, Tensor token_offsets, "
    "SymInt total_tokens, float denominator_offset, bool normalize, bool save_statistics, bool save_numerator, "
    "bool save_offsets, Tensor layout_validation, SymInt[]? atom_shape, SymInt[]? mapping_shape, "
    "SymInt[]? mask_shape, bool copy_mapping, bool copy_mask, bool save_prepared) "
    "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_nested_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_NESTED_ATOM_TO_TOKEN_FORWARD_SCHEMA,
)
def _atom_to_token_reduce_nested_forward(
    atom,
    atom_mask,
    atom_to_token,
    atom_offsets,
    token_offsets,
    total_tokens,
    denominator_offset,
    normalize,
    save_statistics,
    save_numerator,
    save_offsets,
    layout_validation,
    atom_shape,
    mapping_shape,
    mask_shape,
    copy_mapping,
    copy_mask,
    save_prepared,
):
    # Keep the CPU layout check in compiled calls.
    del layout_validation
    active = atom.numel() != 0 and total_tokens != 0
    if atom_shape is not None:
        atom = atom.view(atom_shape)
    packed_mapping = nested_reduce._prepare_point_copy(
        atom_to_token, mapping_shape if copy_mapping else None, active=active, save=save_prepared
    )
    if active and mapping_shape is not None and not copy_mapping:
        atom_to_token = atom_to_token.view(mapping_shape)
    packed_mask = nested_reduce._prepare_point_copy(
        atom_mask, mask_shape if copy_mask else None, active=active, save=save_prepared
    )
    prepared_mask = packed_mask if packed_mask is not None else atom_mask
    if active and mask_shape is not None and not copy_mask:
        assert atom_mask is not None
        prepared_mask = atom_mask.view(mask_shape)
    output = nested_reduce._run_forward(
        atom,
        prepared_mask,
        atom_to_token if packed_mapping is None else packed_mapping,
        atom_offsets,
        token_offsets,
        total_tokens,
        denominator_offset,
        normalize,
        save_statistics,
        save_numerator,
        save_offsets,
    )
    return (*output, packed_mapping if save_prepared else None, packed_mask if save_prepared else None)


@torch.library.register_fake(_atom_to_token_reduce_nested_forward)
def _atom_to_token_reduce_nested_forward_fake(
    atom,
    atom_mask,
    atom_to_token,
    atom_offsets,
    token_offsets,
    total_tokens,
    denominator_offset,
    normalize,
    save_statistics,
    save_numerator,
    save_offsets,
    layout_validation,
    atom_shape,
    mapping_shape,
    mask_shape,
    copy_mapping,
    copy_mask,
    save_prepared,
):
    live = torch.sym_min(1, atom.numel()) * torch.sym_min(1, total_tokens)
    return (
        *nested_reduce._allocate_nested_outputs(
            atom, atom_mask, total_tokens, save_statistics, save_numerator, save_offsets, atom_shape
        ),
        (
            nested_reduce._allocate_point_copy(atom_to_token, mapping_shape, live)
            if save_prepared and copy_mapping
            else None
        ),
        nested_reduce._allocate_point_copy(atom_mask, mask_shape, live) if save_prepared and copy_mask else None,
    )


_NESTED_ATOM_TO_TOKEN_BACKWARD_SCHEMA = (
    "(Tensor grad_out, Tensor? atom, Tensor? atom_mask, Tensor atom_to_token, "
    "Tensor atom_offsets, Tensor token_offsets, "
    "Tensor? starts, Tensor? statistics, SymInt total_atoms, float denominator_offset, bool normalize, "
    "bool need_atom, bool need_mask, SymInt[]? mask_gradient_shape, SymInt[]? mask_view_shape, "
    "SymInt[]? atom_gradient_shape) -> (Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_atom_to_token_reduce_nested_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_NESTED_ATOM_TO_TOKEN_BACKWARD_SCHEMA,
)
def _atom_to_token_reduce_nested_backward(
    grad_out,
    atom,
    atom_mask,
    atom_to_token,
    atom_offsets,
    token_offsets,
    starts,
    statistics,
    total_atoms,
    denominator_offset,
    normalize,
    need_atom,
    need_mask,
    mask_gradient_shape,
    mask_view_shape,
    atom_gradient_shape,
):
    return nested_reduce._run_backward(
        grad_out,
        atom,
        atom_mask,
        atom_to_token,
        atom_offsets,
        token_offsets,
        starts,
        statistics,
        total_atoms,
        denominator_offset,
        normalize,
        need_atom,
        need_mask,
        mask_gradient_shape,
        mask_view_shape,
        atom_gradient_shape,
    )


@torch.library.register_fake(_atom_to_token_reduce_nested_backward)
def _atom_to_token_reduce_nested_backward_fake(
    grad_out,
    atom,
    atom_mask,
    atom_to_token,
    atom_offsets,
    token_offsets,
    starts,
    statistics,
    total_atoms,
    denominator_offset,
    normalize,
    need_atom,
    need_mask,
    mask_gradient_shape,
    mask_view_shape,
    atom_gradient_shape,
):
    return (
        (
            grad_out.new_empty(
                (total_atoms, *grad_out.shape[1:]) if atom_gradient_shape is None else atom_gradient_shape
            )
            if need_atom
            else None
        ),
        (
            atom_mask.new_empty(
                compact_shape(
                    atom_mask.shape if mask_gradient_shape is None else mask_gradient_shape,
                    nested_reduce._nested_adjoint_activity(grad_out, total_atoms),
                )
            )
            if need_mask and atom_mask is not None
            else None
        ),
    )


def _atom_to_token_reduce_nested_setup_context(ctx, inputs, output) -> None:
    atom, atom_mask, atom_to_token, atom_offsets, token_offsets, _, denominator_offset, normalize = inputs[:8]
    _result, starts, statistics, *packed = output
    packed_mapping, packed_mask = packed if packed else (None, None)
    ctx.input_count = len(inputs)
    ctx.semantic = True
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*(value for value in (starts, statistics, *packed) if value is not None))
    ctx.need_atom = ctx.needs_input_grad[0]
    ctx.need_mask = atom_mask is not None and ctx.needs_input_grad[1]
    atom_shape, _, mask_shape, _, copy_mask = inputs[-6:-1] if packed else (None, None, None, False, False)
    ctx.atom_gradient_shape = None if atom_shape is None else atom.shape
    ctx.mask_gradient_shape = None if atom_mask is None or mask_shape is None else atom_mask.shape
    ctx.mask_view_shape = None if copy_mask else mask_shape
    ctx.save_for_backward(
        atom if ctx.need_mask else None,
        atom_mask if packed_mask is None else packed_mask,
        atom_to_token if packed_mapping is None else packed_mapping,
        atom_offsets,
        token_offsets,
        starts,
        statistics,
    )
    ctx.total_atoms = atom.shape[0] if atom_shape is None else atom_shape[0]
    ctx.denominator_offset = denominator_offset
    ctx.normalize = normalize


def _atom_to_token_reduce_nested_autograd_backward(ctx, grad_out, _grad_starts, _grad_statistics, *_grad_packed):
    if grad_out is None:
        return (None,) * ctx.input_count
    backward = (
        _atom_to_token_reduce_nested_backward
        if ctx.semantic or torch.is_grad_enabled()
        else nested_reduce._run_backward
    )
    saved = ctx.saved_tensors
    grad_atom, grad_mask = backward(
        grad_out,
        *saved,
        ctx.total_atoms,
        ctx.denominator_offset,
        ctx.normalize,
        ctx.need_atom,
        ctx.need_mask,
        ctx.mask_gradient_shape,
        ctx.mask_view_shape,
        ctx.atom_gradient_shape,
    )
    if grad_mask is not None:
        atom_mask = saved[1]
        assert atom_mask is not None
        live = nested_reduce._nested_adjoint_activity(grad_out, ctx.total_atoms)
        if not statically_known_true(live == 1):
            shape = atom_mask.shape if ctx.mask_gradient_shape is None else ctx.mask_gradient_shape
            grad_mask = restore_compact_view(grad_mask, shape, live)
    return (grad_atom, grad_mask) + (None,) * (ctx.input_count - 2)


torch.library.register_autograd(
    _atom_to_token_reduce_nested_forward,
    _atom_to_token_reduce_nested_autograd_backward,
    setup_context=_atom_to_token_reduce_nested_setup_context,
)


class _NestedAtomToTokenReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *arguments):
        output = nested_reduce._run_forward(*arguments)
        _atom_to_token_reduce_nested_setup_context(ctx, arguments, output)
        ctx.semantic = False
        return output

    @staticmethod
    def backward(ctx, grad_out, grad_starts, grad_statistics):
        return _atom_to_token_reduce_nested_autograd_backward(ctx, grad_out, grad_starts, grad_statistics)


def triton_atom_to_token_reduce_nested(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    total_tokens: int,
    denominator_offset: float,
    normalize: bool,
    layout_validation: Tensor,
    *,
    atom_shape: tuple[int, ...] | None,
    mapping_shape: tuple[int, ...] | None,
    mask_shape: tuple[int, ...] | None,
    copy_mapping: bool,
    copy_mask: bool,
) -> Tensor:
    need_grad = tensors_need_grad(atom, atom_mask)
    need_grad_mask = need_grad and atom_mask is not None and atom_mask.requires_grad
    arguments = (
        atom,
        atom_mask,
        atom_to_token,
        atom_offsets,
        token_offsets,
        total_tokens,
        float(denominator_offset),
        normalize,
        normalize and atom_mask is not None and need_grad,
        normalize and need_grad_mask,
        normalize and atom_mask is None and need_grad,
    )
    if (
        not is_compiling()
        and atom_shape is None
        and mapping_shape is None
        and mask_shape is None
        and generic._plain_atom_call(atom, atom_mask, atom_to_token, atom_offsets, token_offsets)
    ):
        if need_grad:
            return _NestedAtomToTokenReduction.apply(*arguments)[0]
        return nested_reduce._run_forward(*arguments)[0]
    return _atom_to_token_reduce_nested_forward(
        *arguments, layout_validation, atom_shape, mapping_shape, mask_shape, copy_mapping, copy_mask, need_grad
    )[0]


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_atom_to_token_reduce_regular_forward",
    "_atom_to_token_reduce_regular_backward",
    "_atom_to_token_reduce_mask_backward",
    "_atom_to_token_reduce_batched_forward",
    "_atom_to_token_reduce_batched_backward",
    "_atom_to_token_reduce_batched_mask_backward",
    "_atom_to_token_mean_fragment_vjp",
    "_atom_to_token_reduce_sorted_forward",
    "_atom_to_token_reduce_sorted_vjp",
    "_atom_to_token_reduce_nested_forward",
    "_atom_to_token_reduce_nested_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
