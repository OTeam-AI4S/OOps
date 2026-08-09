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

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    STANDARD_FLOAT_DTYPES,
    compact_shape,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    cuda_device_context,
    tensors_share_device,
)
from oops.runtime.operands import _kernel_operand

from .generic import _forward_partials, _mean_forward_statistics, _supports_relations
from .nested_kernels import (
    _atom_to_token_reduce_nested_atom_vjp,
    _atom_to_token_reduce_nested_mask_vjp,
    _atom_to_token_reduce_nested_segment_finish,
    _atom_to_token_reduce_nested_segment_forward,
)
from .profiles import NESTED_ATOM_TO_TOKEN_REDUCTION
from .schedule import NestedAtomToTokenReductionPlan, NestedAtomToTokenReductionProblem
from .stable_radix import _maybe_monotone_atom_ordering


def supports_atom_to_token_reduce_nested(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    *,
    empty: bool,
    atom_shape: tuple[int, ...] | None,
    mapping_shape: tuple[int, ...] | None,
    mask_shape: tuple[int, ...] | None,
) -> bool:
    logical_atom = atom.shape if atom_shape is None else atom_shape
    logical_mapping = atom_to_token.shape if mapping_shape is None else mapping_shape
    if (
        not atom.is_cuda
        or len(logical_atom) not in (2, 3)
        or (not empty and not atom.is_contiguous())
        or atom.dtype not in STANDARD_FLOAT_DTYPES
        or not tensors_share_device(atom, atom_mask, atom_to_token, atom_offsets, token_offsets)
        or atom_to_token.dtype is not torch.long
        or len(logical_mapping) != 1
        or (not empty and mapping_shape is None and not atom_to_token.is_contiguous())
        or any(
            operand.dtype != torch.long or operand.dim() != 1 or not operand.is_contiguous()
            for operand in (atom_offsets, token_offsets)
        )
    ):
        return False
    if not _supports_relations(
        logical_mapping[0] == logical_atom[0],
        atom_offsets.shape[0] == token_offsets.shape[0],
        atom_offsets.shape[0] > 0,
    ):
        return False
    if atom_mask is None:
        return True
    logical_mask = atom_mask.shape if mask_shape is None else mask_shape
    if (
        len(logical_mask) not in (1, 2)
        or (len(logical_atom) == 2 and len(logical_mask) != 1)
        or (not empty and mask_shape is None and not atom_mask.is_contiguous())
        or atom_mask.is_complex()
    ):
        return False
    if not _supports_relations(logical_mask[0] == logical_atom[0]):
        return False
    return len(logical_mask) == 1 or _supports_relations((logical_mask[1] == 1) | (logical_mask[1] == logical_atom[1]))


def _allocate_nested_outputs(
    atom: Tensor,
    mask: Tensor | None,
    tokens: int,
    save_statistics: bool,
    save_numerator: bool,
    save_offsets: bool,
    atom_shape: tuple[int, ...] | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    shape = atom.shape if atom_shape is None else atom_shape
    output = atom.new_empty((tokens, *shape[1:]))
    active = torch.sym_min(atom.numel(), 1)
    rows = math.prod(output.shape[:-1]) * active
    return (
        output,
        atom.new_empty(((tokens + 1) * active,), dtype=torch.long) if save_offsets else None,
        _mean_forward_statistics(output, rows, mask, save_numerator=save_numerator) if save_statistics else None,
    )


def _allocate_point_copy(values: Tensor | None, shape: tuple[int, ...] | None, live: int) -> Tensor | None:
    if values is None or shape is None:
        return None
    return torch.empty(compact_shape(shape, live), device=values.device, dtype=values.dtype)


def _prepare_point_copy(
    values: Tensor | None, shape: tuple[int, ...] | None, *, active: bool, save: bool
) -> Tensor | None:
    if values is None or shape is None:
        return None
    if not active:
        return _allocate_point_copy(values, shape, 0) if save else None
    return torch.empty(values.shape, device=values.device, dtype=values.dtype).copy_(values).reshape(shape)


def _run_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    num_tokens: int,
    denominator_offset: float,
    normalize: bool,
    save_statistics: bool,
    save_numerator: bool,
    save_offsets: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    with cuda_device_context(atom.device):
        if num_tokens == 0 or atom.numel() == 0:
            output, starts, statistics = _allocate_nested_outputs(
                atom, atom_mask, num_tokens, save_statistics, save_numerator, save_offsets
            )
            return output.zero_(), starts, statistics
        atom = _kernel_operand(atom)
        atom_mask = _kernel_operand(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        atom_offsets, token_offsets = _kernel_operand(atom_offsets), _kernel_operand(token_offsets)
        plan = _plan(atom, atom.shape[0], num_tokens, atom_mask is not None)
        problem = plan.problem
        output = atom.new_empty((num_tokens, *atom.shape[1:]))
        statistics = (
            _mean_forward_statistics(atom, plan.segment_rows, atom_mask, save_numerator=save_numerator)
            if save_statistics
            else None
        )
        order, starts = _maybe_monotone_atom_ordering(
            atom_to_token, num_tokens, compact_order=True, offsets=(atom_offsets, token_offsets)
        )
        workers = cuda_device_caps(atom.device).resources.multiprocessor_count or 1
        tasks = plan.segment_tiles * plan.feature_tiles
        parts = min(_ceil_div(problem.total_atoms, plan.block_atoms * 32), _ceil_div(workers * 2, tasks))
        partial, partial_count, count_words = _forward_partials(
            atom,
            atom_mask,
            plan.segment_rows,
            parts,
            problem.total_atoms,
            normalize=normalize,
            save_statistics=save_statistics,
        )
        unsigned_count = atom_mask is not None and atom_mask.dtype is torch.uint64
        _atom_to_token_reduce_nested_segment_forward[_grid(tasks * parts)](
            atom,
            atom_mask if atom_mask is not None else atom,
            order if order is not None else starts,
            starts,
            output,
            partial,
            partial_count,
            statistics,
            tasks * parts,
            plan.segment_rows,
            problem.channels,
            plan.feature_tiles,
            problem.sample_size,
            _mask_samples(atom_mask),
            parts,
            plan.block_segments,
            plan.block_atoms,
            plan.block_channels,
            problem.has_atom_mask,
            normalize,
            denominator_offset,
            save_statistics,
            save_numerator,
            count_words,
            order is not None,
            num_warps=plan.num_warps,
        )
        if partial is not None:
            _atom_to_token_reduce_nested_segment_finish[_grid(plan.segment_rows * plan.feature_tiles)](
                partial,
                partial_count,
                starts,
                output,
                statistics,
                plan.segment_rows,
                problem.channels,
                plan.feature_tiles,
                problem.sample_size,
                parts,
                _next_power_of_two(parts),
                plan.block_channels,
                normalize,
                denominator_offset,
                not problem.has_atom_mask,
                save_statistics,
                save_numerator,
                count_words,
                unsigned_count,
                num_warps=plan.num_warps,
            )
        return output, starts if save_offsets else None, statistics


def _nested_adjoint_activity(grad_out: Tensor, total_atoms: int) -> int:
    return torch.sym_min(1, grad_out.numel()) * torch.sym_min(1, total_atoms)


def _run_backward(
    grad_out: Tensor,
    atom: Tensor | None,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    starts: Tensor | None,
    statistics: Tensor | None,
    total_atoms: int,
    denominator_offset: float,
    normalize: bool,
    need_atom: bool,
    need_mask: bool,
    mask_gradient_shape: tuple[int, ...] | None = None,
    mask_view_shape: tuple[int, ...] | None = None,
    atom_gradient_shape: tuple[int, ...] | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    with cuda_device_context(grad_out.device):
        packed_atom_shape = (total_atoms, *grad_out.shape[1:])
        grad_atom = grad_out.new_empty(packed_atom_shape) if need_atom else None
        empty = grad_out.numel() == 0 or total_atoms == 0
        grad_mask = (
            torch.empty(
                compact_shape(atom_mask.shape if mask_gradient_shape is None else mask_gradient_shape, int(not empty)),
                dtype=atom_mask.dtype,
                device=atom_mask.device,
            )
            if need_mask and atom_mask is not None
            else None
        )
        if empty:
            if grad_atom is not None and atom_gradient_shape is not None:
                grad_atom = grad_atom.view(atom_gradient_shape)
            return (None if grad_atom is None else grad_atom.zero_(), None if grad_mask is None else grad_mask.zero_())
        grad_out, atom_to_token = _kernel_operand(grad_out), _kernel_operand(atom_to_token)
        if atom_to_token.ndim != 1:
            atom_to_token = atom_to_token.view(total_atoms)
        atom_offsets, token_offsets = _kernel_operand(atom_offsets), _kernel_operand(token_offsets)
        atom_mask = _kernel_operand(atom_mask)
        if mask_view_shape is not None:
            assert atom_mask is not None
            atom_mask = atom_mask.view(mask_view_shape)
        starts, statistics = _kernel_operand(starts), _kernel_operand(statistics)
        samples = atom_offsets.numel() - 1
        metadata = (atom_offsets, token_offsets, samples, samples.bit_length())
        plan = _plan(grad_out, total_atoms, grad_out.shape[0], atom_mask is not None)
        problem = plan.problem
        mask_samples = _mask_samples(atom_mask)
        if grad_atom is not None and grad_mask is None:
            atom_tiles = _ceil_div(total_atoms * problem.sample_size, plan.block_atoms)
            _atom_to_token_reduce_nested_atom_vjp[_grid(atom_tiles * plan.feature_tiles)](
                grad_out,
                atom_mask if atom_mask is not None else grad_out,
                atom_to_token,
                metadata,
                starts,
                statistics,
                grad_atom,
                total_atoms,
                problem.total_tokens,
                problem.channels,
                plan.feature_tiles,
                problem.sample_size,
                mask_samples,
                plan.block_atoms,
                plan.block_channels,
                problem.has_atom_mask,
                normalize,
                denominator_offset,
                num_warps=plan.num_warps,
            )
        if grad_mask is not None:
            assert atom is not None
            atom = _kernel_operand(atom)
            if atom_gradient_shape is not None:
                atom = atom.view(packed_atom_shape)
            _atom_to_token_reduce_nested_mask_vjp[_grid(_ceil_div(total_atoms * mask_samples, plan.mask_block_atoms))](
                atom,
                atom_to_token,
                metadata,
                statistics,
                grad_out,
                grad_mask,
                total_atoms,
                problem.total_tokens,
                problem.channels,
                problem.sample_size,
                mask_samples,
                plan.mask_block_atoms,
                plan.block_channels,
                normalize,
                denominator_offset,
                grad_atom=grad_atom,
                weights=atom_mask,
                num_warps=plan.num_warps,
            )
        if grad_atom is not None and atom_gradient_shape is not None:
            grad_atom = grad_atom.view(atom_gradient_shape)
        return grad_atom, grad_mask


def _plan(tensor: Tensor, total_atoms: int, total_tokens: int, has_mask: bool) -> NestedAtomToTokenReductionPlan:
    problem = NestedAtomToTokenReductionProblem(
        total_atoms, total_tokens, math.prod(tensor.shape[1:-1]), tensor.shape[-1], tensor.dtype, has_mask
    )
    schedule = NESTED_ATOM_TO_TOKEN_REDUCTION
    target = cuda_device_caps_if_needed(tensor.device, schedule.target_changes_plan(problem))
    return schedule.resolve(problem, target=target)


def _grid(tasks: int) -> tuple[int]:
    return (min(tasks, CUDA_MAX_GRID_X),)


def _mask_samples(mask: Tensor | None) -> int:
    return 1 if mask is None or mask.dim() == 1 else mask.shape[1]
