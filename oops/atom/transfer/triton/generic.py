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
from dataclasses import replace
from functools import lru_cache
from typing import overload

import torch
from torch import Tensor
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.core._math import _ceil_div, _next_power_of_two
from oops.runtime import (
    CUDA_MAX_GRID_X,
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    cuda_device_context,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    require_shape,
    tensors_share_device,
)
from oops.runtime.operands import _kernel_operand

from ...layout import AtomTokenPlan
from . import kernel
from .profiles import ATOM_TO_TOKEN_REDUCTION, BATCHED_ATOM_TO_TOKEN_REDUCTION
from .schedule import (
    AtomToTokenReductionKind,
    AtomToTokenReductionPlan,
    AtomToTokenReductionProblem,
    AtomToTokenReductionSchedule,
    BatchedAtomToTokenReductionPlan,
    BatchedAtomToTokenReductionProblem,
)
from .stable_radix import _stable_atom_ordering

_MASK_VJP_REGULAR = 0


_MASK_VJP_INTERLEAVED = 1


_MASK_VJP_SORTED = 2


_MASK_VJP_KINDS: dict[int, AtomToTokenReductionKind] = {
    _MASK_VJP_REGULAR: "regular",
    _MASK_VJP_INTERLEAVED: "interleaved",
    _MASK_VJP_SORTED: "sorted",
}


def _launch_reduction_pages(kernel, grid, *operands, **config):
    if grid[0] <= CUDA_MAX_GRID_X:
        kernel.run(*operands, grid=grid, warmup=False, **config)
        return
    for first in range(0, grid[0], CUDA_MAX_GRID_X):
        rows = min(grid[0] - first, CUDA_MAX_GRID_X)
        kernel.run(*operands, grid=(rows, *grid[1:]), warmup=False, program_offsets=(first, 0), **config)


def _plain_atom_call(*operands: Tensor | None) -> bool:
    tensors = tuple(tensor for tensor in operands if tensor is not None)
    return (
        all(type(tensor) in (Tensor, torch.nn.Parameter) for tensor in tensors)
        and not is_in_torch_dispatch_mode()
        and not torch.overrides.has_torch_function(tensors)
        and not functorch_transforms_active()
        and not forward_mode_active(*tensors)
    )


@overload
def _kernel_mask(atom_mask: None) -> None: ...


@overload
def _kernel_mask(atom_mask: Tensor) -> Tensor: ...


def _kernel_mask(atom_mask: Tensor | None) -> Tensor | None:
    if atom_mask is None:
        return None
    atom_mask = atom_mask.resolve_neg()
    if atom_mask.is_contiguous() or _mask_batch_repeat(atom_mask) is not None:
        return atom_mask
    return atom_mask.contiguous()


def _mask_execution_plan(plan: AtomToTokenReductionPlan, atom_mask: Tensor | None) -> AtomToTokenReductionPlan:
    repeat = 1 if atom_mask is None or atom_mask.is_contiguous() else _planned_mask_batch_repeat(atom_mask)
    if repeat == plan.problem.mask_batch_repeat:
        return plan
    return ATOM_TO_TOKEN_REDUCTION.resolve(replace(plan.problem, mask_batch_repeat=repeat))


@lru_cache(maxsize=256)
def _prepared_atom_to_token_plan(
    schedule: AtomToTokenReductionSchedule,
    layout_plan: AtomTokenPlan,
    atom_shape: tuple[int, ...],
    atom_stride: tuple[int, ...],
    atom_dtype: torch.dtype,
    atom_device: torch.device,
    mapping_shape: tuple[int, ...],
    mapping_stride: tuple[int, ...],
    mapping_dtype: torch.dtype,
    mapping_device: torch.device,
    mask_shape: tuple[int, ...] | None,
    mask_stride: tuple[int, ...] | None,
    mask_dtype: torch.dtype | None,
    mask_device: torch.device | None,
    normalize: bool,
) -> AtomToTokenReductionPlan | BatchedAtomToTokenReductionPlan | None:
    if (
        atom_device.type != "cuda"
        or atom_dtype not in STANDARD_FLOAT_DTYPES
        or len(atom_shape) < 2
        or not _contiguous_shape_stride(atom_shape, atom_stride)
        or mapping_device != atom_device
        or mapping_dtype != torch.long
        or len(mapping_shape) != 1
        or mapping_shape[0] != atom_shape[-2]
        or mapping_shape[0] <= 0
        or not _contiguous_shape_stride(mapping_shape, mapping_stride)
        or layout_plan.kind not in ("regular", "sorted")
    ):
        return None
    channels = atom_shape[-1]
    batch = math.prod(atom_shape[:-2])
    if channels <= 0 or batch <= 0:
        return None
    repeat = 1
    if mask_shape is not None:
        if (
            mask_device != atom_device
            or mask_shape != atom_shape[:-1]
            or mask_dtype is None
            or mask_dtype.is_complex
            or mask_stride is None
        ):
            return None
        mask_repeat = _mask_shape_batch_repeat(mask_shape, mask_stride)
        if mask_repeat is None or mask_repeat <= 0 or batch % mask_repeat:
            return None
        repeat = mask_repeat
    problem = AtomToTokenReductionProblem(
        batch=batch,
        atoms=atom_shape[-2],
        num_tokens=layout_plan.num_tokens,
        channels=channels,
        dtype=atom_dtype,
        kind=layout_plan.kind,
        width=layout_plan.width,
        has_atom_mask=mask_shape is not None,
        mask_batch_repeat=repeat,
    )
    if not schedule.supports(problem):
        return None
    if problem.kind == "regular" and not problem.has_atom_mask and normalize:
        return _resolve_atom_to_token_batched_plan(_uniform_batched_problem(problem), atom_device)
    return schedule.resolve(problem)


def _contiguous_shape_stride(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        if size == 0:
            return True
        if size != 1:
            if step != expected:
                return False
            expected *= size
    return True


def _mask_shape_batch_repeat(shape: tuple[int, ...], stride: tuple[int, ...]) -> int | None:
    if stride[-1] != 1:
        return 1 if _contiguous_shape_stride(shape, stride) else None
    expected = shape[-1]
    repeat = 1
    broadcast_suffix = True
    for size, step in zip(reversed(shape[:-1]), reversed(stride[:-1])):
        if size == 1:
            continue
        if broadcast_suffix and step == 0:
            repeat *= size
            continue
        broadcast_suffix = False
        if step != expected:
            return None
        expected *= size
    return repeat


def _compatible_atom_to_token_offsets(
    token_offsets: Tensor | None,
    mapping: Tensor,
    num_tokens: int,
) -> Tensor | None:
    if (
        token_offsets is None
        or token_offsets.dim() != 1
        or token_offsets.dtype not in (torch.int32, torch.int64)
        or token_offsets.device != mapping.device
        or token_offsets.stride(0) < 0
    ):
        return None
    return token_offsets if _supports_relations(token_offsets.numel() == num_tokens + 1) else None


def _supports_relations(*relations: bool) -> bool:
    if is_compiling() or any(isinstance(relation, torch.SymBool) for relation in relations):
        for relation in relations:
            if relation is False:
                return False
            require_shape(relation, "atom-to-token dimensions must match the reduction layout")
        return True
    return all(relations)


def _supports_atom_to_token_reduce_indexed(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    plan: AtomTokenPlan,
) -> bool:

    if (
        not atom.is_cuda
        or not tensors_share_device(atom, atom_to_token, atom_mask)
        or not atom.is_contiguous()
        or atom.dim() < 2
        or atom.dtype not in STANDARD_FLOAT_DTYPES
        or not atom_to_token.is_cuda
        or not atom_to_token.is_contiguous()
        or atom_to_token.dtype != torch.long
        or atom_to_token.dim() != 1
    ):
        return False
    if not _supports_relations(atom_to_token.numel() == atom.shape[-2]):
        return False
    if not _supports_atom_mask(atom, atom_mask):
        return False
    return _supports_execution_plan(atom, atom_mask, plan)


def _supports_atom_to_token_reduce_interleaved(
    atom: Tensor,
    atom_mask: Tensor | None,
    *,
    num_tokens: int,
    atoms_per_token: int,
) -> bool:

    if (
        not atom.is_cuda
        or not atom.is_contiguous()
        or atom.dim() < 2
        or atom.dtype not in STANDARD_FLOAT_DTYPES
        or atoms_per_token <= 0
    ):
        return False
    if not _supports_relations(atom.shape[-2] == num_tokens * atoms_per_token):
        return False
    if not _supports_atom_mask(atom, atom_mask):
        return False
    return _supports_execution_plan(
        atom,
        atom_mask,
        AtomTokenPlan("interleaved", num_tokens, atoms_per_token),
    )


def _supports_atom_mask(atom: Tensor, atom_mask: Tensor | None) -> bool:
    if atom_mask is None:
        return True
    if (
        not atom_mask.is_cuda
        or atom_mask.device != atom.device
        or atom_mask.is_complex()
        or atom_mask.layout is not torch.strided
        or atom_mask.dim() != atom.dim() - 1
    ):
        return False
    return _supports_relations(*(left == right for left, right in zip(atom_mask.shape, atom.shape[:-1], strict=True)))


def _mask_batch_repeat(atom_mask: Tensor) -> int | None:

    if atom_mask.is_contiguous():
        return 1
    if atom_mask.stride(-1) != 1:
        return None
    expected_stride = atom_mask.shape[-1]
    repeat = 1
    in_broadcast_suffix = True
    for size, stride in reversed(tuple(zip(atom_mask.shape[:-1], atom_mask.stride()[:-1]))):
        if size == 1:
            continue
        if in_broadcast_suffix and stride == 0:
            repeat *= size
            continue
        in_broadcast_suffix = False
        if stride != expected_stride:
            return None
        expected_stride *= size
    return repeat


def _planned_mask_batch_repeat(atom_mask: Tensor | None) -> int:
    if atom_mask is None:
        return 1
    return _mask_batch_repeat(atom_mask) or 1


def _gather_atom_mask(atom_mask: Tensor, permutation: Tensor) -> Tensor:

    physical = atom_mask
    for dim, (size, stride) in enumerate(zip(atom_mask.shape[:-1], atom_mask.stride()[:-1])):
        if size > 1 and stride == 0:
            physical = physical.narrow(dim, 0, 1)
    return physical.contiguous().index_select(-1, permutation).expand(atom_mask.shape)


def _supports_execution_plan(
    atom: Tensor,
    atom_mask: Tensor | None,
    layout_plan: AtomTokenPlan,
) -> bool:
    if is_compiling():
        return True
    num_elements = atom.numel()
    if isinstance(num_elements, torch.SymInt) or num_elements == 0:
        return True
    return ATOM_TO_TOKEN_REDUCTION.supports(_atom_to_token_problem(atom, atom_mask, layout_plan))


def _atom_to_token_problem(
    atom: Tensor,
    atom_mask: Tensor | None,
    layout_plan: AtomTokenPlan,
) -> AtomToTokenReductionProblem:
    batch = math.prod(atom.shape[:-2]) if atom.dim() > 2 else 1
    return _make_atom_to_token_problem(
        batch=batch,
        atoms=atom.shape[-2],
        channels=atom.shape[-1],
        dtype=atom.dtype,
        atom_mask=atom_mask,
        layout_plan=layout_plan,
    )


def _grad_out_atom_to_token_problem(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atoms: int,
    layout_plan: AtomTokenPlan,
) -> AtomToTokenReductionProblem:
    batch = math.prod(grad_out.shape[:-2]) if grad_out.dim() > 2 else 1
    return _make_atom_to_token_problem(
        batch=batch,
        atoms=atoms,
        channels=grad_out.shape[-1],
        dtype=grad_out.dtype,
        atom_mask=atom_mask,
        layout_plan=layout_plan,
    )


def _make_atom_to_token_problem(
    *,
    batch: int,
    atoms: int,
    channels: int,
    dtype: torch.dtype,
    atom_mask: Tensor | None,
    layout_plan: AtomTokenPlan,
) -> AtomToTokenReductionProblem:
    return AtomToTokenReductionProblem(
        batch=batch,
        atoms=atoms,
        num_tokens=layout_plan.num_tokens,
        channels=channels,
        dtype=dtype,
        kind=layout_plan.kind,
        width=layout_plan.width,
        has_atom_mask=atom_mask is not None,
        mask_batch_repeat=_planned_mask_batch_repeat(atom_mask),
    )


def _supports_atom_to_token_reduce(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    plan: AtomTokenPlan,
) -> bool:

    if plan.kind == "interleaved":
        return _supports_atom_to_token_reduce_interleaved(
            atom,
            atom_mask,
            num_tokens=plan.num_tokens,
            atoms_per_token=plan.width,
        )
    return _supports_atom_to_token_reduce_indexed(atom, atom_to_token, atom_mask, plan)


def supports_atom_to_token_reduce_layout(plan: AtomTokenPlan, *, atoms: int) -> bool:

    return ATOM_TO_TOKEN_REDUCTION.supports_layout(
        plan.kind,
        atoms=int(atoms),
        num_tokens=plan.num_tokens,
        width=plan.width,
    )


def _atom_to_token_batched_problem(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    mapping_batch_repeat: int,
    num_tokens: int,
) -> BatchedAtomToTokenReductionProblem:
    batch = math.prod(atom.shape[:-2]) if atom.dim() > 2 else 1
    atoms = atom.shape[-2]
    mapping_batch = math.prod(atom.shape[: atom_to_token.dim() - 1])
    return BatchedAtomToTokenReductionProblem(
        batch=batch,
        mapping_batch=mapping_batch,
        mapping_batch_repeat=mapping_batch_repeat,
        atoms=atoms,
        num_tokens=num_tokens,
        channels=atom.shape[-1],
        dtype=atom.dtype,
        has_atom_mask=atom_mask is not None,
        mask_batch_repeat=_planned_mask_batch_repeat(atom_mask),
    )


def supports_atom_to_token_reduce_batched(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    *,
    num_tokens: int,
    mapping_batch_repeat: int,
) -> bool:

    if (
        not atom.is_cuda
        or not tensors_share_device(atom, atom_to_token, atom_mask)
        or atom.layout is not torch.strided
        or atom.dim() < 2
        or atom.dtype not in STANDARD_FLOAT_DTYPES
        or not atom_to_token.is_cuda
        or atom_to_token.layout is not torch.strided
        or atom_to_token.dtype != torch.long
        or atom_to_token.dim() < 1
        or not _supports_atom_mask(atom, atom_mask)
    ):
        return False
    if not _supports_relations(
        num_tokens >= 0,
        atom_to_token.shape[-1] == atom.shape[-2],
        mapping_batch_repeat >= 0,
        (atom.shape[-2] == 0) | (num_tokens > 0),
    ):
        return False
    if is_compiling():
        return True
    num_elements = atom.numel()
    if isinstance(num_elements, torch.SymInt) or isinstance(num_tokens, torch.SymInt) or num_elements == 0:
        return True
    problem = _atom_to_token_batched_problem(
        atom,
        atom_mask,
        atom_to_token,
        mapping_batch_repeat,
        num_tokens,
    )
    return BATCHED_ATOM_TO_TOKEN_REDUCTION.supports(problem)


def _uniform_batched_problem(problem: AtomToTokenReductionProblem) -> BatchedAtomToTokenReductionProblem:
    return BatchedAtomToTokenReductionProblem(
        batch=problem.batch,
        mapping_batch=1,
        mapping_batch_repeat=problem.batch,
        atoms=problem.atoms,
        num_tokens=problem.num_tokens,
        channels=problem.channels,
        dtype=problem.dtype,
        has_atom_mask=False,
        mask_batch_repeat=1,
    )


@lru_cache(maxsize=256)
def _resolve_atom_to_token_batched_plan(
    problem: BatchedAtomToTokenReductionProblem,
    device: torch.device,
) -> BatchedAtomToTokenReductionPlan:
    target = cuda_device_caps_if_needed(device, BATCHED_ATOM_TO_TOKEN_REDUCTION.target_changes_plan(problem))
    return BATCHED_ATOM_TO_TOKEN_REDUCTION.resolve(problem, target=target)


def _run_atom_to_token_reduce_mask_backward(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor | None,
    grad_out: Tensor,
    num_tokens: int,
    plan_kind: int,
    width: int,
    denominator_offset: float,
    normalize: bool,
    permutation: Tensor | None = None,
    launch_plan: AtomToTokenReductionPlan | None = None,
) -> Tensor:
    with cuda_device_context(atom.device):
        if atom.numel() == 0:
            return torch.zeros((), device=atom_mask.device, dtype=atom_mask.dtype).expand(atom_mask.shape)
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        grad_out = _kernel_operand(grad_out)
        permutation = _kernel_operand(permutation)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        kind = _MASK_VJP_KINDS.get(plan_kind)
        if kind is None:
            raise ValueError(f"unknown atom-to-token mask plan kind: {plan_kind}")
        if launch_plan is None:
            layout_plan = AtomTokenPlan(kind, num_tokens, width)
            launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, layout_plan))
        problem = launch_plan.problem
        atom_flat = atom.reshape(launch_plan.flat_atom_shape)
        grad_out_flat = grad_out.contiguous().reshape(launch_plan.flat_output_shape)
        if normalize:
            dtype = _mask_state_dtype(atom_mask)
            numerator = torch.empty(launch_plan.flat_output_shape, device=atom.device, dtype=dtype)
            raw_denominator = torch.empty((problem.batch, problem.num_tokens), device=atom.device, dtype=dtype)
        else:
            numerator = torch.empty((), device=atom.device, dtype=torch.float32)
            raw_denominator = numerator
        grad_mask = torch.empty(atom_mask.shape, device=atom_mask.device, dtype=atom_mask.dtype)
        index_pointer = atom if atom_to_token is None else atom_to_token
        if normalize:
            _launch_reduction_pages(
                kernel._atom_to_token_reduce_mask_state,
                launch_plan.segment_grid,
                atom_flat,
                atom_mask,
                index_pointer,
                numerator,
                raw_denominator,
                problem.atoms,
                problem.num_tokens,
                problem.channels,
                launch_plan.mask_plan_kind,
                problem.width,
                problem.mask_batch_repeat,
                launch_plan.max_iters,
                launch_plan.block_channels,
                launch_plan.block_atoms,
                permutation_ptr=permutation,
                has_permutation=permutation is not None,
                num_warps=launch_plan.num_warps,
            )
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_mask_backward,
            (problem.batch * problem.atoms,),
            atom_flat,
            index_pointer,
            numerator,
            raw_denominator,
            grad_out_flat,
            grad_mask,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            normalize,
            denominator_offset,
            launch_plan.mask_plan_kind,
            problem.width,
            launch_plan.block_channels,
            permutation_ptr=permutation,
            has_permutation=permutation is not None,
            num_warps=launch_plan.num_warps,
        )
        return grad_mask


def _mask_state_dtype(mask: Tensor | None) -> torch.dtype:
    return torch.float64 if mask is not None and mask.dtype == torch.float64 else torch.float32


def _mean_forward_statistics(
    atom: Tensor, sample_rows: int, mask: Tensor | None, *, save_numerator: bool = True
) -> Tensor:
    width = atom.shape[-1] + 1 if save_numerator else 1
    return torch.empty((sample_rows * width,), device=atom.device, dtype=_mask_state_dtype(mask))


def _forward_partials(
    atom: Tensor,
    mask: Tensor | None,
    rows: int,
    parts: int,
    atoms: int,
    *,
    normalize: bool,
    save_statistics: bool,
) -> tuple[Tensor | None, Tensor | None, int]:
    if parts <= 1:
        return None, None, 0
    keep_count = save_statistics or (normalize and mask is not None)
    count_words = 0
    if keep_count and mask is not None:
        if mask.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64):
            count_words = 1
        elif mask.dtype in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
            limits = torch.iinfo(mask.dtype)
            count_words = 1 + int(limits.bits == 64 or atoms * limits.max >= 1 << 63)
    width = atom.shape[-1] + int(keep_count and not count_words)
    partial = torch.empty(
        (rows, width, parts),
        device=atom.device,
        dtype=_mask_state_dtype(mask),
    )
    count = torch.empty((rows, count_words, parts), device=atom.device, dtype=torch.int64) if count_words else None
    return partial, count, count_words


def _batched_partitions(plan: BatchedAtomToTokenReductionPlan, device: torch.device, uniform_width: int) -> int:
    segments, y, z = plan.segment_grid
    workers = cuda_device_caps(device).resources.multiprocessor_count or 1
    return min(
        (
            _ceil_div(uniform_width, plan.block_atoms)
            if uniform_width
            else _ceil_div(plan.problem.atoms, plan.block_atoms * 32)
        ),
        _ceil_div(workers * 2, segments * y * z),
        max(1, CUDA_MAX_GRID_X // segments),
    )


def _launch_atom_to_token_reduce_batched_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor | None,
    plan: BatchedAtomToTokenReductionPlan,
    denominator_offset: float,
    normalize: bool,
    save_statistics: bool,
    save_numerator: bool = False,
    uniform_width: int = 0,
) -> tuple[Tensor, Tensor, Tensor | None]:
    atom = _kernel_operand(atom)
    atom_mask = _kernel_mask(atom_mask)
    atom_to_token = _kernel_operand(atom_to_token)
    repeat = _planned_mask_batch_repeat(atom_mask)
    if repeat != plan.problem.mask_batch_repeat:
        plan = _resolve_atom_to_token_batched_plan(replace(plan.problem, mask_batch_repeat=repeat), atom.device)
    problem = plan.problem
    flat_input = atom.dim() == 3
    atom_flat = atom if flat_input else atom.reshape(plan.flat_atom_shape)
    output = torch.empty(plan.flat_output_shape, device=atom.device, dtype=atom.dtype)
    sample_rows = plan.segment_grid[0]
    statistics = (
        _mean_forward_statistics(atom, sample_rows, atom_mask, save_numerator=save_numerator)
        if save_statistics
        else None
    )
    statistics_count_offset = sample_rows * problem.channels if save_numerator else 0
    if atom_to_token is None:
        token_offsets, permutation = atom_flat, None
    else:
        permutation, token_offsets = _stable_atom_ordering(
            atom_to_token.reshape(problem.mapping_batch, problem.atoms), problem.num_tokens, compact_order=True
        )
    mask_pointer = atom_flat if atom_mask is None else atom_mask
    partitions = _batched_partitions(plan, atom.device, uniform_width)
    partial, partial_count, count_words = _forward_partials(
        atom,
        atom_mask,
        sample_rows,
        partitions,
        problem.atoms,
        normalize=normalize,
        save_statistics=save_statistics,
    )
    _, y, z = plan.segment_grid
    _launch_reduction_pages(
        kernel._atom_to_token_reduce_batched_forward,
        (sample_rows * partitions, y, z),
        atom_flat,
        mask_pointer,
        token_offsets,
        permutation,
        output,
        problem.atoms,
        problem.num_tokens,
        problem.channels,
        problem.mapping_batch_repeat,
        problem.has_atom_mask,
        problem.mask_batch_repeat,
        normalize,
        float(denominator_offset),
        plan.block_channels,
        plan.block_atoms,
        num_warps=plan.num_warps,
        statistics_ptr=statistics,
        statistics_count_offset=statistics_count_offset,
        save_statistics=save_statistics,
        save_numerator=save_numerator,
        partial=partial,
        partial_count=partial_count,
        count_words=count_words,
        partitions=partitions,
        uniform_width=uniform_width,
    )
    if partial is not None:
        kernel._atom_to_token_reduce_batched_finish[plan.segment_grid](
            partial,
            partial_count,
            token_offsets,
            output,
            statistics,
            statistics_count_offset,
            problem.num_tokens,
            problem.channels,
            problem.mapping_batch_repeat,
            partitions,
            _next_power_of_two(partitions),
            plan.block_channels,
            normalize,
            denominator_offset,
            save_statistics,
            save_numerator,
            not problem.has_atom_mask,
            count_words=count_words,
            uniform_width=uniform_width,
            num_warps=plan.num_warps,
        )
    return (
        output if flat_input else output.reshape(*atom.shape[:-2], problem.num_tokens, problem.channels),
        token_offsets,
        statistics,
    )


def _batched_mapping_shape(atom: Tensor, index: Tensor) -> tuple[int, ...]:
    return (*atom.shape[: index.dim() - 1], atom.shape[-2])


def _run_atom_to_token_reduce_batched_forward(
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
    with cuda_device_context(atom.device):
        mapping_shape = _batched_mapping_shape(atom, atom_to_token)
        if atom.numel() == 0:
            return (
                atom.new_zeros((*atom.shape[:-2], num_tokens, atom.shape[-1])),
                torch.empty((0, 1), device=atom_to_token.device, dtype=atom_to_token.dtype),
                _mean_forward_statistics(atom, 0, atom_mask) if save_statistics else None,
                atom.new_empty(atom.shape) if save_prepared_atom else None,
                (
                    torch.empty((*mapping_shape[:-1], 0), device=atom_to_token.device, dtype=atom_to_token.dtype)
                    if save_prepared_index
                    else None
                ),
            )
        atom_to_token = atom_to_token.expand(mapping_shape)
        # Saved preparation outputs belong to the forward op and need their own storage.
        if save_prepared_atom:
            atom = atom.clone(memory_format=torch.contiguous_format)
        if save_prepared_index:
            atom_to_token = atom_to_token.clone(memory_format=torch.contiguous_format)
        problem = _atom_to_token_batched_problem(
            atom,
            atom_mask,
            atom_to_token,
            int(mapping_batch_repeat),
            int(num_tokens),
        )
        plan = _resolve_atom_to_token_batched_plan(problem, atom.device)
        outputs = _launch_atom_to_token_reduce_batched_forward(
            atom,
            atom_mask,
            atom_to_token,
            plan,
            float(denominator_offset),
            normalize,
            save_statistics,
            save_numerator,
        )
        return *outputs, atom if save_prepared_atom else None, atom_to_token if save_prepared_index else None


def _prepare_token_grad(grad_out: Tensor) -> tuple[Tensor, dict[str, tuple[int, ...] | int | bool]]:
    if grad_out.stride(-1) > 1:
        grad_out = _kernel_operand(grad_out)
    layout: dict[str, tuple[int, ...] | int | bool] = {}
    if not grad_out.is_contiguous():
        layout.update(
            grad_prefix=tuple(grad_out.shape[:-1]),
            grad_row_strides=grad_out.stride()[:-1],
            grad_channel_stride=grad_out.stride(-1),
        )
    if grad_out.is_neg():
        layout["grad_negative"] = True
    return grad_out, layout


def _run_atom_to_token_reduce_batched_backward(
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
    with cuda_device_context(grad_out.device):
        if atoms == 0 or grad_out.numel() == 0:
            return torch.empty(
                (*grad_out.shape[:-2], atoms, grad_out.shape[-1]), device=grad_out.device, dtype=grad_out.dtype
            )
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        token_offsets = _kernel_operand(token_offsets)
        statistics = _kernel_operand(statistics)
        grad_out, grad_layout = _prepare_token_grad(grad_out)
        batch = math.prod(grad_out.shape[:-2]) if grad_out.dim() > 2 else 1
        mapping_batch = math.prod(atom_to_token.shape[:-1])
        problem = BatchedAtomToTokenReductionProblem(
            batch=batch,
            mapping_batch=mapping_batch,
            mapping_batch_repeat=int(mapping_batch_repeat),
            atoms=int(atoms),
            num_tokens=grad_out.shape[-2],
            channels=grad_out.shape[-1],
            dtype=grad_out.dtype,
            has_atom_mask=atom_mask is not None,
            mask_batch_repeat=_planned_mask_batch_repeat(atom_mask),
        )
        plan = _resolve_atom_to_token_batched_plan(problem, grad_out.device)
        grad_atom = torch.empty(plan.flat_atom_shape, device=grad_out.device, dtype=grad_out.dtype)
        mask_pointer = grad_out if atom_mask is None else atom_mask
        segments, y, z = plan.segment_grid
        blocks = min(_ceil_div(batch * atoms, plan.block_atoms), CUDA_MAX_GRID_X)
        kernel._atom_to_token_reduce_batched_backward[(blocks, y, z)](
            grad_out,
            mask_pointer,
            atom_to_token,
            token_offsets,
            statistics,
            grad_atom,
            batch * atoms,
            0 if statistics is None else statistics.numel() - segments,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.mapping_batch_repeat,
            problem.mask_batch_repeat,
            problem.has_atom_mask,
            normalize,
            float(denominator_offset),
            plan.block_channels,
            plan.block_atoms,
            num_warps=plan.num_warps,
            **grad_layout,
        )
        return grad_atom.reshape(*grad_out.shape[:-2], problem.atoms, problem.channels)


def _run_atom_to_token_mean_fragment_vjp(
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
    with cuda_device_context(atom.device):
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        statistics = _kernel_operand(statistics)
        permutation = _kernel_operand(permutation)
        token_offsets = _kernel_operand(token_offsets)
        grad_atom = torch.empty_like(atom) if need_grad_atom else None
        if atom.numel() == 0:
            return grad_atom, atom_mask.new_zeros(atom_mask.shape)
        grad_out, grad_layout = _prepare_token_grad(grad_out)
        grad_mask = torch.empty(atom_mask.shape, device=atom_mask.device, dtype=atom_mask.dtype)

        atoms, channels = atom.shape[-2:]
        tokens = grad_out.shape[-2]
        sample_rows = math.prod(atom.shape[:-2]) * tokens
        offset_stride = 1 if token_offsets is None else token_offsets.stride(-1)
        sorted_mapping = _kernel_operand(sorted_mapping)
        grid = (min(sample_rows * 8, CUDA_MAX_GRID_X),)
        kernel._atom_to_token_mean_dense_saved_fragment_vjp[grid](
            atom,
            atom_mask,
            grad_out,
            token_offsets,
            permutation,
            grad_atom,
            grad_mask,
            sample_rows,
            statistics,
            sorted_mapping,
            atoms,
            tokens,
            channels,
            mapping_batch_repeat,
            _planned_mask_batch_repeat(atom_mask),
            uniform_width,
            denominator_offset,
            64,
            permutation is not None,
            need_grad_atom,
            token_offsets is not None,
            offset_stride,
            atoms.bit_length(),
            num_warps=4,
            enable_fp_fusion=False,
            **grad_layout,
        )
        return grad_atom, grad_mask


def _run_atom_to_token_reduce_batched_mask_backward(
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
    with cuda_device_context(atom.device):
        if atom.numel() == 0:
            return torch.zeros((1,) * atom_mask.dim(), device=atom_mask.device, dtype=atom_mask.dtype)
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        statistics = _kernel_operand(statistics)
        problem = _atom_to_token_batched_problem(
            atom,
            atom_mask,
            atom_to_token,
            int(mapping_batch_repeat),
            int(num_tokens),
        )
        plan = _resolve_atom_to_token_batched_plan(problem, atom.device)
        atom_flat = atom.reshape(plan.flat_atom_shape)
        grad_out, grad_layout = _prepare_token_grad(grad_out)
        grad_mask = torch.empty(atom_mask.shape, device=atom_mask.device, dtype=atom_mask.dtype)
        if normalize:
            assert statistics is not None
            segments = plan.segment_grid[0]
            extent = segments * problem.channels
            numerator = statistics.narrow(0, 0, extent)
            counts = statistics.narrow(0, extent, segments)
            state = torch.empty_like(counts)
            normalization = torch.empty_like(counts)
            _launch_reduction_pages(
                kernel._atom_to_token_reduce_batched_mask_correction,
                (segments,),
                numerator,
                counts,
                grad_out,
                state,
                normalization,
                problem.channels,
                float(denominator_offset),
                plan.block_channels,
                num_warps=plan.num_warps,
                **grad_layout,
            )
        else:
            state = torch.empty((), device=atom.device, dtype=torch.float32)
            normalization = state
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_batched_mask_backward,
            (_ceil_div(problem.batch * problem.atoms, plan.mask_vjp_block_atoms),),
            atom_flat,
            atom_to_token,
            state,
            normalization,
            grad_out,
            grad_mask,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.mapping_batch_repeat,
            normalize,
            float(denominator_offset),
            plan.block_channels,
            plan.mask_vjp_block_atoms,
            problem.batch * problem.atoms,
            num_warps=4,
            **grad_layout,
        )
        return grad_mask


def _flatten_grad_out(grad_out: Tensor, num_tokens: int, atoms: int) -> tuple[Tensor, int, tuple[int, ...]]:

    input_shape = tuple(grad_out.shape)
    channels = input_shape[-1]
    batch = math.prod(input_shape[:-2]) if len(input_shape) > 2 else 1
    return (
        grad_out.contiguous().reshape(batch, num_tokens, channels),
        batch,
        (*input_shape[:-2], atoms, channels),
    )


def _run_atom_to_token_reduce_regular_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    num_tokens: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    if atom.numel() == 0:
        return atom.new_empty((*atom.shape[:-2], num_tokens, atom.shape[-1]))
    layout_plan = AtomTokenPlan("regular", num_tokens, atoms_per_token)
    launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, layout_plan))
    return _launch_atom_to_token_reduce_regular_forward(
        atom,
        atom_mask,
        launch_plan,
        denominator_offset,
        normalize,
    )


def _launch_atom_to_token_reduce_regular_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    launch_plan: AtomToTokenReductionPlan | BatchedAtomToTokenReductionPlan,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    with cuda_device_context(atom.device):
        if normalize and atom_mask is None:
            if isinstance(launch_plan, BatchedAtomToTokenReductionPlan):
                plan = launch_plan
            else:
                plan = _resolve_atom_to_token_batched_plan(_uniform_batched_problem(launch_plan.problem), atom.device)
            width = plan.problem.atoms // plan.problem.num_tokens
            output, _, _ = _launch_atom_to_token_reduce_batched_forward(
                atom, None, None, plan, denominator_offset, normalize, False, uniform_width=width
            )
            return output
        assert isinstance(launch_plan, AtomToTokenReductionPlan)
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        input_shape = tuple(atom.shape)
        problem = launch_plan.problem
        atom_flat = atom if atom.dim() == 3 else atom.reshape(launch_plan.flat_atom_shape)
        out = torch.empty(launch_plan.flat_output_shape, device=atom.device, dtype=atom.dtype)
        # Disabled pointer arguments still require a tensor placeholder.
        placeholder = atom_flat if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_regular_forward,
            launch_plan.segment_grid,
            atom_flat,
            placeholder,
            out,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.width,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            num_warps=launch_plan.num_warps,
        )
        return out if atom.dim() == 3 else out.reshape(*input_shape[:-2], problem.num_tokens, problem.channels)


def _run_atom_to_token_reduce_regular_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atoms: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
    launch_plan: AtomToTokenReductionPlan | None = None,
) -> Tensor:
    if atoms == 0 or grad_out.numel() == 0:
        return torch.empty(
            (*grad_out.shape[:-2], atoms, grad_out.shape[-1]), device=grad_out.device, dtype=grad_out.dtype
        )
    with cuda_device_context(grad_out.device):
        atom_mask = _kernel_mask(atom_mask)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        if launch_plan is None or launch_plan.problem.dtype != grad_out.dtype:
            num_tokens = grad_out.shape[-2]
            layout_plan = AtomTokenPlan("regular", num_tokens, atoms_per_token)
            launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(
                _grad_out_atom_to_token_problem(grad_out, atom_mask, atoms, layout_plan)
            )
        problem = launch_plan.problem
        output_shape = (*grad_out.shape[:-2], problem.atoms, problem.channels)
        grad_out_flat = grad_out if grad_out.dim() == 3 else grad_out.reshape(launch_plan.flat_output_shape)
        grad_layout = {}
        if not grad_out_flat.is_contiguous():
            batch_stride, token_stride, channel_stride = grad_out_flat.stride()
            grad_layout = {
                "grad_batch_stride": batch_stride,
                "grad_token_stride": token_stride,
                "grad_channel_stride": channel_stride,
            }
        if grad_out_flat.is_neg():
            grad_layout["grad_negative"] = True
        grad_atom = torch.empty(launch_plan.flat_atom_shape, device=grad_out.device, dtype=grad_out.dtype)
        placeholder = grad_out_flat if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_regular_backward,
            launch_plan.segment_grid,
            grad_out_flat,
            placeholder,
            grad_atom,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.width,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            num_warps=launch_plan.num_warps,
            **grad_layout,
        )
        return grad_atom.reshape(output_shape)


def _launch_atom_to_token_reduce_regular_vjp(
    atom: Tensor,
    atom_mask: Tensor,
    grad_out: Tensor,
    launch_plan: AtomToTokenReductionPlan,
    denominator_offset: float,
    normalize: bool,
) -> tuple[Tensor, Tensor]:
    with cuda_device_context(atom.device):
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        grad_out = _kernel_operand(grad_out)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        problem = launch_plan.problem
        grad_out = grad_out.contiguous()
        grad_out_flat = grad_out if grad_out.dim() == 3 else grad_out.reshape(launch_plan.flat_output_shape)
        atom_flat = atom if atom.dim() == 3 else atom.reshape(launch_plan.flat_atom_shape)
        grad_atom = torch.empty(atom.shape, device=atom.device, dtype=atom.dtype)
        grad_mask = torch.empty(atom_mask.shape, device=atom_mask.device, dtype=atom_mask.dtype)
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_regular_vjp,
            (problem.batch * problem.num_tokens,),
            atom_flat,
            atom_mask,
            grad_out_flat,
            grad_atom,
            grad_mask,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.width,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            num_warps=launch_plan.num_warps,
            enable_fp_fusion=False,
        )
        return grad_atom, grad_mask


def _atom_to_token_reduce_sorted_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    num_tokens: int,
    max_atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
    launch_plan: AtomToTokenReductionPlan | None = None,
    token_offsets: Tensor | None = None,
    uniform_width: int = 0,
    statistics: Tensor | None = None,
) -> Tensor:

    if atom.numel() == 0:
        return atom.new_zeros((*atom.shape[:-2], num_tokens, atom.shape[-1]))
    with cuda_device_context(atom.device):
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        permutation = _kernel_operand(permutation)
        token_offsets = _kernel_operand(token_offsets)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        direct_permutation = permutation is not None and (
            launch_plan is not None or (not is_compiling() and _plain_atom_call(atom, atom_mask))
        )
        if permutation is not None and not direct_permutation:
            atom = atom.index_select(-2, permutation)
            if atom_mask is not None:
                atom_mask = _gather_atom_mask(atom_mask, permutation)
        if launch_plan is None:
            layout_plan = AtomTokenPlan("sorted", num_tokens, max_atoms_per_token)
            launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, layout_plan))
        problem = launch_plan.problem
        out = torch.empty(launch_plan.flat_output_shape, device=atom.device, dtype=atom.dtype)
        placeholder = atom if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_sorted_forward,
            launch_plan.segment_grid,
            atom,
            atom_to_token,
            placeholder,
            out,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.max_iters,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            permutation_ptr=permutation if direct_permutation else None,
            has_permutation=direct_permutation,
            num_warps=launch_plan.num_warps,
            statistics_ptr=statistics,
            statistics_rows=launch_plan.segment_grid[0],
            save_statistics=statistics is not None,
            token_offsets_ptr=token_offsets,
            token_offsets_stride=1 if token_offsets is None else token_offsets.stride(0),
            has_token_offsets=token_offsets is not None,
            uniform_width=uniform_width,
        )
        return out


def _atom_to_token_reduce_sorted_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    num_tokens: int,
    max_atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
    launch_plan: AtomToTokenReductionPlan | None = None,
    token_offsets: Tensor | None = None,
    uniform_width: int = 0,
) -> Tensor:

    if grad_out.numel() == 0 or atom_to_token.numel() == 0:
        return grad_out.new_empty((*grad_out.shape[:-2], atom_to_token.numel(), grad_out.shape[-1]))
    with cuda_device_context(grad_out.device):
        grad_layout = {}
        if not grad_out.is_contiguous():
            batch_stride, token_stride, channel_stride = grad_out.stride()
            if channel_stride in (0, 1):
                grad_layout = {
                    "grad_batch_stride": batch_stride,
                    "grad_token_stride": token_stride,
                    "grad_channel_stride": channel_stride,
                }
            else:
                grad_out = _kernel_operand(grad_out)
        if grad_out.is_neg():
            grad_layout["grad_negative"] = True
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        permutation = _kernel_operand(permutation)
        inverse_permutation = _kernel_operand(inverse_permutation)
        token_offsets = _kernel_operand(token_offsets)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        direct_permutation = (
            permutation is not None
            and not torch.is_grad_enabled()
            and (launch_plan is not None or (not is_compiling() and _plain_atom_call(grad_out, atom_mask)))
        )
        if permutation is not None and atom_mask is not None and not direct_permutation:
            atom_mask = _gather_atom_mask(atom_mask, permutation)
        atoms = atom_to_token.numel()
        if launch_plan is None or launch_plan.problem.dtype != grad_out.dtype:
            layout_plan = AtomTokenPlan("sorted", num_tokens, max_atoms_per_token)
            launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(
                _grad_out_atom_to_token_problem(grad_out, atom_mask, atoms, layout_plan)
            )
        problem = launch_plan.problem
        grad_atom = torch.empty(launch_plan.flat_atom_shape, device=grad_out.device, dtype=grad_out.dtype)
        placeholder = grad_out if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_sorted_backward,
            launch_plan.segment_grid,
            grad_out,
            atom_to_token,
            placeholder,
            grad_atom,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.max_iters,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            permutation_ptr=permutation if direct_permutation else None,
            has_permutation=direct_permutation,
            num_warps=launch_plan.num_warps,
            token_offsets_ptr=token_offsets,
            token_offsets_stride=1 if token_offsets is None else token_offsets.stride(0),
            has_token_offsets=token_offsets is not None,
            uniform_width=uniform_width,
            **grad_layout,
        )
        if inverse_permutation is None or direct_permutation:
            return grad_atom
        return grad_atom.index_select(-2, inverse_permutation)


def _unweighted_scalar_divisor(width: int, offset: float) -> Tensor:
    return torch.scalar_tensor(width, device="cpu", dtype=torch.float32) + offset


def _differentiable_unweighted_sorted_backward(
    grad_out: Tensor,
    atom_to_token: Tensor,
    inverse_permutation: Tensor | None,
    token_offsets: Tensor | None,
    denominator_offset: float,
    normalize: bool,
    uniform_width: int = 0,
) -> Tensor:
    gradient = grad_out.float()
    if normalize and uniform_width:
        gradient = gradient / _unweighted_scalar_divisor(uniform_width, denominator_offset)
    elif normalize:
        if token_offsets is None:
            tokens = torch.arange(grad_out.shape[-2] + 1, device=atom_to_token.device, dtype=atom_to_token.dtype)
            token_offsets = torch.searchsorted(atom_to_token, tokens)
        counts = token_offsets.diff()
        denominator = torch.where(counts > 0, counts.float() + denominator_offset, 1.0)
        gradient = gradient / denominator.unsqueeze(-1)
    if inverse_permutation is not None:
        atom_to_token = atom_to_token.index_select(0, inverse_permutation)
    return gradient.index_select(-2, atom_to_token).to(grad_out.dtype)


def _run_atom_to_token_reduce_sorted_vjp(
    atom: Tensor,
    atom_mask: Tensor,
    atom_to_token: Tensor,
    permutation: Tensor | None,
    inverse_permutation: Tensor | None,
    grad_out: Tensor,
    plan: AtomTokenPlan,
    denominator_offset: float,
    normalize: bool,
    need_grad_atom: bool,
    launch_plan: AtomToTokenReductionPlan | None = None,
    token_offsets: Tensor | None = None,
) -> tuple[Tensor | None, Tensor]:
    if atom.numel() == 0:
        return atom.new_empty(atom.shape) if need_grad_atom else None, atom_mask.new_zeros(atom_mask.shape)
    with cuda_device_context(atom.device):
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        atom_to_token = _kernel_operand(atom_to_token)
        permutation = _kernel_operand(permutation)
        inverse_permutation = _kernel_operand(inverse_permutation)
        grad_out = _kernel_operand(grad_out)
        token_offsets = _kernel_operand(token_offsets)
        if launch_plan is not None:
            launch_plan = _mask_execution_plan(launch_plan, atom_mask)
        if launch_plan is None:
            launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, plan))
        problem = launch_plan.problem
        grad_atom = torch.empty_like(atom) if need_grad_atom else None
        grad_mask = torch.empty(atom_mask.shape, device=atom_mask.device, dtype=atom_mask.dtype)
        if not normalize:
            atom_tiles = _ceil_div(problem.atoms, 16)
            _launch_reduction_pages(
                kernel._atom_to_token_reduce_sorted_sum_vjp,
                (atom_tiles * problem.batch,),
                atom,
                atom_mask,
                atom_to_token,
                inverse_permutation,
                grad_out.contiguous(),
                grad_atom,
                grad_mask,
                problem.atoms,
                problem.num_tokens,
                problem.channels,
                problem.mask_batch_repeat,
                need_grad_atom,
                inverse_permutation is not None,
                16,
                launch_plan.block_channels,
                atom_tiles,
                num_warps=launch_plan.num_warps,
                enable_fp_fusion=False,
            )
            return grad_atom, grad_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_sorted_vjp,
            (problem.batch * problem.num_tokens,),
            atom,
            atom_mask,
            atom_to_token,
            permutation,
            grad_out.contiguous(),
            grad_atom,
            grad_mask,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            need_grad_atom,
            permutation is not None,
            launch_plan.max_iters,
            launch_plan.block_atoms,
            launch_plan.block_channels,
            num_warps=launch_plan.num_warps,
            enable_fp_fusion=False,
            token_offsets_ptr=token_offsets,
            token_offsets_stride=1 if token_offsets is None else token_offsets.stride(0),
            has_token_offsets=token_offsets is not None,
            uniform_width=plan.uniform_width,
        )
        return grad_atom, grad_mask


def _atom_to_token_reduce_interleaved_forward(
    atom: Tensor,
    atom_mask: Tensor | None,
    num_tokens: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    with cuda_device_context(atom.device):
        atom = _kernel_operand(atom)
        atom_mask = _kernel_mask(atom_mask)
        layout_plan = AtomTokenPlan("interleaved", num_tokens, atoms_per_token)
        launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, layout_plan))
        problem = launch_plan.problem
        out = torch.empty(launch_plan.flat_output_shape, device=atom.device, dtype=atom.dtype)
        placeholder = atom if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_interleaved_forward,
            launch_plan.segment_grid,
            atom,
            placeholder,
            out,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.width,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            num_warps=launch_plan.num_warps,
        )
        return out


def _atom_to_token_reduce_interleaved_backward(
    grad_out: Tensor,
    atom_mask: Tensor | None,
    num_tokens: int,
    atoms_per_token: int,
    denominator_offset: float,
    normalize: bool,
) -> Tensor:
    with cuda_device_context(grad_out.device):
        grad_out = _kernel_operand(grad_out)
        atom_mask = _kernel_mask(atom_mask)
        atoms = num_tokens * atoms_per_token
        layout_plan = AtomTokenPlan("interleaved", num_tokens, atoms_per_token)
        launch_plan = ATOM_TO_TOKEN_REDUCTION.resolve(
            _grad_out_atom_to_token_problem(grad_out, atom_mask, atoms, layout_plan)
        )
        problem = launch_plan.problem
        grad_atom = torch.empty(launch_plan.flat_atom_shape, device=grad_out.device, dtype=grad_out.dtype)
        placeholder = grad_out if atom_mask is None else atom_mask
        _launch_reduction_pages(
            kernel._atom_to_token_reduce_interleaved_backward,
            launch_plan.segment_grid,
            grad_out,
            placeholder,
            grad_atom,
            problem.atoms,
            problem.num_tokens,
            problem.channels,
            problem.width,
            problem.has_atom_mask,
            problem.mask_batch_repeat,
            normalize,
            denominator_offset,
            launch_plan.accumulate_fp32,
            launch_plan.block_channels,
            launch_plan.block_atoms,
            num_warps=launch_plan.num_warps,
        )
        return grad_atom


def _bind_prepared_atom_to_token_plan(
    atom: Tensor, atom_mask: Tensor | None, mapping: Tensor, layout_plan: AtomTokenPlan, normalize: bool
) -> AtomToTokenReductionPlan | BatchedAtomToTokenReductionPlan | None:
    return _prepared_atom_to_token_plan(
        ATOM_TO_TOKEN_REDUCTION,
        layout_plan,
        tuple(atom.shape),
        atom.stride(),
        atom.dtype,
        atom.device,
        tuple(mapping.shape),
        mapping.stride(),
        mapping.dtype,
        mapping.device,
        None if atom_mask is None else tuple(atom_mask.shape),
        None if atom_mask is None else atom_mask.stride(),
        None if atom_mask is None else atom_mask.dtype,
        None if atom_mask is None else atom_mask.device,
        normalize,
    )


def regular_unweighted_reduce(
    atom: Tensor, num_tokens: int, atoms_per_token: int, denominator_offset: float, normalize: bool
) -> Tensor:
    output = atom.unflatten(-2, (num_tokens, atoms_per_token)).sum(-2, dtype=torch.float32)
    if normalize:
        output = output / _unweighted_scalar_divisor(atoms_per_token, denominator_offset)
    return output.to(atom.dtype)


def _resolve_atom_to_token_plan(
    atom: Tensor, atom_mask: Tensor | None, layout_plan: AtomTokenPlan
) -> AtomToTokenReductionPlan:
    return ATOM_TO_TOKEN_REDUCTION.resolve(_atom_to_token_problem(atom, atom_mask, layout_plan))
