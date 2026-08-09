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

from math import prod

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import (
    cuda_device_caps_if_needed,
    cuda_device_context,
    empty_contiguous,
)
from oops.runtime.cuda import feature_grid, launch_program_tiles

from ..._stable_radix import _stable_atom_ordering
from . import kernel
from .broadcast_generic import _aligned_batch_strides, _dense_mapping_layout, _nested_point_strides
from .profiles import INDEXED_TRANSFER_SCHEDULE
from .schedule import IndexedTransferConfig, IndexedTransferProblem, launch_channel_block


def _select_indexed_config(
    device: torch.device,
    rows: int,
    atoms: int,
    tokens: int,
    channels: int,
    dtype: torch.dtype,
    *,
    has_mask: bool,
    normalize: bool,
    backward: bool,
    nested: bool,
) -> IndexedTransferConfig:
    problem = IndexedTransferProblem(
        rows=max(1, rows),
        atoms=max(1, atoms),
        tokens=max(1, tokens),
        channels=max(1, channels),
        dtype=dtype,
        has_mask=has_mask,
        normalize=normalize,
        backward=backward,
        nested=nested,
    )
    target = cuda_device_caps_if_needed(device, INDEXED_TRANSFER_SCHEDULE.target_changes_config(problem))
    return INDEXED_TRANSFER_SCHEDULE.resolve(problem, target=target)


def _work_double_for_indexed(atom: Tensor, atom_mask: Tensor | None) -> bool:
    return atom.dtype is torch.float64 or (atom_mask is not None and atom_mask.dtype is torch.float64)


def _prepare_dense_ordering(
    mapping: Tensor,
    atom_batch: tuple[int, ...],
    num_tokens: int,
    regular_width: int,
    mapping_batch_repeat: int,
    sorted_offsets: Tensor | None,
    permutation: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, int, int]:
    if regular_width > 0:
        return None, None, 1, max(1, prod(atom_batch))
    if sorted_offsets is not None:
        resolved_offsets = sorted_offsets.resolve_neg()
        return (
            resolved_offsets,
            None if permutation is None else permutation.resolve_neg().contiguous(),
            resolved_offsets.stride(0),
            max(1, prod(atom_batch)),
        )
    if mapping.dim() == 1:
        perm, starts = _stable_atom_ordering(mapping.resolve_neg(), num_tokens, compact_order=True)
        return starts, perm, 1, max(1, prod(atom_batch))
    omits_samples = len(atom_batch) >= 2 and mapping.ndim == len(atom_batch)
    target_prefix = atom_batch[:-1] if omits_samples else atom_batch
    resolved_repeat = max(1, atom_batch[-1]) if omits_samples else max(1, mapping_batch_repeat)
    expanded = mapping.resolve_neg().expand(*target_prefix, mapping.shape[-1])
    flat_map = expanded.contiguous().reshape(max(1, prod(target_prefix)), mapping.shape[-1])
    perm, starts = _stable_atom_ordering(flat_map, num_tokens, compact_order=True)
    return starts, perm, 1, resolved_repeat


def _run_dense_indexed_forward(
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
    batch_shape = tuple(atom.shape[:-2])
    atoms, channels = atom.shape[-2], atom.shape[-1]
    batches = prod(batch_shape)
    double = _work_double_for_indexed(atom, atom_mask)
    work_dtype = torch.float64 if double else torch.float32

    out_shape = (*batch_shape, num_tokens, channels)
    counts_shape = (*batch_shape, num_tokens if save_counts else 0)
    nums_shape = (*batch_shape, num_tokens if save_numerators else 0, channels if save_numerators else 0)

    if batches == 0 or num_tokens == 0 or channels == 0:
        return (
            empty_contiguous(out_shape, device=atom.device, dtype=atom.dtype),
            empty_contiguous(counts_shape, device=atom.device, dtype=work_dtype),
            empty_contiguous(nums_shape, device=atom.device, dtype=work_dtype),
        )
    if atoms == 0:
        return (
            torch.zeros(out_shape, device=atom.device, dtype=atom.dtype),
            torch.zeros(counts_shape, device=atom.device, dtype=work_dtype),
            torch.zeros(nums_shape, device=atom.device, dtype=work_dtype),
        )

    with cuda_device_context(atom.device):
        offsets_tensor, perm_tensor, offsets_stride, resolved_repeat = _prepare_dense_ordering(
            mapping,
            batch_shape,
            num_tokens,
            regular_width,
            mapping_batch_repeat,
            sorted_offsets,
            permutation,
        )
        segment_rows = batches * num_tokens
        config = _select_indexed_config(
            atom.device,
            segment_rows,
            atoms,
            num_tokens,
            channels,
            torch.float64 if double else atom.dtype,
            has_mask=atom_mask is not None,
            normalize=normalize,
            backward=False,
            nested=False,
        )
        block_c = launch_channel_block(channels, config.block_channels)
        block_a = config.block_atoms
        _, gy, gz = feature_grid(1, _ceil_div(channels, block_c))

        out = torch.empty(out_shape, device=atom.device, dtype=atom.dtype)
        counts = torch.empty(counts_shape, device=atom.device, dtype=work_dtype)
        numerators = torch.empty(nums_shape, device=atom.device, dtype=work_dtype)

        atom_strides = atom.stride()
        has_mask = atom_mask is not None
        mask_prefix_strides: tuple[int, ...] = ()
        mask_atom_stride = 1
        mask_is_int = False
        mask_is_uint64 = False
        neg_mask = False
        if atom_mask is not None:
            m_strides = atom_mask.stride()
            mask_prefix_strides = _aligned_batch_strides(tuple(atom_mask.shape[:-1]), m_strides[:-1], batch_shape)
            mask_atom_stride = 0 if atom_mask.shape[-1] == 1 else m_strides[-1]
            mask_is_uint64 = atom_mask.dtype is torch.uint64
            mask_is_int = not atom_mask.is_floating_point() and not mask_is_uint64
            neg_mask = atom_mask.is_neg()

        placeholder = atom
        launch_program_tiles(
            kernel.atom_to_token_forward,
            segment_rows,
            atom,
            atom_mask if atom_mask is not None else placeholder,
            offsets_tensor if offsets_tensor is not None else placeholder,
            perm_tensor if perm_tensor is not None else placeholder,
            out,
            counts if save_counts else placeholder,
            numerators if save_numerators else placeholder,
            segment_rows,
            atoms,
            num_tokens,
            channels,
            block_a,
            block_c,
            DOUBLE=double,
            NESTED=False,
            REGULAR_WIDTH=regular_width,
            HAS_PERMUTATION=perm_tensor is not None,
            HAS_MASK=has_mask,
            MASK_IS_INT=mask_is_int,
            MASK_IS_UINT64=mask_is_uint64,
            NORMALIZE=normalize,
            DENOMINATOR_OFFSET=float(denominator_offset),
            SAVE_COUNT=save_counts,
            SAVE_NUMERATOR=save_numerators,
            MAP_BATCH_REPEAT=resolved_repeat,
            OFFSETS_STRIDE=offsets_stride,
            ATOM_PREFIX=batch_shape,
            ATOM_PREFIX_STRIDES=atom_strides[:-2],
            ATOM_ROW_STRIDE=atom_strides[-2],
            ATOM_COL_STRIDE=atom_strides[-1],
            MASK_PREFIX=batch_shape if has_mask else (),
            MASK_PREFIX_STRIDES=mask_prefix_strides,
            MASK_ATOM_STRIDE=mask_atom_stride,
            NEG_ATOM=atom.is_neg(),
            NEG_MASK=neg_mask,
            grid_tail=(gy, gz),
            num_warps=config.num_warps,
        )
    return out, counts, numerators


def _run_dense_indexed_backward(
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
    batch_shape = tuple(upstream.shape[:-2])
    tokens, channels = upstream.shape[-2], upstream.shape[-1]
    batches = prod(batch_shape)
    atom_shape = (*batch_shape, atoms, channels)
    grad_atom = torch.empty(atom_shape, device=upstream.device, dtype=upstream.dtype) if need_atom else None
    grad_mask = (
        torch.empty(atom_mask.shape, device=upstream.device, dtype=atom_mask.dtype)
        if need_mask and atom_mask is not None
        else None
    )
    if not (need_atom or need_mask) or batches == 0 or atoms == 0:
        return grad_atom, grad_mask
    if tokens == 0 or channels == 0:
        if grad_atom is not None and grad_atom.numel() > 0:
            grad_atom.zero_()
        if grad_mask is not None and grad_mask.numel() > 0:
            grad_mask.zero_()
        return grad_atom, grad_mask

    double = upstream.dtype is torch.float64 or (atom_mask is not None and atom_mask.dtype is torch.float64)
    total_atom_rows = batches * atoms
    config = _select_indexed_config(
        upstream.device,
        total_atom_rows,
        atoms,
        tokens,
        channels,
        torch.float64 if double else upstream.dtype,
        has_mask=atom_mask is not None,
        normalize=normalize,
        backward=True,
        nested=False,
    )
    block_c = launch_channel_block(channels, config.block_channels)
    block_a = config.mask_vjp_block_atoms if need_mask else config.gather_block_atoms
    grid_tail = () if need_mask else feature_grid(1, _ceil_div(channels, block_c))[1:]

    up_strides = upstream.stride()
    map_kwargs = _dense_mapping_layout(mapping, batch_shape, mapping_batch_repeat)

    atom_prefix_strides: tuple[int, ...] = ()
    atom_row_stride = 1
    atom_col_stride = 1
    neg_atom = False
    if atom is not None and need_mask:
        a_strides = atom.stride()
        atom_prefix_strides = a_strides[:-2]
        atom_row_stride = a_strides[-2]
        atom_col_stride = a_strides[-1]
        neg_atom = atom.is_neg()

    has_mask = atom_mask is not None
    mask_prefix_strides: tuple[int, ...] = ()
    mask_atom_stride = 1
    neg_mask = False
    if atom_mask is not None:
        m_strides = atom_mask.stride()
        mask_prefix_strides = _aligned_batch_strides(tuple(atom_mask.shape[:-1]), m_strides[:-1], batch_shape)
        mask_atom_stride = 0 if atom_mask.shape[-1] == 1 else m_strides[-1]
        neg_mask = atom_mask.is_neg()

    counts_c = None if counts is None else counts.resolve_neg().contiguous()
    numerators_c = None if numerators is None else numerators.resolve_neg().contiguous()
    placeholder = upstream

    with cuda_device_context(upstream.device):
        launch_program_tiles(
            kernel.atom_to_token_backward,
            _ceil_div(total_atom_rows, block_a),
            upstream,
            atom if atom is not None and need_mask else placeholder,
            atom_mask if atom_mask is not None else placeholder,
            mapping,
            placeholder,
            placeholder,
            counts_c if counts_c is not None else placeholder,
            numerators_c if numerators_c is not None else placeholder,
            grad_atom if grad_atom is not None else placeholder,
            grad_mask if grad_mask is not None else placeholder,
            total_atom_rows,
            atoms,
            tokens,
            channels,
            0,
            block_a,
            block_c,
            DOUBLE=double,
            NESTED=False,
            REGULAR_WIDTH=regular_width,
            HAS_MASK=has_mask,
            NORMALIZE=normalize,
            DENOMINATOR_OFFSET=float(denominator_offset),
            NEED_ATOM=need_atom,
            NEED_MASK=need_mask,
            ATOM_PREFIX=batch_shape if need_mask else (),
            ATOM_PREFIX_STRIDES=atom_prefix_strides,
            ATOM_ROW_STRIDE=atom_row_stride,
            ATOM_COL_STRIDE=atom_col_stride,
            MASK_PREFIX=batch_shape if has_mask else (),
            MASK_PREFIX_STRIDES=mask_prefix_strides,
            MASK_ATOM_STRIDE=mask_atom_stride,
            UP_PREFIX=batch_shape,
            UP_PREFIX_STRIDES=up_strides[:-2],
            UP_ROW_STRIDE=up_strides[-2],
            UP_COL_STRIDE=up_strides[-1],
            NEG_UPSTREAM=upstream.is_neg(),
            NEG_ATOM=neg_atom,
            NEG_MASK=neg_mask,
            grid_tail=grid_tail,
            num_warps=config.num_warps,
            **map_kwargs,
        )
    return grad_atom, grad_mask


def _flatten_nested_mapping_for_radix(mapping_view: Tensor, map_rect_points: int, total_atoms: int) -> Tensor:
    resolved = mapping_view.resolve_neg()
    if map_rect_points > 0:
        return resolved.contiguous().reshape(total_atoms)
    return resolved


def _run_nested_indexed_forward(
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
    save_counts: bool,
    save_numerators: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    channels = atom_view.shape[-1]
    sample_count = max(1, samples)
    segment_rows = total_tokens * sample_count
    double = _work_double_for_indexed(atom_view, mask_view)
    work_dtype = torch.float64 if double else torch.float32

    out_shape = (total_tokens, channels) if samples == 0 else (total_tokens, samples, channels)
    counts_shape = (segment_rows if save_counts else 0,)
    nums_shape = (segment_rows if save_numerators else 0, channels if save_numerators else 0)

    if segment_rows == 0 or channels == 0:
        return (
            empty_contiguous(out_shape, device=atom_view.device, dtype=atom_view.dtype),
            empty_contiguous(counts_shape, device=atom_view.device, dtype=work_dtype),
            empty_contiguous(nums_shape, device=atom_view.device, dtype=work_dtype),
        )
    if total_atoms == 0:
        return (
            torch.zeros(out_shape, device=atom_view.device, dtype=atom_view.dtype),
            torch.zeros(counts_shape, device=atom_view.device, dtype=work_dtype),
            torch.zeros(nums_shape, device=atom_view.device, dtype=work_dtype),
        )

    with cuda_device_context(atom_view.device):
        atom_offsets_c = atom_offsets.resolve_neg().contiguous()
        token_offsets_c = token_offsets.resolve_neg().contiguous()
        flat_map = _flatten_nested_mapping_for_radix(mapping_view, map_rect_points, total_atoms)
        perm, starts = _stable_atom_ordering(
            flat_map,
            total_tokens,
            compact_order=True,
            offsets=(atom_offsets_c, token_offsets_c),
        )
        config = _select_indexed_config(
            atom_view.device,
            segment_rows,
            total_atoms,
            total_tokens,
            channels,
            torch.float64 if double else atom_view.dtype,
            has_mask=mask_view is not None,
            normalize=normalize,
            backward=False,
            nested=True,
        )
        block_c = launch_channel_block(channels, config.block_channels)
        block_a = config.block_atoms
        _, gy, gz = feature_grid(1, _ceil_div(channels, block_c))

        out = torch.empty(out_shape, device=atom_view.device, dtype=atom_view.dtype)
        counts = torch.empty(counts_shape, device=atom_view.device, dtype=work_dtype)
        numerators = torch.empty(nums_shape, device=atom_view.device, dtype=work_dtype)

        atom_b_st, atom_r_st, atom_s_st, atom_c_st = _nested_point_strides(
            atom_view, atom_rect_points, has_samples=samples > 0, has_channels=True
        )
        has_mask = mask_view is not None
        mask_b_st = mask_a_st = mask_s_st = 0
        mask_is_int = False
        mask_is_uint64 = False
        neg_mask = False
        resolved_mask_samples = max(1, mask_samples)
        if mask_view is not None:
            mask_b_st, mask_a_st, mask_s_st, _ = _nested_point_strides(
                mask_view, mask_rect_points, has_samples=mask_samples > 0, has_channels=False
            )
            mask_is_uint64 = mask_view.dtype is torch.uint64
            mask_is_int = not mask_view.is_floating_point() and not mask_is_uint64
            neg_mask = mask_view.is_neg()

        placeholder = atom_view
        launch_program_tiles(
            kernel.atom_to_token_forward,
            segment_rows,
            atom_view,
            mask_view if mask_view is not None else placeholder,
            starts,
            perm,
            out,
            counts if save_counts else placeholder,
            numerators if save_numerators else placeholder,
            segment_rows,
            total_atoms,
            total_tokens,
            channels,
            block_a,
            block_c,
            DOUBLE=double,
            NESTED=True,
            HAS_PERMUTATION=True,
            HAS_MASK=has_mask,
            MASK_IS_INT=mask_is_int,
            MASK_IS_UINT64=mask_is_uint64,
            NORMALIZE=normalize,
            DENOMINATOR_OFFSET=float(denominator_offset),
            SAVE_COUNT=save_counts,
            SAVE_NUMERATOR=save_numerators,
            SAMPLES=sample_count,
            MASK_SAMPLES=resolved_mask_samples,
            ATOM_RECT_POINTS=atom_rect_points,
            ATOM_BATCH_STRIDE=atom_b_st,
            ATOM_ROW_STRIDE=atom_r_st,
            ATOM_SAMPLE_STRIDE=atom_s_st,
            ATOM_COL_STRIDE=atom_c_st,
            MASK_RECT_POINTS=mask_rect_points,
            MASK_BATCH_STRIDE=mask_b_st,
            MASK_ATOM_STRIDE=mask_a_st,
            MASK_SAMPLE_STRIDE=mask_s_st,
            NEG_ATOM=atom_view.is_neg(),
            NEG_MASK=neg_mask,
            grid_tail=(gy, gz),
            num_warps=config.num_warps,
        )
    return out, counts, numerators


def _run_nested_indexed_backward(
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
    total_tokens = upstream.shape[0]
    channels = upstream.shape[-1]
    sample_count = max(1, samples)
    resolved_mask_samples = max(1, mask_samples)

    grad_atom_packed_shape = (total_atoms, channels) if samples == 0 else (total_atoms, samples, channels)
    grad_mask_packed_shape = (total_atoms,) if mask_samples == 0 else (total_atoms, mask_samples)

    grad_atom = torch.empty(grad_atom_packed_shape, device=upstream.device, dtype=upstream.dtype) if need_atom else None
    grad_mask = (
        torch.empty(grad_mask_packed_shape, device=upstream.device, dtype=mask_view.dtype)
        if need_mask and mask_view is not None
        else None
    )
    if not (need_atom or need_mask) or total_atoms == 0 or sample_count == 0:
        return grad_atom, grad_mask
    if total_tokens == 0 or channels == 0:
        if grad_atom is not None and grad_atom.numel() > 0:
            grad_atom.zero_()
        if grad_mask is not None and grad_mask.numel() > 0:
            grad_mask.zero_()
        return grad_atom, grad_mask

    double = upstream.dtype is torch.float64 or (mask_view is not None and mask_view.dtype is torch.float64)
    total_rows = total_atoms * (resolved_mask_samples if need_mask else sample_count)
    config = _select_indexed_config(
        upstream.device,
        total_rows,
        total_atoms,
        total_tokens,
        channels,
        torch.float64 if double else upstream.dtype,
        has_mask=mask_view is not None,
        normalize=normalize,
        backward=True,
        nested=True,
    )
    block_c = launch_channel_block(channels, config.block_channels)
    block_a = config.mask_vjp_block_atoms if need_mask else config.gather_block_atoms
    grid_tail = () if need_mask else feature_grid(1, _ceil_div(channels, block_c))[1:]

    atom_b_st = atom_r_st = atom_s_st = atom_c_st = 0
    neg_atom = False
    if atom_view is not None and need_mask:
        atom_b_st, atom_r_st, atom_s_st, atom_c_st = _nested_point_strides(
            atom_view, atom_rect_points, has_samples=samples > 0, has_channels=True
        )
        neg_atom = atom_view.is_neg()

    map_b_st, map_a_st, _, _ = _nested_point_strides(
        mapping_view, map_rect_points, has_samples=False, has_channels=False
    )
    has_mask = mask_view is not None
    mask_b_st = mask_a_st = mask_s_st = 0
    neg_mask = False
    if mask_view is not None:
        mask_b_st, mask_a_st, mask_s_st, _ = _nested_point_strides(
            mask_view, mask_rect_points, has_samples=mask_samples > 0, has_channels=False
        )
        neg_mask = mask_view.is_neg()

    if samples == 0:
        up_r_st, up_s_st, up_c_st = upstream.stride(0), 0, upstream.stride(1)
    else:
        up_r_st, up_s_st, up_c_st = upstream.stride(0), upstream.stride(1), upstream.stride(2)

    atom_offsets_c = atom_offsets.resolve_neg().contiguous()
    token_offsets_c = token_offsets.resolve_neg().contiguous()
    batch_samples = atom_offsets_c.shape[0] - 1
    steps = max(1, batch_samples.bit_length())
    counts_c = None if counts is None else counts.resolve_neg().contiguous()
    numerators_c = None if numerators is None else numerators.resolve_neg().contiguous()
    placeholder = upstream

    with cuda_device_context(upstream.device):
        launch_program_tiles(
            kernel.atom_to_token_backward,
            _ceil_div(total_rows, block_a),
            upstream,
            atom_view if atom_view is not None and need_mask else placeholder,
            mask_view if mask_view is not None else placeholder,
            mapping_view,
            atom_offsets_c,
            token_offsets_c,
            counts_c if counts_c is not None else placeholder,
            numerators_c if numerators_c is not None else placeholder,
            grad_atom if grad_atom is not None else placeholder,
            grad_mask if grad_mask is not None else placeholder,
            total_rows,
            total_atoms,
            total_tokens,
            channels,
            batch_samples,
            block_a,
            block_c,
            DOUBLE=double,
            NESTED=True,
            HAS_MASK=has_mask,
            NORMALIZE=normalize,
            DENOMINATOR_OFFSET=float(denominator_offset),
            NEED_ATOM=need_atom,
            NEED_MASK=need_mask,
            SAMPLES=sample_count,
            MASK_SAMPLES=resolved_mask_samples,
            STEPS=steps,
            MAP_RECT_POINTS=map_rect_points,
            MAP_BATCH_STRIDE=map_b_st,
            MAP_ATOM_STRIDE=map_a_st,
            ATOM_RECT_POINTS=atom_rect_points,
            ATOM_BATCH_STRIDE=atom_b_st,
            ATOM_ROW_STRIDE=atom_r_st,
            ATOM_SAMPLE_STRIDE=atom_s_st,
            ATOM_COL_STRIDE=atom_c_st,
            MASK_RECT_POINTS=mask_rect_points,
            MASK_BATCH_STRIDE=mask_b_st,
            MASK_ATOM_STRIDE=mask_a_st,
            MASK_SAMPLE_STRIDE=mask_s_st,
            UP_ROW_STRIDE=up_r_st,
            UP_SAMPLE_STRIDE=up_s_st,
            UP_COL_STRIDE=up_c_st,
            NEG_UPSTREAM=upstream.is_neg(),
            NEG_ATOM=neg_atom,
            NEG_MASK=neg_mask,
            NEG_MAP=mapping_view.is_neg(),
            grid_tail=grid_tail,
            num_warps=config.num_warps,
        )
    return grad_atom, grad_mask
