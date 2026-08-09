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
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    broadcast_shapes,
    compact_shape,
    functorch_transforms_active,
    is_compiling,
    needs_grad,
    restore_compact_view,
    zeros_with_dependency,
)

from ._mapping import _active_atoms, _expand_index_prefix, _restore_atom_axis
from .assignment import _assignment_dtype, _narrow_assignment, _narrow_empty_assignment, _prepare_assignment_autocast


@torch.compiler.allow_in_graph
class _CpuTokenGather(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(token: Tensor, index: Tensor, dim: int, select: bool) -> Tensor:
        return token.index_select(dim, index) if select else token.gather(dim, index)

    @staticmethod
    def setup_context(ctx, inputs, output):
        del output
        token, index, dim, select = inputs
        ctx.shape = token.shape
        ctx.dtype = token.dtype
        ctx.dim = dim
        ctx.select = select
        ctx.save_for_backward(index)
        ctx.save_for_forward(index)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, upstream: Tensor | None):
        if upstream is None:
            return None, None, None, None
        (index,) = ctx.saved_tensors
        dtype = torch.float32 if ctx.dtype in HALF_DTYPES else ctx.dtype
        live = torch.sym_min(upstream.numel(), 1)
        shape = ctx.shape
        if not statically_known_true(live == 1):
            dim = ctx.dim % upstream.ndim
            shape = compact_shape(shape, live)
            source_shape = (*shape[:dim], live * upstream.shape[dim], *shape[dim + 1 :])
            upstream = upstream.as_strided(source_shape, upstream.stride())
            index = index[: source_shape[dim]] if ctx.select else index.as_strided(source_shape, index.stride())
        result = torch.zeros(shape, device=upstream.device, dtype=dtype)
        upstream = upstream.to(dtype)
        functional = functorch_transforms_active()
        if ctx.select:
            result = (result.index_add if functional else result.index_add_)(ctx.dim, index, upstream).to(ctx.dtype)
        else:
            result = (result.scatter_add if functional else result.scatter_add_)(ctx.dim, index, upstream).to(ctx.dtype)
        if not statically_known_true(live == 1):
            result = restore_compact_view(result, ctx.shape, live)
        return result, None, None, None

    @staticmethod
    def jvp(ctx, tangent, _index_tangent, _dim_tangent, _select_tangent):
        if tangent is None:
            return None
        (index,) = ctx.saved_tensors
        return tangent.index_select(ctx.dim, index) if ctx.select else tangent.gather(ctx.dim, index)


def _cpu_gather(token: Tensor, index: Tensor, dim: int, select: bool) -> Tensor:
    if needs_grad(token) and (
        token.dtype in HALF_DTYPES
        or (token.layout == index.layout == torch.strided and not statically_known_true(index.numel() > 0))
    ):
        return _CpuTokenGather.apply(token, index, dim, select)
    return token.index_select(dim, index) if select else token.gather(dim, index)


def _cpu_token_to_atom_broadcast_index(token: Tensor, atom_to_token: Tensor) -> Tensor:
    tokens = token.shape[-2]
    shared = atom_to_token.dim() == 1
    omits_samples = token.dim() >= 4 and atom_to_token.dim() == token.dim() - 2
    atoms = atom_to_token.shape[-1]
    if token.layout == atom_to_token.layout == torch.strided:
        live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1])), 1)
        if statically_known_true(live * atoms == 0) and not token.is_quantized:
            if not shared:
                prefix = token.shape[:-3] if omits_samples else token.shape[:-2]
                _expand_index_prefix(atom_to_token, prefix, "token_to_atom_broadcast")
            return zeros_with_dependency(token, (*token.shape[:-2], atoms, token.shape[-1]))
        atom_to_token = _active_atoms(atom_to_token, -1, live)
    distinct = atom_to_token
    if atom_to_token.layout == torch.strided:
        for axis, stride in enumerate(atom_to_token.stride()):
            if statically_known_true(stride == 0) and statically_known_true(atom_to_token.size(axis) > 0):
                distinct = distinct.narrow(axis, 0, 1)
    gather_index = distinct.clamp(0, tokens - 1)
    if distinct is not atom_to_token:
        gather_index = gather_index.expand(atom_to_token.shape)
    if not shared:
        prefix = token.shape[:-3] if omits_samples else token.shape[:-2]
        gather_index = _expand_index_prefix(gather_index, prefix, "token_to_atom_broadcast")
        if omits_samples:
            gather_index = gather_index.unsqueeze(-2)
        gather_index = gather_index.unsqueeze(-1).expand(*token.shape[:-2], gather_index.shape[-1], token.shape[-1])
    return _restore_atom_axis(_cpu_gather(token, gather_index, -2, shared), -2, atoms)


def _cpu_nested_indices(mapping: Tensor, token_offsets: Tensor, atom_offsets: Tensor) -> Tensor:
    atoms = mapping.shape[0]
    token_lengths = token_offsets[1:] - token_offsets[:-1]
    atom_lengths = atom_offsets[1:] - atom_offsets[:-1]
    sample_bounds = torch.stack((token_offsets[:-1], token_lengths - 1), dim=-1)
    atom_bounds = torch.repeat_interleave(sample_bounds, atom_lengths, dim=0, output_size=atoms)
    token_starts, token_limits = atom_bounds.unbind(-1)
    return token_starts + torch.minimum(mapping.clamp_min(0), token_limits)


def _cpu_assignment_matmul(matrix: Tensor, features: Tensor) -> Tensor:
    if matrix.layout == features.layout == torch.strided:
        rank = max(matrix.ndim, features.ndim)
        prefix = (1,) * (rank - matrix.ndim) + matrix.shape[:-2]
        batch = (1,) * (rank - features.ndim) + features.shape[:-2]
        if any(statically_known_true(size != 1) for size in prefix) and any(
            statically_known_true((m == 1) & (f != 1)) for m, f in zip(prefix, batch, strict=True)
        ):
            return torch.einsum("...ij,...jk->...ik", matrix, features)
    return matrix @ features


@torch.library.custom_op(
    "oops::_cpu_atom_assignment_contract",
    mutates_args=(),
    device_types=("cpu", "cuda"),
    schema="(Tensor left, Tensor right, SymInt[]? shape=None, bool transpose_left=False) -> Tensor",
)
def _cpu_opaque_contract(
    left: Tensor, right: Tensor, shape: list[int] | None = None, transpose_left: bool = False
) -> Tensor:
    with torch.autocast(left.device.type, enabled=False):
        output = _cpu_assignment_matmul(left.mT if transpose_left else left, right)
        return (output if shape is None else output.sum_to_size(shape)).contiguous()


def _cpu_contract_shape(left: Tensor, right: Tensor, transpose_left: bool) -> tuple[int, ...]:
    symbolic = has_free_unbacked_symbols(left) or has_free_unbacked_symbols(right)
    prefix = broadcast_shapes(left.shape[:-2], right.shape[:-2], symbolic=symbolic)
    return (*prefix, left.shape[-1 if transpose_left else -2], right.shape[-1])


@_cpu_opaque_contract.register_fake
def _fake_cpu_opaque_contract(
    left: Tensor, right: Tensor, shape: list[int] | None = None, transpose_left: bool = False
) -> Tensor:
    return left.new_empty(_cpu_contract_shape(left, right, transpose_left) if shape is None else shape)


def _setup_cpu_contract_context(ctx, inputs, output) -> None:
    del output
    left, right, ctx.shape, ctx.transpose_left = inputs
    ctx.save_for_backward(left, right)


def _cpu_contract_backward(ctx, upstream: Tensor) -> tuple[Tensor | None, Tensor | None, None, None]:
    left, right = ctx.saved_tensors
    if ctx.shape is not None:
        upstream = upstream.expand(_cpu_contract_shape(left, right, ctx.transpose_left))
    left_grad = right_grad = None
    if ctx.needs_input_grad[0]:
        if ctx.transpose_left:
            left_grad = _cpu_opaque_contract(right.conj(), upstream.mT, left.shape)
        else:
            left_grad = _cpu_opaque_contract(upstream, right.mH, left.shape)
    if ctx.needs_input_grad[1]:
        adjoint = left.conj() if ctx.transpose_left else left.mH
        right_grad = _cpu_opaque_contract(adjoint, upstream, right.shape)
    return left_grad, right_grad, None, None


_cpu_opaque_contract.register_autograd(_cpu_contract_backward, setup_context=_setup_cpu_contract_context)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_cpu_atom_assignment_contract", torch.library.fallthrough_kernel)


def _cpu_contract_assignment(
    left: Tensor,
    right: Tensor,
    *,
    transpose_left: bool = False,
    transpose_right: bool = False,
    target_shape: tuple[int, ...] | None = None,
) -> Tensor:
    if transpose_right:
        right = right.mT
    opaque = False
    if is_compiling() and target_shape is None:
        opaque = has_free_unbacked_symbols(left) or has_free_unbacked_symbols(right)
        if not opaque and forward_ad._current_level < 0 and needs_grad(left, right):
            reduction = left.shape[-2 if transpose_left else -1]
            opaque = not (statically_known_true(reduction > 0) or statically_known_true(reduction == 0))
    if opaque:
        return _cpu_opaque_contract(left, right, transpose_left=transpose_left)
    out = _cpu_assignment_matmul(left.mT if transpose_left else left, right)
    return out if target_shape is None else out.sum_to_size(target_shape)


def _cpu_assignment_totals(
    atom: Tensor, weights: Tensor, mask: Tensor | None, *, transpose_left: bool = False
) -> tuple[Tensor, Tensor]:
    work_dtype = torch.float64 if atom.dtype == torch.float64 else torch.float32
    unit = torch.ones((*atom.shape[:-1], 1), device=atom.device, dtype=work_dtype)
    features = torch.cat((atom.to(work_dtype), unit), dim=-1)
    if mask is not None:
        features = features * mask.to(work_dtype).unsqueeze(-1)
    weights = weights.to(work_dtype)
    left = weights if transpose_left else weights.mT
    return features, _cpu_contract_assignment(left, features, transpose_left=transpose_left)


def _cpu_mean_from_totals(totals: Tensor, offset: Tensor | float) -> Tensor:
    count = totals[..., -1:]
    divisor = torch.where(count > 0, count + offset, 1.0)
    return totals[..., :-1] / divisor


def _cpu_assignment_vjp(
    atom: Tensor,
    weights: Tensor,
    mask: Tensor,
    offset: Tensor,
    upstream: Tensor,
    needs: tuple[bool, bool, bool],
    features: Tensor,
    totals: Tensor,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    values, count = totals[..., :-1], totals[..., -1:]
    positive = count > 0
    divisor = torch.where(positive, count + offset, 1.0)
    signal = upstream / divisor
    mass = -(signal * (values / divisor)).sum(dim=-1, keepdim=True)
    grad_totals = torch.cat((signal, torch.where(positive, mass, 0.0)), dim=-1)
    need_atom, need_weights, need_mask = needs
    dw = (
        _cpu_contract_assignment(features, grad_totals.transpose(-1, -2)).sum_to_size(weights.shape)
        if need_weights
        else None
    )
    dx = dm = None
    if need_atom or need_mask:
        projection = _cpu_contract_assignment(weights, grad_totals)
        grad_features = projection[..., :-1]
        if need_atom:
            dx = (grad_features * mask.unsqueeze(-1)).sum_to_size(atom.shape)
        if need_mask:
            dm = ((grad_features * atom).sum(dim=-1) + projection[..., -1]).sum_to_size(mask.shape)
    return dx, dw, dm


def _cpu_assignment_broadcast(token: Tensor, atom_to_token: Tensor) -> Tensor:
    device_type = token.device.type
    prepared_token, prepared_weights = _prepare_assignment_autocast(device_type, token, atom_to_token)
    assert prepared_token is not None and prepared_weights is not None
    token, atom_to_token = prepared_token, prepared_weights
    with torch.autocast(device_type, enabled=False):
        dtype = _assignment_dtype(token, atom_to_token)
        if token.layout == atom_to_token.layout == torch.strided:
            live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1], *atom_to_token.shape[:-1])), 1)
            if not statically_known_true(live == 1):
                atom_to_token = _narrow_assignment(atom_to_token, -1, live)
                token = _narrow_assignment(token, -2, live)
        return _cpu_contract_assignment(atom_to_token.to(dtype), token.to(dtype)).to(token.dtype)


def _cpu_assignment_reduce(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    normalize: bool,
    denominator_offset: float,
) -> Tensor:
    from ._assignment_mean import _assignment_mean as _structured_assignment_mean

    device_type = atom.device.type
    atom, atom_to_token, atom_mask = _narrow_empty_assignment(atom, atom_to_token, atom_mask)
    prepared_atom, prepared_weights, atom_mask = _prepare_assignment_autocast(
        device_type, atom, atom_to_token, atom_mask
    )
    assert prepared_atom is not None and prepared_weights is not None
    atom, atom_to_token = prepared_atom, prepared_weights
    with torch.autocast(device_type, enabled=False):
        output_dtype = atom.dtype
        dtype = _assignment_dtype(atom, atom_to_token, atom_mask, normalize=normalize)
        if normalize and dtype in HALF_DTYPES:
            dtype = torch.float32
        if normalize and not (atom.is_floating_point() or atom.is_complex()):
            output_dtype = torch.get_default_dtype()
            dtype = torch.promote_types(dtype, torch.float32)
        atom_w = atom.to(dtype)
        real_dtype = (
            torch.float64 if dtype is torch.complex128 else (torch.float32 if dtype is torch.complex64 else dtype)
        )
        weight_dtype = dtype if atom_to_token.is_complex() else real_dtype
        weights_w = atom_to_token.to(weight_dtype)
        mask_w = None if atom_mask is None else atom_mask.to(real_dtype)
        if normalize and atom_w.is_floating_point():
            if atom_w.dtype == torch.float64 and isinstance(denominator_offset, (int, float)):
                return _structured_assignment_mean(
                    atom_w, weights_w, mask_w, denominator_offset, work_dtype=torch.float64, out_dtype=output_dtype
                )
            channels = atom_w.shape[-1]
            tokens = weights_w.shape[-1]
            may_have_empty_channels = not statically_known_true(channels > 0)
            if may_have_empty_channels:
                weights_w = weights_w.narrow(-1, 0, tokens * torch.sym_min(channels, 1))
            _, totals = _cpu_assignment_totals(atom_w, weights_w, mask_w, transpose_left=True)
            output = _cpu_mean_from_totals(totals, denominator_offset).to(output_dtype)
            return output.reshape(*output.shape[:-2], tokens, channels) if may_have_empty_channels else output
        if mask_w is not None:
            weights_w = weights_w * mask_w.unsqueeze(-1)
        if not normalize:
            return _cpu_contract_assignment(weights_w.to(dtype), atom_w, transpose_left=True).to(output_dtype)
        numerator = _cpu_contract_assignment(weights_w.to(dtype).transpose(-1, -2), atom_w)
        count = weights_w.sum(dim=-2)
        denominator = torch.where(
            count > 0,
            count + denominator_offset,
            torch.ones_like(count),
        ).unsqueeze(-1)
        return (numerator / denominator).to(output_dtype)


def _differentiable_scaled_contract_backward(
    upstream: Tensor,
    left: Tensor,
    right: Tensor,
    scale: Tensor,
    *,
    transpose_left: bool,
    transpose_right: bool,
    scale_mode: int,
    target_batch: list[int] | None,
    work_dtype: torch.dtype,
    need_left: bool,
    need_right: bool,
    need_scale: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    a = (left.mT if transpose_left else left).to(work_dtype)
    b = (right.mT if transpose_right else right).to(work_dtype)
    s = scale.to(work_dtype)
    if scale.ndim == 0:
        s_view = s
    elif scale_mode == 1:
        s_view = s.unsqueeze(-1)
    else:
        s_view = s.unsqueeze(-2)
    s_prefix = () if scale.ndim == 0 else scale.shape[:-1]
    symbolic = (
        has_free_unbacked_symbols(left)
        or has_free_unbacked_symbols(right)
        or has_free_unbacked_symbols(scale)
        or has_free_unbacked_symbols(upstream)
    )
    logical_prefix = broadcast_shapes(left.shape[:-2], right.shape[:-2], s_prefix, symbolic=symbolic)
    g = upstream.to(work_dtype)
    if target_batch is not None:
        g = g.expand(*logical_prefix, a.shape[-2], b.shape[-1])
    d_left = d_right = d_scale = None
    if need_left or need_scale:
        da_scaled = _cpu_contract_assignment(g, b, transpose_right=True)
        if need_left:
            da = da_scaled * s_view
            dl = da.mT if transpose_left else da
            d_left = dl.sum_to_size(left.shape).to(left.dtype)
        if need_scale:
            ds = (da_scaled * a).sum(dim=-1 if scale_mode == 1 else -2)
            d_scale = ds.sum_to_size(scale.shape).to(scale.dtype)
    if need_right:
        a_scaled = a * s_view
        db = _cpu_contract_assignment(a_scaled, g, transpose_left=True)
        dr = db.mT if transpose_right else db
        d_right = dr.sum_to_size(right.shape).to(right.dtype)
    return d_left, d_right, d_scale


def _differentiable_dense_indexed_backward(
    upstream: Tensor,
    atom: Tensor | None,
    atom_mask: Tensor | None,
    mapping: Tensor,
    counts: Tensor | None,
    *,
    atoms: int,
    regular_width: int,
    denominator_offset: float,
    normalize: bool,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    batch_shape = tuple(upstream.shape[:-2])
    num_tokens, channels = upstream.shape[-2], upstream.shape[-1]
    double = (
        upstream.dtype is torch.float64
        or (atom_mask is not None and atom_mask.dtype is torch.float64)
        or (atom is not None and atom.dtype is torch.float64)
    )
    work = torch.float64 if double else torch.float32
    up_w = upstream.to(work)

    shared = mapping.dim() == 1
    if shared:
        tok = mapping.clamp(0, num_tokens - 1)
    else:
        omits_samples = len(batch_shape) >= 2 and mapping.ndim == len(batch_shape)
        if omits_samples:
            tok = (
                mapping.clamp(0, num_tokens - 1)
                .expand(*batch_shape[:-1], atoms)
                .unsqueeze(-2)
                .expand(*batch_shape, atoms)
            )
        else:
            tok = mapping.clamp(0, num_tokens - 1).expand(*batch_shape, atoms)

    pos: Tensor | None = None
    denom: Tensor | None = None
    if normalize:
        if need_mask:
            assert atom_mask is not None
            w_cnt = atom_mask.to(work)
            cnt_zero = torch.zeros((*batch_shape, num_tokens), device=upstream.device, dtype=work)
            counts_w = cnt_zero.index_add(-1, tok, w_cnt) if shared else cnt_zero.scatter_add(-1, tok, w_cnt)
        elif counts is not None:
            counts_w = counts.to(work)
        elif regular_width > 0 and atom_mask is None:
            counts_w = torch.full((*batch_shape, num_tokens), float(regular_width), device=upstream.device, dtype=work)
        else:
            cnt_src = (
                torch.ones((*batch_shape, atoms), device=upstream.device, dtype=work)
                if atom_mask is None
                else atom_mask.to(work)
            )
            cnt_zero = torch.zeros((*batch_shape, num_tokens), device=upstream.device, dtype=work)
            counts_w = cnt_zero.index_add(-1, tok, cnt_src) if shared else cnt_zero.scatter_add(-1, tok, cnt_src)
        pos = counts_w > 0
        denom = torch.where(pos, counts_w + denominator_offset, torch.ones_like(counts_w))
        signal_tok = up_w / denom.unsqueeze(-1)
    else:
        signal_tok = up_w

    if regular_width > 0:
        signal_atom = (
            signal_tok.unsqueeze(-2)
            .expand(*batch_shape, num_tokens, regular_width, channels)
            .reshape(*batch_shape, atoms, channels)
        )
    elif shared:
        signal_atom = signal_tok.index_select(-2, tok)
    else:
        signal_atom = signal_tok.gather(-2, tok.unsqueeze(-1).expand(*batch_shape, atoms, channels))

    grad_atom = None
    if need_atom:
        if atom_mask is None:
            grad_atom = signal_atom.to(upstream.dtype)
        elif need_mask:
            grad_atom = (signal_atom * atom_mask.to(work).unsqueeze(-1)).to(upstream.dtype)
        else:
            grad_atom = torch.where(
                atom_mask.unsqueeze(-1) != 0,
                signal_atom * atom_mask.to(work).unsqueeze(-1),
                0.0,
            ).to(upstream.dtype)

    grad_mask = None
    if need_mask:
        assert atom is not None and atom_mask is not None
        x_w = atom.to(work)
        w_w = atom_mask.to(work)
        atom_dot = (x_w * signal_atom).sum(dim=-1)
        if normalize:
            assert pos is not None and denom is not None
            weighted_x = x_w * w_w.unsqueeze(-1)
            num_zero = torch.zeros((*batch_shape, num_tokens, channels), device=upstream.device, dtype=work)
            num_w = (
                num_zero.index_add(-2, tok, weighted_x)
                if shared
                else num_zero.scatter_add(-2, tok.unsqueeze(-1).expand(*batch_shape, atoms, channels), weighted_x)
            )
            corr_tok = torch.where(pos, -(signal_tok * (num_w / denom.unsqueeze(-1))).sum(dim=-1), 0.0)
            corr_atom = corr_tok.index_select(-1, tok) if shared else corr_tok.gather(-1, tok)
            grad_mask = (atom_dot + corr_atom).to(atom_mask.dtype)
        else:
            grad_mask = atom_dot.to(atom_mask.dtype)

    return grad_atom, grad_mask


def _differentiable_nested_indexed_backward(
    upstream: Tensor,
    atom_view: Tensor | None,
    mask_view: Tensor | None,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    counts: Tensor | None,
    *,
    total_atoms: int,
    samples: int,
    mask_samples: int,
    denominator_offset: float,
    normalize: bool,
    need_atom: bool,
    need_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    total_tokens = upstream.shape[0]
    channels = upstream.shape[-1]
    s_eff = 1 if samples == 0 else samples
    double = (
        upstream.dtype is torch.float64
        or (mask_view is not None and mask_view.dtype is torch.float64)
        or (atom_view is not None and atom_view.dtype is torch.float64)
    )
    work = torch.float64 if double else torch.float32

    tok = _cpu_nested_indices(mapping_view.reshape(total_atoms), token_offsets, atom_offsets)
    up_3d = upstream.to(work).reshape(total_tokens, s_eff, channels)

    m_orig_packed = (total_atoms,) if mask_samples == 0 else (total_atoms, mask_samples)
    m_2d = None if mask_view is None else mask_view.reshape(total_atoms, 1 if mask_samples == 0 else mask_samples)
    m_exp = None if m_2d is None else m_2d.expand(total_atoms, s_eff)
    w_exp = None if m_exp is None else m_exp.to(work)

    pos: Tensor | None = None
    denom: Tensor | None = None
    if normalize:
        if need_mask:
            assert w_exp is not None
            counts_w = torch.zeros((total_tokens, s_eff), device=upstream.device, dtype=work).index_add(0, tok, w_exp)
        elif counts is not None:
            counts_w = counts.to(work).reshape(total_tokens, s_eff)
        else:
            cnt_src = torch.ones((total_atoms, s_eff), device=upstream.device, dtype=work) if w_exp is None else w_exp
            counts_w = torch.zeros((total_tokens, s_eff), device=upstream.device, dtype=work).index_add(0, tok, cnt_src)
        pos = counts_w > 0
        denom = torch.where(pos, counts_w + denominator_offset, torch.ones_like(counts_w))
        signal_tok = up_3d / denom.unsqueeze(-1)
    else:
        signal_tok = up_3d

    signal_atom = signal_tok.index_select(0, tok)

    grad_atom = None
    if need_atom:
        if m_exp is None:
            ga_3d = signal_atom
        elif need_mask:
            assert w_exp is not None
            ga_3d = signal_atom * w_exp.unsqueeze(-1)
        else:
            assert w_exp is not None
            ga_3d = torch.where(m_exp.unsqueeze(-1) != 0, signal_atom * w_exp.unsqueeze(-1), 0.0)
        grad_atom_shape = (total_atoms, channels) if samples == 0 else (total_atoms, samples, channels)
        grad_atom = ga_3d.reshape(grad_atom_shape).to(upstream.dtype)

    grad_mask = None
    if need_mask:
        assert atom_view is not None and mask_view is not None and m_2d is not None and w_exp is not None
        x_3d = atom_view.to(work).reshape(total_atoms, s_eff, channels)
        dm_2d = (x_3d * signal_atom).sum(dim=-1)
        if normalize:
            assert pos is not None and denom is not None
            weighted_x = x_3d * w_exp.unsqueeze(-1)
            num_w = torch.zeros((total_tokens, s_eff, channels), device=upstream.device, dtype=work).index_add(
                0, tok, weighted_x
            )
            corr_tok = torch.where(pos, -(signal_tok * (num_w / denom.unsqueeze(-1))).sum(dim=-1), 0.0)
            dm_2d = dm_2d + corr_tok.index_select(0, tok)
        grad_mask = dm_2d.sum_to_size(m_2d.shape).reshape(m_orig_packed).to(mask_view.dtype)

    return grad_atom, grad_mask
