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
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    zeros_with_dependency,
)

from . import broadcast_generic


@torch.library.custom_op(
    "oops::_dense_token_to_atom_broadcast_cuda",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor token, Tensor mapping, SymInt regular_width, SymInt mapping_batch_repeat) -> Tensor",
)
def _dense_token_to_atom_broadcast_cuda(
    token: Tensor,
    mapping: Tensor,
    regular_width: int,
    mapping_batch_repeat: int,
) -> Tensor:
    return broadcast_generic._run_dense_token_to_atom_gather(token, mapping, regular_width, mapping_batch_repeat)


@_dense_token_to_atom_broadcast_cuda.register_fake
def _dense_token_to_atom_broadcast_cuda_fake(token, mapping, regular_width, mapping_batch_repeat):
    del regular_width, mapping_batch_repeat
    return empty_contiguous(
        (*token.shape[:-2], mapping.shape[-1], token.shape[-1]),
        device=token.device,
        dtype=token.dtype,
    )


def _dense_broadcast_setup_context(ctx, inputs, output):
    token, mapping, regular_width, mapping_batch_repeat = inputs
    ctx.token_shape = token.shape
    ctx.num_tokens = token.shape[-2]
    ctx.regular_width = regular_width
    ctx.mapping_batch_repeat = mapping_batch_repeat
    ctx.empty = statically_known_true(output.numel() == 0)
    if not ctx.empty:
        ctx.save_for_backward(mapping)
    ctx.set_materialize_grads(False)


def _dense_broadcast_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return None, None, None, None
    if ctx.empty:
        if torch.is_grad_enabled():
            grad_token = zeros_with_dependency(upstream, ctx.token_shape, compact=True)
        else:
            grad_token = torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.token_shape)
        return grad_token, None, None, None
    from .reduce_dense_ops import triton_atom_to_token_reduce_dense

    (mapping,) = ctx.saved_tensors
    grad_token = triton_atom_to_token_reduce_dense(
        upstream,
        None,
        mapping,
        None,
        None,
        ctx.num_tokens,
        ctx.regular_width,
        ctx.mapping_batch_repeat,
        0.0,
        False,
    )
    return grad_token, None, None, None


torch.library.register_autograd(
    _dense_token_to_atom_broadcast_cuda,
    _dense_broadcast_backward,
    setup_context=_dense_broadcast_setup_context,
)


def _vmap_dense_broadcast_impl(operation, info, in_dims, token, mapping, regular_width, mapping_batch_repeat):
    b_dim, m_dim = in_dims[:2]
    batched_token = (
        token.unsqueeze(0).expand(info.batch_size, *token.shape) if b_dim is None else token.movedim(b_dim, 0)
    )
    if m_dim is not None:
        batched_map = mapping.movedim(m_dim, 0)
        new_reg = 0
        new_rep = mapping_batch_repeat
    elif mapping.dim() == 1:
        batched_map = mapping
        new_reg = regular_width
        new_rep = mapping_batch_repeat * info.batch_size
    else:
        batched_map = mapping.unsqueeze(0).expand(info.batch_size, *mapping.shape)
        new_reg = 0
        new_rep = mapping_batch_repeat
    out = operation(batched_token, batched_map, new_reg, new_rep)
    return out, 0


@torch.library.register_vmap(_dense_token_to_atom_broadcast_cuda)
def _vmap_dense_broadcast(info, in_dims, token, mapping, regular_width, mapping_batch_repeat):
    return _vmap_dense_broadcast_impl(
        _dense_token_to_atom_broadcast_cuda, info, in_dims, token, mapping, regular_width, mapping_batch_repeat
    )


class _DenseTokenBroadcastAD(torch.autograd.Function):
    @staticmethod
    def forward(token, mapping, regular_width, mapping_batch_repeat):
        return broadcast_generic._run_dense_token_to_atom_gather(token, mapping, regular_width, mapping_batch_repeat)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _dense_broadcast_setup_context(ctx, inputs, output)
        token, mapping, regular_width, mapping_batch_repeat = inputs
        del token
        ctx.save_for_forward(mapping)
        ctx.fwd_reg = regular_width
        ctx.fwd_rep = mapping_batch_repeat

    backward = staticmethod(_dense_broadcast_backward)

    @staticmethod
    def jvp(ctx, token_tangent, _map_tangent, _reg_tangent, _rep_tangent):
        if token_tangent is None:
            return None
        (mapping,) = ctx.saved_tensors
        return broadcast_generic._run_dense_token_to_atom_gather(token_tangent, mapping, ctx.fwd_reg, ctx.fwd_rep)

    @staticmethod
    def vmap(info, in_dims, token, mapping, regular_width, mapping_batch_repeat):
        return _vmap_dense_broadcast_impl(
            _DenseTokenBroadcastAD.apply, info, in_dims, token, mapping, regular_width, mapping_batch_repeat
        )


def triton_token_to_atom_broadcast_dense(
    token: Tensor,
    mapping: Tensor,
    regular_width: int,
    mapping_batch_repeat: int,
) -> Tensor:
    if forward_mode_active(token) or (not is_compiling() and functorch_transforms_active()):
        return _DenseTokenBroadcastAD.apply(token, mapping, regular_width, mapping_batch_repeat)
    if plain_tensor_call(token, mapping) and not needs_grad(token):
        return broadcast_generic._run_dense_token_to_atom_gather(token, mapping, regular_width, mapping_batch_repeat)
    return _dense_token_to_atom_broadcast_cuda(token, mapping, regular_width, mapping_batch_repeat)


@torch.library.custom_op(
    "oops::_nested_token_to_atom_broadcast_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor token_view, Tensor mapping_view, Tensor atom_offsets, Tensor token_offsets, "
        "SymInt total_atoms, SymInt samples, SymInt tok_rect_points, SymInt map_rect_points) -> Tensor"
    ),
)
def _nested_token_to_atom_broadcast_cuda(
    token_view: Tensor,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    total_atoms: int,
    samples: int,
    tok_rect_points: int,
    map_rect_points: int,
) -> Tensor:
    return broadcast_generic._run_nested_token_to_atom_gather(
        token_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        total_atoms,
        samples,
        tok_rect_points,
        map_rect_points,
    )


@_nested_token_to_atom_broadcast_cuda.register_fake
def _nested_token_to_atom_broadcast_cuda_fake(
    token_view,
    mapping_view,
    atom_offsets,
    token_offsets,
    total_atoms,
    samples,
    tok_rect_points,
    map_rect_points,
):
    del mapping_view, atom_offsets, token_offsets, tok_rect_points, map_rect_points
    channels = token_view.shape[-1]
    out_shape = (total_atoms, channels) if samples == 0 else (total_atoms, samples, channels)
    return empty_contiguous(out_shape, device=token_view.device, dtype=token_view.dtype)


def _nested_broadcast_setup_context(ctx, inputs, output):
    (
        token_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        total_atoms,
        samples,
        tok_rect_points,
        map_rect_points,
    ) = inputs
    ctx.token_view_shape = token_view.shape
    ctx.total_tokens = token_view.shape[0] * token_view.shape[1] if tok_rect_points > 0 else token_view.shape[0]
    ctx.total_atoms = total_atoms
    ctx.samples = samples
    ctx.tok_rect_points = tok_rect_points
    ctx.map_rect_points = map_rect_points
    ctx.empty = statically_known_true(output.numel() == 0)
    if not ctx.empty:
        ctx.save_for_backward(mapping_view, atom_offsets, token_offsets)
    ctx.set_materialize_grads(False)


def _nested_broadcast_backward(ctx, upstream: Tensor | None):
    if upstream is None:
        return (None,) * 8
    if ctx.empty:
        if torch.is_grad_enabled():
            grad_tok = zeros_with_dependency(upstream, ctx.token_view_shape, compact=True)
        else:
            grad_tok = torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.token_view_shape)
        return grad_tok, None, None, None, None, None, None, None
    from .reduce_nested_ops import triton_atom_to_token_reduce_nested

    mapping_view, atom_offsets, token_offsets = ctx.saved_tensors
    grad_tok = triton_atom_to_token_reduce_nested(
        upstream,
        None,
        mapping_view,
        atom_offsets,
        token_offsets,
        ctx.total_atoms,
        ctx.total_tokens,
        ctx.samples,
        0,
        0,
        ctx.map_rect_points,
        0,
        0.0,
        False,
    )
    if ctx.tok_rect_points > 0:
        grad_tok = grad_tok.reshape(ctx.token_view_shape)
    return grad_tok, None, None, None, None, None, None, None


torch.library.register_autograd(
    _nested_token_to_atom_broadcast_cuda,
    _nested_broadcast_backward,
    setup_context=_nested_broadcast_setup_context,
)


class _NestedTokenBroadcastAD(torch.autograd.Function):
    @staticmethod
    def forward(
        token_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        total_atoms,
        samples,
        tok_rect_points,
        map_rect_points,
    ):
        return broadcast_generic._run_nested_token_to_atom_gather(
            token_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            total_atoms,
            samples,
            tok_rect_points,
            map_rect_points,
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        _nested_broadcast_setup_context(ctx, inputs, output)
        (
            _token_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            total_atoms,
            samples,
            tok_rect_points,
            map_rect_points,
        ) = inputs
        ctx.save_for_forward(mapping_view, atom_offsets, token_offsets)
        ctx.fwd_args = (total_atoms, samples, tok_rect_points, map_rect_points)

    backward = staticmethod(_nested_broadcast_backward)

    @staticmethod
    def jvp(ctx, token_tangent, *_):
        if token_tangent is None:
            return None
        mapping_view, atom_offsets, token_offsets = ctx.saved_tensors
        return broadcast_generic._run_nested_token_to_atom_gather(
            token_tangent, mapping_view, atom_offsets, token_offsets, *ctx.fwd_args
        )


def triton_token_to_atom_broadcast_nested(
    token_view: Tensor,
    mapping_view: Tensor,
    atom_offsets: Tensor,
    token_offsets: Tensor,
    total_atoms: int,
    samples: int,
    tok_rect_points: int,
    map_rect_points: int,
) -> Tensor:
    if forward_mode_active(token_view):
        return _NestedTokenBroadcastAD.apply(
            token_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            total_atoms,
            samples,
            tok_rect_points,
            map_rect_points,
        )
    if plain_tensor_call(token_view, mapping_view, atom_offsets, token_offsets) and not needs_grad(token_view):
        return broadcast_generic._run_nested_token_to_atom_gather(
            token_view,
            mapping_view,
            atom_offsets,
            token_offsets,
            total_atoms,
            samples,
            tok_rect_points,
            map_rect_points,
        )
    return _nested_token_to_atom_broadcast_cuda(
        token_view,
        mapping_view,
        atom_offsets,
        token_offsets,
        total_atoms,
        samples,
        tok_rect_points,
        map_rect_points,
    )


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_dense_token_to_atom_broadcast_cuda",
    "_nested_token_to_atom_broadcast_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
