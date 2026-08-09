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
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.nn import functional as F

from oops.runtime import can_collapse_as_view, needs_grad, restore_compact_view

from ._mapping import _require_atom_extent_in_bounds, _shared_mapping_condition


def _clamped_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    n_queries: int,
    n_keys: int,
    num_valid_atoms: int | Tensor | None = None,
) -> Tensor:
    atoms = atom_to_token.shape[-1]
    n_blocks = (atoms + n_queries - 1) // n_queries
    tokens = token_pair.shape[-2]
    prefix = tuple(token_pair.shape[:-3])
    channels = token_pair.shape[-1]
    samples = math.prod(prefix)
    output_shape = (*prefix, n_blocks, n_queries, n_keys, channels)
    elements = samples * n_blocks * channels
    if statically_known_true(elements == 0):
        pair = _compact_pair(token_pair, 0)
        return pair.unsqueeze(0)[:0].reshape(output_shape).clone()

    if atom_to_token.ndim > 1 and (
        atom_to_token.ndim != len(prefix) + 1 or statically_known_true(_shared_mapping_condition(atom_to_token))
    ):
        atom_to_token = atom_to_token.as_strided((atoms,), atom_to_token.stride()[-1:])
    if isinstance(num_valid_atoms, Tensor) and num_valid_atoms.device != atom_to_token.device:
        if num_valid_atoms.device.type == "cpu" and atom_to_token.is_cuda:
            num_valid_atoms = _clamped_atom_window_cpu_extent(atom_to_token, num_valid_atoms)
        else:
            num_valid_atoms = num_valid_atoms.to(device=atom_to_token.device)
    live = None
    if not statically_known_true(atoms > 0):
        # An empty mapping can produce no windows while the pair still has storage.
        live = torch.sym_min(atoms, 1)
        token_pair = _compact_pair(token_pair, live)
        mapping_shape = (*(_compact_axis(size, live) for size in atom_to_token.shape[:-1]), atoms)
        atom_to_token = _slice_window_operand(atom_to_token, mapping_shape)
    prefix = tuple(token_pair.shape[:-3])
    matched_prefix = all(
        statically_known_true(size == target) for size, target in zip(atom_to_token.shape[:-1], prefix)
    )
    if matched_prefix:
        for axis, stride in enumerate(atom_to_token.stride()[:-1]):
            if statically_known_true(stride == 0) and statically_known_true(atom_to_token.size(axis) > 0):
                atom_to_token = atom_to_token.narrow(axis, 0, 1)
    q_pad = n_blocks * n_queries - atoms
    pad_left = (n_keys - n_queries) // 2
    atom_to_token = atom_to_token.clamp(0, tokens - 1)
    query_indices = F.pad(atom_to_token, (0, q_pad), value=0).reshape(*atom_to_token.shape[:-1], n_blocks, n_queries)
    centered = torch.arange(n_blocks, device=atom_to_token.device) * n_queries - pad_left
    if num_valid_atoms is None:
        key_atom_indices = centered[:, None] + torch.arange(n_keys, device=atom_to_token.device)[None, :]
        key_indices = atom_to_token[..., key_atom_indices.clamp(0, max(atoms - 1, 0))]
        key_indices = key_indices.masked_fill((key_atom_indices < 0) | (key_atom_indices >= atoms), 0)
    else:
        # Clamp the upper bound first so zero wins when valid_atoms < n_keys.
        starts = centered.clamp(max=num_valid_atoms - n_keys).clamp(min=0)
        key_atom_indices = starts[:, None] + torch.arange(n_keys, device=atom_to_token.device)[None, :]
        key_indices = atom_to_token[..., key_atom_indices.clamp(max=atoms - 1)]
        key_indices = key_indices.masked_fill(key_atom_indices >= num_valid_atoms, 0)

    if atom_to_token.ndim == 1:
        gathered = token_pair[..., query_indices.unsqueeze(-1), key_indices.unsqueeze(-2), :]
    else:
        if not matched_prefix:
            # Independent symbolic prefixes can denote a shared mapping or one row per sample.
            rows = torch.sym_max(math.prod(atom_to_token.shape[:-1]), 1 - torch.sym_min(atoms, 1))
            source = torch.arange(math.prod(prefix), device=token_pair.device) % torch.sym_max(rows, 1)
            query_indices = query_indices.reshape(rows, n_blocks, n_queries)[source]
            key_indices = key_indices.reshape(rows, n_blocks, n_keys)[source]
            query_indices = query_indices.reshape(*prefix, n_blocks, n_queries)
            key_indices = key_indices.reshape(*prefix, n_blocks, n_keys)
        batch_indices: tuple[Tensor, ...]
        if len(prefix) > 1 and can_collapse_as_view(token_pair, 0, len(prefix)):
            samples = math.prod(prefix)
            token_pair = token_pair.reshape(samples, *token_pair.shape[-3:])
            batch_indices = (torch.arange(samples, device=token_pair.device).reshape(*prefix, 1, 1, 1),)
        else:
            batch_indices = tuple(
                torch.arange(size, device=token_pair.device).reshape(
                    (1,) * axis + (size,) + (1,) * (len(prefix) - axis + 2)
                )
                for axis, size in enumerate(prefix)
            )
        gathered = token_pair[(*batch_indices, query_indices.unsqueeze(-1), key_indices.unsqueeze(-2))]
    if live is None:
        return gathered.reshape(output_shape)
    return _clamped_window_view(gathered, output_shape, live)


def _clamped_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    shape: tuple[int, ...],
    num_valid_atoms: int | Tensor | None = None,
) -> Tensor:
    positions = math.prod(shape[:-1])
    indices = torch.arange(positions, device=upstream.device).reshape(*shape[:-1], 1)
    selected = _clamped_forward(
        indices,
        atom_to_token,
        upstream.shape[-3],
        upstream.shape[-2],
        num_valid_atoms,
    )
    result = torch.zeros((positions, shape[-1]), dtype=upstream.dtype, device=upstream.device)
    result.index_add_(0, selected.reshape(-1), upstream.reshape(-1, shape[-1]))
    return result.reshape(shape)


def _compact_axis(size: int, live: int) -> int:
    unit = torch.sym_min(size, 1)
    return unit + live * (size - unit)


def _slice_window_operand(value: Tensor, shape: tuple[int, ...]) -> Tensor:
    for axis, size in enumerate(shape):
        value = torch.ops.aten.slice.Tensor(value, axis, 0, size)
    return value


def _window_view(value: Tensor, shape: tuple[int, ...], live: int, compact: bool) -> Tensor:
    return _slice_window_operand(value, shape) if compact else restore_compact_view(value, shape, live)


@torch.compiler.allow_in_graph
class _ClampedWindowView(torch.autograd.Function):
    # For active windows the shapes agree. For empty windows the adjoint is a zero view.
    generate_vmap_rule = True

    @staticmethod
    def forward(value, shape, live, compact):
        return _window_view(value, shape, live, compact)

    @staticmethod
    def setup_context(ctx, inputs, output):
        value, ctx.output_shape, ctx.live, ctx.compact = inputs
        ctx.input_shape = value.shape
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, upstream):
        return (
            (None if upstream is None else restore_compact_view(upstream, ctx.input_shape, ctx.live)),
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, tangent, _shape, _live, _compact):
        return None if tangent is None else _window_view(tangent, ctx.output_shape, ctx.live, ctx.compact)


def _clamped_window_view(value: Tensor, shape: tuple[int, ...], live: int, *, compact: bool = False) -> Tensor:
    if needs_grad(value):
        return _ClampedWindowView.apply(value, shape, live, compact)
    return _window_view(value, shape, live, compact)


def _compact_pair(pair: Tensor, live: int) -> Tensor:
    return _clamped_window_view(pair, tuple(_compact_axis(size, live) for size in pair.shape), live, compact=True)


@torch.library.custom_op("oops::_clamped_atom_window_cpu_extent", mutates_args=(), device_types="cuda")
def _clamped_atom_window_cpu_extent(mapping: Tensor, extent: Tensor) -> Tensor:
    value = extent.item()
    _require_atom_extent_in_bounds(value, mapping.shape[-1])
    return mapping.new_full((), value, dtype=extent.dtype)


@torch.library.register_fake(_clamped_atom_window_cpu_extent)
def _clamped_atom_window_cpu_extent_fake(mapping: Tensor, extent: Tensor) -> Tensor:
    return mapping.new_empty((), dtype=extent.dtype)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_clamped_atom_window_cpu_extent", torch.library.fallthrough_kernel)
