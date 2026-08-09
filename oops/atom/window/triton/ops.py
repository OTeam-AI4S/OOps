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

from oops.runtime import is_compiling, is_external_fake
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import unsupported

from ...layout import AtomTokenLayout
from .._metadata import _empty_dense_windows, _pair_gradient_fake
from . import execution


def triton_token_pair_to_atom_window_gather_dense(
    token_pair: Tensor,
    atom_to_token: Tensor | AtomTokenLayout,
    n_queries: int,
    n_keys: int,
) -> Tensor:
    atoms_per_token = atom_to_token.atoms_per_token if isinstance(atom_to_token, AtomTokenLayout) else None
    atom_to_token = atom_to_token.atom_to_token if isinstance(atom_to_token, AtomTokenLayout) else atom_to_token

    if tensors_need_grad(token_pair):
        return _token_pair_to_atom_window_gather_dense_forward(
            token_pair,
            atom_to_token,
            atoms_per_token,
            n_queries,
            n_keys,
        )
    compiling = is_compiling()
    pair_type = type(token_pair)
    external_fake = (
        not compiling
        and pair_type is not Tensor
        and pair_type is not torch.nn.Parameter
        and is_external_fake(token_pair)
    )
    if compiling or external_fake:
        return _token_pair_to_atom_window_gather_dense_forward(
            token_pair,
            atom_to_token,
            atoms_per_token,
            n_queries,
            n_keys,
        )
    return execution._dense_forward(
        token_pair,
        atom_to_token,
        atoms_per_token,
        n_queries,
        n_keys,
    )


@torch.library.custom_op("oops::_token_pair_to_atom_window_gather_dense_forward", mutates_args=(), device_types="cuda")
def _token_pair_to_atom_window_gather_dense_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    atoms_per_token: int | None,
    n_queries: int,
    n_keys: int,
) -> Tensor:
    return execution._dense_forward(
        token_pair,
        atom_to_token,
        atoms_per_token,
        n_queries,
        n_keys,
    )


@torch.library.register_fake(_token_pair_to_atom_window_gather_dense_forward)
def _token_pair_to_atom_window_gather_dense_forward_fake(
    token_pair: Tensor,
    atom_to_token: Tensor,
    atoms_per_token: int | None,
    n_queries: int,
    n_keys: int,
) -> Tensor:
    del atoms_per_token
    return _empty_dense_windows(token_pair, atom_to_token, n_queries, n_keys)


@torch.library.custom_op(
    "oops::_token_pair_to_atom_window_gather_dense_backward",
    mutates_args=(),
    device_types="cuda",
)
def _token_pair_to_atom_window_gather_dense_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    atoms_per_token: int | None,
) -> Tensor:
    return execution._dense_backward(
        upstream,
        atom_to_token,
        tokens,
        atoms_per_token,
    )


@torch.library.register_fake(_token_pair_to_atom_window_gather_dense_backward)
def _token_pair_to_atom_window_gather_dense_backward_fake(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    atoms_per_token: int | None,
) -> Tensor:
    del atom_to_token, atoms_per_token
    shape = (*upstream.shape[:-4], tokens, tokens, upstream.shape[-1])
    return _pair_gradient_fake(upstream, shape)


def _token_pair_to_atom_window_gather_dense_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, int | None, int, int],
    output: Tensor,
) -> None:
    del output
    token_pair, atom_to_token, atoms_per_token, _n_queries, _n_keys = inputs
    ctx.tokens = token_pair.shape[-2]
    ctx.atoms_per_token = atoms_per_token
    compiling = is_compiling()
    pair_type = type(token_pair)
    ctx.semantic_boundary = compiling or (
        pair_type is not Tensor and pair_type is not torch.nn.Parameter and is_external_fake(token_pair)
    )
    ctx.save_for_backward(atom_to_token)


def _token_pair_to_atom_window_gather_dense_autograd_backward(
    ctx, upstream: Tensor
) -> tuple[Tensor, None, None, None, None]:
    if torch.is_grad_enabled():
        raise unsupported("token_pair_to_atom_window_gather", "does not support higher-order AD")
    (atom_to_token,) = ctx.saved_tensors
    if ctx.semantic_boundary:
        grad_token_pair = _token_pair_to_atom_window_gather_dense_backward(
            upstream,
            atom_to_token,
            ctx.tokens,
            ctx.atoms_per_token,
        )
    else:
        grad_token_pair = execution._dense_backward(
            upstream,
            atom_to_token,
            ctx.tokens,
            ctx.atoms_per_token,
        )
    return grad_token_pair, None, None, None, None


torch.library.register_autograd(
    _token_pair_to_atom_window_gather_dense_forward,
    _token_pair_to_atom_window_gather_dense_autograd_backward,
    setup_context=_token_pair_to_atom_window_gather_dense_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_token_pair_to_atom_window_gather_dense_forward",
    "_token_pair_to_atom_window_gather_dense_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


_TOKEN_PAIR_WINDOW_NESTED_FORWARD_SCHEMA = (
    "(Tensor token_pair, Tensor atom_to_token, Tensor token_offsets, Tensor atom_offsets, "
    "Tensor packed_metadata, Tensor block_to_sample, int n_queries, int n_keys, "
    "bool has_num_valid_atoms, bool transpose_pair) -> Tensor"
)


def triton_token_pair_to_atom_window_gather_nested(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    if not tensors_need_grad(token_pair):
        compiling = is_compiling()
        pair_type = type(token_pair)
        external_fake = (
            not compiling
            and pair_type is not Tensor
            and pair_type is not torch.nn.Parameter
            and is_external_fake(token_pair)
        )
        if not compiling and not external_fake:
            return execution._nested_forward(
                token_pair,
                atom_to_token,
                token_offsets,
                atom_offsets,
                packed_metadata,
                block_to_sample,
                n_queries,
                n_keys,
                has_num_valid_atoms,
                transpose_pair,
            )
    return _token_pair_to_atom_window_gather_nested_forward(
        token_pair,
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )


@torch.library.custom_op(
    "oops::_token_pair_to_atom_window_gather_nested_forward",
    mutates_args=(),
    device_types="cuda",
    schema=_TOKEN_PAIR_WINDOW_NESTED_FORWARD_SCHEMA,
)
def _token_pair_to_atom_window_gather_nested_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    return execution._nested_forward(
        token_pair,
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )


@torch.library.register_fake(_token_pair_to_atom_window_gather_nested_forward)
def _token_pair_to_atom_window_gather_nested_forward_fake(
    token_pair: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    del (
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        has_num_valid_atoms,
        transpose_pair,
    )
    return torch.empty(
        (block_to_sample.shape[0], n_queries, n_keys, token_pair.shape[1]),
        device=token_pair.device,
        dtype=token_pair.dtype,
    )


_TOKEN_PAIR_WINDOW_NESTED_BACKWARD_SCHEMA = (
    "(Tensor upstream, Tensor atom_to_token, Tensor token_offsets, Tensor atom_offsets, "
    "Tensor packed_metadata, Tensor block_to_sample, SymInt pair_positions, int n_queries, int n_keys, "
    "bool has_num_valid_atoms, bool transpose_pair) -> Tensor"
)


@torch.library.custom_op(
    "oops::_token_pair_to_atom_window_gather_nested_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_TOKEN_PAIR_WINDOW_NESTED_BACKWARD_SCHEMA,
)
def _token_pair_to_atom_window_gather_nested_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    pair_positions: int,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    return execution._nested_backward(
        upstream,
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        pair_positions,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )


for _op in (
    "_token_pair_to_atom_window_gather_nested_forward",
    "_token_pair_to_atom_window_gather_nested_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


@torch.library.register_fake(_token_pair_to_atom_window_gather_nested_backward)
def _token_pair_to_atom_window_gather_nested_backward_fake(
    upstream: Tensor,
    atom_to_token: Tensor,
    token_offsets: Tensor,
    atom_offsets: Tensor,
    packed_metadata: Tensor,
    block_to_sample: Tensor,
    pair_positions: int,
    n_queries: int,
    n_keys: int,
    has_num_valid_atoms: bool,
    transpose_pair: bool,
) -> Tensor:
    del (
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    )
    return _pair_gradient_fake(upstream, (pair_positions, upstream.shape[-1]))


def _token_pair_to_atom_window_gather_nested_setup_context(ctx, inputs, output) -> None:
    (
        token_pair,
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        n_queries,
        n_keys,
        has_num_valid_atoms,
        transpose_pair,
    ) = inputs
    del output
    ctx.save_for_backward(
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
    )
    ctx.has_num_valid_atoms = has_num_valid_atoms
    ctx.pair_positions = token_pair.shape[0]
    ctx.n_queries = n_queries
    ctx.n_keys = n_keys
    ctx.transpose_pair = transpose_pair


def _token_pair_to_atom_window_gather_nested_autograd_backward(ctx, upstream: Tensor):
    if torch.is_grad_enabled():
        raise unsupported("token_pair_to_atom_window_gather", "does not support higher-order AD")
    (
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
    ) = ctx.saved_tensors
    grad_pair = _token_pair_to_atom_window_gather_nested_backward(
        upstream,
        atom_to_token,
        token_offsets,
        atom_offsets,
        packed_metadata,
        block_to_sample,
        ctx.pair_positions,
        ctx.n_queries,
        ctx.n_keys,
        ctx.has_num_valid_atoms,
        ctx.transpose_pair,
    )
    return grad_pair, None, None, None, None, None, None, None, None, None


torch.library.register_autograd(
    _token_pair_to_atom_window_gather_nested_forward,
    _token_pair_to_atom_window_gather_nested_autograd_backward,
    setup_context=_token_pair_to_atom_window_gather_nested_setup_context,
)
