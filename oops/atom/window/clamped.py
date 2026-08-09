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

from oops.runtime import is_external_fake, unsupported

from . import native
from ._mapping import _runtime_shared_mapping
from ._metadata import _empty_dense_windows, _pair_gradient_fake
from .triton import execution
from .triton.generic import WINDOW_FLOAT_DTYPES


def _gather_clamped(
    token_pair: Tensor,
    atom_to_token: Tensor,
    n_queries: int,
    n_keys: int,
    num_valid_atoms: int | Tensor,
) -> Tensor:
    if token_pair.is_cuda and (
        is_external_fake(token_pair) or not torch.cuda.is_available() or token_pair.dtype in WINDOW_FLOAT_DTYPES
    ):
        num_valid_atoms_tensor, num_valid_atoms_value = (
            (num_valid_atoms, -1) if isinstance(num_valid_atoms, Tensor) else (None, num_valid_atoms)
        )
        return _token_pair_to_atom_window_gather_clamped_forward(
            token_pair, atom_to_token, n_queries, n_keys, num_valid_atoms_tensor, num_valid_atoms_value
        )
    if token_pair.device.type not in ("cpu", "cuda"):
        raise unsupported(
            "token_pair_to_atom_window_gather",
            "requires CPU or CUDA tensors",
            device=token_pair.device,
        )
    return native._clamped_forward(token_pair, atom_to_token, n_queries, n_keys, num_valid_atoms)


@torch.library.custom_op(
    "oops::_token_pair_to_atom_window_gather_clamped_forward", mutates_args=(), device_types="cuda"
)
def _token_pair_to_atom_window_gather_clamped_forward(
    token_pair: Tensor,
    atom_to_token: Tensor,
    n_queries: int,
    n_keys: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    atom_to_token = _runtime_shared_mapping(atom_to_token)
    if token_pair.dtype in WINDOW_FLOAT_DTYPES:
        return execution._clamped_forward(
            token_pair, atom_to_token, n_queries, n_keys, num_valid_atoms_tensor, num_valid_atoms_value
        )
    return native._clamped_forward(
        token_pair,
        atom_to_token,
        n_queries,
        n_keys,
        num_valid_atoms_tensor if num_valid_atoms_tensor is not None else num_valid_atoms_value,
    )


@torch.library.register_fake(_token_pair_to_atom_window_gather_clamped_forward)
def _token_pair_to_atom_window_gather_clamped_forward_fake(
    token_pair: Tensor,
    atom_to_token: Tensor,
    n_queries: int,
    n_keys: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    del num_valid_atoms_tensor, num_valid_atoms_value
    return _empty_dense_windows(token_pair, atom_to_token, n_queries, n_keys)


@torch.library.custom_op(
    "oops::_token_pair_to_atom_window_gather_clamped_backward", mutates_args=(), device_types="cuda"
)
def _token_pair_to_atom_window_gather_clamped_backward(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    shape = (*upstream.shape[:-4], tokens, tokens, upstream.shape[-1])
    if upstream.numel() == 0:
        return upstream.new_zeros(()).expand(shape)
    atom_to_token = _runtime_shared_mapping(atom_to_token)
    if upstream.dtype in WINDOW_FLOAT_DTYPES:
        return execution._clamped_backward(
            upstream, atom_to_token, tokens, num_valid_atoms_tensor, num_valid_atoms_value
        )
    return native._clamped_backward(
        upstream,
        atom_to_token,
        shape,
        num_valid_atoms_tensor if num_valid_atoms_tensor is not None else num_valid_atoms_value,
    )


@torch.library.register_fake(_token_pair_to_atom_window_gather_clamped_backward)
def _token_pair_to_atom_window_gather_clamped_backward_fake(
    upstream: Tensor,
    atom_to_token: Tensor,
    tokens: int,
    num_valid_atoms_tensor: Tensor | None,
    num_valid_atoms_value: int,
) -> Tensor:
    del atom_to_token, num_valid_atoms_tensor, num_valid_atoms_value
    return _pair_gradient_fake(upstream, (*upstream.shape[:-4], tokens, tokens, upstream.shape[-1]))


def _token_pair_to_atom_window_gather_clamped_setup_context(ctx, inputs, output):
    del output
    token_pair, atom_to_token, _n_queries, _n_keys, num_valid_atoms_tensor, num_valid_atoms_value = inputs
    ctx.save_for_backward(atom_to_token, num_valid_atoms_tensor)
    ctx.tokens, ctx.num_valid_atoms_value = token_pair.shape[-2], num_valid_atoms_value


def _token_pair_to_atom_window_gather_clamped_autograd_backward(ctx, upstream):
    if torch.is_grad_enabled():
        raise unsupported("token_pair_to_atom_window_gather", "does not support higher-order AD")
    atom_to_token, num_valid_atoms_tensor = ctx.saved_tensors
    return (
        _token_pair_to_atom_window_gather_clamped_backward(
            upstream, atom_to_token, ctx.tokens, num_valid_atoms_tensor, ctx.num_valid_atoms_value
        ),
        None,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    _token_pair_to_atom_window_gather_clamped_forward,
    _token_pair_to_atom_window_gather_clamped_autograd_backward,
    setup_context=_token_pair_to_atom_window_gather_clamped_setup_context,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_token_pair_to_atom_window_gather_clamped_forward",
    "_token_pair_to_atom_window_gather_clamped_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
