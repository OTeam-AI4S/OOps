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

import operator

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    is_compiling,
    is_external_fake,
    require_integer,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    unsupported,
)

from ..layout import AtomTokenLayout
from . import native
from ._mapping import _require_atom_extent_in_bounds, _shared_mapping_condition
from .clamped import _gather_clamped
from .nested import _token_pair_to_atom_window_gather_nested
from .triton import (
    supports_token_pair_to_atom_window_gather_dense,
    triton_token_pair_to_atom_window_gather_dense,
)

_INTEGER_EXTENT_DTYPES = (
    torch.bool,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def token_pair_to_atom_window_gather(
    token_pair: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor | AtomTokenLayout,
    *,
    num_query_atoms: int = 32,
    num_key_atoms: int = 128,
    num_valid_atoms: int | Tensor | None = None,
) -> Tensor | NestedTensor:
    r"""Gather token-pair features into local atom-pair windows.

    Args:
        token_pair: Features shaped ``(..., N, N, C)``, or a NestedTensor
            with ``(*prefix, N_i, N_i, C)`` elements in either token-axis order.
            Nested prefix dimensions are common to all samples.
        atom_to_token: An ``AtomTokenLayout`` or same-device ``torch.long``
            mapping shared over the batch with shape ``(A,)``, or per-example
            ``(..., A)`` with matching batch axes. Nested pair inputs require
            local ``(A_i,)`` mapping elements shared across the prefix.
        num_query_atoms: Positive query-window width.
        num_key_atoms: Positive key-window width.
        num_valid_atoms: Optional valid atom extent selecting clamped key
            starts. Dense calls accept an integer, an object implementing
            ``__index__``, or a one-element integer, boolean, or floating-point
            tensor with a value in ``[0, A]``. Floating-point extents are truncated
            to integers. Nested calls accept a shared integer or a CPU/CUDA
            integer vector with one extent in ``[0, A_i]`` per sample.

    Returns:
        Features in the input dtype, shaped
        ``(..., ceil(A / num_query_atoms), num_query_atoms, num_key_atoms, C)`` or containing
        nested elements of shape
        ``(*prefix, ceil(A_i / num_query_atoms), num_query_atoms, num_key_atoms, C)``.
        Padded query and key slots select token zero.

    Raises:
        TypeError: Window widths or ``num_valid_atoms`` have an invalid type or dtype.
        ValueError: Window widths, extents, shapes, devices, or nested
            topology violate the contract.
        OOpsUnsupportedError: The device, dtype, layout, launch extent, or
            forward-mode differentiation is unsupported.
        RuntimeError: PyTorch rejects an operation for the requested dtype or
            view, or CUDA extent validation fails, possibly asynchronously.

    Notes:
        Dense inputs without ``num_valid_atoms`` require strided CUDA features;
        nested inputs require strided CUDA float16, bfloat16, float32, or
        float64 features. Nested calls accept rectangular or ragged token and
        atom axes. CUDA Graph replay preserves the captured nested topology.
        Full-graph compilation supports dense and nested CUDA layouts with
        dynamic atom extents.

        Dense calls with ``num_valid_atoms`` also accept CPU inputs, and dense
        calls support complex, integer, and boolean dtypes (integer and boolean
        features support forward only). Features and upstream gradients may be
        strided or have broadcast batch prefixes. On CPU and for non-real-float
        CUDA dtypes, support depends on PyTorch indexing, view resolution, and
        gradient accumulation on the selected device.

        For a centered window, the key start precedes its query start by
        ``(num_key_atoms - num_query_atoms) // 2`` atoms. Query and key slots outside the
        atom extent select token zero. With ``num_valid_atoms``, key starts are clamped to
        ``[0, max(num_valid_atoms - num_key_atoms, 0)]``. When fewer atoms are valid
        than ``num_key_atoms``, starts are zero and later key slots select token zero.

        First-order reverse mode differentiates ``token_pair``. On CUDA, gradients
        are always deterministic across all dense, clamped, and nested layouts.
        Forward-mode and higher-order AD are unsupported. Index contents are not
        validated here. Out-of-range token ids are outside the numerical contract.
        Validate untrusted mappings with ``validate_atom_to_token``.

    Examples:
        >>> import torch
        >>> from oops import token_pair_to_atom_window_gather
        >>> if torch.cuda.is_available():
        ...     pair = torch.zeros(2, 2, 4, device="cuda")
        ...     mapping = torch.tensor([0, 0, 1, 1], device="cuda")
        ...     result = token_pair_to_atom_window_gather(pair, mapping, num_query_atoms=2, num_key_atoms=4)
        ...     assert result.shape == (2, 2, 4, 4)
    """
    num_query_atoms, num_key_atoms = _check_window(num_query_atoms, num_key_atoms)
    if isinstance(token_pair, NestedTensor):
        if not isinstance(atom_to_token, NestedTensor):
            raise ValueError(
                "token_pair_to_atom_window_gather token_pair and atom_to_token must both be NestedTensor "
                "or both be dense"
            )
        return _token_pair_to_atom_window_gather_nested(
            token_pair,
            atom_to_token,
            num_query_atoms,
            num_key_atoms,
            num_valid_atoms,
        )
    if isinstance(atom_to_token, NestedTensor):
        raise ValueError(
            "token_pair_to_atom_window_gather token_pair and atom_to_token must both be NestedTensor or both be dense"
        )
    if token_pair.dim() < 3:
        raise ValueError("token_pair must have shape (..., N_token, N_token, C)")
    require_shape(token_pair.shape[-2] == token_pair.shape[-3], "token_pair token dimensions must be square")
    require_no_forward_mode("token_pair_to_atom_window_gather", token_pair)
    index = atom_to_token.atom_to_token if isinstance(atom_to_token, AtomTokenLayout) else atom_to_token
    require_same_device("token_pair_to_atom_window_gather", token_pair, index)
    if token_pair.layout is not torch.strided or index.layout is not torch.strided:
        raise unsupported(
            "token_pair_to_atom_window_gather",
            "requires strided token_pair and atom_to_token",
            token_pair_layout=token_pair.layout,
            atom_to_token_layout=index.layout,
        )
    if index.dtype != torch.long:
        raise ValueError("atom_to_token must be a long tensor")
    if index.dim() < 1:
        raise ValueError("atom_to_token must have an atom dimension")
    tokens = token_pair.shape[-2]
    require_shape((tokens > 0) | (index.shape[-1] == 0), "nonempty atom_to_token requires at least one token")
    if isinstance(atom_to_token, Tensor):
        shared = _shared_mapping_condition(atom_to_token)
        matching_prefix = atom_to_token.dim() == token_pair.dim() - 2
        if matching_prefix:
            for mapping_size, pair_size in zip(atom_to_token.shape[:-1], token_pair.shape[:-3]):
                matching_prefix = matching_prefix & (mapping_size == pair_size)
        require_shape(shared | matching_prefix, "batched atom_to_token dimensions must match token_pair")
    else:
        require_shape(atom_to_token.num_tokens == tokens, "AtomTokenLayout.num_tokens must match token_pair")
    if num_valid_atoms is not None:
        num_valid_atoms = _normalize_dense_extent(num_valid_atoms, index.shape[-1])
        return _gather_clamped(
            token_pair,
            index,
            num_query_atoms,
            num_key_atoms,
            num_valid_atoms,
        )
    if supports_token_pair_to_atom_window_gather_dense(token_pair, atom_to_token, num_query_atoms, num_key_atoms):
        return triton_token_pair_to_atom_window_gather_dense(token_pair, atom_to_token, num_query_atoms, num_key_atoms)
    if token_pair.is_cuda:
        return native._clamped_forward(token_pair, index, num_query_atoms, num_key_atoms, None)
    raise unsupported(
        "token_pair_to_atom_window_gather",
        "requires a strided CUDA token_pair and a strided CUDA atom_to_token within CUDA launch limits",
        token_pair_dtype=token_pair.dtype,
        token_pair_contiguous=token_pair.is_contiguous(),
        device=token_pair.device,
        atom_to_token_device=index.device,
        atom_to_token_contiguous=index.is_contiguous(),
    )


def _check_window(num_query_atoms: int, num_key_atoms: int) -> tuple[int, int]:
    try:
        if isinstance(num_query_atoms, bool) or isinstance(num_key_atoms, bool):
            raise TypeError
        num_query_atoms = require_integer(num_query_atoms, "window sizes")
        num_key_atoms = require_integer(num_key_atoms, "window sizes")
    except (TypeError, ValueError):
        raise TypeError("window sizes must be integers") from None
    if num_query_atoms <= 0 or num_key_atoms <= 0:
        raise ValueError("window sizes must be positive")
    return num_query_atoms, num_key_atoms


def _normalize_dense_extent(num_valid_atoms: int | Tensor, atoms: int) -> int | Tensor:
    if isinstance(num_valid_atoms, Tensor):
        if num_valid_atoms.dtype not in _INTEGER_EXTENT_DTYPES and not num_valid_atoms.is_floating_point():
            raise TypeError("num_valid_atoms must use a real tensor dtype")
        if num_valid_atoms.layout is not torch.strided:
            raise unsupported("token_pair_to_atom_window_gather", "requires a strided num_valid_atoms tensor")
        require_shape(num_valid_atoms.numel() == 1, "num_valid_atoms must contain one value")
        num_valid_atoms = num_valid_atoms.reshape(())
        floating_extent = None
        if num_valid_atoms.is_floating_point():
            work_dtype = torch.float64 if num_valid_atoms.dtype == torch.float64 else torch.float32
            floating_extent = num_valid_atoms.to(work_dtype)
        num_valid_atoms = (num_valid_atoms if floating_extent is None else floating_extent).to(torch.int64)
        valid = (num_valid_atoms >= 0) & (num_valid_atoms <= atoms)
        if floating_extent is not None:
            # Check the fractional remainder without rounding the integer atom bound.
            valid = (
                valid
                & (floating_extent >= 0)
                & (floating_extent < 2.0**63)
                & ((num_valid_atoms < atoms) | (floating_extent == num_valid_atoms.to(floating_extent.dtype)))
            )
        if is_compiling() and not num_valid_atoms.is_cuda:
            torch._check_tensor_all(valid)
        elif num_valid_atoms.is_cuda or is_external_fake(num_valid_atoms):
            torch._assert_async(torch.all(valid), "num_valid_atoms must be in [0, N_atom]")
        elif not bool(torch.all(valid)):
            raise ValueError("num_valid_atoms must be in [0, N_atom]")
    else:
        if not isinstance(num_valid_atoms, (int, torch.SymInt)):
            try:
                num_valid_atoms = operator.index(num_valid_atoms)
            except TypeError:
                raise TypeError("num_valid_atoms must be an integer or a one-element real tensor") from None
        _require_atom_extent_in_bounds(num_valid_atoms, atoms)
    return num_valid_atoms
