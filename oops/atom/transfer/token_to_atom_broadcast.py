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
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    require_same_device,
    require_shape,
    unsupported,
)

from ..layout import AtomTokenLayout
from . import native
from ._mapping import _expand_index_prefix
from .assignment import (
    _assignment_dtype,
    _narrow_assignment,
    _prepare_assignment_autocast,
)
from .nested import _token_to_atom_broadcast_nested
from .triton import (
    INDEXED_FLOAT_DTYPES,
    triton_assignment_contract,
    triton_token_to_atom_broadcast_dense,
)


def token_to_atom_broadcast(
    token: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor | AtomTokenLayout,
) -> Tensor | NestedTensor:
    r"""Broadcast token features to their assigned atoms.

    Args:
        token: Features shaped ``(..., N, C)``, or a NestedTensor containing
            ``(N_i, C)`` or explicit-sample ``(S, N_i, C)`` elements.
        atom_to_token: An ``AtomTokenLayout``, local-long indices shaped
            ``(A,)`` or ``(..., A)``, or non-``torch.long`` dense assignment
            weights ``(..., A, N)``. A sampled dense input ``(*prefix, S, N, C)``
            also accepts ``(*prefix, A)`` indices shared over ``S``. Nested
            inputs require matching local-long ``(A_i,)`` mapping elements.

    Returns:
        Atom features in the token dtype, shaped ``(..., A, C)`` or containing
        nested ``(A_i, C)`` / ``(S, A_i, C)`` elements. Long indices are clamped
        to the local token range before selecting features. Assignment matrices
        apply their declared weights.

    Raises:
        ValueError: Shapes, devices, mapping topology, or a layout's token
            count disagree, or atoms reference an empty token axis.
        OOpsUnsupportedError: Nested packing is unsupported or an empty
            wrapper batch does not retain element rank.

    Notes:
        Dense assignments preserve the precision of floating assignment weights
        outside autocast and follow active half-precision autocast when no
        operand is float64.
        With floating features, non-``torch.long`` integer assignment weights use at least FP32 arithmetic.
        Cast integer weight literals (such as ``torch.tensor([[...]], dtype=torch.int32)``) because
        ``torch.tensor`` integer literals default to ``torch.long`` index semantics.
        Half-precision and BF16 index gradients accumulate in FP32 before casting to the token dtype.
        Supported devices,
        dtypes, and differentiation follow PyTorch operand rules. Full-graph
        compilation supports dynamic token/atom lengths and empty sample axes.

        Dense index batch axes can be singleton and broadcast to the
        feature batch axes. Nested sample topology is preserved.
        Index contents are not validated here. Validate untrusted mappings with
        ``validate_atom_to_token``.

    Examples:
        >>> import torch
        >>> from oops import token_to_atom_broadcast
        >>> tokens = torch.tensor([[2.0], [9.0]])
        >>> mapping = torch.tensor([0, 0, 1])
        >>> token_to_atom_broadcast(tokens, mapping).tolist()
        [[2.0], [2.0], [9.0]]
        >>> weights = torch.tensor([[1, 1], [0, 1]], dtype=torch.int32)
        >>> token_to_atom_broadcast(tokens, weights).tolist()
        [[11.0], [9.0]]
    """
    if isinstance(token, NestedTensor):
        if not isinstance(atom_to_token, NestedTensor):
            raise ValueError(
                "token_to_atom_broadcast token and atom_to_token must both be NestedTensor or both be dense"
            )
        return _token_to_atom_broadcast_nested(token, atom_to_token)
    if isinstance(atom_to_token, NestedTensor):
        raise ValueError("token_to_atom_broadcast token and atom_to_token must both be NestedTensor or both be dense")

    if token.dim() < 2:
        raise ValueError("token must have shape (..., N_token, C)")
    layout: AtomTokenLayout | None = None
    if isinstance(atom_to_token, AtomTokenLayout):
        require_shape(
            atom_to_token.num_tokens == token.shape[-2], "AtomTokenLayout.num_tokens must match token.shape[-2]"
        )
        layout = atom_to_token
        atom_to_token = layout.atom_to_token
    require_same_device("token_to_atom_broadcast", token, atom_to_token)

    if atom_to_token.dtype == torch.long:
        tokens = token.shape[-2]
        require_shape(
            (tokens > 0) | (atom_to_token.numel() == 0),
            "token must contain at least one token when atom_to_token is non-empty",
        )
        shared = atom_to_token.dim() == 1
        omits_samples = token.dim() >= 4 and atom_to_token.dim() == token.dim() - 2
        if not (shared or omits_samples or atom_to_token.dim() == token.dim() - 1):
            raise ValueError(
                "index atom_to_token must have shape (N_atom,), match all token batch dimensions, "
                "or omit only the final leading sample axis"
            )
        if not shared and atom_to_token.layout is torch.strided:
            prefix = token.shape[:-3] if omits_samples else token.shape[:-2]
            _expand_index_prefix(atom_to_token, prefix, "token_to_atom_broadcast")

        if (
            token.is_cuda
            and token.layout is torch.strided
            and atom_to_token.layout is torch.strided
            and token.dtype in INDEXED_FLOAT_DTYPES
        ):
            regular_width = (layout.atoms_per_token or 0) if layout is not None else 0
            mapping_batch_repeat = prod(token.shape[:-2]) if shared else (token.shape[-3] if omits_samples else 1)
            return triton_token_to_atom_broadcast_dense(
                token,
                atom_to_token,
                regular_width,
                mapping_batch_repeat,
            )
        if token.device.type in ("cpu", "cuda"):
            return native._cpu_token_to_atom_broadcast_index(token, atom_to_token)
        raise unsupported("token_to_atom_broadcast", "requires CPU or CUDA tensors", device=token.device)

    if atom_to_token.dim() < 2:
        raise ValueError("dense atom_to_token must have shape (..., N_atom, N_token)")
    require_shape(atom_to_token.shape[-1] == token.shape[-2], "dense atom_to_token token dimension must match token")

    if (
        token.is_cuda
        and token.layout is torch.strided
        and atom_to_token.layout is torch.strided
        and token.dtype in INDEXED_FLOAT_DTYPES
        and not atom_to_token.dtype.is_complex
    ):
        prepared_token, prepared_weights = _prepare_assignment_autocast("cuda", token, atom_to_token)
        assert prepared_token is not None and prepared_weights is not None
        token, atom_to_token = prepared_token, prepared_weights
        with torch.autocast("cuda", enabled=False):
            work_dtype = _assignment_dtype(token, atom_to_token)
            live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1], *atom_to_token.shape[:-1])), 1)
            if not statically_known_true(live == 1):
                atom_to_token = _narrow_assignment(atom_to_token, -1, live)
                token = _narrow_assignment(token, -2, live)
            return triton_assignment_contract(
                atom_to_token,
                token,
                work_dtype=work_dtype,
                out_dtype=token.dtype,
            )
    if token.device.type in ("cpu", "cuda"):
        return native._cpu_assignment_broadcast(token, atom_to_token)
    raise unsupported("token_to_atom_broadcast", "requires CPU or CUDA tensors", device=token.device)
