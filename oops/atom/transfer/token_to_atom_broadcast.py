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
    STANDARD_FLOAT_DTYPES,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
    needs_grad,
    require_same_device,
    require_shape,
    zeros_with_dependency,
)

from ..layout import AtomTokenLayout
from ._mapping import _active_atoms, _expand_index_prefix, _gather, _restore_atom_axis
from ._reduction import _atom_to_token_reduce
from .assignment import (
    _assignment_dtype,
    _contract_assignment,
    _narrow_assignment,
    _prepare_assignment_autocast,
)
from .nested import _token_to_atom_broadcast_nested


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
        if (
            layout is not None
            and (layout.atoms_per_token is not None or layout.sorted_layout is not None)
            and token.is_cuda
            and token.dtype in STANDARD_FLOAT_DTYPES
            and token.layout is torch.strided
            and atom_to_token.layout is torch.strided
            and needs_grad(token)
            and not forward_mode_active(token)
            and not functorch_transforms_active()
        ):
            return _TokenLayoutBroadcast.apply(token, layout)
        return _token_to_atom_broadcast_index(token, atom_to_token)
    if atom_to_token.dim() < 2:
        raise ValueError("dense atom_to_token must have shape (..., N_atom, N_token)")
    require_shape(atom_to_token.shape[-1] == token.shape[-2], "dense atom_to_token token dimension must match token")
    prepared_token, prepared_weights = _prepare_assignment_autocast(token.device.type, token, atom_to_token)
    assert prepared_token is not None and prepared_weights is not None
    token, atom_to_token = prepared_token, prepared_weights
    with torch.autocast(token.device.type, enabled=False):
        dtype = _assignment_dtype(token, atom_to_token)
        if token.layout == atom_to_token.layout == torch.strided:
            live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1], *atom_to_token.shape[:-1])), 1)
            if not statically_known_true(live == 1):
                atom_to_token = _narrow_assignment(atom_to_token, -1, live)
                token = _narrow_assignment(token, -2, live)
        return _contract_assignment(atom_to_token.to(dtype), token.to(dtype)).to(token.dtype)


@torch.compiler.allow_in_graph
class _TokenLayoutBroadcast(torch.autograd.Function):
    @staticmethod
    def forward(token: Tensor, layout: AtomTokenLayout) -> Tensor:
        atoms = layout.atom_to_token.numel()
        tokens = token.shape[-2]
        live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1])), 1)
        if statically_known_true(live * atoms == 0):
            return torch.zeros((*token.shape[:-2], atoms, token.shape[-1]), device=token.device, dtype=token.dtype)
        gather_index = _active_atoms(layout.atom_to_token, -1, live).clamp(0, tokens - 1)
        return _restore_atom_axis(token.index_select(-2, gather_index), -2, atoms)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        _token, layout = inputs
        ctx.layout = layout
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient: Tensor | None):
        if gradient is None:
            return None, None
        grad_token = _atom_to_token_reduce(
            gradient,
            ctx.layout,
            normalize=False,
            denominator_offset=0.0,
        )
        assert isinstance(grad_token, Tensor)
        return grad_token, None


class _TokenIndexCudaBroadcast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token: Tensor, raw_mapping: Tensor, gather_index: Tensor, shared: bool) -> Tensor:
        ctx.save_for_backward(raw_mapping, gather_index)
        ctx.num_tokens = token.shape[-2]
        ctx.shared = shared
        ctx.set_materialize_grads(False)
        return token.index_select(-2, gather_index) if shared else token.gather(-2, gather_index)

    @staticmethod
    def backward(ctx, gradient: Tensor | None):
        if gradient is None:
            return None, None, None, None
        raw_mapping, gather_index = ctx.saved_tensors
        if not torch.is_grad_enabled():
            grad_token = _atom_to_token_reduce(
                gradient,
                raw_mapping,
                num_tokens=ctx.num_tokens,
                normalize=False,
                denominator_offset=0.0,
            )
            assert isinstance(grad_token, Tensor)
            return grad_token, None, None, None
        dtype = torch.float32 if gradient.dtype in (torch.float16, torch.bfloat16) else gradient.dtype
        shape = (*gradient.shape[:-2], ctx.num_tokens, gradient.shape[-1])
        result = torch.zeros(shape, device=gradient.device, dtype=dtype)
        if ctx.shared:
            result = result.index_add(-2, gather_index, gradient.to(dtype)).to(gradient.dtype)
        else:
            result = result.scatter_add(-2, gather_index, gradient.to(dtype)).to(gradient.dtype)
        return result, None, None, None


def _token_to_atom_broadcast_index(token: Tensor, atom_to_token: Tensor) -> Tensor:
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
    atoms = atom_to_token.shape[-1]
    if token.layout == atom_to_token.layout == torch.strided:
        live = torch.sym_min(prod((*token.shape[:-2], token.shape[-1])), 1)
        if statically_known_true(live * atoms == 0) and not token.is_quantized:
            if not shared:
                # Validate the index prefix before returning the empty shape.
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
    if (
        not is_compiling()
        and not is_external_fake(token)
        and token.is_cuda
        and token.dtype in STANDARD_FLOAT_DTYPES
        and token.layout is torch.strided
        and atom_to_token.layout is torch.strided
        and needs_grad(token)
        and not forward_mode_active(token)
        and not functorch_transforms_active()
        and token.numel() > 0
        and atoms > 0
    ):
        return _TokenIndexCudaBroadcast.apply(token, atom_to_token, gather_index, shared)
    return _restore_atom_axis(_gather(token, gather_index, -2, shared), -2, atoms)
