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

from danling.tensors import NestedTensor
from torch import Tensor

from ..layout import AtomTokenLayout
from ._reduction import _atom_to_token_reduce


def atom_to_token_mean(
    atom: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor | AtomTokenLayout,
    *,
    num_tokens: int | None = None,
    token_reference: NestedTensor | None = None,
    atom_mask: Tensor | NestedTensor | None = None,
    denominator_offset: float = 0.0,
) -> Tensor | NestedTensor:
    r"""Compute a guarded weighted mean of atom features for each token.

    Args:
        atom: Features shaped ``(..., A, C)``, or a NestedTensor with
            ``(A_i, C)`` or ``(S, A_i, C)`` elements.
        atom_to_token: Non-``torch.long`` dense assignment weights shaped
            ``(..., A, N)``, local-long indices, or an ``AtomTokenLayout``. Dense
            indices may be
            globally shared ``(A,)``, match or broadcast to feature batch axes,
            or omit the sample axis in ``(*prefix, S, A, C)``. Nested mappings contain
            local ``(A_i,)`` indices.
        num_tokens: Output token count, required for bare dense indices.
            A layout carries this count; nested calls use ``token_reference``.
        token_reference: NestedTensor defining output token lengths. Sampled
            atoms accept reference elements ``(N_i, C_ref)``,
            ``(1, N_i, C_ref)``, or ``(S, N_i, C_ref)``.
        atom_mask: Optional non-complex atom weights. For dense assignments,
            a scalar or ``(..., A)`` with broadcastable batch axes and an
            optional singleton atom axis. For dense indices, matches the atom
            shape without channels. Nested sampled masks may contain
            ``(A_i,)``, ``(1, A_i)``, or ``(S, A_i)`` elements.
            Floating weights are differentiable.
        denominator_offset: Offset added to positive weighted counts. The
            default gives AF3/Protenix semantics; ``1e-6`` gives Boltz semantics.

    Returns:
        Token features in the atom dtype: ``(..., N, C)`` for dense inputs,
        or nested ``(N_i, C)`` / ``(S, N_i, C)`` elements. The mean is
        ``sum / where(count > 0, count + denominator_offset, 1)``;
        ``atom_mask`` weights both sum and count. Empty tokens return zero.
        Non-``torch.long`` integer dense assignments follow PyTorch true-division dtype promotion.

    Raises:
        ValueError: Operand shapes, devices, mapping lengths, or nested topology disagree.
        OOpsUnsupportedError: An index-based call has an unsupported device,
            dtype, layout, or launch extent, or a forward-mode tangent is supplied
            on ``atom`` or ``atom_mask``.

    Notes:
        Dense assignments preserve floating assignment and mask precision outside
        autocast and follow active half-precision autocast when no operand is
        float64. With floating features, non-``torch.long`` integer assignment
        weights and integer mask weights use at least FP32 arithmetic for dense
        assignments (cast integer weight literals to e.g. ``torch.int32``, since
        ``torch.tensor`` integer literals default to ``torch.long`` index semantics).
        CUDA index layouts serve float16, bfloat16, float32, and float64 features. Zero mask weights exclude the
        corresponding features from index-based reductions. Indexed reductions
        and VJPs use FP64 for FP64 weights and at least FP32 for half inputs
        before casting to the output or gradient dtype.
        Reverse mode and full-graph compilation are supported. Forward-mode tangents on ``atom`` or
        ``atom_mask`` are unsupported. Dense FP64 assignment weights on CPU and
        CUDA support low-level forward AD and ``torch.func.jvp``. Construct the
        weight JVP inside the compiled function when using full-graph compilation.

        Bare mappings use live values on every call, including CUDA Graph replay.
        For fixed shared indices, build ``AtomTokenLayout.from_atom_to_token(..., sort=True)``
        once to reuse the ordering.
        Keep explicit layouts consistent with their tensors. Indices must be
        in range for their sample. Index contents are not validated here.
        Validate untrusted mappings with ``validate_atom_to_token``.
        Atom and token lengths may vary. An empty atom axis yields zero updates
        for the requested tokens. Dense sampled inputs support an empty sample axis.
        Index-based features, mappings, and masks may be strided. Empty feature
        axes are preserved for dense and nested inputs.

    Examples:
        >>> import torch
        >>> from oops import atom_to_token_mean
        >>> atoms = torch.tensor([[2.0], [4.0], [9.0]])
        >>> assignment = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        >>> atom_to_token_mean(atoms, assignment).tolist()
        [[3.0], [9.0]]
    """
    return _atom_to_token_reduce(
        atom,
        atom_to_token,
        num_tokens=num_tokens,
        token_reference=token_reference,
        atom_mask=atom_mask,
        normalize=True,
        denominator_offset=denominator_offset,
    )
