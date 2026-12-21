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
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import (
    is_compiling,
    require_integer,
    require_same_device,
    require_shape,
    require_strided,
    unsupported,
)

from ._linear_flat_bottom import _FLOAT_DTYPES
from .layout import fast_broadcast_shapes
from .native import _chain_center_separation_native
from .triton import triton_chain_center_separation


def _validate_chain_center_separation(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    compute_gradient: bool,
) -> int:
    operands = (
        coordinates,
        atom_chain,
        atom_mask,
        chain_pair_index,
        lower_bound,
        slope,
    )
    if not all(isinstance(operand, Tensor) for operand in operands):
        raise TypeError("chain_center_separation operands must be tensors")
    if isinstance(num_chains, bool) or not isinstance(num_chains, (int, torch.SymInt)):
        raise TypeError("chain_center_separation num_chains must be an integer")
    if type(compute_gradient) is not bool:
        raise TypeError("chain_center_separation compute_gradient must be a bool")
    num_chains = require_integer(num_chains, "chain_center_separation num_chains")
    require_shape(num_chains >= 0, "chain_center_separation num_chains must be nonnegative")
    if any(isinstance(operand, NestedTensor) or operand.is_nested for operand in operands):
        raise unsupported("chain_center_separation", "requires dense strided tensor operands")
    require_strided("chain_center_separation", *operands)
    if coordinates.ndim < 2:
        raise ValueError("chain_center_separation coordinates must have at least two axes")
    require_shape(
        coordinates.shape[-1] == 3,
        "chain_center_separation coordinates must have final coordinate width three",
    )
    num_atoms = coordinates.shape[-2]
    if atom_chain.ndim != 1 or atom_mask.ndim != 1:
        raise ValueError("chain_center_separation atom_chain and atom_mask must be vectors")
    require_shape(
        atom_chain.shape[0] == num_atoms,
        "chain_center_separation requires one chain id per atom",
    )
    require_shape(
        atom_mask.shape[0] == num_atoms,
        "chain_center_separation requires one mask entry per atom",
    )
    if atom_chain.dtype not in (torch.int32, torch.int64):
        raise ValueError("chain_center_separation atom_chain must use int32 or int64")
    if atom_mask.dtype != torch.bool:
        raise ValueError("chain_center_separation atom_mask must be boolean")
    if chain_pair_index.ndim != 2:
        raise ValueError("chain_center_separation chain_pair_index must have shape (2, pairs)")
    require_shape(
        chain_pair_index.shape[0] == 2,
        "chain_center_separation chain_pair_index must have shape (2, pairs)",
    )
    if chain_pair_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("chain_center_separation chain_pair_index must use int32 or int64")
    for operand in (coordinates, lower_bound, slope):
        if operand.dtype not in _FLOAT_DTYPES:
            raise unsupported(
                "chain_center_separation",
                "requires float16/bfloat16/float32/float64 coordinates, lower_bound, and slope",
                dtype=operand.dtype,
            )
    if lower_bound.dtype != coordinates.dtype or slope.dtype != coordinates.dtype:
        raise ValueError("chain_center_separation coordinates, lower_bound, and slope must share one dtype")
    require_same_device(
        "chain_center_separation",
        coordinates,
        atom_chain,
        atom_mask,
        chain_pair_index,
        lower_bound,
        slope,
    )
    if coordinates.device.type not in ("cpu", "cuda"):
        raise unsupported("chain_center_separation", "requires CPU or CUDA tensors", device=coordinates.device)
    if not is_compiling():
        fast_broadcast_shapes(
            (*coordinates.shape[:-2], chain_pair_index.shape[1]),
            lower_bound.shape,
            slope.shape,
        )
    return num_chains


def chain_center_separation(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    *,
    compute_gradient: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Penalize chain-center distances below ``lower_bound``.

    Args:
        coordinates: Dense strided CPU or CUDA coordinates shaped
            ``(..., A, 3)`` in float16, bfloat16, float32, or float64. Every
            leading axis describes independent coordinates for the same
            prepared atom/chain correspondence.
        atom_chain: Same-device int32 or int64 chain id for every atom, shaped
            ``(A,)``. Chain ids of atoms retained by ``atom_mask`` must lie in
            ``[0, num_chains)``; ids of excluded atoms are ignored.
        atom_mask: Same-device boolean tensor shaped ``(A,)`` selecting atoms
            included in chain centers.
        num_chains: Nonnegative chain count.
        chain_pair_index: Same-device int32 or int64 tensor shaped ``(2, P)``
            selecting ordered chain pairs, with entries in ``[0, num_chains)``.
        lower_bound: Same-device, same-dtype lower bound broadcastable with
            the pair distances ``(..., P)``. Comparison is strict.
        slope: Same-device, same-dtype penalty slope broadcastable with
            ``lower_bound`` and the pair distances.
        compute_gradient: Whether to also return the analytic coordinate
            gradient.

    Returns:
        When ``compute_gradient`` is false, the energy tensor formed by summing
        strict lower flat-bottom penalties over the selected chain pairs, with
        shape given by broadcasting the leading coordinate axes with
        ``lower_bound`` and ``slope`` (``(...)`` when they match the leading
        coordinate axes). When ``compute_gradient`` is true, returns
        ``(energy, atom_gradient)`` where ``atom_gradient`` has the shape of
        ``coordinates``, is zero at excluded atoms, and divides each chain's
        center force by its retained atom count.

    Raises:
        TypeError: An operand is not a tensor, ``num_chains`` is not an
            integer, or ``compute_gradient`` is not a boolean.
        ValueError: Shapes, index or mask dtypes, bound dtypes, or devices
            disagree, or the operands cannot broadcast.
        OOpsUnsupportedError: An operand dtype, device, storage layout, or
            strict deterministic CUDA floating-point atomic accumulation is
            unsupported.

    Notes:
        Chain centers are arithmetic means of retained atoms with no mass
        weighting; chains with no retained atoms have zero center and use a
        clamped denominator of one. Excluded atoms, including excluded
        nonfinite coordinates, do not affect the centers, energy, or returned
        gradient. Distances are Euclidean norms between the selected chain
        centers, and the penalized upper bound is positive infinity, so only
        strict lower violations contribute. Coincident centers contribute zero
        distance direction and zero analytic gradient. Empty atom axes, empty
        pairs, strided operands, and leading axes including empty leading axes
        are supported. Reverse-mode (including higher-order) and forward-mode
        differentiation are supported, and the energy gradient matches the
        analytic gradient; autocast preserves coordinate and parameter dtypes.
        FakeTensor metadata and full-graph compilation are supported.

    Examples:
        >>> import torch
        >>> from oops import chain_center_separation
        >>> coordinates = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        >>> energy, gradient = chain_center_separation(
        ...     coordinates,
        ...     torch.tensor([0, 0, 1, 1]),
        ...     torch.ones(4, dtype=torch.bool),
        ...     2,
        ...     torch.tensor([[0], [1]]),
        ...     torch.tensor(5.0),
        ...     torch.tensor(2.0),
        ...     compute_gradient=True,
        ... )
        >>> energy.tolist()
        2.0
        >>> gradient[2].tolist()
        [-1.0, 0.0, 0.0]
    """
    num_chains = _validate_chain_center_separation(
        coordinates,
        atom_chain,
        atom_mask,
        num_chains,
        chain_pair_index,
        lower_bound,
        slope,
        compute_gradient,
    )
    if coordinates.is_cuda:
        return triton_chain_center_separation(
            coordinates,
            atom_chain,
            atom_mask,
            num_chains,
            chain_pair_index,
            lower_bound,
            slope,
            compute_gradient=compute_gradient,
        )
    return _chain_center_separation_native(
        coordinates,
        atom_chain,
        atom_mask,
        num_chains,
        chain_pair_index,
        lower_bound,
        slope,
        compute_gradient,
    )
