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
from danling.tensors import NestedTensor
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    require_integer,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_shape_match,
    unsupported,
)

from ..layout import (
    AtomTokenLayout,
    AtomTokenPlan,
    atom_token_plan,
)
from ._assignment_mean import _assignment_mean as _fp64_assignment_mean
from ._mapping import _pack_reduction_operand
from .assignment import (
    _assignment_dtype,
)
from .assignment import _assignment_mean as _native_assignment_mean
from .assignment import (
    _assignment_totals,
    _check_assignment_primals,
    _contract_assignment,
    _narrow_empty_assignment,
    _prepare_assignment_autocast,
)
from .nested import _atom_to_token_reduce_nested
from .triton import (
    supports_atom_to_token_reduce_batched,
    triton_atom_to_token_reduce,
    triton_atom_to_token_reduce_batched,
)


def _atom_to_token_reduce(
    atom: Tensor | NestedTensor,
    atom_to_token: Tensor | NestedTensor | AtomTokenLayout,
    *,
    num_tokens: int | None = None,
    token_reference: NestedTensor | None = None,
    atom_mask: Tensor | NestedTensor | None = None,
    normalize: bool,
    denominator_offset: float,
) -> Tensor | NestedTensor:
    operator = "atom_to_token_mean" if normalize else "atom_to_token_sum"
    if isinstance(atom, NestedTensor):
        if not isinstance(atom_to_token, NestedTensor):
            raise ValueError(f"{operator} nested atom requires a NestedTensor atom_to_token mapping")
        if token_reference is None:
            raise ValueError(f"{operator} nested atom requires token_reference=NestedTensor(...)")
        if atom_mask is not None and not isinstance(atom_mask, NestedTensor):
            raise ValueError(f"{operator} nested atom requires a NestedTensor atom_mask")
        if num_tokens is not None:
            raise ValueError(f"{operator} nested atom uses token_reference instead of num_tokens")
        return _atom_to_token_reduce_nested(
            atom,
            atom_to_token,
            token_reference,
            atom_mask,
            normalize,
            denominator_offset,
        )
    if isinstance(atom_to_token, NestedTensor) or isinstance(atom_mask, NestedTensor):
        raise ValueError(f"{operator} nested operands require a NestedTensor atom input")
    if token_reference is not None:
        raise ValueError(f"{operator} token_reference is only valid for NestedTensor atom input")

    if atom.dim() < 2:
        raise ValueError("atom must have shape (..., N_atom, C)")
    index = atom_to_token.atom_to_token if isinstance(atom_to_token, AtomTokenLayout) else atom_to_token
    assignment = not isinstance(atom_to_token, AtomTokenLayout) and index.dtype != torch.long
    if assignment:
        _check_assignment_primals(operator, atom, atom_mask)
    else:
        require_no_forward_mode(operator, atom, atom_mask)
    require_same_device(operator, atom, index, atom_mask)
    if isinstance(atom_to_token, AtomTokenLayout) or index.dtype == torch.long:
        if num_tokens is not None:
            num_tokens = require_integer(num_tokens, "num_tokens")
        require_shape_match(index.shape[-1:], atom.shape[-2:-1], "index atom_to_token atom dimension must match atom")
        if atom_mask is not None:
            require_shape_match(atom_mask.shape, atom.shape[:-1], "atom_mask must have shape (..., N_atom)")
        for name, operand in (("atom", atom), ("atom_to_token", index), ("atom_mask", atom_mask)):
            if operand is not None and operand.layout is not torch.strided:
                raise unsupported(
                    operator, f"requires a strided {name} for index-based reductions", layout=operand.layout
                )
    if isinstance(atom_to_token, AtomTokenLayout):
        atom = _pack_reduction_operand(atom)
        if num_tokens is not None:
            require_shape(
                num_tokens == atom_to_token.num_tokens,
                "num_tokens must match AtomTokenLayout.num_tokens",
            )
        num_tokens = atom_to_token.num_tokens
        if (atom_to_token.atoms_per_token is None and atom_to_token.sorted_layout is None) or statically_known_true(
            index.numel() == 0
        ):
            atom_to_token = index
    if isinstance(atom_to_token, AtomTokenLayout):
        layout = atom_to_token
        plan, mapping, permutation, inverse_permutation = _layout_route(layout)
        token_offsets = None if layout.sorted_layout is None else layout.sorted_layout.token_offsets
        output = triton_atom_to_token_reduce(
            atom,
            atom_mask,
            _pack_reduction_operand(mapping),
            permutation,
            inverse_permutation,
            plan,
            denominator_offset,
            normalize,
            token_offsets,
            layout.atom_to_token,
        )
        if output is None:
            raise unsupported(
                operator,
                "requires CUDA float16/bfloat16/float32 atoms and compatible index layout, "
                "atom weights, and work extents",
                atom_dtype=atom.dtype,
                device=atom.device,
                atom_mask_shape=None if atom_mask is None else tuple(atom_mask.shape),
                atom_mask_stride=None if atom_mask is None else atom_mask.stride(),
                atom_mask_device=None if atom_mask is None else atom_mask.device,
                atom_mask_requires_grad=None if atom_mask is None else atom_mask.requires_grad,
                num_tokens=layout.num_tokens,
                atoms_per_token=layout.atoms_per_token,
                max_atoms_per_token=(
                    None if layout.sorted_layout is None else layout.sorted_layout.max_atoms_per_token
                ),
                atoms=layout.atom_to_token.numel(),
            )
        return output
    if atom_to_token.dtype == torch.long:
        if num_tokens is None:
            raise unsupported(
                operator,
                "requires num_tokens for a bare long index",
                atom_to_token_shape=tuple(atom_to_token.shape),
                hint="pass num_tokens=..., or wrap regular metadata in AtomTokenLayout",
            )
        mapping = atom_to_token
        if mapping.dim() == 1:
            mapping_batch_repeat = math.prod(atom.shape[:-2])
        else:
            mapping_batch_repeat = _dense_mapping_batch_repeat(atom, mapping, operator)
            if _shares_one_index(mapping):
                mapping = mapping[(0,) * (mapping.dim() - 1)]
                mapping_batch_repeat = math.prod(atom.shape[:-2])
        if not supports_atom_to_token_reduce_batched(
            atom,
            mapping,
            atom_mask,
            num_tokens=num_tokens,
            mapping_batch_repeat=mapping_batch_repeat,
        ):
            raise unsupported(
                operator,
                "requires a CUDA float16/bfloat16/float32 atom and CUDA long "
                "mapping shared across batches or broadcastable to the atom batch dimensions, "
                "optionally omitting the final sample axis",
                atom_shape=tuple(atom.shape),
                atom_dtype=atom.dtype,
                atom_device=atom.device,
                atom_to_token_shape=tuple(atom_to_token.shape),
                atom_to_token_stride=atom_to_token.stride(),
                atom_mask_shape=None if atom_mask is None else tuple(atom_mask.shape),
                atom_mask_stride=None if atom_mask is None else atom_mask.stride(),
                num_tokens=int(num_tokens),
                mapping_batch_repeat=mapping_batch_repeat,
            )
        return triton_atom_to_token_reduce_batched(
            atom,
            atom_mask,
            mapping,
            num_tokens=num_tokens,
            mapping_batch_repeat=mapping_batch_repeat,
            denominator_offset=float(denominator_offset),
            normalize=normalize,
        )
    if atom_to_token.dim() < 2:
        raise ValueError("dense atom_to_token must have shape (..., N_atom, N_token)")
    require_shape(atom_to_token.shape[-2] == atom.shape[-2], "dense atom_to_token atom dimension must match atom")
    if atom_mask is not None and atom_mask.dtype.is_complex:
        raise ValueError("dense atom_mask must be non-complex")
    if atom_mask is not None and atom_mask.dim() > 0:
        mask_atoms = atom_mask.shape[-1]
        valid_atom_axis = torch.sym_min(abs(mask_atoms - atom.shape[-2]), abs(mask_atoms - 1)) == 0
        require_shape(valid_atom_axis, "atom_mask atom dimension must match or broadcast to atom")
    return _dense_assignment_reduce(atom, atom_to_token, atom_mask, normalize, denominator_offset)


def _uses_fp64_mean(atom: Tensor, denominator_offset: float) -> bool:
    return (
        atom.dtype == torch.float64
        and atom.device.type in ("cpu", "cuda")
        and isinstance(denominator_offset, (int, float))
    )


def _dense_assignment_reduce(
    atom: Tensor,
    atom_to_token: Tensor,
    atom_mask: Tensor | None,
    normalize: bool,
    denominator_offset: float,
) -> Tensor:
    atom, atom_to_token, atom_mask = _narrow_empty_assignment(atom, atom_to_token, atom_mask)
    prepared_atom, prepared_weights, atom_mask = _prepare_assignment_autocast(
        atom.device.type, atom, atom_to_token, atom_mask
    )
    assert prepared_atom is not None and prepared_weights is not None
    atom, atom_to_token = prepared_atom, prepared_weights
    with torch.autocast(atom.device.type, enabled=False):
        output_dtype = atom.dtype
        dtype = _assignment_dtype(atom, atom_to_token, atom_mask, normalize=normalize)
        if normalize and dtype in HALF_DTYPES:
            dtype = torch.float32
        if normalize and not (atom.is_floating_point() or atom.is_complex()):
            output_dtype = torch.get_default_dtype()
            dtype = torch.promote_types(dtype, torch.float32)
        atom = atom.to(dtype)
        weights = atom_to_token.to(dtype)
        mask = None if atom_mask is None else atom_mask.to(dtype)
        if normalize and atom.is_floating_point():
            if _uses_fp64_mean(atom, denominator_offset):
                return _fp64_assignment_mean(atom, weights, mask, denominator_offset).to(output_dtype)
            channels = atom.shape[-1]
            tokens = weights.shape[-1]
            may_have_empty_channels = not statically_known_true(channels > 0)
            if may_have_empty_channels:
                # An empty feature axis does not need the augmented count column.
                weights = weights.narrow(-1, 0, tokens * torch.sym_min(channels, 1))
            _, totals = _assignment_totals(atom, weights, mask, transpose_left=True)
            output = _native_assignment_mean(totals, denominator_offset).to(output_dtype)
            return output.reshape(*output.shape[:-2], tokens, channels) if may_have_empty_channels else output
        if mask is not None:
            weights = weights * mask.unsqueeze(-1)
        if not normalize:
            return _contract_assignment(weights, atom, transpose_left=True).to(output_dtype)
        numerator = _contract_assignment(weights.transpose(-1, -2), atom)
        count = weights.sum(dim=-2)
        denominator = torch.where(
            count > 0,
            count + denominator_offset,
            torch.ones_like(count),
        ).unsqueeze(-1)
        return numerator / denominator


def _layout_route(
    layout: AtomTokenLayout,
) -> tuple[AtomTokenPlan | None, Tensor, Tensor | None, Tensor | None]:
    plain = (None, layout.atom_to_token, None, None)
    atoms_per_token = layout.atoms_per_token
    if atoms_per_token is not None:
        return atom_token_plan("regular", layout.num_tokens, atoms_per_token), layout.atom_to_token, None, None
    sorted_layout = layout.sorted_layout
    if sorted_layout is None:
        return plain
    return (
        atom_token_plan("sorted", layout.num_tokens, sorted_layout.max_atoms_per_token),
        sorted_layout.sorted_atom_to_token,
        sorted_layout.permutation,
        sorted_layout.inverse_permutation,
    )


def _shares_one_index(atom_to_token: Tensor) -> bool:
    if statically_known_true(atom_to_token.shape[-1] == 0):
        return False
    return all(
        statically_known_true((size == 1) | ((size > 0) & (stride == 0)))
        for size, stride in zip(atom_to_token.shape[:-1], atom_to_token.stride()[:-1], strict=True)
    )


def _dense_mapping_batch_repeat(atom: Tensor, atom_to_token: Tensor, operator: str) -> int:
    atom_batch = atom.shape[:-2]
    mapping_batch = atom_to_token.shape[:-1]
    if len(mapping_batch) == len(atom_batch):
        prefix, repeat = atom_batch, 1
    elif atom.dim() >= 4 and len(mapping_batch) == len(atom_batch) - 1:
        prefix, repeat = atom_batch[:-1], atom.shape[-3]
    else:
        raise ValueError(
            "index atom_to_token must have shape (N_atom,), match all atom batch dimensions, "
            "or omit only the final leading sample axis"
        )
    for size, target in zip(mapping_batch, prefix, strict=True):
        require_shape((size == 1) | (size == target), f"{operator} index batch dimensions must match or broadcast")
    return repeat
