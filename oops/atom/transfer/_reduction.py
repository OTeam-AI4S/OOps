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
    require_strided,
    unsupported,
)

from ..layout import AtomTokenLayout
from . import native
from ._assignment_mean import _assignment_mean
from .assignment import (
    _assignment_dtype,
    _check_assignment_primals,
    _narrow_empty_assignment,
    _prepare_assignment_autocast,
)
from .nested import _atom_to_token_reduce_nested
from .triton import (
    INDEXED_FLOAT_DTYPES,
    triton_assignment_contract,
    triton_atom_to_token_reduce_dense,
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

    if not assignment:
        if num_tokens is not None:
            num_tokens = require_integer(num_tokens, "num_tokens")
        require_shape_match(index.shape[-1:], atom.shape[-2:-1], "index atom_to_token atom dimension must match atom")
        if atom_mask is not None:
            require_shape_match(atom_mask.shape, atom.shape[:-1], "atom_mask must have shape (..., N_atom)")
            if atom_mask.dtype.is_complex:
                raise unsupported(operator, "does not support complex atom_mask", dtype=atom_mask.dtype)
        for name, operand in (("atom", atom), ("atom_to_token", index), ("atom_mask", atom_mask)):
            if operand is not None and operand.layout is not torch.strided:
                raise unsupported(
                    operator, f"requires a strided {name} for index-based reductions", layout=operand.layout
                )

        if isinstance(atom_to_token, AtomTokenLayout):
            if num_tokens is not None:
                require_shape(
                    num_tokens == atom_to_token.num_tokens,
                    "num_tokens must match AtomTokenLayout.num_tokens",
                )
            resolved_tokens = atom_to_token.num_tokens
            regular_width = atom_to_token.atoms_per_token or 0
            sorted_layout = atom_to_token.sorted_layout
            sorted_offsets = None if sorted_layout is None else sorted_layout.token_offsets
            permutation = None if sorted_layout is None else sorted_layout.permutation
            mapping = index
            mapping_batch_repeat = math.prod(atom.shape[:-2])
        else:
            if num_tokens is None:
                raise unsupported(
                    operator,
                    "requires num_tokens for a bare long index",
                    atom_to_token_shape=tuple(atom_to_token.shape),
                    hint="pass num_tokens=..., or wrap regular metadata in AtomTokenLayout",
                )
            resolved_tokens = num_tokens
            regular_width = 0
            sorted_offsets = None
            permutation = None
            mapping = atom_to_token
            if mapping.dim() == 1:
                mapping_batch_repeat = math.prod(atom.shape[:-2])
            else:
                mapping_batch_repeat = _dense_mapping_batch_repeat(atom, mapping, operator)
                if _shares_one_index(mapping):
                    mapping = mapping[(0,) * (mapping.dim() - 1)]
                    mapping_batch_repeat = math.prod(atom.shape[:-2])

        if not atom.is_cuda or atom.dtype not in INDEXED_FLOAT_DTYPES:
            raise unsupported(
                operator,
                "requires CUDA float16/bfloat16/float32/float64 atoms for index-based reductions",
                atom_dtype=atom.dtype,
                device=atom.device,
            )
        return triton_atom_to_token_reduce_dense(
            atom,
            atom_mask,
            mapping,
            sorted_offsets,
            permutation,
            resolved_tokens,
            regular_width,
            mapping_batch_repeat,
            float(denominator_offset),
            normalize,
        )

    assert isinstance(atom_to_token, Tensor)
    if atom_to_token.dim() < 2:
        raise ValueError("dense atom_to_token must have shape (..., N_atom, N_token)")
    require_shape(atom_to_token.shape[-2] == atom.shape[-2], "dense atom_to_token atom dimension must match atom")
    if atom_mask is not None and atom_mask.dtype.is_complex:
        raise ValueError("dense atom_mask must be non-complex")
    if atom_mask is not None and atom_mask.dim() > 0:
        mask_atoms = atom_mask.shape[-1]
        valid_atom_axis = torch.sym_min(abs(mask_atoms - atom.shape[-2]), abs(mask_atoms - 1)) == 0
        require_shape(valid_atom_axis, "atom_mask atom dimension must match or broadcast to atom")

    if not atom.is_cuda:
        if atom.device.type != "cpu":
            raise unsupported(operator, "requires CPU or CUDA tensors", device=atom.device)
        return native._cpu_assignment_reduce(atom, atom_to_token, atom_mask, normalize, denominator_offset)

    require_strided(operator, atom, atom_to_token, atom_mask)
    if (
        atom.dtype.is_complex
        or atom_to_token.dtype.is_complex
        or (
            not normalize
            and not atom.is_floating_point()
            and not atom_to_token.is_floating_point()
            and (atom_mask is None or not atom_mask.is_floating_point())
        )
    ):
        return native._cpu_assignment_reduce(atom, atom_to_token, atom_mask, normalize, denominator_offset)

    atom, atom_to_token, atom_mask = _narrow_empty_assignment(atom, atom_to_token, atom_mask)
    prepared_atom, prepared_weights, atom_mask = _prepare_assignment_autocast("cuda", atom, atom_to_token, atom_mask)
    assert prepared_atom is not None and prepared_weights is not None
    atom, atom_to_token = prepared_atom, prepared_weights
    with torch.autocast("cuda", enabled=False):
        output_dtype = atom.dtype
        work_dtype = _assignment_dtype(atom, atom_to_token, atom_mask, normalize=normalize)
        if normalize and work_dtype in HALF_DTYPES:
            work_dtype = torch.float32
        if not atom.is_floating_point():
            if normalize:
                output_dtype = torch.get_default_dtype()
            if not work_dtype.is_floating_point:
                work_dtype = torch.float32
        if not normalize:
            return triton_assignment_contract(
                atom_to_token,
                atom,
                transpose_left=True,
                scale=atom_mask,
                scale_mode=0 if atom_mask is None else 2,
                work_dtype=work_dtype,
                out_dtype=output_dtype,
            )
        return _assignment_mean(
            atom,
            atom_to_token,
            atom_mask,
            float(denominator_offset),
            work_dtype=work_dtype,
            out_dtype=output_dtype,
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
