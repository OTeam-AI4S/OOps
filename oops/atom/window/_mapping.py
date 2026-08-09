# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from torch import Tensor

from oops.runtime import require_shape


def _shared_mapping_condition(mapping: Tensor) -> bool:
    if mapping.dim() == 1:
        return True
    if mapping.dim() < 1:
        return False
    shared = True
    for size, stride in zip(mapping.shape[:-1], mapping.stride()[:-1]):
        shared = shared & ((size == 1) | (stride == 0)) & (size > 0)
    return (mapping.shape[-1] == 0) | shared


def _runtime_shared_mapping(mapping: Tensor) -> Tensor:
    # Only real custom-op implementations call this; fake/export rules retain metadata.
    if mapping.shape[-1] == 0:
        return mapping.reshape(0)
    if mapping.dim() > 1 and _shared_mapping_condition(mapping):
        return mapping[(0,) * (mapping.dim() - 1)]
    return mapping


def _require_atom_extent_in_bounds(extent: int | float, atoms: int) -> None:
    require_shape((extent >= 0) & (extent <= atoms), "num_valid_atoms must be in [0, N_atom]")
