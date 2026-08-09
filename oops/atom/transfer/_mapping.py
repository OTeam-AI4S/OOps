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

from collections.abc import Sequence

from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import expand_to_shape, is_tracing, require_shape


def _expand_index_prefix(index: Tensor, prefix: Sequence[int], operator: str) -> Tensor:
    message = f"{operator} index batch dimensions must match or broadcast"
    shape = (*prefix, index.shape[-1])
    if not is_tracing(index):
        for size, target in zip(index.shape[:-1], prefix, strict=True):
            require_shape((size == 1) | (size == target), message)
        return index.expand(shape)
    return expand_to_shape(index, shape, message)


def _active_atoms(mapping: Tensor, dim: int, live: int) -> Tensor:
    return mapping if statically_known_true(live == 1) else mapping.narrow(dim, 0, live * mapping.shape[dim])


def _restore_atom_axis(output: Tensor, dim: int, atoms: int) -> Tensor:
    if statically_known_true(output.shape[dim] == atoms):
        return output
    # The logical atom extent changes only when the output has zero volume.
    shape = list(output.shape)
    shape[dim] = atoms
    return output.reshape(shape)
