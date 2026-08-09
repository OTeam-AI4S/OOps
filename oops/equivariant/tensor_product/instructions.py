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

from collections.abc import Mapping
from dataclasses import dataclass, field
from operator import index


@dataclass(frozen=True)
class TensorProductInstruction:
    r"""Describe one weighted tensor-product path through packed tensors.

    Args:
        degree_in: Non-negative input representation degree.
        degree_out: Non-negative output representation degree.
        basis_start: Inclusive starting basis index.
        basis_stop: Exclusive ending basis index; ``None`` selects the remaining
            basis entries.
        weight_start: Inclusive starting radial-weight index.
        weight_stop: Exclusive ending weight index; ``None`` lets the consuming
            tensor product infer ``Cin * F`` entries from the selected blocks.
        input_channel_start: Inclusive starting input channel.
        input_channel_stop: Exclusive ending input channel; ``None`` selects all
            remaining input channels.
        output_channel_start: Inclusive starting output channel.
        output_channel_stop: Exclusive ending output channel; ``None`` selects all
            remaining output channels.
        metadata: Optional caller annotation, excluded from equality and hashing.

    Raises:
        TypeError: Required degree arguments are missing or an unknown constructor
            keyword is supplied.

    Notes:
        Instances are immutable path descriptors whose slice properties expose the
        specified bounds as Python slices.

        Construction does not validate degrees or tensor-dependent slice bounds.
        They are checked by ``equivariant_tensor_product`` when the descriptor is
        used. A path contracts selected features ``(..., Cin, 2*degree_in + 1)``,
        basis ``(..., 2*degree_in + 1, F, 2*degree_out + 1)``, and flattened radial
        weights ``(..., Cout, Cin*F)``. A ``None`` weight stop remains ``None`` in
        ``weight_slice`` until the consuming operator resolves its width.

    Examples:
        >>> from oops import TensorProductInstruction
        >>> instruction = TensorProductInstruction(1, 0, basis_start=2, basis_stop=4)
        >>> instruction.basis_slice
        slice(2, 4, None)
        >>> instruction.degree_in, instruction.degree_out
        (1, 0)
    """

    degree_in: int
    degree_out: int
    basis_start: int = 0
    basis_stop: int | None = None
    weight_start: int = 0
    weight_stop: int | None = None
    input_channel_start: int = 0
    input_channel_stop: int | None = None
    output_channel_start: int = 0
    output_channel_stop: int | None = None
    metadata: Mapping[str, object] | None = field(default=None, compare=False, hash=False)

    @property
    def basis_slice(self) -> slice:
        return slice(self.basis_start, self.basis_stop)

    @property
    def weight_slice(self) -> slice:
        return slice(self.weight_start, self.weight_stop)

    @property
    def input_channel_slice(self) -> slice:
        return slice(self.input_channel_start, self.input_channel_stop)

    @property
    def output_channel_slice(self) -> slice:
        return slice(self.output_channel_start, self.output_channel_stop)


def degree_dimension(degree: int) -> int:
    r"""Return the real representation width for a non-negative degree.

    Args:
        degree: Non-negative integer representation degree.

    Returns:
        The representation width ``2 * degree + 1``.

    Raises:
        ValueError: The degree is negative.
        TypeError: The degree is not an integer.

    Examples:
        >>> from oops import degree_dimension
        >>> [degree_dimension(degree) for degree in range(3)]
        [1, 3, 5]
    """

    degree = index(degree)
    if degree < 0:
        raise ValueError(f"representation degree must be non-negative, got {degree}")
    return 2 * degree + 1
