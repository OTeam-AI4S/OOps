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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import index

import torch

from oops.runtime import require_shape

_INSTRUCTION_FIELDS = (
    "degree_in",
    "degree_out",
    "basis_start",
    "basis_stop",
    "weight_start",
    "weight_stop",
    "input_channel_start",
    "input_channel_stop",
    "output_channel_start",
    "output_channel_stop",
)
type _EncodedInstruction = tuple[int, int, int, int | None, int, int | None, int, int | None, int, int | None]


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


@dataclass(frozen=True)
class _TensorProductPath:
    dim_in: int
    dim_out: int
    channels_in: int
    num_basis: int
    input_start: int
    basis_start: int
    weight_start: int
    output_start: int
    output_stop: int

    @property
    def weight_stop(self) -> int:
        return self.weight_start + self.channels_in * self.num_basis


def _resolve_slice(start: int, stop: int | None, size: int, name: str) -> tuple[int, int]:
    resolved_stop = size if stop is None else stop
    message = f"invalid {name} slice"
    require_shape(start >= 0, message)
    require_shape(resolved_stop >= start, message)
    require_shape(resolved_stop <= size, message)
    return start, resolved_stop


def _resolve_path(
    output_channels: int,
    features: Sequence[int],
    basis: Sequence[int],
    weights: Sequence[int],
    instruction: TensorProductInstruction,
    basis_offset: int,
) -> _TensorProductPath:
    dim_in = degree_dimension(instruction.degree_in)
    dim_out = degree_dimension(instruction.degree_out)
    require_shape(features[-1] >= dim_in, "features last dimension is too small for instruction")
    require_shape(basis[-3] >= dim_in, "basis input dimension is too small for instruction")
    require_shape(basis[-1] >= dim_out, "basis output dimension is too small for instruction")

    input_start, input_stop = _resolve_slice(
        instruction.input_channel_start,
        instruction.input_channel_stop,
        features[-2],
        "input channels",
    )
    basis_start, basis_stop = _resolve_slice(
        instruction.basis_start,
        instruction.basis_stop,
        basis[-2],
        "basis",
    )
    output_start, output_stop = _resolve_slice(
        instruction.output_channel_start,
        instruction.output_channel_stop,
        output_channels,
        "output channels",
    )
    # An empty slice may start beyond the last physical weight row.
    require_shape(
        output_stop <= torch.sym_max(output_start, weights[-2]),
        "instruction output channels must select existing weight rows",
    )

    channels_in = input_stop - input_start
    num_basis = basis_stop - basis_start
    weight_width = channels_in * num_basis
    weight_stop = (
        instruction.weight_start + weight_width if instruction.weight_stop is None else instruction.weight_stop
    )
    weight_start, weight_stop = _resolve_slice(instruction.weight_start, weight_stop, weights[-1], "weights")
    require_shape(weight_stop - weight_start == weight_width, "instruction weight slice must have length Cin * F")

    return _TensorProductPath(
        dim_in,
        dim_out,
        channels_in,
        num_basis,
        input_start,
        basis_start - basis_offset,
        weight_start,
        output_start,
        output_stop,
    )
