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

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import isfinite, prod, sqrt
from operator import index
from typing import TYPE_CHECKING, NamedTuple, Self

from ..irreps import Irrep, Irreps
from .layout import _connection, _irrep_factor

if TYPE_CHECKING:
    from torch import Tensor

type _Instruction = tuple[int, int, int, str, bool] | tuple[int, int, int, str, bool, float]


@dataclass(frozen=True, slots=True, init=False)
class TensorProductPlan:
    r"""Plan O(3) couplings between two ordered sums of irreducible representations.

    Args:
        irreps_in1: Layout of the left input.
        irreps_in2: Layout of the right input.
        irreps_out: Layout of the output.
        instructions: Paths ``(i_in1, i_in2, i_out, connection_mode, has_weight[, path_weight])``.
            Indices select blocks. The optional nonnegative weight multiplies
            the path variance before taking its square root.
        irrep_normalization: Representation scaling, one of ``"component"``,
            ``"norm"``, or ``"none"``.
        path_normalization: Divide each output's variance among contributing
            channel products (``"element"``), among paths (``"path"``), or apply
            no path scaling (``"none"``).
        in1_var: Variance of each left input block, defaulting to one.
        in2_var: Variance of each right input block, defaulting to one.
        out_var: Target variance of each output block, defaulting to one.

    Attributes:
        instructions: Ordered paths with resolved ``path_shape``, ``weight_slice``
            and ``path_weight``. For each path, multiply the result of
            ``tensor_product(..., normalization="none")`` by ``path_weight``
            and add it to block ``i_out``. Unweighted paths have no weight slice.
        weight_numel: Number of entries in the flat weight vector per example.

    Raises:
        ValueError: A path violates the degree, parity, channel, or weighting
            rules, or normalization settings are invalid.
        TypeError: A block index is not an integer or a weight flag is not boolean.

    Examples:
        >>> from oops import TensorProductPlan
        >>> plan = TensorProductPlan.fully_connected("2x1o", "1o", "3x0e + 1o")
        >>> plan.weight_numel
        6
        >>> plan.instructions[0].path_shape
        (2, 1, 3)
    """

    irreps_in1: Irreps
    irreps_in2: Irreps
    irreps_out: Irreps
    instructions: tuple[_Path, ...]
    weight_numel: int
    _execution_cache: object = field(default=None, repr=False, compare=False, hash=False)

    def __init__(
        self,
        irreps_in1: Irreps | str,
        irreps_in2: Irreps | str,
        irreps_out: Irreps | str,
        instructions: Iterable[_Instruction],
        *,
        irrep_normalization: str = "component",
        path_normalization: str = "element",
        in1_var: Sequence[float] | None = None,
        in2_var: Sequence[float] | None = None,
        out_var: Sequence[float] | None = None,
    ) -> None:
        left, right, out = Irreps(irreps_in1), Irreps(irreps_in2), Irreps(irreps_out)
        var1 = _variances(in1_var, len(left))
        var2 = _variances(in2_var, len(right))
        target = _variances(out_var, len(out))
        if irrep_normalization not in ("component", "norm", "none"):
            raise ValueError("irrep_normalization must be 'component', 'norm', or 'none'")
        if path_normalization not in ("element", "path", "none"):
            raise ValueError("path_normalization must be 'element', 'path', or 'none'")

        totals = [0.0] * len(out)
        paths = []
        offset = 0
        for item in instructions:
            if len(item) not in (5, 6):
                raise ValueError("each tensor product instruction requires five or six entries")
            i, j, k = (index(value) for value in item[:3])
            mode, weighted = item[3:5]
            if not isinstance(weighted, bool):
                raise TypeError("has_weight must be boolean")
            if not (0 <= i < len(left) and 0 <= j < len(right) and 0 <= k < len(out)):
                raise ValueError("tensor product block index out of range")
            u, a = left[i]
            v, b = right[j]
            w, c = out[k]
            if not _couples(a, b, c):
                raise ValueError(f"forbidden tensor product path {a} x {b} -> {c}")
            shape, channels, count = _connection(mode, u, v, w if weighted else None)
            if channels != w:
                raise ValueError(f"{mode} produces {channels} channels, expected {w}")
            scale = float(item[5]) if len(item) == 6 else 1.0
            if scale < 0 or not isfinite(scale):
                raise ValueError("path weights must be finite and nonnegative")
            factor = _irrep_factor(irrep_normalization, a.dim, b.dim, c.dim)
            stop = offset + prod(shape) if weighted else offset
            path = _Path(
                i, j, k, mode, weighted, scale * target[k] * factor, shape, slice(offset, stop) if weighted else None
            )
            offset = stop
            contribution = var1[i] * var2[j] * count
            totals[k] += contribution if path_normalization == "element" else 1
            paths.append((path, contribution))

        resolved = []
        for path, contribution in paths:
            divisor = totals[path.i_out]
            if path_normalization == "path":
                divisor *= contribution
            elif path_normalization == "none":
                divisor = 1
            resolved.append(path._replace(path_weight=sqrt(path.path_weight / (divisor or 1))))

        object.__setattr__(self, "irreps_in1", left)
        object.__setattr__(self, "irreps_in2", right)
        object.__setattr__(self, "irreps_out", out)
        object.__setattr__(self, "instructions", tuple(resolved))
        object.__setattr__(self, "weight_numel", offset)
        object.__setattr__(self, "_execution_cache", None)

    def apply(self, left: Tensor, right: Tensor, weights: Tensor | None = None) -> Tensor:
        r"""Execute all planned coupling paths between packed representation features.

        Args:
            left: First input tensor shaped ``(..., irreps_in1.dim)``.
            right: Second input tensor shaped ``(..., irreps_in2.dim)``.
            weights: Optional flat path weights shaped ``(weight_numel,)`` for
                shared weights or ``(..., weight_numel)`` for broadcastable
                per-example weights. Required when ``weight_numel > 0``.

        Returns:
            Coupled output tensor shaped ``(..., irreps_out.dim)`` over the
            broadcast leading dimensions of the supplied operands.

        Examples:
            >>> import torch
            >>> from oops import TensorProductPlan
            >>> plan = TensorProductPlan.full("1o", "1o", filter_ir_out=["0e"])
            >>> plan.apply(torch.ones(2, 3), torch.ones(2, 3)).shape
            torch.Size([2, 1])
        """
        from .plan_execution import _execute_tensor_product_plan

        return _execute_tensor_product_plan(self, left, right, weights)

    def __call__(self, left: Tensor, right: Tensor, weights: Tensor | None = None) -> Tensor:
        r"""Execute all planned coupling paths between packed representation features.

        Examples:
            >>> import torch
            >>> from oops import TensorProductPlan
            >>> plan = TensorProductPlan.fully_connected("2x1o", "1o", "0e")
            >>> left = torch.ones(4, plan.irreps_in1.dim)
            >>> right = torch.ones(4, plan.irreps_in2.dim)
            >>> weights = torch.ones(plan.weight_numel)
            >>> plan(left, right, weights).shape
            torch.Size([4, 1])
        """
        return self.apply(left, right, weights)

    @classmethod
    def fully_connected(
        cls, irreps_in1: Irreps | str, irreps_in2: Irreps | str, irreps_out: Irreps | str, **normalization
    ) -> Self:
        r"""Enumerate every allowed weighted ``uvw`` path in input and output block order."""
        left, right, out = Irreps(irreps_in1), Irreps(irreps_in2), Irreps(irreps_out)
        paths = (
            (i, j, k, "uvw", True)
            for i, (_, a) in enumerate(left)
            for j, (_, b) in enumerate(right)
            for k, (_, c) in enumerate(out)
            if _couples(a, b, c)
        )
        return cls(left, right, out, paths, **normalization)

    @classmethod
    def full(
        cls,
        irreps_in1: Irreps | str,
        irreps_in2: Irreps | str,
        *,
        filter_ir_out: Iterable[Irrep | str] | Irreps | None = None,
        **normalization,
    ) -> Self:
        r"""Form all unweighted ``uvuv`` products of simplified inputs, sorted by output irrep."""
        left = Irreps(irreps_in1).simplify()
        right = Irreps(irreps_in2).simplify()
        out, paths = _output_paths(left, right, filter_ir_out, depthwise=False)
        return cls(left, right, out, paths, **normalization)

    @classmethod
    def depthwise(
        cls,
        irreps_in1: Irreps | str,
        irreps_in2: Irreps | str,
        *,
        filter_ir_out: Iterable[Irrep | str] | Irreps | None = None,
        **normalization,
    ) -> Self:
        r"""Form weighted ``uvu`` paths retaining each left block's channels, sorted by output irrep."""
        left, right = Irreps(irreps_in1), Irreps(irreps_in2)
        out, paths = _output_paths(left, right, filter_ir_out, depthwise=True)
        return cls(left, right, out, paths, **normalization)


class _Path(NamedTuple):
    i_in1: int
    i_in2: int
    i_out: int
    connection_mode: str
    has_weight: bool
    path_weight: float
    path_shape: tuple[int, ...]
    weight_slice: slice | None


def _couples(left: Irrep, right: Irrep, out: Irrep) -> bool:
    return left.p * right.p == out.p and abs(left.l - right.l) <= out.l <= left.l + right.l


def _variances(values: Sequence[float] | None, size: int) -> tuple[float, ...]:
    if values is None:
        return (1.0,) * size
    result = tuple(float(value) for value in values)
    if len(result) != size or any(not isfinite(v) or v < 0 for v in result):
        raise ValueError("expected one finite, nonnegative variance per irrep block")
    return result


def _output_paths(
    left: Irreps, right: Irreps, allowed: Iterable[Irrep | str] | Irreps | None, *, depthwise: bool
) -> tuple[Irreps, list[_Instruction]]:
    selected = None if allowed is None else {block.ir for block in Irreps(allowed)}
    blocks = []
    sources = []
    for i, (u, a) in enumerate(left):
        for j, (v, b) in enumerate(right):
            for c in a * b:
                if selected is None or c in selected:
                    blocks.append((u if depthwise else u * v, c))
                    sources.append((i, j))
    out, order, _ = Irreps(blocks).sort()
    mode = "uvu" if depthwise else "uvuv"
    return out, [(i, j, order[k], mode, depthwise) for k, (i, j) in enumerate(sources)]
