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

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from operator import index
from typing import NamedTuple

from .tensor_product.instructions import degree_dimension

type _IrrepLike = Irrep | str | tuple[int, int]
type _BlockLike = Irrep | str | tuple[int, _IrrepLike]


@dataclass(frozen=True, order=True, slots=True, init=False)
class Irrep:
    r"""Describe an irreducible representation of O(3).

    Args:
        degree: Nonnegative degree, an existing representation, a
            ``(degree, parity)`` pair, or a label such as ``"1o"``.
            The suffixes ``e``, ``o`` and ``y`` denote even, odd and
            spherical harmonic parity ``(-1)**degree``, respectively.
        parity: Inversion sign (+1 or -1), supplied with an integer degree.

    Examples:
        >>> from oops import Irrep
        >>> vector = Irrep("1o")
        >>> vector.l, vector.p, vector.dim
        (1, -1, 3)
        >>> list(vector * vector)
        [0e, 1e, 2e]
    """

    l: int
    p: int

    def __init__(self, degree: int | _IrrepLike, parity: int | None = None) -> None:
        if parity is None:
            if isinstance(degree, Irrep):
                parity, degree = degree.p, degree.l
            elif isinstance(degree, tuple):
                degree, parity = degree
            elif isinstance(degree, str):
                text = degree.strip()
                if not text[:-1].isdecimal() or text[-1] not in "eoy":
                    raise ValueError(f"invalid irrep label {degree!r}")
                degree = int(text[:-1])
                parity = {"e": 1, "o": -1, "y": (-1) ** degree}[text[-1]]
        if not isinstance(degree, int) or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if parity not in (-1, 1):
            raise ValueError("parity must be +1 or -1")
        object.__setattr__(self, "l", degree)
        object.__setattr__(self, "p", index(parity))

    @property
    def dim(self) -> int:
        return degree_dimension(self.l)

    def is_scalar(self) -> bool:
        return self.l == 0 and self.p == 1

    def __mul__(self, other: _IrrepLike) -> Iterator[Irrep]:
        right = Irrep(other)
        for degree in range(abs(self.l - right.l), self.l + right.l + 1):
            yield Irrep(degree, self.p * right.p)

    def __rmul__(self, multiplicity: int) -> Irreps:
        return Irreps([(multiplicity, self)])

    def __add__(self, other: Irrep | Irreps | str) -> Irreps:
        return Irreps(self) + other

    def __repr__(self) -> str:
        return f"{self.l}{'e' if self.p == 1 else 'o'}"


class Irreps(tuple["_Block", ...]):
    r"""Describe an ordered direct sum of O(3) representations.

    Args:
        irreps (Irrep | str | Iterable): A layout string, a single ``Irrep``, or an iterable of
            representations or ``(multiplicity, representation)`` pairs.
            The default is an empty layout.

    Notes:
        Each block unpacks as ``(mul, ir)`` and occupies ``mul * ir.dim``
        consecutive features. Repeated and zero-width blocks retain their
        positions until explicitly simplified.

    Examples:
        >>> from oops import Irreps
        >>> layout = Irreps("32x0e + 8x1o + 4x2e")
        >>> layout.dim, layout.num_irreps
        (76, 44)
        >>> layout.slices()
        [slice(0, 32, None), slice(32, 56, None), slice(56, 76, None)]
    """

    __slots__ = ()

    def __new__(cls, irreps: Irrep | str | Iterable[_BlockLike] = ()) -> Irreps:
        if isinstance(irreps, cls):
            return irreps
        if isinstance(irreps, Irrep):
            irreps = (irreps,)
        elif isinstance(irreps, str):
            irreps = irreps.split("+") if irreps.strip() else ()
        return super().__new__(cls, map(_block, irreps))

    @classmethod
    def spherical_harmonics(cls, lmax: int, p: int = -1) -> Irreps:
        r"""Return one copy of each degree through ``lmax`` for a vector of parity ``p``."""
        if lmax < 0 or p not in (-1, 1):
            raise ValueError("lmax must be nonnegative and p must be +1 or -1")
        return cls(Irrep(degree, p**degree) for degree in range(index(lmax) + 1))

    @property
    def dim(self) -> int:
        return sum(block.dim for block in self)

    @property
    def num_irreps(self) -> int:
        return sum(block.mul for block in self)

    @property
    def ls(self) -> list[int]:
        return [ir.l for mul, ir in self for _ in range(mul)]

    @property
    def lmax(self) -> int:
        return max(ir.l for mul, ir in self if mul)

    def slices(self) -> list[slice]:
        r"""Return the flat feature slice occupied by each block."""
        result = []
        start = 0
        for block in self:
            result.append(slice(start, start + block.dim))
            start += block.dim
        return result

    def simplify(self) -> Irreps:
        r"""Drop empty blocks and combine adjacent equal representations."""
        groups = groupby((block for block in self if block.mul), key=lambda block: block.ir)
        return Irreps((sum(block.mul for block in group), ir) for ir, group in groups)

    def sort(self) -> tuple[Irreps, tuple[int, ...], tuple[int, ...]]:
        r"""Return the layout sorted by degree and parity, then old-to-new and new-to-old block indices."""
        order = sorted(range(len(self)), key=lambda i: self[i].ir)
        inverse = [0] * len(order)
        for new, old in enumerate(order):
            inverse[old] = new
        return Irreps(self[i] for i in order), tuple(inverse), tuple(order)

    def __getitem__(self, key):
        item = super().__getitem__(key)
        return Irreps(item) if isinstance(key, slice) else item

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, (Irrep, str, tuple)):
            return False
        target = Irrep(item)
        return any(ir == target for _, ir in self)

    def __add__(self, other):
        return Irreps((*self, *Irreps(other)))

    def __mul__(self, count) -> Irreps:
        return Irreps(super().__mul__(count))

    __rmul__ = __mul__

    def __repr__(self) -> str:
        return "+".join(f"{mul}x{ir}" for mul, ir in self)


class _Block(NamedTuple):
    mul: int
    ir: Irrep

    @property
    def dim(self) -> int:
        return self.mul * self.ir.dim


def _block(item: _BlockLike) -> _Block:
    ir: _IrrepLike
    if isinstance(item, str):
        count, separator, ir = item.rpartition("x")
        mul = int(count) if separator else 1
    elif isinstance(item, Irrep):
        return _Block(1, item)
    else:
        mul, ir = item
        mul = index(mul)
    if mul < 0:
        raise ValueError("multiplicity must be nonnegative")
    return _Block(mul, Irrep(ir))
