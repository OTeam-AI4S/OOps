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

import pytest

from oops import Irrep, Irreps


class TestIrrep:
    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [("1o", "1o", ["0e", "1e", "2e"]), ("2e", "1y", ["1o", "2o", "3o"]), ("0o", "3o", ["3e"])],
    )
    def test_couplings(self, left, right, expected):
        assert list(Irrep(left) * Irrep(right)) == [Irrep(label) for label in expected]


class TestIrreps:
    def test_feature_layout(self):
        layout = Irreps("2x0e + 1o + 3x2e")
        assert layout == Irreps([(2, (0, 1)), (1, Irrep(1, -1)), (3, "2e")])
        assert layout.dim == 20
        assert layout.slices() == [slice(0, 2), slice(2, 5), slice(5, 20)]
        assert layout[1:].num_irreps == 4
        assert "1o" in layout
        assert "1e" not in layout

    def test_block_order(self):
        layout = Irreps("2e + 0e + 2x1o + 3x0e")
        ordered, forward, inverse = layout.sort()
        assert ordered == Irreps("0e + 3x0e + 2x1o + 2e")
        assert tuple(ordered[i] for i in forward) == tuple(layout)
        assert tuple(layout[i] for i in inverse) == tuple(ordered)
        assert ordered.simplify() == Irreps("4x0e + 2x1o + 2e")

    def test_harmonic_blocks(self):
        layout = Irreps.spherical_harmonics(3)
        assert layout == Irreps("0e + 1o + 2e + 3o")
        assert layout.slices() == [slice(0, 1), slice(1, 4), slice(4, 9), slice(9, 16)]
