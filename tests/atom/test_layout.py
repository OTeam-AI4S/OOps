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
import torch

from oops import AtomTokenLayout, validate_atom_to_token


class TestAtomTokenLayout:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_sorted_layout(self, device):
        arbitrary = torch.tensor([3, 0, 2, 0, 1, 3, 3, 2], device=device)
        layout = AtomTokenLayout.from_atom_to_token(arbitrary, num_tokens=4, sort=True)
        sorted_layout = layout.sorted_layout
        assert layout.atoms_per_token is None
        assert sorted_layout is not None and sorted_layout.permutation is not None
        assert sorted_layout.inverse_permutation is not None
        assert torch.equal(arbitrary.index_select(0, sorted_layout.permutation), sorted_layout.sorted_atom_to_token)
        assert sorted_layout.max_atoms_per_token == 3
        assert sorted_layout.token_offsets.tolist() == [0, 2, 3, 5, 8]

        values = torch.randn(2, 8, 3, device=device)
        gathered = values.index_select(-2, sorted_layout.permutation)
        assert torch.equal(gathered.index_select(-2, sorted_layout.inverse_permutation), values)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_zero_tokens(self, device):
        mapping = torch.tensor([0], device=device)
        for sort in (False, True):
            empty = AtomTokenLayout.from_atom_to_token(mapping[:0], num_tokens=0, sort=sort)
            validate_atom_to_token(empty)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_validation(self, device):
        atom_to_token = torch.arange(8, device=device) // 2
        validate_atom_to_token(atom_to_token, num_tokens=4)
        validate_atom_to_token(AtomTokenLayout(atom_to_token, 4, 2))
        validate_atom_to_token(atom_to_token.expand(3, -1), num_tokens=4)
        validate_atom_to_token(torch.zeros(0, dtype=torch.long, device=device), num_tokens=0)
        with pytest.raises(ValueError, match=r"lie in \[0, 4\), got \[7\] = 4"):
            validate_atom_to_token(torch.tensor([0, 0, 1, 1, 2, 2, 3, 4], device=device), num_tokens=4)
