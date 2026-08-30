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
from danling.tensors import NestedTensor

from oops import pair_mask_from_msa_mask


def _reference(mask):
    token = mask.bool().any(dim=-2)
    return token[..., :, None] & token[..., None, :]


class TestPairMaskFromMSAMask:
    @pytest.mark.parametrize(
        "dtype",
        [torch.bool, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64],
    )
    @pytest.mark.parametrize("kind", ["dense", "dense-cuda", "nested", "batch-last", "permuted", "empty"])
    def test_forward(self, cuda, kind, dtype):
        if kind in ("dense", "dense-cuda"):
            dev = cuda if kind == "dense-cuda" else "cpu"
            mask = torch.tensor([[[0, 1, 0], [0, 0, -2]]], dtype=dtype, device=dev)
            if dtype.is_complex:
                mask = mask * 1j
            actual = pair_mask_from_msa_mask(mask)
            assert actual.dtype is torch.bool and actual.device == mask.device
            torch.testing.assert_close(actual, _reference(mask), atol=0, rtol=0)
            return

        parts = (
            (torch.empty(0, 3), torch.empty(0, 0))
            if kind == "empty"
            else (torch.tensor([[1, 0], [0, -2]]), torch.tensor([[0, 3, 0]]))
        )
        parts = tuple((part.to(device=cuda, dtype=dtype) * (1j if dtype.is_complex else 1)) for part in parts)
        if kind == "permuted":
            mask = NestedTensor([part.T for part in parts], ragged_dims=(0, 1)).transpose(1, 2)
        else:
            mask = NestedTensor(parts, ragged_dims=(0, 1), batch_first=kind != "batch-last")
        expected_parts = tuple(_reference(part) for part in parts)
        actual = pair_mask_from_msa_mask(mask)
        assert isinstance(actual, NestedTensor)
        assert actual.dtype is torch.bool and actual.batch_first == mask.batch_first
        torch.testing.assert_close(actual.values(), torch.cat([p.flatten() for p in expected_parts]), atol=0, rtol=0)
        assert actual.element_sizes().tolist() == [list(part.shape) for part in expected_parts]

    @pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.bfloat16, torch.float32])
    def test_compile(self, cuda, dtype):
        compiled = torch.compile(pair_mask_from_msa_mask, fullgraph=True, dynamic=True)
        for shapes in (((2, 2), (1, 3)), ((0, 3), (2, 2))):
            parts = tuple((torch.arange(m * n, device=cuda).reshape(m, n) % 2).to(dtype) for m, n in shapes)
            actual = compiled(NestedTensor(parts, ragged_dims=(0, 1)))
            torch.testing.assert_close(actual.values(), torch.cat([_reference(p).flatten() for p in parts]))
