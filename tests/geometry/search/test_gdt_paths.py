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

from oops import gdt_paths

from ._reference import apply_view, gdt_reference, materialize_view


@pytest.mark.usefixtures("compiler_cache")
class TestGDTPaths:
    @pytest.mark.parametrize("seeds", (1, 4))
    @pytest.mark.parametrize("size", (13, 540))
    def test_rigid_fit(self, cuda_sm80_plus, seeds, size):
        generator = torch.Generator().manual_seed(42)
        predicted = torch.randn((2, size, 6), dtype=torch.float64, generator=generator).to(cuda_sm80_plus)[..., ::2]
        predicted[1] = 1.0
        reference = predicted[..., (1, 0, 2)] * predicted.new_tensor([-1, 1, 1]) + predicted.new_tensor([3, 8, -4])
        paired = torch.ones_like(predicted[..., 0], dtype=torch.bool)
        paired[0, 0] = False
        predicted[0, 0] = torch.nan
        reference[0, 0] = torch.inf

        with torch.autocast("cuda", dtype=torch.bfloat16):
            counts, sensitive = gdt_paths(
                predicted.requires_grad_(),
                reference.requires_grad_(),
                paired,
                seeds,
                width=7,
                iterations=100,
            )
        assert counts.shape == sensitive.shape == (2, 4, seeds)
        assert not counts.requires_grad and not sensitive.requires_grad
        torch.testing.assert_close(counts[0], torch.full_like(counts[0], size - 1))
        assert not sensitive[0].any() and sensitive[1].all()

    @pytest.mark.parametrize(("width", "iterations", "size"), ((3, 1, 6), (4, 8, 6), (7, 8, 129), (7, 12, 540)))
    def test_window_fits(self, cuda_sm80_plus, width, iterations, size):
        generator = torch.Generator().manual_seed(1016)
        predicted = torch.randn((size, 3), generator=generator, dtype=torch.float64)
        reference = predicted[:, (1, 0, 2)] * predicted.new_tensor([-1, 1, 1])
        reference[1] += reference.new_tensor([3.0, -1.1, 2.2])
        paired = torch.ones(size, dtype=torch.bool, device=cuda_sm80_plus)

        counts, sensitive = gdt_paths(
            predicted.to(cuda_sm80_plus), reference.to(cuda_sm80_plus), paired, 2, width=width, iterations=iterations
        )
        assert not sensitive.any()
        torch.testing.assert_close(counts.cpu(), gdt_reference(predicted, reference, width, iterations))

    @pytest.mark.parametrize("layout", ("contiguous", "strided", "negative"))
    def test_partial_pairing(self, cuda_sm80_plus, layout):
        generator = torch.Generator().manual_seed(2026)
        size = 520
        predicted = (torch.randn((2, 3, size, 3), generator=generator, dtype=torch.float64) * 3.0 + 25_000.0).to(
            cuda_sm80_plus
        )
        reference = predicted[..., (1, 0, 2)] * predicted.new_tensor([-1.0, 1.0, 1.0])
        reference[..., 20:60, :] += predicted.new_tensor([2.5, -1.5, 3.0])

        paired = torch.zeros((2, 3, size), dtype=torch.bool, device=cuda_sm80_plus)
        paired[0, 1, :5] = True
        paired[0, 2, torch.randperm(size - 1, generator=generator)[:190].to(cuda_sm80_plus) + 1] = True
        paired[1, 0, torch.randperm(size, generator=generator)[:310].to(cuda_sm80_plus)] = True
        paired[1, 1, :12] = True
        paired[1, 2, :12] = True
        predicted[~paired] = torch.nan
        reference[~paired] = -torch.inf
        predicted[1, 1, 3, 0] = 150_000.0
        predicted[1, 2, 4, 1] = torch.nan

        paired_view = paired if layout == "contiguous" else paired.transpose(0, 1)
        actual = gdt_paths(
            apply_view(predicted, layout), apply_view(reference, layout), paired_view, 2, width=7, iterations=10
        )
        expected = gdt_paths(
            materialize_view(predicted, layout),
            materialize_view(reference, layout),
            paired_view.contiguous(),
            2,
            width=7,
            iterations=10,
        )
        torch.testing.assert_close(actual, expected)
        ordered_counts, ordered_sensitive = gdt_paths(predicted, reference, paired, 2, width=7, iterations=10)
        assert not ordered_counts[0, :2].any() and not ordered_sensitive[0, :2].any()
        assert not ordered_counts[1, 1:].any() and ordered_sensitive[1, 1:].all()
        compact_mask = torch.ones(int(paired[0, 2].sum()), dtype=torch.bool, device=cuda_sm80_plus)
        compact = gdt_paths(
            predicted[0, 2, paired[0, 2]], reference[0, 2, paired[0, 2]], compact_mask, 2, iterations=10
        )
        torch.testing.assert_close((ordered_counts[0, 2], ordered_sensitive[0, 2]), compact)

    @pytest.mark.parametrize("size", (0, 2, 6))
    def test_small_traces(self, cuda_sm80_plus, size):
        predicted = torch.zeros((2, size, 3), dtype=torch.float64, device=cuda_sm80_plus)
        paired = torch.ones((2, size), dtype=torch.bool, device=cuda_sm80_plus)
        counts, sensitive = gdt_paths(predicted, predicted, paired, 4, width=7, iterations=8)
        assert counts.shape == sensitive.shape == (2, 4, 4)
        assert not counts.any() and not sensitive.any()

    def test_compile(self, cuda_sm80_plus):
        compiled = torch.compile(gdt_paths, fullgraph=True, dynamic=True)
        generator = torch.Generator().manual_seed(91)
        for batch, size in ((2, 11), (3, 530), (0, 8)):
            predicted = torch.randn((batch, size, 3), generator=generator, dtype=torch.float64).to(cuda_sm80_plus)
            reference = predicted + 0.1
            paired = (torch.arange(size, device=cuda_sm80_plus) % 5 != 0).expand(batch, size)
            actual = compiled(predicted, reference, paired, 2, width=4, iterations=8)
            expected = gdt_paths(predicted, reference, paired, 2, width=4, iterations=8)
            torch.testing.assert_close(actual, expected)

    def test_invalid_inputs(self, cuda_sm80_plus):
        points = torch.zeros((7, 3), dtype=torch.float64, device=cuda_sm80_plus)
        mask = torch.ones((7,), dtype=torch.bool, device=cuda_sm80_plus)
        with pytest.raises(ValueError, match="positive seed"):
            gdt_paths(points, points, mask, 0)
        with pytest.raises(ValueError, match="at least three"):
            gdt_paths(points, points, mask, width=2)
