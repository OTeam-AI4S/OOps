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

from oops import tm_fit_weights

from ._reference import apply_view, fit_distances, materialize_view, tm_search_reference


@pytest.mark.usefixtures("compiler_cache")
class TestTMFitWeights:
    @pytest.mark.parametrize("size", (13, 540, 2049))
    def test_rigid_fit(self, cuda_sm80_plus, size):
        generator = torch.Generator().manual_seed(42)
        predicted = torch.randn((2, size, 6), dtype=torch.float64, generator=generator).to(cuda_sm80_plus)[..., ::2]
        predicted[1] = 1.0
        reference = predicted[..., (1, 0, 2)] * predicted.new_tensor([-1, 1, 1]) + predicted.new_tensor([3, 8, -4])
        paired = torch.ones_like(predicted[..., 0], dtype=torch.bool)
        paired[0, 0] = False
        predicted[0, 0] = torch.nan
        reference[0, 0] = torch.inf
        scale = predicted.new_full((2,), 3.0)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            weights, sensitive = tm_fit_weights(
                predicted.requires_grad_(), reference.requires_grad_(), paired, scale, scale
            )
        assert not weights.requires_grad and not sensitive.requires_grad
        torch.testing.assert_close(weights[0], paired[0])
        assert sensitive[1]

    @pytest.mark.parametrize(("size", "spread"), ((12, 1.0), (52, 22.0)))
    def test_nonrigid_reference(self, cuda_sm80_plus, size, spread):
        generator = torch.Generator().manual_seed(79 + size)
        predicted = torch.randn((size, 3), generator=generator, dtype=torch.float64) * spread
        reference = predicted[:, (1, 0, 2)] * predicted.new_tensor([-1, 1, 1])
        reference[5] += reference.new_tensor([4, 6, 8]) * spread
        reference[10] += reference.new_tensor([3, -1, 5]) * spread
        paired = torch.arange(size) % 3 != 0
        scale, search_cutoff = 3.0, 4.0 * spread

        weights, _ = tm_fit_weights(
            predicted.to(cuda_sm80_plus),
            reference.to(cuda_sm80_plus),
            paired.to(cuda_sm80_plus),
            predicted.new_tensor(scale, device=cuda_sm80_plus),
            predicted.new_tensor(search_cutoff, device=cuda_sm80_plus),
        )
        weights = weights.cpu()
        assert not weights[~paired].any()
        source, target = predicted[paired], reference[paired]
        distance = fit_distances(source, target, weights[paired])
        fitted_score = (1.0 / (1.0 + (distance / scale).square()))[distance <= search_cutoff].sum()
        expected = predicted.new_tensor(tm_search_reference(source, target, scale, search_cutoff))
        torch.testing.assert_close(fitted_score, expected, atol=1e-9, rtol=1e-9)

    @pytest.mark.parametrize("layout", ("contiguous", "strided", "negative"))
    def test_partial_pairing(self, cuda_sm80_plus, layout):
        generator = torch.Generator().manual_seed(909)
        size = 520
        predicted = (torch.randn((2, 2, size, 3), generator=generator, dtype=torch.float64) * 2.5).to(cuda_sm80_plus)
        reference = predicted + 0.4
        paired = torch.zeros((2, 2, size), dtype=torch.bool, device=cuda_sm80_plus)
        paired[0, 1, :3] = True
        paired[1, 0, torch.randperm(size - 1, generator=generator)[:190].to(cuda_sm80_plus) + 1] = True
        paired[1, 1, torch.randperm(size, generator=generator)[:280].to(cuda_sm80_plus)] = True
        predicted[~paired] = torch.nan
        reference[~paired] = -torch.inf
        scale = torch.tensor([[2.5, 2.5], [3.0, 3.5]], dtype=torch.float64, device=cuda_sm80_plus)
        search_cutoff = torch.tensor([[4.0, 4.0], [4.5, 5.0]], dtype=torch.float64, device=cuda_sm80_plus)

        paired_view = paired if layout == "contiguous" else paired.transpose(0, 1)
        actual = tm_fit_weights(
            apply_view(predicted, layout),
            apply_view(reference, layout),
            paired_view,
            apply_view(scale, layout),
            apply_view(search_cutoff, layout),
        )
        expected = tm_fit_weights(
            materialize_view(predicted, layout),
            materialize_view(reference, layout),
            paired_view.contiguous(),
            materialize_view(scale, layout),
            materialize_view(search_cutoff, layout),
        )
        torch.testing.assert_close(actual, expected)

        ordered_weights, ordered_sensitive = tm_fit_weights(predicted, reference, paired, scale, search_cutoff)
        assert not ordered_weights[0].any() and ordered_sensitive[0].all()
        assert not ordered_weights[~paired].any()
        compact_mask = torch.ones(int(paired[1, 0].sum()), dtype=torch.bool, device=cuda_sm80_plus)
        compact_weights, _ = tm_fit_weights(
            predicted[1, 0, paired[1, 0]], reference[1, 0, paired[1, 0]], compact_mask, scale[1, 0], search_cutoff[1, 0]
        )
        torch.testing.assert_close(ordered_weights[1, 0, paired[1, 0]], compact_weights)

    @pytest.mark.parametrize("size", (0, 3, 4))
    def test_small_traces(self, cuda_sm80_plus, size):
        points = torch.tensor(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            dtype=torch.float64,
            device=cuda_sm80_plus,
        )[:size].expand(2, size, 3)
        paired = torch.ones((2, size), dtype=torch.bool, device=cuda_sm80_plus)
        scale = torch.full((2,), 2.0, dtype=torch.float64, device=cuda_sm80_plus)
        weights, sensitive = tm_fit_weights(points, points, paired, scale, scale)
        assert weights.shape == (2, size) and sensitive.shape == (2,)
        assert (not weights.any() and sensitive.all()) if size < 4 else (weights.all() and not sensitive.any())

    def test_compile(self, cuda_sm80_plus):
        compiled = torch.compile(tm_fit_weights, fullgraph=True, dynamic=True)
        generator = torch.Generator().manual_seed(71)
        for batch, size in ((2, 9), (3, 530), (0, 6)):
            predicted = torch.randn((batch, size, 3), generator=generator, dtype=torch.float64).to(cuda_sm80_plus)
            reference = predicted + 0.15
            paired = (torch.arange(size, device=cuda_sm80_plus) % 4 != 0).expand(batch, size)
            scale = torch.full((batch,), 2.5, dtype=torch.float64, device=cuda_sm80_plus)
            search_cutoff = torch.full((batch,), 3.5, dtype=torch.float64, device=cuda_sm80_plus)
            torch.testing.assert_close(
                compiled(predicted, reference, paired, scale, search_cutoff),
                tm_fit_weights(predicted, reference, paired, scale, search_cutoff),
            )
