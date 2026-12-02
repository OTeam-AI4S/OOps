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

from oops import inter_residue_lddt_counts


def _reference_counts(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    residue_index: torch.Tensor,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    reference_distance = torch.cdist(reference, reference, compute_mode="donot_use_mm_for_euclid_dist")
    contact_mask = torch.triu((residue_index[:, None] != residue_index) & (reference_distance < cutoff), diagonal=1)
    predicted_distance = torch.cdist(predicted, predicted, compute_mode="donot_use_mm_for_euclid_dist")
    deviations = (predicted_distance - reference_distance).abs()
    preserved = sum(((deviations <= threshold) & contact_mask).sum(dim=(-2, -1)) for threshold in (0.5, 1.0, 2.0, 4.0))
    return preserved.to(torch.int64), contact_mask.sum().to(torch.int64)


def _protein_case(device: torch.device, dtype: torch.dtype, num_atoms: int, num_frames: int, seed: int = 91):
    generator = torch.Generator(device=device).manual_seed(seed + num_atoms)
    parameter = torch.linspace(0.0, 15.0, num_atoms, device=device, dtype=dtype)
    backbone = torch.stack(
        (24.0 * torch.sin(parameter), 24.0 * torch.cos(0.7 * parameter), 24.0 * torch.sin(1.3 * parameter)),
        dim=-1,
    )
    reference = backbone + torch.randn(num_atoms, 3, generator=generator, device=device, dtype=dtype) * 1.5
    predicted = reference + torch.randn(num_frames, num_atoms, 3, generator=generator, device=device, dtype=dtype) * 0.9
    residue_index = torch.arange(num_atoms, device=device, dtype=torch.int32) // 4
    return predicted, reference, residue_index


@pytest.mark.usefixtures("compiler_cache")
class TestInterResidueLDDTCounts:
    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    @pytest.mark.parametrize(("num_atoms", "num_frames"), ((257, 1), (512, 7), (523, 19)))
    def test_counts(self, cuda_sm80_plus, dtype, num_atoms, num_frames):
        predicted, reference, residue_index = _protein_case(cuda_sm80_plus, dtype, num_atoms, num_frames=num_frames)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preserved, contacts = inter_residue_lddt_counts(
                predicted.requires_grad_(), reference.detach().requires_grad_(), residue_index, cutoff=15.0
            )
        assert not preserved.requires_grad and not contacts.requires_grad
        torch.testing.assert_close((preserved, contacts), _reference_counts(predicted, reference, residue_index, 15.0))

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_nonfinite_coordinates(self, cuda_sm80_plus, dtype):
        reference = torch.full((517, 3), torch.nan, device=cuda_sm80_plus, dtype=dtype)
        reference[:3] = reference.new_tensor([[0.0, 0, 0], [1.0, 0, 0], [15.0, 0, 0]])
        residue_index = torch.full((len(reference),), 100, device=cuda_sm80_plus, dtype=torch.int32)
        residue_index[0] = -5
        predicted = reference.repeat(3, 2, 1, 1).transpose(0, 1)
        predicted[..., 1, 0] = reference.new_tensor([[1.0, 1.5, 1.5], [3.0, 5.0, torch.nan]])
        predicted[0, 2, 1, 0] = torch.nextafter(reference.new_tensor(1.5), reference.new_tensor(torch.inf))

        preserved, contacts = inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=15.0)
        torch.testing.assert_close(preserved, residue_index.new_tensor([[4, 4, 3], [2, 1, 0]], dtype=torch.int64))
        assert contacts.item() == 1
        assert inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=15.0 + 2**-30)[1].item() == (
            2 if dtype == torch.float64 else 1
        )
        for noncontact_cutoff in (0.25, 0.0, -3.0):
            preserved, contacts = inter_residue_lddt_counts(
                predicted, reference, residue_index, cutoff=noncontact_cutoff
            )
            assert not preserved.any() and contacts.item() == 0

    @pytest.mark.parametrize(("num_atoms", "num_frames"), ((0, 2), (1, 2), (2, 0), (2, 1)))
    def test_empty_shapes(self, cuda_sm80_plus, num_atoms, num_frames):
        reference = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]], device=cuda_sm80_plus)[:num_atoms]
        residue_index = torch.arange(num_atoms, device=cuda_sm80_plus)
        predicted = reference.expand(num_frames, num_atoms, 3)

        preserved, contacts = inter_residue_lddt_counts(predicted, reference, residue_index)
        torch.testing.assert_close(preserved, residue_index.new_full((num_frames,), 4 if num_atoms == 2 else 0))
        assert contacts.item() == int(num_atoms == 2)
        if num_frames == 1:
            torch.testing.assert_close(
                inter_residue_lddt_counts(predicted[0], reference, residue_index)[0], preserved[0]
            )

    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_negative_view(self, cuda_sm80_plus, logical_negative_view, dtype):
        predicted, reference, residue_index = _protein_case(cuda_sm80_plus, dtype, num_atoms=261, num_frames=5)
        actual = inter_residue_lddt_counts(
            logical_negative_view(predicted.flip(-2)),
            logical_negative_view(reference.flip(0)),
            logical_negative_view(residue_index.flip(0)),
            cutoff=15.0,
        )
        torch.testing.assert_close(actual, inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=15.0))

    def test_compile(self, cuda_sm80_plus):
        generator = torch.Generator(device=cuda_sm80_plus).manual_seed(57)
        compiled = torch.compile(inter_residue_lddt_counts, fullgraph=True, dynamic=True)
        for samples, num_atoms in ((2, 41), (4, 59)):
            reference = torch.randn(num_atoms, 6, generator=generator, device=cuda_sm80_plus)[:, ::2]
            noise = torch.randn(samples, 3, num_atoms, 3, generator=generator, device=cuda_sm80_plus)
            predicted = (reference + noise).transpose(0, 1)
            residue_index = (torch.arange(2 * num_atoms, device=cuda_sm80_plus) // 4)[::2]
            torch.testing.assert_close(
                compiled(predicted, reference, residue_index, cutoff=2.3),
                _reference_counts(predicted, reference, residue_index, 2.3),
            )

    def test_cuda_graph(self, cuda_sm80_plus):
        predicted, reference, residue_index = _protein_case(cuda_sm80_plus, torch.float32, num_atoms=259, num_frames=6)
        stream = torch.cuda.Stream(device=cuda_sm80_plus)
        with torch.cuda.stream(stream):
            inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=12.0)
        torch.cuda.current_stream(cuda_sm80_plus).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            preserved, contacts = inter_residue_lddt_counts(predicted, reference, residue_index, cutoff=12.0)

        graph.replay()
        torch.testing.assert_close((preserved, contacts), _reference_counts(predicted, reference, residue_index, 12.0))
        residue_index.fill_(7)
        graph.replay()
        assert contacts.item() == 0 and not preserved.any()
        updated_predicted, updated_reference, updated_index = _protein_case(cuda_sm80_plus, torch.float32, 259, 6, 211)
        predicted.copy_(updated_predicted)
        reference.copy_(updated_reference)
        residue_index.copy_(updated_index)
        graph.replay()
        torch.testing.assert_close((preserved, contacts), _reference_counts(predicted, reference, residue_index, 12.0))

    def test_invalid_inputs(self, cuda_sm80_plus):
        reference = torch.zeros(2, 3, device=cuda_sm80_plus)
        residue_index = torch.arange(2, device=cuda_sm80_plus)
        with pytest.raises(ValueError, match="finite"):
            inter_residue_lddt_counts(reference, reference, residue_index, cutoff=float("nan"))
