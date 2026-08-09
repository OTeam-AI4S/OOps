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

from oops import smooth_lddt_loss


def _pair_statistics(
    predicted: torch.Tensor,
    true: torch.Tensor,
    nucleotide: torch.Tensor,
    mask: torch.Tensor,
    *,
    other_cutoff: float = 15.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    true_distances = torch.cdist(true, true)
    predicted_distances = torch.cdist(predicted, predicted)
    cutoff = torch.where(nucleotide != 0, 30.0, other_cutoff).unsqueeze(-1)
    pairs = (true_distances < cutoff).to(true.dtype)
    pairs.diagonal(dim1=-2, dim2=-1).zero_()
    pairs *= mask.unsqueeze(-1) * mask.unsqueeze(-2)
    error = (true_distances - predicted_distances).abs()
    score = torch.stack([torch.sigmoid(threshold - error) for threshold in (0.5, 1.0, 2.0, 4.0)]).mean(0)
    return (score * pairs).sum((-1, -2)), pairs.sum((-1, -2))


def _reference(
    predicted: torch.Tensor,
    true: torch.Tensor,
    nucleotide: torch.Tensor,
    mask: torch.Tensor,
    *,
    other_cutoff: float = 15.0,
) -> torch.Tensor:
    score, weights = _pair_statistics(predicted, true, nucleotide, mask, other_cutoff=other_cutoff)
    return 1.0 - (score / weights.clamp_min(1)).mean()


class TestSmoothLDDTLoss:
    @pytest.mark.parametrize(
        ("shape", "pred_dtype", "true_dtype", "mask_dtype", "autocast", "multiplicity", "strided", "demand"),
        [
            ((2, 12), torch.float32, torch.float32, torch.float32, None, 1, False, (True, True, True)),
            ((2, 12), torch.float16, torch.float16, torch.float16, torch.float16, 1, False, (True, True, True)),
            ((2, 12), torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, 1, False, (True, True, True)),
            ((2, 12), torch.float16, torch.float32, torch.bool, None, 1, False, (True, True, False)),
            ((2, 12), torch.bfloat16, torch.float16, torch.bfloat16, None, 1, True, (True, True, True)),
            ((6, 16), torch.float32, torch.float32, torch.float32, None, 3, False, (True, True, True)),
            ((520, 6), torch.float32, torch.float32, torch.bool, None, 1, False, (True, True, False)),
            ((2, 12), torch.float32, torch.float32, torch.float32, None, 1, False, (True, False, False)),
            ((2, 12), torch.float32, torch.float32, torch.float32, None, 1, False, (False, True, False)),
            ((2, 12), torch.float32, torch.float32, torch.float32, None, 1, False, (False, False, True)),
        ],
    )
    def test_forward_and_backward(
        self, cuda, shape, pred_dtype, true_dtype, mask_dtype, autocast, multiplicity, strided, demand
    ):
        torch.manual_seed(31)
        batch, atoms = shape
        true_base = 3.0 * torch.randn(batch, atoms, 3, device=cuda)
        predicted = (true_base + 0.2 * torch.randn_like(true_base)).to(pred_dtype)
        true = true_base.to(true_dtype)
        nucleotide = torch.rand(batch // multiplicity, atoms, device=cuda) > 0.7
        mask = (torch.rand(batch // multiplicity, atoms, device=cuda) > 0.2).to(mask_dtype)
        if autocast is not None:
            mask = torch.rand_like(mask)
        if multiplicity > 1:
            mask.fill_(1)
            mask[:, ::5] = 0.5
        if strided:
            predicted, true, nucleotide, mask = (
                t.repeat_interleave(2, -1)[..., ::2] for t in (predicted, true, nucleotide, mask)
            )

        leaves = (predicted, true, mask)
        for leaf, demanded in zip(leaves, demand, strict=True):
            if leaf.is_floating_point():
                leaf.requires_grad_(demanded)
        ref_leaves = tuple(leaf.detach().float().requires_grad_(leaf.requires_grad) for leaf in leaves)
        cutoff = float("inf") if batch > 500 else 15.0

        with torch.autocast("cuda", dtype=autocast or torch.float16, enabled=autocast is not None):
            actual = smooth_lddt_loss(predicted, true, nucleotide, mask, other_cutoff=cutoff, multiplicity=multiplicity)
        expected = _reference(
            ref_leaves[0],
            ref_leaves[1],
            nucleotide.repeat_interleave(multiplicity, 0),
            ref_leaves[2].repeat_interleave(multiplicity, 0),
            other_cutoff=cutoff,
        )
        assert actual.shape == torch.Size([]) and actual.dtype is torch.float32
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

        actual.backward()
        expected.backward()
        for leaf, reference in zip(leaves, ref_leaves, strict=True):
            if not leaf.requires_grad:
                assert leaf.grad is None
                continue
            assert leaf.grad is not None and reference.grad is not None
            atol, rtol = (4e-3, 2e-2) if leaf.dtype is torch.bfloat16 else (6e-4, 3e-3)
            torch.testing.assert_close(leaf.grad, reference.grad.to(leaf.dtype), atol=atol, rtol=rtol)

    def test_translated_truth(self, cuda):
        pred = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]], device=cuda, requires_grad=True)
        true = torch.tensor([[[1e20, 0.0, 0.0], [1e20, 1.0, 0.0]]], device=cuda, requires_grad=True)
        mask = torch.ones((1, 2), device=cuda, dtype=torch.bool)
        loss, counts = smooth_lddt_loss(pred, true, ~mask, mask, return_pair_counts=True)
        expected = _reference(pred, true, ~mask, mask)
        assert counts.item() == 2
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, (pred, true)), torch.autograd.grad(expected, (pred, true)))

    def test_pair_statistics(self, cuda):
        truth = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]],
            device=cuda,
            requires_grad=True,
        )
        predicted = (truth.detach().repeat_interleave(2, dim=0) * 1.1).requires_grad_(True)
        mask = torch.tensor([[0.75, 0.5, 1.0], [1.0, 0.75, 0.0]], device=cuda, requires_grad=True)
        nucleotide = torch.zeros_like(mask, dtype=torch.bool)
        losses, weights = smooth_lddt_loss(
            predicted, truth, nucleotide, mask, multiplicity=2, reduction="none", return_pair_weights=True
        )
        assert not weights.requires_grad
        ref_p, ref_t, ref_m = (t.detach().requires_grad_(True) for t in (predicted, truth, mask))
        score, expected_weights = _pair_statistics(
            ref_p, ref_t.repeat_interleave(2, 0), nucleotide.repeat_interleave(2, 0), ref_m.repeat_interleave(2, 0)
        )
        expected = 1.0 - score / expected_weights.clamp_min(1.0)
        torch.testing.assert_close((losses, weights), (expected, expected_weights))
        upstream = torch.linspace(0.2, 1.0, losses.numel(), device=cuda)
        torch.testing.assert_close(
            torch.autograd.grad(losses, (predicted, truth, mask), upstream),
            torch.autograd.grad(expected, (ref_p, ref_t, ref_m), upstream),
            atol=2e-6,
            rtol=2e-5,
        )

        bool_mask = torch.tensor([[True, True, False], [True, False, True]], device=cuda)
        finite_t = truth.detach().masked_fill(~bool_mask[..., None], 0.0)
        finite_p = predicted.detach().masked_fill(~bool_mask.repeat_interleave(2, 0)[..., None], 0.0)
        nan_p = finite_p.masked_fill(~bool_mask.repeat_interleave(2, 0)[..., None], float("nan")).requires_grad_(True)
        nan_t = finite_t.masked_fill(~bool_mask[..., None], float("nan")).requires_grad_(True)
        ref_fp, ref_ft = finite_p.clone().requires_grad_(True), finite_t.clone().requires_grad_(True)
        nan_loss, nan_counts = smooth_lddt_loss(
            nan_p, nan_t, nucleotide, bool_mask, multiplicity=2, reduction="none", return_pair_counts=True
        )
        ref_loss, ref_counts = smooth_lddt_loss(
            ref_fp, ref_ft, nucleotide, bool_mask, multiplicity=2, reduction="none", return_pair_counts=True
        )
        assert torch.equal(nan_counts, ref_counts)
        torch.testing.assert_close(nan_loss, ref_loss)
        torch.testing.assert_close(
            torch.autograd.grad(nan_loss.sum(), (nan_p, nan_t)),
            torch.autograd.grad(ref_loss.sum(), (ref_fp, ref_ft)),
        )

        for shape in ((2, 0), (0, 4)):
            emp_p = torch.empty((*shape, 3), device=cuda, requires_grad=True)
            emp_t, emp_m = torch.empty_like(emp_p, requires_grad=True), torch.empty(
                shape, device=cuda, requires_grad=True
            )
            res = smooth_lddt_loss(emp_p, emp_t, emp_m.bool(), emp_m)
            torch.testing.assert_close(res, emp_p.new_ones(()))
            torch.testing.assert_close(
                torch.autograd.grad(res, (emp_p, emp_t, emp_m)),
                (torch.zeros_like(emp_p), torch.zeros_like(emp_t), torch.zeros_like(emp_m)),
            )

    def test_nested_inputs(self, cuda):
        scales = torch.tensor([0.9, 1.2], device=cuda).view(-1, 1, 1)
        predictions, truths, nucleotides, masks, scores, counts = [], [], [], [], [], []
        for atoms in (13, 0, 5):
            idx = torch.arange(atoms, device=cuda)
            coords = torch.stack((15.0 * (idx % 3), (idx // 3).float(), torch.zeros_like(idx)), -1)
            mask, nt = idx % 5 != 4, idx % 3 == 2
            true = coords.unsqueeze(0).masked_fill(~mask[:, None], float("nan")).requires_grad_(True)
            pred = (scales * coords).masked_fill(~mask[:, None], float("inf")).requires_grad_(True)
            predictions.append(pred)
            truths.append(true)
            nucleotides.append(nt)
            masks.append(mask)
            score, w = _pair_statistics(
                pred.masked_fill(~mask[:, None], 0), true.masked_fill(~mask[:, None], 0), nt, mask
            )
            scores.append(1.0 - score / w.clamp_min(1.0))
            counts.append(w.expand_as(score))

        nested_args = (
            NestedTensor(predictions, ragged_dims=(1,)),
            NestedTensor(truths, ragged_dims=(1,)),
            NestedTensor(nucleotides, ragged_dims=(0,)),
            NestedTensor(masks, ragged_dims=(0,)),
        )
        losses, weights = smooth_lddt_loss(*nested_args, reduction="none", return_pair_weights=True)
        expected, expected_weights = torch.stack(scores), torch.stack(counts)
        torch.testing.assert_close((losses, weights), (expected, expected_weights))
        _, nested_counts = smooth_lddt_loss(*nested_args, reduction="none", return_pair_counts=True)
        assert nested_counts.dtype is torch.int64 and torch.equal(nested_counts, expected_weights.to(torch.int64))
        inputs = (*predictions, *truths)
        upstream = torch.ones_like(losses)
        torch.testing.assert_close(
            torch.autograd.grad(losses, inputs, upstream),
            torch.autograd.grad(expected, inputs, upstream),
            rtol=2e-5,
            atol=2e-6,
        )

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_exact_pair_counts(self, cuda: torch.device, dtype: torch.dtype) -> None:
        coords = torch.zeros(1, 4099, 3, device=cuda, dtype=dtype)
        coords[:, 4096:4099, 0] = torch.tensor([20.0, 50.0, 70.0], device=cuda, dtype=dtype)
        nucleotide = torch.zeros(1, 4099, device=cuda, dtype=torch.bool)
        nucleotide[:, 4096:4098] = True
        loss, counts = smooth_lddt_loss(
            coords, coords, nucleotide, torch.ones_like(nucleotide), reduction="none", return_pair_counts=True
        )
        assert counts.dtype is torch.int64 and int(counts.item()) == 2**24 + 1 and torch.isfinite(loss).all()

    @pytest.mark.usefixtures("compiler_cache")
    def test_compiled(self, cuda):
        compiled = torch.compile(smooth_lddt_loss, fullgraph=True, dynamic=True)
        for batch, atoms in ((4, 11), (6, 13)):
            true = (3.0 * torch.randn(batch, atoms, 3, device=cuda)).requires_grad_(True)
            pred = (true.detach() + 0.2 * torch.randn_like(true)).requires_grad_(True)
            nt = torch.rand(batch, atoms, device=cuda) > 0.7
            mask = torch.rand(batch, atoms, device=cuda, requires_grad=True)
            refs = tuple(t.detach().clone().requires_grad_(True) for t in (pred, true, mask))
            actual = compiled(pred, true, nt, mask)
            expected = _reference(refs[0], refs[1], nt, refs[2])
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                torch.autograd.grad(actual, (pred, true, mask)),
                torch.autograd.grad(expected, refs),
                atol=1e-4,
                rtol=2e-3,
            )
