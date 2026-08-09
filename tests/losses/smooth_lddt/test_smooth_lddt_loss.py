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
from torch.autograd import forward_ad

from oops import OOpsUnsupportedError, smooth_lddt_loss


def _pair_statistics(
    predicted: torch.Tensor,
    true: torch.Tensor,
    nucleotide: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    true_distances = torch.cdist(true, true)
    predicted_distances = torch.cdist(predicted, predicted)
    cutoff = torch.where(nucleotide != 0, 30.0, 15.0).unsqueeze(-1)
    pairs = (true_distances < cutoff).to(true.dtype)
    pairs.diagonal(dim1=-2, dim2=-1).zero_()
    pairs *= mask.unsqueeze(-1) * mask.unsqueeze(-2)
    error = (true_distances - predicted_distances).abs()
    score = sum(torch.sigmoid(threshold - error) for threshold in (0.5, 1.0, 2.0, 4.0)) * 0.25
    return (score * pairs).sum((-1, -2)), pairs.sum((-1, -2))


def _reference(
    predicted: torch.Tensor,
    true: torch.Tensor,
    nucleotide: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    score, weights = _pair_statistics(predicted, true, nucleotide, mask)
    return 1.0 - (score / weights.clamp_min(1)).mean()


class TestSmoothLDDTLoss:
    @pytest.mark.parametrize(
        ("pred_dtype", "true_dtype", "mask_dtype", "autocast", "multiplicity", "strided", "demand"),
        [
            (torch.float32, torch.float32, torch.float32, None, 1, False, (True, True, True)),
            (torch.float16, torch.float16, torch.float16, torch.float16, 1, False, (True, True, True)),
            (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, 1, False, (True, True, True)),
            (torch.float16, torch.float32, torch.bool, None, 1, False, (True, True, False)),
            (torch.bfloat16, torch.float16, torch.bfloat16, None, 1, True, (True, True, True)),
            (torch.float32, torch.float32, torch.float32, None, 3, False, (True, True, True)),
            (torch.float32, torch.float32, torch.float32, None, 1, False, (True, False, False)),
            (torch.float32, torch.float32, torch.float32, None, 1, False, (False, True, False)),
            (torch.float32, torch.float32, torch.float32, None, 1, False, (False, False, True)),
        ],
    )
    def test_forward_and_backward(
        self, cuda, pred_dtype, true_dtype, mask_dtype, autocast, multiplicity, strided, demand
    ):
        torch.manual_seed(31)
        batch, atoms = 2 * multiplicity, 16 if multiplicity > 1 else 12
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

        with torch.autocast("cuda", dtype=autocast or torch.float16, enabled=autocast is not None):
            actual = smooth_lddt_loss(predicted, true, nucleotide, mask, multiplicity=multiplicity)
        expected = _reference(
            ref_leaves[0],
            ref_leaves[1],
            nucleotide.repeat_interleave(multiplicity, 0),
            ref_leaves[2].repeat_interleave(multiplicity, 0),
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
            atol = 4e-3 if leaf.dtype is torch.bfloat16 else 6e-4
            rtol = 2e-2 if leaf.dtype is torch.bfloat16 else 3e-3
            torch.testing.assert_close(leaf.grad, reference.grad.to(leaf.dtype), atol=atol, rtol=rtol)

    def test_pair_weights_and_empty(self, cuda):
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
        torch.testing.assert_close(weights, expected_weights)
        torch.testing.assert_close(losses, expected)
        upstream = torch.linspace(0.2, 1.0, losses.numel(), device=cuda)
        torch.testing.assert_close(
            torch.autograd.grad(losses, (predicted, truth, mask), upstream),
            torch.autograd.grad(expected, (ref_p, ref_t, ref_m), upstream),
            atol=2e-6,
            rtol=2e-5,
        )

        for multiplicity in (2, 4):
            base_true = 3.0 * torch.randn(2, 17, 3, device=cuda)
            base_pred = base_true.repeat_interleave(multiplicity, dim=0) + 0.3 * torch.randn(
                2 * multiplicity, 17, 3, device=cuda
            )
            bool_mask = torch.ones(2, 17, device=cuda, dtype=torch.bool)
            bool_mask[:, ::5] = False
            nt = torch.arange(17, device=cuda).expand(2, -1) % 3 == 0

            finite_pred = base_pred.masked_fill(~bool_mask.repeat_interleave(multiplicity, 0)[..., None], 0.0)
            finite_true = base_true.masked_fill(~bool_mask[..., None], 0.0)
            nan_pred = finite_pred.masked_fill(
                ~bool_mask.repeat_interleave(multiplicity, 0)[..., None], float("nan")
            ).requires_grad_(True)
            nan_true = finite_true.masked_fill(~bool_mask[..., None], float("nan")).requires_grad_(True)
            ref_p = finite_pred.detach().requires_grad_(True)
            ref_t = finite_true.detach().requires_grad_(True)

            nan_loss, nan_counts = smooth_lddt_loss(
                nan_pred, nan_true, nt, bool_mask, multiplicity=multiplicity, reduction="none", return_pair_counts=True
            )
            ref_loss, ref_counts = smooth_lddt_loss(
                ref_p, ref_t, nt, bool_mask, multiplicity=multiplicity, reduction="none", return_pair_counts=True
            )
            assert torch.isfinite(nan_loss).all() and torch.equal(nan_counts, ref_counts)
            torch.testing.assert_close(nan_loss, ref_loss)
            torch.testing.assert_close(
                torch.autograd.grad(nan_loss.sum(), (nan_pred, nan_true)),
                torch.autograd.grad(ref_loss.sum(), (ref_p, ref_t)),
            )

        for batch, atoms in ((2, 0), (0, 4)):
            emp_p = torch.empty((batch, atoms, 3), device=cuda, requires_grad=True)
            emp_t = torch.empty_like(emp_p, requires_grad=True)
            emp_nt = torch.empty((batch, atoms), device=cuda, dtype=torch.bool)
            emp_m = torch.empty((batch, atoms), device=cuda, requires_grad=True)
            res = smooth_lddt_loss(emp_p, emp_t, emp_nt, emp_m)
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
            mask = idx % 5 != 4
            nt = idx % 3 == 2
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

        losses, weights = smooth_lddt_loss(
            NestedTensor(predictions, ragged_dims=(1,)),
            NestedTensor(truths, ragged_dims=(1,)),
            NestedTensor(nucleotides, ragged_dims=(0,)),
            NestedTensor(masks, ragged_dims=(0,)),
            reduction="none",
            return_pair_weights=True,
        )
        expected, expected_weights = torch.stack(scores), torch.stack(counts)
        torch.testing.assert_close((losses, weights), (expected, expected_weights))
        _, nested_counts = smooth_lddt_loss(
            NestedTensor(predictions, ragged_dims=(1,)),
            NestedTensor(truths, ragged_dims=(1,)),
            NestedTensor(nucleotides, ragged_dims=(0,)),
            NestedTensor(masks, ragged_dims=(0,)),
            reduction="none",
            return_pair_counts=True,
        )
        assert nested_counts.dtype is torch.int64
        assert torch.equal(nested_counts, expected_weights.to(torch.int64))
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
        coords[:, 4096, 0] = 20.0
        coords[:, 4097, 0] = 50.0
        coords[:, 4098, 0] = 70.0
        nucleotide = torch.zeros(1, 4099, device=cuda, dtype=torch.bool)
        nucleotide[:, 4096:4098] = True
        mask = torch.ones_like(nucleotide)
        loss, counts = smooth_lddt_loss(coords, coords, nucleotide, mask, reduction="none", return_pair_counts=True)
        assert counts.dtype is torch.int64 and int(counts.item()) == 2**24 + 1
        assert torch.isfinite(loss).all()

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

    def test_invalid_inputs(self, cuda):
        cpu_pts = torch.randn(2, 8, 3)
        cpu_meta = torch.ones(2, 8)
        with pytest.raises(OOpsUnsupportedError):
            smooth_lddt_loss(cpu_pts, cpu_pts, cpu_meta, cpu_meta)
        pts, meta = cpu_pts.to(cuda), cpu_meta.to(cuda)
        with pytest.raises(ValueError):
            smooth_lddt_loss(torch.randn(8, 3, device=cuda), torch.randn(8, 3, device=cuda), meta[0], meta[0])
        with pytest.raises(ValueError):
            smooth_lddt_loss(pts, pts[:, :-1], meta, meta)
        with pytest.raises(ValueError, match="reduction"):
            smooth_lddt_loss(pts, pts, meta, meta, reduction="sum")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            smooth_lddt_loss(pts, pts, meta, meta, multiplicity=0)
        with pytest.raises(ValueError):
            smooth_lddt_loss(
                NestedTensor([torch.zeros(2, 3, 3, device=cuda), torch.zeros(2, 5, 3, device=cuda)], ragged_dims=(1,)),
                NestedTensor([torch.zeros(1, 5, 3, device=cuda), torch.zeros(1, 3, 3, device=cuda)], ragged_dims=(1,)),
                NestedTensor(
                    [torch.ones(3, device=cuda, dtype=torch.bool), torch.ones(5, device=cuda, dtype=torch.bool)],
                    ragged_dims=(0,),
                ),
                NestedTensor(
                    [torch.ones(3, device=cuda, dtype=torch.bool), torch.ones(5, device=cuda, dtype=torch.bool)],
                    ragged_dims=(0,),
                ),
            )
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(pts, torch.ones_like(pts))
            with pytest.raises(OOpsUnsupportedError, match="forward-mode AD"):
                smooth_lddt_loss(dual, pts, meta, meta)
