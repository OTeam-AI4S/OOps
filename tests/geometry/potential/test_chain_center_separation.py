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

from oops import OOpsUnsupportedError, chain_center_separation

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
KINDS = (
    "standard",
    "batched",
    "broadcast",
    "strided",
    "negative",
    "coincident",
    "int32",
    "large",
    "empty_pairs",
    "empty_atoms",
    "empty_mask",
)


def _reduce_broadcast(tensor: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    while tensor.ndim > len(shape):
        tensor = tensor.sum(dim=0)
    for axis, size in enumerate(shape):
        if size == 1 and tensor.shape[axis] != 1:
            tensor = tensor.sum(dim=axis, keepdim=True)
    return tensor


def _indexed_sum(values: torch.Tensor, index: torch.Tensor, groups: int) -> torch.Tensor:
    leading = values.movedim(-2, 0)
    out = values.new_zeros((groups, *leading.shape[1:]))
    out.index_add_(0, index, leading)
    return out.movedim(0, -2)


def _reference(
    coordinates: torch.Tensor,
    atom_chain: torch.Tensor,
    atom_mask: torch.Tensor,
    num_chains: int,
    chain_pair_index: torch.Tensor,
    lower_bound: torch.Tensor,
    slope: torch.Tensor,
    *,
    compute_gradient: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    pair_index = chain_pair_index.to(torch.int64)
    kept_chain = atom_chain[atom_mask].to(torch.int64)
    counts = torch.bincount(kept_chain, minlength=num_chains)
    centers = _indexed_sum(coordinates[..., atom_mask, :], kept_chain, num_chains) / counts.clamp_min(1).unsqueeze(-1)
    disp = centers.index_select(-2, pair_index[0]) - centers.index_select(-2, pair_index[1])
    dist = torch.linalg.vector_norm(disp, dim=-1).clamp_min(0.0)
    dist_b, slope_b, lower_b = torch.broadcast_tensors(dist, slope, lower_bound)
    below = dist_b < lower_b
    energy = torch.where(below, slope_b * (lower_b - dist_b), torch.zeros_like(dist_b)).sum(dim=-1)
    if not compute_gradient:
        return energy
    positive = dist > 0
    direction = torch.where(positive.unsqueeze(-1), disp / torch.where(positive, dist, 1.0).unsqueeze(-1), 0.0)
    deriv = _reduce_broadcast(torch.where(below, -slope_b, torch.zeros_like(dist_b)), dist.shape)
    pair_grad = (deriv[..., None, :, None] * torch.stack((direction, -direction), dim=-3)).flatten(-3, -2)
    center_grad = _indexed_sum(pair_grad, pair_index.flatten(), num_chains)
    atom_grad = torch.zeros_like(coordinates)
    atom_grad[..., atom_mask, :] = center_grad.index_select(-2, kept_chain) / counts[kept_chain].unsqueeze(-1)
    return energy, atom_grad


def _make_case(device: torch.device, dtype: torch.dtype, kind: str = "standard"):
    s4, s2 = torch.tensor(4.0, device=device, dtype=dtype), torch.tensor(2.0, device=device, dtype=dtype)
    pair_01 = torch.tensor([[0], [1]], device=device)
    if kind == "large":
        gen = torch.Generator(device=device).manual_seed(313)
        batches, atoms, chains = (2, 256, 8) if device.type == "cpu" else (4, 1024, 16)
        atom_mask = torch.rand(atoms, generator=gen, device=device) > 0.1
        atom_chain = torch.where(
            atom_mask, (torch.arange(atoms, device=device) // (atoms // chains)).clamp_max(chains - 1), chains + 5
        )
        coords = torch.randn((batches, atoms, 3), generator=gen, device=device, dtype=dtype) * 4.0
        coords[..., ~atom_mask, :] = torch.tensor([torch.nan, torch.inf, -torch.inf], device=device, dtype=dtype)
        pair_index = torch.stack(tuple(torch.triu_indices(chains, chains, offset=1, device=device)), dim=0)
        pairs = pair_index.shape[1]
        lower = torch.linspace(3.0, 9.0, pairs, device=device, dtype=dtype)
        slope = torch.linspace(0.5, 2.0, pairs, device=device, dtype=dtype)
        return coords, atom_chain, atom_mask, chains, pair_index, lower, slope
    if kind == "coincident":
        coords = torch.zeros((3, 4, 3), device=device, dtype=dtype)
        coords[:, 2:, 0] = torch.tensor([[0.0], [2.0], [4.0]], device=device, dtype=dtype)
        return (
            coords,
            torch.tensor([0, 0, 1, 1], device=device),
            torch.ones(4, dtype=torch.bool, device=device),
            2,
            pair_01,
            s4,
            s2,
        )
    prefixes = {"batched": (2, 3), "standard": (), "negative": (), "empty_pairs": (2, 1)}
    prefix = prefixes.get(kind, (2,))
    if kind == "empty_pairs":
        coords = torch.zeros((*prefix, 4, 3), device=device, dtype=dtype)
        chain, mask = torch.tensor([0, 0, 9, 9], device=device), torch.tensor([True, True, False, False], device=device)
        return coords, chain, mask, 1, torch.empty((2, 0), dtype=torch.long, device=device), s4, s2
    if kind == "empty_atoms":
        coords = torch.empty((*prefix, 0, 3), device=device, dtype=dtype)
        chain, mask = torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.bool, device=device)
        return coords, chain, mask, 2, pair_01, s4, s2
    if kind == "empty_mask":
        coords = torch.linspace(0.0, 6.0, 12, device=device, dtype=dtype).reshape(4, 3).expand(*prefix, 4, 3).clone()
        return (
            coords,
            torch.tensor([0, 0, 1, 1], device=device),
            torch.zeros(4, dtype=torch.bool, device=device),
            2,
            pair_01,
            s4,
            s2,
        )

    atom_chain = torch.tensor([3, 3, 0, 0, 0, 5, 5, 9], device=device)
    atom_mask = torch.tensor([True] * 7 + [False], device=device)
    pair_index = torch.tensor([[3, 0], [0, 5]], device=device)
    coords = torch.zeros((*prefix, 8, 3), device=device, dtype=dtype)
    pts = [
        [0, 0.5, 1],
        [2, -1, -0.5],
        [3, 0.25, 0.75],
        [5, 1.5, -1.25],
        [7, -0.75, 0.25],
        [8, 0.5, 1],
        [10, 1.25, -0.25],
    ]
    coords[..., :7, :] = torch.tensor(pts, device=device, dtype=dtype)
    coords[..., 7, :] = torch.tensor([torch.nan, torch.inf, -torch.inf], device=device, dtype=dtype)
    lower = torch.tensor([6.0, 7.0], device=device, dtype=dtype)
    slope = torch.tensor([1.0, 2.0], device=device, dtype=dtype)
    if kind == "int32":
        atom_chain, pair_index = atom_chain.to(torch.int32), pair_index.to(torch.int32)
    elif kind == "broadcast":
        lower, slope = lower.reshape(1, -1), slope.reshape(-1, 1)
    elif kind == "strided":
        coords = torch.repeat_interleave(coords, 2, dim=-2)[..., ::2, :]
        atom_chain = torch.repeat_interleave(atom_chain, 2)[::2]
        atom_mask = torch.repeat_interleave(atom_mask, 2)[::2]
        pair_index = torch.repeat_interleave(pair_index, 2, dim=1)[:, ::2]
        lower, slope = torch.repeat_interleave(lower, 2)[::2], torch.repeat_interleave(slope, 2)[::2]
    return coords, atom_chain, atom_mask, 10, pair_index, lower, slope


@pytest.mark.usefixtures("compiler_cache")
class TestChainCenterSeparation:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("kind", KINDS)
    def test_forward_and_backward(self, device, dtype, kind, potential_tolerance, logical_negative_view):
        coords, atom_chain, atom_mask, chains, pair_index, lower, slope = _make_case(device, dtype, kind)
        meta = (atom_chain, atom_mask, chains, pair_index)
        limits = potential_tolerance(dtype, large=(kind == "large"))
        view = logical_negative_view if kind == "negative" else lambda x: x
        actual_leaves = tuple(t.detach().clone().requires_grad_(True) for t in (coords, lower, slope))
        ref_leaves = tuple(t.detach().clone().requires_grad_(True) for t in (coords, lower, slope))
        with torch.autocast(device.type, enabled=dtype is not torch.float64):
            energy = chain_center_separation(
                view(actual_leaves[0]), *meta, view(actual_leaves[1]), view(actual_leaves[2]), compute_gradient=False
            )
            e2, ag = chain_center_separation(view(coords), *meta, view(lower), view(slope), compute_gradient=True)
        expected = _reference(
            view(ref_leaves[0]), *meta, view(ref_leaves[1]), view(ref_leaves[2]), compute_gradient=False
        )
        assert energy.dtype is dtype and energy.shape == expected.shape and e2.dtype is dtype and ag.dtype is dtype
        if kind == "coincident":
            assert torch.count_nonzero(ag[0]) == 0 and torch.count_nonzero(ag[2]) == 0
        torch.testing.assert_close(energy, expected, **limits)
        upstream = view(torch.full_like(energy, 1.5))
        for g, eg, leaf in zip(
            torch.autograd.grad(energy, actual_leaves, upstream, allow_unused=True),
            torch.autograd.grad(expected, ref_leaves, upstream, allow_unused=True),
            actual_leaves,
            strict=True,
        ):
            torch.testing.assert_close(
                torch.zeros_like(leaf) if g is None else g, torch.zeros_like(leaf) if eg is None else eg, **limits
            )
        ee2, eag = _reference(view(coords), *meta, view(lower), view(slope), compute_gradient=True)
        torch.testing.assert_close(e2, ee2, **limits)
        torch.testing.assert_close(ag, eag, **limits)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
    def test_with_gradient(self, device, dtype):
        coords, atom_chain, atom_mask, chains, pair_index, lower, slope = _make_case(device, dtype, "batched")
        coords = coords.clone()
        coords[..., 7, :] = 100.0
        actual = tuple(t.detach().clone().requires_grad_(True) for t in (coords, lower, slope))
        ref = tuple(t.detach().clone().requires_grad_(True) for t in (coords, lower, slope))
        e, ag = chain_center_separation(
            actual[0], atom_chain, atom_mask, chains, pair_index, actual[1], actual[2], compute_gradient=True
        )
        ee, eag = _reference(ref[0], atom_chain, atom_mask, chains, pair_index, ref[1], ref[2], compute_gradient=True)
        gen = torch.Generator(device=device).manual_seed(97)
        up_e = torch.randn(e.shape, generator=gen, device=device, dtype=dtype)
        up_g = torch.randn(ag.shape, generator=gen, device=device, dtype=dtype)
        grads = torch.autograd.grad((e * up_e).sum() + (ag * up_g).sum(), actual, create_graph=True)
        ref_grads = torch.autograd.grad((ee * up_e).sum() + (eag * up_g).sum(), ref, create_graph=True)
        torch.testing.assert_close(grads, ref_grads)
        torch.testing.assert_close(
            torch.autograd.grad(sum(g.square().sum() for g in grads), actual),
            torch.autograd.grad(sum(g.square().sum() for g in ref_grads), ref),
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_jvp(self, device):
        coords, atom_chain, atom_mask, chains, pair_index, lower, slope = _make_case(device, torch.float64, "batched")
        coords = coords.clone()
        coords[..., 7, :] = 0.0
        meta = (atom_chain, atom_mask, chains, pair_index)
        tangents = (torch.randn_like(coords), torch.randn_like(lower), torch.randn_like(slope))
        torch.testing.assert_close(
            torch.func.jvp(
                lambda c, lb, s: chain_center_separation(c, *meta, lb, s, compute_gradient=True),
                (coords, lower, slope),
                tangents,
            ),
            torch.func.jvp(
                lambda c, lb, s: _reference(c, *meta, lb, s, compute_gradient=True), (coords, lower, slope), tangents
            ),
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_compile(self, device):
        compiled = torch.compile(chain_center_separation, fullgraph=True, dynamic=True)
        for batches, atoms, chains, pairs in ((2, 17, 4, 5), (3, 33, 5, 8)):
            gen = torch.Generator(device=device).manual_seed(17 + atoms)
            coords = torch.randn((batches, atoms, 3), generator=gen, device=device, requires_grad=True)
            atom_chain = torch.arange(atoms, device=device) % chains
            atom_mask = torch.rand(atoms, generator=gen, device=device) > 0.15
            first, second = torch.triu_indices(chains, chains, offset=1, device=device)
            pair_index = torch.stack((first[:pairs], second[:pairs]), dim=0)
            lower = torch.linspace(1.0, 4.0, pairs, device=device, requires_grad=True)
            slope = torch.linspace(1.0, 3.0, pairs, device=device, requires_grad=True)
            args = (coords, atom_chain, atom_mask, chains, pair_index, lower, slope)
            e, ag = compiled(*args, compute_gradient=True)
            ee, eag = _reference(*args, compute_gradient=True)
            torch.testing.assert_close(e, ee)
            torch.testing.assert_close(ag, eag)
            torch.testing.assert_close(
                torch.autograd.grad(compiled(*args, compute_gradient=False).sum(), (coords, lower, slope)),
                torch.autograd.grad(ee.sum(), (coords, lower, slope)),
            )

    def test_deterministic(self, cuda, monkeypatch):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        coords = torch.randn((2, 16, 3), device=cuda, requires_grad=True)
        chain, mask = torch.arange(16, device=cuda) % 4, torch.ones(16, dtype=torch.bool, device=cuda)
        pairs = torch.tensor([[0, 1], [2, 3]], device=cuda)
        bound, slope = torch.tensor(2.0, device=cuda), torch.tensor(1.0, device=cuda, requires_grad=True)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
        empty_pairs = torch.empty((2, 0), dtype=torch.long, device=cuda)
        empty_e = chain_center_separation(coords, chain, mask, 4, empty_pairs, bound, slope, compute_gradient=False)
        assert torch.autograd.grad(empty_e.sum(), (coords, slope))[0].shape == coords.shape
        with pytest.raises(OOpsUnsupportedError, match="atomics"):
            chain_center_separation(coords, chain, mask, 4, pairs, bound, slope, compute_gradient=False)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
        with pytest.warns(UserWarning, match="atomics"):
            energy = chain_center_separation(coords, chain, mask, 4, pairs, bound, slope, compute_gradient=False)
        with pytest.warns(UserWarning, match="atomics"):
            torch.autograd.grad(energy.sum(), (coords, slope))

    @pytest.mark.parametrize("compute_gradient", (False, True))
    def test_empty_pairs_memory(self, cuda, compute_gradient):
        coords = torch.empty((256, 0, 3), device=cuda, requires_grad=True)
        chain = torch.empty((0,), dtype=torch.long, device=cuda)
        mask = torch.empty((0,), dtype=torch.bool, device=cuda)
        pairs = torch.empty((2, 0), dtype=torch.long, device=cuda)
        bound = torch.tensor(1.0, device=cuda)
        torch.cuda.synchronize(cuda)
        base = torch.cuda.memory_allocated(cuda)
        torch.cuda.reset_peak_memory_stats(cuda)
        output = chain_center_separation(
            coords, chain, mask, 16384, pairs, bound, bound, compute_gradient=compute_gradient
        )
        loss = output[0].sum() + output[1].sum() if compute_gradient else output.sum()
        (gradient,) = torch.autograd.grad(loss, coords, create_graph=True)
        torch.cuda.synchronize(cuda)
        assert torch.cuda.max_memory_allocated(cuda) - base < 65536
        assert torch.autograd.grad(gradient.sum(), coords)[0].shape == coords.shape
