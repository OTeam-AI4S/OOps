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

from collections.abc import Sequence
from contextlib import contextmanager, nullcontext

import pytest
import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops import masked_knn

_TOLERANCE = {torch.float16: (2e-3, 2e-3), torch.bfloat16: (2e-2, 2e-2), torch.float32: (2e-5, 2e-5)}


@contextmanager
def _deterministic_algorithms():
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn)


def _segment_oracle(
    coordinates: Tensor,
    mask: Tensor,
    num_neighbors: int,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    length = coordinates.shape[0]
    if length == 0:
        return (
            coordinates.new_empty((0, num_neighbors)),
            torch.empty((0, num_neighbors), device=coordinates.device, dtype=torch.long),
            torch.empty((0, num_neighbors), device=coordinates.device, dtype=torch.bool),
        )
    truth = mask.bool()
    candidates = torch.nonzero(truth, as_tuple=False).flatten()
    distance_rows, index_rows, valid_rows = [], [], []
    for query in range(length):
        if not bool(truth[query]):
            distance_rows.append(torch.ones(num_neighbors, device=coordinates.device, dtype=torch.float32))
            index_rows.append(torch.zeros(num_neighbors, device=coordinates.device, dtype=torch.long))
            valid_rows.append(torch.zeros(num_neighbors, device=coordinates.device, dtype=torch.bool))
            continue
        delta = coordinates[query].float() - coordinates[candidates].float()
        candidate_distance_sq = delta.square().sum(-1)
        smoothed_sq = candidate_distance_sq + eps
        positive = smoothed_sq > 0
        candidate_distances = torch.where(positive, smoothed_sq.masked_fill(~positive, 1.0).sqrt(), 0.0)
        order = torch.argsort(candidate_distance_sq, stable=True)
        ordered_indices, ordered_distances = candidates[order], candidate_distances[order]
        real_count = min(num_neighbors, int(ordered_indices.numel()))
        filler_count = num_neighbors - real_count
        row_max = candidate_distances.max() if candidate_distances.numel() else candidate_distances.new_tensor(0.0)
        zeros_idx = torch.zeros(filler_count, device=coordinates.device, dtype=torch.long)
        distance_rows.append(torch.cat((ordered_distances[:real_count], (row_max.detach() + 1.0).expand(filler_count))))
        index_rows.append(torch.cat((ordered_indices[:real_count], zeros_idx)))
        valid_rows.append(torch.arange(num_neighbors, device=coordinates.device) < real_count)
    return torch.stack(distance_rows).to(coordinates.dtype), torch.stack(index_rows), torch.stack(valid_rows)


def _oracle(
    coordinate_parts: Sequence[Tensor],
    mask_parts: Sequence[Tensor],
    num_neighbors: int,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    outputs = tuple(
        _segment_oracle(coords, mask, num_neighbors, eps)
        for coords, mask in zip(coordinate_parts, mask_parts, strict=True)
    )
    distances, indices, valid = (torch.cat(parts, dim=0) for parts in zip(*outputs, strict=True))
    return distances, indices, valid


def _nested_inputs(kind: str, dtype: torch.dtype, device: torch.device, requires_grad: bool = False, variant: int = 0):
    torch.manual_seed(93 + variant)
    parts: tuple[Tensor, ...]
    masks: tuple[Tensor, ...]
    if kind == "ties":
        parts = (torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),)
        masks = (torch.ones(4, dtype=torch.bool),)
    elif kind == "rounded_norm":
        parts = (torch.tensor([[1.0, 3e-4, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),)
        masks = (torch.ones(3, dtype=torch.bool),)
    elif kind == "empty":
        parts = (torch.empty(0, 3), torch.randn(3, 3), torch.randn(2, 3))
        masks = (torch.empty(0, dtype=torch.bool), torch.zeros(3, dtype=torch.bool), torch.tensor([False, True]))
    elif kind == "coincident":
        parts, masks = (torch.zeros(3, 3),), (torch.ones(3, dtype=torch.bool),)
    else:
        lengths = (140, 5) if kind == "wide" else ((6, 4) if variant == 0 else (8, 5))
        parts = tuple(torch.randn(length, 3) * 3.0 for length in lengths)
        masks = tuple(torch.arange(length).remainder(3) != 1 for length in lengths)
    lengths = tuple(part.shape[0] for part in parts)
    batch_first = kind != "batch_last"
    coord_template = NestedTensor([torch.empty(n, 3) for n in lengths], ragged_dims=(0,), batch_first=batch_first)
    mask_template = NestedTensor([torch.empty(n, dtype=torch.bool) for n in lengths], ragged_dims=(0,))
    values = torch.cat(tuple(p.to(dtype) for p in parts), dim=0).to(device).requires_grad_(requires_grad)
    mask_values = torch.cat(masks, dim=0).to(device)
    return (
        coord_template.packed_like(values),
        mask_template.packed_like(mask_values),
        values,
        values.split(lengths),
        mask_values.split(lengths),
    )


@pytest.mark.usefixtures("compiler_cache")
class TestMaskedKNN:
    @pytest.mark.parametrize(
        ("dtype", "kind", "neighbors", "eps"),
        [
            (torch.float16, "ordinary", 4, 1e-6),
            (torch.bfloat16, "ordinary", 4, 1e-6),
            (torch.float32, "ordinary", 16, 1e-6),
            (torch.float32, "ties", 4, 1e-6),
            (torch.float32, "rounded_norm", 2, 0.0),
            (torch.float32, "empty", 5, 1e-6),
            (torch.float32, "empty", 0, 1e-6),
            (torch.float32, "wide", 129, 1e-6),
        ],
    )
    def test_nested_forward(self, cuda, dtype, kind, neighbors, eps):
        coordinates, mask, _, coord_parts, mask_parts = _nested_inputs(kind, dtype, cuda)
        distances, indices, valid = masked_knn(coordinates, mask, neighbors, eps=eps)
        expected = _oracle(coord_parts, mask_parts, neighbors, eps)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(distances.values(), expected[0], atol=atol, rtol=rtol)
        torch.testing.assert_close(indices.values(), expected[1], atol=0, rtol=0)
        torch.testing.assert_close(valid.values(), expected[2], atol=0, rtol=0)

    @pytest.mark.parametrize(
        ("dtype", "kind", "deterministic"),
        [
            (torch.float16, "ordinary", False),
            (torch.bfloat16, "ordinary", False),
            (torch.float32, "ordinary", False),
            (torch.float32, "ordinary", True),
            (torch.float32, "wide", True),
            (torch.float32, "coincident", False),
            (torch.float32, "empty", False),
            (torch.float32, "batch_last", False),
        ],
    )
    def test_nested_backward(self, cuda, dtype, kind, deterministic):
        neighbors = 129 if kind == "wide" else 5
        eps = 0.0 if kind == "coincident" else 1e-6
        coordinates, mask, values, coord_parts, mask_parts = _nested_inputs(kind, dtype, cuda, requires_grad=True)
        expected, _, _ = _oracle(coord_parts, mask_parts, neighbors, eps)
        with _deterministic_algorithms() if deterministic else nullcontext():
            distances, _, _ = masked_knn(coordinates, mask, neighbors, eps=eps)
            actual = distances.values().flatten(0, -2)
            upstream = torch.randn_like(actual)
            (gradient,) = torch.autograd.grad(actual, values, upstream, retain_graph=deterministic)
            if deterministic:
                (repeated,) = torch.autograd.grad(actual, values, upstream)
                torch.testing.assert_close(gradient, repeated, atol=0, rtol=0)
        reference = (
            torch.autograd.grad(expected, values, upstream)[0] if expected.requires_grad else torch.zeros_like(values)
        )
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(gradient, reference, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("batched", [False, True], ids=["unbatched", "batched"])
    def test_dense_inputs(self, cuda, dtype, batched):
        torch.manual_seed(42)
        coords = (torch.randn((2, 48, 3) if batched else (48, 3), device=cuda, dtype=dtype) * 4.0).requires_grad_(True)
        mask = torch.rand(coords.shape[:-1], device=cuda) > 0.15
        distances, indices, valid = masked_knn(coords, mask, 8, eps=1e-4)
        assert isinstance(distances, Tensor) and not isinstance(distances, NestedTensor)
        ref_coords = coords.detach().clone().requires_grad_(True)
        if batched:
            expected_dist, expected_idx, expected_val = (
                part.reshape(2, 48, 8) for part in _oracle(ref_coords.unbind(0), mask.unbind(0), 8, 1e-4)
            )
        else:
            expected_dist, expected_idx, expected_val = _segment_oracle(ref_coords, mask, 8, 1e-4)
        atol, rtol = _TOLERANCE[dtype]
        torch.testing.assert_close(distances, expected_dist, atol=atol, rtol=rtol)
        torch.testing.assert_close(indices, expected_idx, atol=0, rtol=0)
        torch.testing.assert_close(valid, expected_val, atol=0, rtol=0)
        upstream = torch.randn_like(distances)
        higher = dtype is torch.float32
        actual_grad = torch.autograd.grad(distances, coords, upstream, create_graph=higher)[0]
        expected_grad = torch.autograd.grad(expected_dist, ref_coords, upstream, create_graph=higher)[0]
        torch.testing.assert_close(actual_grad, expected_grad, atol=atol, rtol=rtol)
        if higher:
            tangent = torch.randn_like(coords)
            torch.testing.assert_close(
                torch.autograd.grad((actual_grad * tangent).sum(), coords)[0],
                torch.autograd.grad((expected_grad * tangent).sum(), ref_coords)[0],
                atol=atol,
                rtol=rtol,
            )

    @pytest.mark.parametrize(("points", "neighbors"), [(0, 2), (3, 0)])
    def test_empty_second_derivatives(self, cuda, points, neighbors):
        coords = torch.randn(points, 3, device=cuda, requires_grad=True)
        mask = torch.ones(points, dtype=torch.bool, device=cuda)
        distances, _, _ = masked_knn(coords, mask, neighbors)
        upstream = torch.ones_like(distances, requires_grad=True)
        (gradient,) = torch.autograd.grad(distances, coords, upstream, create_graph=True)
        hessian, mixed = torch.autograd.grad(gradient.sum(), (coords, upstream))
        torch.testing.assert_close(hessian, torch.zeros_like(coords))
        torch.testing.assert_close(mixed, torch.zeros_like(upstream))

    def test_compiled(self, cuda):
        compiled = torch.compile(masked_knn, fullgraph=True, dynamic=True)
        for variant in (0, 1):
            coordinates, mask, values, coord_parts, mask_parts = _nested_inputs(
                "ordinary", torch.float32, cuda, requires_grad=True, variant=variant
            )
            distances, indices, valid = compiled(coordinates, mask, 5, eps=1e-6)
            expected_dist, expected_idx, expected_val = _oracle(coord_parts, mask_parts, 5, 1e-6)
            torch.testing.assert_close(distances.values(), expected_dist, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(indices.values(), expected_idx, atol=0, rtol=0)
            torch.testing.assert_close(valid.values(), expected_val, atol=0, rtol=0)
            upstream = torch.randn_like(distances.values())
            torch.testing.assert_close(
                torch.autograd.grad(distances.values(), values, upstream)[0],
                torch.autograd.grad(expected_dist, values, upstream)[0],
                atol=2e-5,
                rtol=2e-5,
            )

    def test_invalid_inputs(self, cuda):
        coords = NestedTensor([torch.randn(3, 3, device=cuda)], ragged_dims=(0,))
        mask = NestedTensor([torch.ones(3, device=cuda, dtype=torch.bool)], ragged_dims=(0,))
        with pytest.raises(ValueError, match="non-negative"):
            masked_knn(coords, mask, -1)
        with pytest.raises(ValueError, match="eps"):
            masked_knn(coords, mask, 2, eps=float("nan"))
