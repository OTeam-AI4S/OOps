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

from oops import OOpsUnsupportedError, indexed_distance, indexed_distance_with_gradient

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
TOLERANCE = {torch.float16: 1e-2, torch.bfloat16: 5e-2, torch.float32: 2e-5, torch.float64: 2e-12}


def _reference_distance(coordinates, index, minimum=0.0):
    work_dtype = torch.float64 if coordinates.dtype is torch.float64 else torch.float32
    points = coordinates.to(work_dtype)
    displacement = points.index_select(-2, index[0]) - points.index_select(-2, index[1])
    coincident = (displacement == 0).all(dim=-1)
    safe = displacement.masked_fill(coincident.unsqueeze(-1), 1.0)
    distance = torch.linalg.vector_norm(safe, dim=-1).masked_fill(coincident, 0.0)
    return distance.clamp_min(minimum).to(coordinates.dtype)


def _reference_with_gradient(coordinates, index, minimum=0.0):
    work_dtype = torch.float64 if coordinates.dtype is torch.float64 else torch.float32
    points = coordinates.to(work_dtype)
    displacement = points.index_select(-2, index[0]) - points.index_select(-2, index[1])
    raw_distance = torch.linalg.vector_norm(displacement, dim=-1)
    distance = raw_distance.clamp_min(minimum)
    positive = raw_distance > 0
    denominator = torch.where(positive, distance, 1.0)
    direction = torch.where(
        (positive & (raw_distance >= minimum)).unsqueeze(-1),
        displacement / denominator.unsqueeze(-1),
        0.0,
    )
    return distance.to(coordinates.dtype), torch.stack((direction, -direction), dim=-3).to(coordinates.dtype)


def _make_case(device, dtype, kind="contiguous", index_dtype=torch.int64):
    leading, atoms, edges = {
        "contiguous": ((), 13, 19),
        "strided": ((3,), 11, 17),
        "batched": ((2, 3), 11, 17),
        "negative": ((2, 3), 11, 17),
        "dense-edges": ((2,), 12, 1029),
    }[kind]
    generator = torch.Generator(device=device).manual_seed(74)
    coordinates = torch.randn((*leading, atoms, 6), generator=generator, device=device, dtype=dtype)[..., ::2]
    index = torch.randint(0, atoms, (2, edges * 2), generator=generator, device=device, dtype=index_dtype)[:, ::2]
    if kind != "strided":
        coordinates, index = coordinates.contiguous(), index.contiguous()
    return coordinates, index


@pytest.mark.usefixtures("compiler_cache")
class TestIndexedDistance:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
    @pytest.mark.parametrize("kind", ("contiguous", "strided", "dense-edges"))
    def test_forward_and_backward(self, device, dtype, index_dtype, kind):
        coordinates, index = _make_case(device, dtype, kind, index_dtype)
        coordinates.requires_grad_()
        reference_coordinates = coordinates.detach().clone().requires_grad_()
        with torch.autocast(device.type, enabled=dtype is not torch.float64):
            actual = indexed_distance(coordinates, index, minimum=0.25)
        expected = _reference_distance(reference_coordinates, index, minimum=0.25)
        assert actual.dtype is dtype and actual.shape == expected.shape
        tolerance = TOLERANCE[dtype]
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        upstream = torch.randn_like(actual)
        (grad_coordinates,) = torch.autograd.grad(actual, coordinates, upstream)
        (expected_grad,) = torch.autograd.grad(expected, reference_coordinates, upstream)
        torch.testing.assert_close(grad_coordinates, expected_grad, atol=tolerance, rtol=tolerance)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("kind", ("contiguous", "strided", "batched", "negative", "dense-edges"))
    def test_with_gradient(self, device, dtype, kind, logical_negative_view):
        base, raw_index = _make_case(device, dtype, kind)
        if kind == "negative":
            base = base.transpose(0, 1)
            coordinates = logical_negative_view(base).requires_grad_(dtype in (torch.float32, torch.float64))
            index = logical_negative_view(raw_index)
        else:
            coordinates = base.requires_grad_(dtype in (torch.float32, torch.float64))
            index = raw_index
        with torch.autocast(device.type, enabled=dtype is not torch.float64):
            distance, gradient = indexed_distance_with_gradient(coordinates, index, minimum=0.25)
        ref_coords = base.detach().clone().requires_grad_(coordinates.requires_grad)
        expected_distance, expected_gradient = _reference_with_gradient(ref_coords, index.resolve_neg(), minimum=0.25)
        assert distance.dtype is dtype and gradient.dtype is dtype
        tolerance = TOLERANCE[dtype]
        torch.testing.assert_close(distance, expected_distance, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(gradient, expected_gradient, atol=tolerance, rtol=tolerance)
        if coordinates.requires_grad:
            view = logical_negative_view if kind == "negative" else lambda x: x
            upstream_distance = view(torch.randn_like(distance))
            upstream_gradient = view(torch.randn_like(gradient))
            objective = (distance * upstream_distance).sum() + (gradient * upstream_gradient).sum()
            expected_objective = (expected_distance * upstream_distance).sum() + (
                expected_gradient * upstream_gradient
            ).sum()
            torch.testing.assert_close(
                torch.autograd.grad(objective, coordinates)[0],
                torch.autograd.grad(expected_objective, ref_coords)[0],
                atol=tolerance,
                rtol=tolerance,
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("minimum", (0.0, 5.0, 5.0001))
    def test_minimum_clamp(self, device, minimum):
        coordinates = torch.tensor(
            [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]], device=device, requires_grad=True
        )
        index = torch.tensor([[0, 0, 1], [1, 0, 1]], device=device)
        distance, gradient = indexed_distance_with_gradient(coordinates, index, minimum=minimum)
        expected_distance, expected_gradient = _reference_with_gradient(coordinates, index, minimum=minimum)
        torch.testing.assert_close(distance, expected_distance)
        torch.testing.assert_close(gradient, expected_gradient)
        torch.testing.assert_close(
            torch.autograd.grad(indexed_distance(coordinates, index, minimum=minimum).sum(), coordinates)[0],
            torch.autograd.grad(_reference_distance(coordinates, index, minimum=minimum).sum(), coordinates)[0],
        )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize(("coordinates_shape", "edges"), (((4, 3), 0), ((0, 3), 0), ((0, 4, 3), 3)))
    def test_empty_shapes(self, device, coordinates_shape, edges):
        coordinates = torch.zeros(coordinates_shape, device=device, requires_grad=True)
        index = torch.zeros((2, edges), device=device, dtype=torch.int64)
        distance = indexed_distance(coordinates, index)
        distance_wg, gradient = indexed_distance_with_gradient(coordinates, index)
        assert distance.shape == (*coordinates_shape[:-2], edges)
        assert distance_wg.shape == distance.shape and gradient.shape == (*coordinates_shape[:-2], 2, edges, 3)
        (grad_coordinates,) = torch.autograd.grad(distance.sum(), coordinates)
        torch.testing.assert_close(grad_coordinates, torch.zeros_like(coordinates))

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_differentiation_modes(self, device):
        coordinates, index = _make_case(device, torch.float64, "contiguous")
        tangent = torch.randn_like(coordinates)
        torch.testing.assert_close(
            torch.func.jvp(lambda c: indexed_distance(c, index, minimum=0.1), (coordinates,), (tangent,)),
            torch.func.jvp(lambda c: _reference_distance(c, index, minimum=0.1), (coordinates,), (tangent,)),
        )
        torch.testing.assert_close(
            torch.func.jvp(lambda c: indexed_distance_with_gradient(c, index, minimum=0.1), (coordinates,), (tangent,)),
            torch.func.jvp(lambda c: _reference_with_gradient(c, index, minimum=0.1), (coordinates,), (tangent,)),
        )
        actual_leaf = coordinates.detach().clone().requires_grad_()
        ref_leaf = coordinates.detach().clone().requires_grad_()
        (grad_actual,) = torch.autograd.grad(
            indexed_distance(actual_leaf, index, minimum=0.1).sum(), actual_leaf, create_graph=True
        )
        (grad_ref,) = torch.autograd.grad(
            _reference_distance(ref_leaf, index, minimum=0.1).sum(), ref_leaf, create_graph=True
        )
        torch.testing.assert_close(grad_actual, grad_ref)
        torch.testing.assert_close(
            torch.autograd.grad((grad_actual * tangent).sum(), actual_leaf)[0],
            torch.autograd.grad((grad_ref * tangent).sum(), ref_leaf)[0],
        )

    def test_compile(self, cuda):
        compiled_distance = torch.compile(indexed_distance, fullgraph=True, dynamic=True)
        compiled_with_gradient = torch.compile(indexed_distance_with_gradient, fullgraph=True, dynamic=True)
        for edges, leading in ((5, ()), (37, (2,))):
            coordinates = torch.randn((*leading, 9, 3), device=cuda, requires_grad=True)
            index = torch.randint(0, 9, (2, edges), device=cuda)
            actual = compiled_distance(coordinates, index, minimum=0.25)
            expected = _reference_distance(coordinates, index, minimum=0.25)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            distance, gradient = compiled_with_gradient(coordinates, index, minimum=0.25)
            expected_distance, expected_gradient = _reference_with_gradient(coordinates, index, minimum=0.25)
            torch.testing.assert_close(distance, expected_distance, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(gradient, expected_gradient, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(
                torch.autograd.grad(distance.sum() + gradient.sum(), coordinates)[0],
                torch.autograd.grad(expected_distance.sum() + expected_gradient.sum(), coordinates)[0],
                atol=2e-5,
                rtol=2e-5,
            )

    def test_deterministic(self, cuda, monkeypatch):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], device=cuda, requires_grad=True)
        pair = torch.tensor([[0], [1]], device=cuda)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
        with pytest.raises(OOpsUnsupportedError, match="atomics"):
            torch.autograd.grad(indexed_distance(coordinates, pair).sum(), coordinates)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
        with pytest.warns(UserWarning, match="atomics"):
            torch.autograd.grad(indexed_distance(coordinates, pair).sum(), coordinates)
