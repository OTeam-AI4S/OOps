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

from oops import OOpsUnsupportedError, indexed_signed_dihedral, indexed_signed_dihedral_with_gradient

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
TOLERANCE = {torch.float16: 2e-2, torch.bfloat16: 6e-2, torch.float32: 3e-5, torch.float64: 1e-11}


def _reference_dihedral(coordinates, index, eps=1e-8):
    work_dtype = torch.float64 if coordinates.dtype is torch.float64 else torch.float32
    points = [coordinates.to(work_dtype).index_select(-2, row) for row in index]
    middle = points[2] - points[1]
    axis = middle / (middle.square().sum(dim=-1, keepdim=True) + eps).sqrt()
    first = points[0] - points[1]
    last = points[3] - points[2]
    first_plane = first - (first * axis).sum(dim=-1, keepdim=True) * axis
    last_plane = last - (last * axis).sum(dim=-1, keepdim=True) * axis
    cosine = (first_plane * last_plane).sum(dim=-1)
    sine = (torch.linalg.cross(axis, first_plane, dim=-1) * last_plane).sum(dim=-1)
    return torch.atan2(sine, cosine).to(coordinates.dtype)


def _reference_with_gradient(coordinates, index, eps=1e-8):
    work_dtype = torch.float64 if coordinates.dtype is torch.float64 else torch.float32
    points = [coordinates.to(work_dtype).index_select(-2, row) for row in index]
    first = points[0] - points[1]
    middle = points[2] - points[1]
    last = points[3] - points[2]
    middle_norm = (middle.square().sum(dim=-1, keepdim=True) + eps).sqrt()
    axis = middle / middle_norm
    first_dot = (first * axis).sum(dim=-1, keepdim=True)
    last_dot = (last * axis).sum(dim=-1, keepdim=True)
    first_plane = first - first_dot * axis
    last_plane = last - last_dot * axis
    cosine = (first_plane * last_plane).sum(dim=-1, keepdim=True)
    sine = (torch.linalg.cross(axis, first_plane, dim=-1) * last_plane).sum(dim=-1, keepdim=True)
    denominator = cosine.square() + sine.square()
    cosine_gradient = -sine / denominator
    sine_gradient = cosine / denominator
    first_plane_gradient = cosine_gradient * last_plane + sine_gradient * torch.linalg.cross(last_plane, axis, dim=-1)
    last_plane_gradient = cosine_gradient * first_plane + sine_gradient * torch.linalg.cross(axis, first_plane, dim=-1)
    axis_gradient = sine_gradient * torch.linalg.cross(first_plane, last_plane, dim=-1)
    first_axis_gradient = (first_plane_gradient * axis).sum(dim=-1, keepdim=True)
    last_axis_gradient = (last_plane_gradient * axis).sum(dim=-1, keepdim=True)
    axis_gradient = (
        axis_gradient
        - first_dot * first_plane_gradient
        - first_axis_gradient * first
        - last_dot * last_plane_gradient
        - last_axis_gradient * last
    )
    gradient_first = first_plane_gradient - first_axis_gradient * axis
    gradient_last = last_plane_gradient - last_axis_gradient * axis
    gradient_middle = (axis_gradient - (axis_gradient * axis).sum(dim=-1, keepdim=True) * axis) / middle_norm
    gradient_second = -gradient_first - gradient_middle
    gradient_third = gradient_middle - gradient_last
    angle = torch.atan2(sine.squeeze(-1), cosine.squeeze(-1)).to(coordinates.dtype)
    gradient = torch.stack((gradient_first, gradient_second, gradient_third, gradient_last), dim=-3)
    return angle, gradient.to(coordinates.dtype)


def _make_case(device, dtype, kind="contiguous", index_dtype=torch.int64):
    leading, atoms, edges = {
        "contiguous": ((), 15, 19),
        "strided": ((3,), 13, 17),
        "batched": ((2, 3), 13, 17),
        "negative": ((2, 3), 13, 17),
        "dense-edges": ((2,), 16, 1029),
    }[kind]
    generator = torch.Generator(device=device).manual_seed(74)
    step = torch.arange(atoms, device=device, dtype=torch.float64) * 1.1
    helix = torch.stack((torch.cos(step), torch.sin(step), step * 0.7), dim=-1)
    noise = 0.05 * torch.randn((*leading, atoms, 3), generator=generator, device=device, dtype=torch.float64)
    padded = torch.repeat_interleave((helix + noise).to(dtype), 2, dim=-1)
    coordinates = padded[..., ::2]
    base = torch.randint(0, atoms - 3, (edges * 2,), generator=generator, device=device, dtype=index_dtype)
    index = torch.stack((base, base + 1, base + 2, base + 3), dim=0)[:, ::2]
    if kind != "strided":
        coordinates, index = coordinates.contiguous(), index.contiguous()
    return coordinates, index


@pytest.mark.usefixtures("compiler_cache")
class TestIndexedSignedDihedral:
    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
    @pytest.mark.parametrize("kind", ("contiguous", "strided", "dense-edges"))
    def test_forward_and_backward(self, device, dtype, index_dtype, kind):
        coordinates, index = _make_case(device, dtype, kind, index_dtype)
        coordinates.requires_grad_()
        reference_coordinates = coordinates.detach().clone().requires_grad_()
        with torch.autocast(device.type, enabled=dtype is not torch.float64):
            actual = indexed_signed_dihedral(coordinates, index, eps=1e-6)
        expected = _reference_dihedral(reference_coordinates, index, eps=1e-6)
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
            angle, gradient = indexed_signed_dihedral_with_gradient(coordinates, index, eps=1e-6)
        ref_coords = base.detach().clone().requires_grad_(coordinates.requires_grad)
        expected_angle, expected_gradient = _reference_with_gradient(ref_coords, index.resolve_neg(), eps=1e-6)
        assert angle.dtype is dtype and gradient.dtype is dtype
        tolerance = TOLERANCE[dtype]
        torch.testing.assert_close(angle, expected_angle, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(gradient, expected_gradient, atol=tolerance, rtol=tolerance)
        if coordinates.requires_grad:
            view = logical_negative_view if kind == "negative" else lambda x: x
            upstream_angle = view(torch.randn_like(angle))
            upstream_gradient = view(torch.randn_like(gradient))
            objective = (angle * upstream_angle).sum() + (gradient * upstream_gradient).sum()
            expected_objective = (expected_angle * upstream_angle).sum() + (expected_gradient * upstream_gradient).sum()
            torch.testing.assert_close(
                torch.autograd.grad(objective, coordinates)[0],
                torch.autograd.grad(expected_objective, ref_coords)[0],
                atol=5e-5 if dtype is torch.float32 else tolerance,
                rtol=5e-5 if dtype is torch.float32 else tolerance,
            )

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_degenerate_cases(self, device):
        coordinates = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device=device)
        index = torch.tensor([[0, 0], [1, 1], [2, 1], [3, 2]], device=device)
        angle, gradient = indexed_signed_dihedral_with_gradient(coordinates, index, eps=1e-8)
        expected_angle, expected_gradient = _reference_with_gradient(coordinates, index, eps=1e-8)
        assert torch.isfinite(angle).all() and torch.isnan(gradient[:, 1]).all()
        torch.testing.assert_close(angle, expected_angle)
        torch.testing.assert_close(gradient, expected_gradient, equal_nan=True)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize(("coordinates_shape", "edges"), (((4, 3), 0), ((0, 3), 0), ((0, 4, 3), 3), ((2, 4, 3), 3)))
    def test_empty_shapes(self, device, coordinates_shape, edges):
        coordinates = torch.zeros(coordinates_shape, device=device, requires_grad=True)
        index = torch.zeros((4, edges), device=device, dtype=torch.int64)
        angle = indexed_signed_dihedral(coordinates, index)
        angle_wg, gradient = indexed_signed_dihedral_with_gradient(coordinates, index)
        assert angle.shape == (*coordinates_shape[:-2], edges)
        assert angle_wg.shape == angle.shape and gradient.shape == (*coordinates_shape[:-2], 4, edges, 3)
        (grad_coordinates,) = torch.autograd.grad(angle.sum(), coordinates)
        assert torch.isfinite(grad_coordinates).all()
        torch.testing.assert_close(grad_coordinates, torch.zeros_like(coordinates))

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    def test_differentiation_modes(self, device):
        coordinates, index = _make_case(device, torch.float64, "contiguous")
        tangent = torch.randn_like(coordinates)
        torch.testing.assert_close(
            torch.func.jvp(lambda c: indexed_signed_dihedral(c, index, eps=1e-6), (coordinates,), (tangent,)),
            torch.func.jvp(lambda c: _reference_dihedral(c, index, eps=1e-6), (coordinates,), (tangent,)),
        )
        torch.testing.assert_close(
            torch.func.jvp(
                lambda c: indexed_signed_dihedral_with_gradient(c, index, eps=1e-6), (coordinates,), (tangent,)
            ),
            torch.func.jvp(lambda c: _reference_with_gradient(c, index, eps=1e-6), (coordinates,), (tangent,)),
        )
        actual_leaf = coordinates.detach().clone().requires_grad_()
        ref_leaf = coordinates.detach().clone().requires_grad_()
        (grad_actual,) = torch.autograd.grad(
            indexed_signed_dihedral(actual_leaf, index, eps=1e-6).sum(), actual_leaf, create_graph=True
        )
        (grad_ref,) = torch.autograd.grad(
            _reference_dihedral(ref_leaf, index, eps=1e-6).sum(), ref_leaf, create_graph=True
        )
        torch.testing.assert_close(grad_actual, grad_ref)
        torch.testing.assert_close(
            torch.autograd.grad((grad_actual * tangent).sum(), actual_leaf)[0],
            torch.autograd.grad((grad_ref * tangent).sum(), ref_leaf)[0],
        )

    def test_compile(self, cuda):
        compiled_dihedral = torch.compile(indexed_signed_dihedral, fullgraph=True, dynamic=True)
        compiled_with_gradient = torch.compile(indexed_signed_dihedral_with_gradient, fullgraph=True, dynamic=True)
        for kind in ("contiguous", "strided"):
            coordinates, index = _make_case(cuda, torch.float32, kind)
            coordinates.requires_grad_()
            actual = compiled_dihedral(coordinates, index, eps=1e-6)
            expected = _reference_dihedral(coordinates, index, eps=1e-6)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
            angle, gradient = compiled_with_gradient(coordinates, index, eps=1e-6)
            expected_angle, expected_gradient = _reference_with_gradient(coordinates, index, eps=1e-6)
            torch.testing.assert_close(angle, expected_angle, atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(gradient, expected_gradient, atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(
                torch.autograd.grad(angle.sum() + gradient.sum(), coordinates)[0],
                torch.autograd.grad(expected_angle.sum() + expected_gradient.sum(), coordinates)[0],
                atol=5e-5,
                rtol=5e-5,
            )

    def test_deterministic(self, cuda, monkeypatch):
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        coordinates = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            device=cuda,
            requires_grad=True,
        )
        quad = torch.tensor([[0], [1], [2], [3]], device=cuda)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)
        with pytest.raises(OOpsUnsupportedError, match="atomics"):
            torch.autograd.grad(indexed_signed_dihedral(coordinates, quad).sum(), coordinates)

        monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: True)
        with pytest.warns(UserWarning, match="atomics"):
            torch.autograd.grad(indexed_signed_dihedral(coordinates, quad).sum(), coordinates)
