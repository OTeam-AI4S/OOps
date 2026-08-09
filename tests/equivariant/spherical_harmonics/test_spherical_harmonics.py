# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import pytest
import torch

from oops import spherical_harmonics


def _reference(
    vectors: torch.Tensor, lmax: int, *, normalize: bool = True, normalization: str = "integral", eps: float = 1e-12
) -> torch.Tensor:
    x, y, z = vectors.unbind(-1)
    if normalize:
        inv = torch.linalg.vector_norm(vectors, dim=-1).clamp_min(eps).reciprocal()
        x, y, z = x * inv, y * inv, z * inv
    if normalization == "component":
        scale = [math.sqrt(4.0 * math.pi)] * (lmax + 1)
    elif normalization == "norm":
        scale = [math.sqrt(4.0 * math.pi / (2 * d + 1)) for d in range(lmax + 1)]
    else:
        scale = [1.0] * (lmax + 1)

    values = [torch.full_like(x, 0.28209479177387814 * scale[0])]
    if lmax >= 1:
        values += [0.4886025119029199 * scale[1] * c for c in (x, y, z)]
    if lmax >= 2:
        s2 = scale[2]
        values += [
            1.0925484305920792 * s2 * x * z,
            1.0925484305920792 * s2 * x * y,
            0.31539156525252005 * s2 * (2.0 * y * y - x * x - z * z),
            1.0925484305920792 * s2 * y * z,
            0.5462742152960396 * s2 * (z * z - x * x),
        ]
    if lmax >= 3:
        r2, c3 = x.square() + y.square() + z.square(), scale[3] * math.sqrt(7 / (4 * math.pi))
        lin, quad, cub = (15 * y.square() - 3 * r2) / math.sqrt(24), 15 * y / math.sqrt(60), 15 / math.sqrt(360)
        terms = (
            cub * (3 * z.square() - x.square()) * x,
            quad * 2 * x * z,
            lin * x,
            (5 * y.square() - 3 * r2) * y / 2,
            lin * z,
            quad * (z.square() - x.square()),
            cub * (z.square() - 3 * x.square()) * z,
        )
        values += [c3 * v for v in terms]
    return torch.stack(values, -1)


def _run(vectors, max_degree, normalize, normalization, eps, return_list):
    out = spherical_harmonics(
        vectors,
        max_degree=max_degree,
        normalize=normalize,
        normalization=normalization,
        eps=eps,
        return_list=return_list,
    )
    return torch.cat(out, -1) if return_list else out


@pytest.mark.usefixtures("compiler_cache")
class TestSphericalHarmonics:
    @pytest.mark.parametrize(
        ("dtype", "max_degree", "normalization", "return_list", "zero"),
        [
            (torch.float32, 0, "integral", False, False),
            (torch.float16, 2, "component", False, False),
            (torch.bfloat16, 1, "norm", True, False),
            (torch.float32, 3, "norm", True, False),
            (torch.float32, 2, "integral", True, True),
            (torch.float64, 0, "norm", False, False),
            (torch.float64, 3, "integral", True, False),
        ],
    )
    def test_forward(self, cuda, dtype, max_degree, normalization, return_list, zero):
        torch.manual_seed(731)
        vectors = torch.zeros(17, 3, device=cuda, dtype=dtype) if zero else torch.randn(17, 3, device=cuda, dtype=dtype)
        actual = _run(vectors, max_degree, True, normalization, 1e-12, return_list)
        tol = {torch.float64: 1e-12, torch.float32: 1e-6, torch.float16: 2e-3, torch.bfloat16: 8e-3}[dtype]
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.double(), _reference(vectors.double(), max_degree, normalization=normalization), atol=tol, rtol=tol
        )

    @pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
    @pytest.mark.parametrize(
        ("dtype", "max_degree", "normalize", "normalization", "return_list", "layout"),
        [
            (torch.float32, 0, True, "integral", False, "contiguous"),
            (torch.float16, 1, True, "integral", False, "contiguous"),
            (torch.bfloat16, 2, True, "component", True, "contiguous"),
            (torch.float32, 3, True, "integral", True, "expanded"),
            (torch.float32, 2, False, "component", False, "contiguous"),
            (torch.float32, 2, False, "norm", False, "strided"),
            (torch.float32, 2, True, "norm", False, "single"),
            (torch.float64, 2, True, "norm", False, "strided"),
            (torch.float64, 3, True, "component", True, "batched"),
        ],
    )
    def test_backward(self, device, dtype, max_degree, normalize, normalization, return_list, layout):
        base = torch.tensor([[0.4, -0.3, 0.5], [1.0, 2.0, -1.0], [-0.5, 0.25, 0.75]], device=device, dtype=dtype)
        views = {
            "single": base[0],
            "strided": base.repeat_interleave(2, dim=0)[1::2],
            "expanded": base[:1].expand(5, 3),
            "batched": base.expand(2, 3, 3).transpose(0, 1),
        }
        vectors = views.get(layout, base).requires_grad_(True)
        reference = vectors.detach().double().requires_grad_(True)
        actual = _run(vectors, max_degree, normalize, normalization, 1e-4, return_list)
        expected = _reference(reference, max_degree, normalize=normalize, normalization=normalization, eps=1e-4)
        upstream = torch.randn_like(actual)
        grad = torch.autograd.grad(actual, vectors, upstream)[0]
        ref_grad = (
            torch.autograd.grad(expected, reference, upstream.double())[0]
            if expected.requires_grad
            else torch.zeros_like(reference)
        )
        tol = {torch.bfloat16: 3e-2, torch.float16: 8e-3, torch.float32: 2e-5, torch.float64: 1e-12}[dtype]
        torch.testing.assert_close(actual.double(), expected, atol=tol, rtol=tol)
        torch.testing.assert_close(grad.double(), ref_grad, atol=tol, rtol=tol)

    @pytest.mark.parametrize(
        ("device", "dtype"), [("cpu", torch.float64), ("cuda", torch.float32)], indirect=["device"]
    )
    def test_mixed_derivatives(self, device, dtype):
        vectors = torch.tensor(
            [[0.0, 0.0, 0.0], [0.3, -0.4, 0.0], [2.0, -0.7, 0.5]], device=device, dtype=dtype, requires_grad=True
        )
        output = spherical_harmonics(vectors, 3, eps=1.0)
        reference = vectors.detach().double().requires_grad_()
        normed = torch.cat((reference[:2], torch.nn.functional.normalize(reference[2:], dim=-1)))
        expected = _reference(normed, 3, normalize=False)
        seed = torch.randn_like(output, requires_grad=True)
        target = seed.detach().double().requires_grad_()
        grad = torch.autograd.grad(output, vectors, seed, create_graph=True)[0]
        ref_grad = torch.autograd.grad(expected, reference, target, create_graph=True)[0]
        direction = torch.randn_like(vectors)
        torch.testing.assert_close(
            tuple(t.double() for t in torch.autograd.grad(grad, (vectors, seed), direction)),
            torch.autograd.grad(ref_grad, (reference, target), direction.double()),
            atol=2e-5,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            torch.func.grad(lambda v: spherical_harmonics(v, 3, eps=1.0).sum())(vectors.detach()).double(),
            torch.func.grad(lambda v: _reference(v, 3, eps=1.0).sum())(reference.detach()),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_broadcast_mixed_derivatives(self, cuda):
        points = torch.tensor([[0.5, -1.0, 1.5], [2.0, 0.25, -0.5]], dtype=torch.float64)
        weights = torch.linspace(-1, 1, 81, dtype=points.dtype)

        def derivatives(device):
            vectors = points.to(device).expand(3, -1, -1).transpose(0, 1).requires_grad_()
            seed = weights.to(device).expand(2, 3, -1).requires_grad_()
            values = spherical_harmonics(vectors, 8, normalization="norm")
            (gradient,) = torch.autograd.grad(values, vectors, seed, create_graph=True)
            return torch.autograd.grad(gradient, (vectors, seed), torch.ones_like(vectors))

        torch.testing.assert_close(
            tuple(t.cpu() for t in derivatives(cuda)), derivatives("cpu"), rtol=1e-12, atol=1e-12
        )

    def test_compiled(self, cuda):
        compiled = torch.compile(_run, fullgraph=True, dynamic=True)
        for elements in (11, 23):
            vectors = (0.5 + torch.randn(elements, 3, device=cuda)).requires_grad_(True)
            ref = vectors.detach().double().requires_grad_(True)
            actual = compiled(vectors, 2, True, "integral", 1e-4, False)
            expected = _reference(ref, 2, normalization="integral", eps=1e-4)
            upstream = torch.randn_like(actual)
            torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(
                torch.autograd.grad(actual, vectors, upstream)[0].double(),
                torch.autograd.grad(expected, ref, upstream.double())[0],
                atol=2e-5,
                rtol=2e-5,
            )
