# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math

import pytest
import torch

from oops import se3_basis


def _edges(*, seed: int, edges: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    dirs = torch.randn(edges, 3, device=device, generator=gen)
    return dirs / dirs.norm(dim=-1, keepdim=True) * (0.5 + 1.5 * torch.rand(edges, 1, device=device, generator=gen))


def _reference_harmonics(relative_positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
    unit = relative_positions / relative_positions.square().sum(dim=-1, keepdim=True).clamp_min(1e-24).sqrt()
    x, y, z = unit.unbind(-1)
    h2 = (
        1.0925484305920792 * x * z,
        1.0925484305920792 * x * y,
        0.31539156525252005 * (2 * y * y - x * x - z * z),
        1.0925484305920792 * y * z,
        0.5462742152960396 * (z * z - x * x),
    )
    return torch.full_like(x[..., None], 0.28209479177387814), 0.4886025119029199 * unit, torch.stack(h2, dim=-1)


def _reference_clebsch_gordan(h: int, d_in: int, d_out: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if (h, d_in, d_out) == (0, 0, 0):
        return torch.ones(1, 1, 1, device=device, dtype=dtype)
    eye = torch.eye(3, device=device, dtype=dtype)
    shapes = {(1, 0, 1): (3, 1, 3), (1, 1, 0): (1, 3, 3), (0, 1, 1): (3, 3, 1)}
    if (h, d_in, d_out) in shapes:
        return eye.reshape(shapes[(h, d_in, d_out)]) / math.sqrt(3.0)
    if (h, d_in, d_out) == (1, 1, 1):
        return torch.linalg.cross(eye[None, :], eye[:, None]) / math.sqrt(6.0)
    s10, s30 = 1.0 / math.sqrt(10.0), 1.0 / math.sqrt(30.0)
    rows = [
        [[0.0, 0.0, s10], [0.0, 0.0, 0.0], [s10, 0.0, 0.0]],
        [[0.0, s10, 0.0], [s10, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[-s30, 0.0, 0.0], [0.0, 2.0 * s30, 0.0], [0.0, 0.0, -s30]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, s10], [0.0, s10, 0.0]],
        [[-s10, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, s10]],
    ]
    return torch.tensor(rows, device=device, dtype=dtype).permute(2, 1, 0)


def _reference_packed_basis(
    relative_positions: torch.Tensor, *, use_pad_trick: bool, fully_fused: bool, max_degree: int = 1
) -> dict[str, torch.Tensor]:
    edge_shape, pad = relative_positions.shape[:-1], int(use_pad_trick)

    def pad_last(t: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(t, (0, pad))

    if max_degree == 0:
        scalar = relative_positions.new_full((*edge_shape, 1, 1, 1), 1 / math.sqrt(4 * math.pi))
        out = {"0,0": pad_last(scalar), "out0_fused": pad_last(scalar), "in0_fused": scalar}
        return {**out, "fully_fused": scalar} if fully_fused else out
    if max_degree == 2:
        return {"0,2": pad_last(_reference_harmonics(relative_positions)[2][..., None, None, :] / math.sqrt(5))}

    flat = relative_positions.reshape(-1, 3)
    harmonics = _reference_harmonics(flat)
    unpadded = {
        f"{i},{j}": torch.stack(
            [
                torch.einsum("nf,klf->nlk", harmonics[h], _reference_clebsch_gordan(h, i, j, flat.device, flat.dtype))
                for h in range(abs(i - j), i + j + 1)
            ],
            dim=2,
        )
        for i in range(2)
        for j in range(2)
    }
    edges = flat.shape[0]
    out0, out1 = flat.new_zeros((edges, 4, 2, 1 + pad)), flat.new_zeros((edges, 4, 4, 3 + pad))
    out0[:, 0:1, 0:1, :1], out0[:, 1:4, 1:2, :1] = unpadded["0,0"], unpadded["1,0"]
    out1[:, 0:1, 0:1, :3], out1[:, 1:4, 1:4, :3] = unpadded["0,1"], unpadded["1,1"]
    in0, in1 = flat.new_zeros((edges, 1, 2, 4)), flat.new_zeros((edges, 3, 4, 4))
    in0[:, :, 0:1, 0:1], in0[:, :, 1:2, 1:4] = unpadded["0,0"], unpadded["0,1"]
    in1[:, :, 0:1, 0:1], in1[:, :, 1:4, 1:4] = unpadded["1,0"], unpadded["1,1"]
    result = {k: pad_last(v) for k, v in unpadded.items()}
    result.update(out0_fused=out0, out1_fused=out1, in0_fused=in0, in1_fused=in1)
    if fully_fused:
        fused = flat.new_zeros((edges, 4, 6, 4))
        fused[:, 0:1, 0:1, 0:1], fused[:, 1:4, 1:2, 0:1] = unpadded["0,0"], unpadded["1,0"]
        fused[:, 0:1, 2:3, 1:4], fused[:, 1:4, 3:6, 1:4] = unpadded["0,1"], unpadded["1,1"]
        result["fully_fused"] = fused
    return {name: value.reshape(*edge_shape, *value.shape[1:]) for name, value in result.items()}


@pytest.mark.usefixtures("compiler_cache")
class TestSE3Basis:
    @pytest.mark.parametrize(
        ("device", "dtype", "max_degree", "pad", "fused", "strided"),
        [
            ("cpu", torch.float16, 1, False, True, False),
            ("cpu", torch.bfloat16, 2, True, True, True),
            ("cpu", torch.float64, 1, True, True, True),
            ("cuda", torch.float32, 1, False, False, False),
            ("cuda", torch.float16, 1, True, False, False),
            ("cuda", torch.bfloat16, 1, False, True, False),
            ("cuda", torch.bfloat16, 0, False, False, False),
            ("cuda", torch.float16, 2, False, True, True),
            ("cuda", torch.bfloat16, 2, True, True, True),
            ("cuda", torch.float64, 0, True, True, False),
            ("cuda", torch.float64, 1, True, True, False),
            ("cuda", torch.float64, 2, True, True, True),
        ],
        indirect=["device"],
    )
    def test_forward(self, device, dtype, max_degree, pad, fused, strided):
        vectors = _edges(seed=107, edges=17, device=device).to(dtype)
        if strided:
            vectors = vectors.repeat_interleave(2, -1)[..., ::2]
        actual = se3_basis(vectors, max_degree, use_pad_trick=pad, fully_fused=fused)
        expected = _reference_packed_basis(
            vectors.double(), use_pad_trick=pad, fully_fused=fused, max_degree=max_degree
        )
        assert actual.keys() == expected.keys() if max_degree < 2 else expected.keys() <= actual.keys()
        tol = 1e-12 if dtype == torch.float64 else (2e-5 if dtype == torch.float32 else 2e-3)
        for key in expected:
            assert actual[key].dtype == dtype
            torch.testing.assert_close(actual[key].double(), expected[key], atol=tol, rtol=tol)

    @pytest.mark.parametrize(
        ("device", "dtype", "max_degree", "pad", "fused", "kind"),
        [
            ("cpu", torch.float32, 0, True, True, "all"),
            ("cpu", torch.float64, 1, True, True, "all"),
            ("cpu", torch.float32, 1, False, True, "empty"),
            ("cuda", torch.float32, 1, False, False, "all"),
            ("cuda", torch.float16, 1, True, False, "all"),
            ("cuda", torch.bfloat16, 1, False, True, "subset"),
            ("cuda", torch.float32, 0, True, True, "all"),
            ("cuda", torch.float32, 2, True, True, "all"),
            ("cuda", torch.float32, 1, True, True, "empty"),
            ("cuda", torch.float32, 1, False, False, "zero"),
            ("cuda", torch.float32, 1, True, True, "strided"),
            ("cuda", torch.float64, 1, False, True, "strided"),
            ("cuda", torch.float64, 2, True, True, "all"),
        ],
        indirect=["device"],
    )
    def test_backward(self, device, dtype, max_degree, pad, fused, kind):
        vectors = _edges(seed=217, edges=0 if kind == "empty" else 17, device=device).to(dtype)
        if kind == "zero":
            vectors[0].zero_()
        vectors.requires_grad_(True)
        reference = vectors.detach().double().requires_grad_(True)
        actual = se3_basis(vectors, max_degree, use_pad_trick=pad, fully_fused=fused)
        expected = _reference_packed_basis(reference, use_pad_trick=pad, fully_fused=fused, max_degree=max_degree)
        keys = ("0,1",) if kind == "subset" else tuple(k for k in expected if k != "0,0")
        weights = {k: torch.randn_like(actual[k]) for k in keys}
        if kind == "strided":
            weights = {k: w.repeat_interleave(2, -1)[..., ::2] for k, w in weights.items()}
        grad = torch.autograd.grad(tuple(actual[k] for k in keys), vectors, tuple(weights.values()))[0]
        ref_grad = (
            torch.zeros_like(reference)
            if max_degree == 0
            else torch.autograd.grad(
                tuple(expected[k] for k in keys), reference, tuple(w.double() for w in weights.values())
            )[0]
        )
        tol = {torch.bfloat16: 8e-2, torch.float16: 2e-2, torch.float32: 2e-4, torch.float64: 1e-12}[dtype]
        assert grad.dtype == dtype
        torch.testing.assert_close(grad.double(), ref_grad, atol=tol, rtol=tol)

    def test_batched_gradients(self, cuda):
        positions = _edges(seed=101, edges=7, device=cuda).requires_grad_()
        basis = se3_basis(positions, 1, fully_fused=True)
        outputs = basis["1,1"], basis["fully_fused"]
        generator = torch.Generator(device=cuda).manual_seed(133)
        seeds = tuple(torch.randn(3, *value.shape, generator=generator, device=cuda) for value in outputs)
        expected = torch.stack(
            [torch.autograd.grad(outputs, positions, seed, retain_graph=True)[0] for seed in zip(*seeds, strict=True)]
        )
        (actual,) = torch.autograd.grad(outputs, positions, seeds, is_grads_batched=True)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", ("cpu", "cuda"), indirect=True)
    @pytest.mark.parametrize("degree", (1, 2))
    def test_mixed_derivatives(self, device, degree):
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [3e-13, -4e-13, 0.0], [1.0, -2.0, 0.5]], device=device, requires_grad=True
        )
        actual = se3_basis(positions, degree, use_pad_trick=True, fully_fused=True)
        reference = positions.detach().double().requires_grad_()
        expected = _reference_packed_basis(reference, use_pad_trick=True, fully_fused=True, max_degree=degree)
        keys = tuple(k for k in expected if k != "0,0")
        gen = torch.Generator(device=device).manual_seed(221)
        upstream = tuple(torch.randn(actual[k].shape, generator=gen, device=device, requires_grad=True) for k in keys)
        direction = torch.randn(positions.shape, generator=gen, device=device)

        def derivatives(basis, vectors, weights):
            (grad,) = torch.autograd.grad(tuple(basis[k] for k in keys), vectors, weights, create_graph=True)
            return torch.autograd.grad(grad, (vectors, *weights), direction.to(vectors.dtype))

        ref_up = tuple(g.detach().double().requires_grad_() for g in upstream)
        torch.testing.assert_close(
            derivatives(actual, positions, upstream),
            tuple(t.float() for t in derivatives(expected, reference, ref_up)),
            atol=2e-5,
            rtol=2e-4,
        )

        def loss(v: torch.Tensor) -> torch.Tensor:
            return sum(se3_basis(v, degree, use_pad_trick=True, fully_fused=True)[k].sum() for k in keys)

        def ref_loss(v: torch.Tensor) -> torch.Tensor:
            return sum(
                _reference_packed_basis(v, use_pad_trick=True, fully_fused=True, max_degree=degree)[k].sum()
                for k in keys
            )

        torch.testing.assert_close(
            torch.func.grad(loss)(positions.detach()).double(),
            torch.func.grad(ref_loss)(reference.detach()),
            atol=2e-5,
            rtol=2e-4,
        )

    def test_partial_mixed_derivatives(self, cuda):
        points = _edges(seed=163, edges=11, device=cuda).double().requires_grad_()
        actual = se3_basis(points, 1, use_pad_trick=True, fully_fused=True)
        expected = _reference_packed_basis(points, use_pad_trick=True, fully_fused=True)
        keys = "1,1", "out0_fused", "fully_fused"
        seeds = tuple(torch.ones_like(actual[k], requires_grad=k != "out0_fused") for k in keys)
        direction = points.detach().roll(1, -1)

        def derivatives(basis):
            (gradient,) = torch.autograd.grad(tuple(basis[k] for k in keys), points, seeds, create_graph=True)
            return torch.autograd.grad(gradient, (points, seeds[0], seeds[2]), direction)

        torch.testing.assert_close(derivatives(actual), derivatives(expected), rtol=1e-12, atol=1e-12)

    def test_batched_mixed_derivatives(self, cuda):
        points = _edges(seed=173, edges=7, device=cuda).double().requires_grad_()
        value = se3_basis(points, 1, use_pad_trick=True, fully_fused=True)["fully_fused"]
        seed = torch.ones_like(value, requires_grad=True)
        (gradient,) = torch.autograd.grad(value, points, seed, create_graph=True)
        directions = torch.stack((points.detach().roll(1, -1), torch.ones_like(points)))
        inputs = points, seed
        rows = [torch.autograd.grad(gradient, inputs, v, retain_graph=True) for v in directions]
        expected = tuple(torch.stack(parts) for parts in zip(*rows, strict=True))
        actual = torch.autograd.grad(gradient, inputs, directions, is_grads_batched=True)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_compiled(self, cuda):
        compiled = torch.compile(
            lambda v: se3_basis(v, 1, use_pad_trick=True, fully_fused=True), fullgraph=True, dynamic=True
        )
        for edges in (7, 19):
            vectors = _edges(seed=53 + edges, edges=edges, device=cuda).requires_grad_(True)
            reference = vectors.detach().double().requires_grad_(True)
            actual = compiled(vectors)
            expected = _reference_packed_basis(reference, use_pad_trick=True, fully_fused=True, max_degree=1)
            keys = tuple(k for k in expected if k != "0,0")
            seeds = tuple(torch.randn_like(actual[k]) for k in keys)
            for key in expected:
                torch.testing.assert_close(actual[key].double(), expected[key], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(
                torch.autograd.grad(tuple(actual[k] for k in keys), vectors, seeds)[0].double(),
                torch.autograd.grad(tuple(expected[k] for k in keys), reference, tuple(s.double() for s in seeds))[0],
                atol=2e-4,
                rtol=2e-4,
            )
