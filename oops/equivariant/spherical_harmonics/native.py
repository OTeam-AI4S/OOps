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

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import HALF_DTYPES, zeros_with_dependency


def spherical_harmonics_vjp(
    vectors: Tensor,
    grad_harmonics: Tensor,
    max_degree: int,
    normalize: bool = True,
    normalization: str = "integral",
    eps: float = 1e-12,
) -> Tensor:
    if max_degree == 0:
        zero = zeros_with_dependency(vectors) + zeros_with_dependency(grad_harmonics).to(vectors.dtype)
        return zero.expand(vectors.shape)

    with torch.autocast(vectors.device.type, enabled=False):
        points = vectors.float() if vectors.dtype in HALF_DTYPES else vectors
        if normalize:
            length, above = _clamped_length(points, eps)
            points = points / length
        grads = [
            grad_harmonics[..., degree**2 : (degree + 1) ** 2].to(points.dtype) * _scale(degree, normalization)
            for degree in range(max_degree + 1)
        ]
        gradient = _polynomial_vjp(points, grads, max_degree)
        if normalize:
            projection = (points * gradient).sum(dim=-1, keepdim=True)
            gradient = torch.where(above, gradient - projection * points, gradient) / length
        return gradient.to(vectors.dtype)


def _spherical_harmonics_native(
    vectors: Tensor, max_degree: int, normalize: bool, normalization: str, eps: float
) -> Tensor:
    if max_degree == 0:
        constant = _scale(0, normalization)
        return (zeros_with_dependency(vectors).square() + constant).expand(*vectors.shape[:-1], 1)

    with torch.autocast(vectors.device.type, enabled=False):
        points = vectors.float() if vectors.dtype in HALF_DTYPES else vectors
        if normalize:
            length, _ = _clamped_length(points, eps)
            points = points / length
        blocks = _polynomials(points, max_degree)
        if normalization != "norm":
            blocks = [block * _scale(degree, normalization) for degree, block in enumerate(blocks)]
        return torch.cat(blocks, dim=-1).to(vectors.dtype)


def _clamped_length(points: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    # Clamp before sqrt so the backward graph never differentiates sqrt(0) below the clamp.
    radius_sq = points.square().sum(dim=-1, keepdim=True)
    eps = max(eps, 0.0)
    below = (radius_sq == 0) | (radius_sq < eps * eps)
    length = torch.where(below, 1.0, radius_sq).sqrt()
    return torch.where(below, eps, length), ~below


def _scale(degree: int, normalization: str) -> float:
    if normalization == "norm":
        return 1.0
    return math.sqrt((2 * degree + 1) / (4 * math.pi if normalization == "integral" else 1.0))


def _factors(points: Tensor, degree: int) -> tuple[float, Tensor, Tensor]:
    order_sq = torch.arange(1 - degree, degree, device=points.device, dtype=points.dtype).square()
    scale = math.sqrt((2 * degree - 1) / (2 * degree))
    return scale, ((degree - 1) ** 2 - order_sq).sqrt(), (degree**2 - order_sq).sqrt()


def _polynomials(points: Tensor, max_degree: int) -> list[Tensor]:
    x, y, z = points.split(1, dim=-1)
    blocks = [torch.ones_like(x), points]
    radius_sq = points.square().sum(dim=-1, keepdim=True)
    for degree in range(2, max_degree + 1):
        # The two extreme orders come from (z + ix)**degree; the interior uses the Legendre recurrence.
        last = blocks[-1]
        imag, real = last[..., :1], last[..., -1:]
        scale, lag_scale, divisor = _factors(points, degree)
        low = scale * (x * real + z * imag)
        high = scale * (z * real - x * imag)
        lag = lag_scale * F.pad(blocks[-2], (1, 1))
        middle = ((2 * degree - 1) * y * last - radius_sq * lag) / divisor
        blocks.append(torch.cat((low, middle, high), dim=-1))
    return blocks


def _polynomial_vjp(points: Tensor, grads: list[Tensor], max_degree: int) -> Tensor:
    if max_degree == 1:
        return grads[1]
    x, y, z = points.split(1, dim=-1)
    blocks = _polynomials(points, max_degree - 1)
    radius_sq = points.square().sum(dim=-1, keepdim=True)
    dx = dy = dz = dr2 = torch.zeros_like(x)
    for degree in range(max_degree, 1, -1):
        scale, lag_scale, divisor = _factors(points, degree)
        current = grads[degree]
        low, high = current[..., :1] * scale, current[..., -1:] * scale
        middle = current[..., 1:-1] / divisor
        last = blocks[degree - 1]
        imag, real = last[..., :1], last[..., -1:]
        dx = dx + low * real - high * imag
        dz = dz + low * imag + high * real
        linear = (2 * degree - 1) * middle
        dy = dy + (linear * last).sum(dim=-1, keepdim=True)
        lag = middle[..., 1:-1] * lag_scale[1:-1]
        dr2 = dr2 - (lag * blocks[degree - 2]).sum(dim=-1, keepdim=True)

        previous = grads[degree - 1] + y * linear
        grads[degree - 1] = torch.cat(
            (previous[..., :1] + z * low - x * high, previous[..., 1:-1], previous[..., -1:] + x * low + z * high),
            dim=-1,
        )
        if degree > 2:
            grads[degree - 2] = grads[degree - 2] - radius_sq * lag
    return grads[1] + torch.cat((dx, dy, dz), dim=-1) + 2 * points * dr2
