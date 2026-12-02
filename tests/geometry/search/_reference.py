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

import torch


def apply_view(tensor: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "contiguous":
        return tensor
    if layout == "strided":
        return torch.stack((tensor, tensor), dim=-1)[..., 0].transpose(0, 1)
    if layout == "negative":
        staged = torch.stack((-tensor, -tensor), dim=-1)[..., 0].transpose(0, 1)
        return torch._neg_view(staged)
    raise ValueError(f"unknown layout {layout}")


def materialize_view(tensor: torch.Tensor, layout: str) -> torch.Tensor:
    return tensor if layout == "contiguous" else tensor.transpose(0, 1).contiguous()


def fit_distances(predicted: torch.Tensor, reference: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    source = predicted - predicted[weight].mean(0)
    target = reference - reference[weight].mean(0)
    left, _, right = torch.linalg.svd(source[weight].T @ target[weight])
    correction = torch.ones(3, dtype=source.dtype)
    correction[-1] = torch.linalg.det(left @ right).sign()
    rotated = source @ ((left * correction) @ right)
    return torch.linalg.vector_norm(rotated - target, dim=-1)


def gdt_reference(
    predicted: torch.Tensor, reference: torch.Tensor, width: int = 7, iterations: int = 100
) -> torch.Tensor:
    size = len(predicted)
    lane = torch.arange(size)
    counts = []
    for cutoff in (1.0, 2.0, 4.0, 8.0):
        threshold_counts = []
        for start in (0, size - width):
            weight = (lane >= start) & (lane < start + width)
            best = 0
            for _ in range(iterations):
                inliers = fit_distances(predicted, reference, weight) < cutoff
                count = int(inliers.sum())
                best = max(best, count)
                if count < 3 or best == size or torch.equal(weight, inliers):
                    break
                weight = inliers
            threshold_counts.append(best)
        counts.append(threshold_counts)
    return torch.tensor(counts, dtype=torch.int64)


def tm_search_reference(
    predicted: torch.Tensor,
    reference: torch.Tensor,
    scale: float,
    cutoff: float | None = None,
) -> float:
    size = len(predicted)
    widths = [size]
    for divisor in (2, 4, 8, 16):
        widths.append(max(size // divisor, 4))
        if widths[-1] == 4:
            break
    else:
        widths.append(4)
    lane = torch.arange(size)
    best = 0.0
    for width in widths:
        for start in range(size - width + 1):
            weight = (lane >= start) & (lane < start + width)
            for step in range(21):
                distance = fit_distances(predicted, reference, weight)
                terms = 1.0 / (1.0 + (distance / scale).square())
                if cutoff is not None:
                    terms = terms[distance <= cutoff]
                best = max(best, float(terms.sum()))
                radius = min(max(scale, 4.5), 8.0) + (-1.0 if step == 0 else 1.0)
                while int((distance < radius).sum()) < 3:
                    radius += 0.5
                updated = distance < radius
                if step and torch.equal(updated, weight):
                    break
                weight = updated
    return best
