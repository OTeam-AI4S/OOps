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
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core import TargetDescriptor
from oops.runtime import STANDARD_FLOAT_DTYPES, cuda_device_caps, cuda_device_context, empty_contiguous

from ...spherical_harmonics.triton.backend import (
    spherical_harmonics_backward,
    spherical_harmonics_forward,
)
from ..layout import _basis_outputs
from . import packing
from .kernel import _SE3_BASIS_NORM_EPS
from .profiles import resolve_schedule
from .schedule import SE3BasisPlan, SE3BasisProblem

_SUPPORTED_CUDA_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def supports_se3_basis(relative_positions: Tensor) -> bool:
    return (
        relative_positions.is_cuda
        and relative_positions.dtype in _SUPPORTED_CUDA_DTYPES
        and relative_positions.layout is torch.strided
    )


def _allocate_basis(
    relative_positions: Tensor, max_degree: int, use_pad_trick: bool, fully_fused: bool
) -> list[Tensor]:
    leading = relative_positions.shape[:-1]
    allocate = torch.empty if statically_known_true(relative_positions.numel() > 0) else empty_contiguous
    return [
        allocate((*leading, *spec.shape), device=relative_positions.device, dtype=relative_positions.dtype)
        for spec in _basis_outputs(max_degree, use_pad_trick, fully_fused)
    ]


def _forward(relative_positions: Tensor, max_degree: int, use_pad_trick: bool, fully_fused: bool) -> list[Tensor]:
    with cuda_device_context(relative_positions.device):
        basis = _allocate_basis(relative_positions, max_degree, use_pad_trick, fully_fused)
        edges = relative_positions.numel() // 3
        if edges == 0:
            return basis
        target = cuda_device_caps(relative_positions.device)
        plan = _prepare_se3_basis(relative_positions, max_degree, use_pad_trick, fully_fused, target=target)
        work_dtype = torch.float64 if relative_positions.dtype == torch.float64 else torch.float32
        harmonics = spherical_harmonics_forward(
            relative_positions,
            2 * max_degree,
            True,
            "integral",
            _SE3_BASIS_NORM_EPS,
            plan=plan.spherical_plan,
            output_dtype=work_dtype,
        )
        packing._launch_pack_basis(
            harmonics.view(edges, -1),
            basis,
            max_degree,
            use_pad_trick,
            fully_fused,
            plan.config,
        )
        return basis


def _backward(
    grad_basis: list[Tensor | None],
    relative_positions: Tensor,
    plan: SE3BasisPlan,
    edge_shape: tuple[int, ...],
) -> Tensor:
    problem = plan.problem
    grad_harmonics = packing._harmonic_cotangents(
        grad_basis,
        relative_positions,
        problem.max_degree,
        problem.fully_fused,
        edge_shape,
        plan.config,
    )
    return spherical_harmonics_backward(
        grad_harmonics.view(*relative_positions.shape[:-1], grad_harmonics.shape[-1]),
        relative_positions,
        2 * problem.max_degree,
        True,
        "integral",
        _SE3_BASIS_NORM_EPS,
        plan.spherical_plan,
    )


def _prepare_se3_basis(
    relative_positions: Tensor,
    max_degree: int,
    use_pad_trick: bool,
    fully_fused: bool,
    *,
    target: TargetDescriptor | None = None,
) -> SE3BasisPlan:
    problem = SE3BasisProblem(
        relative_positions.numel() // 3,
        max_degree,
        use_pad_trick,
        fully_fused,
        relative_positions.dtype,
    )
    return resolve_schedule(target).resolve(problem)
