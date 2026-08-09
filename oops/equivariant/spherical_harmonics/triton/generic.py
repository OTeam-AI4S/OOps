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

from functools import lru_cache

import torch
from torch import Tensor

from oops.runtime import STANDARD_FLOAT_DTYPES, can_collapse_as_view, cuda_device_context, empty_contiguous
from oops.runtime.cuda import launch_program_tiles

from . import kernel
from .profiles import SPHERICAL_HARMONICS_SCHEDULE
from .schedule import SphericalHarmonicsPlan, SphericalHarmonicsProblem

_SPHERICAL_HARMONICS_NORMALIZATIONS = {"integral": 0, "component": 1, "norm": 2}
_SUPPORTED_CUDA_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def _spherical_harmonics_backward(
    upstream: Tensor,
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
    plan: SphericalHarmonicsPlan,
) -> Tensor:
    r"""Return the vector VJP for the supplied harmonics plan.

    vectors is strided CUDA storage shaped (..., 3).
    upstream has shape (..., (lmax + 1)**2) and activation, float32, or float64 dtype.
    The plan describes these vectors. The result has the vectors' shape and dtype;
    inputs are not mutated.
    """
    with cuda_device_context(vectors.device):
        num_vectors = int(vectors.numel() // 3)
        if num_vectors == 0:
            return empty_contiguous(vectors.shape, device=vectors.device, dtype=vectors.dtype)
        double = vectors.dtype == torch.float64
        grad_vectors = torch.empty_like(vectors, memory_format=torch.contiguous_format)
        vectors, strides, row_shape, row_strides = _prepare_rows(vectors, num_vectors)
        upstream, grad_strides, grad_row_shape, grad_row_strides = _prepare_rows(upstream, num_vectors)
        launch_program_tiles(
            kernel._spherical_harmonics_backward,
            plan.programs,
            vectors,
            upstream,
            grad_vectors,
            num_vectors,
            *(grad_strides if grad_strides is not None else (plan.coeffs, 1)),
            lmax,
            normalize,
            _SPHERICAL_HARMONICS_NORMALIZATIONS[normalization],
            eps,
            plan.block_vectors,
            strides,
            vectors.is_neg(),
            row_shape,
            row_strides,
            upstream.is_neg(),
            grad_row_shape,
            grad_row_strides,
            double,
            num_warps=plan.num_warps,
        )
        return grad_vectors


def supports_spherical_harmonics(vectors: Tensor, lmax: int, *, normalization: str) -> bool:
    return (
        vectors.is_cuda
        and vectors.dtype in _SUPPORTED_CUDA_DTYPES
        and vectors.dim() >= 1
        and vectors.shape[-1] == 3
        and vectors.layout is torch.strided
        and lmax >= 0
        and normalization in _SPHERICAL_HARMONICS_NORMALIZATIONS
    )


def prepare_spherical_harmonics(vectors: Tensor, lmax: int, *, normalization: str) -> SphericalHarmonicsPlan | None:
    if not supports_spherical_harmonics(vectors, lmax, normalization=normalization):
        return None
    return _prepared_spherical_harmonics_plan(vectors.numel() // 3, lmax, vectors.dtype)


def _prepare_rows(value: Tensor, rows: int) -> tuple[Tensor, tuple[int, int] | None, tuple[int, ...], tuple[int, ...]]:
    if value.is_contiguous():
        return value, None, (), ()
    if can_collapse_as_view(value, 0, value.ndim - 1):
        flat = value.reshape(rows, value.shape[-1])
        return flat, (flat.stride(0), flat.stride(1)), (), ()
    return value, (0, value.stride(-1)), value.shape[:-1], value.stride()[:-1]


@lru_cache(maxsize=1024)
def _prepared_spherical_harmonics_plan(
    num_vectors: int,
    lmax: int,
    dtype: torch.dtype,
) -> SphericalHarmonicsPlan:
    return SPHERICAL_HARMONICS_SCHEDULE.resolve(SphericalHarmonicsProblem(num_vectors, lmax, dtype))


def _spherical_harmonics_forward_impl(
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
    *,
    plan: SphericalHarmonicsPlan | None = None,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    with cuda_device_context(vectors.device):
        num_vectors = int(vectors.numel() // 3)
        dtype = vectors.dtype if output_dtype is None else output_dtype
        double = vectors.dtype == torch.float64 or dtype == torch.float64
        if plan is None:
            plan = SPHERICAL_HARMONICS_SCHEDULE.resolve(SphericalHarmonicsProblem(num_vectors, lmax, dtype))
        shape = (*vectors.shape[:-1], plan.coeffs)
        if num_vectors == 0:
            return empty_contiguous(shape, device=vectors.device, dtype=dtype)
        out = torch.empty(shape, device=vectors.device, dtype=dtype)
        # The degree-zero fill has no coordinate dependence.
        strides: tuple[int, int] | None = (0, 0)
        row_shape: tuple[int, ...] = ()
        row_strides: tuple[int, ...] = ()
        if lmax:
            vectors, strides, row_shape, row_strides = _prepare_rows(vectors, num_vectors)
        launch_program_tiles(
            kernel._spherical_harmonics_forward,
            plan.programs,
            vectors,
            out,
            num_vectors,
            lmax,
            normalize,
            _SPHERICAL_HARMONICS_NORMALIZATIONS[normalization],
            eps,
            plan.block_vectors,
            strides,
            vectors.is_neg(),
            row_shape,
            row_strides,
            double,
            num_warps=plan.num_warps,
        )
        return out


def _spherical_harmonics_backward_impl(
    upstream: Tensor,
    vectors: Tensor,
    lmax: int,
    normalize: bool,
    normalization: str,
    eps: float,
) -> Tensor:
    problem = SphericalHarmonicsProblem(vectors.numel() // 3, lmax, vectors.dtype)
    plan = SPHERICAL_HARMONICS_SCHEDULE.resolve(problem)
    return _spherical_harmonics_backward(
        upstream,
        vectors,
        lmax,
        normalize,
        normalization,
        eps,
        plan,
    )
