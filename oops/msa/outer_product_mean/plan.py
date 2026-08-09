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

from dataclasses import dataclass
from math import isqrt
from typing import cast

import torch
from torch import Tensor

from oops.core import select_target_profile
from oops.runtime import STANDARD_FLOAT_DTYPES, cuda_device_caps, unsupported

from .triton import supports_project_pair_outer_mean_launch
from .triton.profiles import CONTRACTION_WORKSPACE_BYTES, DENSE_FORWARD_WORKSPACE_TARGETS


@dataclass(frozen=True, slots=True)
class OuterProductMeanProblem:
    batch: int
    msa_depth: int
    tokens: int
    hidden_left: int
    hidden_right: int
    output_channels: int
    outer_dtype: torch.dtype
    projection_dtype: torch.dtype

    @classmethod
    def bind(cls, left: Tensor, right: Tensor, weight: Tensor) -> OuterProductMeanProblem:
        shape = cast(tuple[int, int, int, int], tuple(left.shape))
        return cls(*shape, right.shape[-1], weight.shape[0], left.dtype, weight.dtype)

    @property
    def pair_row_bytes(self) -> int:
        return self.batch * self.tokens * self.hidden_left * self.hidden_right * self.outer_dtype.itemsize


@dataclass(frozen=True, slots=True)
class ContractionPlan:

    problem: OuterProductMeanProblem
    pair_chunk: int
    key_chunk: int
    backward_chunk: int
    backward_key_chunk: int
    outer_precision: str
    projection_precision: str


def _make_contraction_plan(
    problem: OuterProductMeanProblem,
    *,
    device: torch.device,
    outer_precision: str,
    projection_precision: str,
) -> ContractionPlan:
    supported_dtype = problem.outer_dtype in STANDARD_FLOAT_DTYPES and problem.projection_dtype in STANDARD_FLOAT_DTYPES
    target = cuda_device_caps(device)
    profile_workspace = problem.outer_dtype is torch.bfloat16
    forward_workspace = select_target_profile(
        CONTRACTION_WORKSPACE_BYTES,
        target=target,
        profiles=DENSE_FORWARD_WORKSPACE_TARGETS if profile_workspace else (),
    )
    queries, keys = _direct_pair_chunk_shape(problem.tokens, forward_workspace, row_bytes=_forward_row_bytes(problem))
    tail_itemsize_dtype = (
        problem.outer_dtype
        if problem.outer_dtype.itemsize >= problem.projection_dtype.itemsize
        else problem.projection_dtype
    )
    if not supported_dtype or not supports_project_pair_outer_mean_launch(
        problem.batch, queries, keys, problem.hidden_left, problem.output_channels, tail_itemsize_dtype, target
    ):
        raise unsupported(
            "outer_product_mean",
            "contraction requires operands in a supported dtype and a launchable direct grid",
            outer_dtype=problem.outer_dtype,
            projection_dtype=problem.projection_dtype,
            left_shape=(problem.batch, problem.msa_depth, problem.tokens, problem.hidden_left),
            output_channels=problem.output_channels,
        )
    backward_queries, backward_keys = _direct_pair_chunk_shape(
        problem.tokens,
        CONTRACTION_WORKSPACE_BYTES,
        row_bytes=_backward_row_bytes(problem),
        balanced=True,
    )
    # The query-side FP32 gradient remains live across key tiles.
    left_row_bytes = problem.batch * problem.msa_depth * problem.hidden_left * torch.float32.itemsize
    left_rows = max(1, CONTRACTION_WORKSPACE_BYTES // max(left_row_bytes, 1))
    if backward_queries > left_rows:
        backward_queries = left_rows // 16 * 16 if left_rows >= 16 else left_rows
    return ContractionPlan(
        problem,
        queries,
        keys,
        backward_queries,
        backward_keys,
        outer_precision,
        projection_precision,
    )


def _direct_pair_chunk_shape(
    tokens: int, workspace_bytes: int, *, row_bytes: int, balanced: bool = False
) -> tuple[int, int]:
    pair_bytes = max(1, (row_bytes + tokens - 1) // tokens)
    pairs = max(1, workspace_bytes // pair_bytes)
    # Balanced tiles limit repeated sweeps of the same projection and its adjoint.
    keys = min(tokens, isqrt(pairs) if balanced else pairs)
    keys = keys // 16 * 16 if keys < tokens and keys >= 16 else keys
    queries = min(tokens, max(1, pairs // keys))
    queries = queries // 16 * 16 if queries < tokens and queries >= 16 else queries
    return queries, keys


def _forward_row_bytes(problem: OuterProductMeanProblem) -> int:
    return problem.pair_row_bytes


def _backward_row_bytes(problem: OuterProductMeanProblem) -> int:
    outer = problem.pair_row_bytes
    float_rows = problem.batch * problem.tokens * (16 * problem.output_channels + torch.float32.itemsize)
    return 3 * outer + float_rows


def _resolve_contraction_plan(
    left: Tensor,
    right: Tensor,
    weight: Tensor,
    outer_precision: str,
    projection_precision: str,
) -> ContractionPlan:
    problem = OuterProductMeanProblem.bind(left, right, weight)
    return _make_contraction_plan(
        problem,
        device=left.device,
        outer_precision=outer_precision,
        projection_precision=projection_precision,
    )
