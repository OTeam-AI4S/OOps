# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import cast

import torch
from torch import Tensor

from oops.core import select_target_profile
from oops.runtime import STANDARD_FLOAT_DTYPES, cuda_device_caps, unsupported

from .triton import supports_project_pair_outer_mean_launch
from .triton.profiles import CAST_WORKSPACE_TARGETS, CONTRACTION_WORKSPACE_BYTES, DENSE_FORWARD_WORKSPACE_TARGETS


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
    cast_workspace: int
    outer_precision: str
    projection_precision: str

    def backward_tiles(self, *, cast_right: bool) -> tuple[int, int]:
        problem = self.problem
        if self.cast_workspace and cast_right and problem.outer_dtype is not torch.float32:
            # The final right-gradient cast runs after the pair and left-gradient
            # tiles are gone. Budget half of its storage for each live tile.
            right_rows = problem.batch * problem.msa_depth * problem.tokens
            cast_bytes = right_rows * problem.hidden_right * problem.outer_dtype.itemsize
            budget = min(cast_bytes // 2, self.cast_workspace)
            left_row = problem.batch * problem.msa_depth * problem.hidden_left * torch.float32.itemsize
            # The outer product and its adjoint never coexist. Both share the
            # same compact projected gradient and count.
            pair = problem.pair_row_bytes // problem.tokens + problem.batch * (
                problem.output_channels * problem.projection_dtype.itemsize + torch.float32.itemsize
            )
            side = min(problem.tokens, budget // left_row, isqrt(budget // pair))
            if side < problem.tokens:
                side = side // 16 * 16
            if side > max(self.backward_chunk, self.backward_key_chunk):
                return side, side
        return self.backward_chunk, self.backward_key_chunk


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
        select_target_profile(0, target=target, profiles=CAST_WORKSPACE_TARGETS),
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
    # Align complete backward panels to the pair projection and weight reduction tiles.
    alignment = 64 if balanced and keys >= 64 else 16
    keys = keys // alignment * alignment if alignment <= keys < tokens else keys
    queries = min(tokens, max(1, pairs // keys))
    queries = queries // alignment * alignment if alignment <= queries < tokens else queries
    return queries, keys


def _forward_row_bytes(problem: OuterProductMeanProblem) -> int:
    return problem.pair_row_bytes


def _backward_row_bytes(problem: OuterProductMeanProblem) -> int:
    # The recomputed outer product is released before its adjoint. Allow for the
    # FP32 numerator, projected and upstream gradients, count and count gradient.
    channel_bytes = torch.float32.itemsize + 2 * problem.projection_dtype.itemsize
    pair_bytes = problem.output_channels * channel_bytes + 2 * torch.float32.itemsize
    return problem.pair_row_bytes + problem.batch * problem.tokens * pair_bytes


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
