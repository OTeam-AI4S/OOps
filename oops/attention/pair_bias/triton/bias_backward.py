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

from oops.core import TargetDescriptor
from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_YZ, HALF_DTYPES

from ...flash.triton import DEFAULT_BIAS_BACKWARD, AttentionBiasBackward, AttentionProblem, SharedBiasLaunch


def _pair_bias_backward(target: TargetDescriptor, query: Tensor, bias: Tensor | None) -> AttentionBiasBackward:
    if (
        target.architecture == "sm80"
        and query.dtype is torch.float32
        and query.ndim == 5
        and 32 < query.shape[-1] <= 64
        and bias is not None
        and bias.shape[-2] > 1
        and bias.shape[-1] > 1
        and bias.stride(-1) == 1
        and bias.stride(-2) > 1
    ):
        return _SM80_DIRECT
    if target.architecture == "sm89":
        return _ADA
    if target.architecture == "sm90":
        return _HOPPER
    return DEFAULT_BIAS_BACKWARD


def _stage_shared(
    problem: AttentionProblem, dtype: torch.dtype, target: TargetDescriptor, batch_heads: int
) -> SharedBiasLaunch | None:
    block_query, block_key = 64, 32
    if (
        dtype not in HALF_DTYPES
        or problem.head_size not in (32, 64)
        or problem.num_groups <= 1
        or problem.mask_strides[1] != 0
        or problem.query_length < block_query
        or problem.key_length < block_key
    ):
        return None
    queries = _ceil_div(problem.query_length, block_query)
    keys = _ceil_div(problem.key_length, block_key)
    if max(queries, keys) > CUDA_MAX_GRID_YZ:
        return None
    multiprocessors = target.resources.multiprocessor_count
    if multiprocessors is None or batch_heads * queries * keys < multiprocessors:
        return None
    return SharedBiasLaunch((batch_heads, queries, keys), block_query, block_key, num_stages=2)


_SM80_DIRECT = AttentionBiasBackward(transpose_shared=False)
_ADA = AttentionBiasBackward(write_with_query=False, transpose_shared=False)
_HOPPER = AttentionBiasBackward(stage_shared=_stage_shared)
