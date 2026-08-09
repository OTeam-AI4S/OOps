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

from math import prod

import torch
from torch import Tensor

from oops.core._math import _ceil_div
from oops.runtime import cuda_device_context, empty_contiguous
from oops.runtime.cuda import launch_program_tiles

from ..precision import _prepare_factorized_linear_operand, _require_factorized_linear_native_matmul_state
from . import kernel
from .problem_generic import (
    _bind_problem,
    _cached_factorized_plans,
    _pair_weight_layout_code,
    _require_problem,
    _resolve_plan,
)
from .schedule import (
    FactorizedLinearPlan,
    SegmentedFactorizedLinearExecutionPlan,
    SegmentedFactorizedLinearPhase,
    _pair_tile_shape,
)


def eager_factorized_linear(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
    plans: tuple[FactorizedLinearPlan, FactorizedLinearPlan] | None = None,
) -> Tensor:
    return _run_factorized_linear_forward(
        pair_features,
        token_features,
        weight,
        bias,
        pair_prefix_size,
        input_precision,
        plans,
    )


def _reverse_factorized_token_columns(weight: Tensor, pair_prefix: int, token_size: int) -> Tensor:
    # A packed (j, i) coordinate exchanges the two directional token inputs.
    right = pair_prefix + token_size
    stop = right + token_size
    return torch.cat(
        (weight[:, :pair_prefix], weight[:, right:stop], weight[:, pair_prefix:right], weight[:, stop:]), dim=1
    )


def run_segmented_factorized_linear_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    input_precision: str,
    native_matmul_state: int,
    *,
    guard_native_matmul_state: bool,
    plan: SegmentedFactorizedLinearExecutionPlan | None = None,
    prepared_dtype: torch.dtype | None = None,
    pair_packed_dims: int = 1,
    token_packed_dims: int = 1,
    reverse_tokens: bool = False,
) -> Tensor:
    with cuda_device_context(pair_features.device):
        if guard_native_matmul_state:
            _require_factorized_linear_native_matmul_state(native_matmul_state)
        rows = prod(pair_features.shape[:pair_packed_dims])
        output_shape = (rows, *pair_features.shape[pair_packed_dims:-1], weight.shape[0])
        output = empty_contiguous(
            output_shape,
            device=pair_features.device,
            dtype=pair_features.dtype if prepared_dtype is None else prepared_dtype,
        )
        if output.numel() == 0:
            return output
        pair_features, token_features, weight, bias = _prepare_projection_inputs(
            pair_features, token_features, weight, bias, prepared_dtype
        )
        if reverse_tokens:
            weight = _reverse_factorized_token_columns(weight, pair_prefix_size, token_features.shape[-1])
        if pair_packed_dims != 1:
            pair_features = pair_features.flatten(0, pair_packed_dims - 1)
        if token_packed_dims != 1:
            token_features = token_features.flatten(0, token_packed_dims - 1)
        token_offsets = token_offsets.resolve_neg()
        pair_offsets = pair_offsets.resolve_neg()
        if plan is None:
            problem = _require_problem(
                pair_features,
                token_features,
                weight,
                bias,
                token_offsets,
                pair_offsets,
                pair_prefix_size,
                input_precision,
            )
            token_plan = _resolve_plan(problem, SegmentedFactorizedLinearPhase.TOKEN_PROJECTION, pair_features.device)
            pair_plan = _resolve_plan(problem, SegmentedFactorizedLinearPhase.PAIR_PROJECTION, pair_features.device)
        else:
            problem = plan.problem
            token_plan = plan.token_projection
            pair_plan = plan.pair_projection

        channels = problem.output_channels
        left = torch.empty((problem.total_token_rows, channels), device=pair_features.device, dtype=pair_features.dtype)
        right = torch.empty_like(left)
        launch_program_tiles(
            kernel._token_dual_projection_forward,
            token_plan.grid[0],
            token_features,
            weight,
            left,
            right,
            problem.total_token_rows,
            problem.token_channels,
            weight.shape[1],
            pair_prefix_size,
            channels,
            channels,
            token_plan.block_rows,
            token_plan.block_channels,
            token_plan.block_reduction,
            input_precision=token_plan.input_precision,
            num_warps=token_plan.num_warps,
            num_stages=token_plan.num_stages,
            grid_tail=token_plan.grid[1:],
        )

        pair_weight_layout = _pair_weight_layout_code(pair_prefix_size, problem.pair_channels)
        kernel._segmented_factorized_linear_forward[pair_plan.grid](
            pair_features,
            left,
            right,
            weight,
            weight if bias is None else bias,
            token_offsets,
            pair_offsets,
            output,
            problem.num_samples,
            problem.groups,
            problem.pair_channels,
            problem.token_channels,
            pair_prefix_size,
            channels,
            pair_weight_layout,
            bias is not None,
            pair_plan.grid[0],
            pair_plan.block_rows,
            pair_plan.block_channels,
            pair_plan.block_reduction,
            input_precision=pair_plan.input_precision,
            num_warps=pair_plan.num_warps,
            num_stages=pair_plan.num_stages,
        )
        return output


def _token_dual_projection(
    token_features: Tensor,
    weight: Tensor,
    pair_prefix_size: int,
    *,
    stride: int,
    plan: FactorizedLinearPlan,
) -> tuple[Tensor, Tensor]:
    dtype = token_features.dtype
    token_size = token_features.shape[-1]
    channels = weight.shape[0]
    num_rows = prod(token_features.shape[:-1])
    shape = (num_rows, channels)
    left = torch.empty_strided(shape, (stride, 1), device=token_features.device, dtype=dtype)
    right = torch.empty_strided(shape, (stride, 1), device=token_features.device, dtype=dtype)
    launch_program_tiles(
        kernel._token_dual_projection_forward,
        plan.grid[0],
        token_features,
        weight,
        left,
        right,
        num_rows,
        token_size,
        weight.shape[1],
        pair_prefix_size,
        channels,
        stride,
        plan.block_rows,
        plan.block_channels,
        plan.block_reduction,
        input_precision=plan.input_precision,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
        grid_tail=plan.grid[1:],
    )
    return left, right


def _prepare_projection_inputs(pair, token, weight, bias, dtype, *, cast_pair_on_load=False):
    def prepare(value: Tensor) -> Tensor:
        if dtype is None or value.dtype == dtype:
            return value.contiguous().resolve_neg()
        return _prepare_factorized_linear_operand(value, dtype)

    pair = pair if cast_pair_on_load and pair.is_contiguous() else prepare(pair)
    return pair, prepare(token), prepare(weight), None if bias is None else prepare(bias)


def _run_factorized_linear_forward(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    pair_prefix_size: int,
    input_precision: str,
    plans: tuple[FactorizedLinearPlan, FactorizedLinearPlan] | None = None,
    *,
    prepared_dtype: torch.dtype | None = None,
) -> Tensor:
    with cuda_device_context(pair_features.device):
        tokens, _, pair_size = pair_features.shape[-3:]
        channels = weight.shape[0]
        out = empty_contiguous(
            (*pair_features.shape[:-1], channels),
            device=pair_features.device,
            dtype=pair_features.dtype if prepared_dtype is None else prepared_dtype,
        )
        if out.numel() == 0:
            return out
        pair_features, token_features, weight, bias = _prepare_projection_inputs(
            pair_features,
            token_features,
            weight,
            bias,
            prepared_dtype,
            cast_pair_on_load=prepared_dtype is not None and pair_features.dtype != prepared_dtype,
        )
        token_size = token_features.shape[-1]
        batch = prod(pair_features.shape[:-3])
        if pair_features.dim() != 4:
            pair_features = pair_features.reshape(batch, tokens, tokens, pair_size)
            token_features = token_features.reshape(batch, tokens, token_size)
        if plans is None:
            problem = _bind_problem(pair_features, token_features, weight, input_precision)
            plans = _cached_factorized_plans(pair_features.device, problem)
        if plans is None:
            raise RuntimeError("factorized linear execution plan disappeared after admission")
        token_plan, pair_plan = plans
        # Align token projection reads when both pair and output row pitches are unaligned.
        token_stride = _ceil_div(channels, 16) * 16 if pair_size % 16 else channels
        left, right = _token_dual_projection(
            token_features, weight, pair_prefix_size, stride=token_stride, plan=token_plan
        )

        pair_weight_layout = _pair_weight_layout_code(pair_prefix_size, pair_size)
        block_i, block_j = _pair_tile_shape(pair_plan.block_rows)
        launch_program_tiles(
            kernel._factorized_linear_forward,
            pair_plan.grid[0],
            pair_features,
            left,
            right,
            weight,
            weight if bias is None else bias,
            out,
            batch,
            tokens,
            pair_size,
            token_size,
            pair_prefix_size,
            channels,
            left.stride(0),
            pair_weight_layout,
            bias is not None,
            block_i,
            block_j,
            pair_plan.block_channels,
            pair_plan.block_reduction,
            input_precision=pair_plan.input_precision,
            pair_negative=pair_features.is_neg(),
            num_warps=pair_plan.num_warps,
            num_stages=pair_plan.num_stages,
            grid_tail=pair_plan.grid[1:],
        )
        return out
