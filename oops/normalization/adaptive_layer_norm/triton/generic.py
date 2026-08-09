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
from math import prod

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core._math import _ceil_div
from oops.runtime import (
    cuda_device_caps,
    is_compiling,
    is_external_fake,
)

from ...layer_norm.triton.backend import LAYER_NORM_STATE_FIELDS, layer_norm_epsilon
from ..layout import (
    _check_symbolic_conditioning_layout,
    _conditioning_broadcast_descriptor,
    _resolve_adaptive_layer_norm_operands,
)
from . import kernel, source_owned
from .dispatch import _resolve_adaptive_forward
from .schedule import (
    AdaptiveLayerNormBinding,
    AdaptiveLayerNormProblem,
    ProjectionPlan,
    _row_grid,
    _tile_grid,
)


def bind_adaptive_layer_norm(
    input: Tensor,
    conditioning: Tensor,
    compute_dtype: torch.dtype,
    precision: str,
    *,
    compiling: bool | None = None,
    external_fake: bool | None = None,
) -> AdaptiveLayerNormBinding | None:
    if compiling is None:
        compiling = is_compiling()
    if external_fake is None:
        external_fake = False if compiling else is_external_fake(input)
    dynamic_rows = compiling or external_fake
    broadcast = None
    if dynamic_rows:
        if not _check_symbolic_conditioning_layout(input, conditioning):
            return None
    else:
        broadcast = _conditioning_broadcast_descriptor(input, conditioning)
        if broadcast is None:
            return None
    if not input.is_cuda:
        return None
    if statically_known_true(input.numel() == 0):
        return AdaptiveLayerNormBinding(None, None, broadcast)
    hidden_size = input.shape[-1]
    conditioning_size = conditioning.shape[-1]
    if hidden_size == 0:
        return None
    target = cuda_device_caps(input.device)
    sms = target.resources.multiprocessor_count or 1
    num_rows = input.numel() // hidden_size
    conditioning_num_rows = prod(conditioning.shape[:-1])
    if broadcast is not None:
        return _cached_adaptive_binding(
            input.device,
            num_rows,
            conditioning_num_rows,
            hidden_size,
            conditioning_size,
            compute_dtype,
            precision,
            sms,
            broadcast,
        )
    problem = AdaptiveLayerNormProblem(
        num_rows=1,
        conditioning_num_rows=1,
        hidden_size=hidden_size,
        conditioning_size=conditioning_size,
        dtype=compute_dtype,
        input_precision=precision,
        multiprocessor_count=sms,
    )
    if external_fake:
        return AdaptiveLayerNormBinding(problem, None, broadcast)
    forward = _resolve_adaptive_forward(target, problem)
    return AdaptiveLayerNormBinding(problem, forward, None)


def triton_adaptive_layer_norm(
    input: Tensor,
    conditioning: Tensor,
    projection_weight: Tensor,
    scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
    input_norm_eps: float,
    conditioning_norm_eps: float,
    precision: str,
    binding: AdaptiveLayerNormBinding | None = None,
) -> Tensor:
    if input.numel() == 0:
        return torch.empty_like(input)
    if input.get_device() != torch.cuda.current_device():
        with torch.cuda.device(input.device):
            return triton_adaptive_layer_norm(
                input,
                conditioning,
                projection_weight,
                scale_bias,
                conditioning_norm_weight,
                input_norm_eps,
                conditioning_norm_eps,
                precision,
                binding=binding,
            )
    input, conditioning, projection_weight, scale_bias, conditioning_norm_weight = (
        _resolve_adaptive_layer_norm_operands(
            input,
            conditioning,
            projection_weight,
            scale_bias,
            conditioning_norm_weight,
        )
    )
    if binding is None or binding.broadcast is None:
        problem = _bind_problem(input, conditioning, precision)
        plan = _cached_adaptive_forward_domain(input.device, problem)
        broadcast = _conditioning_broadcast_descriptor(input, conditioning)
        if broadcast is None:
            raise RuntimeError("adaptive LayerNorm execution binding disappeared")
    else:
        assert binding.problem is not None and binding.forward is not None
        problem, plan, broadcast = binding.problem, binding.forward, binding.broadcast
    hidden_size = problem.hidden_size
    conditioning_size = problem.conditioning_size
    shared_conditioning, sample_size, query_size = broadcast
    output = torch.empty_like(input)
    input_flat = input.reshape(-1, hidden_size)
    conditioning_flat = conditioning.reshape(problem.conditioning_num_rows, conditioning_size)
    output_flat = output.reshape(-1, hidden_size)
    target = cuda_device_caps(input.device)
    logical_grid, sample_span = source_owned._source_grid(
        plan, conditioning_flat.shape[0], sample_size, target.resources.multiprocessor_count or 1
    )
    input_rows = input_flat.shape[0]
    launch_grid, rounds = _tile_grid(logical_grid[0], logical_grid[1])
    input_statistics = torch.empty((LAYER_NORM_STATE_FIELDS, input_rows), device=input.device, dtype=torch.float32)
    _launch_input_statistics(input, input_statistics, input_rows, input_norm_eps, plan)
    has_conditioning_norm_weight = 0 if conditioning_norm_weight is None else 1
    conditioning_norm_weight_pointer = (
        projection_weight if conditioning_norm_weight is None else conditioning_norm_weight
    )
    kernel._adaptive_layer_norm_forward.run(
        input_flat,
        conditioning_flat,
        projection_weight,
        scale_bias,
        conditioning_norm_weight_pointer,
        output_flat,
        input_statistics,
        input_rows,
        conditioning_flat.shape[0],
        sample_size,
        query_size,
        hidden_size,
        conditioning_size,
        layer_norm_epsilon(conditioning_norm_eps, conditioning.dtype),
        has_conditioning_norm_weight,
        shared_conditioning,
        plan.block_rows,
        plan.block_channels,
        plan.block_reduction,
        input_precision=plan.input_precision,
        num_warps=plan.num_warps,
        num_stages=plan.num_stages,
        grid=(*launch_grid, *logical_grid[2:]),
        sample_span=sample_span,
        row_rounds=rounds[0],
        channel_rounds=rounds[1],
        warmup=False,
    )
    return output


def _launch_input_statistics(
    input: Tensor, statistics: Tensor, rstd_offset: int, eps: float, plan: ProjectionPlan
) -> None:
    width = input.shape[-1]
    rows = input.numel() // width
    grid, rounds = _row_grid(_ceil_div(rows, plan.block_rows))
    kernel._adaptive_layer_norm_input_statistics[(grid,)](
        input,
        statistics,
        rows,
        rstd_offset,
        width,
        layer_norm_epsilon(eps, input.dtype),
        plan.block_rows,
        plan.block_hidden,
        row_rounds=rounds,
        num_warps=plan.num_warps,
    )


@lru_cache(maxsize=1024)
def _cached_adaptive_binding(
    device: torch.device,
    num_rows: int,
    conditioning_num_rows: int,
    hidden_size: int,
    conditioning_size: int,
    dtype: torch.dtype,
    precision: str,
    multiprocessor_count: int,
    broadcast: tuple[bool, int, int],
) -> AdaptiveLayerNormBinding:
    problem = _cached_adaptive_problem(
        num_rows,
        conditioning_num_rows,
        hidden_size,
        conditioning_size,
        dtype,
        precision,
        multiprocessor_count,
    )
    forward = _cached_adaptive_forward_domain(device, problem)
    return AdaptiveLayerNormBinding(problem, forward, broadcast)


@lru_cache(maxsize=1024)
def _cached_adaptive_problem(
    num_rows: int,
    conditioning_num_rows: int,
    hidden_size: int,
    conditioning_size: int,
    dtype: torch.dtype,
    input_precision: str,
    multiprocessor_count: int,
) -> AdaptiveLayerNormProblem:
    return AdaptiveLayerNormProblem(
        num_rows=num_rows,
        conditioning_num_rows=conditioning_num_rows,
        hidden_size=hidden_size,
        conditioning_size=conditioning_size,
        dtype=dtype,
        input_precision=input_precision,
        multiprocessor_count=multiprocessor_count,
    )


def _bind_problem(input: Tensor, conditioning: Tensor, precision: str) -> AdaptiveLayerNormProblem:
    hidden_size = input.shape[-1]
    sms = cuda_device_caps(input.device).resources.multiprocessor_count or 1
    problem_factory = AdaptiveLayerNormProblem if is_compiling() else _cached_adaptive_problem
    return problem_factory(
        num_rows=input.numel() // hidden_size,
        conditioning_num_rows=prod(conditioning.shape[:-1]),
        hidden_size=hidden_size,
        conditioning_size=conditioning.shape[-1],
        dtype=input.dtype,
        input_precision=precision,
        multiprocessor_count=sms,
    )


@lru_cache(maxsize=1024)
def _cached_adaptive_forward_domain(
    device: torch.device,
    problem: AdaptiveLayerNormProblem,
) -> ProjectionPlan:
    return _resolve_adaptive_forward(cuda_device_caps(device), problem)
