# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from functools import lru_cache
from math import prod

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core.math import ceil_div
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
from .dispatch import _projection_tiles, _resolve_adaptive_forward
from .schedule import (
    AdaptiveLayerNormBinding,
    AdaptiveLayerNormProblem,
    ProjectionPlan,
    _row_grid,
    _tile_grid,
)

_AFFINE_WORKSPACE_BYTES = 16 << 20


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
    return _launch_forward(
        input,
        conditioning,
        projection_weight,
        scale_bias,
        conditioning_norm_weight,
        input_norm_eps,
        conditioning_norm_eps,
        problem,
        plan,
        broadcast,
    )[0]


def _launch_forward(
    input: Tensor,
    conditioning: Tensor,
    weight: Tensor,
    bias: Tensor,
    norm: Tensor | None,
    input_eps: float,
    conditioning_eps: float,
    problem: AdaptiveLayerNormProblem,
    plan: ProjectionPlan,
    broadcast: tuple[bool, int, int],
    training: source_owned.CompactPlan | None = None,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    shared, samples, queries = broadcast
    rows, cond_rows = problem.num_rows, problem.conditioning_num_rows
    hidden, k = problem.hidden_size, problem.conditioning_size
    output = torch.empty_like(input)
    cache_elements = LAYER_NORM_STATE_FIELDS * rows if training is None else training.cache_elements
    cache = input.new_empty((cache_elements,), dtype=torch.float32)
    save_affine = training is not None and training.needs[2] and k != 0
    # The weight VJP consumes every normalized row. Otherwise recycle a bounded page between projections.
    page_rows = cond_rows
    if not save_affine and k:
        page_rows = min(cond_rows, max(1, _AFFINE_WORKSPACE_BYTES // (k * problem.dtype.itemsize)))
    affine = conditioning.new_empty((page_rows, k)) if k else conditioning
    logits = cache[training.logit_offset :] if training is not None else None
    cond_stats = None
    if training is not None and (training.needs[1] or training.needs[4]) and k:
        cond_stats = cache[training.conditioning_mean_offset :]
    input_block, cond_block = plan.input_block, plan.conditioning_block
    input_block_rows = max(1, min(32, 2048 // input_block))
    cond_block_rows = max(1, min(32, 2048 // cond_block))
    input_blocks = ceil_div(rows, input_block_rows)
    for start in range(0, cond_rows, page_rows):
        count = min(page_rows, cond_rows - start)
        grid, rounds = _row_grid(input_blocks + (ceil_div(count, cond_block_rows) if k else 0))
        kernel._prepare_normalization[(grid,)](
            input,
            conditioning,
            norm,
            affine,
            cache,
            cond_stats,
            rows,
            cond_rows,
            start,
            count,
            input_blocks,
            hidden,
            k,
            layer_norm_epsilon(input_eps, input.dtype),
            layer_norm_epsilon(conditioning_eps, conditioning.dtype),
            input_block_rows,
            cond_block_rows,
            input_block,
            cond_block,
            rounds,
            num_warps=4,
        )
        if start == 0 or count != page_rows:
            logical, span, block_rows = source_owned._source_grid(plan, count, samples, problem.multiprocessor_count)
            launch_grid, tile_rounds = _tile_grid(logical[0], logical[1])
            affine_tiles, projection, use_tma = _projection_tiles(
                affine, weight, [block_rows, plan.block_reduction], [plan.block_channels, plan.block_reduction]
            )
        kernel._adaptive_layer_norm_forward.run(
            input,
            affine_tiles,
            projection,
            bias,
            output,
            cache,
            rows,
            count,
            start,
            samples,
            queries,
            hidden,
            k,
            shared,
            block_rows,
            plan.block_channels,
            plan.block_reduction,
            input_precision=plan.input_precision,
            use_tma=use_tma,
            channel_tiles=launch_grid[1],
            logit_ptr=logits,
            num_warps=plan.num_warps,
            num_stages=plan.num_stages,
            grid=(*launch_grid, *logical[2:]),
            sample_span=span,
            row_rounds=tile_rounds[0],
            channel_rounds=tile_rounds[1],
            warmup=False,
        )
        input_blocks = 0
    return output, (cache, affine) if save_affine else (cache,)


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
