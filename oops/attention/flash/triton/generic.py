# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from itertools import product
from math import prod

import torch
from torch import Tensor
from triton.language import constexpr

from oops.core.math import ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    INT32_MAX,
    cuda_device_caps_if_needed,
    is_tracing,
    matmul_precision,
    require_triton_dot_precision,
    tensor_or_placeholder,
)
from oops.runtime.cuda import grid_3d_fits

from . import kernel
from .contract import FlashAttentionBackend, PreparedAttention, attention_launch_context
from .problem import (
    AttentionProblem,
    AttentionTensorLayout,
    Strides5,
    attention_bias_modifies_probabilities,
    attention_bias_strides,
    attention_lse_strides,
    attention_score_result,
    attention_tensor_strides,
    empty_attention_gradient,
    pair_mask_batch_layout,
    pair_mask_strides,
    resolve_attention_operand,
    resolve_attention_qkv,
    resolve_scale,
    zero_attention_gradient,
)
from .schedule import AttentionLaunchPlan, AttentionPhase

_BIAS_PANEL_BYTES = 8 << 20


def attention_tile_config(*values: int | bool | str) -> tuple[constexpr, ...]:
    return tuple(constexpr(value) for value in values)


def attention_forward_launchable(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
) -> bool:
    if is_tracing(query):
        return True
    problem = backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=False)
    precision = matmul_precision(query.dtype, backend.float32_dot)
    return all(extent > 0 for extent in _forward_plan(backend, problem, query.device, precision).grid)


def prepare_attention(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    *,
    precision: str,
) -> PreparedAttention | None:
    problem = backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=True)
    forward_plan = _forward_plan(backend, problem, query.device, precision)
    if any(extent <= 0 for extent in forward_plan.grid):
        return None
    return PreparedAttention(problem=problem, forward_plan=forward_plan, precision=precision)


def run_attention_forward(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    *,
    scale: float | None,
    precision: str,
    write_lse: bool = True,
    keep_float32_output: bool = False,
    publish_output: bool = False,
    contiguous_zero_scale: bool = False,
    prepared: PreparedAttention | None = None,
    validate_only: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    with attention_launch_context(backend.operator, query.device, "forward"):
        if validate_only:
            if prepared is not None or (query.numel() and key.numel()):
                require_triton_dot_precision(backend.operator, query.dtype, backend.float32_dot, precision)
                if prepared is None:
                    problem = backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=False)
                    _forward_plan(backend, problem, query.device, precision)
                else:
                    problem = prepared.problem
                resolve_scale(problem.head_size, scale)
            return torch.ones((), device="cpu", dtype=torch.bool), None, None
        if prepared is None and (query.numel() == 0 or key.numel() == 0):
            output = attention_score_result(
                query, contiguous=contiguous, zero=True, dtype=torch.float32 if keep_float32_output else query.dtype
            )
            lse = torch.empty(query.shape[:-1], device=query.device, dtype=torch.int64) if write_lse else None
            if publish_output and output.dtype != query.dtype:
                return torch.zeros_like(output, dtype=query.dtype), lse, output
            return output, lse, None
        originals = (query, key, value, mask, bias)
        query, key, value = resolve_attention_qkv(query, key, value, scale)
        mask = None if mask is None else resolve_attention_operand(mask)
        bias = None if bias is None else resolve_attention_operand(bias)
        if prepared is not None and any(
            resolved is not original
            for resolved, original in zip((query, key, value, mask, bias), originals, strict=True)
        ):
            prepared = None
        require_triton_dot_precision(backend.operator, query.dtype, backend.float32_dot, precision)
        problem = (
            prepared.problem
            if prepared is not None
            else backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=True)
        )
        plan = _forward_plan(backend, problem, query.device, precision) if prepared is None else prepared.forward_plan
        grid = _attention_tile_grid(plan)
        output = attention_score_result(
            query, contiguous=contiguous, dtype=torch.float32 if keep_float32_output else query.dtype
        )
        # Both outputs use the same element offsets, regardless of their storage dtype.
        public = torch.empty_like(output, dtype=query.dtype) if publish_output and output.dtype != query.dtype else None
        lse = torch.empty(problem.lse_shape, device=query.device, dtype=torch.int64) if write_lse else None
        tile = plan.tile
        block_key = tile.block_key
        assert block_key is not None
        output_strides = attention_tensor_strides(problem.tensor_layout, output)
        wide_offsets = _requires_wide_offsets(
            problem,
            tile.block_query,
            block_key,
            tile.block_channel,
            query_views=(problem.query_strides, output_strides),
            key_views=(problem.key_strides, problem.value_strides),
            pair_views=(problem.mask_strides[-2:], problem.bias_strides[-2:]),
        )

        _launch_attention_tile(
            kernel._flash_attention_forward,
            (
                query,
                key,
                value,
                tensor_or_placeholder(mask, query),
                output,
                tensor_or_placeholder(lse, query),
                public,
                *problem.query_strides,
                *problem.key_strides,
                *problem.value_strides,
                *problem.mask_strides,
                problem.mask_batch_layout,
                *output_strides,
                *attention_lse_strides(lse),
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.bias_groups,
                resolve_scale(problem.head_size, scale),
            ),
            (
                problem.head_size,
                problem.mask_kind,
                bias is not None,
                write_lse,
                problem.query_length % tile.block_query == 0,
                problem.key_length % block_key == 0,
                problem.head_size % tile.block_channel == 0,
                tile.block_query,
                block_key,
                tile.block_channel,
                precision,
                len(grid) == 3,
                wide_offsets,
            ),
            bias=bias,
            problem=problem,
            plan=plan,
            num_warps=tile.num_warps,
            maxnreg=tile.maxnreg,
            num_stages=tile.num_stages,
            grid=grid,
            warmup=False,
        )
        if public is not None:
            return public, lse, output if keep_float32_output else None
        return output, lse, None


def run_attention_backward(
    backend: FlashAttentionBackend,
    upstream: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    *,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    contiguous_zero_scale: bool = False,
    prepared: PreparedAttention | None = None,
    qkv_out: tuple[Tensor | None, Tensor | None, Tensor | None] = (None, None, None),
    bias_out: Tensor | None = None,
    bias_accum: Tensor | None = None,
    accumulate_bias: bool = False,
    final_bias_store: bool = True,
    gradient_memory_format: torch.memory_format = torch.preserve_format,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    contiguous = contiguous_zero_scale and scale == 0.0
    with attention_launch_context(backend.operator, query.device, "backward"):
        if prepared is None and (query.numel() == 0 or key.numel() == 0):
            return (
                zero_attention_gradient(query) if need_grad_query else None,
                zero_attention_gradient(key) if need_grad_key else None,
                zero_attention_gradient(value) if need_grad_value else None,
                zero_attention_gradient(bias) if bias is not None and need_grad_bias else None,
            )
        zero_query = scale == 0.0 and need_grad_query
        zero_key = scale == 0.0 and need_grad_key
        need_grad_query = need_grad_query and not zero_query
        need_grad_key = need_grad_key and not zero_key
        wants_bias_gradient = need_grad_bias and attention_bias_modifies_probabilities(bias)
        zero_bias_gradient = bias is not None and need_grad_bias and not wants_bias_gradient
        if zero_bias_gradient and not (need_grad_query or need_grad_key or need_grad_value):
            assert bias is not None
            if not accumulate_bias:
                dst = bias_out if final_bias_store and bias_out is not None else bias_accum
                if dst is not None:
                    dst.zero_()
            return (
                attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else None,
                attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else None,
                None,
                (
                    bias_out
                    if final_bias_store and bias_out is not None
                    else torch.zeros_like(bias, memory_format=torch.contiguous_format)
                ),
            )
        needs_delta = need_grad_query or need_grad_key or wants_bias_gradient
        if (zero_query or zero_key) and not (needs_delta or need_grad_value):
            if not contiguous:
                scalar = torch.empty((), device=query.device, dtype=query.dtype)
                query, key = scalar.expand(query.shape), scalar.expand(key.shape)
            return (
                attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else None,
                attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else None,
                None,
                None,
            )
        originals = (query, key, value, mask, bias)
        query, key, value = resolve_attention_qkv(query, key, value, scale, read_value=needs_delta)
        if needs_delta:
            output = resolve_attention_operand(output)
        mask = None if mask is None else resolve_attention_operand(mask)
        bias = None if bias is None else resolve_attention_operand(bias)
        lse = resolve_attention_operand(lse).contiguous()
        upstream = resolve_attention_operand(upstream if upstream.dtype == query.dtype else upstream.to(query.dtype))
        if prepared is not None and any(
            resolved is not original
            for resolved, original in zip((query, key, value, mask, bias), originals, strict=True)
        ):
            prepared = None
        if prepared is not None:
            bound = prepared.problem
            bias_strides = attention_bias_strides(bias)
            if bound.bias_groups == 1:
                bias_strides = bias_strides[0], 0, *bias_strides[2:]
            if (
                attention_tensor_strides(bound.tensor_layout, query) != bound.query_strides
                or attention_tensor_strides(bound.tensor_layout, key) != bound.key_strides
                or (needs_delta and attention_tensor_strides(bound.tensor_layout, value) != bound.value_strides)
                or pair_mask_strides(query, bound.mask_kind, mask) != bound.mask_strides
                or pair_mask_batch_layout(mask) != bound.mask_batch_layout
                or bias_strides != bound.bias_strides
            ):
                prepared = None
        problem = (
            prepared.problem
            if prepared is not None
            else backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=True)
        )
        upstream_strides = attention_tensor_strides(problem.tensor_layout, upstream)
        output_strides = attention_tensor_strides(problem.tensor_layout, output)
        effective_scale = resolve_scale(problem.head_size, scale)
        target = cuda_device_caps_if_needed(
            query.device,
            backend.schedules.target_changes_plan(
                problem,
                (
                    AttentionPhase.BACKWARD_PREPROCESS,
                    AttentionPhase.BACKWARD_QUERY,
                    AttentionPhase.BACKWARD_KEY_VALUE,
                    AttentionPhase.GRAD_BIAS,
                ),
                precision=precision,
            ),
        )
        keep_mask = tensor_or_placeholder(mask, query)

        # Fixed stage 1: always compute delta in backward_preprocess whenever any score gradient is needed.
        delta: Tensor | None = None
        if needs_delta:
            delta = torch.empty_like(lse, dtype=torch.float32)
            preprocess_plan = backend.schedules.resolve(
                problem,
                AttentionPhase.BACKWARD_PREPROCESS,
                precision=precision,
                target=target,
            )
            preprocess_tile = preprocess_plan.tile
            preprocess_grid = _attention_tile_grid(preprocess_plan)
            _launch_grid_pages(
                kernel._flash_attention_backward_preprocess.run,
                output,
                upstream,
                delta,
                *output_strides,
                *upstream_strides,
                *attention_lse_strides(delta),
                problem.num_groups,
                problem.query_length,
                problem.num_heads,
                problem.head_size,
                problem.query_length % preprocess_tile.block_query == 0,
                problem.head_size % preprocess_tile.block_channel == 0,
                preprocess_tile.block_query,
                preprocess_tile.block_channel,
                split_token_grid=len(preprocess_grid) == 3,
                num_warps=preprocess_tile.num_warps,
                grid=preprocess_grid,
                warmup=False,
            )

        # Fixed stage 2: backward_query computes grad_query directly in query.dtype.
        grad_query: Tensor | None = None
        if need_grad_query:
            assert delta is not None
            query_plan = backend.schedules.resolve(
                problem, AttentionPhase.BACKWARD_QUERY, precision=precision, target=target
            )
            query_tile = query_plan.tile
            query_grid = _attention_tile_grid(query_plan)
            query_block_key = query_tile.block_key
            assert query_block_key is not None
            grad_query = empty_attention_gradient(query, out=qkv_out[0], memory_format=gradient_memory_format)
            grad_query_strides = attention_tensor_strides(problem.tensor_layout, grad_query)
            wide_offsets = _requires_wide_offsets(
                problem,
                query_tile.block_query,
                query_block_key,
                query_tile.block_channel,
                query_views=(problem.query_strides, upstream_strides, grad_query_strides),
                key_views=(problem.key_strides, problem.value_strides),
                pair_views=(problem.mask_strides[-2:], problem.bias_strides[-2:]),
            )
            _launch_attention_tile(
                kernel._flash_attention_backward_query,
                (
                    query,
                    key,
                    value,
                    keep_mask,
                    lse,
                    delta,
                    upstream,
                    grad_query,
                    *problem.query_strides,
                    *problem.key_strides,
                    *problem.value_strides,
                    *problem.mask_strides,
                    problem.mask_batch_layout,
                    *attention_lse_strides(lse),
                    *upstream_strides,
                    *grad_query_strides,
                    problem.num_groups,
                    problem.query_length,
                    problem.key_length,
                    problem.num_heads,
                    problem.bias_groups,
                    effective_scale,
                ),
                (
                    problem.head_size,
                    problem.mask_kind,
                    bias is not None,
                    problem.query_length % query_tile.block_query == 0,
                    problem.key_length % query_block_key == 0,
                    problem.head_size % query_tile.block_channel == 0,
                    query_tile.block_query,
                    query_block_key,
                    query_tile.block_channel,
                    precision,
                    len(query_grid) == 3,
                    wide_offsets,
                ),
                bias=bias,
                problem=problem,
                plan=query_plan,
                num_warps=query_tile.num_warps,
                maxnreg=query_tile.maxnreg,
                num_stages=query_tile.num_stages,
                grid=query_grid,
                warmup=False,
            )

        # Fixed stage 3: backward_key_value computes grad_key and grad_value directly in key/value.dtype.
        grad_key: Tensor | None = None
        grad_value: Tensor | None = None
        if need_grad_key or need_grad_value:
            key_value_plan = backend.schedules.resolve(
                problem,
                AttentionPhase.BACKWARD_KEY_VALUE,
                precision=precision,
                target=target,
            )
            key_value_tile = key_value_plan.tile
            key_value_grid = _attention_tile_grid(key_value_plan)
            key_value_block_key = key_value_tile.block_key
            assert key_value_block_key is not None
            grad_key = (
                empty_attention_gradient(key, out=qkv_out[1], memory_format=gradient_memory_format)
                if need_grad_key
                else None
            )
            grad_value = (
                empty_attention_gradient(value, out=qkv_out[2], memory_format=gradient_memory_format)
                if need_grad_value
                else None
            )
            grad_key_strides = attention_tensor_strides(problem.tensor_layout, tensor_or_placeholder(grad_key, key))
            grad_value_strides = attention_tensor_strides(
                problem.tensor_layout, tensor_or_placeholder(grad_value, value)
            )
            wide_offsets = _requires_wide_offsets(
                problem,
                key_value_tile.block_query,
                key_value_block_key,
                key_value_tile.block_channel,
                query_views=(problem.query_strides, upstream_strides),
                key_views=(
                    problem.key_strides,
                    *((problem.value_strides, grad_key_strides) if need_grad_key else ()),
                    *((grad_value_strides,) if need_grad_value else ()),
                ),
                pair_views=(problem.mask_strides[-2:], problem.bias_strides[-2:]),
            )
            _launch_attention_tile(
                kernel._flash_attention_backward_key_value,
                (
                    query,
                    key,
                    value,
                    keep_mask,
                    lse,
                    tensor_or_placeholder(delta, lse),
                    upstream,
                    tensor_or_placeholder(grad_key, key),
                    tensor_or_placeholder(grad_value, value),
                    *problem.query_strides,
                    *problem.key_strides,
                    *problem.value_strides,
                    *problem.mask_strides,
                    problem.mask_batch_layout,
                    *attention_lse_strides(lse),
                    *upstream_strides,
                    *grad_key_strides,
                    *grad_value_strides,
                    problem.num_groups,
                    problem.query_length,
                    problem.key_length,
                    problem.num_heads,
                    problem.bias_groups,
                    effective_scale,
                ),
                (
                    problem.head_size,
                    problem.mask_kind,
                    bias is not None,
                    need_grad_key,
                    need_grad_value,
                    problem.query_length % key_value_tile.block_query == 0,
                    problem.key_length % key_value_block_key == 0,
                    problem.head_size % key_value_tile.block_channel == 0,
                    key_value_tile.block_query,
                    key_value_block_key,
                    key_value_tile.block_channel,
                    precision,
                    len(key_value_grid) == 3,
                    wide_offsets,
                ),
                bias=bias,
                problem=problem,
                plan=key_value_plan,
                num_warps=key_value_tile.num_warps,
                maxnreg=key_value_tile.maxnreg,
                num_stages=key_value_tile.num_stages,
                grid=key_value_grid,
                warmup=False,
            )

        # Fixed stage 4: grad_bias computes all bias gradients in 1 deterministic Triton kernel launch.
        grad_bias: Tensor | None = None
        if wants_bias_gradient:
            assert bias is not None
            assert delta is not None
            grad_bias_plan = backend.schedules.resolve(
                problem, AttentionPhase.GRAD_BIAS, precision=precision, target=target
            )
            grad_bias_tile = grad_bias_plan.tile
            grad_bias_block_key = grad_bias_tile.block_key
            assert grad_bias_block_key is not None
            bias_value_feature = grad_bias_tile.value_feature
            shared_bias = problem.bias_groups == 1
            broadcast_bias = shared_bias and problem.num_groups != 1
            compact_heads = bias.shape[-3] == 1 and problem.num_heads != 1
            compact_queries = bias.shape[-2] == 1 and problem.query_length != 1
            broadcast_batches = bias.dim() == 5 and bias.shape[0] == 1 and problem.batch_size != 1

            if final_bias_store:
                grad_bias = (
                    bias_out
                    if bias_out is not None and bias_out.dtype == bias.dtype
                    else torch.empty_like(bias, memory_format=gradient_memory_format)
                )
            else:
                assert bias_accum is not None
                grad_bias = bias_accum
            accum_buf = grad_bias if bias_accum is None else bias_accum

            include_full_bias = not broadcast_bias
            owners = problem.bias_groups if include_full_bias else 1
            groups_per_owner = problem.num_groups // owners
            grad_bias_grid = (
                (1 if broadcast_batches else problem.batch_size) * bias.shape[-3] * owners,
                1 if compact_queries else grad_bias_plan.grid[1],
                grad_bias_plan.grid[2],
            )
            tasks = grad_bias_grid[0] * grad_bias_grid[1] * grad_bias_grid[2]
            physical_grid = (min(tasks, CUDA_MAX_GRID_X),) if include_full_bias else grad_bias_grid
            bias_strides = (
                problem.bias_strides
                if include_full_bias
                else (problem.shared_bias_strides[0], 0, *problem.shared_bias_strides[1:])
            )
            output_strides_b = attention_bias_strides(grad_bias)
            members = groups_per_owner * (problem.num_heads if compact_heads else 1)
            if broadcast_batches:
                members *= problem.batch_size
            wide_offsets = members > INT32_MAX or _requires_wide_offsets(
                problem,
                grad_bias_tile.block_query,
                grad_bias_block_key,
                max(grad_bias_tile.block_channel, bias_value_feature),
                query_views=(problem.query_strides, upstream_strides),
                key_views=(problem.key_strides, problem.value_strides),
                pair_views=(
                    problem.mask_strides[-2:],
                    bias_strides[-2:],
                    (0, output_strides_b[-1]) if compact_queries else output_strides_b[-2:],
                ),
            )
            _launch_grid_pages(
                kernel._flash_attention_grad_bias.run,
                query,
                key,
                value,
                keep_mask,
                bias,
                lse,
                delta,
                upstream,
                accum_buf,
                grad_bias,
                *problem.query_strides,
                *problem.key_strides,
                *problem.value_strides,
                *problem.mask_strides,
                problem.mask_batch_layout,
                bias_strides[0],
                *bias_strides[2:],
                *attention_lse_strides(lse),
                *upstream_strides,
                output_strides_b[0],
                *output_strides_b[2:],
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.head_size,
                effective_scale,
                problem.mask_kind,
                problem.query_length % grad_bias_tile.block_query == 0,
                problem.key_length % grad_bias_block_key == 0,
                problem.head_size % grad_bias_tile.block_channel == 0,
                grad_bias_tile.block_query,
                grad_bias_block_key,
                grad_bias_tile.block_channel,
                input_precision=precision,
                value_feature=bias_value_feature,
                include_full_bias=include_full_bias,
                bias_groups=owners,
                tasks=tasks if include_full_bias else 0,
                bias_group_stride=bias_strides[1] if include_full_bias else 0,
                grad_bias_group_stride=output_strides_b[1] if include_full_bias else 0,
                compact_heads=compact_heads,
                compact_queries=compact_queries,
                batch_count=problem.batch_size if broadcast_batches else 1,
                broadcast_batches=broadcast_batches,
                accumulate=accumulate_bias,
                final_store=final_bias_store,
                wide_offsets=wide_offsets,
                num_warps=grad_bias_tile.num_warps,
                maxnreg=grad_bias_tile.maxnreg,
                num_stages=grad_bias_tile.num_stages,
                grid=physical_grid,
                warmup=False,
            )

        if zero_bias_gradient:
            assert bias is not None
            if not accumulate_bias:
                dst = bias_out if final_bias_store and bias_out is not None else bias_accum
                if dst is not None:
                    dst.zero_()
                    grad_bias = dst
                else:
                    grad_bias = torch.zeros_like(bias, memory_format=torch.contiguous_format)
            else:
                grad_bias = bias_out if final_bias_store and bias_out is not None else bias_accum
        return (
            attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else grad_query,
            attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else grad_key,
            grad_value,
            grad_bias,
        )


def _forward_plan(
    backend: FlashAttentionBackend, problem: AttentionProblem, device: torch.device, precision: str
) -> AttentionLaunchPlan:
    target = cuda_device_caps_if_needed(
        device,
        backend.schedules.target_changes_plan(
            problem,
            (AttentionPhase.FORWARD,),
            precision=precision,
        ),
    )
    return backend.schedules.resolve(
        problem,
        AttentionPhase.FORWARD,
        precision=precision,
        target=target,
    )


def _attention_tile_grid(plan: AttentionLaunchPlan) -> tuple[int, ...]:
    heads, tokens = plan.grid
    if tokens <= CUDA_MAX_GRID_YZ:
        return heads, tokens
    return heads, CUDA_MAX_GRID_YZ, ceil_div(tokens, CUDA_MAX_GRID_YZ)


def _grid_pages(grid: tuple[int, ...]):
    x, y, z = (*grid, 1, 1, 1)[:3]
    if grid_3d_fits((x, y, z)):
        yield grid, (None, None, None)
        return
    limits = (CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, CUDA_MAX_GRID_YZ)[: len(grid)]
    for starts in product(*(range(0, extent, limit) for extent, limit in zip(grid, limits, strict=True))):
        physical = tuple(min(extent - start, limit) for extent, limit, start in zip(grid, limits, starts, strict=True))
        offsets = tuple(start or None for start in starts) + (None,) * (3 - len(starts))
        yield physical, offsets


def _launch_grid_pages(launch, *operands, grid, **options):
    for physical, offsets in _grid_pages(grid):
        launch(*operands, grid_offsets=offsets, grid=physical, **options)


def _launch_attention_tile(
    phase,
    operands,
    config,
    *,
    grid,
    bias: Tensor | None,
    problem: AttentionProblem,
    plan: AttentionLaunchPlan,
    **options,
):
    config = attention_tile_config(*config)

    def launch(view, strides, token_start, tile_grid):
        for physical, offsets in _grid_pages(tile_grid):
            args = (*operands, view, *strides, token_start, offsets)
            kernel.masked_attention_tile.run(phase, args, config, grid=physical, **options)

    # A shared, heads-last pair projection otherwise fetches a strided bias tile
    # independently for each group. Stage a strip once in contiguous key order.
    if (
        bias is None
        or problem.tensor_layout is not AttentionTensorLayout.HEAD_TOKEN
        or problem.bias_groups == problem.num_groups
        or problem.bias_strides[-2] == 0
        or problem.bias_strides[-1] <= 1
        or not bias.movedim(-3, -1).is_contiguous()
    ):
        launch(tensor_or_placeholder(bias, operands[0]), problem.bias_strides, None, grid)
        return

    # The inner softmax/reduction loop stays intact. Page only the CTA-owned axis,
    # using the scratch budget or one tile if a single tile is larger.
    axis = -1 if plan.phase is AttentionPhase.BACKWARD_KEY_VALUE else -2
    block = plan.block_shape[1]
    length = bias.shape[axis]
    shape = list(bias.shape)
    shape[axis] = block
    if axis == -2:
        # Complete both axes for unmasked bias loads in query-owned tiles.
        key_tile = plan.tile.block_key
        assert key_tile is not None
        shape[-1] = ceil_div(shape[-1], key_tile) * key_tile
    block_bytes = prod(shape) * bias.element_size()
    width = block * min(ceil_div(length, block), max(1, _BIAS_PANEL_BYTES // block_bytes))
    shape[axis] = width
    scratch = bias.new_zeros(shape)
    valid = scratch[..., : bias.shape[-1]]
    batch, _, head, query, key = attention_bias_strides(scratch)
    for start in range(0, length, width):
        size = min(width, length - start)
        valid.narrow(axis, 0, size).copy_(bias.narrow(axis, start, size))
        launch(scratch, (batch, 0, head, query, key), start, (grid[0], ceil_div(size, block)))


def _requires_wide_offsets(
    problem: AttentionProblem,
    block_query: int,
    block_key: int,
    block_channel: int,
    *,
    query_views: tuple[Strides5, ...],
    key_views: tuple[Strides5, ...] = (),
    pair_views: tuple[tuple[int, int], ...] = (),
) -> bool:
    queries = ceil_div(problem.query_length, block_query) * block_query - 1
    keys = ceil_div(problem.key_length, block_key) * block_key - 1
    channels = ceil_div(problem.head_size, block_channel) * block_channel - 1
    spans = (
        *(queries * abs(strides[2]) + channels * abs(strides[4]) for strides in query_views),
        *(keys * abs(strides[2]) + channels * abs(strides[4]) for strides in key_views),
        *(queries * abs(query_stride) + keys * abs(key_stride) for query_stride, key_stride in pair_views),
    )
    return max(queries + 1, keys + 1 if key_views else 0, *spans) > INT32_MAX
