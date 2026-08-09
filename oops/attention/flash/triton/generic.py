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

from itertools import product

import torch
from torch import Tensor
from triton.language import constexpr

from oops.attention._layout import compact_attention_view
from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    CUDA_MAX_GRID_YZ,
    INT32_MAX,
    cuda_device_caps,
    cuda_device_caps_if_needed,
    is_compiling,
    is_external_fake,
    matmul_precision,
    require_triton_dot_precision,
    tensor_or_placeholder,
)
from oops.runtime.cuda import _grid_3d_fits

from . import kernel
from .contract import DEFAULT_BIAS_BACKWARD, FlashAttentionBackend, PreparedAttention, attention_launch_context
from .problem import (
    BIAS_PARTIAL_WORKSPACE_BYTES,
    AttentionProblem,
    Strides5,
    attention_bias_modifies_probabilities,
    attention_bias_strides,
    attention_lse_strides,
    attention_score_result,
    attention_tensor_strides,
    cast_attention_gradient,
    empty_attention_gradient,
    pair_mask_batch_layout,
    pair_mask_strides,
    resolve_attention_operand,
    resolve_attention_qkv,
    resolve_scale,
    zero_attention_gradient,
)
from .schedule import AttentionLaunchPlan, AttentionPhase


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

    if is_compiling() or is_external_fake(query):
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
    return heads, CUDA_MAX_GRID_YZ, _ceil_div(tokens, CUDA_MAX_GRID_YZ)


def _grid_pages(grid: tuple[int, ...]):
    x, y, z = (*grid, 1, 1, 1)[:3]
    if _grid_3d_fits((x, y, z)):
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


def _launch_attention_tile(phase, operands, config, *, grid, **options):
    config = attention_tile_config(*config)
    for physical, offsets in _grid_pages(grid):
        kernel.masked_attention_tile.run(phase, (*operands, offsets), config, grid=physical, **options)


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
    # The kernels form offsets for the padded tail lanes before masking their accesses.
    queries = _ceil_div(problem.query_length, block_query) * block_query - 1
    keys = _ceil_div(problem.key_length, block_key) * block_key - 1
    channels = _ceil_div(problem.head_size, block_channel) * block_channel - 1
    spans = (
        *(queries * abs(strides[2]) + channels * abs(strides[4]) for strides in query_views),
        *(keys * abs(strides[2]) + channels * abs(strides[4]) for strides in key_views),
        *(queries * abs(query_stride) + keys * abs(key_stride) for query_stride, key_stride in pair_views),
    )
    return max(queries + 1, keys + 1 if key_views else 0, *spans) > INT32_MAX


def _transpose_shared_bias(bias: Tensor) -> Tensor:
    view = compact_attention_view(bias)
    transposed = view.transpose(-1, -2)
    # Each key/value tile fixes the batch, group, and head for its bias matrix.
    if transposed.stride()[-2:] != (transposed.shape[-1], 1):
        transposed = transposed.contiguous()
    return transposed if view is bias else transposed.expand(*bias.shape[:-2], bias.shape[-1], bias.shape[-2])


def prepare_attention_bias_transpose(backend: FlashAttentionBackend, query: Tensor, bias: Tensor) -> Tensor | None:
    policy = backend.bias_backward
    transpose_shared = DEFAULT_BIAS_BACKWARD.transpose_shared
    if policy is not None:
        transpose_shared = policy(cuda_device_caps(bias.device), query, bias).transpose_shared
    return _transpose_shared_bias(resolve_attention_operand(bias)) if transpose_shared else None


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
        if prepared is None:
            plan = _forward_plan(backend, problem, query.device, precision)
        else:
            plan = prepared.forward_plan
        grid = _attention_tile_grid(plan)
        staged_head = problem.head_size > plan.tile.block_channel
        output = attention_score_result(
            query, contiguous=contiguous, dtype=torch.float32 if keep_float32_output or staged_head else query.dtype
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
                tensor_or_placeholder(bias, query),
                output,
                tensor_or_placeholder(lse, query),
                public,
                *problem.query_strides,
                *problem.key_strides,
                *problem.value_strides,
                *problem.mask_strides,
                problem.mask_batch_layout,
                *problem.bias_strides,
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
            num_warps=tile.num_warps,
            maxnreg=tile.maxnreg,
            num_stages=tile.num_stages,
            grid=grid,
            warmup=False,
        )
        if public is not None:
            return public, lse, output if keep_float32_output else None
        if not keep_float32_output and staged_head and output.dtype != query.dtype:
            output = output.to(query.dtype)
        return output, lse, None


def run_attention_backward(
    backend: FlashAttentionBackend,
    grad_output: Tensor,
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
    shared_bias_transpose: Tensor | None = None,
    qkv_out: tuple[Tensor | None, Tensor | None, Tensor | None] = (None, None, None),
    bias_out: Tensor | None = None,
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
            return (
                attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else None,
                attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else None,
                None,
                torch.zeros_like(bias, memory_format=torch.contiguous_format),
            )
        needs_delta = need_grad_query or need_grad_key or wants_bias_gradient
        if (zero_query or zero_key) and not (needs_delta or need_grad_value):
            if not contiguous:
                # Match the usual scalar-expanded score layout without resolving operand values.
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
        # The backward kernels share LSE and delta strides.
        lse = resolve_attention_operand(lse).contiguous()
        grad_output = resolve_attention_operand(grad_output.to(query.dtype))
        if prepared is not None and any(
            resolved is not original
            for resolved, original in zip((query, key, value, mask, bias), originals, strict=True)
        ):
            prepared = None
        if prepared is not None:
            # Saved-tensor hooks may unpack the same values into a new layout.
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
        grad_output_strides = attention_tensor_strides(problem.tensor_layout, grad_output)
        output_strides = attention_tensor_strides(problem.tensor_layout, output)
        effective_scale = resolve_scale(problem.head_size, scale)
        shared_bias = bias is not None and problem.bias_groups == 1
        broadcast_bias = wants_bias_gradient and shared_bias and problem.num_groups != 1
        bias_backward = backend.bias_backward
        target = cuda_device_caps_if_needed(
            query.device,
            (wants_bias_gradient and bias_backward is not None)
            or backend.schedules.target_changes_plan(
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
        bias_policy = DEFAULT_BIAS_BACKWARD
        if bias_backward is not None and (wants_bias_gradient or (shared_bias and (need_grad_key or need_grad_value))):
            bias_policy = bias_backward(target or cuda_device_caps(query.device), query, bias)
        compact_heads = wants_bias_gradient and bias is not None and bias.shape[-3] == 1 and problem.num_heads != 1
        compact_queries = wants_bias_gradient and bias is not None and bias.shape[-2] == 1 and problem.query_length != 1
        broadcast_batches = (
            wants_bias_gradient
            and bias is not None
            and bias.dim() == 5
            and bias.shape[0] == 1
            and problem.batch_size != 1
        )
        compact_bias = compact_heads or compact_queries or broadcast_batches
        independent_bias = wants_bias_gradient and (compact_bias or not bias_policy.write_with_query)
        query_writes_bias = wants_bias_gradient and not (broadcast_bias or independent_bias)
        keep_mask = tensor_or_placeholder(mask, query)
        kernel_bias = tensor_or_placeholder(bias, query)

        query_plan = (
            backend.schedules.resolve(problem, AttentionPhase.BACKWARD_QUERY, precision=precision, target=target)
            if need_grad_query or query_writes_bias
            else None
        )
        # dV = P.T @ dO needs neither V nor delta.
        delta: Tensor | None = None
        if needs_delta:
            delta = torch.empty_like(lse, dtype=torch.float32)
            if query_plan is None or problem.head_size > query_plan.tile.block_channel:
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
                    grad_output,
                    delta,
                    *output_strides,
                    *grad_output_strides,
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

        grad_bias_plan = (
            backend.schedules.resolve(problem, AttentionPhase.GRAD_BIAS, precision=precision, target=target)
            if broadcast_bias or independent_bias
            else None
        )
        bias_value_feature = grad_bias_plan.tile.value_feature if grad_bias_plan is not None else 0
        final_bias = query_writes_bias or (not compact_bias and (independent_bias or bias_value_feature > 0))
        grad_bias_dtype = bias.dtype if bias is not None and final_bias else torch.float32
        grad_bias = None
        if bias_out is not None and query_writes_bias and bias_out.dtype == grad_bias_dtype:
            grad_bias = bias_out
        elif bias is not None and wants_bias_gradient:
            grad_bias_shape = tuple(bias.shape)
            if compact_heads and not compact_queries:
                grad_bias_dtype = bias.dtype
            if compact_queries:
                assert grad_bias_plan is not None
                query_tiles = _ceil_div(problem.query_length, grad_bias_plan.tile.block_query)
                workspace = grad_bias_plan.tile.group_workspace_bytes or BIAS_PARTIAL_WORKSPACE_BYTES
                bytes_per_part = max(1, bias.numel()) * grad_bias_dtype.itemsize
                query_parts = min(query_tiles, CUDA_MAX_GRID_YZ, max(1, workspace // bytes_per_part))
                grad_bias_shape = (*bias.shape[:-2], query_parts, bias.shape[-1])
            grad_bias = torch.empty(grad_bias_shape, device=query.device, dtype=grad_bias_dtype)
        query_grad_bias = grad_bias if query_writes_bias else None

        grad_query: Tensor | None = None
        if query_plan is not None:
            assert delta is not None
            query_tile = query_plan.tile
            query_grid = _attention_tile_grid(query_plan)
            query_block_key = query_tile.block_key
            assert query_block_key is not None
            grad_query = (
                empty_attention_gradient(
                    query, query_tile.block_channel, out=qkv_out[0], memory_format=gradient_memory_format
                )
                if need_grad_query
                else None
            )
            grad_query_strides = attention_tensor_strides(
                problem.tensor_layout, tensor_or_placeholder(grad_query, query)
            )
            query_grad_bias_strides = attention_bias_strides(query_grad_bias)
            wide_offsets = _requires_wide_offsets(
                problem,
                query_tile.block_query,
                query_block_key,
                query_tile.block_channel,
                query_views=(
                    problem.query_strides,
                    grad_output_strides,
                    *((output_strides,) if problem.head_size <= query_tile.block_channel else ()),
                    *((grad_query_strides,) if grad_query is not None else ()),
                ),
                key_views=(problem.key_strides, problem.value_strides),
                pair_views=(problem.mask_strides[-2:], problem.bias_strides[-2:], query_grad_bias_strides[-2:]),
            )
            _launch_attention_tile(
                kernel._flash_attention_backward_query,
                (
                    query,
                    key,
                    value,
                    keep_mask,
                    kernel_bias,
                    lse,
                    delta,
                    grad_output,
                    output,
                    tensor_or_placeholder(grad_query, query),
                    tensor_or_placeholder(query_grad_bias, query),
                    *problem.query_strides,
                    *problem.key_strides,
                    *problem.value_strides,
                    *problem.mask_strides,
                    problem.mask_batch_layout,
                    *problem.bias_strides,
                    *attention_lse_strides(lse),
                    *grad_output_strides,
                    *output_strides,
                    *grad_query_strides,
                    *query_grad_bias_strides,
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
                    need_grad_query,
                    query_writes_bias,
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
                num_warps=query_tile.num_warps,
                maxnreg=query_tile.maxnreg,
                num_stages=query_tile.num_stages,
                grid=query_grid,
                warmup=False,
            )

            grad_query = cast_attention_gradient(grad_query, query.dtype)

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
                empty_attention_gradient(
                    key, key_value_tile.block_channel, out=qkv_out[1], memory_format=gradient_memory_format
                )
                if need_grad_key
                else None
            )
            grad_value = (
                empty_attention_gradient(
                    value, key_value_tile.block_channel, out=qkv_out[2], memory_format=gradient_memory_format
                )
                if need_grad_value
                else None
            )
            grad_key_strides = attention_tensor_strides(problem.tensor_layout, tensor_or_placeholder(grad_key, key))
            grad_value_strides = attention_tensor_strides(
                problem.tensor_layout, tensor_or_placeholder(grad_value, value)
            )
            bias_transposed = shared_bias and bias_policy.transpose_shared
            if bias_transposed:
                assert bias is not None
                key_value_bias = (
                    _transpose_shared_bias(bias) if shared_bias_transpose is None else shared_bias_transpose
                )
                batch_stride, group_stride, head_stride, key_stride, query_stride = attention_bias_strides(
                    key_value_bias
                )
                key_value_bias_strides = (batch_stride, group_stride, head_stride, query_stride, key_stride)
            else:
                key_value_bias = kernel_bias
                key_value_bias_strides = problem.bias_strides
            wide_offsets = _requires_wide_offsets(
                problem,
                key_value_tile.block_query,
                key_value_block_key,
                key_value_tile.block_channel,
                query_views=(problem.query_strides, grad_output_strides),
                key_views=(
                    problem.key_strides,
                    *((problem.value_strides, grad_key_strides) if need_grad_key else ()),
                    *((grad_value_strides,) if need_grad_value else ()),
                ),
                pair_views=(problem.mask_strides[-2:], key_value_bias_strides[-2:]),
            )
            _launch_attention_tile(
                kernel._flash_attention_backward_key_value,
                (
                    query,
                    key,
                    value,
                    keep_mask,
                    key_value_bias,
                    lse,
                    tensor_or_placeholder(delta, lse),
                    grad_output,
                    tensor_or_placeholder(grad_key, key),
                    tensor_or_placeholder(grad_value, value),
                    *problem.query_strides,
                    *problem.key_strides,
                    *problem.value_strides,
                    *problem.mask_strides,
                    problem.mask_batch_layout,
                    *key_value_bias_strides,
                    *attention_lse_strides(lse),
                    *grad_output_strides,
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
                    bias_transposed,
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
                num_warps=key_value_tile.num_warps,
                maxnreg=key_value_tile.maxnreg,
                num_stages=key_value_tile.num_stages,
                grid=key_value_grid,
                warmup=False,
            )
            del key_value_bias
            grad_key = cast_attention_gradient(grad_key, key.dtype)
            grad_value = cast_attention_gradient(grad_value, value.dtype)

        if grad_bias_plan is not None:
            assert bias is not None
            assert grad_bias is not None
            assert delta is not None
            grad_bias_tile = grad_bias_plan.tile
            grad_bias_block_key = grad_bias_tile.block_key
            assert grad_bias_block_key is not None
            include_full_bias = independent_bias and not broadcast_bias
            owners = problem.bias_groups if include_full_bias else 1
            groups_per_owner = problem.num_groups // owners
            group_parts = 1 if compact_bias else grad_bias_tile.group_parts
            partial_bytes = grad_bias.numel() * torch.float32.itemsize
            workspace_limit = grad_bias_tile.group_workspace_bytes
            grad_bias_grid = (
                (1 if broadcast_batches else problem.batch_size) * bias.shape[-3] * owners,
                grad_bias.shape[-2] if compact_queries else grad_bias_plan.grid[1],
                grad_bias_plan.grid[2],
            )
            if grad_bias_grid[0] * grad_bias_grid[1] * grad_bias_grid[2] >= 256:
                group_parts = 1
            while group_parts > 1 and (
                group_parts * 4 > groups_per_owner
                or (workspace_limit is not None and group_parts * partial_bytes > workspace_limit)
                or grad_bias_grid[0] * group_parts > CUDA_MAX_GRID_X
            ):
                group_parts //= 2
            staged = None
            if bias_policy.stage_shared is not None and group_parts == 1 and not compact_bias:
                assert target is not None
                staged = bias_policy.stage_shared(problem, query.dtype, target, grad_bias_grid[0])
            grad_bias_block_query = grad_bias_tile.block_query
            grad_bias_stages = grad_bias_tile.num_stages
            if staged is not None:
                grad_bias_block_query = staged.block_query
                grad_bias_block_key = staged.block_key
                grad_bias_stages = staged.num_stages
                grad_bias_grid = staged.grid
            tasks = grad_bias_grid[0] * group_parts * grad_bias_grid[1] * grad_bias_grid[2]
            physical_grid = (
                (min(tasks, CUDA_MAX_GRID_X),)
                if include_full_bias
                else (grad_bias_grid[0] * group_parts, *grad_bias_grid[1:])
            )
            bias_strides = (
                problem.bias_strides
                if include_full_bias
                else (problem.shared_bias_strides[0], 0, *problem.shared_bias_strides[1:])
            )
            output_strides = attention_bias_strides(grad_bias)
            members = groups_per_owner * (problem.num_heads if compact_heads else 1)
            if broadcast_batches:
                members *= problem.batch_size
            wide_offsets = members > INT32_MAX or _requires_wide_offsets(
                problem,
                grad_bias_block_query,
                grad_bias_block_key,
                max(grad_bias_tile.block_channel, bias_value_feature),
                query_views=(problem.query_strides, grad_output_strides),
                key_views=(problem.key_strides, problem.value_strides),
                pair_views=(
                    problem.mask_strides[-2:],
                    bias_strides[-2:],
                    (0, output_strides[-1]) if compact_queries else output_strides[-2:],
                ),
            )
            partials = (
                torch.empty((group_parts, *grad_bias.shape), device=grad_bias.device, dtype=torch.float32)
                if group_parts > 1
                else grad_bias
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
                grad_output,
                partials,
                *problem.query_strides,
                *problem.key_strides,
                *problem.value_strides,
                *problem.mask_strides,
                problem.mask_batch_layout,
                bias_strides[0],
                *bias_strides[2:],
                *attention_lse_strides(lse),
                *grad_output_strides,
                output_strides[0],
                *output_strides[2:],
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.head_size,
                effective_scale,
                problem.mask_kind,
                problem.query_length % grad_bias_block_query == 0,
                problem.key_length % grad_bias_block_key == 0,
                problem.head_size % grad_bias_tile.block_channel == 0,
                grad_bias_block_query,
                grad_bias_block_key,
                grad_bias_tile.block_channel,
                input_precision=precision,
                group_parts=group_parts,
                partial_stride=grad_bias.numel() if group_parts > 1 else 0,
                staged_shared=staged is not None,
                value_feature=bias_value_feature,
                include_full_bias=include_full_bias,
                bias_groups=owners,
                tasks=tasks if include_full_bias else 0,
                bias_group_stride=bias_strides[1] if include_full_bias else 0,
                grad_bias_group_stride=output_strides[1] if include_full_bias else 0,
                compact_heads=compact_heads,
                compact_queries=compact_queries,
                batch_count=problem.batch_size if broadcast_batches else 1,
                broadcast_batches=broadcast_batches,
                query_parts=grad_bias.shape[-2] if compact_queries else 1,
                wide_offsets=wide_offsets,
                num_warps=grad_bias_tile.num_warps,
                maxnreg=grad_bias_tile.maxnreg,
                num_stages=grad_bias_stages,
                grid=physical_grid,
                warmup=False,
            )
            if group_parts > 1:
                _launch_grid_pages(
                    kernel._reduce_attention_bias_parts.run,
                    partials,
                    grad_bias,
                    grad_bias.numel(),
                    group_parts=group_parts,
                    block_size=256,
                    grid=((grad_bias.numel() + 255) // 256,),
                    warmup=False,
                )

        if zero_bias_gradient:
            assert bias is not None
            grad_bias = torch.zeros_like(bias, memory_format=torch.contiguous_format)
        if compact_queries:
            assert grad_bias is not None
            grad_bias = grad_bias.sum(dim=-2, keepdim=True)
        return (
            attention_score_result(query, contiguous=contiguous, zero=True) if zero_query else grad_query,
            attention_score_result(key, contiguous=contiguous, zero=True) if zero_key else grad_key,
            grad_value,
            None if bias is None or grad_bias is None else grad_bias.to(bias.dtype),
        )
