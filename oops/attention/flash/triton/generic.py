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

from oops.core._math import _ceil_div
from oops.runtime import (
    CUDA_MAX_GRID_X,
    INT32_MAX,
    cuda_device_caps_if_needed,
    cuda_device_context,
    is_compiling,
    is_external_fake,
    matmul_precision,
    require_triton_dot_precision,
    unsupported,
    tensor_or_placeholder,
)
from oops.runtime.cuda import _grid_3d_fits

from ..mask import MASK_PAIR
from . import kernel
from .contract import FlashAttentionBackend, PreparedAttention
from .problem import (
    AttentionProblem,
    Strides5,
    attention_bias_strides,
    attention_lse_strides,
    attention_shared_bias_strides,
    attention_tensor_strides,
    resolve_attention_operand,
    resolve_scale,
)
from .schedule import AttentionLaunchPlan, AttentionPhase


def attention_forward_launchable(
    backend: FlashAttentionBackend,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    bias: Tensor | None,
) -> bool:

    problem = backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=False)
    if is_compiling() or is_external_fake(query):
        torch._check(problem.batch_group_head_count > 0)
        torch._check(problem.batch_group_head_count <= CUDA_MAX_GRID_X)
        return True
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
    require_in_slice_offsets_fit(backend, problem, bias is not None)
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


def _in_slice_span(first_extent: int, first_stride: int, second_extent: int, second_stride: int) -> int:
    r"""The span includes masked lanes in the final padded tile."""

    def last(extent: int) -> int:
        return -(-extent // _MAX_TILE) * _MAX_TILE - 1

    return last(first_extent) * abs(first_stride) + last(second_extent) * abs(second_stride)


def in_slice_offsets_fit(problem: AttentionProblem, has_bias: bool, *token_major: Strides5) -> bool:
    r"""Int32 lane offsets, including masked tail lanes, must not overflow; slice bases use int64."""

    queries, keys, channels = problem.query_length, problem.key_length, problem.head_size
    spans = [
        _in_slice_span(queries, problem.query_strides[2], channels, problem.query_strides[4]),
        _in_slice_span(keys, problem.key_strides[2], channels, problem.key_strides[4]),
        _in_slice_span(keys, problem.value_strides[2], channels, problem.value_strides[4]),
        *(_in_slice_span(queries, strides[2], channels, strides[4]) for strides in token_major),
    ]
    if problem.mask_kind == MASK_PAIR or has_bias:
        spans.append(_in_slice_span(queries, keys, keys, 1))
    if has_bias:
        spans.append(_in_slice_span(queries, problem.bias_strides[3], keys, problem.bias_strides[4]))
    return max(spans) <= INT32_MAX


def require_in_slice_offsets_fit(
    backend: FlashAttentionBackend,
    problem: AttentionProblem,
    has_bias: bool,
    *token_major: Strides5,
) -> None:

    if not in_slice_offsets_fit(problem, has_bias, *token_major):
        raise unsupported(
            backend.operator,
            "requires every (batch, group, head) slice of each operand to span fewer than 2**31 elements",
            query_length=problem.query_length,
            key_length=problem.key_length,
            head_size=problem.head_size,
            query_strides=problem.query_strides,
            key_strides=problem.key_strides,
            value_strides=problem.value_strides,
            bias_strides=problem.bias_strides if has_bias else None,
        )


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
    prepared: PreparedAttention | None = None,
) -> tuple[Tensor, Tensor | None]:

    with cuda_device_context(query.device):
        originals = (query, key, value, mask, bias)
        query = resolve_attention_operand(query)
        key = query if key is originals[0] else resolve_attention_operand(key)
        value = query if value is originals[0] else key if value is originals[1] else resolve_attention_operand(value)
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
            if problem.key_length == 0 or not 0 < problem.head_size <= MAX_HEAD_SIZE:
                raise unsupported(backend.operator, "requires a supported nonempty attention domain")
            require_in_slice_offsets_fit(backend, problem, bias is not None)
            plan = _forward_plan(backend, problem, query.device, precision)
        else:
            plan = prepared.forward_plan
        grid = _attention_tile_grid(plan)
        output = torch.empty_like(query, dtype=torch.float32 if write_lse else query.dtype)
        lse = torch.empty(problem.lse_shape, device=query.device, dtype=torch.float32) if write_lse else None
        tile = plan.tile
        block_key = tile.block_key
        assert block_key is not None

        _launch_grid_pages(
            kernel._flash_attention_forward.run,
            query,
            key,
            value,
            tensor_or_placeholder(mask, query),
            tensor_or_placeholder(bias, query),
            output,
            tensor_or_placeholder(lse, query),
            *problem.query_strides,
            *problem.key_strides,
            *problem.value_strides,
            *problem.mask_strides,
            *problem.bias_strides,
            *attention_tensor_strides(problem.tensor_layout, output),
            *attention_lse_strides(lse),
            problem.num_groups,
            problem.query_length,
            problem.key_length,
            problem.num_heads,
            problem.head_size,
            problem.bias_groups,
            resolve_scale(problem.head_size, scale),
            problem.mask_kind,
            bias is not None,
            write_lse,
            problem.query_length % tile.block_query == 0,
            problem.key_length % block_key == 0,
            problem.head_size == tile.block_channel,
            tile.block_query,
            block_key,
            tile.block_channel,
            input_precision=precision,
            split_token_grid=len(grid) == 3,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
            grid=grid,
            warmup=False,
        )
        return output, lse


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
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:

    with cuda_device_context(query.device):
        originals = (query, key, value, mask, bias)
        query = resolve_attention_operand(query)
        key = query if key is originals[0] else resolve_attention_operand(key)
        needs_delta = need_grad_query or need_grad_key or (bias is not None and need_grad_bias)
        if needs_delta:
            value = (
                query if value is originals[0] else key if value is originals[1] else resolve_attention_operand(value)
            )
            output = resolve_attention_operand(output)
        mask = None if mask is None else resolve_attention_operand(mask)
        bias = None if bias is None else resolve_attention_operand(bias)
        lse = resolve_attention_operand(lse).contiguous()
        grad_output = resolve_attention_operand(grad_output.to(query.dtype))
        problem = backend.bind_problem(query, key, value, mask, bias, bind_launch_strides=True)
        require_in_slice_offsets_fit(
            backend, problem, bias is not None, attention_tensor_strides(problem.tensor_layout, grad_output)
        )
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
        effective_scale = resolve_scale(problem.head_size, scale)
        keep_mask = tensor_or_placeholder(mask, query)
        kernel_bias = tensor_or_placeholder(bias, query)

        wants_bias_gradient = bias is not None and need_grad_bias
        # dV = P.T @ dO needs neither V nor delta.
        delta: Tensor | None = None
        if need_grad_query or need_grad_key or wants_bias_gradient:
            preprocess_plan = backend.schedules.resolve(
                problem,
                AttentionPhase.BACKWARD_PREPROCESS,
                precision=precision,
                target=target,
            )
            preprocess_tile = preprocess_plan.tile
            delta = torch.empty_like(lse)
            preprocess_grid = _attention_tile_grid(preprocess_plan)
            _launch_grid_pages(
                kernel._flash_attention_backward_preprocess.run,
                output,
                grad_output,
                delta,
                *attention_tensor_strides(problem.tensor_layout, output),
                *attention_tensor_strides(problem.tensor_layout, grad_output),
                *attention_lse_strides(delta),
                problem.num_groups,
                problem.query_length,
                problem.num_heads,
                problem.head_size,
                problem.query_length % preprocess_tile.block_query == 0,
                problem.head_size == preprocess_tile.block_channel,
                preprocess_tile.block_query,
                preprocess_tile.block_channel,
                split_token_grid=len(preprocess_grid) == 3,
                num_warps=preprocess_tile.num_warps,
                grid=preprocess_grid,
                warmup=False,
            )

        broadcast_bias = wants_bias_gradient and problem.bias_groups == 1
        query_writes_bias = wants_bias_gradient and not broadcast_bias
        grad_bias_dtype = bias.dtype if bias is not None and query_writes_bias else torch.float32
        grad_bias = (
            torch.empty(bias.shape, device=query.device, dtype=grad_bias_dtype)
            if bias is not None and need_grad_bias
            else None
        )
        query_grad_bias = grad_bias if query_writes_bias else None

        grad_query: Tensor | None = None
        if need_grad_query or query_writes_bias:
            assert delta is not None
            query_plan = backend.schedules.resolve(
                problem,
                AttentionPhase.BACKWARD_QUERY,
                precision=precision,
                target=target,
            )
            query_tile = query_plan.tile
            query_grid = _attention_tile_grid(query_plan)
            query_block_key = query_tile.block_key
            assert query_block_key is not None
            grad_query = torch.empty_like(query) if need_grad_query else None
            _launch_grid_pages(
                kernel._flash_attention_backward_query.run,
                query,
                key,
                value,
                keep_mask,
                kernel_bias,
                lse,
                delta,
                grad_output,
                tensor_or_placeholder(grad_query, query),
                tensor_or_placeholder(query_grad_bias, query),
                *problem.query_strides,
                *problem.key_strides,
                *problem.value_strides,
                *problem.mask_strides,
                *problem.bias_strides,
                *attention_lse_strides(lse),
                *attention_tensor_strides(problem.tensor_layout, grad_output),
                *attention_tensor_strides(problem.tensor_layout, tensor_or_placeholder(grad_query, query)),
                *attention_bias_strides(query_grad_bias),
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.head_size,
                problem.bias_groups,
                effective_scale,
                problem.mask_kind,
                bias is not None,
                need_grad_query,
                query_writes_bias,
                problem.query_length % query_tile.block_query == 0,
                problem.key_length % query_block_key == 0,
                problem.head_size == query_tile.block_channel,
                query_tile.block_query,
                query_block_key,
                query_tile.block_channel,
                input_precision=precision,
                split_token_grid=len(query_grid) == 3,
                num_warps=query_tile.num_warps,
                num_stages=query_tile.num_stages,
                grid=query_grid,
                warmup=False,
            )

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
            grad_key = torch.empty_like(key) if need_grad_key else None
            grad_value = torch.empty_like(value) if need_grad_value else None
            bias_transposed = bias is not None and problem.bias_groups == 1
            if bias_transposed:
                assert bias is not None
                key_value_bias = bias.transpose(-1, -2).contiguous()
                batch_stride, group_stride, head_stride, key_stride, query_stride = attention_bias_strides(
                    key_value_bias
                )
                key_value_bias_strides = (batch_stride, group_stride, head_stride, query_stride, key_stride)
            else:
                key_value_bias = kernel_bias
                key_value_bias_strides = problem.bias_strides
            _launch_grid_pages(
                kernel._flash_attention_backward_key_value.run,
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
                *key_value_bias_strides,
                *attention_lse_strides(lse),
                *attention_tensor_strides(problem.tensor_layout, grad_output),
                *attention_tensor_strides(problem.tensor_layout, tensor_or_placeholder(grad_key, key)),
                *attention_tensor_strides(problem.tensor_layout, tensor_or_placeholder(grad_value, value)),
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.head_size,
                problem.bias_groups,
                effective_scale,
                problem.mask_kind,
                bias is not None,
                bias_transposed,
                need_grad_key,
                need_grad_value,
                problem.query_length % key_value_tile.block_query == 0,
                problem.key_length % key_value_block_key == 0,
                problem.head_size == key_value_tile.block_channel,
                key_value_tile.block_query,
                key_value_block_key,
                key_value_tile.block_channel,
                input_precision=precision,
                split_token_grid=len(key_value_grid) == 3,
                num_warps=key_value_tile.num_warps,
                num_stages=key_value_tile.num_stages,
                grid=key_value_grid,
                warmup=False,
            )
            del key_value_bias

        if broadcast_bias:
            assert bias is not None
            assert grad_bias is not None
            assert delta is not None
            grad_bias_plan = backend.schedules.resolve(
                problem,
                AttentionPhase.GRAD_BIAS,
                precision=precision,
                target=target,
            )
            grad_bias_tile = grad_bias_plan.tile
            grad_bias_block_key = grad_bias_tile.block_key
            assert grad_bias_block_key is not None
            group_parts = grad_bias_tile.group_parts
            partial_bytes = grad_bias.numel() * grad_bias.element_size()
            workspace_limit = grad_bias_tile.group_workspace_bytes
            grad_bias_grid = grad_bias_plan.grid
            if grad_bias_grid[0] * grad_bias_grid[1] * grad_bias_grid[2] >= 256:
                group_parts = 1
            while group_parts > 1 and (
                group_parts * 4 > problem.num_groups
                or (workspace_limit is not None and group_parts * partial_bytes > workspace_limit)
                or grad_bias_grid[0] * group_parts > CUDA_MAX_GRID_X
            ):
                group_parts //= 2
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
                *problem.shared_bias_strides,
                *attention_lse_strides(lse),
                *attention_tensor_strides(problem.tensor_layout, grad_output),
                *attention_shared_bias_strides(grad_bias),
                problem.num_groups,
                problem.query_length,
                problem.key_length,
                problem.num_heads,
                problem.head_size,
                effective_scale,
                problem.mask_kind,
                problem.query_length % grad_bias_tile.block_query == 0,
                problem.key_length % grad_bias_block_key == 0,
                problem.head_size == grad_bias_tile.block_channel,
                grad_bias_tile.block_query,
                grad_bias_block_key,
                grad_bias_tile.block_channel,
                input_precision=precision,
                group_parts=group_parts,
                partial_stride=grad_bias.numel() if group_parts > 1 else 0,
                num_warps=grad_bias_tile.num_warps,
                num_stages=grad_bias_tile.num_stages,
                grid=(grad_bias_grid[0] * group_parts, *grad_bias_grid[1:]),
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

        return (
            grad_query if need_grad_query else None,
            grad_key if need_grad_key else None,
            grad_value if need_grad_value else None,
            None if bias is None or grad_bias is None else grad_bias.to(bias.dtype),
        )
