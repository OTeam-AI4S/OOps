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

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core import CoreLaunchContext, CoreTileConfig, select_core_tile
from oops.core._math import _ceil_div, _next_power_of_two
from oops.normalization.layer_norm.triton.schedule import LayerNormPlan
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_device_caps,
    cuda_device_context,
    resolve_neg_preserving_broadcast,
    supported_triton_dot_precision,
    tensors_share_device,
    unsupported,
)
from oops.runtime.cuda import launch_program_tiles

from ..layout import _projection_preparation_rows, _projection_row_indices
from . import kernel
from .dispatch import _dual_projection_plan
from .profiles import CONTRACTION_FALLBACK
from .schedule import DualProjectionPlan, DualProjectionProblem

_TRITON_DOT_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def _select_gemm_blocks(
    m: int, n: int, k: int, tile: CoreTileConfig = CONTRACTION_FALLBACK.default
) -> tuple[int, int, int]:
    assert tile.block_channels is not None and tile.block_reduction is not None
    block_m = tile.block_rows if m >= 48 else 32 if m >= 24 else 16
    block_n = tile.block_channels if n >= 48 else 32 if n >= 24 else 16
    block_k = tile.block_reduction if k >= 24 else 16
    return block_m, block_n, block_k


def triton_strided_bmm(
    a: Tensor,
    b: Tensor,
    *,
    out: Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    dot_dtype: torch.dtype | None = None,
    bias: Tensor | None = None,
    precision: str = "ieee",
    fp16_acc: bool = False,
    accumulate: bool = False,
) -> Tensor:
    a = resolve_neg_preserving_broadcast(a)
    b = resolve_neg_preserving_broadcast(b)
    is_2d = a.ndim == 2
    if is_2d:
        a_3d = a.unsqueeze(0)
        b_3d = b.unsqueeze(0)
    else:
        a_3d = a
        b_3d = b
    batch_size, m, k = a_3d.shape
    n = b_3d.shape[2]
    resolved_dot_dtype = a_3d.dtype if dot_dtype is None else dot_dtype
    resolved_out_dtype = resolved_dot_dtype if out_dtype is None else out_dtype
    if out is None:
        out_shape = (m, n) if is_2d else (batch_size, m, n)
        out = torch.empty(out_shape, device=a.device, dtype=resolved_out_dtype)
    c_3d = out.unsqueeze(0) if out.ndim == 2 else out
    if batch_size == 0 or m == 0 or n == 0:
        return out
    target = cuda_device_caps(a.device)
    effective_precision = supported_triton_dot_precision(precision, target)
    has_bias = bias is not None
    bias_tensor = a_3d if bias is None else resolve_neg_preserving_broadcast(bias).contiguous()
    tile = select_core_tile(
        CoreLaunchContext(num_rows=m, channels=n, reduction=max(k, 1), dtype=resolved_dot_dtype),
        CONTRACTION_FALLBACK,
    )
    block_m, block_n, block_k = _select_gemm_blocks(m, n, k, tile)
    programs = batch_size * _ceil_div(m, block_m) * _ceil_div(n, block_n)
    launch_program_tiles(
        kernel._strided_bmm,
        programs,
        a_3d,
        b_3d,
        c_3d,
        bias_tensor,
        batch_size,
        m,
        n,
        k,
        *a_3d.stride(),
        *b_3d.stride(),
        *c_3d.stride(),
        _TRITON_DOT_DTYPES[resolved_dot_dtype],
        block_m,
        block_n,
        block_k,
        input_precision=effective_precision,
        fp16_acc=fp16_acc and resolved_dot_dtype is torch.float16,
        accumulate=accumulate,
        has_bias=has_bias,
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )
    return out


def triton_dense_pair_count(mask: Tensor, precision: str) -> Tensor:
    count = triton_strided_bmm(
        mask.transpose(1, 2),
        mask,
        out_dtype=torch.float32,
        dot_dtype=torch.float32,
        precision=precision,
    )
    return count.unsqueeze(-1)


def triton_dense_outer_chunk(
    left: Tensor,
    right: Tensor,
    start: int,
    stop: int,
    key_start: int,
    key_stop: int,
    precision: str,
    *,
    fp16_acc: bool = False,
) -> Tensor:
    left_q = left[:, :, start:stop].flatten(-2)
    right_k = right[:, :, key_start:key_stop].flatten(-2)
    pair = triton_strided_bmm(left_q.mT, right_k, precision=precision, fp16_acc=fp16_acc)
    return pair.view(left.shape[0], stop - start, left.shape[-1], key_stop - key_start, right.shape[-1])


def triton_empty_outer_epilogue(
    count: Tensor,
    bias: Tensor | None,
    *,
    output_dtype: torch.dtype,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    del count, bias, output_dtype, divide_before_projection, denominator_eps, clamp_denominator
    # Caller passes explicit output_channels via weight.shape[0]
    raise RuntimeError("use triton_empty_outer_epilogue_channels")


def triton_empty_outer_epilogue_channels(
    count: Tensor,
    channels: int,
    bias: Tensor | None,
    *,
    output_dtype: torch.dtype,
    divide_before_projection: bool,
    denominator_eps: float,
    clamp_denominator: bool,
) -> Tensor:
    pair_shape = count.shape[:-1]
    total_pairs = math.prod(pair_shape)
    out = torch.empty((*pair_shape, channels), device=count.device, dtype=output_dtype)
    if total_pairs == 0 or channels == 0:
        return out
    compact_count = (
        count.as_strided((1,), (0,))
        if count.numel() and all(ext == 1 or st == 0 for ext, st in zip(count.shape, count.stride(), strict=True))
        else count
    )
    count_buf = resolve_neg_preserving_broadcast(compact_count).contiguous()
    bias_buf = count_buf if bias is None else resolve_neg_preserving_broadcast(bias).contiguous()
    block = 256
    programs = _ceil_div(total_pairs * channels, block)
    launch_program_tiles(
        kernel._empty_outer_epilogue,
        programs,
        count_buf,
        bias_buf,
        out,
        total_pairs,
        channels,
        float(denominator_eps),
        bool(divide_before_projection),
        bool(clamp_denominator),
        bias is not None,
        int(compact_count.ndim >= 2),
        block,
        num_warps=4,
    )
    return out


def _make_msa_sequence_major_order(token_offsets: Tensor, tokens: int, depth: int) -> Tensor:
    with cuda_device_context(token_offsets.device):
        output = token_offsets.new_empty((tokens * depth,))
        if tokens * depth:
            kernel._msa_sequence_major_order[(triton.cdiv(tokens * depth, 256),)](
                token_offsets.contiguous(),
                output,
                tokens,
                depth,
                token_offsets.shape[0] - 1,
                256,
                num_warps=4,
            )
        return output


def triton_outer_product_count_backward(
    upstream: Tensor,
    numerator: Tensor | None,
    count: Tensor,
    bias: Tensor | None,
    divide_before: bool,
    eps: float,
    clamp: bool,
) -> Tensor:
    with cuda_device_context(upstream.device):
        upstream = upstream.resolve_neg()
        numerator = None if numerator is None else numerator.resolve_neg().contiguous()
        count = count.resolve_neg().contiguous()
        bias = None if bias is None else bias.resolve_neg().contiguous()
        output = torch.empty_like(count)
        channels = upstream.shape[-1]
        rows = count.numel()
        kernel._outer_product_count_backward.run(
            upstream,
            numerator,
            count,
            upstream if bias is None else bias,
            output,
            rows,
            upstream.shape[1],
            upstream.shape[2],
            *upstream.stride(),
            channels,
            eps,
            divide_before,
            clamp,
            bias is not None,
            numerator is not None,
            16,
            triton.next_power_of_2(min(channels, 256)),
            grid=((rows + 15) // 16,),
            warmup=False,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output


def supports_msa_dual_projection(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
) -> bool:
    hidden = left_weight.shape[0] if left_weight.dim() == 2 else 0
    channels = msa.shape[-1] if msa.dim() >= 2 else 0
    projection_dtype = left_weight.dtype
    projection_biases = tuple(bias for bias in (left_bias, right_bias) if bias is not None)
    return (
        msa.is_cuda
        and tensors_share_device(msa, norm_weight, norm_bias, left_weight, right_weight, *projection_biases)
        and msa.dim() >= 2
        and msa.layout is torch.strided
        and msa.dtype in STANDARD_FLOAT_DTYPES
        and norm_weight.dtype in (msa.dtype, torch.float32)
        and norm_bias.dtype in (msa.dtype, torch.float32)
        and projection_dtype in STANDARD_FLOAT_DTYPES
        and right_weight.dtype == projection_dtype
        and all(bias.dtype == projection_dtype for bias in projection_biases)
        and norm_weight.shape == (channels,)
        and norm_bias.shape == (channels,)
        and left_weight.shape == (hidden, channels)
        and right_weight.shape == (hidden, channels)
        and all(bias.shape == (hidden,) for bias in projection_biases)
    )


def triton_msa_dual_projection(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    eps: float,
    input_precision: str,
    *,
    plan: DualProjectionPlan | None = None,
    packed: bool = False,
) -> tuple[Tensor, Tensor]:
    with cuda_device_context(msa.device):
        norm_weight = norm_weight.resolve_neg().contiguous()
        norm_bias = norm_bias.resolve_neg().contiguous()
        left_weight = left_weight.resolve_neg().contiguous()
        right_weight = right_weight.resolve_neg().contiguous()
        left_bias = None if left_bias is None else left_bias.resolve_neg().contiguous()
        right_bias = None if right_bias is None else right_bias.resolve_neg().contiguous()
        channels = msa.shape[-1]
        hidden = left_weight.shape[0]
        rows = math.prod(msa.shape[:-1])
        projection_dtype = left_weight.dtype
        left = torch.empty((*msa.shape[:-1], hidden), device=msa.device, dtype=projection_dtype)
        right = torch.empty_like(left)
        if rows == 0:
            return left, right
        target = cuda_device_caps(msa.device)
        effective_precision = supported_triton_dot_precision(input_precision, target)
        chunk_rows = min(rows, _projection_preparation_rows(msa)) if msa.dim() > 4 or msa.is_neg() else rows
        if plan is None:
            plan = _dual_projection_plan(
                DualProjectionProblem(chunk_rows, channels, hidden, projection_dtype), msa.device, packed=packed
            )
        if plan is None:
            raise unsupported("outer_product_mean", "dual projection tile or launch grid is unsupported")
        chunk_rows = min(chunk_rows, plan.rows_per_launch)
        has_left_bias = left_bias is not None
        has_right_bias = right_bias is not None
        left_bias_pointer = left_weight if left_bias is None else left_bias
        right_bias_pointer = right_weight if right_bias is None else right_bias
        left_rows, right_rows = left.reshape(rows, hidden), right.reshape(rows, hidden)

        def prepared_chunks():
            if msa.dim() <= 4 and rows <= chunk_rows:
                value = msa.resolve_neg()
                source = (
                    value.unsqueeze(0).unsqueeze(0)
                    if value.dim() == 2
                    else value.unsqueeze(1) if value.dim() == 3 else value
                )
                yield source, left_rows, right_rows
            else:
                for start in range(0, rows, chunk_rows):
                    stop = min(start + chunk_rows, rows)
                    if msa.is_contiguous():
                        source = msa.view(-1, channels)[start:stop]
                    else:
                        indices = _projection_row_indices(tuple(msa.shape[:-1]), start, stop, msa.device)
                        source = msa[indices]
                        del indices
                    source = source.resolve_neg()
                    yield source, left_rows[start:stop], right_rows[start:stop]
                    del source

        for source, left_chunk, right_chunk in prepared_chunks():
            source_rows = math.prod(source.shape[:-1])
            depth, tokens = source.shape[1:3] if source.dim() == 4 else (1, source_rows)
            strides = source.stride()[:3] if source.dim() == 4 else (0, 0, source.stride(0))
            kernel._msa_dual_projection_forward[plan.grid(source_rows)](
                source,
                norm_weight,
                norm_bias,
                left_weight,
                right_weight,
                left_bias_pointer,
                right_bias_pointer,
                left_chunk,
                right_chunk,
                source_rows,
                channels,
                hidden,
                depth,
                tokens,
                *strides,
                source.stride(-1),
                float(eps),
                plan.block_rows,
                plan.block_reduction,
                plan.block_hidden,
                has_left_bias,
                has_right_bias,
                input_precision=effective_precision,
                contiguous_rows=source.is_contiguous(),
                single_input_tile=channels <= plan.block_reduction,
                flat_grid=plan.flat_grid,
                num_warps=plan.num_warps,
                num_stages=plan.num_stages,
            )
            del source, left_chunk, right_chunk
        return left, right


def prepare_msa_dual_projection(
    msa: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
) -> DualProjectionPlan | None:
    if not supports_msa_dual_projection(
        msa,
        norm_weight,
        norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
    ):
        return None
    return _dual_projection_plan(
        DualProjectionProblem(math.prod(msa.shape[:-1]), msa.shape[-1], left_weight.shape[0], left_weight.dtype),
        msa.device,
    )


def _msa_projection_normalization_plan(rows: int, channels: int) -> LayerNormPlan:
    block_columns = min(1024, _next_power_of_two(max(channels, 1)))
    block_rows = min(32, _next_power_of_two(max(rows, 1)), 2048 // block_columns)
    return LayerNormPlan((triton.cdiv(rows, block_rows),), block_rows, block_columns, 4)


def triton_msa_projection_normalization(
    msa: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    output_dtype: torch.dtype,
    plan: LayerNormPlan,
    *,
    save_stats: bool,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    msa = msa.resolve_neg()
    weight = weight.resolve_neg().contiguous()
    bias = bias.resolve_neg().contiguous()
    rows, channels = msa.shape
    output = torch.empty(msa.shape, dtype=output_dtype, device=msa.device)
    mean = torch.empty(rows, dtype=torch.float32, device=msa.device) if save_stats else None
    rstd = torch.empty_like(mean) if mean is not None else None
    kernel._msa_projection_normalization[plan.grid](
        msa,
        weight,
        bias,
        output,
        output if mean is None else mean,
        output if rstd is None else rstd,
        rows,
        *msa.stride(),
        channels,
        eps,
        save_stats,
        plan.block_rows,
        plan.block_columns,
        num_warps=plan.num_warps,
        enable_fp_fusion=False,
    )
    return output, mean, rstd


def triton_msa_projection_normalization_backward(
    upstream: Tensor,
    msa: Tensor,
    weight: Tensor,
    eps: float,
    mean: Tensor | None,
    rstd: Tensor | None,
    destination: Tensor | None,
    need_weight: bool,
    need_bias: bool,
    plan: LayerNormPlan,
) -> tuple[Tensor | None, Tensor | None]:
    reuse_gradient = upstream is destination
    upstream = upstream.resolve_neg().contiguous()
    msa = msa.resolve_neg()
    weight = weight.resolve_neg().contiguous()
    rows, channels = msa.shape
    partial = torch.empty(
        (int(need_weight) + int(need_bias), plan.grid[0], channels), device=msa.device, dtype=torch.float32
    )
    kernel._msa_projection_normalization_backward[plan.grid](
        upstream,
        msa,
        weight,
        msa if mean is None else mean,
        msa if rstd is None else rstd,
        msa if destination is None else destination,
        partial,
        rows,
        *msa.stride(),
        channels,
        eps,
        mean is not None,
        destination is not None,
        reuse_gradient,
        need_weight,
        need_bias,
        plan.block_rows,
        plan.block_columns,
        num_warps=plan.num_warps,
        enable_fp_fusion=False,
    )
    grad_weight = partial[0].sum(dim=0) if need_weight else None
    grad_bias = partial[int(need_weight)].sum(dim=0) if need_bias else None
    return grad_weight, grad_bias
