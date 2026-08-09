# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from contextvars import copy_context
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor

from oops.core import CoreLaunchContext, CoreTileConfig, TargetDescriptor, select_core_tile
from oops.core.math import ceil_div, next_power_of_two
from oops.core.triton import paged_program_id
from oops.runtime import HALF_DTYPES, INT32_MAX, cuda_device_caps, supported_triton_dot_precision
from oops.runtime.cuda import launch_program_tiles
from oops.runtime.strided_bmm import _GENERIC, _SM90, _TARGETS, _strided_bmm, _tma_operands, gemm_blocks

from .kernel import AVERAGE_END, PROBABILITY_END, PROJECTION_END, segment_rows, segment_tile
from .profiles import _dense_projection_rows

if TYPE_CHECKING:
    from .packed_layout import PackedPanel


def contraction_tile(m: int, n: int, k: int, dtype: torch.dtype, target: TargetDescriptor) -> CoreTileConfig:
    return select_core_tile(
        CoreLaunchContext(num_rows=m, channels=n, reduction=k, dtype=dtype),
        _GENERIC,
        target=target,
        target_deltas=_TARGETS,
    )


@triton.jit
def _matrix(source, heads, rows, columns, pitch, block_m: tl.constexpr, block_n: tl.constexpr):
    return tl.make_tensor_descriptor(
        source,
        shape=[heads, rows.to(tl.int32), columns.to(tl.int32)],
        strides=[rows * pitch, pitch, 1],
        block_shape=[1, block_m, block_n],
    )


@triton.jit
def _contract(
    lhs,
    rhs,
    output,
    table,
    count,
    heads,
    degree: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    precision: tl.constexpr,
    grad_probability: tl.constexpr,
    grad_value: tl.constexpr,
    accumulate: tl.constexpr,
    use_tma: tl.constexpr,
    matrix_shape,
    aligned_tokens: tl.constexpr,
    aligned_features: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    if matrix_shape is not None:
        tokens, features, p_pitch, v_pitch = matrix_shape
        left, right, dest = lhs, rhs, output
        local = tile
    else:
        record, local = segment_tile(table, count, tile, PROBABILITY_END if grad_probability else AVERAGE_END)
        tokens = tl.load(record)
        features = tl.load(record + 1) * degree
        probability = tl.load(record + 7)
        value = tl.load(record + 8)
        p_pitch, v_pitch = tl.load(record + 9), tl.load(record + 10)
        if aligned_tokens:
            tokens = tl.multiple_of(tokens, 16)
            probability, p_pitch = tl.multiple_of(probability, 16), tl.multiple_of(p_pitch, 16)
        if aligned_features:
            features = tl.multiple_of(features, 16)
            value, v_pitch = tl.multiple_of(value, 16), tl.multiple_of(v_pitch, 16)
        a = lhs + (value if grad_probability else probability)
        b = rhs + value
        c = output + (probability if grad_probability else value)
        if use_tma:
            left = _matrix(
                a,
                heads,
                tokens,
                features if grad_probability else tokens,
                v_pitch if grad_probability else p_pitch,
                block_k if grad_value else block_m,
                block_m if grad_value else block_k,
            )
            right = _matrix(
                b,
                heads,
                tokens,
                features,
                v_pitch,
                block_n if grad_probability else block_k,
                block_k if grad_probability else block_n,
            )
            dest = _matrix(
                c,
                heads,
                tokens,
                tokens if grad_probability else features,
                p_pitch if grad_probability else v_pitch,
                block_m,
                block_n,
            )
        else:
            left, right, dest = a, b, c
    a_pitch = v_pitch if grad_probability else p_pitch
    c_pitch = p_pitch if grad_probability else v_pitch
    n = tokens if grad_probability else features
    k = features if grad_probability else tokens
    # Host dimensions may fit in int32 even when the head stride does not.
    rows = tl.cast(tokens, tl.int64)
    # The shared BMM consumes a page origin relative to the launch grid.
    _strided_bmm(
        left,
        right,
        dest,
        None,
        tokens,
        n,
        k,
        rows * a_pitch,
        1 if grad_value else a_pitch,
        a_pitch if grad_value else 1,
        rows * v_pitch,
        1 if grad_probability else v_pitch,
        v_pitch if grad_probability else 1,
        rows * c_pitch,
        c_pitch,
        1,
        left.dtype if use_tma else left.dtype.element_ty,
        block_m,
        block_n,
        block_k,
        precision,
        False,
        accumulate,
        use_tma,
        grad_value,
        grad_probability,
        local - tl.program_id(0).to(tl.int64),
    )


def packed_bmm(
    panel: PackedPanel,
    lhs: Tensor,
    rhs: Tensor,
    output: Tensor,
    precision: str,
    *,
    grad_probability: bool = False,
    grad_value: bool = False,
    accumulate: bool = False,
) -> Tensor:
    features = panel.depth * panel.degree
    tokens = panel.tokens
    target = cuda_device_caps(lhs.device)
    if grad_probability:
        tile, programs = panel.probability_tile, panel.probability_tiles
        blocks = gemm_blocks(tokens, tokens, features, tile)
    else:
        tile, programs = panel.average_tile, panel.average_tiles
        blocks = gemm_blocks(tokens, features, tokens, tile)
    descriptors = None
    use_tma = _SM90.matches(target) and lhs.dtype in HALF_DTYPES and max(panel.probabilities, panel.values) <= INT32_MAX
    if panel.matrix_shape is not None and use_tma:
        # Bind once only if both the row pitches and the logical tails of
        # every matrix can be represented by a single strided descriptor.
        count = panel.heads * panel.table.shape[0]
        a = lhs.view(count, tokens, -1)[..., : features if grad_probability else tokens]
        b = rhs.view(count, tokens, -1)[..., :features]
        c = output.view(count, tokens, -1)[..., : tokens if grad_probability else features]
        descriptors = _tma_operands(a.mT if grad_value else a, b.mT if grad_probability else b, c, *blocks)
        use_tma = descriptors is not None

    def launch() -> None:
        if use_tma and descriptors is None:
            triton.set_allocator(
                lambda size, alignment, stream: torch.empty(size, dtype=torch.uint8, device=lhs.device)
            )
        launch_program_tiles(
            _contract,
            programs,
            *(descriptors if descriptors is not None else (lhs, rhs, output)),
            panel.table,
            panel.table.shape[0],
            panel.heads,
            panel.degree,
            *blocks,
            supported_triton_dot_precision(precision, target) if lhs.dtype == torch.float32 else "ieee",
            grad_probability,
            grad_value,
            accumulate,
            use_tma,
            panel.matrix_shape,
            panel.aligned_tokens and not use_tma,
            panel.aligned_features and not use_tma,
            num_warps=tile.num_warps,
            num_stages=tile.num_stages,
        )

    if use_tma and descriptors is None:
        copy_context().run(launch)
    else:
        launch()
    return output


@triton.jit
def _restore_rows(
    source,
    dest,
    table,
    count,
    degree: tl.constexpr,
    width: tl.constexpr,
    block_rows: tl.constexpr,
    block_seqs: tl.constexpr,
    block_width: tl.constexpr,
    program_start=None,
):
    tile = paged_program_id(program_start)
    width_tiles: tl.constexpr = tl.cdiv(width, block_width)
    rows, keyed, head_stride, live = segment_rows(
        table, count, tile // width_tiles, PROJECTION_END, block_rows, block_seqs, degree
    )
    columns = tile % width_tiles * block_width + tl.arange(0, block_width)
    offsets = keyed[:, None] + (columns // degree * head_stride + columns % degree)[None, :]
    active = live[:, None] & (columns[None, :] < width)
    value = tl.load(source + offsets, active, other=0)
    tl.store(dest + rows[:, None] * width + columns[None, :], value, active)


def restore_rows(panel: PackedPanel, value: Tensor, rows: int) -> Tensor:
    width = panel.heads * panel.degree
    block_rows, _, _ = _dense_projection_rows(cuda_device_caps(value.device), value.dtype)
    block_width = max(16, min(64, next_power_of_two(width)))
    result = value.new_empty((rows, width))
    launch_program_tiles(
        _restore_rows,
        panel.projection_tiles * ceil_div(width, block_width),
        value,
        result,
        panel.table,
        panel.table.shape[0],
        panel.degree,
        width,
        block_rows,
        panel.block_seqs,
        block_width,
        num_warps=4,
    )
    return result
