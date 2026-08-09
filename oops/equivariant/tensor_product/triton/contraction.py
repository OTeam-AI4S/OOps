# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.core.math import ceil_div, next_power_of_two
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context
from oops.sparse.csr import canonical_segment_ids

from ..adjoint import _empty_tensor_product_adjoint
from .contraction_backward import _tensor_product_backward
from .coupling_schedule import _adjoint_block_size


def _direction_args(tangents: tuple[Tensor | None, ...] | None):
    # Zero omits a direction. The other signs encode logical negative views.
    if tangents is None:
        return None, (0, 0, 0)
    directions = tuple(None if t is None else (t, *t.stride()) for t in tangents)
    signs = tuple(0 if t is None else -1 if t.is_neg() else 1 for t in tangents)
    return directions, signs


def _contraction_backward(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor | None,
    segment_ids: Tensor | None,
    precision: str,
    needs: tuple[bool, bool, bool],
    *,
    segmented: bool,
    block_output: int,
    block_reduction: int,
    block_degree: int,
    num_warps: int,
    num_stages: int,
    row_offsets: Tensor | None = None,
    tangents: tuple[Tensor | None, ...] | None = None,
    shared_weight_programs: int = 0,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    need_features, need_basis, need_weights = needs
    if not (need_features or need_basis or need_weights):
        return None, None, None
    edges, channels, input_dim = features.shape
    bases, output_dim = basis.shape[-2:]
    outputs = upstream.shape[1]
    weight_shape = (edges, outputs, channels * bases)
    dtype = features.dtype
    double = dtype == torch.float64
    work_dtype = torch.float64 if double else torch.float32
    device = features.device

    with cuda_device_context(device):
        if not upstream.numel() or not edges or channels * input_dim * bases == 0:
            if weights is None:
                return (
                    torch.zeros_like(features) if need_features else None,
                    torch.zeros_like(basis) if need_basis else None,
                    features.new_zeros(()).expand(weight_shape) if need_weights else None,
                )
            df, db, dw = _empty_tensor_product_adjoint((features, basis, weights), needs)
            return df, db, dw

        if segmented:
            assert row_offsets is not None
            segment_ids = canonical_segment_ids(row_offsets, edges, segment_ids).resolve_neg().contiguous()

        # Both output axes become reduction axes in the adjoint.
        block_output = _adjoint_block_size(block_output, precision)
        block_degree = _adjoint_block_size(block_degree, precision)
        block_basis = min(block_reduction, next_power_of_two(bases))
        # Only partial sums that cross tiles need a work-precision buffer.
        df_dtype = work_dtype if bases > block_basis or output_dim > block_degree else dtype
        db_dtype = work_dtype if channels > block_reduction // block_basis else dtype
        dw_dtype = work_dtype if output_dim > block_degree else dtype
        programs = edges
        groups = 1
        if shared_weight_programs:
            tiles = ceil_div(outputs, block_output) * ceil_div(channels * bases, block_reduction)
            groups = min(edges, ceil_div(shared_weight_programs, tiles))
            weight_shape = (groups, outputs, channels * bases)
            dw_dtype = work_dtype if groups > 1 else dtype
            programs = max(tiles * groups, edges if need_features or need_basis else 0)
        df_buffer = torch.empty(features.shape, dtype=df_dtype, device=device) if need_features else features
        db_buffer = torch.empty(basis.shape, dtype=db_dtype, device=device) if need_basis else basis
        dw_buffer = torch.empty(weight_shape, dtype=dw_dtype, device=device) if need_weights else features

        read_weights = (need_features or need_basis) and weights is not None
        weights_operand = weights if read_weights else features
        weight_strides = weights.stride() if read_weights else (0, 0, 0)  # type: ignore[union-attr]
        negate_weights = bool(read_weights and weights.is_neg())  # type: ignore[union-attr]
        directions, signs = _direction_args(tangents)

        _tensor_product_backward[(min(programs, CUDA_MAX_GRID_X),)](
            upstream,
            features,
            basis,
            weights_operand,
            segment_ids if segment_ids is not None else features,
            df_buffer,
            db_buffer,
            dw_buffer,
            directions,
            upstream.shape[0],
            edges,
            groups,
            *upstream.stride(),
            *features.stride(),
            *basis.stride(),
            *weight_strides,
            channels,
            input_dim,
            bases,
            outputs,
            output_dim,
            DOUBLE=double,
            NEGATE_UPSTREAM=upstream.is_neg(),
            NEGATE_FEATURES=features.is_neg(),
            NEGATE_BASIS=basis.is_neg(),
            NEGATE_WEIGHTS=negate_weights,
            DIRECTION_SIGNS=signs,
            NEED_FEATURES=need_features,
            NEED_BASIS=need_basis,
            NEED_WEIGHTS=need_weights and not shared_weight_programs,
            SHARED_WEIGHTS=bool(shared_weight_programs),
            SEGMENTED=segmented,
            INPUT_PRECISION=precision,
            BLOCK_OUT=block_output,
            BLOCK_K=block_reduction,
            BLOCK_BASIS=block_basis,
            BLOCK_DIM=block_degree,
            num_warps=num_warps,
            num_stages=min(num_stages, ceil_div(outputs, block_output)),
        )

        df = df_buffer.to(dtype) if need_features else None
        db = db_buffer.to(dtype) if need_basis else None
        if groups > 1:
            dw_buffer = dw_buffer.sum(0, keepdim=True)
        dw = dw_buffer.to(dtype) if need_weights else None
        return df, db, dw
