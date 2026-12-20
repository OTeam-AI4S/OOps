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

from oops.core._math import _ceil_div
from oops.runtime import CUDA_MAX_GRID_X, cuda_device_context
from oops.sparse.csr import canonical_segment_ids

from ..adjoint import _empty_tensor_product_adjoint
from .contraction_backward import _tensor_product_backward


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
    row_offsets: Tensor | None = None,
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

        df_buffer = torch.zeros(features.shape, dtype=work_dtype, device=device) if need_features else features
        db_buffer = torch.zeros(basis.shape, dtype=work_dtype, device=device) if need_basis else basis
        dw_buffer = torch.empty(weight_shape, dtype=work_dtype, device=device) if need_weights else features

        read_weights = (need_features or need_basis) and weights is not None
        weights_operand = weights if read_weights else features
        weight_strides = weights.stride() if read_weights else (0, 0, 0)  # type: ignore[union-attr]
        negate_weights = bool(read_weights and weights.is_neg())  # type: ignore[union-attr]

        k_tiles = _ceil_div(channels * bases, block_reduction)
        programs = edges * k_tiles
        _tensor_product_backward[(min(programs, CUDA_MAX_GRID_X),)](
            upstream,
            features,
            basis,
            weights_operand,
            segment_ids if segment_ids is not None else features,
            df_buffer,
            db_buffer,
            dw_buffer,
            upstream.shape[0],
            edges,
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
            NEED_FEATURES=need_features,
            NEED_BASIS=need_basis,
            NEED_WEIGHTS=need_weights,
            SEGMENTED=segmented,
            INPUT_PRECISION=precision,
            BLOCK_OUT=block_output,
            BLOCK_K=block_reduction,
            BLOCK_DIM=block_degree,
            num_warps=num_warps,
        )

        df = (df_buffer.to(dtype) if work_dtype != dtype else df_buffer) if need_features else None
        db = (db_buffer.to(dtype) if work_dtype != dtype else db_buffer) if need_basis else None
        dw = (dw_buffer.to(dtype) if work_dtype != dtype else dw_buffer) if need_weights else None
        return df, db, dw
