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

from ..composed import _empty_tensor_product_adjoint
from .contraction_backward import _feature_basis_backward, _weight_backward

_FEATURE_PARTIAL_BYTES = 64 << 20


def _contraction_backward(
    grad: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    segment_ids: Tensor | None,
    precision: str,
    needs: tuple[bool, bool, bool],
    *,
    segmented: bool,
    block_channels: int,
    block_input: int,
    block_output: int,
    block_reduction: int,
    block_degree: int,
    feature_num_warps: int,
    weight_num_warps: int,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    need_features, need_basis, need_weights = needs
    edges, channels, input_dim = features.shape
    bases, output_dim = basis.shape[-2:]
    outputs = weights.shape[1]
    with cuda_device_context(features.device):
        if not grad.numel() or not edges or channels * input_dim * bases == 0:
            df, db, dw = _empty_tensor_product_adjoint((features, basis, weights), needs)
            return df, db, dw
        df = torch.empty_like(features, memory_format=torch.contiguous_format) if need_features else None
        db = torch.empty_like(basis, memory_format=torch.contiguous_format) if need_basis else None

        features, basis, weights = (value.resolve_neg() for value in (features, basis, weights))
        grad = grad.resolve_neg()
        grad_strides = None if grad.is_contiguous() else grad.stride()

        if need_features or need_basis:
            multiple_updates = bases > 1 or output_dim > block_degree
            partial = need_features and features.dtype != torch.float32 and multiple_updates
            input_span = min(input_dim, block_input) if partial else input_dim
            for first_input in range(0, input_dim, input_span):
                last_input = min(input_dim, first_input + input_span)
                width = last_input - first_input
                wave_rows = max(1, _FEATURE_PARTIAL_BYTES // (channels * width * 4)) if partial else edges
                for first in range(0, edges, wave_rows):
                    last = min(edges, first + wave_rows)
                    f = features[first:last, :, first_input:last_input]
                    b = basis[first:last, first_input:last_input]
                    w = weights[first:last]
                    upstream = grad if segmented else grad[first:last]
                    ids = segment_ids[first:last] if segment_ids is not None else f
                    feature_destination = df[first:last, :, first_input:last_input] if df is not None else None
                    gf = (
                        torch.empty((last - first, channels, width), device=features.device, dtype=torch.float32)
                        if partial
                        else feature_destination if feature_destination is not None else f
                    )
                    gb = db[first:last, first_input:last_input] if db is not None else b
                    programs = (last - first) * _ceil_div(width, block_input)
                    _feature_basis_backward[(min(programs, CUDA_MAX_GRID_X),)](
                        f,
                        b,
                        w,
                        upstream,
                        ids,
                        gf,
                        gb,
                        upstream.shape[0],
                        last - first,
                        gf.stride(0) if need_features else 0,
                        gf.stride(1) if need_features else 0,
                        gb.stride(0) if need_basis else 0,
                        *f.stride(),
                        *b.stride(),
                        *w.stride(),
                        channels,
                        width,
                        bases,
                        outputs,
                        output_dim,
                        need_features,
                        need_basis,
                        block_channels,
                        block_input,
                        block_output,
                        block_degree,
                        precision,
                        segmented,
                        grad_strides,
                        num_warps=feature_num_warps,
                    )
                    if partial:
                        assert feature_destination is not None
                        feature_destination.copy_(gf)
                    del gf, gb, f, b, w, upstream, ids, feature_destination

        dw = torch.empty_like(weights, memory_format=torch.contiguous_format) if need_weights else None
        if need_weights:
            programs = edges * _ceil_div(outputs, block_output) * _ceil_div(channels * bases, block_reduction)
            _weight_backward[(min(programs, CUDA_MAX_GRID_X),)](
                features,
                basis,
                grad,
                segment_ids if segment_ids is not None else features,
                dw,
                grad.shape[0],
                edges,
                *features.stride(),
                *basis.stride(),
                channels,
                input_dim,
                bases,
                outputs,
                output_dim,
                block_output,
                block_reduction,
                block_degree,
                precision,
                segmented,
                grad_strides,
                num_warps=weight_num_warps,
            )
        return df, db, dw
