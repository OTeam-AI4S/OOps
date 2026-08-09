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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.core._math import encode_runtime_index_half
from oops.runtime import cuda_device_caps, cuda_device_context, empty_contiguous

from ...csr.triton.backend import flat_features, sum_backward_csr
from . import max_fixed, softmax_fixed
from .profiles import resolve_max_fragments, resolve_softmax_fragments


def _max_saved_counts(values: Tensor, rows: int) -> Tensor:
    dtype = max_fixed._saved_count_dtype(values.dtype)
    shape = (rows, *values.shape[1:])
    if statically_known_true(rows == 0) or statically_known_true(values.numel() == 0):
        return torch.empty_strided(shape, (0,) * len(shape), device=values.device, dtype=dtype)
    return torch.empty(shape, device=values.device, dtype=dtype)


def _launch_segment_max(
    values: Tensor,
    row_offsets: Tensor,
    out_segments: int,
    inferred_segments: int,
    *,
    save_counts: bool = False,
) -> tuple[Tensor, Tensor]:
    rows = min(inferred_segments, values.shape[0]) if save_counts else 0
    if values.numel() == 0 or inferred_segments == 0:
        shape = (out_segments, *values.shape[1:])
        if out_segments == 0 or 0 in values.shape[1:]:
            output = empty_contiguous(shape, device=values.device, dtype=values.dtype)
        else:
            output = torch.full(shape, -float("inf"), device=values.device, dtype=values.dtype)
        return output, _max_saved_counts(values, rows)
    with cuda_device_context(values.device):
        target = cuda_device_caps(values.device)
        output, counts = max_fixed._launch_forward(
            values,
            row_offsets.resolve_neg().contiguous(),
            out_segments,
            inferred_segments,
            target.resources.multiprocessor_count or 1,
            resolve_max_fragments(target),
            save_counts=save_counts,
        )
        return output, (_max_saved_counts(values, 0) if counts is None else counts)


def _softmax_saved_buffers(logits: Tensor, rows: int) -> tuple[Tensor, Tensor]:
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    pivots = torch.empty((rows, *logits.shape[1:]), device=logits.device, dtype=torch.int64)
    shape = (rows, 2, *logits.shape[1:])
    if statically_known_true(rows == 0) or statically_known_true(logits.numel() == 0):
        stats = torch.empty_strided(shape, (0,) * len(shape), device=logits.device, dtype=dtype)
    else:
        stats = torch.empty(shape, device=logits.device, dtype=dtype)
    return stats, pivots


def _prepare_softmax_logits(logits: Tensor, output: Tensor) -> Tensor:
    if logits.shape[0] > 1 and logits.stride(0) == 0:
        return logits[:1].resolve_neg().contiguous().expand(logits.shape)
    if logits.is_contiguous() and not logits.is_neg():
        return logits
    # Each fragment reduces its own edges before overwriting them.
    return output.copy_(logits)


def _launch_segment_softmax(
    logits: Tensor,
    row_offsets: Tensor,
    inferred_segments: int,
    *,
    save_statistics: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    rows = min(inferred_segments, logits.shape[0]) if save_statistics else 0
    stats, pivots = _softmax_saved_buffers(logits, rows)
    if logits.numel() == 0:
        return torch.empty(logits.shape, device=logits.device, dtype=logits.dtype), stats, pivots
    if inferred_segments == 0:
        return torch.zeros(logits.shape, device=logits.device, dtype=logits.dtype), stats, pivots
    with cuda_device_context(logits.device):
        out = torch.empty_like(logits, memory_format=torch.contiguous_format)
        logits = _prepare_softmax_logits(logits, out)
        target = cuda_device_caps(logits.device)
        softmax_fixed._launch(
            logits,
            logits,
            out,
            row_offsets.resolve_neg().contiguous(),
            inferred_segments,
            flat_features(logits),
            target.resources.multiprocessor_count or 1,
            resolve_softmax_fragments(target),
            backward=False,
            statistics=stats if save_statistics else None,
            pivots=pivots if save_statistics else None,
        )
        return out, stats, pivots


def _prepare_softmax_upstream(upstream: Tensor) -> tuple[Tensor, bool]:
    broadcast = not upstream.is_contiguous() and all(
        size == 1 or stride == 0 for size, stride in zip(upstream.shape, upstream.stride(), strict=True)
    )
    if broadcast:
        upstream = upstream.as_strided((1,), (0,))
    return upstream.contiguous().resolve_neg(), broadcast


def _backward_layout(tensor: Tensor, *, allow_broadcast_rows: bool = False) -> tuple[int, int, int, int] | None:
    pitch = tensor.stride(0)
    if tensor.is_contiguous() or (pitch == 0 and not allow_broadcast_rows):
        return None
    feature_stride = None
    expected = 1
    for extent, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:]), strict=True):
        if extent == 1:
            continue
        if feature_stride is None:
            feature_stride = expected = stride
        if stride != expected:
            return None
        expected *= extent
    if pitch == 0 and not feature_stride:
        return None
    if feature_stride is None:
        feature_stride = 1
    return (
        encode_runtime_index_half(pitch),
        encode_runtime_index_half(pitch >> 32),
        encode_runtime_index_half(feature_stride),
        encode_runtime_index_half(feature_stride >> 32),
    )


def _launch_segment_softmax_backward(
    upstream: Tensor, logits: Tensor, row_offsets: Tensor, stats: Tensor, pivots: Tensor, inferred_segments: int
) -> Tensor:
    if logits.numel() == 0:
        return torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
    if inferred_segments == 0:
        return torch.zeros(logits.shape, device=logits.device, dtype=logits.dtype)
    with cuda_device_context(logits.device):
        target = cuda_device_caps(logits.device)
        gradient = torch.empty_like(logits, memory_format=torch.contiguous_format)
        logits_layout = _backward_layout(logits)
        upstream_layout = _backward_layout(upstream, allow_broadcast_rows=True)
        if logits_layout is None:
            logits = _prepare_softmax_logits(logits, gradient)
        if upstream_layout is None:
            prepared_upstream, broadcast_upstream = _prepare_softmax_upstream(upstream)
        else:
            prepared_upstream, broadcast_upstream = upstream, False
        softmax_fixed._launch(
            logits,
            prepared_upstream,
            gradient,
            row_offsets.resolve_neg().contiguous(),
            inferred_segments,
            flat_features(logits),
            target.resources.multiprocessor_count or 1,
            resolve_softmax_fragments(target),
            backward=True,
            broadcast_upstream=broadcast_upstream,
            values_layout=logits_layout,
            upstream_layout=upstream_layout,
            statistics=stats.resolve_neg().contiguous(),
            pivots=pivots.resolve_neg().contiguous(),
        )
        return gradient


def _launch_segment_sum_backward(
    upstream: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    return sum_backward_csr(upstream, row_offsets, num_edges, inferred_segments, segment_ids)


def _launch_segment_max_backward(
    upstream: Tensor,
    values: Tensor,
    maxima: Tensor,
    row_offsets: Tensor,
    counts: Tensor,
    inferred_segments: int,
) -> Tensor:
    with cuda_device_context(values.device):
        num_edges = values.shape[0]
        if values.numel() == 0:
            return empty_contiguous((num_edges, *values.shape[1:]), device=values.device, dtype=values.dtype)
        if inferred_segments == 0:
            return torch.zeros((num_edges, *values.shape[1:]), device=values.device, dtype=values.dtype)
        row_offsets = row_offsets.resolve_neg().contiguous()
        grad_values = torch.empty((num_edges, *values.shape[1:]), device=values.device, dtype=values.dtype)
        target = cuda_device_caps(values.device)
        multiprocessors = target.resources.multiprocessor_count or 1
        max_fixed._launch_backward(
            values,
            row_offsets,
            maxima.resolve_neg().contiguous(),
            upstream,
            grad_values,
            inferred_segments,
            multiprocessors,
            resolve_max_fragments(target),
            counts.resolve_neg().contiguous(),
        )
        return grad_values
