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

from oops.runtime import (
    HALF_DTYPES,
    autograd_function_active,
    empty_contiguous,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import plain_tensor_call, zeros_with_dependency

from ...csr import canonical_segment_ids
from ...csr.layout import restore_edge_rows
from ...csr.triton.backend import rows_per_edge, sum_csr
from .execution import (
    _launch_segment_max,
    _launch_segment_max_backward,
    _launch_segment_softmax,
    _launch_segment_softmax_backward,
    _launch_segment_sum_backward,
    _max_saved_counts,
    _softmax_saved_buffers,
)
from .generic import _execute_segment_sum_forward


def triton_segment_sum(
    values: Tensor,
    row_offsets: Tensor,
    out_segments: int,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    # Keep schema SymInt extents symbolic; int() would specialize them.
    if tensors_need_grad(values):
        if plain_tensor_call(values, row_offsets):
            return _SegmentSum.apply(values, row_offsets, segment_ids, out_segments, inferred_segments)
        return _segment_sum_csr_forward(values, row_offsets, segment_ids, out_segments, inferred_segments)
    compiling = is_compiling()
    value_type = type(values)
    external_fake = (
        not compiling and value_type is not Tensor and value_type is not torch.nn.Parameter and is_external_fake(values)
    )
    if compiling or external_fake or not plain_tensor_call(values, row_offsets):
        return _segment_sum_csr_forward(values, row_offsets, segment_ids, out_segments, inferred_segments)
    return sum_csr(values, row_offsets, out_segments, inferred_segments, segment_ids)


@torch.library.custom_op("oops::_segment_sum_csr", mutates_args=(), device_types="cuda")
def _segment_sum_csr_forward(
    values: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
) -> Tensor:
    return _execute_segment_sum_forward(values, row_offsets, segment_ids, out_segments, inferred_segments)


@torch.library.register_fake(_segment_sum_csr_forward)
def _segment_sum_csr_forward_fake(
    values: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
) -> Tensor:
    del row_offsets, segment_ids, inferred_segments
    return empty_contiguous((out_segments, *values.shape[1:]), device=values.device, dtype=values.dtype)


def _segment_sum_csr_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor | None, int, int],
    output: Tensor,
) -> None:
    values, row_offsets, segment_ids, _out_segments, inferred_segments = inputs
    del output
    ctx.empty_shape = values.shape if statically_known_true(values.numel() == 0) else None
    if ctx.empty_shape is None:
        ctx.save_for_backward(row_offsets, segment_ids)
    ctx.num_edges = values.shape[0]
    ctx.inferred_segments = inferred_segments


def _segment_sum_csr_forward_autograd_backward(ctx, upstream: Tensor) -> tuple[Tensor, None, None, None, None]:
    if ctx.empty_shape is not None:
        if not torch.is_grad_enabled():
            return (
                torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.empty_shape),
                None,
                None,
                None,
                None,
            )
        return zeros_with_dependency(upstream, ctx.empty_shape, compact=True), None, None, None, None
    row_offsets, cached_segment_ids = ctx.saved_tensors
    if not torch.is_grad_enabled():
        grad_values = (
            _segment_sum_csr_backward(upstream, row_offsets, ctx.num_edges, ctx.inferred_segments, cached_segment_ids)
            if _opaque_segment_backward(upstream)
            else _launch_segment_sum_backward(
                upstream, row_offsets, ctx.num_edges, ctx.inferred_segments, cached_segment_ids
            )
        )
        return grad_values, None, None, None, None
    shape = (ctx.num_edges, *upstream.shape[1:])
    if any(statically_known_true(size == 0) for size in shape):
        return zeros_with_dependency(upstream, shape, compact=True), None, None, None, None
    segment_ids = canonical_segment_ids(
        row_offsets, ctx.num_edges, cached_segment_ids, feature_shape=tuple(upstream.shape[1:])
    )
    grad_values = rows_per_edge(upstream, segment_ids, ctx.inferred_segments)
    return restore_edge_rows(grad_values, ctx.num_edges), None, None, None, None


torch.library.register_autograd(
    _segment_sum_csr_forward,
    _segment_sum_csr_forward_autograd_backward,
    setup_context=_segment_sum_csr_forward_setup_context,
)


class _SegmentSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, row_offsets, segment_ids, out_segments, inferred_segments):
        output = sum_csr(values, row_offsets, out_segments, inferred_segments, segment_ids)
        _segment_sum_csr_forward_setup_context(
            ctx, (values, row_offsets, segment_ids, out_segments, inferred_segments), output
        )
        return output

    backward = staticmethod(_segment_sum_csr_forward_autograd_backward)


@torch.library.custom_op("oops::_segment_sum_csr_backward", mutates_args=(), device_types="cuda")
def _segment_sum_csr_backward(
    upstream: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    return _launch_segment_sum_backward(upstream, row_offsets, num_edges, inferred_segments, segment_ids)


@torch.library.register_fake(_segment_sum_csr_backward)
def _segment_sum_csr_backward_fake(
    upstream: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    del row_offsets, inferred_segments, segment_ids
    return empty_contiguous((num_edges, *upstream.shape[1:]), device=upstream.device, dtype=upstream.dtype)


def triton_segment_max(
    values: Tensor,
    row_offsets: Tensor,
    out_segments: int,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    save_counts = tensors_need_grad(values) or autograd_function_active(values)
    if save_counts:
        if plain_tensor_call(values, row_offsets):
            return _SegmentMax.apply(values, row_offsets, segment_ids, out_segments, inferred_segments)
        return _segment_max_csr_forward(values, row_offsets, segment_ids, out_segments, inferred_segments, True)[0]
    compiling = is_compiling()
    value_type = type(values)
    external_fake = (
        not compiling and value_type is not Tensor and value_type is not torch.nn.Parameter and is_external_fake(values)
    )
    if compiling or external_fake or not plain_tensor_call(values, row_offsets):
        return _segment_max_csr_forward(values, row_offsets, segment_ids, out_segments, inferred_segments, False)[0]
    return _launch_segment_max(values, row_offsets, out_segments, inferred_segments)[0]


@torch.library.custom_op("oops::_segment_max_csr_forward", mutates_args=(), device_types="cuda")
def _segment_max_csr_forward(
    values: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
    save_counts: bool,
) -> tuple[Tensor, Tensor]:
    del segment_ids
    return _launch_segment_max(values, row_offsets, out_segments, inferred_segments, save_counts=save_counts)


@torch.library.register_fake(_segment_max_csr_forward)
def _segment_max_csr_forward_fake(
    values: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    out_segments: int,
    inferred_segments: int,
    save_counts: bool,
) -> tuple[Tensor, Tensor]:
    del row_offsets, segment_ids
    rows = torch.sym_min(inferred_segments, values.shape[0]) if save_counts else 0
    return (
        empty_contiguous((out_segments, *values.shape[1:]), device=values.device, dtype=values.dtype),
        _max_saved_counts(values, rows),
    )


def _save_max_context(
    ctx,
    values: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    maxima: Tensor,
    counts: Tensor,
    inferred_segments: int,
) -> None:
    ctx.empty_shape = values.shape if statically_known_true(values.numel() == 0) else None
    if ctx.empty_shape is None:
        ctx.save_for_backward(values, row_offsets, segment_ids, maxima, counts)
    ctx.inferred_segments = inferred_segments


def _segment_max_csr_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor | None, int, int, bool],
    output: tuple[Tensor, Tensor],
) -> None:
    values, row_offsets, segment_ids, _out_segments, inferred_segments, _save_counts = inputs
    maxima, counts = output
    ctx.mark_non_differentiable(counts)
    ctx.set_materialize_grads(False)
    _save_max_context(ctx, values, row_offsets, segment_ids, maxima, counts, inferred_segments)


def _segment_max_csr_forward_autograd_backward(
    ctx, upstream: Tensor | None, _grad_counts: Tensor | None = None
) -> tuple[Tensor | None, None, None, None, None, None]:
    if upstream is None:
        return (None,) * 6
    if ctx.empty_shape is not None:
        grad_values = (
            zeros_with_dependency(upstream, ctx.empty_shape, compact=True)
            if torch.is_grad_enabled()
            else torch.zeros((), device=upstream.device, dtype=upstream.dtype).expand(ctx.empty_shape)
        )
        return grad_values, None, None, None, None, None
    values, row_offsets, cached_segment_ids, maxima, counts = ctx.saved_tensors
    if not torch.is_grad_enabled():
        grad_values = (
            _segment_max_csr_saved_backward(upstream, values, maxima, row_offsets, counts, ctx.inferred_segments)
            if _opaque_segment_backward(upstream)
            else _launch_segment_max_backward(upstream, values, maxima, row_offsets, counts, ctx.inferred_segments)
        )
        return grad_values, None, None, None, None, None
    if statically_known_true(values.numel() == 0):
        return zeros_with_dependency(upstream, values.shape, compact=True), None, None, None, None, None
    edges = values.shape[0]
    segment_ids = canonical_segment_ids(row_offsets, edges, cached_segment_ids, feature_shape=tuple(values.shape[1:]))
    maximum = restore_edge_rows(rows_per_edge(maxima, segment_ids, ctx.inferred_segments), edges)
    attained = (values == maximum) | (values.isnan() & maximum.isnan())
    count_dtype = torch.float32 if values.dtype in HALF_DTYPES else values.dtype
    attaining = _segment_sum_csr_forward(
        attained.to(count_dtype),
        row_offsets,
        cached_segment_ids,
        ctx.inferred_segments,
        ctx.inferred_segments,
    )
    # Zero tie counts occur only in unselected branches.
    divisor = restore_edge_rows(rows_per_edge(attaining, segment_ids, ctx.inferred_segments), edges).clamp(min=1)
    gathered_upstream = restore_edge_rows(rows_per_edge(upstream, segment_ids, ctx.inferred_segments), edges)
    grad_values = torch.where(attained, gathered_upstream / divisor, torch.zeros_like(gathered_upstream))
    return grad_values.to(values.dtype), None, None, None, None, None


torch.library.register_autograd(
    _segment_max_csr_forward,
    _segment_max_csr_forward_autograd_backward,
    setup_context=_segment_max_csr_forward_setup_context,
)


class _SegmentMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, row_offsets, segment_ids, out_segments, inferred_segments):
        output, counts = _launch_segment_max(values, row_offsets, out_segments, inferred_segments, save_counts=True)
        _save_max_context(ctx, values, row_offsets, segment_ids, output, counts, inferred_segments)
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _segment_max_csr_forward_autograd_backward(ctx, upstream)[:5]


@torch.library.custom_op("oops::_segment_max_csr_saved_backward", mutates_args=(), device_types="cuda")
def _segment_max_csr_saved_backward(
    upstream: Tensor,
    values: Tensor,
    maxima: Tensor,
    row_offsets: Tensor,
    counts: Tensor,
    inferred_segments: int,
) -> Tensor:
    return _launch_segment_max_backward(upstream, values, maxima, row_offsets, counts, inferred_segments)


@torch.library.register_fake(_segment_max_csr_saved_backward)
def _segment_max_csr_saved_backward_fake(
    upstream: Tensor,
    values: Tensor,
    maxima: Tensor,
    row_offsets: Tensor,
    counts: Tensor,
    inferred_segments: int,
) -> Tensor:
    del upstream, maxima, row_offsets, counts, inferred_segments
    return empty_contiguous(values.shape, device=values.device, dtype=values.dtype)


def triton_segment_softmax(
    logits: Tensor,
    row_offsets: Tensor,
    inferred_segments: int,
    segment_ids: Tensor | None = None,
) -> Tensor:
    save_statistics = tensors_need_grad(logits) or autograd_function_active(logits)
    if save_statistics:
        if plain_tensor_call(logits, row_offsets):
            return _SegmentSoftmax.apply(logits, row_offsets, segment_ids, inferred_segments)
        return _segment_softmax_csr_forward(logits, row_offsets, segment_ids, inferred_segments, True)[0]
    compiling = is_compiling()
    logit_type = type(logits)
    external_fake = (
        not compiling and logit_type is not Tensor and logit_type is not torch.nn.Parameter and is_external_fake(logits)
    )
    if compiling or external_fake or not plain_tensor_call(logits, row_offsets):
        return _segment_softmax_csr_forward(logits, row_offsets, segment_ids, inferred_segments, False)[0]
    return _launch_segment_softmax(logits, row_offsets, inferred_segments)[0]


@torch.library.custom_op("oops::_segment_softmax_csr_forward", mutates_args=(), device_types="cuda")
def _segment_softmax_csr_forward(
    logits: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    inferred_segments: int,
    save_statistics: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del segment_ids
    return _launch_segment_softmax(logits, row_offsets, inferred_segments, save_statistics=save_statistics)


@torch.library.register_fake(_segment_softmax_csr_forward)
def _segment_softmax_csr_forward_fake(
    logits: Tensor,
    row_offsets: Tensor,
    segment_ids: Tensor | None,
    inferred_segments: int,
    save_statistics: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del row_offsets, segment_ids
    rows = torch.sym_min(inferred_segments, logits.shape[0]) if save_statistics else 0
    stats, pivots = _softmax_saved_buffers(logits, rows)
    return torch.empty(logits.shape, device=logits.device, dtype=logits.dtype), stats, pivots


def _segment_softmax_csr_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor | None, int, bool],
    output: tuple[Tensor, Tensor, Tensor],
) -> None:
    logits, row_offsets, segment_ids, inferred_segments, _save_statistics = inputs
    _, stats, pivots = output
    ctx.mark_non_differentiable(stats, pivots)
    ctx.set_materialize_grads(False)
    _save_softmax_context(ctx, logits, row_offsets, segment_ids, stats, pivots, inferred_segments)


def _save_softmax_context(ctx, logits, row_offsets, segment_ids, stats, pivots, inferred_segments):
    ctx.empty = statically_known_true(logits.numel() == 0)
    ctx.inferred_segments = inferred_segments
    if ctx.empty:
        ctx.save_for_backward(logits)
    else:
        ctx.save_for_backward(logits, row_offsets, segment_ids, stats, pivots)


@torch.library.custom_op("oops::_segment_softmax_csr_backward", mutates_args=(), device_types="cuda")
def _segment_softmax_csr_backward(
    upstream: Tensor, logits: Tensor, row_offsets: Tensor, stats: Tensor, pivots: Tensor, inferred_segments: int
) -> Tensor:
    return _launch_segment_softmax_backward(upstream, logits, row_offsets, stats, pivots, inferred_segments)


@_segment_softmax_csr_backward.register_fake
def _segment_softmax_csr_backward_fake(upstream, logits, row_offsets, stats, pivots, inferred_segments):
    del upstream, row_offsets, stats, pivots, inferred_segments
    return torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)


def _empty_softmax_vjp(logits: Tensor, upstream: Tensor) -> Tensor:
    return logits * 0 + upstream * 0


def _differentiable_softmax_backward(logits, upstream, row_offsets, segment_ids, stats, pivots, inferred_segments):
    if statically_known_true(logits.numel() == 0):
        return _empty_softmax_vjp(logits, upstream)
    edges = logits.shape[0]
    cached_segment_ids = segment_ids
    segment_ids = canonical_segment_ids(row_offsets, edges, cached_segment_ids, feature_shape=tuple(logits.shape[1:]))
    active_edges = segment_ids.shape[0]
    logits = restore_edge_rows(logits, active_edges)
    upstream = restore_edge_rows(upstream, active_edges)
    covered = (segment_ids < inferred_segments).reshape((active_edges,) + (1,) * (logits.ndim - 1))
    work_dtype = torch.float64 if logits.dtype is torch.float64 else torch.float32
    records = stats.shape[0]
    saved_ids = segment_ids
    if not statically_known_true(records == inferred_segments):
        starts = row_offsets.index_select(0, segment_ids.to(torch.int64)).to(torch.int64)
        use_starts = torch.sym_ite(records < inferred_segments, 1, 0)
        saved_ids = segment_ids + use_starts * (starts - segment_ids)
        saved_ids = torch.where(segment_ids < inferred_segments, saved_ids, records)
    maximum = rows_per_edge(stats[:, 0], saved_ids, records)
    shifted = torch.where(covered, logits.to(work_dtype) - maximum, -float("inf"))
    numerator = shifted.exp()

    def row_sum(values):
        return _segment_sum_csr_forward(
            restore_edge_rows(values, edges).contiguous(),
            row_offsets,
            cached_segment_ids,
            inferred_segments,
            inferred_segments,
        )

    mass = rows_per_edge(row_sum(numerator), segment_ids, inferred_segments)
    mass = torch.where(covered, mass, 1)
    probs = numerator / mass
    work_upstream = torch.where(covered, upstream.to(work_dtype), 0.0)
    dominant = covered & rows_per_edge(stats[:, 1] == 1, saved_ids, records)
    indices = torch.where(dominant, rows_per_edge(pivots, saved_ids, records), 0)
    center = (
        work_upstream.flatten(1).gather(0, indices.flatten(1)).reshape_as(work_upstream)
        if logits.ndim > 1
        else work_upstream.gather(0, indices)
    )
    centered = work_upstream - torch.where(dominant, center, 0.0)
    mean = rows_per_edge(row_sum(probs * centered), segment_ids, inferred_segments)
    gradient = probs * (centered - mean)
    return restore_edge_rows(torch.where(covered, gradient, 0).to(logits.dtype), edges)


def _segment_softmax_csr_forward_autograd_backward(ctx, upstream: Tensor | None, _grad_stats=None, _grad_pivots=None):
    if upstream is None:
        return (None,) * 5
    if ctx.empty:
        (logits,) = ctx.saved_tensors
        gradient = (
            _empty_softmax_vjp(logits, upstream)
            if torch.is_grad_enabled()
            else torch.empty(logits.shape, device=logits.device, dtype=logits.dtype)
        )
        return gradient, None, None, None, None
    logits, row_offsets, segment_ids, stats, pivots = ctx.saved_tensors
    segments = ctx.inferred_segments
    if torch.is_grad_enabled():
        gradient = _differentiable_softmax_backward(logits, upstream, row_offsets, segment_ids, stats, pivots, segments)
    elif _opaque_segment_backward(upstream):
        gradient = _segment_softmax_csr_backward(upstream, logits, row_offsets, stats, pivots, segments)
    else:
        gradient = _launch_segment_softmax_backward(upstream, logits, row_offsets, stats, pivots, segments)
    return gradient, None, None, None, None


torch.library.register_autograd(
    _segment_softmax_csr_forward,
    _segment_softmax_csr_forward_autograd_backward,
    setup_context=_segment_softmax_csr_forward_setup_context,
)


class _SegmentSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, row_offsets, segment_ids, inferred_segments):
        output, stats, pivots = _launch_segment_softmax(logits, row_offsets, inferred_segments, save_statistics=True)
        _save_softmax_context(ctx, logits, row_offsets, segment_ids, stats, pivots, inferred_segments)
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _segment_softmax_csr_forward_autograd_backward(ctx, upstream)[:4]


def _opaque_segment_backward(upstream: Tensor) -> bool:
    return is_compiling() or functorch_transforms_active() or is_external_fake(upstream)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_segment_sum_csr",
    "_segment_sum_csr_backward",
    "_segment_max_csr_forward",
    "_segment_max_csr_saved_backward",
    "_segment_softmax_csr_forward",
    "_segment_softmax_csr_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
