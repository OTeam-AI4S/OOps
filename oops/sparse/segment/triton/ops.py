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
    empty_contiguous,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import (
    plain_tensor_call,
    zeros_with_dependency,
)

from ...csr import canonical_segment_ids
from ...csr.layout import restore_edge_rows
from ...csr.triton.backend import rows_per_edge, sum_csr
from .generic import _execute_segment_sum_forward, _launch_segment_backward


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
    if compiling or external_fake:
        return _segment_sum_csr_forward(values, row_offsets, segment_ids, out_segments, inferred_segments)
    return sum_csr(values, row_offsets, out_segments, inferred_segments, segment_ids)


@torch.library.custom_op("oops::_segment_sum_csr_forward", mutates_args=(), device_types="cuda")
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


def _segment_sum_csr_forward_autograd_backward(ctx, grad_out: Tensor) -> tuple[Tensor, None, None, None, None]:
    if ctx.empty_shape is not None:
        return zeros_with_dependency(grad_out, ctx.empty_shape, compact=True), None, None, None, None
    row_offsets, cached_segment_ids = ctx.saved_tensors
    if not torch.is_grad_enabled():
        return (
            _run_segment_backward(
                grad_out,
                grad_out,
                grad_out,
                row_offsets,
                ctx.num_edges,
                ctx.inferred_segments,
                "sum",
                cached_segment_ids,
            ),
            None,
            None,
            None,
            None,
        )
    shape = (ctx.num_edges, *grad_out.shape[1:])
    if any(statically_known_true(size == 0) for size in shape):
        return zeros_with_dependency(grad_out, shape, compact=True), None, None, None, None
    segment_ids = canonical_segment_ids(
        row_offsets, ctx.num_edges, cached_segment_ids, feature_shape=tuple(grad_out.shape[1:])
    )
    grad_values = rows_per_edge(grad_out, segment_ids, ctx.inferred_segments)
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


@torch.library.custom_op("oops::_segment_csr_backward", mutates_args=(), device_types="cuda")
def _segment_csr_backward(
    grad_out: Tensor,
    values: Tensor,
    output: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    reduction: str,
    segment_ids: Tensor | None = None,
) -> Tensor:
    return _launch_segment_backward(
        grad_out, values, output, row_offsets, num_edges, inferred_segments, reduction, segment_ids=segment_ids
    )


def _run_segment_backward(
    grad_out: Tensor,
    values: Tensor,
    output: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    reduction: str,
    segment_ids: Tensor | None = None,
) -> Tensor:
    grad_type = type(grad_out)
    opaque = (
        is_compiling()
        or functorch_transforms_active()
        or (grad_type is not Tensor and grad_type is not torch.nn.Parameter and is_external_fake(grad_out))
    )
    if opaque:
        return _segment_csr_backward(
            grad_out, values, output, row_offsets, num_edges, inferred_segments, reduction, segment_ids
        )
    return _launch_segment_backward(
        grad_out, values, output, row_offsets, num_edges, inferred_segments, reduction, segment_ids=segment_ids
    )


@torch.library.register_fake(_segment_csr_backward)
def _segment_csr_backward_fake(
    grad_out: Tensor,
    values: Tensor,
    output: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    reduction: str,
    segment_ids: Tensor | None = None,
) -> Tensor:
    del grad_out, output, row_offsets, inferred_segments, reduction, segment_ids
    return empty_contiguous((num_edges, *values.shape[1:]), device=values.device, dtype=values.dtype)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_segment_csr_backward", torch.library.fallthrough_kernel)
_NEGATIVE_DISPATCH.impl("_segment_sum_csr_forward", torch.library.fallthrough_kernel)
