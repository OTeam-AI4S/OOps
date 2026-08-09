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

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor

from oops.runtime import HALF_DTYPES, compact_shape, float32_accumulating_matmul, zeros_with_dependency

from .precision import _pair_weight

_NESTED_METADATA_SCHEMA = (
    "(Tensor pair_rows, Tensor pair_offsets, SymInt total_pair_rows, "
    "Tensor token_offsets, SymInt total_token_rows, SymInt? static_pair_tokens) -> Tensor"
)


@torch.library.custom_op(
    "oops::_canonicalize_factorized_linear_nested_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_METADATA_SCHEMA,
)
def _canonicalize_factorized_linear_nested_metadata(
    pair_rows: Tensor,
    pair_offsets: Tensor,
    total_pair_rows: int,
    token_offsets: Tensor,
    total_token_rows: int,
    static_pair_tokens: int | None,
) -> Tensor:
    _validate_factorized_linear_nested_metadata(
        pair_rows,
        pair_offsets,
        total_pair_rows,
        token_offsets,
        total_token_rows,
        static_pair_tokens,
    )
    return torch.ones((), dtype=torch.bool)


def _validate_factorized_linear_nested_metadata(
    pair_rows: Tensor,
    pair_offsets: Tensor,
    total_pair_rows: int,
    token_offsets: Tensor,
    total_token_rows: int,
    static_pair_tokens: int | None,
) -> None:
    for name, offsets in (
        ("pair row", pair_rows),
        ("pair packed", pair_offsets),
        ("token", token_offsets),
    ):
        if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
            raise ValueError(f"factorized_linear nested {name} offsets must be one-dimensional CPU int64")
        if offsets.numel() == 0:
            raise ValueError(f"factorized_linear nested {name} offsets must include the initial zero")
    if pair_rows.shape != pair_offsets.shape or pair_rows.shape != token_offsets.shape:
        raise ValueError("factorized_linear pair and token layouts must contain the same sample count")
    if int(token_offsets[0]) != 0 or int(pair_offsets[0]) != 0:
        raise ValueError("factorized_linear nested offsets must start at zero")
    if not torch.equal(pair_rows, token_offsets):
        raise ValueError("factorized_linear pair and token elements must have the same N_i per sample")
    sizes = token_offsets[1:] - token_offsets[:-1]
    if bool(torch.any(sizes < 0)):
        raise ValueError("factorized_linear nested offsets must be nondecreasing")
    if static_pair_tokens is not None and bool(torch.any(sizes != static_pair_tokens)):
        raise ValueError("factorized_linear nested pair elements must be square (N_i, N_i) per sample")
    if not torch.equal(pair_offsets[1:] - pair_offsets[:-1], sizes.square()):
        raise ValueError("factorized_linear nested pair elements must be square (N_i, N_i) per sample")
    if int(pair_offsets[-1]) != total_pair_rows or int(token_offsets[-1]) != total_token_rows:
        raise ValueError("factorized_linear nested offsets do not cover their packed values")


@torch.library.register_fake(_canonicalize_factorized_linear_nested_metadata)
def _canonicalize_factorized_linear_nested_metadata_fake(
    pair_rows: Tensor,
    pair_offsets: Tensor,
    total_pair_rows: int,
    token_offsets: Tensor,
    total_token_rows: int,
    static_pair_tokens: int | None,
) -> Tensor:
    del pair_offsets, total_pair_rows, token_offsets, total_token_rows, static_pair_tokens
    return torch.empty((), device=pair_rows.device, dtype=torch.bool)


def _sum_bias_gradient(upstream: Tensor, compute_dtype: torch.dtype, bias_dtype: torch.dtype) -> Tensor:
    sum_dtype = torch.float32 if compute_dtype in HALF_DTYPES else compute_dtype
    return upstream.sum(dim=tuple(range(upstream.ndim - 1)), dtype=sum_dtype).to(compute_dtype).to(bias_dtype)


def _flatten_operand(value: Tensor, dtype: torch.dtype) -> Tensor:
    return value.resolve_neg().to(dtype).flatten(0, -2)


def _reverse_token_columns(weight: Tensor, prefix: int, token_size: int) -> Tensor:
    left_end = prefix + token_size
    right_end = left_end + token_size
    return torch.cat(
        (weight[:, :prefix], weight[:, left_end:right_end], weight[:, prefix:left_end], weight[:, right_end:]),
        dim=-1,
    )


def _native_factorized_linear_backward(
    upstream: Tensor,
    pair_features: Tensor | None,
    token_features: Tensor | None,
    weight: Tensor | None,
    *,
    pair_size: int,
    token_size: int,
    dtypes: Sequence[torch.dtype],
    pair_prefix_size: int,
    has_bias: bool,
    needs: tuple[bool, bool, bool, bool],
    prepared_dtype: torch.dtype | None = None,
    bias_dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    shapes = (
        (*upstream.shape[:-1], pair_size),
        (*upstream.shape[:-2], token_size),
        (upstream.shape[-1], pair_size + 2 * token_size),
    )
    pair_dtype, token_dtype, weight_dtype = dtypes
    need_features = any(needs[:3])
    compute_dtype = prepared_dtype or (weight_dtype if need_features else upstream.dtype)
    resolved_bias_dtype = compute_dtype if bias_dtype is None else bias_dtype
    needs_pair, needs_token, needs_weight, needs_bias = needs
    want_bias = has_bias and needs_bias
    if upstream.numel() == 0:
        live = int(prepared_dtype is None)
        gradients = tuple(
            zeros_with_dependency(upstream, compact_shape(shape, live)).to(dtype) if needed else None
            for shape, dtype, needed in zip(shapes, dtypes, needs[:3], strict=True)
        )
        grad_bias = (
            zeros_with_dependency(upstream, compact_shape((upstream.shape[-1],), live)).to(resolved_bias_dtype)
            if want_bias
            else None
        )
        return gradients[0], gradients[1], gradients[2], grad_bias

    upstream = upstream.resolve_neg().to(compute_dtype)
    if not need_features:
        grad_bias = _sum_bias_gradient(upstream, compute_dtype, resolved_bias_dtype) if want_bias else None
        return None, None, None, grad_bias

    prefix = pair_prefix_size
    left_end = prefix + token_size
    right_end = left_end + token_size
    if needs_pair or needs_token:
        assert weight is not None
        weight = weight.resolve_neg().to(compute_dtype)

    grad_left = grad_right = None
    if needs_token or needs_weight:
        sum_dtype = torch.float32 if want_bias and compute_dtype in HALF_DTYPES else compute_dtype
        grad_left = upstream.sum(dim=-2, dtype=sum_dtype)
        grad_right = upstream.sum(dim=-3).to(compute_dtype)
        grad_bias = _sum_bias_gradient(grad_left, compute_dtype, resolved_bias_dtype) if want_bias else None
        grad_left = grad_left.to(compute_dtype)
    else:
        grad_bias = _sum_bias_gradient(upstream, compute_dtype, resolved_bias_dtype) if want_bias else None

    with torch.autocast(device_type="cuda", enabled=False):
        grad_pair = None
        if needs_pair:
            assert weight is not None
            grad_pair = (upstream @ _pair_weight(weight, prefix, right_end)).to(pair_dtype)

        grad_token = None
        if needs_token:
            assert grad_left is not None and grad_right is not None and weight is not None
            grad_token = (grad_left @ weight[:, prefix:left_end] + grad_right @ weight[:, left_end:right_end]).to(
                token_dtype
            )

        grad_weight = None
        if needs_weight:
            assert grad_left is not None and grad_right is not None
            assert pair_features is not None and token_features is not None
            flat_token = _flatten_operand(token_features, compute_dtype)
            flat_upstream = upstream.flatten(0, -2)
            grad_pair_weight = flat_upstream.transpose(0, 1) @ _flatten_operand(pair_features, compute_dtype)
            grad_left_weight = grad_left.flatten(0, -2).transpose(0, 1) @ flat_token
            grad_right_weight = grad_right.flatten(0, -2).transpose(0, 1) @ flat_token
            grad_weight = torch.cat(
                (grad_pair_weight[:, :prefix], grad_left_weight, grad_right_weight, grad_pair_weight[:, prefix:]),
                dim=-1,
            ).to(weight_dtype)

    return grad_pair, grad_token, grad_weight, grad_bias


def _native_factorized_linear_jvp(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    pair_prefix_size: int,
    grad_pair_features: Tensor | None,
    grad_token_features: Tensor | None,
    grad_weight: Tensor | None,
    grad_bias: Tensor | None,
) -> Tensor:
    pair_features = pair_features.resolve_neg()
    token_features = token_features.resolve_neg()
    weight = weight.resolve_neg()
    prefix = pair_prefix_size
    token_size = token_features.shape[-1]
    left_end = prefix + token_size
    right_end = left_end + token_size
    channels = weight.shape[0]
    batch, tokens, _, _ = pair_features.shape
    compute_dtype = torch.promote_types(pair_features.dtype, torch.float32)
    if grad_bias is not None and all(value is None for value in (grad_pair_features, grad_token_features, grad_weight)):
        bias_tangent = (grad_bias.resolve_neg().to(compute_dtype) + 0).to(pair_features.dtype)
        return bias_tangent.expand(*pair_features.shape[:-1], channels).contiguous()
    tangent = torch.zeros((batch * tokens * tokens, channels), device=pair_features.device, dtype=compute_dtype)
    if grad_pair_features is not None:
        tangent = tangent + float32_accumulating_matmul(
            grad_pair_features.resolve_neg().flatten(0, -2),
            _pair_weight(weight, prefix, right_end).transpose(0, 1),
        )
    if grad_weight is not None:
        tangent = tangent + float32_accumulating_matmul(
            pair_features.flatten(0, -2),
            _pair_weight(grad_weight.resolve_neg(), prefix, right_end).transpose(0, 1),
        )
    token_rows = token_features.flatten(0, -2)

    def token_tangent(start: int, end: int) -> Tensor:
        projected = torch.zeros((batch * tokens, channels), device=pair_features.device, dtype=compute_dtype)
        if grad_token_features is not None:
            projected = projected + float32_accumulating_matmul(
                grad_token_features.resolve_neg().flatten(0, -2),
                weight[:, start:end].transpose(0, 1),
            )
        if grad_weight is not None:
            projected = projected + float32_accumulating_matmul(
                token_rows,
                grad_weight.resolve_neg()[:, start:end].transpose(0, 1),
            )
        return projected.to(pair_features.dtype).to(compute_dtype).reshape(batch, tokens, channels)

    tangent = tangent.reshape(batch, tokens, tokens, channels)
    if grad_token_features is not None or grad_weight is not None:
        tangent = tangent + token_tangent(prefix, left_end).unsqueeze(-2)
        tangent = tangent + token_tangent(left_end, right_end).unsqueeze(-3)
    if grad_bias is not None:
        tangent = tangent + grad_bias.resolve_neg()
    return tangent.to(pair_features.dtype)


def _segmented_token_reduce(
    upstream: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    total_tokens: int,
) -> tuple[Tensor, Tensor]:
    lengths = token_offsets[1:] - token_offsets[:-1]
    token_reduction_lengths = torch.repeat_interleave(lengths, lengths, output_size=total_tokens)

    def sum_segments(values: Tensor) -> Tensor:
        return torch.segment_reduce(values.float().contiguous(), "sum", lengths=token_reduction_lengths).to(
            values.dtype
        )

    grad_left = sum_segments(upstream)
    pair_counts = lengths.square()
    samples = torch.repeat_interleave(
        torch.arange(lengths.shape[0], device=upstream.device, dtype=torch.int64),
        pair_counts,
        output_size=upstream.shape[0],
    )
    cell_starts = torch.repeat_interleave(pair_offsets[:-1], pair_counts, output_size=upstream.shape[0])
    local_cells = torch.arange(upstream.shape[0], device=upstream.device, dtype=torch.int64) - cell_starts
    cell_lengths = lengths.index_select(0, samples)
    transposed_cells = cell_starts + (local_cells % cell_lengths) * cell_lengths + local_cells // cell_lengths
    grad_right = sum_segments(upstream.index_select(0, transposed_cells))
    return grad_left, grad_right


def _native_segmented_factorized_linear_backward(
    upstream: Tensor,
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    anchor: Tensor,
    *,
    pair_size: int,
    token_rows: int,
    token_size: int,
    pair_prefix_size: int,
    has_bias: bool,
    needs: tuple[bool, bool, bool, bool],
    dtypes: Sequence[torch.dtype] = (),
    source_pair_shape: Sequence[int] = (),
    source_token_shape: Sequence[int] = (),
    reverse_tokens: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    prefix = pair_prefix_size
    left_end = prefix + token_size
    right_end = left_end + token_size
    channels = upstream.shape[-1]
    static_prefix = upstream.shape[1:-1]
    groups = prod(static_prefix)
    compute_dtype, pair_dtype, token_dtype, weight_dtype, bias_dtype = dtypes or (anchor.dtype,) * 5
    pair_shape = tuple(source_pair_shape) or (*upstream.shape[:-1], pair_size)
    token_shape = tuple(source_token_shape) or (token_rows, *static_prefix, token_size)
    needs_pair, needs_token, needs_weight, needs_bias = needs
    want_bias = has_bias and needs_bias
    if upstream.numel() == 0:
        live = int(not dtypes)
        shapes = (pair_shape, token_shape, (channels, pair_size + 2 * token_size), (channels,))
        gradient_dtypes = (pair_dtype, token_dtype, weight_dtype, bias_dtype)
        requested = (needs_pair, needs_token, needs_weight, want_bias)
        grads = tuple(
            zeros_with_dependency(upstream, compact_shape(shape, live)).to(dtype) if needed else None
            for shape, dtype, needed in zip(shapes, gradient_dtypes, requested, strict=True)
        )
        return grads[0], grads[1], grads[2], grads[3]

    upstream = upstream.resolve_neg().to(compute_dtype)
    if needs_pair or needs_token:
        weight = weight.resolve_neg()
        if reverse_tokens:
            weight = _reverse_token_columns(weight, prefix, token_size)
        weight = weight.to(compute_dtype)

    with torch.autocast(device_type="cuda", enabled=False):
        grad_pair = None
        if needs_pair:
            grad_pair = (upstream @ _pair_weight(weight, prefix, right_end)).reshape(pair_shape).to(pair_dtype)

        grad_left = grad_right = None
        if needs_token or needs_weight:
            grad_left, grad_right = _segmented_token_reduce(
                upstream.reshape(upstream.shape[0], groups * channels),
                token_offsets,
                pair_offsets,
                token_rows,
            )
            grad_left = grad_left.reshape(token_rows * groups, channels)
            grad_right = grad_right.reshape(token_rows * groups, channels)

        grad_token = None
        if needs_token:
            assert grad_left is not None and grad_right is not None
            grad_token = (
                (grad_left @ weight[:, prefix:left_end] + grad_right @ weight[:, left_end:right_end])
                .reshape(token_shape)
                .to(token_dtype)
            )

        grad_weight = None
        if needs_weight:
            assert grad_left is not None and grad_right is not None
            flat_pair = _flatten_operand(pair_features, compute_dtype)
            flat_token = _flatten_operand(token_features, compute_dtype)
            flat_upstream = upstream.flatten(0, -2)
            grad_pair_weight = flat_upstream.transpose(0, 1) @ flat_pair
            grad_left_weight = grad_left.transpose(0, 1) @ flat_token
            grad_right_weight = grad_right.transpose(0, 1) @ flat_token
            grad_weight = torch.cat(
                (grad_pair_weight[:, :prefix], grad_left_weight, grad_right_weight, grad_pair_weight[:, prefix:]),
                dim=-1,
            ).to(weight_dtype)
            if reverse_tokens:
                grad_weight = _reverse_token_columns(grad_weight, prefix, token_size)

    grad_bias = _sum_bias_gradient(upstream, compute_dtype, bias_dtype) if want_bias else None
    return grad_pair, grad_token, grad_weight, grad_bias


def _native_segmented_factorized_linear_jvp(
    pair_features: Tensor,
    token_features: Tensor,
    weight: Tensor,
    token_offsets: Tensor,
    pair_offsets: Tensor,
    pair_prefix_size: int,
    grad_pair_features: Tensor | None,
    grad_token_features: Tensor | None,
    grad_weight: Tensor | None,
    grad_bias: Tensor | None,
) -> Tensor:
    pair_features = pair_features.resolve_neg()
    token_features = token_features.resolve_neg()
    weight = weight.resolve_neg()
    prefix = pair_prefix_size
    token_size = token_features.shape[-1]
    left_end = prefix + token_size
    right_end = left_end + token_size
    channels = weight.shape[0]
    compute_dtype = torch.promote_types(pair_features.dtype, torch.float32)
    if grad_bias is not None and all(value is None for value in (grad_pair_features, grad_token_features, grad_weight)):
        bias_tangent = (grad_bias.resolve_neg().to(compute_dtype) + 0).to(pair_features.dtype)
        return bias_tangent.expand(*pair_features.shape[:-1], channels).contiguous()
    tangent = torch.zeros((prod(pair_features.shape[:-1]), channels), device=pair_features.device, dtype=compute_dtype)
    if grad_pair_features is not None:
        tangent = tangent + float32_accumulating_matmul(
            grad_pair_features.resolve_neg().flatten(0, -2),
            _pair_weight(weight, prefix, right_end).transpose(0, 1),
        )
    if grad_weight is not None:
        tangent = tangent + float32_accumulating_matmul(
            pair_features.flatten(0, -2),
            _pair_weight(grad_weight.resolve_neg(), prefix, right_end).transpose(0, 1),
        )
    if grad_token_features is not None or grad_weight is not None:
        lengths = token_offsets[1:] - token_offsets[:-1]
        pair_counts = lengths.square()
        samples = torch.repeat_interleave(
            torch.arange(lengths.shape[0], device=pair_features.device, dtype=torch.int64),
            pair_counts,
            output_size=pair_features.shape[0],
        )
        token_starts = token_offsets[:-1].index_select(0, samples)
        cell_starts = pair_offsets[:-1].index_select(0, samples)
        cell_lengths = lengths.index_select(0, samples)
        local_cells = torch.arange(pair_features.shape[0], device=pair_features.device, dtype=torch.int64) - cell_starts
        left_indices = token_starts + local_cells // cell_lengths
        right_indices = token_starts + local_cells % cell_lengths

        def token_tangent(start: int, end: int) -> Tensor:
            projected = torch.zeros(
                (prod(token_features.shape[:-1]), channels),
                device=pair_features.device,
                dtype=compute_dtype,
            )
            if grad_token_features is not None:
                projected = projected + float32_accumulating_matmul(
                    grad_token_features.resolve_neg().flatten(0, -2),
                    weight[:, start:end].transpose(0, 1),
                )
            if grad_weight is not None:
                projected = projected + float32_accumulating_matmul(
                    token_features.flatten(0, -2),
                    grad_weight.resolve_neg()[:, start:end].transpose(0, 1),
                )
            return projected.to(pair_features.dtype).to(compute_dtype).reshape(*token_features.shape[:-1], channels)

        left_tangent = token_tangent(prefix, left_end)
        right_tangent = token_tangent(left_end, right_end)
        tangent = tangent + left_tangent.index_select(0, left_indices).reshape(-1, channels)
        tangent = tangent + right_tangent.index_select(0, right_indices).reshape(-1, channels)
    if grad_bias is not None:
        tangent = tangent + grad_bias.resolve_neg()
    return tangent.to(pair_features.dtype).reshape(*pair_features.shape[:-1], channels)
