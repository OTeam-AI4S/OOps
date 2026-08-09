# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
from danling.tensors import NestedTensor
from torch import Tensor
from torch._dynamo.comptime import comptime
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols, statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    NativeMatmulDomain,
    captured_native_matmul_precision_state,
    empty_with_dependencies,
    is_compiling,
    require_native_matmul_precision_state,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    require_strided,
    resolve_neg_for_layout,
    triton_dot_precision,
    triton_matmul_domain,
    unsupported,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda_impl, needs_capture_safe_copy

from .dense import _dispatch_outer_product_mean
from .layout import _prepare_projection_operands, _require_projection_shapes, _resolve_projection_dtype
from .triton import segmented_outer_product_mean, supports_segmented_outer_product_mean


def _outer_product_mean_nested(
    msa: NestedTensor,
    msa_mask: NestedTensor | None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    output_bias: Tensor | None,
    msa_norm_eps: float,
    denominator_eps: float,
    divide_before_projection: bool,
    clamp_denominator: bool,
    outer_dtype: torch.dtype | None,
) -> NestedTensor:
    prefix_rank = msa.dim() - 4
    if prefix_rank < 0:
        raise ValueError(
            "outer_product_mean nested msa elements must have shape (*prefix, M_i, N_i, msa_size); "
            f"got logical rank {msa.dim()}"
        )
    n_only = _n_only_storage(msa, prefix_rank, True)
    msa_values = msa.values()
    if msa_values.dim() != prefix_rank + 2 + int(n_only):
        raise unsupported(
            "outer_product_mean",
            "requires packed msa values with shape (sum M_i*N_i, *prefix, msa_size)",
        )

    if msa_mask is None:
        mask_values = None
        mask_sizes = None
        mask_n_only = n_only
    else:
        if msa_mask.dim() != msa.dim() - 1:
            raise ValueError("outer_product_mean nested msa_mask elements must have shape (*prefix, M_i, N_i)")
        mask_n_only = _n_only_storage(msa_mask, prefix_rank, False)
        mask_values = msa_mask.values()
        if mask_values.dim() != prefix_rank + 1 + int(mask_n_only):
            raise unsupported("outer_product_mean", "nested msa_mask must retain the complete packed static prefix")
        mask_prefix = mask_values.shape[1:-1] if mask_n_only else mask_values.shape[1:]
        msa_prefix = msa_values.shape[1:-2] if n_only else msa_values.shape[1:-1]
        for mask_size, msa_size in zip(mask_prefix, msa_prefix, strict=True):
            require_shape(mask_size == msa_size, "outer_product_mean packed msa_mask shape must match msa")
        mask_cells = mask_values.shape[0] * (mask_values.shape[-1] if mask_n_only else 1)
        msa_cells = msa_values.shape[0] * (msa_values.shape[-2] if n_only else 1)
        require_shape(mask_cells == msa_cells, "outer_product_mean packed msa_mask must cover every msa cell")
        mask_sizes = msa_mask.element_sizes(dtype=torch.int64)

    msa_sizes = _validate_nested_outer_product_mean_metadata(msa.element_sizes(dtype=torch.int64), mask_sizes)

    weights = (
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        output_weight,
    )
    if is_compiling():
        for weight, axis in ((left_weight, 0), (right_weight, 0), (output_weight, 0), (output_weight, 1)):
            if weight.dim() == 2:
                _specialize_backed_width(weight.shape[axis])
    _require_projection_shapes(msa_values.shape[-1], weights, left_bias, right_bias, output_bias)
    require_no_forward_mode(
        "outer_product_mean",
        msa_values,
        mask_values,
        *weights,
        left_bias,
        right_bias,
        output_bias,
    )
    require_same_device(
        "outer_product_mean",
        msa_values,
        mask_values,
        *weights,
        left_bias,
        right_bias,
        output_bias,
    )
    if not msa_values.is_cuda:
        raise unsupported("outer_product_mean", "requires CUDA operands", device=msa_values.device)
    if msa_values.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "outer_product_mean",
            "requires a float16, bfloat16, or float32 msa",
            msa_dtype=msa_values.dtype,
        )

    if any(dtype not in (msa_values.dtype, torch.float32) for dtype in (msa_norm_weight.dtype, msa_norm_bias.dtype)):
        raise unsupported(
            "outer_product_mean",
            "requires each msa_norm affine operand in the msa dtype or float32",
            msa_dtype=msa_values.dtype,
            norm_dtypes=(msa_norm_weight.dtype, msa_norm_bias.dtype),
        )

    static_prefix = tuple(msa_values.shape[1:-2] if n_only else msa_values.shape[1:-1])
    if is_compiling():
        for axis in range(1, msa_values.dim()):
            torch._dynamo.mark_static(msa_values, axis)
    groups = prod(static_prefix)
    projection_operands = (left_weight, right_weight, output_weight, left_bias, right_bias, output_bias)
    projection_dtype = _resolve_projection_dtype(msa_values, projection_operands, outer_dtype=outer_dtype)
    empty_output = statically_known_true((groups == 0) | (msa_sizes.shape[0] == 0) | (output_weight.shape[0] == 0))
    if not empty_output and statically_known_true(msa_values.shape[0] == 0):
        empty_output = n_only or statically_known_true(msa.size(-2) == 0)
    if empty_output:
        require_strided("outer_product_mean", msa_values, *projection_operands)
        anchor = torch.empty((output_weight.shape[0], 0), device=output_weight.device, dtype=projection_dtype)
        values = _empty_nested_pair_values(anchor, msa_sizes, list(static_prefix))
        values = empty_with_dependencies(values, msa_values, mask_values, *weights, left_bias, right_bias, output_bias)
        return _nested_pair_output(msa, values.to(projection_dtype), msa_sizes[:, -2], prefix_rank)
    left_weight, right_weight, output_weight, left_bias, right_bias, output_bias = _prepare_projection_operands(
        projection_dtype, *projection_operands
    )
    msa_cells = msa_values.shape[0] * (msa_values.shape[-2] if n_only else 1)
    # Each sample is bounded by the logical depth and token count. A
    # nonempty batch filling that volume has no holes in either dimension.
    if not prefix_rank and statically_known_true(msa_cells > 0):
        batch = msa_sizes.shape[0]
        depth = msa.size(-3 if msa.batch_first else 0)
        tokens = msa.size(-2)
        if statically_known_true(msa_cells == batch * depth * tokens):

            def as_batch(values: Tensor, tokens_first: bool) -> Tensor:
                if tokens_first:
                    return values.unflatten(0, (batch, tokens)).transpose(1, 2)
                return values.unflatten(0, (batch, depth, tokens))

            output = _dispatch_outer_product_mean(
                as_batch(msa_values, n_only),
                None if mask_values is None else as_batch(mask_values, mask_n_only),
                msa_norm_weight,
                msa_norm_bias,
                left_weight,
                right_weight,
                output_weight,
                left_bias,
                right_bias,
                output_bias,
                msa_norm_eps=msa_norm_eps,
                denominator_eps=denominator_eps,
                divide_before_projection=divide_before_projection,
                clamp_denominator=clamp_denominator,
                outer_dtype=outer_dtype,
            )
            return _nested_pair_output(msa, output.flatten(0, 2), msa_sizes[:, -2], prefix_rank)

    if mask_values is None:
        # The implicit unit mask is scalar. Explicit masks are packed into one dimension below.
        mask_values = torch.ones((), device=msa_values.device, dtype=projection_dtype)

    count_dot_dtype = (
        torch.bfloat16
        if mask_values.dtype is torch.bfloat16
        else torch.float16 if mask_values.dtype in (torch.bool, torch.float16) else torch.float32
    )
    contraction_dtype = projection_dtype if outer_dtype is None else outer_dtype
    domains = int(NativeMatmulDomain.FP32)
    domains |= int(triton_matmul_domain(projection_dtype))
    domains |= int(triton_matmul_domain(contraction_dtype))
    domains |= int(triton_matmul_domain(output_weight.dtype))
    domains |= int(triton_matmul_domain(count_dot_dtype))
    native_matmul_state = captured_native_matmul_precision_state(domains)
    input_precision = triton_dot_precision(contraction_dtype, None, native_matmul_state)
    dual_precision = triton_dot_precision(projection_dtype, None, native_matmul_state)
    count_precision = triton_dot_precision(count_dot_dtype, None, native_matmul_state)
    if not is_compiling():
        require_native_matmul_precision_state("outer_product_mean", native_matmul_state)

    order = None
    order_source = msa if n_only else msa_mask if mask_n_only else None
    if order_source is not None:
        order_values = msa_values if n_only else mask_values
        order_depth = order_values.shape[-2 if n_only else -1]
        if not statically_known_true(order_depth == 1):
            device = msa_values.device
            metadata_device = None if needs_capture_safe_copy(msa_values) else device
            token_offsets = order_source.packed_offsets(device=metadata_device, dtype=torch.int64)
            order = _sequence_major_order(token_offsets, device, order_values.shape[0], order_depth)
    if msa_mask is not None:
        if prefix_rank:
            mask_values = mask_values.movedim(0, prefix_rank)
        if is_compiling():
            mask_values = resolve_neg_for_layout(mask_values)
        if mask_n_only:
            mask_values = mask_values.reshape(groups, msa_cells)
            if order is not None:
                mask_values = _to_sequence_order(mask_values, order)
        mask_values = mask_values.reshape(groups * msa_cells).contiguous()

    from .projection import _packed_msa_dual_projection

    # Reorder the smaller projected features, keeping the MSA in packed row order.
    left, right = _packed_msa_dual_projection(
        msa_values.movedim(0, prefix_rank),
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
        float(msa_norm_eps),
        dual_precision,
        native_matmul_state,
    )
    if n_only and order is not None:
        left = _to_sequence_order(left.reshape(groups, msa_cells, left.shape[-1]), order).flatten(0, 1)
        right = _to_sequence_order(right.reshape(groups, msa_cells, right.shape[-1]), order).flatten(0, 1)
    if msa_mask is not None and not statically_known_true(left.shape[-1] == 0):
        projection_mask = mask_values.to(dtype=projection_dtype).unsqueeze(-1)
        left = left * projection_mask
        right = right * projection_mask
    if outer_dtype is not None:
        left = left.to(outer_dtype)
        right = right.to(outer_dtype)

    lengths = msa_sizes[:, -2]
    segment_sizes = msa_sizes[:, -3:]
    packed_ragged = not n_only and statically_known_true(groups == 1)
    if not packed_ragged:
        segment_sizes = segment_sizes.repeat(groups, 1)
    pair_offsets_cpu = torch.cat((segment_sizes.new_zeros(1), segment_sizes[:, 1].square().cumsum(0)))
    if not supports_segmented_outer_product_mean(
        left,
        right,
        mask_values,
        output_weight,
        output_bias,
    ):
        raise unsupported(
            "outer_product_mean",
            "requires canonical packed CUDA segments and launchable segmented phases",
            msa_values_shape=tuple(msa_values.shape),
            hidden=left_weight.shape[0],
            output_channels=output_weight.shape[0],
        )

    output_values = segmented_outer_product_mean(
        left,
        right,
        mask_values,
        output_weight,
        output_bias,
        pair_offsets_cpu,
        segment_sizes,
        input_precision,
        dual_precision,
        count_precision,
        native_matmul_state,
        divide_before_projection,
        float(denominator_eps),
        clamp_denominator,
        list(static_prefix),
    )
    return _nested_pair_output(msa, output_values, lengths, prefix_rank)


def _to_sequence_order(values: Tensor, order: Tensor) -> Tensor:
    # Every packed row has one destination. The adjoint gathers each gradient
    # once without atomically accumulating it into a zero-filled tensor.
    indices = order.view(1, -1) if values.ndim == 2 else order.view(1, -1, 1)
    return values.new_empty(values.shape).scatter_(1, indices.expand_as(values), values)


def _specialize_backed_width(width: int) -> None:
    def specialize(ctx):
        value = ctx.get_local("width")
        if not value.is_python_constant() and not has_free_unbacked_symbols(value.as_fake()):
            value.force_static()

    comptime(specialize)


def _require_sizes(name: str, sizes: Tensor, rank: int) -> None:
    if sizes.device.type != "cpu" or sizes.dtype is not torch.int64 or sizes.dim() != 2:
        raise ValueError(f"outer_product_mean {name} element_sizes must be a two-dimensional CPU int64 tensor")
    if sizes.shape[1] != rank:
        raise ValueError(
            f"outer_product_mean {name} elements must have rank {rank}; "
            f"got element_sizes shape {tuple(sizes.shape)}"
        )
    if bool(torch.any(sizes < 0)):
        raise ValueError(f"outer_product_mean {name} element sizes must be nonnegative")


_NESTED_OUTER_PRODUCT_MEAN_METADATA_SCHEMA = "(Tensor msa_sizes, Tensor? mask_sizes) -> Tensor"


@torch.library.custom_op(
    "oops::_validate_nested_outer_product_mean_metadata",
    mutates_args=(),
    device_types="cpu",
    schema=_NESTED_OUTER_PRODUCT_MEAN_METADATA_SCHEMA,
)
def _validate_nested_outer_product_mean_metadata(
    msa_sizes: Tensor,
    mask_sizes: Tensor | None,
) -> Tensor:
    rank = msa_sizes.shape[1]
    if rank < 3:
        raise ValueError("outer_product_mean msa elements require (*prefix, M_i, N_i, C) axes")
    _require_sizes("msa", msa_sizes, rank)
    if not bool(torch.all(msa_sizes[1:, -1] == msa_sizes[:-1, -1])):
        raise ValueError("outer_product_mean requires one static msa channel size across nested samples")
    if not bool(torch.all(msa_sizes[1:, :-3] == msa_sizes[:-1, :-3])):
        raise ValueError("outer_product_mean requires one static prefix across nested samples")
    if mask_sizes is not None:
        _require_sizes("msa_mask", mask_sizes, rank - 1)
        if not torch.equal(mask_sizes, msa_sizes[:, :-1]):
            raise ValueError("outer_product_mean nested msa_mask must match the prefix, M and N for every sample")

    return msa_sizes.clone()


@torch.library.register_fake(_validate_nested_outer_product_mean_metadata)
def _validate_nested_outer_product_mean_metadata_fake(
    msa_sizes: Tensor,
    mask_sizes: Tensor | None,
) -> Tensor:
    del mask_sizes
    return torch.empty_like(msa_sizes)


@torch.library.custom_op(
    "oops::_empty_nested_outer_product_mean",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor anchor, Tensor msa_sizes, SymInt[] static_prefix) -> Tensor",
)
def _empty_nested_pair_values(anchor: Tensor, msa_sizes: Tensor, static_prefix: list[int]) -> Tensor:
    rows = int(msa_sizes[:, -2].square().sum())
    return anchor.new_empty((rows, *static_prefix, anchor.shape[0]))


@_empty_nested_pair_values.register_fake
def _empty_nested_pair_values_fake(anchor: Tensor, msa_sizes: Tensor, static_prefix: list[int]) -> Tensor:
    del msa_sizes
    rows = torch.library.get_ctx().new_dynamic_size(min=0)
    return anchor.new_empty((rows, *static_prefix, anchor.shape[0]))


def _nested_pair_output(msa: NestedTensor, values: Tensor, lengths: Tensor, prefix_rank: int) -> NestedTensor:
    reference = msa if msa.batch_first else msa.transpose(0, 1)
    output = reference.packed_with_square_lengths(values, lengths)
    if prefix_rank:
        output = output.permute(0, *range(3, prefix_rank + 3), 1, 2, prefix_rank + 3)
    return output if msa.batch_first else output.transpose(0, 1)


def _n_only_storage(value: NestedTensor, prefix_rank: int, channels: bool) -> bool:
    tail = (prefix_rank + 2,) if channels else ()
    if value.ragged_dims == (prefix_rank, prefix_rank + 1) and value.packed_dim_order == (
        prefix_rank,
        prefix_rank + 1,
        *range(prefix_rank),
        *tail,
    ):
        return False
    if value.ragged_dims == (prefix_rank + 1,) and value.packed_dim_order == (
        prefix_rank + 1,
        *range(prefix_rank),
        prefix_rank,
        *tail,
    ):
        return True
    raise unsupported(
        "outer_product_mean",
        "requires ragged-first packed M/N or fixed-M N-ragged elements",
        ragged_dims=value.ragged_dims,
        packed_dim_order=value.packed_dim_order,
    )


@torch.library.custom_op(
    "oops::_outer_product_mean_sequence_major_order",
    mutates_args=(),
    device_types=("cpu", "cuda"),
    schema="(Tensor token_offsets, Device device, SymInt tokens, SymInt depth) -> Tensor",
)
def _sequence_major_order(token_offsets: Tensor, device: torch.device, tokens: int, depth: int) -> Tensor:
    from .triton.generic import _make_msa_sequence_major_order

    if token_offsets.device.type == "cpu":
        token_offsets = copy_cpu_geometry_to_cuda_impl(token_offsets, device)
    return _make_msa_sequence_major_order(token_offsets, tokens, depth)


@_sequence_major_order.register_fake
def _sequence_major_order_fake(token_offsets: Tensor, device: torch.device, tokens: int, depth: int) -> Tensor:
    return token_offsets.new_empty((tokens * depth,), device=device)
