# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

from torch import Tensor

from oops.runtime import (
    broadcast_shapes,
    is_compiling,
    plain_tensor_call,
    require_shape,
    resolve_neg_for_layout,
)


def _check_tensor_product_inputs(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    *,
    symbolic: bool = False,
    deferred_autocast: bool = False,
) -> tuple[int, ...]:
    if features.ndim < 2:
        raise ValueError(f"features must have shape (..., Cin, dim_in), got {tuple(features.shape)}")
    if basis.ndim < 3:
        raise ValueError(f"basis must have shape (..., dim_in, F, dim_out), got {tuple(basis.shape)}")
    if radial_weights.ndim < 2:
        raise ValueError("radial_weights must have shape (..., Cout, Cin * F), " f"got {tuple(radial_weights.shape)}")
    _check_tensor_product_components(features, basis, radial_weights, deferred_autocast=deferred_autocast)
    prefixes = features.shape[:-2], basis.shape[:-3], radial_weights.shape[:-2]
    return broadcast_shapes(*prefixes, symbolic=symbolic)


def _check_tensor_product_components(
    features: Tensor, basis: Tensor, radial_weights: Tensor, *, deferred_autocast: bool = False
) -> None:
    if not deferred_autocast:
        _check_common_tensor_properties(features, basis, radial_weights)
    _check_contraction_dimensions(features, basis, radial_weights)


def _check_common_tensor_properties(*tensors: Tensor) -> None:
    first = tensors[0]
    if not first.is_floating_point():
        raise TypeError(f"tensors must be floating point, got {first.dtype}")
    for tensor in tensors[1:]:
        if not tensor.is_floating_point():
            raise TypeError(f"tensors must be floating point, got {tensor.dtype}")
        if tensor.dtype != first.dtype:
            raise TypeError(f"all tensors must have the same dtype, got {first.dtype} and {tensor.dtype}")
        if tensor.device != first.device:
            raise ValueError(f"all tensors must be on the same device, got {first.device} and {tensor.device}")


def _canonical_dense_tensor_product(
    features: Tensor, basis: Tensor, weights: Tensor, leading: tuple[int, ...], *, keep_shared_weights: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    rows = prod(leading)
    ordinary = plain_tensor_call(features, basis, weights)

    def pack(value: Tensor, trailing: int) -> Tensor:
        value = resolve_neg_for_layout(value) if is_compiling() else value.resolve_neg()
        if ordinary and len(leading) == 1 and value.ndim == trailing + 1 and value.shape[0] == rows:
            return value
        return value.expand(*leading, *value.shape[-trailing:]).reshape(rows, *value.shape[-trailing:])

    # An explicit expand has a logical batch of its own even when its
    # physical row stride is zero. Only implicit broadcasting can reduce dW.
    if keep_shared_weights and ordinary and prod(weights.shape[:-2]) == 1:
        radial = weights.resolve_neg().reshape(1, *weights.shape[-2:])
    else:
        radial = pack(weights, 2)
    return pack(features, 2), pack(basis, 3), radial


def _check_contraction_dimensions(features: Tensor, basis: Tensor, radial_weights: Tensor) -> None:
    require_shape(features.shape[-1] == basis.shape[-3], "features dim_in must match basis dim_in")
    expected_width = features.shape[-2] * basis.shape[-2]
    require_shape(radial_weights.shape[-1] == expected_width, "radial_weights last dimension must equal Cin * F")


def _connection(mode: str, u: int, v: int, w: int | None) -> tuple[tuple[int, ...], int, int]:
    r"""Return the path shape, output channels, and contributions per output channel."""
    if mode == "uvw":
        if w is None:
            raise ValueError("uvw requires weights")
        return (u, v, w), w, u * v
    if mode == "uvu":
        return (u, v), u, v
    if mode == "uvv":
        return (u, v), v, u
    if mode == "uvuv":
        return (u, v), u * v, 1
    if mode in ("uuw", "uuu"):
        require_shape(u == v, f"{mode} requires equal input channel counts")
        if mode == "uuu":
            return (u,), u, 1
        channels = 1 if w is None else w
        return (u, channels), channels, u
    raise ValueError(f"unknown connection mode {mode!r}")


def _irrep_factor(normalization: str, i: int, j: int, k: int) -> int:
    if normalization == "component":
        return k
    if normalization == "norm":
        return i * j
    if normalization == "none":
        return 1
    raise ValueError("normalization must be 'component', 'norm', or 'none'")


def _coupling_output_channels(
    connection_mode: str,
    left_channels: int,
    right_channels: int,
    weight_channels: int | None,
) -> int:
    if connection_mode in ("uvw", "uuw"):
        return 1 if weight_channels is None else weight_channels
    if connection_mode in ("uvu", "uuu"):
        return left_channels
    if connection_mode == "uvuv":
        return left_channels * right_channels
    return right_channels


def _coupling_weight_trailing_ndim(connection_mode: str) -> int:
    if connection_mode == "uvw":
        return 3
    if connection_mode == "uuu":
        return 1
    return 2


def _batch_reductions(
    first: Tensor, second: Tensor, weights: Tensor | None, batches: int, trailing: tuple[int, int, int]
) -> tuple[bool, bool, bool]:
    # A zero batch stride can also come from an explicit expand. Its VJP
    # still has one row per logical example, even when storage is shared.
    if batches <= 1:
        return False, False, False
    return (
        prod(first.shape[: -trailing[0]]) == 1,
        prod(second.shape[: -trailing[1]]) == 1,
        weights is not None and prod(weights.shape[: -trailing[2]]) == 1,
    )


def _pack_coupling_operand(operand: Tensor, trailing_ndim: int, leading: tuple[int, ...], batches: int) -> Tensor:
    if is_compiling():
        operand = resolve_neg_for_layout(operand)
    prefix = operand.shape[:-trailing_ndim]
    if len(leading) == 1 and len(prefix) == 1 and prefix[0] == batches:
        return operand
    if not prefix:
        return operand.unsqueeze(0).expand(batches, *operand.shape)
    if all(type(size) is int for size in prefix) and prod(prefix) == 1:
        single = operand[(0,) * len(prefix)]
        return single.unsqueeze(0).expand(batches, *single.shape)
    return operand.expand(*leading, *operand.shape[-trailing_ndim:]).reshape(batches, *operand.shape[-trailing_ndim:])


def _restore_coupling_gradient(
    gradient: Tensor | None,
    operand: Tensor,
    trailing_ndim: int,
    leading: tuple[int, ...],
) -> Tensor | None:
    if gradient is None:
        return None
    prefix = operand.shape[:-trailing_ndim]
    if gradient.shape[0] == 1 and (not prefix or (all(type(size) is int for size in prefix) and prod(prefix) == 1)):
        return gradient.reshape(operand.shape).to(operand.dtype)
    if tuple(prefix) == tuple(leading):
        return gradient.reshape(operand.shape).to(operand.dtype)
    return (
        gradient.reshape(*leading, *operand.shape[-trailing_ndim:])
        .sum_to_size(operand.shape)
        .contiguous()
        .to(operand.dtype)
    )


def _pack_plan_operand(operand: Tensor, leading: tuple[int, ...], batches: int) -> Tensor:
    if is_compiling():
        operand = resolve_neg_for_layout(operand)
    prefix = operand.shape[:-1]
    if len(leading) == 1 and len(prefix) == 1 and prefix[0] == batches:
        return operand
    if not prefix:
        return operand.unsqueeze(0).expand(batches, operand.shape[-1])
    if all(type(size) is int for size in prefix) and prod(prefix) == 1:
        single = operand[(0,) * len(prefix)]
        return single.unsqueeze(0).expand(batches, single.shape[-1])
    return operand.expand(*leading, operand.shape[-1]).reshape(batches, operand.shape[-1])


def _restore_plan_gradient(gradient: Tensor | None, operand: Tensor, leading: tuple[int, ...]) -> Tensor | None:
    if gradient is None:
        return None
    prefix = operand.shape[:-1]
    if gradient.shape[0] == 1 and (not prefix or (all(type(size) is int for size in prefix) and prod(prefix) == 1)):
        return gradient.reshape(operand.shape).to(operand.dtype)
    if tuple(prefix) == tuple(leading):
        return gradient.reshape(operand.shape).to(operand.dtype)
    return gradient.reshape(*leading, operand.shape[-1]).sum_to_size(operand.shape).contiguous().to(operand.dtype)
