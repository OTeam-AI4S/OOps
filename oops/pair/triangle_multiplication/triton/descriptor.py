# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

from oops.core import TargetSelector
from oops.runtime import HALF_DTYPES
from oops.runtime.cuda import INT32_MAX, can_map_tma_matrix, cuda_device_caps

from .schedule import GemmTile

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))


def _tma_operands(activation: Tensor, *weights: Tensor) -> bool:
    return (
        activation.dtype in HALF_DTYPES
        and _SM90.matches(cuda_device_caps(activation.device))
        and can_map_tma_matrix(activation)
        and all(weight.dtype == activation.dtype and can_map_tma_matrix(weight) for weight in weights)
    )


def _projection_sources(
    pair: Tensor, weights: Sequence[Tensor], tile: GemmTile, row_layout: tuple[int, int] | None
) -> tuple[TensorDescriptor | None, TensorDescriptor | None]:
    rows = pair.flatten(0, 1)
    if not tile.share_activation or 4 * weights[0].shape[0] > INT32_MAX or not _tma_operands(rows, *weights):
        return None, None
    # One map lets each CTA select a factor by row. A tile crossing a padded
    # row boundary uses gathered activations while its weights stay contiguous.
    packed = torch.cat(tuple(weights))
    return (
        TensorDescriptor.from_tensor(rows, [tile.block_rows, tile.block_reduction]) if row_layout is None else None,
        TensorDescriptor.from_tensor(packed, [tile.block_channels, tile.block_reduction]),
    )


def _output_sources(
    normalized: Tensor, pair: Tensor, output_weight: Tensor, gate_weight: Tensor, tile: GemmTile
) -> tuple[TensorDescriptor | None, ...]:
    rows = pair.flatten(0, 1)
    hidden = normalized.flatten(0, 1)
    if _tma_operands(rows, hidden, output_weight, gate_weight):
        inputs = [tile.block_rows, tile.block_reduction]
        weights = [tile.block_channels, tile.block_reduction]
        return (
            TensorDescriptor.from_tensor(hidden, inputs),
            TensorDescriptor.from_tensor(rows, inputs),
            TensorDescriptor.from_tensor(output_weight, weights),
            TensorDescriptor.from_tensor(gate_weight, weights),
        )
    return None, None, None, None
