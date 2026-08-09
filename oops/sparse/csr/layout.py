# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from math import prod

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import broadcast_shapes

SUPPORTED_LAYOUT = (
    "requires strided CUDA float16/bfloat16/float32/float64 values, output-segment and flattened feature "
    "grids within CUDA launch limits, and a strided CUDA "
    "int32/int64 row-offset vector"
)


def num_edges(values: Tensor, name: str) -> int:
    if values.dim() < 1:
        raise ValueError(f"{name} must have shape (E, ...)")
    return values.shape[0]


def layout_context(values: Tensor, offsets: Tensor) -> dict[str, object]:
    return {
        "dtype": values.dtype,
        "device": values.device,
        "shape": tuple(values.shape),
        "contiguous": values.is_contiguous(),
        "row_offsets_dtype": offsets.dtype,
    }


def broadcast_prefix(first: tuple[int, ...], second: tuple[int, ...]) -> tuple[int, ...]:
    return broadcast_shapes(first, second, symbolic=True)


def edge_rows_with_features(edges: int, feature_shape: tuple[int, ...]) -> int:
    r"""Keep one metadata row per edge only while the feature domain is nonempty."""
    features = prod(feature_shape)
    return edges if statically_known_true(features > 0) else edges * torch.sym_min(features, 1)


def narrow_edge_rows(values: Tensor, edges: int) -> Tensor:
    return values if statically_known_true(values.shape[0] == edges) else values.narrow(0, 0, edges)


def restore_edge_rows(values: Tensor, edges: int) -> Tensor:
    # The edge count can change only when the feature volume is zero.
    if statically_known_true(values.shape[0] == edges):
        return values
    return values.reshape(edges, *values.shape[1:])
