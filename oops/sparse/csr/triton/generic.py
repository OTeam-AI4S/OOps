# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import STANDARD_FLOAT_DTYPES, tensors_share_device

_SUPPORTED_DTYPES = (*STANDARD_FLOAT_DTYPES, torch.float64)


def _supports_reduction_layout(values: Tensor, row_offsets: Tensor) -> bool:
    return (
        values.is_cuda
        and row_offsets.is_cuda
        and tensors_share_device(values, row_offsets)
        and values.is_floating_point()
        and values.dtype in _SUPPORTED_DTYPES
        and row_offsets.dtype in (torch.int32, torch.int64)
        and values.dim() >= 1
        and values.layout is torch.strided
        and row_offsets.dim() == 1
        and row_offsets.layout is torch.strided
    )


def _rows_per_edge(per_segment: Tensor, segment_ids: Tensor, inferred_segments: int) -> Tensor:
    r"""Uncovered edges and trailing empty segments contribute zero."""
    covered = per_segment.narrow(0, 0, inferred_segments)
    padded = torch.cat((covered, covered.new_zeros((1, *covered.shape[1:]))))
    return padded.index_select(0, segment_ids)


def _flat_features(values: Tensor) -> int:
    features = 1
    for dim in values.shape[1:]:
        features *= dim
    return features
