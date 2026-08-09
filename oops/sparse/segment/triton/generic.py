# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import cuda_device_caps, cuda_device_context, empty_contiguous, is_compiling, is_external_fake
from oops.runtime.cuda import MAX_FEATURE_TILES

from ...csr.triton.backend import flat_features, supports_reduction_layout
from ...csr.triton.schedule import BASE_BLOCK_FEATURES
from . import reduction_fixed, softmax_fixed
from .profiles import resolve_reduction, resolve_softmax_fragments


def supports_segment_sum(values: Tensor, row_offsets: Tensor) -> bool:
    return supports_reduction_layout(values, row_offsets)


def supports_segment_max(values: Tensor, row_offsets: Tensor, out_segments: int) -> bool:
    if not supports_reduction_layout(values, row_offsets):
        return False
    return _static_features(values, out_segments) <= MAX_FEATURE_TILES * BASE_BLOCK_FEATURES


def supports_segment_softmax(logits: Tensor, row_offsets: Tensor, inferred_segments: int) -> bool:
    if not supports_reduction_layout(logits, row_offsets):
        return False
    features = _static_features(logits, inferred_segments)
    if features <= MAX_FEATURE_TILES:
        return True
    target = None if is_external_fake(logits) else cuda_device_caps(logits.device)
    config = resolve_softmax_fragments(target)
    _, _, tiles = softmax_fixed._feature_grid_shape(
        logits.shape[0], inferred_segments, features, logits.element_size(), config
    )
    return tiles <= MAX_FEATURE_TILES


def _static_features(values: Tensor, segments: int) -> int:
    # The concrete launch plan checks the grid for dynamic inputs.
    count = values.numel()
    if is_compiling() or isinstance(count, torch.SymInt) or isinstance(segments, torch.SymInt):
        return 0
    return flat_features(values) if count and segments else 0


def _execute_segment_sum_forward(
    values: Tensor, row_offsets: Tensor, segment_ids: Tensor | None, out_segments: int, inferred_segments: int
) -> Tensor:
    del segment_ids
    shape = (out_segments, *values.shape[1:])
    if out_segments == 0 or 0 in values.shape[1:]:
        return empty_contiguous(shape, device=values.device, dtype=values.dtype)
    if values.shape[0] == 0 or inferred_segments == 0:
        return torch.zeros(shape, device=values.device, dtype=values.dtype)
    with cuda_device_context(values.device):
        target = cuda_device_caps(values.device)
        result, _ = reduction_fixed._launch_forward(
            values,
            row_offsets,
            out_segments,
            inferred_segments,
            target.resources.multiprocessor_count or 1,
            resolve_reduction(target),
            sum_values=True,
        )
        return result
