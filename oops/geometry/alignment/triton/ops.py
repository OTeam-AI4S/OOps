# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor

from oops.runtime import plain_tensor_call

from . import generic


@torch.library.custom_op("oops::_affine_gap_alignment_cuda", mutates_args=(), device_types="cuda")
def _affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    return generic._run_forward(similarity, predicted_length, reference_length, gap)


@_affine_gap_alignment.register_fake
def _affine_gap_alignment_fake(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    del predicted_length, reference_length, gap
    return torch.empty((*similarity.shape[:-2], similarity.shape[-1]), dtype=torch.int64, device=similarity.device)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_affine_gap_alignment_cuda", torch.library.fallthrough_kernel)


def triton_affine_gap_alignment(
    similarity: Tensor,
    predicted_length: Tensor,
    reference_length: Tensor,
    gap: float,
) -> Tensor:
    if plain_tensor_call(similarity, predicted_length, reference_length):
        return generic._run_forward(similarity, predicted_length, reference_length, gap)
    return _affine_gap_alignment(similarity, predicted_length, reference_length, gap)
