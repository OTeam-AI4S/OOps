# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from oops.core.math import ceil_div

FP8_ROW_ALIGNMENT = 128
_PROJECTION_ALIGNMENT = 16


def aligned_fp8_channels(channels: int) -> int:
    return ceil_div(channels, _PROJECTION_ALIGNMENT) * _PROJECTION_ALIGNMENT


@dataclass(frozen=True, slots=True)
class FP8Operand:
    values: Tensor
    scale: Tensor


@dataclass(frozen=True, slots=True)
class FP8Rows:
    channels: int
    prepared_dtype: torch.dtype
    rowwise_data: Tensor | None
    columnwise_data: Tensor | None
    rowwise_scale: Tensor | None
    columnwise_scale: Tensor | None


@dataclass(frozen=True, slots=True)
class FP8Weight:
    storage: FP8Rows
    shape: torch.Size


@dataclass(frozen=True, slots=True)
class FP8GroupLayout:
    num_experts: int
    capacity: int
    alignment: int
    sizes: Tensor
    starts: Tensor
    tiles: Tensor
