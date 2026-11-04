# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor


def _indexed_reduce_native(
    values: Tensor,
    indices: Tensor,
    size: int,
    base: Tensor | None = None,
) -> Tensor:
    work_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    if base is None:
        output = torch.zeros((size, *values.shape[1:]), dtype=work_dtype, device=values.device)
    else:
        output = base.to(work_dtype, copy=True)
    return output.index_add_(0, indices, values.to(work_dtype)).to(values.dtype)
