# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true


def attention_copy_shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(
        torch.sym_min(size, 1) if broadcast else size
        for size, broadcast in zip(tensor.shape, _attention_broadcast_axes(tensor), strict=True)
    )


def compact_attention_view(tensor: Tensor) -> Tensor:
    broadcast = _attention_broadcast_axes(tensor)
    if not any(broadcast):
        return tensor
    return tensor[tuple(slice(None, 1) if axis else slice(None) for axis in broadcast)]


def _attention_broadcast_axes(tensor: Tensor) -> tuple[bool, ...]:
    return tuple(statically_known_true(stride == 0) for stride in torch.ops.aten.sym_stride.default(tensor))
