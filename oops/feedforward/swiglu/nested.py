# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import packed_static_axis, unsupported


def _pack_swiglu_input(input: NestedTensor, weights: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, int]:
    if any(isinstance(weight, NestedTensor) for weight in weights):
        raise ValueError("swiglu NestedTensor input requires dense shared weights")
    channel = input.dim() - 2
    if channel < 0 or any(axis == channel for axis in input.ragged_dims):
        raise unsupported("swiglu", "requires a static final element channel")
    packed = input.values()
    channel_axis = packed_static_axis(input, channel)
    if channel_axis != packed.ndim - 1:
        packed = packed.movedim(channel_axis, -1)
    return packed, channel_axis


def _unpack_swiglu_output(input: NestedTensor, output: Tensor, channel_axis: int) -> NestedTensor:
    if channel_axis != output.ndim - 1:
        output = output.movedim(-1, channel_axis)
    return input.packed_like(output)
