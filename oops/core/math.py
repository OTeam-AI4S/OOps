# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Integer arithmetic for launch geometry."""

from __future__ import annotations


def encode_runtime_index_half(value: int) -> int:
    # Odd 64-bit values avoid value and alignment specialization in runtime tuples.
    return ((value & 0xFFFFFFFF) << 1) | (1 << 34) | 1


def next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def require_power_of_two(name: str, value: int) -> None:
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{name} must be a positive power of two; got {value}")
