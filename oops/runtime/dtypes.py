# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Storage dtypes and mutable native-matmul precision domains."""

from __future__ import annotations

from enum import IntFlag

import torch


class NativeMatmulDomain(IntFlag):
    r"""Native-matmul and Triton ``tl.dot`` precision controls carried through semantic ABIs."""

    FP32 = 1
    FP16 = 2
    BF16 = 4
    TRITON_FP32 = 8


HALF_DTYPES = (torch.float16, torch.bfloat16)
STANDARD_FLOAT_DTYPES = (*HALF_DTYPES, torch.float32)
