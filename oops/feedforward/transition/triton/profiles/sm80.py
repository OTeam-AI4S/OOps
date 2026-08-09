# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_SM80_GATE_UP_FORWARD = DenseFFNConfig(block_m=256, block_n=64, block_k=32, num_warps=8, num_stages=4)
_SM80_GATE_UP_BACKWARD = DenseFFNConfig(block_m=64, block_n=128, block_k=32, num_warps=4, num_stages=3, group_m=32)
_SM80_GATE_UP_COMPACT = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM80_GATE_UP_STRIDED = DenseFFNConfig(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM80_GEMM_WIDE = DenseFFNConfig(block_m=128, block_n=256, block_k=32, num_warps=8, num_stages=4)
_SM80_WEIGHT_WIDE = DenseFFNConfig(block_m=128, block_n=128, block_k=32, num_warps=4, num_stages=4)
_SM80_FP32_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)

# Without vectorized copies, smaller tiles limit register pressure from scalar loads.
_SM80_GEMM_UNALIGNED = DenseFFNConfig(block_m=64, block_n=128, block_k=32, num_warps=4, num_stages=3)
_SM80_WEIGHT_UNALIGNED = DenseFFNConfig(block_m=64, block_n=128, block_k=64, num_warps=8, num_stages=3)

TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig](
            rules=(
                DenseFFNRule(
                    _SM80_GATE_UP_COMPACT,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_STRIDED,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    require_strided=True,
                ),
                DenseFFNRule(
                    _SM80_GEMM_UNALIGNED,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_WEIGHT_UNALIGNED,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_FORWARD,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    min_outputs=64,
                    min_inputs=512,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_BACKWARD,
                    phases=("gate_up_backward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    min_inputs=512,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_COMPACT,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                ),
                DenseFFNRule(
                    _SM80_GEMM_WIDE,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                ),
                DenseFFNRule(
                    _SM80_WEIGHT_WIDE,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                ),
                DenseFFNRule(
                    _SM80_FP32_WIDE,
                    dtypes=(torch.float32,),
                    min_rows=64,
                    min_outputs=64,
                ),
            ),
        ),
    ),
)
