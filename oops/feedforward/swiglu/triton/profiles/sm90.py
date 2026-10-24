# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
GROUPED_GATE_UP_PANEL = TargetProfile(_SM90, (64 * 1024 * 1024, 16))

# Short K tiles limit register pressure when unaligned strides prevent vectorized loads.
_SM90_GATE_UP_UNALIGNED = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM90_GEMM_UNALIGNED = DenseFFNConfig(block_m=64, block_n=128, block_k=32, num_warps=4, num_stages=3)
_SM90_WEIGHT_UNALIGNED = DenseFFNConfig(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM90_GATE_UP_WIDE = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=4, num_stages=3, group_m=32)
_SM90_GATE_UP_BWD = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=8, num_stages=3, group_m=32)
_SM90_GATE_UP_FWD = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=8, num_stages=3)
_SM90_GEMM_WIDE = DenseFFNConfig(block_m=128, block_n=256, block_k=64, num_warps=8, num_stages=3, group_m=1)
_SM90_GEMM = DenseFFNConfig(block_m=128, block_n=128, block_k=64, num_warps=8, num_stages=3)
_SM90_WEIGHT_WIDE = DenseFFNConfig(block_m=128, block_n=128, block_k=64, num_warps=4, num_stages=3)
_SM90_WEIGHT = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=4, num_stages=3, fit_split_grid=True)
_SM90_FP32_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)

TARGETS = (
    TargetProfile(
        _SM90,
        LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig](
            rules=(
                DenseFFNRule(
                    _SM90_GATE_UP_UNALIGNED,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=64,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM90_GEMM_UNALIGNED,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM90_WEIGHT_UNALIGNED,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM90_GATE_UP_WIDE,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                    min_inputs=1024,
                ),
                DenseFFNRule(
                    _SM90_GATE_UP_FWD,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=64,
                ),
                DenseFFNRule(
                    _SM90_GATE_UP_BWD,
                    phases=("gate_up_backward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                ),
                DenseFFNRule(
                    _SM90_GEMM_WIDE,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=256,
                    min_inputs=256,
                ),
                DenseFFNRule(
                    _SM90_GEMM,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                ),
                DenseFFNRule(
                    _SM90_WEIGHT_WIDE,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=128,
                    min_inputs=128,
                    min_tiles=264,
                ),
                DenseFFNRule(
                    _SM90_WEIGHT,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=64,
                    min_inputs=128,
                ),
                DenseFFNRule(
                    _SM90_FP32_WIDE,
                    dtypes=(torch.float32,),
                    min_rows=64,
                    min_outputs=64,
                ),
            ),
        ),
    ),
)
