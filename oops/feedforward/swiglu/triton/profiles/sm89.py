# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))
GROUPED_GATE_UP_PANEL = TargetProfile(_SM89, (64 * 1024 * 1024, 32))

_SM89_GATE_UP_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM89_GATE_UP_SMALL = DenseFFNConfig(block_m=64, block_n=32, block_k=32, num_warps=4, num_stages=2)
_SM89_GEMM_WIDE = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=8, num_stages=3)
_SM89_GEMM_MED = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM89_WEIGHT_WIDE = DenseFFNConfig(block_m=128, block_n=64, block_k=64, num_warps=8, num_stages=3)
_SM89_FP32_TF32_GATE_UP = DenseFFNConfig(block_m=64, block_n=32, block_k=32, num_warps=4, num_stages=3)
_SM89_FP32_IEEE_GATE_UP = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=8, num_stages=3)
_SM89_FP32_GEMM = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)

TARGETS = (
    TargetProfile(
        _SM89,
        LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig](
            rules=(
                DenseFFNRule(
                    _SM89_GATE_UP_WIDE,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    min_outputs=64,
                ),
                DenseFFNRule(
                    _SM89_GATE_UP_SMALL,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                ),
                DenseFFNRule(
                    _SM89_GEMM_WIDE,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=64,
                    min_inputs=64,
                    min_tiles=64,
                ),
                DenseFFNRule(
                    _SM89_GEMM_MED,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                ),
                DenseFFNRule(
                    _SM89_WEIGHT_WIDE,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=128,
                    min_inputs=64,
                ),
                DenseFFNRule(
                    _SM89_FP32_TF32_GATE_UP,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=(torch.float32,),
                    precisions=("tf32", "tf32x3"),
                    min_rows=64,
                ),
                DenseFFNRule(
                    _SM89_FP32_IEEE_GATE_UP,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=(torch.float32,),
                    min_rows=64,
                    min_outputs=64,
                ),
                DenseFFNRule(
                    _SM89_FP32_GEMM,
                    phases=("gemm", "weight_gradient"),
                    dtypes=(torch.float32,),
                    min_rows=64,
                    min_outputs=64,
                ),
            ),
        ),
    ),
)
