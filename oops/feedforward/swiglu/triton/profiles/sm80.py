# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector
from oops.feedforward.triton import DenseFFNConfig, DenseFFNProblem, DenseFFNRule
from oops.runtime import HALF_DTYPES

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))

_SM80_GATE_UP_UNALIGNED = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM80_GATE_UP_FORWARD = DenseFFNConfig(block_m=256, block_n=64, block_k=32, num_warps=8, num_stages=4, group_m=32)
_SM80_GATE_UP_TALL = DenseFFNConfig(block_m=128, block_n=64, block_k=32, num_warps=4, num_stages=3)
_SM80_GATE_UP_WIDE = DenseFFNConfig(block_m=64, block_n=128, block_k=32, num_warps=4, num_stages=3, group_m=32)
_SM80_GATE_UP = DenseFFNConfig(block_m=128, block_n=32, block_k=32, num_warps=4, num_stages=3)
_SM80_GEMM_WIDE = DenseFFNConfig(block_m=128, block_n=128, block_k=32, num_warps=4, num_stages=4)
_SM80_WEIGHT_WIDE = DenseFFNConfig(block_m=64, block_n=128, block_k=64, num_warps=8, num_stages=3)
_SM80_FP32_WIDE = DenseFFNConfig(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3)

GROUPED_GATE_UP = TargetProfile(_SM80, _SM80_GATE_UP_TALL)
_SM80_WEIGHT_RULE = DenseFFNRule(
    _SM80_WEIGHT_WIDE,
    phases=("weight_gradient",),
    dtypes=HALF_DTYPES,
    min_outputs=64,
    min_inputs=128,
)

TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[DenseFFNProblem, DenseFFNConfig](
            rules=(
                # Interleaved gate/up needs fewer live address vectors on scalar loads.
                DenseFFNRule(
                    _SM80_GATE_UP_UNALIGNED,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    require_unaligned=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_TALL,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    require_strided=True,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_FORWARD,
                    phases=("gate_up_forward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    min_outputs=256,
                    min_inputs=512,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP_WIDE,
                    phases=("gate_up_backward",),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                    min_outputs=256,
                    min_inputs=512,
                ),
                DenseFFNRule(
                    _SM80_GATE_UP,
                    phases=("gate_up_forward", "gate_up_backward"),
                    dtypes=HALF_DTYPES,
                    min_rows=64,
                ),
                DenseFFNRule(
                    _SM80_GEMM_WIDE,
                    phases=("gemm",),
                    dtypes=HALF_DTYPES,
                    min_rows=128,
                    min_outputs=128,
                ),
                # The four-warp accumulator spills heavily on unaligned weight gradients.
                replace(_SM80_WEIGHT_RULE, require_unaligned=True),
                DenseFFNRule(
                    _SM80_GEMM_WIDE,
                    phases=("weight_gradient",),
                    dtypes=HALF_DTYPES,
                    min_outputs=1024,
                    min_inputs=1024,
                    min_tiles=216,
                ),
                _SM80_WEIGHT_RULE,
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
