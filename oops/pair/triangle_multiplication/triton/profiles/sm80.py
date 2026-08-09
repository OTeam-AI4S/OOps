# OOps
# Copyright (C) 2026-Present  Valhalla Technology

# This file is part of OOps.

# OOps is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.

# OOps is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# For additional terms and clarifications, please refer to our License FAQ at:
# <https://oops.valtech.ai/about/license-faq/>.

from __future__ import annotations

import torch

from oops.core import LaunchProfileDelta, TargetProfile, TargetSelector

from ..schedule import (
    ContractionTile,
    GemmTile,
    LayerNormBackwardTile,
    TriangleContractionProblem,
    TriangleContractionRule,
    TriangleGemmProblem,
    TriangleGemmRule,
    TriangleNormProblem,
    TriangleNormRule,
)
from .generic import WIDE_GRADIENT

_SM80 = TargetSelector(backend="cuda", architectures=("sm80",))
_FP32_128 = GemmTile(32, 32, 32, 2, 2)

GRADIENT_TARGETS = (TargetProfile(_SM80, WIDE_GRADIENT),)

PROJECTION_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(
                    GemmTile(64, 64, 64, 4, 1, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=64,
                    hidden_width=64,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=128,
                    hidden_width=128,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=256,
                    hidden_width=256,
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=512,
                    hidden_width=512,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                ),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(128, 64, 32, 4, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

PROJECTION_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(
                    GemmTile(64, 64, 64, 4, 1, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=64,
                    hidden_width=64,
                ),
                TriangleGemmRule(
                    GemmTile(32, 128, 32, 4, 2, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    pair_width=128,
                    hidden_width=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                    min_out_channels=128,
                ),
                TriangleGemmRule(
                    GemmTile(64, 64, 32, 4, 3, share_activation=True),
                    dtypes=(torch.bfloat16,),
                ),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(32, 128, 64, 4, 2), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(32, 128, 32, 4, 2), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

OUTPUT_FORWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=512, hidden_width=512
                ),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(128, 32, 32, 4, 3), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 32, 4, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

OUTPUT_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleGemmProblem, GemmTile](
            rules=(
                TriangleGemmRule(_FP32_128, dtypes=(torch.float32,), pair_width=128, hidden_width=128),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleGemmRule(GemmTile(64, 64, 32, 4, 3), dtypes=(torch.bfloat16,)),
                TriangleGemmRule(GemmTile(64, 64, 64, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64),
                TriangleGemmRule(
                    GemmTile(64, 128, 64, 8, 3), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)

CONTRACTION_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleContractionProblem, ContractionTile](
            rules=(
                TriangleContractionRule(
                    ContractionTile(128, 128, 64, 1, 4, 3),
                    dtypes=(torch.bfloat16,),
                    min_tokens=128,
                ),
            ),
        ),
    ),
)

LAYER_NORM_BACKWARD_TARGETS = (
    TargetProfile(
        _SM80,
        LaunchProfileDelta[TriangleNormProblem, LayerNormBackwardTile](
            rules=(
                TriangleNormRule(
                    LayerNormBackwardTile(64, 64, 2, 4, 1), dtypes=(torch.bfloat16,), pair_width=64, hidden_width=64
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(64, 128, 4, 4, 1), dtypes=(torch.bfloat16,), pair_width=128, hidden_width=128
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 64, 2, 4, 2), dtypes=(torch.bfloat16,), pair_width=256, hidden_width=256
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(16, 32, 2, 4, 1), dtypes=(torch.bfloat16,), pair_width=512, hidden_width=512
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(64, 64, 2, 4, 1), dtypes=(torch.float16,), pair_width=64, hidden_width=64
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 128, 4, 4, 1), dtypes=(torch.float16,), pair_width=128, hidden_width=128
                ),
                TriangleNormRule(
                    LayerNormBackwardTile(32, 64, 2, 4, 2), dtypes=(torch.float16,), pair_width=256, hidden_width=256
                ),
            ),
        ),
    ),
)
