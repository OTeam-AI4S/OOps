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

from .contract import (
    DEFAULT_BIAS_BACKWARD,
    AttentionAdmissionKey,
    AttentionBiasBackward,
    FlashAttentionBackend,
    PreparedAttention,
    SharedBiasLaunch,
    attention_admission_key,
    attention_launch_context,
)
from .generic import (
    attention_forward_launchable,
    attention_tile_config,
    prepare_attention,
    run_attention_backward,
    run_attention_forward,
)
from .kernel import masked_attention_tile
from .ops import (
    dispatch_attention,
    fake_attention_backward,
    fake_attention_forward,
    make_attention_backward,
    prepare_attention_mask,
    setup_attention_context,
    setup_attention_outputs,
)
from .problem import (
    SUPPORTED_DTYPES,
    AttentionLaunchContext,
    AttentionProblem,
    AttentionTensorLayout,
    attention_bias_modifies_probabilities,
    attention_bias_strides,
    attention_lse_strides,
    attention_shared_bias_strides,
    attention_tensor_strides,
    block_channel_size,
    pair_mask_strides,
    resolve_scale,
    supports_head_major_qkv,
    supports_pair_bias,
    supports_pair_mask,
)
from .schedule import (
    AttentionLaunchPlan,
    AttentionLaunchRule,
    AttentionPhase,
    AttentionPhaseProfile,
    AttentionScheduleCatalog,
    AttentionStagePolicy,
    AttentionStageRule,
    AttentionTileConfig,
    ResolvedAttentionTile,
    fit_block,
)

__all__ = [
    "AttentionAdmissionKey",
    "AttentionLaunchContext",
    "AttentionLaunchPlan",
    "AttentionLaunchRule",
    "AttentionPhase",
    "AttentionPhaseProfile",
    "AttentionProblem",
    "AttentionScheduleCatalog",
    "AttentionStagePolicy",
    "AttentionStageRule",
    "AttentionTensorLayout",
    "AttentionTileConfig",
    "DEFAULT_BIAS_BACKWARD",
    "AttentionBiasBackward",
    "FlashAttentionBackend",
    "SharedBiasLaunch",
    "PreparedAttention",
    "ResolvedAttentionTile",
    "SUPPORTED_DTYPES",
    "attention_bias_modifies_probabilities",
    "attention_bias_strides",
    "attention_admission_key",
    "attention_forward_launchable",
    "attention_tile_config",
    "attention_launch_context",
    "attention_lse_strides",
    "attention_shared_bias_strides",
    "attention_tensor_strides",
    "block_channel_size",
    "dispatch_attention",
    "fake_attention_backward",
    "fake_attention_forward",
    "fit_block",
    "make_attention_backward",
    "masked_attention_tile",
    "pair_mask_strides",
    "prepare_attention",
    "prepare_attention_mask",
    "resolve_scale",
    "run_attention_backward",
    "run_attention_forward",
    "setup_attention_context",
    "setup_attention_outputs",
    "supports_head_major_qkv",
    "supports_pair_bias",
    "supports_pair_mask",
]
