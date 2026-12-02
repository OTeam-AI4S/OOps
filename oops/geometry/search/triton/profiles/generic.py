# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from oops.core import LaunchProfile

from ..schedule import SearchConfig, SearchProblem, SearchRule

PORTABLE_CONFIG = SearchConfig(
    block_positions=128,
    num_warps=1,
    prepare_block_positions=512,
    prepare_num_warps=4,
    finalize_block_items=512,
    finalize_num_warps=4,
)

SEARCH_PROFILE: LaunchProfile[SearchProblem, SearchConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
    rules=(
        SearchRule(
            config=replace(
                PORTABLE_CONFIG,
                block_positions=64,
                prepare_block_positions=64,
                prepare_num_warps=2,
                finalize_block_items=256,
                finalize_num_warps=2,
            ),
            max_size=64,
        ),
        SearchRule(
            config=replace(
                PORTABLE_CONFIG,
                block_positions=128,
                prepare_block_positions=128,
                prepare_num_warps=2,
            ),
            max_size=128,
        ),
    ),
)
