# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import PORTABLE_POLICY, LayerNormLaunchPolicy, LayerNormProblem

FORWARD_FALLBACK: LaunchProfile[LayerNormProblem, LayerNormLaunchPolicy] = LaunchProfile(PORTABLE_POLICY)
BACKWARD_FALLBACK: LaunchProfile[LayerNormProblem, LayerNormLaunchPolicy] = LaunchProfile(PORTABLE_POLICY)
