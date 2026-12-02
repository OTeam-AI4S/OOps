# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import InterResidueLddtConfig, InterResidueLddtProblem

PORTABLE_CONFIG = InterResidueLddtConfig()

INTER_RESIDUE_LDDT_PROFILE: LaunchProfile[InterResidueLddtProblem, InterResidueLddtConfig] = LaunchProfile(
    default=PORTABLE_CONFIG,
)
