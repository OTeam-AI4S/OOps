# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import (
    CrossEntropyConfig,
    CrossEntropyProblem,
    CrossEntropySchedule,
    DistogramCrossEntropyConfig,
    DistogramCrossEntropyProblem,
    DistogramCrossEntropySchedule,
)

CROSS_ENTROPY = CrossEntropySchedule(CrossEntropyConfig(block_classes=8192))
DISTOGRAM_CROSS_ENTROPY = DistogramCrossEntropySchedule(DistogramCrossEntropyConfig(max_block_elements=8192))


CROSS_ENTROPY_FORWARD_FALLBACK = LaunchProfile[CrossEntropyProblem, CrossEntropySchedule](CROSS_ENTROPY)
DISTOGRAM_FORWARD_FALLBACK = LaunchProfile[DistogramCrossEntropyProblem, DistogramCrossEntropySchedule](
    DISTOGRAM_CROSS_ENTROPY
)
