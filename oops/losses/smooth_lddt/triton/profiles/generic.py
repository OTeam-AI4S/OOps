# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import LaunchProfile

from ..schedule import (
    SmoothLddtDenseConfig,
    SmoothLddtDenseProblem,
    SmoothLddtDenseSchedule,
    SmoothLddtMaskConfig,
    SmoothLddtMaskProblem,
    SmoothLddtMaskSchedule,
    SmoothLddtPairDistanceConfig,
    SmoothLddtPairDistanceProblem,
    SmoothLddtPairDistanceSchedule,
    SmoothLddtSparseConfig,
    SmoothLddtSparseCoordsSchedule,
    SmoothLddtSparseProblem,
    SmoothLddtSparseSchedule,
)

SMOOTH_LDDT_DENSE = SmoothLddtDenseSchedule(SmoothLddtDenseConfig())
SMOOTH_LDDT_MASK = SmoothLddtMaskSchedule(SmoothLddtMaskConfig())
SMOOTH_LDDT_PAIR_DISTANCE = SmoothLddtPairDistanceSchedule(SmoothLddtPairDistanceConfig())
SMOOTH_LDDT_SPARSE = SmoothLddtSparseSchedule(SmoothLddtSparseConfig())
SMOOTH_LDDT_SPARSE_COORDS = SmoothLddtSparseCoordsSchedule(
    SMOOTH_LDDT_PAIR_DISTANCE,
    SMOOTH_LDDT_SPARSE,
)


DENSE_FALLBACK = LaunchProfile[SmoothLddtDenseProblem, SmoothLddtDenseSchedule](SMOOTH_LDDT_DENSE)
MASK_FORWARD_FALLBACK = LaunchProfile[SmoothLddtMaskProblem, SmoothLddtMaskSchedule](SMOOTH_LDDT_MASK)
PAIR_DISTANCE_FALLBACK = LaunchProfile[SmoothLddtPairDistanceProblem, SmoothLddtPairDistanceSchedule](
    SMOOTH_LDDT_PAIR_DISTANCE
)
SPARSE_FALLBACK = LaunchProfile[SmoothLddtSparseProblem, SmoothLddtSparseSchedule](SMOOTH_LDDT_SPARSE)
