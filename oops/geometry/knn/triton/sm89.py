# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _merge_scores(best_scores, candidate_scores):
    # Opposite pair maxima contain the largest scores of both sorted lists.
    return tl.sort(tl.maximum(best_scores, tl.flip(candidate_scores, 0)), descending=True)
