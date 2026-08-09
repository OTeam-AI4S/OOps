# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch

from oops.runtime.cuda import CUDA_MAX_GRID_YZ, cuda_device_caps, tiled_grid_dim_fits


class TestCUDARuntime:
    @pytest.mark.parametrize(
        ("length", "expected"),
        [(0, True), (CUDA_MAX_GRID_YZ * 32, True), (CUDA_MAX_GRID_YZ * 32 + 1, False), (-1, False)],
        ids=["empty", "limit", "past-limit", "negative"],
    )
    def test_grid_dim_fits(self, length: int, expected: bool) -> None:
        assert tiled_grid_dim_fits(length, 32, CUDA_MAX_GRID_YZ) is expected

    def test_cuda_device_caps(self, cuda: torch.device) -> None:
        target = cuda_device_caps(cuda)
        major, minor = torch.cuda.get_device_capability(cuda)
        assert target.backend == "cuda" and target.architecture == f"sm{major}{minor}"
        assert (target.resources.shared_memory_per_block or 0) > 0
