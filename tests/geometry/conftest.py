# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def cuda_sm80_plus(cuda):
    if torch.version.cuda is None or torch.cuda.get_device_capability(cuda)[0] < 8:
        pytest.skip("requires NVIDIA CUDA compute capability 8.0 or newer")
    return cuda
