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
from torch import Tensor


def _validate_token_offsets(offsets: Tensor, total: int) -> list[int]:
    if offsets.device.type != "cpu" or offsets.dtype is not torch.int64 or offsets.dim() != 1:
        raise ValueError("pair_mask_from_token_mask offsets must be one-dimensional CPU int64")
    if offsets.numel() == 0:
        raise ValueError("pair_mask_from_token_mask offsets must include the initial zero")
    boundaries = offsets.tolist()
    if boundaries[0] != 0 or any(right < left for left, right in zip(boundaries, boundaries[1:])):
        raise ValueError("pair_mask_from_token_mask offsets must be monotonic and start at zero")
    if boundaries[-1] != total:
        raise ValueError("pair_mask_from_token_mask offsets do not cover packed token values")
    return boundaries
