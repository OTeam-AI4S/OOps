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


def _indexed_reduce_native(
    values: Tensor,
    indices: Tensor,
    size: int,
    base: Tensor | None = None,
) -> Tensor:
    work_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    if base is None:
        output = torch.zeros((size, *values.shape[1:]), dtype=work_dtype, device=values.device)
    else:
        output = base.to(work_dtype, copy=True)
    return output.index_add_(0, indices, values.to(work_dtype)).to(values.dtype)
