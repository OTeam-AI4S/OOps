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

r"""Storage dtypes and mutable native-matmul precision domains."""

from __future__ import annotations

from enum import IntFlag

import torch


class NativeMatmulDomain(IntFlag):
    r"""Native-matmul and Triton ``tl.dot`` precision controls carried through semantic ABIs."""

    FP32 = 1
    FP16 = 2
    BF16 = 4
    TRITON_FP32 = 8


HALF_DTYPES = (torch.float16, torch.bfloat16)
STANDARD_FLOAT_DTYPES = (*HALF_DTYPES, torch.float32)
