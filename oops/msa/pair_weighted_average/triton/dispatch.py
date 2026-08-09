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

from functools import partial

import torch

from oops.core import TargetDescriptor

from . import generic
from .profiles import _projection_rows


def _select_gate_output(target: TargetDescriptor, dtype: torch.dtype):
    row_tiles = _projection_rows(target, dtype)
    return partial(generic._gate_output, row_tiles=row_tiles), True


def _select_value_projection_rows(target: TargetDescriptor, dtype: torch.dtype) -> tuple[int, int, int]:
    return _projection_rows(target, dtype)
