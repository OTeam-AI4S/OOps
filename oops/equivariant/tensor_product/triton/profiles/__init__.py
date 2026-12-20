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

from dataclasses import replace

from oops.core import TargetProfile, TargetSelector

from .generic import WEIGHTED_TENSOR_PRODUCT_FALLBACK
from .sm80 import WEIGHTED_TENSOR_PRODUCT_TARGETS as _SM80_TARGETS

_SM90 = TargetSelector(backend="cuda", architectures=("sm90",))
WEIGHTED_TENSOR_PRODUCT_TARGETS = (
    *_SM80_TARGETS,
    TargetProfile(_SM90, replace(WEIGHTED_TENSOR_PRODUCT_FALLBACK, grad_features_basis_num_warps=2)),
)

__all__ = ["WEIGHTED_TENSOR_PRODUCT_FALLBACK", "WEIGHTED_TENSOR_PRODUCT_TARGETS"]
