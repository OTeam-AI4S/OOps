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

from .generic import (
    norm_projection_backward,
    norm_projection_forward,
    prepare_eager_norm_projection,
    require_norm_projection_precision,
    resolve_norm_projection_precision,
    supports_norm_projection,
    supports_prepared_norm_projection,
)
from .ops import (
    triton_norm_projection,
)

__all__ = [
    "norm_projection_backward",
    "norm_projection_forward",
    "prepare_eager_norm_projection",
    "require_norm_projection_precision",
    "resolve_norm_projection_precision",
    "supports_norm_projection",
    "supports_prepared_norm_projection",
    "triton_norm_projection",
]
