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

from . import generic as _generic
from . import ordered as _ordered

_SUPPORTED_DTYPES = _generic._SUPPORTED_DTYPES
supports_reduction_layout = _generic._supports_reduction_layout
rows_per_edge = _generic._rows_per_edge
flat_features = _generic._flat_features
sum_csr = _generic._sum_csr
sum_csr_ordered_products = _generic._sum_csr_ordered_products
sum_backward_csr = _generic._sum_backward_csr

sum_indexed_ordered_products = _ordered._sum_indexed_ordered_products
