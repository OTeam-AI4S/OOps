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

from . import generic, kernel, normalization

clamped_direction = normalization._clamped_direction
load_coordinates = kernel._load_coordinates
prepare_coordinate_rows = generic._prepare_rows
spherical_harmonics_backward = generic._spherical_harmonics_backward
spherical_harmonics_forward = generic._spherical_harmonics_forward_impl
spherical_harmonics_vector_vjp = kernel._spherical_harmonics_vector_vjp
