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

from . import generic, kernel

LAYER_NORM_STATE_FIELDS = 3
layer_norm_epsilon = generic._layer_norm_epsilon
layer_norm_apply_rstd = kernel._layer_norm_apply_rstd
layer_norm_state = kernel._layer_norm_state
layer_norm_value = kernel._layer_norm_value
load_layer_norm_state = kernel._load_layer_norm_state
store_layer_norm_state = kernel._store_layer_norm_state
layer_norm_row_addressing = generic._row_addressing
layer_norm_row_bases = kernel._row_bases

layer_norm_forward_into = generic._layer_norm_forward_into
layer_norm_backward = generic._backward
