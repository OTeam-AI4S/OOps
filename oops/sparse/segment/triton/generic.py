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

from torch import Tensor

from ...csr.triton.backend import sum_backward_csr, sum_csr, supports_reduction_layout


def supports_segment_sum(values: Tensor, row_offsets: Tensor) -> bool:

    return supports_reduction_layout(values, row_offsets)


def _launch_segment_backward(
    grad_out: Tensor,
    values: Tensor,
    output: Tensor,
    row_offsets: Tensor,
    num_edges: int,
    inferred_segments: int,
    reduction: str,
    *,
    segment_ids: Tensor | None = None,
) -> Tensor:
    del values, output, reduction
    return sum_backward_csr(grad_out, row_offsets, num_edges, inferred_segments, segment_ids)


def _execute_segment_sum_forward(
    values: Tensor, row_offsets: Tensor, segment_ids: Tensor | None, out_segments: int, inferred_segments: int
) -> Tensor:
    return sum_csr(values, row_offsets, out_segments, inferred_segments, segment_ids)
