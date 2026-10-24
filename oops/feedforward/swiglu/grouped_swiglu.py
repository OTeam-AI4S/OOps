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

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_shape, unsupported
from oops.sparse.csr import validate_row_offsets

from ._contract import _validate_operands
from .triton import run_swiglu


def grouped_swiglu(
    input: Tensor,
    row_offsets: Tensor,
    *,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
) -> Tensor:
    r"""Apply independent SwiGLU FFNs to contiguous groups of packed rows.

    Args:
        input: Packed CUDA features ``(M, C)``.
        row_offsets: Same-device int32/int64 boundaries ``(E + 1,)``.
            They start at zero, are nondecreasing, and end at M. Repeated
            boundaries denote empty groups. CUDA contents are trusted.
        gate_weight: Per-group gate projections ``(E, H, C)``.
        up_weight: Per-group value projections ``(E, H, C)``.
        down_weight: Per-group output projections ``(E, C, H)``.

    Returns:
        Packed ``(M, C)`` updates in the prepared projection dtype.

    Raises:
        ValueError: Operand shapes, devices, or index metadata disagree.
        OOpsUnsupportedError: Device, dtype, layout, precision state, or AD
            mode is unsupported.

    Notes:
        Each group computes the same equation and rounding boundaries as
        ``swiglu``. There is no routing, normalization, token dropping or
        communication. FP32 grouped products follow the scoped matmul precision
        policy; supported precision controls must remain fixed through backward.
        FP16/BF16/FP32, CUDA half autocast, empty groups or widths, first-order
        reverse mode and full-graph compilation are supported. An empty group
        set requires an empty input. Empty groups receive zero
        packed-weight gradients. Weight gradients accumulate in FP32 before
        casting to the prepared parameter dtype.
        Forward mode and higher-order AD are unsupported.

    Examples:
        >>> import torch
        >>> from oops import grouped_swiglu
        >>> if torch.cuda.is_available():
        ...     input = torch.zeros(3, 4, device="cuda")
        ...     offsets = torch.tensor([0, 1, 3], device="cuda")
        ...     gate_weight = torch.ones(2, 3, 4, device="cuda")
        ...     up_weight = torch.ones_like(gate_weight)
        ...     down_weight = torch.ones(2, 4, 3, device="cuda")
        ...     output = grouped_swiglu(input, offsets, gate_weight=gate_weight,
        ...                             up_weight=up_weight, down_weight=down_weight)
        ...     assert torch.equal(output, input)
    """
    if isinstance(input, NestedTensor):
        raise unsupported("grouped_swiglu", "requires a packed dense input")
    weights = gate_weight, up_weight, down_weight
    dtype = _validate_operands("grouped_swiglu", input, weights, grouped=True)
    if row_offsets.device != input.device:
        raise ValueError("grouped_swiglu row_offsets must share the input device")
    groups = validate_row_offsets(row_offsets, num_edges=input.shape[0])
    require_shape(groups == gate_weight.shape[0], "grouped_swiglu row_offsets must have shape (E + 1,)")
    require_shape((groups != 0) | (input.shape[0] == 0), "grouped_swiglu with no groups requires an empty input")
    return run_swiglu(input, *weights, row_offsets, dtype=dtype)
