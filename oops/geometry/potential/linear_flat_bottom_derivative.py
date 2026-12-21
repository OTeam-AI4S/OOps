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

from ._linear_flat_bottom import _linear_flat_bottom_derivative_unchecked, _validate_linear_flat_bottom


def linear_flat_bottom_derivative(
    value: Tensor,
    slope: Tensor,
    lower_bound: Tensor,
    upper_bound: Tensor,
) -> Tensor:
    r"""Differentiate a linear flat-bottom energy with respect to its value.

    Args:
        value: Dense strided CPU or CUDA float16, bfloat16, float32, or float64
            tensor of any rank, including a scalar or an empty tensor.
        slope: Same-device, same-dtype penalty slope broadcastable with
            ``value``, ``lower_bound``, and ``upper_bound``.
        lower_bound: Same-device, same-dtype lower bound broadcastable with
            the other operands.
        upper_bound: Same-device, same-dtype upper bound broadcastable with
            the other operands.

    Returns:
        A tensor shaped by broadcasting all four operands, in the operand
        dtype. Entries strictly below ``lower_bound`` have derivative
        ``-slope``, entries strictly above ``upper_bound`` have derivative
        ``slope``, and all other entries are zero. If the bounds are inverted
        and both strict comparisons hold, the positive upper-bound derivative
        is selected, matching the reference implementation.

    Raises:
        TypeError: An operand is not a tensor.
        ValueError: Operand dtypes, devices, or broadcast shapes disagree.
        OOpsUnsupportedError: An operand dtype, device, storage layout, or
            strict deterministic CUDA broadcast gradient reduction is
            unsupported.

    Notes:
        Comparisons are strict, so values equal to a bound and NaN values
        have zero derivative. Operands may be strided, broadcasts may
        introduce leading axes, and empty shapes are supported. First-order
        reverse-mode differentiation follows the selected slope branch, so
        the gradient with respect to ``slope`` is ``-1`` below, ``+1`` above,
        and zero elsewhere; the masks themselves are non-differentiable.
        Autocast preserves the operand dtype and working precision. FakeTensor
        metadata and full-graph compilation are supported.

    Examples:
        >>> import torch
        >>> from oops import linear_flat_bottom_derivative
        >>> value = torch.tensor([-1.0, 0.5, 3.0])
        >>> derivative = linear_flat_bottom_derivative(
        ...     value, torch.tensor(2.0), torch.tensor(0.0), torch.tensor(2.0)
        ... )
        >>> derivative.tolist()
        [-2.0, 0.0, 2.0]
    """
    _validate_linear_flat_bottom("linear_flat_bottom_derivative", value, slope, lower_bound, upper_bound)
    return _linear_flat_bottom_derivative_unchecked(value, slope, lower_bound, upper_bound)
