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

from .nested import _pair_mask_from_token_mask_nested


def pair_mask_from_token_mask(token_mask: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Form pair validity by taking the outer conjunction of token validity.

    Args:
        token_mask: Dense validity values shaped ``(..., N)``, or a
            NestedTensor with ``(N_i,)`` elements. Nonzero values count as true.

    Returns:
        A bool tensor shaped ``(..., N, N)``, or a NestedTensor containing
        explicit packed ``(N_i, N_i)`` elements. The result equals
        ``token_mask.bool()[..., :, None] & token_mask.bool()[..., None, :]``.

    Raises:
        ValueError: The dense rank or nested logical topology is malformed.
        OOpsUnsupportedError: Nested storage is on an unsupported device
            or its launch extent is unsupported.

    Notes:
        Dense inputs accept any device and dtype supported by conversion to
        bool. Nested inputs require CUDA storage and preserve sample topology.
        Empty token elements produce empty pair elements.
        Both representations support full-graph compilation. Outputs are
        non-differentiable.

    Examples:
        >>> import torch
        >>> from oops import pair_mask_from_token_mask
        >>> mask = torch.tensor([True, False])
        >>> pair_mask_from_token_mask(mask).tolist()
        [[True, False], [False, False]]
    """
    if not isinstance(token_mask, NestedTensor):
        if token_mask.dim() < 1:
            raise ValueError("pair_mask_from_token_mask token_mask must have at least one dimension")
        dense_mask = token_mask.bool()
        return dense_mask[..., :, None] & dense_mask[..., None, :]
    return _pair_mask_from_token_mask_nested(token_mask)
