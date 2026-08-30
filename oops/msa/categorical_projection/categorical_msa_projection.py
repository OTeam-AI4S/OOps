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

from .dense import _categorical_msa_projection_dense
from .nested import _categorical_msa_projection_nested


def categorical_msa_projection(
    tokens: Tensor | NestedTensor,
    continuous: Tensor | NestedTensor,
    weight: Tensor,
) -> Tensor | NestedTensor:
    r"""Project categorical MSA tokens and two continuous features.

    The result equals a bias-free linear projection of concatenated one-hot tokens
    and continuous features.

    Args:
        tokens: Int32 or int64 token indices ``(*shape,)`` or DanLing ``NestedTensor``
            elements with static or ragged axes. Indices lie in ``[0, V)``.
        continuous: Floating features ``(*shape, 2)`` or matching nested
            elements with a final feature axis of width two.
        weight: Projection matrix ``(C, V + 2)`` on the input device. A zero
            vocabulary size is supported when there are no token positions.

    Returns:
        Features ``(*shape, C)`` on the input device in the prepared projection
        dtype. Nested results preserve the token topology with channel width ``C``.

    Raises:
        ValueError: Shapes, devices, representations, or nested topologies disagree.
        OOpsUnsupportedError: Index dtype, floating dtype, device, layout,
            or forward-mode differentiation is unsupported, or native
            matmul precision changes during an execution.

    Notes:
        Nonempty calls require CUDA tokens and float16, bfloat16, or float32
        continuous features and weights sharing one prepared dtype. CUDA FP16/BF16
        autocast selects the floating projection/output dtype. Empty outputs retain
        shape, dtype, and zero autograd dependencies, including outside the
        nonempty CUDA domain.
        Inputs may be strided. Nested token and continuous inputs match by
        logical element coordinates, including when their packed layouts differ.

        First-order and higher-order reverse mode and ``torch.compile(fullgraph=True)``
        are supported; forward-mode AD is unsupported. PyTorch's scoped FP32 and
        relevant FP16/BF16 native matmul controls must remain unchanged throughout
        forward/backward, including cached compiled backward. Unsupported calls
        have no reference fallback.

    Examples:
        >>> import torch
        >>> from oops import categorical_msa_projection
        >>> if torch.cuda.is_available():
        ...     tokens = torch.tensor([[0, 1], [1, 0]], device="cuda")
        ...     continuous = torch.zeros(2, 2, 2, device="cuda")
        ...     weight = torch.ones(8, 4, device="cuda")
        ...     result = categorical_msa_projection(tokens, continuous, weight)
        ...     assert result.shape == (2, 2, 8)
    """
    if isinstance(tokens, NestedTensor):
        if not isinstance(continuous, NestedTensor):
            raise ValueError(
                "categorical_msa_projection tokens and continuous must both be NestedTensor or both be dense"
            )
        return _categorical_msa_projection_nested(tokens, continuous, weight)
    if isinstance(continuous, NestedTensor):
        raise ValueError("categorical_msa_projection tokens and continuous must both be NestedTensor or both be dense")
    return _categorical_msa_projection_dense(tokens, continuous, weight)
