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

r"""Shared dispatch predicates for Torch compilation and external fake tensors."""

from __future__ import annotations

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake


def is_compiling() -> bool:
    r"""Return whether TorchDynamo/Torch compiler is tracing the current call."""
    return torch.compiler.is_compiling()


def is_external_fake(tensor: Tensor) -> bool:
    r"""Return whether ``tensor`` is an external FakeTensor."""
    tensor_type = type(tensor)
    return tensor_type is not Tensor and tensor_type is not torch.nn.Parameter and is_fake(tensor)


def is_tracing(*operands: Tensor | None) -> bool:
    r"""Return whether compilation is active or any operand is an external FakeTensor.

    Examples:
        >>> import torch
        >>> from oops.runtime import is_tracing
        >>> is_tracing(torch.zeros(2))
        False
    """
    return is_compiling() or any(tensor is not None and is_external_fake(tensor) for tensor in operands)
