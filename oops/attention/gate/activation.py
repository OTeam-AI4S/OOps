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

import torch
from torch import Tensor
from torch.nn import functional as F

from oops.runtime import forward_mode_active, functorch_transforms_active, needs_grad


def _stored_sigmoid(logits: Tensor) -> Tensor:
    if logits.dtype not in (torch.bfloat16, torch.float32, torch.float64):
        return torch.sigmoid(logits)
    if needs_grad(logits) or functorch_transforms_active() or forward_mode_active(logits):
        return _StoredSigmoid.apply(logits)
    return _stored_sigmoid_forward(logits)


def _stored_sigmoid_forward(logits: Tensor) -> Tensor:
    opmath = logits.float() if logits.dtype == torch.bfloat16 else logits
    return F.logsigmoid(opmath).exp().to(logits.dtype)


@torch.compiler.allow_in_graph
class _StoredSigmoid(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(logits: Tensor) -> Tensor:
        return _stored_sigmoid_forward(logits)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        del inputs
        ctx.save_for_backward(output)
        ctx.save_for_forward(output)

    @staticmethod
    def backward(ctx, upstream: Tensor) -> Tensor:
        (stored,) = ctx.saved_tensors
        return torch.ops.aten.sigmoid_backward(upstream, stored)

    @staticmethod
    def jvp(ctx, direction: Tensor) -> Tensor:
        (stored,) = ctx.saved_tensors
        return torch.ops.aten.sigmoid_backward(direction, stored)
