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

from collections.abc import Sequence

import torch
from torch import Tensor
from torch._prims_common import is_contiguous
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    compact_shape,
    copy_cuda_operand,
    expand_to_shape,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
    needs_grad,
    require_shape,
    restore_compact_view,
)


def _expand_index_prefix(index: Tensor, prefix: Sequence[int], operator: str) -> Tensor:
    message = f"{operator} index batch dimensions must match or broadcast"
    shape = (*prefix, index.shape[-1])
    if not (is_compiling() or is_external_fake(index)):
        for size, target in zip(index.shape[:-1], prefix, strict=True):
            require_shape((size == 1) | (size == target), message)
        return index.expand(shape)
    return expand_to_shape(index, shape, message)


def _pack_reduction_operand(value: Tensor) -> Tensor:
    if value.is_cuda and (is_compiling() or is_external_fake(value)):
        return value if is_contiguous(value, false_if_dde=True) else copy_cuda_operand(value, value.dtype)
    return value.contiguous()


# AOT traces this pure-Torch adjoint while preserving its forward-mode rule.
@torch.compiler.allow_in_graph
class _TokenGather(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(token, index, dim, select):
        return token.index_select(dim, index) if select else token.gather(dim, index)

    @staticmethod
    def setup_context(ctx, inputs, output):
        token, index, dim, select = inputs
        ctx.shape = token.shape
        ctx.dtype = token.dtype
        ctx.dim = dim
        ctx.select = select
        ctx.save_for_backward(index)
        ctx.save_for_forward(index)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None, None
        (index,) = ctx.saved_tensors
        dtype = torch.float32 if ctx.dtype in (torch.float16, torch.bfloat16) else ctx.dtype
        live = torch.sym_min(gradient.numel(), 1)
        shape = ctx.shape
        if not statically_known_true(live == 1):
            dim = ctx.dim % gradient.ndim
            shape = compact_shape(shape, live)
            # Leave the indexing axis empty so scatter never writes into the scalar zero.
            source_shape = (*shape[:dim], live * gradient.shape[dim], *shape[dim + 1 :])
            gradient = gradient.as_strided(source_shape, gradient.stride())
            index = index[: source_shape[dim]] if ctx.select else index.as_strided(source_shape, index.stride())
        result = torch.zeros(shape, device=gradient.device, dtype=dtype)
        gradient = gradient.to(dtype)
        functional = functorch_transforms_active()
        if ctx.select:
            add = result.index_add if functional else result.index_add_
        else:
            add = result.scatter_add if functional else result.scatter_add_
        result = add(ctx.dim, index, gradient).to(ctx.dtype)
        if not statically_known_true(live == 1):
            result = restore_compact_view(result, ctx.shape, live)
        return result, None, None, None

    @staticmethod
    def jvp(ctx, tangent, index_tangent, dim_tangent, select_tangent):
        if tangent is None:
            return None
        (index,) = ctx.saved_tensors
        return tangent.index_select(ctx.dim, index) if ctx.select else tangent.gather(ctx.dim, index)


def _gather(token: Tensor, index: Tensor, dim: int, select: bool) -> Tensor:
    if needs_grad(token) and (
        token.dtype in (torch.float16, torch.bfloat16)
        or (token.layout == index.layout == torch.strided and not statically_known_true(index.numel() > 0))
    ):
        return _TokenGather.apply(token, index, dim, select)
    return token.index_select(dim, index) if select else token.gather(dim, index)


def _active_atoms(mapping: Tensor, dim: int, live: int) -> Tensor:
    return mapping if statically_known_true(live == 1) else mapping.narrow(dim, 0, live * mapping.shape[dim])


def _restore_atom_axis(output: Tensor, dim: int, atoms: int) -> Tensor:
    if statically_known_true(output.shape[dim] == atoms):
        return output
    # The logical atom extent changes only when the output has zero volume.
    shape = list(output.shape)
    shape[dim] = atoms
    return output.reshape(shape)
