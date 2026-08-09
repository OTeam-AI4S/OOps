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

r"""Autograd and functorch dispatch helpers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.autograd.forward_ad as forward_ad
from torch import Tensor
from torch._C import _functorch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from .operands import empty_contiguous
from .predicates import is_compiling
from .validation import unsupported


def tensors_require_grad(*tensors: Tensor | None) -> bool:
    r"""Return whether any tensor participates in autograd."""
    return any(tensor is not None and tensor.requires_grad for tensor in tensors)


def needs_grad(*tensors: Tensor | None) -> bool:
    r"""Return whether the current call needs an autograd-aware path."""
    return torch.is_grad_enabled() and tensors_require_grad(*tensors)


def zeros_with_dependency(tensor: Tensor, shape: tuple[int, ...] = (), *, compact: bool = False) -> Tensor:
    r"""Return zeros with a compact zero VJP, optionally backed by a scalar."""
    return _ZeroDependency.apply(tensor, shape, compact)


def empty_with_dependencies(output: Tensor, *tensors: Tensor | None) -> Tensor:
    r"""Attach zero-valued autograd edges without reading the operands."""
    for tensor in tensors:
        if tensor is not None and tensor.is_floating_point():
            output = output + zeros_with_dependency(tensor)
    return output


def has_forward_mode_tangent(*tensors: Tensor | None) -> bool:
    r"""Return whether any operand carries a forward-mode tangent."""
    if forward_ad._current_level < 0:
        return False
    return any(tensor is not None and forward_ad.unpack_dual(tensor).tangent is not None for tensor in tensors)


def functorch_transforms_active() -> bool:
    r"""Whether any torch.func interpreter is active, using Torch's direct C++ fast check."""
    return torch._C._are_functorch_transforms_active()


def plain_tensor_call(*operands: Tensor | None) -> bool:
    r"""Whether ordinary tensors can use the direct eager autograd entry."""
    return (
        not is_compiling()
        and all(value is None or type(value) in (Tensor, torch.nn.Parameter) for value in operands)
        and not is_in_torch_dispatch_mode()
        and not torch.overrides.has_torch_function(tuple(value for value in operands if value is not None))
        and not functorch_transforms_active()
    )


def unwrap_functorch_tensor(tensor: Tensor) -> Tensor:
    r"""Remove an active functorch wrapper."""
    return _functorch.get_unwrapped(tensor)


@contextmanager
def disable_functorch() -> Iterator[None]:
    r"""Run raw-storage VJP work below the active functorch interpreter."""
    with torch._C._DisableFuncTorch():
        yield


def forward_mode_active(*tensors: Tensor | None) -> bool:
    r"""Return whether a direct dual or a ``torch.func.jvp`` transform is active."""
    keys = _functorch_transform_keys()
    if keys == ():
        return has_forward_mode_tangent(*tensors)
    # Wrapped dual tensors cannot be inspected with unpack_dual.
    return _functorch.TransformType.Jvp in keys or forward_ad._current_level >= 0


def autograd_function_active(
    *tensors: Tensor | None,
    transforms_active: bool | None = None,
) -> bool:
    r"""Return whether the call requires a differentiation transform rule."""
    keys = _functorch_transform_keys(transforms_active)
    if keys == ():
        return has_forward_mode_tangent(*tensors)
    return (
        _functorch.TransformType.Jvp in keys or _functorch.TransformType.Grad in keys or forward_ad._current_level >= 0
    )


@contextmanager
def native_autograd() -> Iterator[None]:
    r"""Enable native differentiation within an opaque backward."""
    included = torch._C._dispatch_tls_local_include_set()
    excluded = torch._C._dispatch_tls_local_exclude_set()
    for key in (
        torch._C.DispatchKey.AutogradFunctionality,
        torch._C.DispatchKey.AutogradOther,
        torch._C.DispatchKey.AutogradNestedTensor,
        torch._C.DispatchKey.ADInplaceOrView,
    ):
        excluded = excluded.remove(key)
    with torch._C._ForceDispatchKeyGuard(included, excluded), torch.enable_grad():
        yield


def independent_grad_views(operands: Sequence[Tensor | None], needs: Sequence[bool]) -> tuple[Tensor | None, ...]:
    r"""Give requested argument slots separate VJPs while retaining their higher-order dependencies."""
    return tuple(
        value.view_as(value) if needed and value is not None else value
        for value, needed in zip(operands, needs, strict=True)
    )


def require_no_forward_mode(operator: str, *tensors: Tensor | None) -> None:
    r"""Raise ``OOpsUnsupportedError`` if forward-mode AD is active."""
    if forward_mode_active(*tensors):
        raise unsupported(
            operator,
            "does not support forward-mode AD",
            hint="use reverse-mode autograd or the equivalent Torch operation for a Jacobian-vector product",
        )


@torch.compiler.allow_in_graph
class _ZeroDependency(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(tensor, shape, compact):
        if any(statically_known_true(size == 0) for size in shape):
            return empty_contiguous(shape, device=tensor.device, dtype=tensor.dtype)
        output = torch.zeros(() if compact else shape, device=tensor.device, dtype=tensor.dtype)
        return output.expand(shape) if compact else output

    @staticmethod
    def setup_context(ctx, inputs, output):
        tensor, ctx.output_shape, ctx.compact = inputs
        ctx.input_shape = tensor.shape
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        # Preserve the cotangent dependency without allocating a dense zero.
        if gradient is None:
            return None, None, None
        if not (torch.is_grad_enabled() or has_forward_mode_tangent(gradient)):
            return _ZeroDependency.forward(gradient, ctx.input_shape, True), None, None
        return zeros_with_dependency(gradient, ctx.input_shape, compact=True), None, None

    @staticmethod
    def jvp(ctx, tangent, _shape, _compact):
        return None if tangent is None else zeros_with_dependency(tangent, ctx.output_shape, compact=ctx.compact)


def _functorch_transform_keys(transforms_active: bool | None = None) -> tuple[_functorch.TransformType, ...]:
    r"""Return the transform keys across the active functorch stack."""
    transforms_active = functorch_transforms_active() if transforms_active is None else transforms_active
    if not transforms_active:
        return ()
    return tuple(interpreter.key() for interpreter in _functorch.get_interpreter_stack())
