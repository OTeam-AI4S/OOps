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

from contextlib import contextmanager

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    forward_mode_active,
    functorch_transforms_active,
    native_autograd,
    needs_grad,
    resolve_neg_for_layout,
)
from oops.runtime.operands import resolve_neg_for_layout_forward_ad


def _gate_forward_mode_active(*operands: Tensor | None) -> bool:
    # Dynamo tracks the forward level while staging the transform's body.
    if torch.compiler.is_compiling() and functorch_transforms_active():
        return forward_ad._current_level >= 0
    return forward_mode_active(*operands)


def _resolve_gate_negative(value: Tensor) -> Tensor:
    if _gate_forward_mode_active(value):
        return resolve_neg_for_layout_forward_ad(value)
    return resolve_neg_for_layout(value)


def compiling_gate_jvp(value: Tensor) -> bool:
    return torch.compiler.is_compiling() and forward_ad._current_level >= 0 and value.device.type in ("cpu", "cuda")


def compile_gate_jvp(adapters, operands, allowed, *metadata):
    external, visible = adapters
    device = operands[0].device.type
    amp_dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
    dual = _visible_gate_dual(visible, operands, allowed, amp_dtype, *metadata)
    return external(*operands, amp_dtype, *metadata) if dual is None else dual


def unpack_gate_jvp(operands, directions, level):
    if forward_ad._current_level < 0:
        return operands, directions
    with native_autograd():
        pairs = tuple(
            forward_ad.unpack_dual(value, level=level) if value is not None else (None, None) for value in operands
        )
    return tuple(primal for primal, _ in pairs), tuple(
        tangent if direction is None else direction for (_, tangent), direction in zip(pairs, directions, strict=True)
    )


def fake_gate_jvp(single, output_weight, amp_dtype):
    dtype = output_weight.dtype
    if amp_dtype is not None and dtype in STANDARD_FLOAT_DTYPES:
        dtype = amp_dtype
    output = single.new_empty((*single.shape[:-1], output_weight.shape[0]), dtype=dtype)
    fan_in = output_weight.shape[1]
    if single.is_cuda or statically_known_true(fan_in > 0) or statically_known_true(output_weight.shape[0] == 0):
        return output
    compact = output.new_empty(output.shape[-1:]).expand(output.shape)
    if statically_known_true(fan_in == 0):
        return compact
    live = torch.sym_min(fan_in, 1)
    strides = tuple(
        live * dense + (1 - live) * empty for dense, empty in zip(output.stride(), compact.stride(), strict=True)
    )
    return torch.empty_strided(output.shape, strides, dtype=output.dtype, device=output.device)


def register_gate_jvp(name, operand_schema, metadata_schema, native, visible_native, meta, noperands, allowed):
    schema = f"{operand_schema}, {metadata_schema}"
    dirs_schema = ", ".join(f"Tensor? direction_{i}" for i in allowed)
    visible_schema = f"{schema}, {dirs_schema}, int level"
    nmetadata = len(metadata_schema.split(","))
    nbase = noperands + nmetadata
    ntensors = noperands + len(allowed)

    _LIBRARY.define(f"{name}({schema}) -> Tensor")
    external = getattr(torch.ops.oops, name).default

    def run_external(*args):
        with _logical_dispatch():
            return native(*args)

    _LIBRARY.impl(name, run_external, "CompositeExplicitAutograd")
    torch.library.register_fake(external, meta, lib=_LIBRARY)

    def run_visible(*args):
        with _logical_dispatch():
            return visible_native(*args)

    @torch.library.custom_op(f"oops::{name}_visible", mutates_args=(), schema=f"({visible_schema}) -> (Tensor, Tensor)")
    def visible(*args):
        return run_visible(*args)

    @visible.register_fake
    def visible_meta(*args):
        primal = meta(*args[:nbase])
        # The paired projection rule materializes both outputs.
        return primal.new_empty(primal.shape), primal.new_empty(primal.shape)

    def replay(gradient, tangent_gradient, values, metadata, needs, *, paired, create_graph=False):
        with native_autograd(), _logical_dispatch():
            variables = tuple(
                (
                    value
                    if value is None
                    else value.view_as(value) if create_graph else value.detach().requires_grad_(need)
                )
                for value, need in zip(values, needs, strict=True)
            )
            active = tuple(value for value, need in zip(variables, needs, strict=True) if need)
            args = (*variables[:noperands], *metadata, *(variables[noperands:] if paired else ()))
            outputs = visible_native(*args, 0) if paired else (native(*args),)
            coefficients = (gradient, tangent_gradient) if paired else (gradient,)
            pairs = tuple(
                (output, grad)
                for output, grad in zip(outputs, coefficients, strict=True)
                if output.requires_grad and grad is not None
            )
            if pairs:
                targets, coeff = zip(*pairs, strict=True)
                gradients = iter(
                    torch.autograd.grad(targets, active, coeff, create_graph=create_graph, materialize_grads=True)
                )
            else:
                gradients = (torch.zeros_like(value) for value in active)
        return [next(gradients).contiguous() if need else None for need in needs]

    replay_schema = f"(Tensor? gradient, Tensor? tangent_gradient, {visible_schema}, "

    @torch.library.custom_op(
        f"oops::{name}_vjp",
        mutates_args=(),
        schema=replay_schema + "bool[] needs, bool paired) -> Tensor?[]",
    )
    def replay_op(gradient, tangent_gradient, *args):
        values = (*args[:noperands], *args[nbase:-3])
        return replay(gradient, tangent_gradient, values, args[noperands:nbase], args[-2], paired=args[-1])

    @replay_op.register_fake
    def replay_op_meta(gradient, tangent_gradient, *args):
        values = (*args[:noperands], *args[nbase:-3])
        needs = args[-2]
        return [value.new_empty(value.shape) if need else None for value, need in zip(values, needs, strict=True)]

    def setup_visible(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:noperands], *inputs[nbase:-1])
        ctx.gate_metadata = inputs[noperands:nbase]
        ctx.set_materialize_grads(False)

    def visible_backward(ctx, gradient, tangent_gradient):
        values, metadata = ctx.saved_tensors, ctx.gate_metadata
        needs = ctx.needs_input_grad[:noperands] + ctx.needs_input_grad[nbase:-1]
        if torch.is_grad_enabled():
            gradients = replay(gradient, tangent_gradient, values, metadata, needs, paired=True, create_graph=True)
        else:
            gradients = replay_op(
                gradient, tangent_gradient, *values[:noperands], *metadata, *values[noperands:], 0, list(needs), True
            )
        return *gradients[:noperands], *(None,) * nmetadata, *gradients[noperands:], None

    visible.register_autograd(visible_backward, setup_context=setup_visible)

    class TraceExternal(torch.autograd.Function):
        @staticmethod
        def forward(*args):
            with torch._C._AutoDispatchBelowAutograd():
                return external(*args)

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(*inputs[:noperands])
            ctx.gate_metadata = inputs[noperands:]

        @staticmethod
        def backward(ctx, gradient):
            values, metadata = ctx.saved_tensors, ctx.gate_metadata
            needs = ctx.needs_input_grad[:noperands]
            if torch.is_grad_enabled():
                gradients = replay(gradient, None, values, metadata, needs, paired=False, create_graph=True)
            else:
                zeros = (None,) * (ntensors - noperands)
                gradients = replay_op(
                    gradient, None, *values, *metadata, *zeros, 0, [*needs, *(False,) * len(zeros)], False
                )
            return *gradients[:noperands], *(None,) * nmetadata

    def dispatch(*args):
        operands = args[:noperands]
        if not any(is_fake(value) for value in operands if value is not None):
            return run_external(*args)
        dual = _visible_gate_dual(visible, operands, allowed, *args[noperands:])
        if dual is not None:
            return dual
        if needs_grad(*operands):
            return TraceExternal.apply(*args)
        with torch._C._AutoDispatchBelowAutograd():
            return external(*args)

    _LIBRARY.impl(name, dispatch, "Autograd")
    for op in (name, f"{name}_visible", f"{name}_vjp"):
        _LIBRARY.impl(op, torch.library.fallthrough_kernel, "Negative")
        _LIBRARY.impl(op, torch.library.fallthrough_kernel, "Conjugate")
    return external, visible


def _visible_gate_dual(visible, operands, allowed, *metadata):
    primals = list(operands)
    directions = []
    for i in allowed:
        if operands[i] is None:
            directions.append(None)
            continue
        primal, tangent = forward_ad.unpack_dual(operands[i])
        if tangent is not None:
            primals[i] = primal
        directions.append(tangent)
    if all(direction is None for direction in directions):
        return None
    primal, tangent = visible(*primals, *metadata, *directions, forward_ad._current_level)
    return forward_ad.make_dual(primal, tangent)


@contextmanager
def _logical_dispatch():
    # The opaque dispatch leaves logical bits set, but excludes their keys during redispatch.
    included = torch._C._dispatch_tls_local_include_set()
    excluded = torch._C._dispatch_tls_local_exclude_set()
    for key in (torch._C.DispatchKey.Negative, torch._C.DispatchKey.Conjugate):
        excluded = excluded.remove(key)
    with torch._C._ForceDispatchKeyGuard(included, excluded):
        yield


_LIBRARY = torch.library.Library("oops", "FRAGMENT")
