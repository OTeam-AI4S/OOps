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

from contextlib import nullcontext
from itertools import chain

import torch

from oops.runtime import native_autograd

from .adjoint import (
    _has_empty_tensor_product,
    _tensor_product_adjoint_fake,
    _tensor_product_adjoint_live,
    _zero_tensor_product_adjoint,
)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")


def _make_symbolic_replay_adjoint(name, replay, *, device_types=None, autocast_context=None):
    r"""Register a weight-product replay that can append another native VJP at each derivative."""

    @torch.library.custom_op(
        name,
        mutates_args=(),
        device_types=device_types,
        schema=(
            "(Tensor[] inputs, int[] output_slots, int[] stage_sizes, int[] seed_slots, "
            "ScalarType? prepared_dtype, ScalarType? autocast_dtype) -> Tensor[]"
        ),
    )
    def derivative(inputs, output_slots, stage_sizes, seed_slots, prepared_dtype, autocast_dtype):
        context = nullcontext() if autocast_context is None else autocast_context(autocast_dtype)
        with native_autograd(), context:
            return _evaluate_replay(
                replay, inputs, output_slots, stage_sizes, seed_slots, prepared_dtype, autocast_dtype
            )

    _NEGATIVE_DISPATCH.impl(name, torch.library.fallthrough_kernel)

    @derivative.register_fake
    def _fake(inputs, output_slots, stage_sizes, seed_slots, prepared_dtype, autocast_dtype):
        grad, features, basis, _ = inputs[:4]
        live = _tensor_product_adjoint_live(features, basis, grad.shape)
        return [_tensor_product_adjoint_fake(inputs[slot], live) for slot in output_slots[-stage_sizes[-1] :]]

    def _setup_context(ctx, inputs, output):
        values, *stages = inputs
        ctx.save_for_backward(*values)
        ctx.stages = stages
        ctx.set_materialize_grads(False)

    def append_stage(inputs, output_slots, stage_sizes, seed_slots, directions, needs, prepared_dtype, autocast_dtype):
        requested = [slot for slot, needed in enumerate(needs) if needed]
        if not requested or not output_slots:
            return [None] * len(needs)

        values = list(inputs)
        seeds = list(seed_slots)
        # TensorList inputs carry tensors only. A missing direction gets a metadata slot.
        for direction in directions:
            if direction is None:
                seeds.append(-1)
            else:
                seeds.append(len(values))
                values.append(direction)
        results = iter(
            derivative(
                values,
                [*output_slots, *requested],
                [*stage_sizes, len(requested)],
                seeds,
                prepared_dtype,
                autocast_dtype,
            )
        )
        return [next(results) if needed else None for needed in needs]

    def _adjoint(ctx, directions):
        output_slots, stage_sizes, seed_slots, prepared_dtype, autocast_dtype = ctx.stages
        gradients = append_stage(
            ctx.saved_tensors,
            output_slots,
            stage_sizes,
            seed_slots,
            directions,
            ctx.needs_input_grad[0],
            prepared_dtype,
            autocast_dtype,
        )
        return gradients, None, None, None, None, None

    derivative.register_autograd(_adjoint, setup_context=_setup_context)

    def adjoint(inputs, first_needs, directions, needs, *, prepared_dtype=None, autocast_dtype=None):
        output_slots = [slot for slot, needed in enumerate(first_needs, start=1) if needed]
        seeds = [direction for direction, needed in zip(directions, first_needs, strict=True) if needed]
        return append_stage(inputs, output_slots, [len(output_slots)], [], seeds, needs, prepared_dtype, autocast_dtype)

    return adjoint


def _owned_outputs(outputs, inputs):
    owned = []
    for output in outputs:
        value = output.contiguous()
        # Opaque outputs must own their storage even if a native adjoint returns a view.
        if any(torch._C._is_alias_of(value, other) for other in chain(inputs, owned)):
            value = value.clone()
        owned.append(value)
    return owned


def _evaluate_replay(replay, inputs, output_slots, stage_sizes, seed_slots, prepared_dtype, autocast_dtype):
    terminals = [inputs[slot] for slot in output_slots[-stage_sizes[-1] :]]

    def zeros():
        return [torch.zeros(value.shape, device=value.device, dtype=value.dtype) for value in terminals]

    grad, features, basis, _ = inputs[:4]
    if _has_empty_tensor_product(features, basis, grad.shape):
        return [_zero_tensor_product_adjoint(value) for value in terminals]

    differentiated = set(output_slots)
    local = tuple(value.detach().requires_grad_(index in differentiated) for index, value in enumerate(inputs))
    stop = stage_sizes[0]
    # The first stage is the original VJP. Later stages differentiate its requested outputs.
    first_slots = output_slots[:stop]
    first_needs = [False, False, False]
    for slot, seed in zip(first_slots, seed_slots[:stop], strict=True):
        first_needs[slot - 1] = seed >= 0
    if not any(first_needs):
        return zeros()

    first = replay(local[:4], tuple(first_needs), prepared_dtype, autocast_dtype)
    outputs = tuple(first[slot - 1] for slot in first_slots)
    start = 0
    for count in stage_sizes[1:]:
        pairs = [
            (output, local[seed])
            for output, seed in zip(outputs, seed_slots[start:stop], strict=True)
            if seed >= 0 and output is not None and output.requires_grad
        ]
        if not pairs:
            return zeros()
        start, stop = stop, stop + count
        terminal = stop == len(output_slots)
        slots = output_slots[start:stop]
        selected = [True] * count if terminal else [seed >= 0 for seed in seed_slots[start:stop]]
        if not any(selected):
            return zeros()
        targets, cotangents = zip(*pairs, strict=True)
        active = tuple(local[slot] for slot, needed in zip(slots, selected, strict=True) if needed)
        gradients = iter(
            torch.autograd.grad(targets, active, cotangents, create_graph=not terminal, materialize_grads=True)
        )
        outputs = tuple(next(gradients) if needed else None for needed in selected)
    return _owned_outputs(outputs, inputs)
