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

from itertools import chain

import torch

from oops.runtime import native_autograd

from .assignment import _assignment_directions, _native_hvp


def _register_assignment_mean_replay(exact_hvp):
    @torch.library.custom_op(
        "oops::_assignment_mean_replay",
        mutates_args=(),
        device_types=("cpu", "cuda"),
        schema=(
            "(Tensor[] values, Tensor offset, Tensor[] state, int[] direction_slots, "
            "int[] output_slots, int[] stage_sizes, int[]? seed_slots) -> Tensor[]"
        ),
    )
    def replay(values, offset, state, direction_slots, output_slots, stage_sizes, seed_slots):
        terminal_slots = output_slots[-stage_sizes[-1] :]
        atom, weights, mask, upstream = values[:4]
        outputs = None
        if atom.shape[-2] and upstream.numel() and any(slot >= 0 for slot in direction_slots):
            if len(stage_sizes) == 1:
                directions = tuple(None if slot < 0 else values[slot] for slot in direction_slots)
                gradients = exact_hvp(atom, weights, mask, offset, upstream, directions, state)
                outputs = tuple(gradients[slot] for slot in terminal_slots)
            else:
                with native_autograd():
                    outputs = _differentiate_hvp(values, offset, direction_slots, output_slots, stage_sizes, seed_slots)
        if outputs is None:
            return [torch.zeros_like(values[slot], memory_format=torch.contiguous_format) for slot in terminal_slots]
        owned = []
        for output in outputs:
            value = output.contiguous()
            if any(torch._C._is_alias_of(value, other) for other in chain(values, (offset,), state, owned)):
                value = value.clone()
            owned.append(value)
        return owned

    @replay.register_fake
    def _fake(values, offset, state, direction_slots, output_slots, stage_sizes, seed_slots):
        return [
            torch.empty_like(values[slot], memory_format=torch.contiguous_format)
            for slot in output_slots[-stage_sizes[-1] :]
        ]

    def _setup(ctx, inputs, output):
        values, offset, state, *stages = inputs
        ctx.save_for_backward(*values, offset, *state)
        ctx.num_values = len(values)
        ctx.stages = stages
        ctx.set_materialize_grads(False)

    def _append_directions(values, directions):
        slots = []
        for direction in directions:
            slots.append(-1 if direction is None else len(values))
            if direction is not None:
                values.append(direction)
        return slots

    def _backward(ctx, cotangents):
        saved = ctx.saved_tensors
        values = list(saved[: ctx.num_values])
        offset, *state = saved[ctx.num_values :]
        direction_slots, output_slots, stage_sizes, seed_slots = ctx.stages
        needs = ctx.needs_input_grad[0]
        requested = [slot for slot, need in enumerate(needs) if need]
        gradients = iter(())
        if requested:
            seeds = _append_directions(values, cotangents)
            gradients = iter(
                replay(
                    values,
                    offset,
                    state,
                    direction_slots,
                    [*output_slots, *requested],
                    [*stage_sizes, len(requested)],
                    [*(seed_slots or ()), *seeds],
                )
            )
        result = [next(gradients) if need else None for need in needs]
        return result, None, [None] * len(state), None, None, None, None

    replay.register_autograd(_backward, setup_context=_setup)

    def adjoint(operands, offset, state, directions, needs):
        outputs = [slot for slot, need in enumerate(needs) if need]
        if not outputs:
            return (None,) * len(needs)
        values = list(operands)
        direction_slots = _append_directions(values, directions)
        gradients = iter(replay(values, offset, list(state), direction_slots, outputs, [len(outputs)], None))
        return tuple(next(gradients) if need else None for need in needs)

    return adjoint


def _differentiate_hvp(values, offset, direction_slots, output_slots, stage_sizes, seed_slots):
    active_slots = set(output_slots)
    local = tuple(value.detach().requires_grad_(index in active_slots) for index, value in enumerate(values))
    atom, weights, mask, upstream = local[:4]
    directions = tuple(None if slot < 0 else local[slot] for slot in direction_slots)
    first = _native_hvp(atom, weights, mask, offset, upstream, *_assignment_directions(local[:3], directions))
    stop = stage_sizes[0]
    outputs = tuple(first[slot] for slot in output_slots[:stop])
    start = 0
    for count in stage_sizes[1:]:
        pairs = [
            (output, local[seed])
            for output, seed in zip(outputs, seed_slots[start:stop], strict=True)
            if seed >= 0 and output is not None and output.requires_grad
        ]
        start, stop = stop, stop + count
        terminal = stop == len(output_slots)
        slots = output_slots[start:stop]
        needed = [True] * count if terminal else [seed >= 0 for seed in seed_slots[start:stop]]
        if not pairs or not any(needed):
            return None
        targets, cotangents = zip(*pairs, strict=True)
        inputs = tuple(local[slot] for slot, need in zip(slots, needed, strict=True) if need)
        gradients = iter(
            torch.autograd.grad(targets, inputs, cotangents, create_graph=not terminal, materialize_grads=True)
        )
        outputs = tuple(next(gradients) if need else None for need in needed)
    return outputs
