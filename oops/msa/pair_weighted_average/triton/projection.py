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

from math import prod

import torch
from torch import Tensor


def _prepare_projections(weights: list[Tensor], dtype: torch.dtype, copies_needed) -> tuple[list[Tensor], Tensor]:
    sources = [weight for weight, copy in zip(weights, copies_needed, strict=True) if copy]
    sizes = [weight.numel() for weight in sources]
    bank = torch.empty(sum(sizes), device=weights[0].device, dtype=dtype)
    if not sources:
        return weights, bank
    copies = [part.view(source.shape) for part, source in zip(bank.split(sizes), sources, strict=True)]
    if len(sources) > 1 and all(
        weight.dtype == sources[0].dtype and weight.is_contiguous() and not weight.is_neg() for weight in sources
    ):
        torch._foreach_copy_(copies, sources)
    else:
        for target, source in zip(copies, sources, strict=True):
            target.copy_(source)
    prepared = iter(copies)
    return [next(prepared) if copy else weight for weight, copy in zip(weights, copies_needed, strict=True)], bank


def _restore_projections(weights, bank, shapes):
    sizes = [prod(shape) for weight, shape in zip(weights, shapes, strict=True) if weight is None]
    slices = iter(bank.split(sizes)) if sizes else iter(())
    return tuple(
        weight if weight is not None else next(slices).view(shape)
        for weight, shape in zip(weights, shapes, strict=True)
    )


class ProjectionGradients:
    def __init__(
        self,
        parameters: tuple[Tensor, Tensor, Tensor],
        requested: tuple[bool, bool, bool],
        accumulate: bool,
    ) -> None:
        self.parameters = parameters
        self.requested = requested
        self.accumulate = accumulate
        self.buffers: list[Tensor | None] = [None, None, None]

    def add(self, value: Tensor | None, gate: Tensor | None, output: Tensor | None) -> None:
        for index, update in enumerate((value, gate, output)):
            if update is None:
                continue
            parameter = self.parameters[index]
            buffer = self.buffers[index]
            if buffer is None:
                dtype = torch.float32 if self.accumulate else parameter.dtype
                self.buffers[index] = update.to(dtype)
                continue
            if self.accumulate:
                buffer.add_(update)
            else:
                buffer.copy_(update)

    def finish(self) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        for index, (gradient, parameter, requested) in enumerate(
            zip(self.buffers, self.parameters, self.requested, strict=True)
        ):
            if gradient is None and requested:
                self.buffers[index] = torch.zeros_like(parameter)
            elif gradient is not None and gradient.dtype != parameter.dtype:
                self.buffers[index] = gradient.to(parameter.dtype)
        return self.buffers[0], self.buffers[1], self.buffers[2]
