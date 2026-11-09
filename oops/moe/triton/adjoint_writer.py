# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Overlap expert gradient writeback with the final input projection."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
from torch import Tensor


class ExpertGradientWriter:
    def __init__(self, device: torch.device, overlap: bool) -> None:
        self.owner = torch.cuda.current_stream(device)
        self.stream = _output_stream(self.owner) if overlap else self.owner
        self._ready = False

    def route(self, shape: torch.Size) -> Tensor:
        if self.stream == self.owner:
            return torch.empty(shape, device=self.owner.device, dtype=torch.float32)
        self.stream.wait_stream(self.owner)
        with torch.cuda.stream(self.stream):
            result = torch.empty(shape, device=self.owner.device, dtype=torch.float32)
        self.owner.wait_stream(self.stream)
        result.record_stream(self.owner)
        return result

    def ready(self) -> None:
        # Capture the dependency before the last dX. The host can release dX
        # scratch before enqueueing casts without serializing their execution.
        if self.stream != self.owner:
            self.stream.wait_stream(self.owner)
            self._ready = True

    def write(self, convert: Callable[[], tuple[Tensor | None, ...]]) -> tuple[Tensor | None, ...]:
        if self.stream == self.owner:
            return convert()
        if not self._ready:
            self.ready()
        try:
            with torch.cuda.stream(self.stream):
                outputs = convert()
                for value in outputs:
                    if value is not None:
                        value.record_stream(self.owner)
                return outputs
        finally:
            self.owner.wait_stream(self.stream)


@lru_cache
def _output_stream(owner: torch.cuda.Stream) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=owner.device)
