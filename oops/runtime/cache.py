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

r"""Tensor metadata keys and bounded runtime plan caches."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Generic, TypeVar

import torch
from torch import Tensor

K = TypeVar("K")
V = TypeVar("V")


@dataclass(frozen=True, slots=True)
class TensorMetadataKey:
    r"""Tensor facts that determine a shape/stride/dtype/device-only execution plan."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    contiguous: bool


class MetadataCache(Generic[K, V]):
    r"""Thread-safe bounded LRU cache keyed by immutable tensor metadata."""

    __slots__ = ("_entries", "_lock", "_maxsize")

    def __init__(self, maxsize: int = 128) -> None:
        self._maxsize = maxsize
        self._lock = RLock()
        self._entries: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def store(self, key: K, value: V) -> V:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            if len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
            return value


def tensor_metadata_key(tensor: Tensor) -> TensorMetadataKey:
    r"""Return metadata safe for caches whose result never depends on tensor identity or data."""
    return TensorMetadataKey(
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        dtype=tensor.dtype,
        device=tensor.device,
        contiguous=tensor.is_contiguous(),
    )
