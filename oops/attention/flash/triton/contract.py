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

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol, TypeAlias

import torch
from torch import Tensor
from triton.runtime.errors import OutOfResources

from oops.core import TargetDescriptor
from oops.runtime import cuda_device_context, unsupported

from .problem import AttentionProblem
from .schedule import AttentionLaunchPlan, AttentionScheduleCatalog


@contextmanager
def attention_launch_context(operator: str, device: torch.device, phase: str) -> Iterator[None]:
    with cuda_device_context(device):
        try:
            yield
        except OutOfResources as error:
            raise unsupported(operator, str(error), phase=phase) from error


class ProblemBinder(Protocol):
    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None,
        bias: Tensor | None,
        /,
        *,
        bind_launch_strides: bool,
    ) -> AttentionProblem: ...


TensorMetadata: TypeAlias = tuple[
    torch.device,
    torch.dtype,
    torch.layout,
    tuple[int, ...],
    tuple[int, ...],
]


AttentionAdmissionKey: TypeAlias = tuple[
    tuple[TensorMetadata | None, ...],
    bool,
    torch.dtype | None,
    str,
]


@dataclass(frozen=True, slots=True)
class SharedBiasLaunch:
    grid: tuple[int, int, int]
    block_query: int
    block_key: int
    num_stages: int


@dataclass(frozen=True, slots=True)
class AttentionBiasBackward:
    write_with_query: bool = True
    transpose_shared: bool = True
    stage_shared: Callable[[AttentionProblem, torch.dtype, TargetDescriptor, int], SharedBiasLaunch | None] | None = (
        None
    )


DEFAULT_BIAS_BACKWARD = AttentionBiasBackward()


@dataclass(frozen=True, slots=True)
class FlashAttentionBackend:

    operator: str
    bind_problem: ProblemBinder
    schedules: AttentionScheduleCatalog
    float32_dot: str | None = None
    contiguous_fake_bias_gradient: bool = False
    bias_backward: Callable[[TargetDescriptor, Tensor, Tensor | None], AttentionBiasBackward] | None = None


@dataclass(frozen=True, slots=True)
class PreparedAttention:

    problem: AttentionProblem
    forward_plan: AttentionLaunchPlan
    precision: str


def attention_admission_key(
    tensors: tuple[Tensor | None, ...],
    *,
    precision: str,
) -> AttentionAdmissionKey:
    metadata = tuple(
        (
            None
            if tensor is None
            else (
                tensor.device,
                tensor.dtype,
                tensor.layout,
                tensor.shape,
                tensor.stride(),
            )
        )
        for tensor in tensors
    )
    autocast_enabled = torch.is_autocast_enabled("cuda")
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
    return metadata, autocast_enabled, autocast_dtype, precision
