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

from dataclasses import dataclass
from enum import Enum
from math import prod

import torch
import triton
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.attention._layout import compact_attention_view
from oops.core.launch import validate_positive_parameters
from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    is_compiling,
    is_external_fake,
    require_shape,
    tensors_share_device,
)

from ..mask import MASK_KEY, MASK_NONE, pair_mask_kind
from ..qkv import degenerate_shape, degenerate_strides

# tl.dot requires each matrix dimension to be at least 16.
MIN_BLOCK_CHANNEL = 16

SUPPORTED_DTYPES = STANDARD_FLOAT_DTYPES
BIAS_PARTIAL_WORKSPACE_BYTES = 16 << 20


def block_channel_size(head_size: int) -> int:
    return max(MIN_BLOCK_CHANNEL, triton.next_power_of_2(head_size))


def resolve_scale(head_size: int, scale: float | None) -> float:
    return float(head_size**-0.5 if scale is None else scale)


def empty_attention_gradient(
    operand: Tensor,
    block_channel: int,
    *,
    out: Tensor | None = None,
    memory_format: torch.memory_format = torch.preserve_format,
) -> Tensor:
    dtype = torch.float32 if operand.shape[-1] > block_channel else operand.dtype
    return (
        out
        if out is not None and out.dtype == dtype
        else torch.empty_like(operand, dtype=dtype, memory_format=memory_format)
    )


def zero_attention_gradient(operand: Tensor) -> Tensor:
    return torch.zeros((), device=operand.device, dtype=operand.dtype).expand(operand.shape)


def cast_attention_gradient(gradient: Tensor | None, dtype: torch.dtype) -> Tensor | None:
    return gradient.to(dtype) if gradient is not None and gradient.dtype != dtype else gradient


@dataclass(frozen=True, slots=True)
class AttentionLaunchContext:

    num_heads: int
    query_length: int
    key_length: int
    head_size: int
    mask_kind: int = 0
    element_size: int = 4

    def __post_init__(self) -> None:
        validate_positive_parameters(
            num_heads=self.num_heads,
            query_length=self.query_length,
            key_length=self.key_length,
            head_size=self.head_size,
            element_size=self.element_size,
        )

    @property
    def score_elements(self) -> int:
        return self.query_length * self.key_length

    @property
    def block_channel(self) -> int:
        return block_channel_size(self.head_size)

    @property
    def has_mask(self) -> bool:
        return self.mask_kind != 0


Strides4 = tuple[int, int, int, int]
Strides5 = tuple[int, int, int, int, int]


class AttentionTensorLayout(Enum):

    HEAD_TOKEN = "head_token"


def attention_tensor_strides(layout: AttentionTensorLayout, tensor: Tensor) -> Strides5:
    r"""Logical stride order: ``(batch, group, token, head, channel)``."""
    del layout
    batch, group, head, token, channel = degenerate_strides(tensor, 5)
    return batch, group, token, head, channel


def attention_lse_strides(tensor: Tensor | None) -> Strides4:
    r"""Logical stride order: ``(batch, group, head, token)``."""
    if tensor is None:
        return 0, 0, 0, 0
    batch, group, head, token = degenerate_strides(tensor, 4)
    return batch, group, head, token


def attention_bias_strides(tensor: Tensor | None) -> Strides5:
    r"""Logical stride order: ``(batch, group, head, query, key)``."""
    if tensor is None:
        return 0, 0, 0, 0, 0
    batch, group, head, query, key = degenerate_strides(tensor, 5)
    if tensor.dim() == 5 and statically_known_true(tensor.shape[0] == 1):
        batch = 0
    if statically_known_true(tensor.shape[-1] == 1):
        key = 0
    if statically_known_true(tensor.shape[-2] == 1):
        query = 0
    if statically_known_true(tensor.shape[-3] == 1):
        head = 0
    return batch, group, head, query, key


def attention_shared_bias_strides(tensor: Tensor) -> Strides4:
    batch, _group, head, query, key = attention_bias_strides(tensor)
    return batch, head, query, key


def attention_bias_modifies_probabilities(bias: Tensor | None) -> bool:
    # A single key-axis bias shifts every score in its row by the same amount.
    return bias is not None and not statically_known_true(bias.shape[-1] == 1)


@dataclass(frozen=True, slots=True)
class AttentionProblem:

    batch_size: int
    num_groups: int
    context: AttentionLaunchContext
    tensor_layout: AttentionTensorLayout
    lse_shape: tuple[int, ...]
    query_strides: Strides5
    key_strides: Strides5
    value_strides: Strides5
    mask_strides: Strides5
    bias_strides: Strides5
    shared_bias_strides: Strides4
    bias_groups: int
    mask_batch_layout: tuple[tuple[int, int], ...] = ()

    @property
    def num_heads(self) -> int:
        return self.context.num_heads

    @property
    def query_length(self) -> int:
        return self.context.query_length

    @property
    def key_length(self) -> int:
        return self.context.key_length

    @property
    def head_size(self) -> int:
        return self.context.head_size

    @property
    def mask_kind(self) -> int:
        return self.context.mask_kind

    @property
    def batch_group_head_count(self) -> int:
        return self.batch_size * self.num_groups * self.num_heads


def supports_head_major_qkv(query: Tensor, key: Tensor, value: Tensor) -> bool:
    if not (
        query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and tensors_share_device(query, key, value)
        and query.dim() in (3, 4, 5)
        and key.dim() == query.dim()
        and value.dim() == query.dim()
        and query.dtype in SUPPORTED_DTYPES
        and key.dtype == query.dtype
        and value.dtype == query.dtype
    ):
        return False
    relations = [
        *(left == right for left, right in zip(query.shape[:-2], key.shape[:-2], strict=True)),
        *(left == right for left, right in zip(key.shape[:-2], value.shape[:-2], strict=True)),
        key.shape[-1] == query.shape[-1],
        value.shape[-1] == query.shape[-1],
        value.shape[-2] == key.shape[-2],
    ]
    if is_compiling() or is_external_fake(query):
        for relation in relations:
            if relation is False:
                return False
            require_shape(relation, "attention Q/K/V shapes must match")
        return True
    return all(relations)


def supports_pair_mask(query: Tensor, key: Tensor, mask: Tensor | None) -> bool:
    if mask is None:
        return True
    kind = pair_mask_kind(query, mask)
    if not (mask.is_cuda and tensors_share_device(query, mask) and mask.dtype == torch.bool and kind != MASK_NONE):
        return False
    has_heads = mask.dim() >= query.dim()
    batch, samples, heads = degenerate_shape(query, 5)[:3]
    if mask.dim() > 5:
        shape = (prod(mask.shape[:-4]), *mask.shape[-4:])
    else:
        shape = degenerate_shape(mask, 5 if has_heads else 3 if kind == MASK_KEY else 4)
    batch_matches = shape[0] == batch
    if mask.dim() <= 5:
        batch_matches = (shape[0] == 1) | batch_matches
    relations = [batch_matches, (shape[1] == 1) | (shape[1] == samples), shape[-1] == key.shape[-2]]
    if kind != MASK_KEY:
        relations.append((shape[-2] == 1) | (shape[-2] == query.shape[-2]))
    if has_heads:
        relations.append((shape[-3] == 1) | (shape[-3] == heads))
    if is_compiling() or is_external_fake(query):
        for relation in relations:
            require_shape(relation, "attention mask axes must match Q/K or broadcast")
        return True
    return all(relations)


def pair_mask_batch_layout(mask: Tensor | None) -> tuple[tuple[int, int], ...]:
    if mask is None or mask.dim() <= 5:
        return ()
    return tuple(zip(mask.shape[:-4], mask.stride()[:-4], strict=True))


def pair_mask_strides(query: Tensor, mask_kind: int, mask: Tensor | None) -> Strides5:
    if mask_kind == MASK_NONE or mask is None:
        return (0, 0, 0, 0, 0)
    head_stride = 0
    if mask.dim() > 5:
        sample_stride, head_stride, query_stride, key_stride = mask.stride()[-4:]
        batch_stride = 0
        samples = mask.shape[-4]
        if statically_known_true(mask.shape[-3] == 1):
            head_stride = 0
    elif mask_kind == MASK_KEY:
        batch_stride, sample_stride, key_stride = degenerate_strides(mask, 3)
        samples = degenerate_shape(mask, 3)[1]
        query_stride = 0
    elif mask.dim() == query.dim():
        batch_stride, sample_stride, head_stride, query_stride, key_stride = degenerate_strides(mask, 5)
        samples = degenerate_shape(mask, 5)[1]
        if statically_known_true(mask.shape[-3] == 1):
            head_stride = 0
    else:
        batch_stride, sample_stride, query_stride, key_stride = degenerate_strides(mask, 4)
        samples = degenerate_shape(mask, 4)[1]
    if query.dim() == 5 and mask.dim() <= 5 and statically_known_true(mask.shape[0] == 1):
        batch_stride = 0
    return (
        batch_stride,
        0 if statically_known_true(samples == 1) else sample_stride,
        head_stride,
        0 if mask_kind == MASK_KEY or statically_known_true(mask.shape[-2] == 1) else query_stride,
        key_stride,
    )


def supports_attention_bias_dtype(query: Tensor, bias: Tensor) -> bool:
    return bias.dtype in (query.dtype, torch.float32)


def supports_pair_bias(query: Tensor, key: Tensor, pair_bias: Tensor | None) -> bool:
    if pair_bias is None:
        return True
    if pair_bias.dim() != query.dim():
        return False
    target = degenerate_shape(query, 5)[:-1] + (key.shape[-2],)
    shape = degenerate_shape(pair_bias, 5)
    if not (
        pair_bias.is_cuda and tensors_share_device(query, pair_bias) and supports_attention_bias_dtype(query, pair_bias)
    ):
        return False
    if is_compiling() or is_external_fake(query):
        for size, target_size in zip(shape, target):
            require_shape((size == 1) | (size == target_size), "attention bias axes must match Q/K or broadcast")
        return True
    return all(size in (1, target_size) for size, target_size in zip(shape, target))


def attention_score_result(
    operand: Tensor,
    *,
    contiguous: bool,
    zero: bool = False,
    dtype: torch.dtype | None = None,
) -> Tensor:
    if contiguous:
        allocate = torch.zeros if zero else torch.empty
        return allocate(operand.shape, device=operand.device, dtype=operand.dtype if dtype is None else dtype)
    if operand.is_neg():
        operand = torch._neg_view(operand)
    allocate_like = torch.zeros_like if zero else torch.empty_like
    return allocate_like(operand, dtype=dtype)


def resolve_attention_qkv(
    query: Tensor, key: Tensor, value: Tensor, scale: float | None, *, read_value: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    # A zero scale removes the contraction even when its unscaled sum would overflow.
    if scale == 0.0:
        zero = torch.zeros((), device=query.device, dtype=query.dtype)
        return (
            zero.expand(query.shape),
            zero.expand(key.shape),
            resolve_attention_operand(value) if read_value else value,
        )
    resolved_query = resolve_attention_operand(query)
    resolved_key = resolved_query if key is query else resolve_attention_operand(key)
    if read_value:
        value = resolved_query if value is query else resolved_key if value is key else resolve_attention_operand(value)
    return resolved_query, resolved_key, value


def resolve_attention_operand(tensor: Tensor) -> Tensor:
    if not (tensor.is_conj() or tensor.is_neg()):
        return tensor
    view = compact_attention_view(tensor)
    resolved = view.resolve_conj().resolve_neg()
    return resolved if view is tensor else resolved.expand(tensor.shape)
