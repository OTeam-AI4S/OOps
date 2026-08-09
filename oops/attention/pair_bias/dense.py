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

from dataclasses import replace
from functools import partial

import torch
from torch import Tensor

from oops.attention.flash import DenseAttentionSpec, check_head_major_qkv, run_dense_attention
from oops.runtime import empty_with_dependencies, is_compiling, is_external_fake, require_strided, unsupported

from . import triton as _triton
from .prefix_layout import _prepare_prefixed_dense_attention
from .triton.ops import _prepare_eager_pair_bias_attention, _supports_pair_bias_contract


def _run_prepared_dense_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    *,
    scale: float | None,
    skip_values: bool = False,
) -> Tensor:
    if skip_values:
        _validate_prepared_dense_pair_bias_attention((query, key, value, mask, pair_bias), scale)
        return _zero_attention_values(query, query, key, value, pair_bias)
    return run_dense_attention(_PAIR_BIAS_ATTENTION, query, key, value, mask, pair_bias, scale=scale)


def _pair_bias_attention_dense(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    *,
    skip_values: bool = False,
) -> Tensor:
    require_strided("pair_bias_attention", query, key, value, mask, pair_bias)
    if query.dim() > _PAIR_BIAS_ATTENTION.maximum_rank:
        return _pair_bias_attention_prefixed(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
    if mask is not None and mask.dim() > query.dim():
        raise unsupported("pair_bias_attention", "mask rank must not exceed query rank")
    return _run_prepared_dense_pair_bias_attention(
        query, key, value, mask, pair_bias, scale=scale, skip_values=skip_values
    )


def _pair_bias_attention_prefixed(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    *,
    skip_values: bool = False,
) -> Tensor:
    check_head_major_qkv(query, key, value)
    operands = _prepare_prefixed_dense_attention(query, key, value, mask, pair_bias, prepare_values=not skip_values)
    if skip_values:
        _validate_prepared_dense_pair_bias_attention(operands, scale)
        return _zero_attention_values(query, query, key, value, pair_bias)
    return _run_prepared_dense_pair_bias_attention(*operands, scale=scale).reshape(query.shape)


def _validate_prepared_dense_pair_bias_attention(
    operands: tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None], scale: float | None
) -> None:
    validation = run_dense_attention(_PAIR_BIAS_ATTENTION_WITHOUT_VALUES, *operands, scale=scale)
    if is_compiling():
        torch._assert_async(validation, "pair_bias_attention dense validation failed")


def _zero_attention_values(reference: Tensor, *operands: Tensor | None) -> Tensor:
    zero = torch.zeros((), device=reference.device, dtype=reference.dtype)
    if torch.is_grad_enabled():
        zero = empty_with_dependencies(zero, *operands).square().to(reference.dtype)
    return zero.expand(reference.shape)


def _run_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    *,
    skip_values: bool = False,
) -> Tensor:
    prepared = None
    compiling = is_compiling()
    query_type = type(query)
    external_fake = (
        not compiling and query_type is not Tensor and query_type is not torch.nn.Parameter and is_external_fake(query)
    )
    if compiling or external_fake:
        supported = _triton.supports_pair_bias_attention(query, key, value, mask, pair_bias)
    elif query.numel() == 0 or key.numel() == 0:
        supported = _supports_pair_bias_contract(query, key, value, mask, pair_bias)
    else:
        prepared = _prepare_eager_pair_bias_attention(query, key, value, mask, pair_bias)
        supported = prepared is not None
    if not supported:
        raise unsupported(
            "pair_bias_attention",
            "requires CUDA float16/bfloat16/float32 query/key/value sharing one dtype with "
            "a launchable head size, a pair bias in that dtype or float32 at the query's own rank "
            "shaped (batch|1, sample|1, num_heads|1, query_length|1, key_len|1), and a bool keep "
            "mask shaped (batch, sample|1, key_len) or (batch, sample|1, query_length|1, key_len), "
            "optionally with a head axis of size H or 1 before query_length, "
            "each dropping its batch axis where the query drops its own, with every active "
            "resolved attention launch fitting CUDA grid limits",
            device=query.device,
            query_dtype=query.dtype,
            key_dtype=key.dtype,
            value_dtype=value.dtype,
            query_shape=tuple(query.shape),
            key_shape=tuple(key.shape),
            pair_bias_dtype=None if pair_bias is None else pair_bias.dtype,
            pair_bias_shape=None if pair_bias is None else tuple(pair_bias.shape),
            pair_bias_stride=None if pair_bias is None else tuple(pair_bias.stride()),
            mask_dtype=None if mask is None else mask.dtype,
            mask_shape=None if mask is None else tuple(mask.shape),
        )
    return _triton.triton_pair_bias_attention(
        query,
        key,
        value,
        mask,
        pair_bias,
        scale=scale,
        prepared=prepared,
        validate_only=skip_values,
    )


_PAIR_BIAS_ATTENTION = DenseAttentionSpec(
    name="pair_bias_attention",
    batchless_rank=3,
    maximum_rank=5,
    check_qkv=check_head_major_qkv,
    run=_run_pair_bias_attention,
)
_PAIR_BIAS_ATTENTION_WITHOUT_VALUES = replace(
    _PAIR_BIAS_ATTENTION, run=partial(_run_pair_bias_attention, skip_values=True)
)
