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

from danling.tensors import NestedTensor

from .dense import _pair_bias_attention_dense
from .nested import (
    _pair_bias_attention_nested,
    _pair_bias_attention_nested_prefix,
    _pair_bias_attention_rectangular,
    _PrimalValidator,
)


def _execute_pair_bias_attention(
    query,
    key,
    value,
    mask,
    pair_bias,
    scale,
    *,
    validate_primals: _PrimalValidator | None = None,
    skip_values: bool = False,
):
    if isinstance(query, NestedTensor):
        if not isinstance(key, NestedTensor) or not isinstance(value, NestedTensor):
            raise ValueError("pair_bias_attention query, key, and value must all use NestedTensor")
        if mask is not None and not isinstance(mask, NestedTensor):
            raise ValueError("pair_bias_attention nested query/key/value require a NestedTensor mask")
        if pair_bias is not None and not isinstance(pair_bias, NestedTensor):
            raise ValueError("pair_bias_attention nested query/key/value require a NestedTensor pair_bias")
        rectangular = (
            query.ragged_dims == ()
            and key.ragged_dims == ()
            and value.ragged_dims == ()
            and (mask is None or mask.ragged_dims == ())
            and (pair_bias is None or pair_bias.ragged_dims == ())
        )
        if rectangular:
            return _pair_bias_attention_rectangular(
                query, key, value, mask, pair_bias, scale, validate_primals=validate_primals, skip_values=skip_values
            )
        if query.ndim > 5:
            return _pair_bias_attention_nested_prefix(
                query, key, value, mask, pair_bias, scale, validate_primals=validate_primals, skip_values=skip_values
            )
        return _pair_bias_attention_nested(
            query, key, value, mask, pair_bias, scale, validate_primals=validate_primals, skip_values=skip_values
        )
    if isinstance(key, NestedTensor) or isinstance(value, NestedTensor):
        raise ValueError("pair_bias_attention query, key, and value must all use NestedTensor")
    if isinstance(mask, NestedTensor) or isinstance(pair_bias, NestedTensor):
        raise ValueError("pair_bias_attention dense query/key/value cannot use NestedTensor mask or pair_bias")
    if validate_primals is not None:
        validate_primals(query, key, value, pair_bias)
    return _pair_bias_attention_dense(query, key, value, mask, pair_bias, scale, skip_values=skip_values)
