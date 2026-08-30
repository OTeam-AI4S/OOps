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

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import is_compiling, unsupported

from .dense import _categorical_msa_projection_dense
from .layout import _validate_nested_categorical_msa_projection_metadata


def _categorical_msa_projection_nested(
    tokens: NestedTensor,
    continuous: NestedTensor,
    weight: Tensor,
) -> NestedTensor:
    if continuous.dim() != tokens.dim() + 1:
        raise ValueError("categorical_msa_projection nested continuous requires one trailing feature axis")
    token_order = tokens.packed_dim_order
    ragged = tokens.ragged_dims
    if token_order[: len(ragged)] != ragged:
        raise unsupported(
            "categorical_msa_projection",
            "requires explicit ragged token axes packed before static axes",
            ragged_dims=ragged,
            packed_dim_order=tokens.packed_dim_order,
        )
    continuous_order = continuous.packed_dim_order
    continuous_ragged = continuous.ragged_dims
    if continuous_order[: len(continuous_ragged)] != continuous_ragged:
        raise unsupported(
            "categorical_msa_projection",
            "requires explicit ragged continuous axes packed before static axes",
            ragged_dims=continuous_ragged,
            packed_dim_order=continuous_order,
        )

    token_values = tokens.values()
    continuous_values = continuous.values()
    feature_axis = tokens.dim() - 1
    output_order = (*token_order, feature_axis)
    layouts_match = continuous_ragged == ragged and continuous_order == output_order
    token_sizes = tokens.element_sizes(dtype=torch.int64)
    continuous_sizes = continuous.element_sizes(dtype=torch.int64)
    token_levels = [tokens.ragged_level_offsets(level, dtype=torch.int64) for level in range(len(ragged))]
    continuous_levels = [
        continuous.ragged_level_offsets(level, dtype=torch.int64) for level in range(len(continuous_ragged))
    ]
    token_packed = tokens.packed_offsets(dtype=torch.int64)
    validation = _validate_nested_categorical_msa_projection_metadata(
        token_sizes,
        token_levels,
        token_packed,
        list(token_values.shape),
        list(token_order),
        continuous_sizes,
        continuous_levels,
        continuous.packed_offsets(dtype=torch.int64),
        list(continuous_values.shape),
        list(continuous_order),
    )
    if is_compiling():
        torch._check_tensor_all(
            validation,
            lambda: "categorical_msa_projection nested metadata validation must execute",
        )

    output_values = _categorical_msa_projection_dense(
        token_values, continuous_values, weight, alignment=None if layouts_match else (tokens, continuous)
    )
    channels = output_values.shape[-1]
    output_sizes = torch.cat((token_sizes, token_sizes.new_full((token_sizes.shape[0], 1), channels)), dim=1)
    return NestedTensor.from_packed(
        output_values,
        token_packed,
        output_sizes,
        permutation=output_order,
        ragged_dims=ragged,
        batch_first=tokens.batch_first or tokens.dim() == 1,
        padding_value=continuous.padding_value,
        mask_value=continuous.mask_value,
        outer_size=(*tokens.shape, channels),
        ragged_offsets=tuple(token_levels),
        validate=False,
        materialize_python_metadata=False,
        mark_dynamic=not is_compiling(),
    )
