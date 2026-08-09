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

import torch
from torch import Tensor

from oops.runtime import (
    MetadataCache,
    is_compiling,
    needs_grad,
    plain_tensor_call,
    resolve_neg_for_layout,
    tensor_metadata_key,
    triton_dot_precision,
)

from .contraction import (
    _EagerMSAContraction,
    _execute_contraction_forward,
    _msa_contraction_forward,
)
from .epilogue import _native_matmul_state, _require_native_matmul_state
from .layout import _dense_output_live
from .plan import ContractionPlan, OuterProductMeanProblem, _make_contraction_plan
from .projection import (
    _EagerMSADualProjection,
    _msa_dual_projection_forward,
)
from .triton import (
    prepare_msa_dual_projection,
    triton_dense_pair_count,
    triton_msa_dual_projection,
)
from .triton.schedule import DualProjectionPlan


@dataclass(frozen=True, slots=True)
class _PreparedOuterProductMean:

    dual_projection: DualProjectionPlan
    contraction: ContractionPlan
    dual_precision: str
    outer_precision: str
    projection_precision: str
    native_matmul_state: int


_OUTER_PRODUCT_MEAN_EAGER_PREPARED: MetadataCache[object, _PreparedOuterProductMean] = MetadataCache()


def _prepare_outer_product_mean(
    msa: Tensor,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    outer_dtype: torch.dtype | None,
    dual_precision: str,
    outer_precision: str,
    projection_precision: str,
    native_matmul_state: int,
) -> _PreparedOuterProductMean | None:
    if msa.shape[0] == 0 or msa.shape[1] == 0 or msa.shape[2] == 0 or left_weight.shape[0] == 0:
        return None

    tensors = (
        msa,
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        output_weight,
        left_bias,
        right_bias,
        output_bias,
    )
    key = (
        tuple(None if tensor is None else tensor_metadata_key(tensor) for tensor in tensors),
        outer_dtype,
        dual_precision,
        outer_precision,
        projection_precision,
        native_matmul_state,
    )
    cached = _OUTER_PRODUCT_MEAN_EAGER_PREPARED.get(key)
    if cached is not None:
        return cached

    dual_plan = prepare_msa_dual_projection(
        msa,
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        left_bias,
        right_bias,
    )
    if dual_plan is None:
        return None
    contraction_dtype = left_weight.dtype if outer_dtype is None else outer_dtype
    problem = OuterProductMeanProblem(
        batch=msa.shape[0],
        msa_depth=msa.shape[1],
        tokens=msa.shape[2],
        hidden_left=left_weight.shape[0],
        hidden_right=right_weight.shape[0],
        output_channels=output_weight.shape[0],
        outer_dtype=contraction_dtype,
        projection_dtype=output_weight.dtype,
    )
    contraction_plan = _make_contraction_plan(
        problem,
        device=msa.device,
        outer_precision=outer_precision,
        projection_precision=projection_precision,
    )
    prepared = _PreparedOuterProductMean(
        dual_projection=dual_plan,
        contraction=contraction_plan,
        dual_precision=dual_precision,
        outer_precision=outer_precision,
        projection_precision=projection_precision,
        native_matmul_state=native_matmul_state,
    )
    return _OUTER_PRODUCT_MEAN_EAGER_PREPARED.store(key, prepared)


_DENSE_PAIR_COUNT_SCHEMA = "(Tensor mask, str precision) -> Tensor"


@torch.library.custom_op(
    "oops::_outer_product_mean_dense_pair_count",
    mutates_args=(),
    device_types="cuda",
    schema=_DENSE_PAIR_COUNT_SCHEMA,
)
def _dense_pair_count_op(mask: Tensor, precision: str) -> Tensor:
    with torch.autocast("cuda", enabled=False):
        return triton_dense_pair_count(mask, precision)


@torch.library.register_fake(_dense_pair_count_op)
def _dense_pair_count_op_fake(mask: Tensor, precision: str) -> Tensor:
    del precision
    batch, _depth, tokens = mask.shape
    return torch.empty((batch, tokens, tokens, 1), device=mask.device, dtype=torch.float32)


_DENSE_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_DENSE_NEGATIVE_DISPATCH.impl("_outer_product_mean_dense_pair_count", torch.library.fallthrough_kernel)


def _dispatch_outer_product_mean(
    msa: Tensor,
    msa_mask: Tensor | None,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None,
    right_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    msa_norm_eps: float,
    denominator_eps: float,
    divide_before_projection: bool,
    clamp_denominator: bool,
    outer_dtype: torch.dtype | None,
    output_shape: list[int] | None = None,
) -> Tensor:
    live = None if output_shape is None else _dense_output_live(output_shape)
    projection_dtype = left_weight.dtype
    contraction_dtype = projection_dtype if outer_dtype is None else outer_dtype
    native_matmul_state = _native_matmul_state(torch.float32, projection_dtype, contraction_dtype, output_weight.dtype)
    dual_projection_precision = triton_dot_precision(projection_dtype, None, native_matmul_state)
    outer_precision = triton_dot_precision(contraction_dtype, None, native_matmul_state)
    projection_precision = triton_dot_precision(output_weight.dtype, None, native_matmul_state)
    count_precision = triton_dot_precision(torch.float32, None, native_matmul_state)
    requires_grad = needs_grad(
        msa,
        msa_mask,
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        output_weight,
        left_bias,
        right_bias,
        output_bias,
    )
    values = (
        msa,
        msa_mask,
        msa_norm_weight,
        msa_norm_bias,
        left_weight,
        right_weight,
        output_weight,
        left_bias,
        right_bias,
        output_bias,
    )
    eager = plain_tensor_call(*values)
    prepared = (
        _prepare_outer_product_mean(
            msa,
            msa_norm_weight,
            msa_norm_bias,
            left_weight,
            right_weight,
            output_weight,
            left_bias,
            right_bias,
            output_bias,
            outer_dtype=outer_dtype,
            dual_precision=dual_projection_precision,
            outer_precision=outer_precision,
            projection_precision=projection_precision,
            native_matmul_state=native_matmul_state,
        )
        if eager
        else None
    )
    if prepared is None or requires_grad:
        dual_arguments = (
            msa,
            msa_norm_weight,
            msa_norm_bias,
            left_weight,
            right_weight,
            left_bias,
            right_bias,
            float(msa_norm_eps),
            dual_projection_precision,
            native_matmul_state,
        )
        left, right = (
            _EagerMSADualProjection.apply(*dual_arguments, prepared.dual_projection)
            if prepared is not None
            else _msa_dual_projection_forward(*dual_arguments, False, live)
        )
    else:
        left, right = triton_msa_dual_projection(
            msa,
            msa_norm_weight,
            msa_norm_bias,
            left_weight,
            right_weight,
            left_bias,
            right_bias,
            float(msa_norm_eps),
            prepared.dual_precision,
            plan=prepared.dual_projection,
        )
    if prepared is not None:
        _require_native_matmul_state(prepared.native_matmul_state)
    count_mask = None
    if msa_mask is None:
        batch, depth, tokens, _ = msa.shape
        count = torch.full((), depth, device=msa.device, dtype=torch.float32)
        # Keep the scalar storage independent of any possibly empty batch view.
        if live is None:
            count = count.expand(batch, tokens, tokens, 1)
    else:
        mask_value = resolve_neg_for_layout(msa_mask) if is_compiling() else msa_mask
        projection_mask = mask_value.to(dtype=projection_dtype)
        left = left * projection_mask[..., None]
        right = right * projection_mask[..., None]
        if live is not None:
            mask_rows = msa_mask.shape[0] * live
            msa_mask = msa_mask.narrow(0, 0, mask_rows)
            mask_value = mask_value.narrow(0, 0, mask_rows)
        mask_value = mask_value.float()
        # Retain the original version counter when no count-mask cast is needed.
        count_mask = msa_mask if msa_mask.dtype == torch.float32 else mask_value
        with torch.autocast("cuda", enabled=False):
            detached_mask = mask_value.detach()
            count = (
                triton_dense_pair_count(detached_mask, count_precision)
                if eager
                else _dense_pair_count_op(detached_mask, count_precision)
            )
    if outer_dtype is not None:
        left = left.to(outer_dtype)
        right = right.to(outer_dtype)
    if prepared is None or requires_grad:
        contraction_arguments = (
            left,
            right,
            count,
            count_mask,
            output_weight,
            output_bias,
            outer_precision,
            projection_precision,
            native_matmul_state,
            divide_before_projection,
            float(denominator_eps),
            clamp_denominator,
        )
        return (
            _EagerMSAContraction.apply(*contraction_arguments, prepared.contraction)
            if prepared is not None
            else _msa_contraction_forward(*contraction_arguments, output_shape)
        )
    return _execute_contraction_forward(
        left,
        right,
        count,
        output_weight,
        output_bias,
        prepared.contraction,
        native_matmul_state,
        divide_before_projection,
        float(denominator_eps),
        clamp_denominator,
    )
