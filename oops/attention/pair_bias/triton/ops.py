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

import torch
from torch import Tensor
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from oops.runtime import (
    cuda_device_context,
    functorch_transforms_active,
    is_compiling,
    is_external_fake,
    matmul_precision,
)
from oops.runtime import needs_grad as tensors_need_grad

from ...flash.triton import (
    AttentionAdmissionKey,
    PreparedAttention,
    attention_admission_key,
    attention_bias_modifies_probabilities,
    dispatch_attention,
    fake_attention_backward,
    fake_attention_forward,
    make_attention_backward,
    prepare_attention,
    prepare_attention_mask,
    run_attention_backward,
    run_attention_forward,
    setup_attention_context,
    setup_attention_outputs,
    supports_head_major_qkv,
    supports_pair_bias,
    supports_pair_mask,
)
from ...flash.triton.problem import attention_score_result
from .generic import (
    _PAIR_BIAS_BACKEND,
    _PAIR_BIAS_FLOAT32_DOT,
    _SEGMENTED_PAIR_BIAS_FLOAT32_DOT,
    _pair_bias_attention_forward_launchable,
    _run_segmented_pair_bias_attention_backward,
    _run_segmented_pair_bias_attention_forward,
)

_PAIR_BIAS_EAGER_ADMISSION: tuple[AttentionAdmissionKey, PreparedAttention] | None = None


_PAIR_BIAS_EAGER_ADMISSIONS: dict[AttentionAdmissionKey, PreparedAttention] = {}


def _supports_pair_bias_contract(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
) -> bool:
    return (
        supports_head_major_qkv(query, key, value)
        and supports_pair_mask(query, key, mask)
        and supports_pair_bias(query, key, pair_bias)
    )


def supports_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
) -> bool:

    return _supports_pair_bias_contract(
        query,
        key,
        value,
        mask,
        pair_bias,
    ) and _pair_bias_attention_forward_launchable(query, key, value, mask, pair_bias)


def prepare_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
) -> PreparedAttention | None:

    if is_compiling():
        raise RuntimeError("pair-bias eager admission must not run while compiling")
    return _prepare_eager_pair_bias_attention(query, key, value, mask, pair_bias)


def _prepare_eager_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
) -> PreparedAttention | None:

    global _PAIR_BIAS_EAGER_ADMISSION

    precision = matmul_precision(query.dtype, _PAIR_BIAS_FLOAT32_DOT)
    key_metadata = attention_admission_key(
        (query, key, value, mask, pair_bias),
        precision=precision,
    )
    cached = _PAIR_BIAS_EAGER_ADMISSION
    if cached is not None and cached[0] == key_metadata:
        return cached[1]
    prepared = _PAIR_BIAS_EAGER_ADMISSIONS.get(key_metadata)
    if prepared is not None:
        _PAIR_BIAS_EAGER_ADMISSION = key_metadata, prepared
        return prepared
    if not _supports_pair_bias_contract(query, key, value, mask, pair_bias):
        return None
    prepared = prepare_attention(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        pair_bias,
        precision=precision,
    )
    if prepared is not None:
        if len(_PAIR_BIAS_EAGER_ADMISSIONS) >= 32:
            _PAIR_BIAS_EAGER_ADMISSIONS.clear()
        _PAIR_BIAS_EAGER_ADMISSIONS[key_metadata] = prepared
        _PAIR_BIAS_EAGER_ADMISSION = key_metadata, prepared
    return prepared


def triton_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    pair_bias: Tensor | None = None,
    *,
    scale: float | None = None,
    prepared: PreparedAttention | None = None,
) -> Tensor:

    operands = tuple(tensor for tensor in (query, key, value, mask, pair_bias) if tensor is not None)
    if (
        not is_compiling()
        and tensors_need_grad(query, key, value, pair_bias)
        and all(type(tensor) in (Tensor, torch.nn.Parameter) for tensor in operands)
        and not is_in_torch_dispatch_mode()
        and not torch.overrides.has_torch_function(operands)
        and not functorch_transforms_active()
    ):
        if mask is not None:
            previous_strides = mask.stride()
            mask = prepare_attention_mask(mask)
            if prepared is not None and mask.stride() != previous_strides:
                prepared = replace(
                    prepared,
                    problem=_PAIR_BIAS_BACKEND.bind_problem(
                        query, key, value, mask, pair_bias, bind_launch_strides=True
                    ),
                )
        precision = (
            prepared.precision if prepared is not None else matmul_precision(query.dtype, _PAIR_BIAS_FLOAT32_DOT)
        )
        return _EagerPairBiasAttention.apply(query, key, value, mask, pair_bias, scale, precision, prepared)
    return dispatch_attention(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        pair_bias,
        scale,
        _pair_bias_attention_inference,
        _pair_bias_attention_forward,
        prepared=prepared,
    )


class _EagerPairBiasAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, pair_bias, scale, precision, prepared):
        needs_delta = (
            ctx.needs_input_grad[0]
            or ctx.needs_input_grad[1]
            or (ctx.needs_input_grad[4] and attention_bias_modifies_probabilities(pair_bias))
        )
        with cuda_device_context(query.device):
            output, lse, raw = run_attention_forward(
                _PAIR_BIAS_BACKEND,
                query,
                key,
                value,
                mask,
                pair_bias,
                scale=scale,
                precision=precision,
                keep_float32_output=needs_delta,
                publish_output=True,
                prepared=prepared,
            )
        ctx.scale = scale
        ctx.precision = precision
        ctx.prepared = prepared
        ctx.set_materialize_grads(False)
        saved_output = output if raw is None else raw
        ctx.save_for_backward(
            query, key, value if needs_delta else None, mask, pair_bias, saved_output if needs_delta else None, lse
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, mask, pair_bias, output, lse = ctx.saved_tensors
        if value is None:
            value, output = key, query
        need_query, need_key, need_value = ctx.needs_input_grad[:3]
        need_bias = ctx.needs_input_grad[4]
        if torch.is_grad_enabled():
            grad_query, grad_key, grad_value, grad_bias = _pair_bias_attention_backward(
                grad_output,
                query,
                key,
                value,
                mask,
                pair_bias,
                output,
                lse,
                ctx.scale,
                ctx.precision,
                need_query,
                need_key,
                need_value,
                need_bias,
            )
        else:
            with cuda_device_context(query.device):
                grad_query, grad_key, grad_value, grad_bias = run_attention_backward(
                    _PAIR_BIAS_BACKEND,
                    grad_output,
                    query,
                    key,
                    value,
                    mask,
                    pair_bias,
                    output,
                    lse,
                    scale=ctx.scale,
                    precision=ctx.precision,
                    need_grad_query=need_query,
                    need_grad_key=need_key,
                    need_grad_value=need_value,
                    need_grad_bias=need_bias,
                    prepared=ctx.prepared,
                )
        return grad_query, grad_key, grad_value, None, grad_bias, None, None, None


@torch.library.custom_op(
    "oops::_pair_bias_attention_dense_training_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? pair_bias,"
        " float? scale, str precision, bool save_output) -> (Tensor, Tensor, Tensor?)"
    ),
)
def _pair_bias_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    precision: str,
    save_output: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    output, lse, raw = run_attention_forward(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        pair_bias,
        scale=scale,
        precision=precision,
        keep_float32_output=save_output,
        publish_output=True,
        contiguous_zero_scale=True,
    )
    assert lse is not None
    return output, lse, raw


@torch.library.custom_op("oops::_pair_bias_attention_dense_inference", mutates_args=(), device_types="cuda")
def _pair_bias_attention_inference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    precision: str,
) -> Tensor:
    output, _, _ = run_attention_forward(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        mask,
        pair_bias,
        scale=scale,
        precision=precision,
        contiguous_zero_scale=True,
        write_lse=False,
    )
    return output


_PAIR_BIAS_BACKWARD_SCHEMA = (
    "(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? pair_bias,"
    " Tensor output, Tensor lse, float? scale, str precision, bool need_grad_query,"
    " bool need_grad_key, bool need_grad_value, bool need_grad_bias)"
    " -> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_pair_bias_attention_dense_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_PAIR_BIAS_BACKWARD_SCHEMA,
)
def _pair_bias_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return run_attention_backward(
        _PAIR_BIAS_BACKEND,
        grad_output,
        query,
        key,
        value,
        mask,
        pair_bias,
        output,
        lse,
        scale=scale,
        precision=precision,
        contiguous_zero_scale=True,
        need_grad_query=need_grad_query,
        need_grad_key=need_grad_key,
        need_grad_value=need_grad_value,
        need_grad_bias=need_grad_bias,
    )


@torch.library.register_fake(_pair_bias_attention_forward)
def _pair_bias_attention_forward_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    precision: str,
    save_output: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    return fake_attention_forward(query, scale, save_output=save_output)


@torch.library.register_fake(_pair_bias_attention_inference)
def _pair_bias_attention_inference_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    scale: float | None,
    precision: str,
) -> Tensor:
    return attention_score_result(query, contiguous=scale == 0.0)


@torch.library.register_fake(_pair_bias_attention_backward)
def _pair_bias_attention_backward_fake(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return fake_attention_backward(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        pair_bias,
        scale,
        need_grad_query,
        need_grad_key,
        need_grad_value,
        need_grad_bias,
    )


torch.library.register_autograd(
    _pair_bias_attention_forward,
    make_attention_backward(_pair_bias_attention_backward),
    setup_context=setup_attention_context,
)


@torch.library.custom_op(
    "oops::_pair_bias_attention_segmented_training_forward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? pair_bias,"
        " Tensor query_sample_offsets, Tensor key_sample_offsets, Tensor mask_sample_offsets,"
        " Tensor bias_sample_offsets, SymInt mask_kind, SymInt mask_groups, SymInt bias_groups, SymInt bias_heads,"
        " float? scale, str precision, bool contiguous_zero_scale)"
        " -> (Tensor, Tensor, Tensor?)"
    ),
)
def _segmented_pair_bias_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    contiguous_zero_scale: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    output, lse, raw = _run_segmented_pair_bias_attention_forward(
        query,
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind=mask_kind,
        mask_groups=mask_groups,
        bias_groups=bias_groups,
        bias_heads=bias_heads,
        scale=scale,
        precision=precision,
        contiguous_zero_scale=contiguous_zero_scale,
    )
    assert lse is not None
    return output, lse, raw


@torch.library.custom_op("oops::_pair_bias_attention_segmented_inference_cuda", mutates_args=(), device_types="cuda")
def _segmented_pair_bias_attention_inference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
) -> Tensor:
    return _run_segmented_pair_bias_attention_forward(
        query,
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind=mask_kind,
        mask_groups=mask_groups,
        bias_groups=bias_groups,
        bias_heads=bias_heads,
        scale=scale,
        precision=precision,
        contiguous_zero_scale=True,
        write_lse=False,
    )[0]


@torch.library.register_fake(_segmented_pair_bias_attention_forward)
def _segmented_pair_bias_attention_forward_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    contiguous_zero_scale: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    del (
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind,
        mask_groups,
        bias_groups,
        bias_heads,
        precision,
    )
    return fake_attention_forward(query, scale, contiguous_zero_scale=contiguous_zero_scale)


@torch.library.register_fake(_segmented_pair_bias_attention_inference)
def _segmented_pair_bias_attention_inference_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
) -> Tensor:
    del (
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind,
        mask_groups,
        bias_groups,
        bias_heads,
        precision,
    )
    return attention_score_result(query, contiguous=scale == 0.0)


_SEGMENTED_PAIR_BIAS_BACKWARD_SCHEMA = (
    "(Tensor grad_output, Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor? pair_bias, "
    "Tensor output, Tensor lse, Tensor query_sample_offsets, Tensor key_sample_offsets, "
    "Tensor mask_sample_offsets, Tensor bias_sample_offsets, SymInt mask_kind, SymInt mask_groups, "
    "SymInt bias_groups, SymInt bias_heads, float? scale, str precision, bool need_grad_query, "
    "bool need_grad_key, bool need_grad_value, bool need_grad_bias, bool contiguous_zero_scale) "
    "-> (Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_pair_bias_attention_segmented_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=_SEGMENTED_PAIR_BIAS_BACKWARD_SCHEMA,
)
def _segmented_pair_bias_attention_backward(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    contiguous_zero_scale: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    return _run_segmented_pair_bias_attention_backward(
        grad_output,
        query,
        key,
        value,
        mask,
        pair_bias,
        output,
        lse,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind=mask_kind,
        mask_groups=mask_groups,
        bias_groups=bias_groups,
        bias_heads=bias_heads,
        scale=scale,
        precision=precision,
        contiguous_zero_scale=contiguous_zero_scale,
        need_grad_query=need_grad_query,
        need_grad_key=need_grad_key,
        need_grad_value=need_grad_value,
        need_grad_bias=need_grad_bias,
    )


@torch.library.register_fake(_segmented_pair_bias_attention_backward)
def _segmented_pair_bias_attention_backward_fake(
    grad_output: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    output: Tensor,
    lse: Tensor,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
    precision: str,
    need_grad_query: bool,
    need_grad_key: bool,
    need_grad_value: bool,
    need_grad_bias: bool,
    contiguous_zero_scale: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del (
        grad_output,
        mask,
        output,
        lse,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind,
        mask_groups,
        bias_groups,
        bias_heads,
        precision,
    )
    return fake_attention_backward(
        _PAIR_BIAS_BACKEND,
        query,
        key,
        value,
        pair_bias,
        scale,
        need_grad_query,
        need_grad_key,
        need_grad_value,
        need_grad_bias,
        contiguous_zero_scale=contiguous_zero_scale,
        segmented=True,
    )


def _segmented_pair_bias_setup_context(ctx, inputs, output) -> None:
    (
        query,
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind,
        mask_groups,
        bias_groups,
        bias_heads,
        scale,
        precision,
        contiguous_zero_scale,
    ) = inputs
    attention_output, lse = setup_attention_outputs(ctx, output)
    needs_delta = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[4]
    ctx.mask_kind = mask_kind
    ctx.mask_groups = mask_groups
    ctx.bias_groups = bias_groups
    ctx.bias_heads = bias_heads
    ctx.scale = scale
    ctx.precision = precision
    ctx.contiguous_zero_scale = contiguous_zero_scale
    ctx.save_for_backward(
        query,
        key,
        value if needs_delta else None,
        mask,
        pair_bias,
        attention_output if needs_delta else None,
        lse,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
    )


def _segmented_pair_bias_autograd_backward(
    ctx, grad_output: Tensor, grad_lse: Tensor | None, grad_unrounded: Tensor | None
):
    del grad_lse, grad_unrounded
    (
        query,
        key,
        value,
        mask,
        pair_bias,
        output,
        lse,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
    ) = ctx.saved_tensors
    if value is None:
        value, output = key, query
    grad_query, grad_key, grad_value, grad_bias = _segmented_pair_bias_attention_backward(
        grad_output,
        query,
        key,
        value,
        mask,
        pair_bias,
        output,
        lse,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        ctx.mask_kind,
        ctx.mask_groups,
        ctx.bias_groups,
        ctx.bias_heads,
        ctx.scale,
        ctx.precision,
        ctx.needs_input_grad[0],
        ctx.needs_input_grad[1],
        ctx.needs_input_grad[2],
        ctx.needs_input_grad[4],
        ctx.contiguous_zero_scale,
    )
    return (
        grad_query,
        grad_key,
        grad_value,
        None,
        grad_bias,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    _segmented_pair_bias_attention_forward,
    _segmented_pair_bias_autograd_backward,
    setup_context=_segmented_pair_bias_setup_context,
)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_pair_bias_attention_dense_training_forward",
    "_pair_bias_attention_dense_inference",
    "_pair_bias_attention_dense_backward",
    "_pair_bias_attention_segmented_training_forward_cuda",
    "_pair_bias_attention_segmented_inference_cuda",
    "_pair_bias_attention_segmented_backward_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def triton_segmented_pair_bias_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None,
    pair_bias: Tensor | None,
    query_sample_offsets: Tensor,
    key_sample_offsets: Tensor,
    mask_sample_offsets: Tensor,
    bias_sample_offsets: Tensor,
    *,
    mask_kind: int,
    mask_groups: int,
    bias_groups: int,
    bias_heads: int,
    scale: float | None,
) -> Tensor:

    precision = matmul_precision(query.dtype, _SEGMENTED_PAIR_BIAS_FLOAT32_DOT)
    compiling = is_compiling()
    external_fake = False if compiling else is_external_fake(query)
    args = (
        query,
        key,
        value,
        mask,
        pair_bias,
        query_sample_offsets,
        key_sample_offsets,
        mask_sample_offsets,
        bias_sample_offsets,
        mask_kind,
        mask_groups,
        bias_groups,
        bias_heads,
        scale,
        precision,
    )
    if not tensors_need_grad(query, key, value, pair_bias):
        if not compiling and not external_fake:
            return _run_segmented_pair_bias_attention_forward(
                query,
                key,
                value,
                mask,
                pair_bias,
                query_sample_offsets,
                key_sample_offsets,
                mask_sample_offsets,
                bias_sample_offsets,
                mask_kind=mask_kind,
                mask_groups=mask_groups,
                bias_groups=bias_groups,
                bias_heads=bias_heads,
                scale=scale,
                precision=precision,
                write_lse=False,
            )[0]
        return _segmented_pair_bias_attention_inference(*args)
    output, _, _ = _segmented_pair_bias_attention_forward(*args, compiling or external_fake)
    return output
