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
from torch import Tensor

from oops.attention.flash.triton import (
    prepare_attention_mask,
    run_attention_backward,
)
from oops.runtime import (
    cuda_device_context,
    empty_contiguous,
    empty_with_dependencies,
    independent_grad_views,
    native_autograd,
    require_triton_dot_precision,
)

from ..gate.native import native_dense_gate_attention_output, native_projection_bias_gradient
from ..gate.triton import _launch_bias_backward, _launch_linear_forward, triton_gated_wave_backward
from .dense import _run_prepared_dense_pair_bias_attention
from .gated_wave_plan import (
    _cache_tensors,
    _gate_vjp_needs,
    _gated_wave_inputs,
    _gated_wave_size,
    _prepare_shared_wave_operands,
    _prepare_wave,
    _prepare_wave_attention,
    _retained_groups,
    _wave_bias,
    _wave_intervals,
    _wave_plan,
)
from .triton.generic import _PAIR_BIAS_BACKEND

_OPERATOR = "gated_pair_bias_attention"


def _run_gated_waves(
    operands,
    output_bias: Tensor | None,
    scale: float | None,
    proj_dtype: torch.dtype,
    att_precision: str,
    proj_precision: str,
    needs: list[bool],
):
    single, query, _, _, _, _, gate_weight, output_weight, _ = operands
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    axis = query.dim() - 4
    if 0 in output_shape:
        output = empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
        return (output, *_cache_tensors(single, query, gate_weight, proj_dtype, axis, 0, needs))

    axis, groups, replay, retain = _wave_plan(operands, needs)
    multiple = retain < groups
    wave_operands, mask_prepared = _prepare_shared_wave_operands(operands, axis, needs, multiple)
    output = empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
    retained = None
    save_any = any(needs)
    for start, count, keep in _wave_intervals(groups, replay, retain):
        inputs = _gated_wave_inputs(wave_operands, axis, start, count)
        raw, lse, logits, product = _prepare_wave(
            inputs,
            scale,
            axis,
            needs,
            multiple,
            proj_dtype=proj_dtype,
            att_precision=att_precision,
            proj_precision=proj_precision,
            mask_prepared=mask_prepared,
            retain_intermediates=keep and save_any,
        )
        assert product is not None
        out_slice = output if not multiple else output.narrow(axis, start, count)
        _launch_linear_forward(product, output_weight, output_bias, out_slice, proj_precision, transpose_weight=True)
        if keep and save_any:
            retained = (
                (
                    raw.contiguous()
                    if raw is not None
                    else empty_contiguous((0,), device=query.device, dtype=torch.float32)
                ),
                lse.contiguous() if lse is not None else empty_contiguous((0,), device=query.device, dtype=torch.int64),
                (
                    logits.contiguous()
                    if logits is not None
                    else empty_contiguous((0,), device=single.device, dtype=proj_dtype)
                ),
                product.contiguous() if needs[7] else empty_contiguous((0,), device=single.device, dtype=proj_dtype),
            )
        del raw, lse, logits, product
    if retained is None:
        retained = _cache_tensors(single, query, gate_weight, proj_dtype, axis, 0, needs)
    return (output, *retained)


def _alloc_shared_accum(param: Tensor | None, needed: bool, multiple: bool) -> tuple[Tensor | None, Tensor | None]:
    if not needed or param is None:
        return None, None
    out = torch.empty_like(param, memory_format=torch.contiguous_format)
    if not multiple:
        return None, out
    if param.dtype is torch.float32:
        return out, out
    accum = empty_contiguous(tuple(param.shape), device=param.device, dtype=torch.float32)
    return accum, out


def _wave_slice(tensor: Tensor | None, *, multi_wave: bool, axis: int, start: int, count: int) -> Tensor | None:
    return None if not multi_wave or tensor is None else tensor.narrow(axis, start, count)


def _run_gated_waves_vjp(
    upstream: Tensor,
    operands,
    cache,
    scale: float | None,
    proj_dtype: torch.dtype,
    att_precision: str,
    proj_precision: str,
    needs: list[bool],
):
    axis, groups, replay, retain = _wave_plan(operands, needs)
    need_attention, need_gate, need_raw = _gate_vjp_needs(needs)
    multiple = retain < groups
    wave_operands, mask_prepared = _prepare_shared_wave_operands(operands, axis, needs, multiple)
    _, _query, _key, _, _, _bias, gate_weight, output_weight, gate_bias = wave_operands
    reuse_replayed_mask = need_attention and not mask_prepared and wave_operands[4] is not None

    waves = list(_wave_intervals(groups, replay, retain))
    num_waves = len(waves)
    multi_wave = num_waves > 1
    shared_pair_bias = multi_wave and operands[5].shape[axis] == 1

    gate_weight_accum, gate_weight_out = _alloc_shared_accum(gate_weight, needs[6], multi_wave)
    output_weight_accum, output_weight_out = _alloc_shared_accum(output_weight, needs[7], multi_wave)
    gate_bias_accum, gate_bias_out = _alloc_shared_accum(gate_bias, needs[8], multi_wave)
    pair_bias_accum, pair_bias_out = _alloc_shared_accum(operands[5], needs[5], shared_pair_bias)

    gradients: list[Tensor | None] = [None] * len(operands)
    if multi_wave:
        for idx in (0, 1, 2, 3):
            if needs[idx]:
                gradients[idx] = torch.empty_like(operands[idx], memory_format=torch.contiguous_format)
        if needs[5] and not shared_pair_bias:
            gradients[5] = torch.empty_like(operands[5], memory_format=torch.contiguous_format)

    for wave_idx, (start, count, keep) in enumerate(waves):
        inputs = _gated_wave_inputs(wave_operands, axis, start, count)
        seed = upstream if not multi_wave else upstream.narrow(axis, start, count)
        wave_mask_prepared = mask_prepared
        if not keep and reuse_replayed_mask:
            inputs = (*inputs[:4], prepare_attention_mask(inputs[4]), *inputs[5:])
            wave_mask_prepared = True
        raw, lse, logits, product = (
            cache
            if keep
            else _prepare_wave(
                inputs,
                scale,
                axis,
                needs,
                multiple,
                proj_dtype=proj_dtype,
                att_precision=att_precision,
                proj_precision=proj_precision,
                mask_prepared=wave_mask_prepared,
                need_product=needs[7],
            )
        )
        w_single, w_query, w_key, w_value, w_mask, _, _, _, _ = inputs
        raw_att = raw if need_raw else w_query

        single_out = gradients[0].narrow(axis, start, count) if multi_wave and gradients[0] is not None else None
        is_first = wave_idx == 0
        is_last = wave_idx == num_waves - 1
        grad_attention, grad_single, grad_gw, grad_ow, grad_gb = triton_gated_wave_backward(
            seed,
            product if needs[7] else None,
            raw_att,
            w_single,
            gate_weight,
            output_weight,
            logits if need_gate else None,
            proj_dtype=proj_dtype,
            precision=proj_precision,
            att_dtype=w_query.dtype,
            need_attention=need_attention,
            need_single=needs[0],
            need_gate_weight=needs[6],
            need_output_weight=needs[7],
            need_gate_bias=needs[8] and gate_bias is not None,
            single_out=single_out,
            gate_weight_accum=gate_weight_accum,
            gate_weight_out=gate_weight_out,
            output_weight_accum=output_weight_accum,
            output_weight_out=output_weight_out,
            gate_bias_accum=gate_bias_accum,
            gate_bias_out=gate_bias_out,
            accumulate_shared=not is_first,
            final_shared=is_last,
        )
        del product, logits

        if not multi_wave:
            gradients[0] = grad_single
        if is_last:
            gradients[6] = grad_gw
            gradients[7] = grad_ow
            gradients[8] = grad_gb

        if grad_attention is not None:
            if w_mask is not None and not wave_mask_prepared:
                w_mask = prepare_attention_mask(w_mask)
            w_bias = _wave_bias(inputs, axis, needs, multiple)
            prepared = _prepare_wave_attention(w_query, w_key, w_value, w_mask, w_bias, att_precision)

            qkv_out = (
                _wave_slice(gradients[1], multi_wave=multi_wave, axis=axis, start=start, count=count),
                _wave_slice(gradients[2], multi_wave=multi_wave, axis=axis, start=start, count=count),
                _wave_slice(gradients[3], multi_wave=multi_wave, axis=axis, start=start, count=count),
            )
            bias_out = (
                pair_bias_out
                if shared_pair_bias
                else _wave_slice(gradients[5], multi_wave=multi_wave, axis=axis, start=start, count=count)
            )
            grad_q, grad_k, grad_v, grad_b = run_attention_backward(
                _PAIR_BIAS_BACKEND,
                grad_attention,
                w_query,
                w_key,
                w_value,
                w_mask,
                w_bias,
                raw_att,
                lse,
                scale=scale,
                precision=att_precision,
                need_grad_query=needs[1],
                need_grad_key=needs[2],
                need_grad_value=needs[3],
                need_grad_bias=needs[5],
                prepared=prepared,
                qkv_out=qkv_out,
                bias_out=bias_out,
                bias_accum=pair_bias_accum if shared_pair_bias else None,
                accumulate_bias=shared_pair_bias and not is_first,
                final_bias_store=not shared_pair_bias or is_last,
                gradient_memory_format=torch.contiguous_format,
            )
            if not multi_wave:
                gradients[1] = grad_q
                gradients[2] = grad_k
                gradients[3] = grad_v
                gradients[5] = grad_b
            elif shared_pair_bias and is_last:
                gradients[5] = grad_b
        del raw, lse, grad_attention, inputs, seed

    return tuple(gradients)


def _gated_waves_vjp(
    upstream: Tensor,
    operands,
    cache,
    scale: float | None,
    proj_dtype: torch.dtype,
    att_precision: str,
    proj_precision: str,
    needs: list[bool],
):
    query = operands[1]
    require_triton_dot_precision(_OPERATOR, query.dtype, None, att_precision)
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, proj_precision)
    if upstream.numel() == 0:
        return tuple(
            torch.zeros(value.shape, device=value.device, dtype=value.dtype) if need else None
            for value, need in zip(operands, needs, strict=True)
        )
    with cuda_device_context(upstream.device):
        return _run_gated_waves_vjp(upstream, operands, cache, scale, proj_dtype, att_precision, proj_precision, needs)


def _gated_waves_graph_vjp(
    upstream: Tensor,
    operands,
    scale: float | None,
    amp_dtype: torch.dtype | None,
    needs: list[bool],
) -> tuple[Tensor | None, ...]:
    if upstream.numel() == 0:
        with native_autograd():
            zero = empty_with_dependencies(
                torch.zeros((), device=upstream.device, dtype=upstream.dtype), upstream, *operands
            ).square()
            return tuple(
                zero.to(value.dtype).expand(value.shape) if need else None
                for value, need in zip(operands, needs, strict=True)
            )
    axis, groups, replay, retain = _wave_plan(operands, needs)
    waves = list(_wave_intervals(groups, replay, retain))
    multiple = len(waves) > 1
    accum: list[Tensor | None] = [None] * len(operands)
    slices: list[list[Tensor]] = [[] for _ in operands]
    with (
        cuda_device_context(upstream.device),
        native_autograd(),
        torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None),
    ):
        for start, count, _ in waves:
            inputs = _gated_wave_inputs(operands, axis, start, count)
            seed = upstream if not multiple else upstream.narrow(axis, start, count)
            views = independent_grad_views(inputs, needs)
            w_single, w_query, w_key, w_value, w_mask, w_bias, w_gw, w_ow, w_gb = views
            assert (
                w_single is not None
                and w_query is not None
                and w_key is not None
                and w_value is not None
                and w_gw is not None
                and w_ow is not None
            )
            if multiple:
                w_bias = _wave_bias((*views[:5], w_bias, *views[6:]), axis, needs, multiple)
            active = tuple(value for value, need in zip(views, needs, strict=True) if need and value is not None)
            att = _run_prepared_dense_pair_bias_attention(w_query, w_key, w_value, w_mask, w_bias, scale=scale)
            out = native_dense_gate_attention_output(att, w_single, w_gw, w_ow, w_gb, None)
            updates = iter(torch.autograd.grad(out, active, seed, create_graph=True, materialize_grads=True))
            for idx, need in enumerate(needs):
                if not need:
                    continue
                grad = next(updates)
                if not multiple:
                    accum[idx] = grad
                elif idx >= 6 or operands[idx].shape[axis] == 1:
                    wide = grad.to(torch.promote_types(operands[idx].dtype, torch.float32))
                    prev = accum[idx]
                    accum[idx] = wide if prev is None else prev + wide
                else:
                    slices[idx].append(grad)
        if multiple:
            for idx, parts in enumerate(slices):
                if parts:
                    accum[idx] = torch.cat(parts, dim=axis)
        return tuple(
            None if value is None else value.to(operand.dtype).contiguous()
            for value, operand in zip(accum, operands, strict=True)
        )


_WAVE_OPERANDS = (
    "Tensor single, Tensor query, Tensor key, Tensor value, Tensor? mask, Tensor bias, "
    "Tensor gate_weight, Tensor output_weight, Tensor? gate_bias"
)
_WAVE_INFERENCE_META = "float? scale, ScalarType proj_dtype, str att_precision, str proj_precision"
_WAVE_TRAINING_META = f"{_WAVE_INFERENCE_META}, bool[] needs"
_WAVE_FORWARD_META = f"{_WAVE_INFERENCE_META}, bool autocast, bool[] needs"


@torch.library.custom_op(
    "oops::_gated_pair_bias_waves_inference_forward",
    mutates_args=(),
    device_types="cuda",
    schema=f"({_WAVE_OPERANDS}, Tensor? output_bias, {_WAVE_INFERENCE_META}) -> Tensor",
)
def _gated_waves_inference(
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
):
    require_triton_dot_precision(_OPERATOR, query.dtype, None, att_precision)
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, proj_precision)
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    return _run_gated_waves(operands, output_bias, scale, proj_dtype, att_precision, proj_precision, [False] * 9)[0]


@_gated_waves_inference.register_fake
def _gated_waves_inference_fake(
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
):
    del query, key, value, mask, bias, gate_weight, gate_bias, output_bias, scale, att_precision, proj_precision
    return empty_contiguous((*single.shape[:-1], output_weight.shape[0]), device=single.device, dtype=proj_dtype)


@torch.library.custom_op(
    "oops::_gated_pair_bias_waves_training_forward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        f"({_WAVE_OPERANDS}, Tensor? output_bias, {_WAVE_FORWARD_META})" " -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
)
def _gated_waves_forward(
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
    autocast,
    needs,
):
    del autocast
    require_triton_dot_precision(_OPERATOR, query.dtype, None, att_precision)
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, proj_precision)
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    return _run_gated_waves(operands, output_bias, scale, proj_dtype, att_precision, proj_precision, list(needs))


@_gated_waves_forward.register_fake
def _gated_waves_forward_fake(
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    output_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
    autocast,
    needs,
):
    del output_bias, scale, att_precision, proj_precision, autocast
    output = empty_contiguous((*single.shape[:-1], output_weight.shape[0]), device=single.device, dtype=proj_dtype)
    axis = query.dim() - 4
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    groups = query.shape[axis]
    wave = _gated_wave_size(operands, axis, needs[5], needs=needs)
    extent = _retained_groups(groups, wave) * torch.sym_min(1, output.numel())
    return (output, *_cache_tensors(single, query, gate_weight, proj_dtype, axis, extent, needs))


@torch.library.custom_op(
    "oops::_gated_pair_bias_waves_projection_backward",
    mutates_args=(),
    device_types="cuda",
    schema=(
        f"(Tensor upstream, {_WAVE_OPERANDS}, {_WAVE_TRAINING_META}, "
        f"Tensor raw, Tensor lse, Tensor logits, Tensor product) "
        f"-> ({', '.join(['Tensor?'] * 9)})"
    ),
)
def _gated_waves_backward(
    upstream,
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
    needs,
    raw,
    lse,
    logits,
    product,
):
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    return _gated_waves_vjp(
        upstream,
        operands,
        (raw, lse, logits, product),
        scale,
        proj_dtype,
        att_precision,
        proj_precision,
        list(needs),
    )


@_gated_waves_backward.register_fake
def _gated_waves_backward_fake(
    upstream,
    single,
    query,
    key,
    value,
    mask,
    bias,
    gate_weight,
    output_weight,
    gate_bias,
    scale,
    proj_dtype,
    att_precision,
    proj_precision,
    needs,
    raw,
    lse,
    logits,
    product,
):
    del upstream, scale, proj_dtype, att_precision, proj_precision, raw, lse, logits, product
    operands = (single, query, key, value, mask, bias, gate_weight, output_weight, gate_bias)
    return tuple(
        torch.empty_like(value, memory_format=torch.contiguous_format) if needed else None
        for value, needed in zip(operands, needs, strict=True)
    )


@torch.library.custom_op(
    "oops::_gated_pair_bias_output_bias_backward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor upstream, ScalarType bias_dtype) -> Tensor",
)
def _gated_output_bias_backward(upstream: Tensor, bias_dtype: torch.dtype) -> Tensor:
    channels = upstream.shape[-1]
    out = empty_contiguous((channels,), device=upstream.device, dtype=bias_dtype)
    if upstream.numel() == 0:
        out.zero_()
        return out
    _launch_bias_backward(upstream, None, out, channels=channels)
    return out


@_gated_output_bias_backward.register_fake
def _gated_output_bias_backward_fake(upstream: Tensor, bias_dtype: torch.dtype) -> Tensor:
    return empty_contiguous((upstream.shape[-1],), device=upstream.device, dtype=bias_dtype)


def _save_wave_tensors(ctx, operands, output_bias, cache):
    ctx.output_bias_dtype = output_bias.dtype if output_bias is not None else None
    needs = ctx.needs
    if not any(needs):
        return
    need_attention, need_gate, need_raw = _gate_vjp_needs(needs)
    retained = (need_raw, need_attention, need_gate, needs[7])
    ctx.save_for_backward(
        *operands, *(value if needed else None for value, needed in zip(cache, retained, strict=True))
    )


def _gated_waves_setup(ctx, inputs, output):
    (
        *operands,
        output_bias,
        ctx.scale,
        ctx.proj_dtype,
        ctx.att_precision,
        ctx.proj_precision,
        ctx.autocast,
        ctx.needs,
    ) = inputs
    _, *cache = output
    ctx.mark_non_differentiable(*cache)
    ctx.set_materialize_grads(False)
    _save_wave_tensors(ctx, operands, output_bias, cache)


def _gated_waves_gradients(ctx, upstream, *, registered: bool):
    count = len(ctx.needs)
    extra = 7
    if upstream is None:
        return (None,) * (count + extra)
    create_graph = torch.is_grad_enabled()
    updates: tuple[Tensor | None, ...] = (None,) * count
    if any(ctx.needs):
        saved = ctx.saved_tensors
        operands = saved[:count]
        if create_graph:
            query = operands[1]
            require_triton_dot_precision(_OPERATOR, query.dtype, None, ctx.att_precision)
            require_triton_dot_precision(_OPERATOR, ctx.proj_dtype, None, ctx.proj_precision)
            amp_dtype = ctx.proj_dtype if ctx.autocast else None
            updates = _gated_waves_graph_vjp(upstream, operands, ctx.scale, amp_dtype, list(ctx.needs))
        else:
            cache = tuple(operands[1] if value is None else value for value in saved[count:])
            if registered:
                updates = _gated_waves_backward(
                    upstream,
                    *operands,
                    ctx.scale,
                    ctx.proj_dtype,
                    ctx.att_precision,
                    ctx.proj_precision,
                    ctx.needs,
                    *cache,
                )
            else:
                updates = _gated_waves_vjp(
                    upstream,
                    operands,
                    cache,
                    ctx.scale,
                    ctx.proj_dtype,
                    ctx.att_precision,
                    ctx.proj_precision,
                    list(ctx.needs),
                )
    grad_bias = None
    if ctx.needs_input_grad[count] and ctx.output_bias_dtype is not None:
        if create_graph:
            with native_autograd():
                grad_bias = native_projection_bias_gradient(upstream, output_dtype=ctx.output_bias_dtype)
        else:
            grad_bias = _gated_output_bias_backward(upstream, ctx.output_bias_dtype)
    return (*updates, grad_bias, None, None, None, None, None, None)


def _gated_waves_autograd(ctx, upstream, *_cache_grads):
    return _gated_waves_gradients(ctx, upstream, registered=True)


torch.library.register_autograd(_gated_waves_forward, _gated_waves_autograd, setup_context=_gated_waves_setup)


class _GatedWaves(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        (
            *operands,
            output_bias,
            ctx.scale,
            ctx.proj_dtype,
            ctx.att_precision,
            ctx.proj_precision,
            ctx.autocast,
            ctx.needs,
        ) = inputs
        output, *cache = _run_gated_waves(
            operands,
            output_bias,
            ctx.scale,
            ctx.proj_dtype,
            ctx.att_precision,
            ctx.proj_precision,
            list(ctx.needs),
        )
        ctx.set_materialize_grads(False)
        _save_wave_tensors(ctx, operands, output_bias, cache)
        return output

    @staticmethod
    def backward(ctx, upstream):
        return _gated_waves_gradients(ctx, upstream, registered=False)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_gated_pair_bias_waves_inference_forward",
    "_gated_pair_bias_waves_training_forward",
    "_gated_pair_bias_waves_projection_backward",
    "_gated_pair_bias_output_bias_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
