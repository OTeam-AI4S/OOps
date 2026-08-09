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
from torch._C import _functorch
from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack

from oops.runtime import (
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    is_tracing,
    matmul_precision,
    needs_grad,
    plain_tensor_call,
    require_triton_dot_precision,
)

from ..native import native_gate_attention_output_vjp
from .generic import (
    _OPERATOR,
    _launch_permute_packed_rows,
    _run_gate_output_backward,
    _run_gate_output_forward,
    _run_gate_output_inference,
    _run_gate_output_jvp,
    resolve_gate_cuda_dtype,
)


def can_use_triton_gate(*operands: Tensor | None) -> bool:
    if is_tracing(*operands) or plain_tensor_call(*operands):
        return True
    if not functorch_transforms_active():
        return False
    return all(
        interpreter.key() in (_functorch.TransformType.Jvp, _functorch.TransformType.Grad)
        for interpreter in _functorch.get_interpreter_stack()
    )


def _unwrap_functorch(tensor: Tensor | None) -> Tensor | None:
    while tensor is not None and _functorch.is_functorch_wrapped_tensor(tensor):
        tensor = _functorch.get_unwrapped(tensor)
    return tensor


def triton_gate_attention_output(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    *,
    proj_dtype: torch.dtype | None = None,
) -> Tensor:
    if proj_dtype is None:
        proj_dtype = resolve_gate_cuda_dtype(
            _OPERATOR, attention, single, gate_weight, output_weight, gate_bias, output_bias
        )
    autocast = torch.is_autocast_enabled("cuda")
    precision = matmul_precision(proj_dtype)
    operands = (attention, single, gate_weight, output_weight, gate_bias, output_bias)
    if forward_mode_active(*operands) or functorch_transforms_active():
        return _GateAttentionOutputAD.apply(*operands, proj_dtype, precision, autocast)[0]
    training = needs_grad(*operands)
    if is_tracing(attention):
        if training:
            save_logits = any(t is not None and t.requires_grad for t in (attention, single, gate_weight, gate_bias))
            save_product = output_weight.requires_grad
            return _gate_attention_output_forward_cuda(
                attention,
                single,
                gate_weight,
                output_weight,
                gate_bias,
                output_bias,
                proj_dtype,
                precision,
                save_logits,
                save_product,
                autocast,
            )[0]
        return _gate_attention_output_inference_cuda(
            attention, single, gate_weight, output_weight, gate_bias, output_bias, proj_dtype, precision
        )
    if training:
        return _GateAttentionOutputEager.apply(*operands, proj_dtype, precision, autocast)
    return _run_gate_output_inference(
        attention, single, gate_weight, output_weight, gate_bias, output_bias, proj_dtype, precision
    )


@torch.library.custom_op(
    "oops::_gate_attention_output_inference_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor attention, Tensor single, Tensor gate_weight, Tensor output_weight, "
        "Tensor? gate_bias, Tensor? output_bias, ScalarType proj_dtype, str precision) -> Tensor"
    ),
)
def _gate_attention_output_inference_cuda(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
) -> Tensor:
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, precision)
    return _run_gate_output_inference(
        attention, single, gate_weight, output_weight, gate_bias, output_bias, proj_dtype, precision
    )


@_gate_attention_output_inference_cuda.register_fake
def _gate_attention_output_inference_cuda_fake(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
) -> Tensor:
    del attention, gate_weight, gate_bias, output_bias, precision
    return empty_contiguous((*single.shape[:-1], output_weight.shape[0]), device=single.device, dtype=proj_dtype)


@torch.library.custom_op(
    "oops::_gate_attention_output_forward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor attention, Tensor single, Tensor gate_weight, Tensor output_weight, "
        "Tensor? gate_bias, Tensor? output_bias, ScalarType proj_dtype, str precision, "
        "bool save_logits, bool save_product, bool autocast) -> (Tensor, Tensor, Tensor)"
    ),
)
def _gate_attention_output_forward_cuda(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
    save_logits: bool,
    save_product: bool,
    autocast: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del autocast
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, precision)
    return _run_gate_output_forward(
        attention,
        single,
        gate_weight,
        output_weight,
        gate_bias,
        output_bias,
        proj_dtype,
        precision,
        save_logits,
        save_product,
    )


@_gate_attention_output_forward_cuda.register_fake
def _gate_attention_output_forward_cuda_fake(
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    proj_dtype: torch.dtype,
    precision: str,
    save_logits: bool,
    save_product: bool,
    autocast: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del attention, gate_bias, output_bias, precision, autocast
    output_shape = (*single.shape[:-1], output_weight.shape[0])
    output = empty_contiguous(output_shape, device=single.device, dtype=proj_dtype)
    gate_shape = (*single.shape[:-1], gate_weight.shape[0])
    empty_buf = empty_contiguous((0,), device=single.device, dtype=proj_dtype)
    logits = empty_contiguous(gate_shape, device=single.device, dtype=proj_dtype) if save_logits else empty_buf
    product = empty_contiguous(gate_shape, device=single.device, dtype=proj_dtype) if save_product else empty_buf
    return output, logits, product


@torch.library.custom_op(
    "oops::_gate_attention_output_backward_cuda",
    mutates_args=(),
    device_types="cuda",
    schema=(
        "(Tensor upstream, Tensor attention, Tensor single, Tensor gate_weight, Tensor output_weight, "
        "Tensor? gate_bias, Tensor? output_bias, Tensor logits, Tensor product, "
        "ScalarType proj_dtype, str precision, bool need_attention, bool need_single, "
        "bool need_gate_weight, bool need_output_weight, bool need_gate_bias, bool need_output_bias) "
        "-> (Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
    ),
)
def _gate_attention_output_backward_cuda(
    upstream: Tensor,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    logits: Tensor,
    product: Tensor,
    proj_dtype: torch.dtype,
    precision: str,
    need_attention: bool,
    need_single: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    need_gate_bias: bool,
    need_output_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    require_triton_dot_precision(_OPERATOR, proj_dtype, None, precision)
    return _run_gate_output_backward(
        upstream,
        attention,
        single,
        gate_weight,
        output_weight,
        gate_bias,
        output_bias,
        logits,
        product,
        proj_dtype,
        precision,
        need_attention,
        need_single,
        need_gate_weight,
        need_output_weight,
        need_gate_bias,
        need_output_bias,
    )


@_gate_attention_output_backward_cuda.register_fake
def _gate_attention_output_backward_cuda_fake(
    upstream: Tensor,
    attention: Tensor,
    single: Tensor,
    gate_weight: Tensor,
    output_weight: Tensor,
    gate_bias: Tensor | None,
    output_bias: Tensor | None,
    logits: Tensor,
    product: Tensor,
    proj_dtype: torch.dtype,
    precision: str,
    need_attention: bool,
    need_single: bool,
    need_gate_weight: bool,
    need_output_weight: bool,
    need_gate_bias: bool,
    need_output_bias: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    del upstream, logits, product, proj_dtype, precision
    return (
        torch.empty_like(attention, memory_format=torch.contiguous_format) if need_attention else None,
        torch.empty_like(single, memory_format=torch.contiguous_format) if need_single else None,
        torch.empty_like(gate_weight, memory_format=torch.contiguous_format) if need_gate_weight else None,
        torch.empty_like(output_weight, memory_format=torch.contiguous_format) if need_output_weight else None,
        (
            torch.empty_like(gate_bias, memory_format=torch.contiguous_format)
            if need_gate_bias and gate_bias is not None
            else None
        ),
        (
            torch.empty_like(output_bias, memory_format=torch.contiguous_format)
            if need_output_bias and output_bias is not None
            else None
        ),
    )


def _setup_context(ctx, inputs, output) -> None:
    (
        attention,
        single,
        gate_weight,
        output_weight,
        gate_bias,
        output_bias,
        ctx.proj_dtype,
        ctx.precision,
        _save_logits,
        _save_product,
        ctx.autocast,
    ) = inputs
    _output, logits, product = output
    ctx.mark_non_differentiable(logits, product)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product)


def _autograd_backward(ctx, upstream: Tensor | None, _grad_logits: Tensor | None, _grad_product: Tensor | None):
    del _grad_logits, _grad_product
    if upstream is None:
        return (None,) * 11
    attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product = ctx.saved_tensors
    needs = tuple(ctx.needs_input_grad[:6])
    if torch.is_grad_enabled():
        gradients = native_gate_attention_output_vjp(
            upstream,
            attention,
            single,
            gate_weight,
            output_weight,
            gate_bias,
            output_bias,
            needs,
            proj_dtype=ctx.proj_dtype,
            autocast=ctx.autocast,
        )
        return (*gradients, None, None, None, None, None)
    gradients = _gate_attention_output_backward_cuda(
        upstream,
        attention,
        single,
        gate_weight,
        output_weight,
        gate_bias,
        output_bias,
        logits,
        product,
        ctx.proj_dtype,
        ctx.precision,
        *needs,
    )
    return (*gradients, None, None, None, None, None)


torch.library.register_autograd(_gate_attention_output_forward_cuda, _autograd_backward, setup_context=_setup_context)


class _GateAttentionOutputEager(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attention: Tensor,
        single: Tensor,
        gate_weight: Tensor,
        output_weight: Tensor,
        gate_bias: Tensor | None,
        output_bias: Tensor | None,
        proj_dtype: torch.dtype,
        precision: str,
        autocast: bool,
    ) -> Tensor:
        needs = ctx.needs_input_grad[:6]
        save_logits = any(needs[idx] for idx in (0, 1, 2, 4))
        save_product = needs[3]
        output, logits, product = _run_gate_output_forward(
            attention,
            single,
            gate_weight,
            output_weight,
            gate_bias,
            output_bias,
            proj_dtype,
            precision,
            save_logits,
            save_product,
        )
        ctx.proj_dtype = proj_dtype
        ctx.precision = precision
        ctx.autocast = autocast
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product)
        return output

    @staticmethod
    def backward(ctx, upstream: Tensor | None):
        if upstream is None:
            return (None,) * 9
        attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        needs = tuple(ctx.needs_input_grad[:6])
        if torch.is_grad_enabled():
            gradients = native_gate_attention_output_vjp(
                upstream,
                attention,
                single,
                gate_weight,
                output_weight,
                gate_bias,
                output_bias,
                needs,
                proj_dtype=ctx.proj_dtype,
                autocast=ctx.autocast,
            )
            return (*gradients, None, None, None)
        require_triton_dot_precision(_OPERATOR, ctx.proj_dtype, None, ctx.precision)
        gradients = _run_gate_output_backward(
            upstream,
            attention,
            single,
            gate_weight,
            output_weight,
            gate_bias,
            output_bias,
            logits,
            product,
            ctx.proj_dtype,
            ctx.precision,
            *needs,
        )
        return (*gradients, None, None, None)


class _GateAttentionOutputAD(torch.autograd.Function):
    @staticmethod
    def forward(
        attention: Tensor,
        single: Tensor,
        gate_weight: Tensor,
        output_weight: Tensor,
        gate_bias: Tensor | None,
        output_bias: Tensor | None,
        proj_dtype: torch.dtype,
        precision: str,
        autocast: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        del autocast
        with temporarily_clear_interpreter_stack():
            u_att = _unwrap_functorch(attention)
            u_single = _unwrap_functorch(single)
            u_gw = _unwrap_functorch(gate_weight)
            u_ow = _unwrap_functorch(output_weight)
            assert u_att is not None and u_single is not None and u_gw is not None and u_ow is not None
            return _run_gate_output_forward(
                u_att,
                u_single,
                u_gw,
                u_ow,
                _unwrap_functorch(gate_bias),
                _unwrap_functorch(output_bias),
                proj_dtype,
                precision,
                save_logits=True,
                save_product=True,
            )

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        (
            attention,
            single,
            gate_weight,
            output_weight,
            gate_bias,
            output_bias,
            ctx.proj_dtype,
            ctx.precision,
            ctx.autocast,
        ) = inputs
        result, logits, product = output
        ctx.mark_non_differentiable(logits, product)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product)
        ctx.save_for_forward(
            attention, single, gate_weight, output_weight, gate_bias, output_bias, result, logits, product
        )

    @staticmethod
    def backward(ctx, upstream: Tensor | None, _grad_logits: Tensor | None, _grad_product: Tensor | None):
        del _grad_logits, _grad_product
        if upstream is None:
            return (None,) * 9
        attention, single, gate_weight, output_weight, gate_bias, output_bias, logits, product = ctx.saved_tensors
        needs = tuple(ctx.needs_input_grad[:6])
        if torch.is_grad_enabled() or functorch_transforms_active():
            gradients = native_gate_attention_output_vjp(
                upstream,
                attention,
                single,
                gate_weight,
                output_weight,
                gate_bias,
                output_bias,
                needs,
                proj_dtype=ctx.proj_dtype,
                autocast=ctx.autocast,
            )
            return (*gradients, None, None, None)
        require_triton_dot_precision(_OPERATOR, ctx.proj_dtype, None, ctx.precision)
        with temporarily_clear_interpreter_stack():
            u_up = _unwrap_functorch(upstream)
            u_att = _unwrap_functorch(attention)
            u_single = _unwrap_functorch(single)
            u_gw = _unwrap_functorch(gate_weight)
            u_ow = _unwrap_functorch(output_weight)
            u_logits = _unwrap_functorch(logits)
            u_product = _unwrap_functorch(product)
            assert (
                u_up is not None
                and u_att is not None
                and u_single is not None
                and u_gw is not None
                and u_ow is not None
                and u_logits is not None
                and u_product is not None
            )
            gradients = _run_gate_output_backward(
                u_up,
                u_att,
                u_single,
                u_gw,
                u_ow,
                _unwrap_functorch(gate_bias),
                _unwrap_functorch(output_bias),
                u_logits,
                u_product,
                ctx.proj_dtype,
                ctx.precision,
                *needs,
            )
        return (*gradients, None, None, None)

    @staticmethod
    def jvp(
        ctx,
        d_attention: Tensor | None,
        d_single: Tensor | None,
        d_gate: Tensor | None,
        d_output: Tensor | None,
        d_gate_bias: Tensor | None,
        d_output_bias: Tensor | None,
        _d_proj_dtype: None,
        _d_precision: None,
        _d_autocast: None,
    ):
        del _d_proj_dtype, _d_precision, _d_autocast
        attention, single, gate_weight, output_weight, gate_bias, output_bias, result, logits, product = (
            ctx.saved_for_forward
        )
        with temporarily_clear_interpreter_stack():
            u_att = _unwrap_functorch(attention)
            u_single = _unwrap_functorch(single)
            u_gw = _unwrap_functorch(gate_weight)
            u_ow = _unwrap_functorch(output_weight)
            u_res = _unwrap_functorch(result)
            u_logits = _unwrap_functorch(logits)
            u_product = _unwrap_functorch(product)
            assert (
                u_att is not None
                and u_single is not None
                and u_gw is not None
                and u_ow is not None
                and u_res is not None
                and u_logits is not None
                and u_product is not None
            )
            _, direction = _run_gate_output_jvp(
                u_att,
                u_single,
                u_gw,
                u_ow,
                _unwrap_functorch(gate_bias),
                _unwrap_functorch(output_bias),
                _unwrap_functorch(d_attention),
                _unwrap_functorch(d_single),
                _unwrap_functorch(d_gate),
                _unwrap_functorch(d_output),
                _unwrap_functorch(d_gate_bias),
                _unwrap_functorch(d_output_bias),
                primal_cache=(u_res, u_logits, u_product),
            )
        return direction, None, None


@torch.library.custom_op(
    "oops::_gate_permute_packed_rows_cuda",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor rows, Tensor sizes, int[] source_order, int[] target_order) -> Tensor",
)
def _gate_permute_packed_rows_cuda(
    rows: Tensor, sizes: Tensor, source_order: list[int], target_order: list[int]
) -> Tensor:
    return _launch_permute_packed_rows(rows, sizes, tuple(source_order), tuple(target_order))


@_gate_permute_packed_rows_cuda.register_fake
def _gate_permute_packed_rows_cuda_fake(
    rows: Tensor, sizes: Tensor, source_order: list[int], target_order: list[int]
) -> Tensor:
    del sizes, source_order, target_order
    return torch.empty_like(rows, memory_format=torch.contiguous_format)


@torch.compiler.allow_in_graph
class _PermutePackedRowsCUDA(torch.autograd.Function):
    @staticmethod
    def forward(rows: Tensor, sizes: Tensor, source_order: list[int], target_order: list[int]) -> Tensor:
        return _gate_permute_packed_rows_cuda(rows, sizes, source_order, target_order)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        _, sizes, ctx.source_order, ctx.target_order = inputs
        ctx.save_for_backward(sizes)
        ctx.save_for_forward(sizes)

    @staticmethod
    def backward(ctx, upstream: Tensor):
        (sizes,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _PermutePackedRowsCUDA.apply(upstream, sizes, ctx.target_order, ctx.source_order), None, None, None
        return (
            _gate_permute_packed_rows_cuda(upstream, sizes, ctx.target_order, ctx.source_order),
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, d_rows: Tensor, _d_sizes, _d_source, _d_target) -> Tensor:
        (sizes,) = ctx.saved_for_forward
        return _gate_permute_packed_rows_cuda(d_rows, sizes, ctx.source_order, ctx.target_order)


def triton_permute_packed_rows(
    rows: Tensor, sizes: Tensor, source_order: tuple[int, ...], target_order: tuple[int, ...]
) -> Tensor:
    return _PermutePackedRowsCUDA.apply(rows, sizes, list(source_order), list(target_order))


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_gate_attention_output_inference_cuda",
    "_gate_attention_output_forward_cuda",
    "_gate_attention_output_backward_cuda",
    "_gate_permute_packed_rows_cuda",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
