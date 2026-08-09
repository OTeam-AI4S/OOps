# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    HALF_DTYPES,
    empty_contiguous,
    functorch_transforms_active,
    is_tracing,
)
from oops.runtime import needs_grad as tensors_need_grad
from oops.runtime import plain_tensor_call

from . import generic
from .distogram_layout import _distogram_compact_view, _prepare_distogram_input


def triton_cross_entropy(logits: Tensor, labels: Tensor, *, label_smoothing: float = 0.0) -> Tensor:
    output_float32 = _autocast_loss_output_is_float32(logits)
    needs_grad = tensors_need_grad(logits)
    if not needs_grad and not is_tracing(logits):
        return generic._run_cross_entropy(logits, labels, output_float32, label_smoothing=label_smoothing)
    forward = _EagerCrossEntropy.apply if needs_grad and plain_tensor_call(logits, labels) else _cross_entropy_forward
    return forward(logits, labels, output_float32, label_smoothing, needs_grad)[0]


def _autocast_loss_output_is_float32(logits: Tensor) -> bool:
    return logits.is_cuda and logits.dtype in HALF_DTYPES and torch.is_autocast_enabled("cuda")


def _cross_entropy_statistics(logits: Tensor, labels: Tensor, save_stats: bool) -> Tensor:
    rows = labels.numel() if save_stats else 0
    return torch.empty((2, rows), device=logits.device, dtype=torch.float32)


def _run_cross_entropy_forward(
    logits: Tensor, labels: Tensor, output_float32: bool, label_smoothing: float, save_stats: bool
) -> tuple[Tensor, Tensor]:
    statistics = _cross_entropy_statistics(logits, labels, save_stats)
    loss = generic._run_cross_entropy(
        logits,
        labels,
        output_float32,
        label_smoothing=label_smoothing,
        statistics=statistics if save_stats else None,
    )
    return loss, statistics


_cross_entropy_forward = torch.library.custom_op(
    "oops::_cross_entropy_forward", _run_cross_entropy_forward, mutates_args=(), device_types="cuda"
)


@torch.library.register_fake(_cross_entropy_forward)
def _cross_entropy_forward_fake(
    logits: Tensor, labels: Tensor, output_float32: bool, label_smoothing: float, save_stats: bool
) -> tuple[Tensor, Tensor]:
    out_dtype = torch.float32 if output_float32 else logits.dtype
    loss = empty_contiguous(labels.shape, device=logits.device, dtype=out_dtype)
    return loss, _cross_entropy_statistics(logits, labels, save_stats)


@torch.library.custom_op("oops::_cross_entropy_backward", mutates_args=(), device_types="cuda")
def _cross_entropy_backward(
    grad_out: Tensor, logits: Tensor, labels: Tensor, statistics: Tensor, label_smoothing: float
) -> Tensor:
    return generic._run_cross_entropy_backward(
        grad_out, logits, labels, statistics=statistics, label_smoothing=label_smoothing
    )


@torch.library.register_fake(_cross_entropy_backward)
def _cross_entropy_backward_fake(
    grad_out: Tensor, logits: Tensor, labels: Tensor, statistics: Tensor, label_smoothing: float
) -> Tensor:
    del grad_out, labels, statistics
    return generic._cross_entropy_grad_buffer(logits)


def _cross_entropy_forward_setup_context(
    ctx, inputs: tuple[Tensor, Tensor, bool, float, bool], output: tuple[Tensor, Tensor]
) -> None:
    logits, labels, _output_float32, label_smoothing, _save_stats = inputs
    _, statistics = output
    ctx.mark_non_differentiable(statistics)
    ctx.set_materialize_grads(False)
    ctx.label_smoothing = label_smoothing
    ctx.save_for_backward(logits, labels, statistics)
    ctx.direct_backward = not is_tracing(logits) and not functorch_transforms_active()
    if ctx.direct_backward:
        ctx.backward_plan = generic._resolve_cross_entropy_backward_plan(logits, labels)


def _cross_entropy_forward_autograd_backward(
    ctx, grad_out: Tensor, grad_statistics: Tensor | None
) -> tuple[Tensor, None, None, None, None]:
    del grad_statistics
    logits, labels, statistics = ctx.saved_tensors
    if ctx.direct_backward:
        grad_logits = generic._run_cross_entropy_backward(
            grad_out, logits, labels, ctx.backward_plan, statistics=statistics, label_smoothing=ctx.label_smoothing
        )
    else:
        grad_logits = _cross_entropy_backward(grad_out, logits, labels, statistics, ctx.label_smoothing)
    return grad_logits, None, None, None, None


torch.library.register_autograd(
    _cross_entropy_forward,
    _cross_entropy_forward_autograd_backward,
    setup_context=_cross_entropy_forward_setup_context,
)


class _EagerCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _run_cross_entropy_forward(*inputs)
        _cross_entropy_forward_setup_context(ctx, inputs, output)
        return output

    @staticmethod
    def backward(ctx, *gradients):
        return _cross_entropy_forward_autograd_backward(ctx, *gradients)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in ("_cross_entropy_forward", "_cross_entropy_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def triton_distogram_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    *,
    eps: float = 1e-5,
    reduction: str = "mean",
) -> Tensor:
    reduction_mode = ("none", "mean", "sum").index(reduction)
    output_float32 = _autocast_loss_output_is_float32(logits)
    needs_grad = tensors_need_grad(logits, token_mask)
    wrap_forward = needs_grad or is_tracing(logits)
    logit_axes: list[int] = []
    label_axes: list[int] = []
    mask_axes: list[int] = []
    if wrap_forward or logits.stride(-1) != 1:
        direct_logits = statically_known_true(logits.stride(-1) == 1) and all(
            statically_known_true(stride > 0) for stride in logits.stride()[:-1]
        )
        if not direct_logits:
            logits, logit_axes = _prepare_distogram_input(logits)
        labels, label_axes = _prepare_distogram_input(labels)
        token_mask, mask_axes = _prepare_distogram_input(token_mask)
    if not wrap_forward:
        return generic._run_distogram_cross_entropy(
            logits, labels, token_mask, float(eps), reduction_mode, output_float32
        )[0]
    forward = (
        _EagerDistogramCrossEntropy.apply
        if needs_grad and plain_tensor_call(logits, labels, token_mask)
        else _distogram_cross_entropy_forward
    )
    return forward(
        logits,
        labels,
        token_mask,
        float(eps),
        reduction_mode,
        output_float32,
        logit_axes,
        label_axes,
        mask_axes,
    )[0]


_DistogramForwardResult = tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]
_DISTOGRAM_FORWARD_SCHEMA = (
    "(Tensor logits, Tensor labels, Tensor token_mask, float eps, int reduction_mode, bool output_float32, "
    "int[] logit_axes, int[] label_axes, int[] mask_axes) -> "
    "(Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)"
)


def _distogram_snapshot(value: Tensor, axes: list[int]) -> Tensor | None:
    return _distogram_compact_view(value, axes).clone(memory_format=torch.contiguous_format) if axes else None


def _run_distogram_forward(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    eps: float,
    reduction_mode: int,
    output_float32: bool,
    logit_axes: list[int],
    label_axes: list[int],
    mask_axes: list[int],
) -> _DistogramForwardResult:
    saved_logits = _distogram_snapshot(logits, logit_axes)
    saved_labels = _distogram_snapshot(labels, label_axes)
    saved_mask = _distogram_snapshot(token_mask, mask_axes)
    result = generic._run_distogram_cross_entropy(
        saved_logits.expand(logits.shape) if saved_logits is not None else logits,
        saved_labels.expand(labels.shape) if saved_labels is not None else labels,
        saved_mask.expand(token_mask.shape) if saved_mask is not None else token_mask,
        eps,
        reduction_mode,
        output_float32,
    )
    return *result, saved_logits, saved_labels, saved_mask


_distogram_cross_entropy_forward = torch.library.custom_op(
    "oops::_distogram_cross_entropy_strided_forward",
    _run_distogram_forward,
    mutates_args=(),
    device_types="cuda",
    schema=_DISTOGRAM_FORWARD_SCHEMA,
)


def _distogram_snapshot_fake(value: Tensor, axes: list[int]) -> Tensor | None:
    return (
        torch.empty(_distogram_compact_view(value, axes).shape, device=value.device, dtype=value.dtype)
        if axes
        else None
    )


@torch.library.register_fake(_distogram_cross_entropy_forward)
def _distogram_cross_entropy_forward_fake(
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    eps: float,
    reduction_mode: int,
    output_float32: bool,
    logit_axes: list[int],
    label_axes: list[int],
    mask_axes: list[int],
) -> _DistogramForwardResult:
    del eps
    batch = logits.shape[0]
    # Modes: 0 per batch, 1 mean, 2 sum.
    loss_shape = (batch,) if reduction_mode == 0 else ()
    loss_dtype = torch.float32 if output_float32 else logits.dtype
    weighted = token_mask.dtype != torch.bool
    saved_batch = batch * torch.sym_min(logits.shape[1], 1)
    return (
        torch.empty(loss_shape, device=logits.device, dtype=loss_dtype),
        torch.empty((saved_batch,), device=logits.device, dtype=torch.float32),
        torch.empty((saved_batch,) if weighted else (0,), device=logits.device, dtype=torch.float32),
        _distogram_snapshot_fake(logits, logit_axes),
        _distogram_snapshot_fake(labels, label_axes),
        _distogram_snapshot_fake(token_mask, mask_axes),
    )


_DISTOGRAM_BACKWARD_SCHEMA = (
    "(Tensor grad_out, Tensor logits, Tensor labels, Tensor token_mask, Tensor denominator, Tensor samples, "
    "int reduction_mode, bool need_logits, bool need_token_mask) "
    "-> (Tensor?, Tensor?)"
)


@torch.library.custom_op(
    "oops::_distogram_cross_entropy_compact_backward",
    mutates_args=(),
    device_types="cuda",
    schema=_DISTOGRAM_BACKWARD_SCHEMA,
)
def _distogram_cross_entropy_backward(
    grad_out: Tensor,
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    denominator: Tensor,
    samples: Tensor,
    reduction_mode: int,
    need_logits: bool,
    need_token_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    return generic._run_distogram_cross_entropy_backward(
        grad_out,
        logits,
        labels,
        token_mask,
        denominator,
        samples,
        reduction_mode,
        need_logits,
        need_token_mask,
    )


@torch.library.register_fake(_distogram_cross_entropy_backward)
def _distogram_cross_entropy_backward_fake(
    grad_out: Tensor,
    logits: Tensor,
    labels: Tensor,
    token_mask: Tensor,
    denominator: Tensor,
    samples: Tensor,
    reduction_mode: int,
    need_logits: bool,
    need_token_mask: bool,
) -> tuple[Tensor | None, Tensor | None]:
    del grad_out, labels, denominator, samples, reduction_mode
    return (
        torch.empty_like(logits, memory_format=torch.contiguous_format) if need_logits else None,
        torch.empty_like(token_mask, memory_format=torch.contiguous_format) if need_token_mask else None,
    )


def _distogram_cross_entropy_forward_setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, Tensor, float, int, bool, list[int], list[int], list[int]],
    output: _DistogramForwardResult,
) -> None:
    logits, labels, token_mask, _eps, reduction_mode, _output_float32, *_axes = inputs
    _loss, denominator, samples, saved_logits, saved_labels, saved_mask = output
    ctx.mark_non_differentiable(
        denominator,
        samples,
        *(saved for saved in (saved_logits, saved_labels, saved_mask) if saved is not None),
    )
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        logits if saved_logits is None else saved_logits,
        labels if saved_labels is None else saved_labels,
        token_mask if saved_mask is None else saved_mask,
        denominator,
        samples,
    )
    ctx.input_shapes = (
        logits.shape if saved_logits is not None else None,
        labels.shape if saved_labels is not None else None,
        token_mask.shape if saved_mask is not None else None,
    )
    ctx.reduction_mode = reduction_mode
    ctx.direct_backward = False


def _distogram_cross_entropy_forward_autograd_backward(
    ctx,
    grad_out: Tensor,
    grad_denominator: Tensor | None,
    grad_samples: Tensor | None,
    grad_saved_logits: Tensor | None,
    grad_saved_labels: Tensor | None,
    grad_saved_mask: Tensor | None,
) -> tuple[Tensor | None, None, Tensor | None, None, None, None, None, None, None]:
    del grad_denominator, grad_samples
    del grad_saved_logits, grad_saved_labels, grad_saved_mask
    logits, labels, token_mask, denominator, samples = ctx.saved_tensors
    logit_shape, label_shape, mask_shape = ctx.input_shapes
    if logit_shape is not None:
        logits = logits.expand(logit_shape)
    if label_shape is not None:
        labels = labels.expand(label_shape)
    if mask_shape is not None:
        token_mask = token_mask.expand(mask_shape)
    backward = (
        generic._run_distogram_cross_entropy_backward if ctx.direct_backward else _distogram_cross_entropy_backward
    )
    grad_logits, grad_token_mask = backward(
        grad_out,
        logits,
        labels,
        token_mask,
        denominator,
        samples,
        ctx.reduction_mode,
        ctx.needs_input_grad[0],
        ctx.needs_input_grad[2],
    )
    return grad_logits, None, grad_token_mask, None, None, None, None, None, None


torch.library.register_autograd(
    _distogram_cross_entropy_forward,
    _distogram_cross_entropy_forward_autograd_backward,
    setup_context=_distogram_cross_entropy_forward_setup_context,
)


class _EagerDistogramCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
        output = _run_distogram_forward(*inputs)
        _distogram_cross_entropy_forward_setup_context(ctx, inputs, output)
        ctx.direct_backward = True
        return output

    @staticmethod
    def backward(ctx, *gradients):
        return _distogram_cross_entropy_forward_autograd_backward(ctx, *gradients)


for _op in ("_distogram_cross_entropy_strided_forward", "_distogram_cross_entropy_compact_backward"):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)
