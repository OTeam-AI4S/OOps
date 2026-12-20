# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from torch import Tensor

from oops.runtime import (
    cuda_device_caps,
    cuda_device_context,
    is_compiling,
    require_native_matmul_precision_state,
    require_triton_dot_precision,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy
from oops.runtime.operands import _kernel_operand

from ..instructions import (
    _INSTRUCTION_FIELDS,
    TensorProductInstruction,
    _EncodedInstruction,
    _resolve_path,
    _TensorProductPath,
)
from . import instruction_kernel
from .coupling_schedule import _adjoint_block_size, _bucket_coupling_dim
from .instruction_schedule import InstructionTensorProductConfig, InstructionTensorProductProblem
from .profiles import resolve_instruction_schedule


def _require_instruction_precision(dtype: torch.dtype, input_precision: str, native_matmul_state: int) -> None:
    if dtype == torch.float64:
        return
    require_native_matmul_precision_state("equivariant_tensor_product", native_matmul_state)
    require_triton_dot_precision("equivariant_tensor_product", dtype, None, input_precision)


@dataclass(slots=True)
class _InstructionPayload:
    cpu_words64: Tensor
    offsets: tuple[int, int, int, int, int]
    num_forward_tiles: int
    num_backward_tiles: int
    max_output_channels: int
    max_reduction: int
    atomic_grad_weights: bool
    weights_full_cover: bool
    common_path: tuple[int, ...]
    unused_weights: tuple[tuple[int, int, int, int], ...]
    block_out: int
    block_k: int
    block_dim: int
    cuda_cache: dict[torch.device, tuple[Tensor, torch.cuda.Stream | None]] = field(default_factory=dict)

    def packed_metadata(self) -> tuple[int, ...]:
        return (
            *self.offsets,
            self.num_forward_tiles,
            self.num_backward_tiles,
            self.max_output_channels,
            self.max_reduction,
            int(self.atomic_grad_weights),
            int(self.weights_full_cover),
            self.block_out,
            self.block_k,
            self.block_dim,
        )


def _weights_rectangles_state(
    active_paths: list[_TensorProductPath],
    weight_rows: int,
    weight_cols: int,
) -> tuple[bool, tuple[tuple[int, int, int, int], ...]]:
    # Weight rows can extend beyond the logical output. Visit the whole
    # physical matrix and retain only intervals no path will overwrite.
    boundaries = sorted(
        {0, weight_rows, *(p.output_start for p in active_paths), *(p.output_stop for p in active_paths)}
    )
    missing = []
    for lo, hi in zip(boundaries, boundaries[1:]):
        covered = sorted(
            (p.weight_start, p.weight_stop) for p in active_paths if p.output_start <= lo and hi <= p.output_stop
        )
        previous = 0
        for start, stop in covered:
            if start < previous:
                # Overlap requires atomics and a fully initialized gradient.
                return True, ()
            if previous < start:
                missing.append((lo, hi, previous, start))
            previous = stop
        if previous < weight_cols:
            missing.append((lo, hi, previous, weight_cols))
    return False, tuple(missing)


def _build_instruction_payload_from_paths(
    paths: tuple[_TensorProductPath, ...],
    output_channels: int,
    output_dim: int,
    weight_rows: int,
    weight_cols: int,
    config: InstructionTensorProductConfig,
) -> _InstructionPayload:
    block_out = config.block_out
    block_k = config.block_k
    block_dim = min(config.block_dim, _bucket_coupling_dim(output_dim))

    active_paths = [
        path for path in paths if path.channels_in > 0 and path.num_basis > 0 and path.output_stop > path.output_start
    ]
    max_output_channels = max([1, *(path.output_stop - path.output_start for path in active_paths)])
    max_reduction = max([1, *(path.channels_in * path.num_basis for path in active_paths)])
    max_path_dim_out = max([0, *(path.dim_out for path in active_paths)])
    weights_overlap, unused_weights = _weights_rectangles_state(active_paths, weight_rows, weight_cols)
    atomic_grad_weights = weights_overlap or (max_path_dim_out > block_dim)

    boundaries = sorted(
        {
            0,
            output_channels,
            *(path.output_start for path in active_paths),
            *(path.output_stop for path in active_paths),
        }
    )

    forward_tiles_list: list[int] = []
    forward_paths_list: list[int] = []
    num_forward_tiles = 0
    num_forward_paths = 0

    for run_start, run_stop in zip(boundaries, boundaries[1:]):
        if run_start >= run_stop:
            continue
        run_paths = [path for path in active_paths if path.output_start <= run_start and run_stop <= path.output_stop]
        for dim_start in range(0, output_dim, block_dim):
            tile_paths = [path for path in run_paths if path.dim_out > dim_start]
            path_begin = num_forward_paths
            for path in tile_paths:
                forward_paths_list.extend(
                    (
                        path.dim_in,
                        path.dim_out,
                        path.channels_in,
                        path.num_basis,
                        path.input_start,
                        path.basis_start,
                        path.weight_start,
                    )
                )
                num_forward_paths += 1
            path_end = num_forward_paths
            for channel_start in range(run_start, run_stop, block_out):
                forward_tiles_list.extend((channel_start, run_stop, dim_start, path_begin, path_end))
                num_forward_tiles += 1

    backward_tiles_list: list[int] = []
    backward_paths_list: list[int] = []
    num_backward_tiles = 0

    for path_idx, path in enumerate(active_paths):
        backward_paths_list.extend(
            (
                path.dim_in,
                path.dim_out,
                path.channels_in,
                path.num_basis,
                path.input_start,
                path.basis_start,
                path.weight_start,
                path.output_start,
                path.output_stop,
            )
        )
        total_k = path.channels_in * path.num_basis
        for k_start in range(0, total_k, block_k):
            backward_tiles_list.extend((path_idx, k_start))
            num_backward_tiles += 1

    # The first seven fields are identical in the two descriptor formats.
    # A varying field keeps its device lookup, denoted by the sentinel -1.
    columns = (backward_paths_list[i::9] for i in range(9))
    common_path = tuple(col[0] if col and len(set(col)) == 1 else -1 for col in columns)
    with torch.inference_mode(False), torch.no_grad():
        forward_tiles_words = torch.tensor(forward_tiles_list, dtype=torch.int32, device="cpu")
        forward_paths_words = torch.tensor(forward_paths_list, dtype=torch.int32, device="cpu")
        backward_tiles_words = torch.tensor(backward_tiles_list, dtype=torch.int32, device="cpu")
        backward_paths_words = torch.tensor(backward_paths_list, dtype=torch.int32, device="cpu")

        offset_0 = 0
        offset_1 = offset_0 + forward_tiles_words.numel()
        offset_2 = offset_1 + forward_paths_words.numel()
        offset_3 = offset_2 + backward_tiles_words.numel()
        offset_4 = offset_3 + backward_paths_words.numel()
        padded_words = ((offset_4 + 1) // 2) * 2
        buffer32 = torch.zeros(padded_words, dtype=torch.int32, device="cpu")
        buffer32[offset_0:offset_1].copy_(forward_tiles_words)
        buffer32[offset_1:offset_2].copy_(forward_paths_words)
        buffer32[offset_2:offset_3].copy_(backward_tiles_words)
        buffer32[offset_3:offset_4].copy_(backward_paths_words)
        cpu_words64 = buffer32.view(torch.int64)

    return _InstructionPayload(
        cpu_words64=cpu_words64,
        offsets=(offset_0, offset_1, offset_2, offset_3, offset_4),
        num_forward_tiles=num_forward_tiles,
        num_backward_tiles=num_backward_tiles,
        max_output_channels=max_output_channels,
        max_reduction=max_reduction,
        atomic_grad_weights=atomic_grad_weights,
        weights_full_cover=not weights_overlap and not unused_weights,
        common_path=common_path,
        unused_weights=unused_weights,
        block_out=block_out,
        block_k=block_k,
        block_dim=block_dim,
    )


@lru_cache(maxsize=256)
def _cached_instruction_payload(
    feature_shape: tuple[int, int],
    basis_shape: tuple[int, int, int],
    weight_shape: tuple[int, int],
    output_channels: int,
    output_dim: int,
    encoded: tuple[_EncodedInstruction, ...],
    device: torch.device,
) -> _InstructionPayload:
    instructions = tuple(TensorProductInstruction(*values) for values in encoded)
    paths = tuple(
        _resolve_path(output_channels, feature_shape, basis_shape, weight_shape, instruction, 0)
        for instruction in instructions
    )
    active_paths = [
        path for path in paths if path.channels_in > 0 and path.num_basis > 0 and path.output_stop > path.output_start
    ]
    max_output_channels = max([1, *(path.output_stop - path.output_start for path in active_paths)])
    max_reduction = max([1, *(path.channels_in * path.num_basis for path in active_paths)])
    schedule = resolve_instruction_schedule(cuda_device_caps(device))
    config = schedule.select_config(
        InstructionTensorProductProblem(
            batches=1,
            num_tiles=1,
            max_output_channels=max_output_channels,
            max_reduction=max_reduction,
            shared_weights=False,
        )
    )
    return _build_instruction_payload_from_paths(
        paths,
        output_channels,
        output_dim,
        weight_shape[0],
        weight_shape[1],
        config,
    )


def resolve_instruction_payload(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    instructions: Sequence[TensorProductInstruction],
    output_channels: int,
    output_dim: int,
) -> _InstructionPayload:
    feature_shape = (int(features.shape[-2]), int(features.shape[-1]))
    basis_shape = (int(basis.shape[-3]), int(basis.shape[-2]), int(basis.shape[-1]))
    weight_shape = (int(weights.shape[-2]), int(weights.shape[-1]))
    instruction_tuple = tuple(instructions)
    if not is_compiling() and all(type(item) is TensorProductInstruction for item in instruction_tuple):
        fields = tuple(
            tuple(getattr(item, field_name) for field_name in _INSTRUCTION_FIELDS) for item in instruction_tuple
        )
        if all(val is None or type(val) is int for row in fields for val in row):
            return _cached_instruction_payload(
                feature_shape,
                basis_shape,
                weight_shape,
                int(output_channels),
                int(output_dim),
                fields,  # type: ignore[arg-type]
                features.device,
            )

    paths = tuple(
        _resolve_path(output_channels, feature_shape, basis_shape, weight_shape, item, 0) for item in instruction_tuple
    )
    active_paths = [
        path for path in paths if path.channels_in > 0 and path.num_basis > 0 and path.output_stop > path.output_start
    ]
    max_output_channels = max([1, *(path.output_stop - path.output_start for path in active_paths)])
    max_reduction = max([1, *(path.channels_in * path.num_basis for path in active_paths)])
    schedule = resolve_instruction_schedule(cuda_device_caps(features.device))
    config = schedule.select_config(
        InstructionTensorProductProblem(
            batches=1,
            num_tiles=1,
            max_output_channels=max_output_channels,
            max_reduction=max_reduction,
            shared_weights=False,
        )
    )
    return _build_instruction_payload_from_paths(
        paths,
        int(output_channels),
        int(output_dim),
        weight_shape[0],
        weight_shape[1],
        config,
    )


def device_instruction_words(payload: _InstructionPayload, anchor: Tensor) -> Tensor:
    device = anchor.device
    if needs_capture_safe_copy(anchor):
        return copy_cpu_geometry_to_cuda(payload.cpu_words64, device).view(torch.int32)

    entry = payload.cuda_cache.get(device)
    if entry is not None:
        words, creator = entry
        if creator is None:
            return words
        with cuda_device_context(device):
            stream = torch.cuda.current_stream(device)
            if stream != creator:
                stream.wait_stream(creator)
            payload.cuda_cache[device] = (words, None)
            return words

    with cuda_device_context(device), torch.inference_mode(False), torch.no_grad():
        stream = torch.cuda.current_stream(device)
        words = payload.cpu_words64.to(device=device, memory_format=torch.contiguous_format).view(torch.int32)
        payload.cuda_cache[device] = (words, stream)
        return words


def _run_forward(
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    payload_words: Tensor,
    payload: _InstructionPayload,
    output_channels: int,
    output_dim: int,
    input_precision: str,
    native_matmul_state: int,
    *,
    verify_precision: bool = True,
) -> Tensor:
    with cuda_device_context(features.device):
        if verify_precision:
            _require_instruction_precision(features.dtype, input_precision, native_matmul_state)

        batches = features.shape[0]
        if batches == 0 or output_channels == 0 or output_dim == 0 or payload.num_forward_tiles == 0:
            return features.new_zeros((batches, output_channels, output_dim))

        output = features.new_empty((batches, output_channels, output_dim))
        offset_0, offset_1, offset_2, _offset_3, _offset_4 = payload.offsets
        forward_tiles = payload_words[offset_0:offset_1]
        forward_paths = payload_words[offset_1:offset_2]

        schedule = resolve_instruction_schedule(cuda_device_caps(features.device))
        launch = schedule.resolve(
            InstructionTensorProductProblem(
                batches=batches,
                num_tiles=payload.num_forward_tiles,
                max_output_channels=payload.max_output_channels,
                max_reduction=payload.max_reduction,
                shared_weights=False,
            ),
            input_precision,
        )

        instruction_kernel._instruction_forward[launch.grid](
            features,
            basis,
            weights,
            forward_tiles,
            forward_paths,
            output,
            batches,
            payload.num_forward_tiles,
            output_dim,
            *features.stride(),
            *basis.stride(),
            *weights.stride(),
            output.stride(0),
            output.stride(1),
            DOUBLE=(features.dtype == torch.float64),
            NEGATE_FEATURES=features.is_neg(),
            NEGATE_BASIS=basis.is_neg(),
            NEGATE_WEIGHTS=weights.is_neg(),
            INPUT_PRECISION=launch.input_precision,
            BLOCK_OUT=payload.block_out,
            COMMON_PATH=payload.common_path,
            BLOCK_K=payload.block_k,
            BLOCK_DIM=payload.block_dim,
            num_warps=launch.config.num_warps,
        )
        return output


def _run_backward(
    upstream: Tensor,
    features: Tensor,
    basis: Tensor,
    weights: Tensor,
    payload_words: Tensor,
    payload: _InstructionPayload,
    input_precision: str,
    native_matmul_state: int,
    *,
    reduce_batch: tuple[bool, bool, bool],
    need_features: bool,
    need_basis: bool,
    need_weights: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    with cuda_device_context(features.device):
        _require_instruction_precision(features.dtype, input_precision, native_matmul_state)
        if not (need_features or need_basis or need_weights):
            return None, None, None

        batches = upstream.shape[0]
        dtype = features.dtype
        double = dtype == torch.float64
        work_dtype = torch.float64 if double else torch.float32
        device = features.device

        feat_broadcast, basis_broadcast, weights_broadcast = reduce_batch

        feat_tail = features.shape[1:]
        basis_tail = basis.shape[1:]
        weights_tail = weights.shape[1:]

        if batches == 0 or payload.num_backward_tiles == 0:
            grad_features = (
                torch.zeros((1 if feat_broadcast else batches, *feat_tail), dtype=dtype, device=device)
                if need_features
                else None
            )
            grad_basis = (
                torch.zeros((1 if basis_broadcast else batches, *basis_tail), dtype=dtype, device=device)
                if need_basis
                else None
            )
            grad_weights = (
                torch.zeros((1 if weights_broadcast else batches, *weights_tail), dtype=dtype, device=device)
                if need_weights
                else None
            )
            return grad_features, grad_basis, grad_weights

        if need_features:
            feat_rows = 1 if feat_broadcast else batches
            grad_feat_buffer = torch.zeros((feat_rows, *feat_tail), dtype=work_dtype, device=device)
            grad_feat_batch_stride = 0 if feat_broadcast else grad_feat_buffer.stride(0)
            grad_feat_channel_stride = grad_feat_buffer.stride(1)
        else:
            grad_feat_buffer = features
            grad_feat_batch_stride = 0
            grad_feat_channel_stride = 0

        if need_basis:
            basis_rows = 1 if basis_broadcast else batches
            grad_basis_buffer = torch.zeros((basis_rows, *basis_tail), dtype=work_dtype, device=device)
            grad_basis_batch_stride = 0 if basis_broadcast else grad_basis_buffer.stride(0)
            grad_basis_in_stride = grad_basis_buffer.stride(1)
            grad_basis_f_stride = grad_basis_buffer.stride(2)
        else:
            grad_basis_buffer = basis
            grad_basis_batch_stride = 0
            grad_basis_in_stride = 0
            grad_basis_f_stride = 0

        atomic_grad_weights = weights_broadcast or payload.atomic_grad_weights
        if need_weights:
            weight_rows = 1 if weights_broadcast else batches
            grad_weight_dtype = work_dtype if (atomic_grad_weights and dtype != work_dtype) else dtype
            if atomic_grad_weights:
                grad_weight_buffer = torch.zeros((weight_rows, *weights_tail), dtype=grad_weight_dtype, device=device)
            else:
                grad_weight_buffer = torch.empty((weight_rows, *weights_tail), dtype=grad_weight_dtype, device=device)
                for lo, hi, begin, end in payload.unused_weights:
                    grad_weight_buffer[:, lo:hi, begin:end].zero_()
            grad_weight_batch_stride = 0 if weights_broadcast else grad_weight_buffer.stride(0)
            grad_weight_out_stride = grad_weight_buffer.stride(1)
        else:
            grad_weight_buffer = weights
            grad_weight_dtype = dtype
            grad_weight_batch_stride = 0
            grad_weight_out_stride = 0

        # Offsets index packed words even when saved tensor hooks restore a strided view.
        payload_words = _kernel_operand(payload_words)
        _offset_0, _offset_1, offset_2, offset_3, offset_4 = payload.offsets
        backward_tiles = payload_words[offset_2:offset_3]
        backward_paths = payload_words[offset_3:offset_4]

        schedule = resolve_instruction_schedule(cuda_device_caps(device))
        launch = schedule.resolve(
            InstructionTensorProductProblem(
                batches=batches,
                num_tiles=payload.num_backward_tiles,
                max_output_channels=payload.max_output_channels,
                max_reduction=payload.max_reduction,
                shared_weights=weights_broadcast,
            ),
            input_precision,
        )

        instruction_kernel._instruction_backward[launch.grid](
            upstream,
            features,
            basis,
            weights,
            backward_tiles,
            backward_paths,
            grad_feat_buffer,
            grad_basis_buffer,
            grad_weight_buffer,
            batches,
            payload.num_backward_tiles,
            *upstream.stride(),
            *features.stride(),
            *basis.stride(),
            *weights.stride(),
            grad_feat_batch_stride,
            grad_feat_channel_stride,
            grad_basis_batch_stride,
            grad_basis_in_stride,
            grad_basis_f_stride,
            grad_weight_batch_stride,
            grad_weight_out_stride,
            DOUBLE=double,
            NEGATE_UPSTREAM=upstream.is_neg(),
            NEGATE_FEATURES=features.is_neg(),
            NEGATE_BASIS=basis.is_neg(),
            NEGATE_WEIGHTS=weights.is_neg(),
            NEED_FEATURES=need_features,
            NEED_BASIS=need_basis,
            NEED_WEIGHTS=need_weights,
            ATOMIC_GRAD_WEIGHTS=atomic_grad_weights,
            INPUT_PRECISION=launch.input_precision,
            BLOCK_OUT=launch.config.block_out,
            COMMON_PATH=payload.common_path,
            BLOCK_K=payload.block_k,
            BLOCK_DIM=_adjoint_block_size(payload.block_dim, input_precision),
            num_warps=launch.config.num_warps,
        )

        grad_features = (
            (grad_feat_buffer.to(dtype) if work_dtype != dtype else grad_feat_buffer) if need_features else None
        )
        grad_basis = (grad_basis_buffer.to(dtype) if work_dtype != dtype else grad_basis_buffer) if need_basis else None
        grad_weights = (
            (grad_weight_buffer.to(dtype) if grad_weight_dtype != dtype else grad_weight_buffer)
            if need_weights
            else None
        )
        return grad_features, grad_basis, grad_weights
