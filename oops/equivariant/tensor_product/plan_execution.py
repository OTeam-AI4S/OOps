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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

from oops.runtime import (
    broadcast_shapes,
    cuda_device_caps,
    cuda_device_context,
    forward_mode_active,
    functorch_transforms_active,
    is_compiling,
    is_tracing,
    prepare_cuda_autocast_operands,
    require_same_device,
    require_shape,
    unsupported,
)
from oops.runtime.capture import copy_cpu_geometry_to_cuda, needs_capture_safe_copy

from ..coefficients import cpu_coupling_tensor
from .autocast import _cpu_autocast_dtype
from .layout import _check_common_tensor_properties
from .native import _tensor_product_plan_native
from .triton.coupling_schedule import _bucket_coupling_dim
from .triton.dense_generic import _dense_precision
from .triton.plan_generic import MODE_TO_CODE
from .triton.plan_ops import (
    _register_plan_token,
    supports_tensor_product_plan,
    triton_tensor_product_plan_compiled,
    triton_tensor_product_plan_eager,
)
from .triton.plan_schedule import TensorProductPlanProblem
from .triton.profiles import resolve_plan_schedule

if TYPE_CHECKING:
    from .plan import TensorProductPlan


@dataclass(slots=True)
class _TensorProductPlanPayload:
    cpu_words64: Tensor
    offsets: tuple[int, int, int, int, int, int]
    num_forward_tiles: int
    num_backward_tiles: int
    single_mode: int
    has_dense_mode: bool
    block_channels_forward: int
    block_left_channels_backward: int
    max_left_dim: int
    max_right_dim: int
    max_output_dim: int
    has_zero_weighted_slice: bool
    cuda_cache: dict[torch.device, tuple[Tensor, torch.cuda.Stream | None]] = field(default_factory=dict)

    def packed_offsets(self, plan: TensorProductPlan) -> tuple[int, ...]:
        return (
            *self.offsets,
            self.num_backward_tiles,
            int(plan.irreps_in1.dim),
            int(plan.irreps_in2.dim),
            int(plan.weight_numel),
            int(self.has_zero_weighted_slice),
            self.block_left_channels_backward,
            self.max_left_dim,
            self.max_right_dim,
        )


class TensorProductPlanCache:
    __slots__ = ("_payloads", "_left_slices", "_right_slices", "_output_slices", "_has_dense_mode")

    def __init__(self, plan: TensorProductPlan) -> None:
        self._payloads: dict[tuple[torch.dtype, int], _TensorProductPlanPayload] = {}
        self._left_slices = tuple(plan.irreps_in1.slices())
        self._right_slices = tuple(plan.irreps_in2.slices())
        self._output_slices = tuple(plan.irreps_out.slices())
        self._has_dense_mode = any(
            instruction.path_weight != 0.0
            and 0 not in instruction.path_shape
            and instruction.connection_mode in ("uvw", "uuw")
            for instruction in plan.instructions
        )

    def resolve_payload(
        self,
        plan: TensorProductPlan,
        dtype: torch.dtype,
        device: torch.device,
    ) -> _TensorProductPlanPayload:
        schedule = resolve_plan_schedule(cuda_device_caps(device))
        config = schedule.select_config(
            TensorProductPlanProblem(
                batches=1,
                num_tiles=1,
                max_dim=1,
                has_dense_mode=self._has_dense_mode,
                shared_weights=False,
            )
        )
        block_channels = config.block_channels
        key = (dtype, block_channels)
        payload = self._payloads.get(key)
        if payload is None:
            payload = _build_plan_payload(
                plan,
                dtype,
                block_channels,
                self._left_slices,
                self._right_slices,
                self._output_slices,
            )
            if not is_compiling():
                self._payloads[key] = payload
        return payload


def _build_plan_payload(
    plan: TensorProductPlan,
    dtype: torch.dtype,
    block_channels: int,
    left_slices: tuple[slice, ...],
    right_slices: tuple[slice, ...],
    output_slices: tuple[slice, ...],
) -> _TensorProductPlanPayload:
    active_paths = [
        instruction
        for instruction in plan.instructions
        if instruction.path_weight != 0.0 and 0 not in instruction.path_shape
    ]
    has_zero_weighted_slice = any(
        instruction.has_weight and instruction.path_weight == 0.0 and 0 not in instruction.path_shape
        for instruction in plan.instructions
    )
    max_left_dim = max([0, *(plan.irreps_in1[path.i_in1].ir.dim for path in active_paths)])
    max_right_dim = max([0, *(plan.irreps_in2[path.i_in2].ir.dim for path in active_paths)])
    max_output_dim = max([0, *(plan.irreps_out[path.i_out].ir.dim for path in active_paths)])

    modes = {MODE_TO_CODE[path.connection_mode] for path in active_paths}
    single_mode = next(iter(modes)) if len(modes) == 1 else -1
    has_dense_mode = any(path.connection_mode in ("uvw", "uuw") for path in active_paths)
    block_channels_forward = block_channels
    block_left_channels_backward = block_channels
    block_output_dim = 16 if (has_dense_mode or max_output_dim > 8) else _bucket_coupling_dim(max(1, max_output_dim))
    coeff_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    coeff_scale = 2 if dtype == torch.float64 else 1

    with torch.inference_mode(False), torch.no_grad():
        coefficients_map: dict[tuple[int, int, int, float], int] = {}
        coefficients_chunks: list[Tensor] = []
        coefficients_cursor = 0
        for path in active_paths:
            degree_left = plan.irreps_in1[path.i_in1].ir.l
            degree_right = plan.irreps_in2[path.i_in2].ir.l
            degree_output = plan.irreps_out[path.i_out].ir.l
            key = (degree_left, degree_right, degree_output, float(path.path_weight))
            if key not in coefficients_map:
                block = cpu_coupling_tensor(degree_left, degree_right, degree_output, dtype=dtype)
                scaled_block = block.to(coeff_dtype).reshape(-1) * float(path.path_weight)
                coefficients_map[key] = coefficients_cursor
                coefficients_chunks.append(scaled_block)
                coefficients_cursor += scaled_block.numel()

        packed_coefficients = (
            torch.cat(coefficients_chunks) if coefficients_chunks else torch.zeros(0, dtype=coeff_dtype, device="cpu")
        )

        forward_sorted = sorted(active_paths, key=lambda path: (path.i_out, path.i_in1, path.i_in2))
        forward_paths_list: list[int] = []
        output_ranges: dict[int, list[int]] = {}
        for index, path in enumerate(forward_sorted):
            left_channels, left_irrep = plan.irreps_in1[path.i_in1]
            right_channels, right_irrep = plan.irreps_in2[path.i_in2]
            output_irrep = plan.irreps_out[path.i_out].ir
            coefficients_offset = coefficients_map[
                (left_irrep.l, right_irrep.l, output_irrep.l, float(path.path_weight))
            ]
            weight_offset = path.weight_slice.start if (path.has_weight and path.weight_slice is not None) else -1
            forward_paths_list.extend(
                (
                    left_slices[path.i_in1].start,
                    left_channels,
                    left_irrep.dim,
                    right_slices[path.i_in2].start,
                    right_channels,
                    right_irrep.dim,
                    coefficients_offset,
                    weight_offset,
                    MODE_TO_CODE[path.connection_mode],
                )
            )
            span = output_ranges.get(path.i_out)
            if span is None:
                output_ranges[path.i_out] = [index, index + 1]
            else:
                span[1] = index + 1

        forward_tiles_list: list[int] = []
        num_forward_tiles = 0
        for output_index, (output_channels, output_irrep) in enumerate(plan.irreps_out):
            if output_channels == 0 or output_irrep.dim == 0:
                continue
            path_begin, path_end = output_ranges.get(output_index, [0, 0])
            output_start = output_slices[output_index].start
            for channel_start in range(0, output_channels, block_channels_forward):
                for dim_start in range(0, output_irrep.dim, block_output_dim):
                    forward_tiles_list.extend(
                        (
                            output_start,
                            channel_start,
                            output_channels,
                            dim_start,
                            output_irrep.dim,
                            path_begin,
                            path_end,
                        )
                    )
                    num_forward_tiles += 1

        backward_sorted = sorted(active_paths, key=lambda path: (path.i_in1, path.i_out, path.i_in2))
        backward_paths_list: list[int] = []
        left_ranges: dict[int, list[int]] = {}
        for index, path in enumerate(backward_sorted):
            left_channels, left_irrep = plan.irreps_in1[path.i_in1]
            right_channels, right_irrep = plan.irreps_in2[path.i_in2]
            output_channels, output_irrep = plan.irreps_out[path.i_out]
            coefficients_offset = coefficients_map[
                (left_irrep.l, right_irrep.l, output_irrep.l, float(path.path_weight))
            ]
            weight_offset = path.weight_slice.start if (path.has_weight and path.weight_slice is not None) else -1
            backward_paths_list.extend(
                (
                    left_slices[path.i_in1].start,
                    left_channels,
                    left_irrep.dim,
                    right_slices[path.i_in2].start,
                    right_channels,
                    right_irrep.dim,
                    output_slices[path.i_out].start,
                    output_channels,
                    output_irrep.dim,
                    coefficients_offset,
                    weight_offset,
                    MODE_TO_CODE[path.connection_mode],
                )
            )
            span = left_ranges.get(path.i_in1)
            if span is None:
                left_ranges[path.i_in1] = [index, index + 1]
            else:
                span[1] = index + 1

        backward_tiles_list: list[int] = []
        num_backward_tiles = 0
        for left_index, (left_channels, left_irrep) in enumerate(plan.irreps_in1):
            if left_channels == 0 or left_irrep.dim == 0:
                continue
            path_begin, path_end = left_ranges.get(left_index, [0, 0])
            left_start = left_slices[left_index].start
            for channel_start in range(0, left_channels, block_left_channels_backward):
                backward_tiles_list.extend(
                    (left_start, channel_start, left_channels, left_irrep.dim, path_begin, path_end)
                )
                num_backward_tiles += 1

        forward_tiles_words = torch.tensor(forward_tiles_list, dtype=torch.int32, device="cpu")
        forward_paths_words = torch.tensor(forward_paths_list, dtype=torch.int32, device="cpu")
        backward_tiles_words = torch.tensor(backward_tiles_list, dtype=torch.int32, device="cpu")
        backward_paths_words = torch.tensor(backward_paths_list, dtype=torch.int32, device="cpu")
        coefficients_words = packed_coefficients.contiguous().view(torch.int32)
        assert coefficients_words.numel() == packed_coefficients.numel() * coeff_scale

        offset_0 = 0
        offset_1 = offset_0 + forward_tiles_words.numel()
        offset_2 = offset_1 + forward_paths_words.numel()
        offset_3 = offset_2 + backward_tiles_words.numel()
        raw_offset_4 = offset_3 + backward_paths_words.numel()
        # Keep coefficient storage 8-byte aligned so float64 views are valid.
        offset_4 = ((raw_offset_4 + 1) // 2) * 2
        offset_5 = offset_4 + coefficients_words.numel()
        padded_words = ((offset_5 + 1) // 2) * 2
        buffer32 = torch.zeros(padded_words, dtype=torch.int32, device="cpu")
        buffer32[offset_0:offset_1].copy_(forward_tiles_words)
        buffer32[offset_1:offset_2].copy_(forward_paths_words)
        buffer32[offset_2:offset_3].copy_(backward_tiles_words)
        buffer32[offset_3:raw_offset_4].copy_(backward_paths_words)
        buffer32[offset_4:offset_5].copy_(coefficients_words)
        cpu_words64 = buffer32.view(torch.int64)

    return _TensorProductPlanPayload(
        cpu_words64=cpu_words64,
        offsets=(offset_0, offset_1, offset_2, offset_3, offset_4, offset_5),
        num_forward_tiles=num_forward_tiles,
        num_backward_tiles=num_backward_tiles,
        single_mode=single_mode,
        has_dense_mode=has_dense_mode,
        block_channels_forward=block_channels_forward,
        block_left_channels_backward=block_left_channels_backward,
        max_left_dim=max_left_dim,
        max_right_dim=max_right_dim,
        max_output_dim=max_output_dim,
        has_zero_weighted_slice=has_zero_weighted_slice,
    )


def _resolve_plan_cache(plan: TensorProductPlan) -> TensorProductPlanCache:
    cache: TensorProductPlanCache | None = plan._execution_cache  # type: ignore[assignment]
    if cache is None:
        cache = TensorProductPlanCache(plan)
        object.__setattr__(plan, "_execution_cache", cache)
    return cache


@torch.compiler.assume_constant_result
def _compiled_plan_metadata(
    plan: TensorProductPlan,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[int, Tensor, tuple[int, ...], int, int, bool, int, int]:
    cache = _resolve_plan_cache(plan)
    payload = cache.resolve_payload(plan, dtype, device)
    key = (dtype, payload.block_channels_forward)
    if key not in cache._payloads:
        cache._payloads[key] = payload
    return (
        _register_plan_token(plan),
        payload.cpu_words64,
        payload.packed_offsets(plan),
        payload.num_forward_tiles,
        payload.single_mode,
        payload.has_dense_mode,
        payload.block_channels_forward,
        payload.max_output_dim,
    )


def _device_payload_words(payload: _TensorProductPlanPayload, anchor: Tensor) -> Tensor:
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


def _execute_tensor_product_plan(
    plan: TensorProductPlan,
    left: Tensor,
    right: Tensor,
    weights: Tensor | None = None,
) -> Tensor:
    weight_numel = int(plan.weight_numel)
    left_total_dim = int(plan.irreps_in1.dim)
    right_total_dim = int(plan.irreps_in2.dim)
    output_total_dim = int(plan.irreps_out.dim)
    if weight_numel > 0 and weights is None:
        raise ValueError("TensorProductPlan requires weights when weight_numel > 0")
    operands = (left, right) if weights is None else (left, right, weights)
    require_same_device("TensorProductPlan", *operands)
    prepared = prepare_cuda_autocast_operands(left, operands)
    _check_common_tensor_properties(*prepared)
    cpu_dtype = _cpu_autocast_dtype(left)
    if cpu_dtype is not None and left.dtype != torch.float64:
        prepared = tuple(value.to(cpu_dtype) for value in prepared)
    left, right = prepared[:2]
    weights = None if weights is None else prepared[2]

    require_shape(
        left.ndim >= 1 and left.shape[-1] == left_total_dim,
        "left last dimension must match irreps_in1.dim",
    )
    require_shape(
        right.ndim >= 1 and right.shape[-1] == right_total_dim,
        "right last dimension must match irreps_in2.dim",
    )
    if weights is not None:
        require_shape(
            weights.ndim >= 1 and weights.shape[-1] == weight_numel,
            "weights last dimension must match plan.weight_numel",
        )

    active_operands = (left, right) if weights is None else (left, right, weights)
    tracing = is_tracing(*active_operands)
    symbolic = tracing and any(has_free_unbacked_symbols(operand) for operand in active_operands)
    prefixes = tuple(operand.shape[:-1] for operand in active_operands)
    leading = broadcast_shapes(*prefixes, symbolic=symbolic) if symbolic else tuple(torch.broadcast_shapes(*prefixes))

    if left.is_cuda:
        if not supports_tensor_product_plan(left, right, weights):
            raise unsupported(
                "TensorProductPlan",
                "requires strided CUDA float16, bfloat16, float32, or float64 tensors",
                dtype=left.dtype,
            )
        if not symbolic and not functorch_transforms_active() and not forward_mode_active(*active_operands):
            resolved_precision = _dense_precision(left)
            if resolved_precision is None:
                raise unsupported(
                    "TensorProductPlan",
                    "requires CUDA float16, bfloat16, float32, or float64 tensors",
                    dtype=left.dtype,
                )
            input_precision, native_matmul_state = resolved_precision
            if tracing:
                (
                    plan_token,
                    cpu_words64,
                    packed_offsets,
                    num_forward_tiles,
                    single_mode,
                    has_dense_mode,
                    block_channels_forward,
                    max_output_dim,
                ) = _compiled_plan_metadata(plan, left.dtype, left.device)
                return triton_tensor_product_plan_compiled(
                    left,
                    right,
                    weights,
                    plan_token=plan_token,
                    cpu_words64=cpu_words64,
                    packed_offsets=packed_offsets,
                    num_forward_tiles=num_forward_tiles,
                    output_total_dim=output_total_dim,
                    single_mode=single_mode,
                    has_dense_mode=has_dense_mode,
                    block_channels=block_channels_forward,
                    max_output_dim=max_output_dim,
                    input_precision=input_precision,
                    native_matmul_state=native_matmul_state,
                    leading=leading,
                )
            cache = _resolve_plan_cache(plan)
            payload = cache.resolve_payload(plan, left.dtype, left.device)
            payload_words = _device_payload_words(payload, left)
            return triton_tensor_product_plan_eager(
                plan,
                left,
                right,
                weights,
                payload=payload,
                payload_words=payload_words,
                input_precision=input_precision,
                native_matmul_state=native_matmul_state,
                leading=leading,
            )

    return _tensor_product_plan_native(plan, left, right, weights, leading, symbolic=symbolic)
