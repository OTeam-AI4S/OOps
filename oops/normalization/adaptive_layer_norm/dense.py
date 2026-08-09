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

from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    cuda_autocast_target_dtype,
    empty_contiguous,
    is_compiling,
    is_external_fake,
    needs_grad,
    plain_tensor_call,
    require_no_forward_mode,
    require_same_device,
    require_shape_match,
    require_strided,
    unsupported,
)

from .compact_ops import _compact_forward, _EagerCompactAdaptiveLayerNorm
from .layout import _prepare_adaptive_layer_norm_operands
from .triton import (
    _adaptive_layer_norm_forward,
    _resolve_adaptive_layer_norm_precisions,
    bind_adaptive_layer_norm,
    triton_adaptive_layer_norm,
)


def _adaptive_layer_norm_dense(
    input: Tensor,
    conditioning: Tensor,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
    input_norm_eps: float,
    conditioning_norm_eps: float,
) -> Tensor:
    if min(input.ndim, conditioning.ndim) < 2 and not (input.ndim == conditioning.ndim == 1):
        raise unsupported(
            "adaptive_layer_norm",
            "requires feature vectors or inputs with matching leading dimensions",
            input_shape=tuple(input.shape),
            conditioning_shape=tuple(conditioning.shape),
        )

    hidden_size = input.shape[-1]
    conditioning_size = conditioning.shape[-1]
    _check_shapes(
        hidden_size,
        conditioning_size,
        conditioning_projection_weight,
        conditioning_scale_bias,
        conditioning_norm_weight,
    )

    operands = (input, conditioning, conditioning_projection_weight, conditioning_scale_bias, conditioning_norm_weight)
    compute_dtype = _validate_dtype(operands)
    input_precision, native_matmul_state = _resolve_adaptive_layer_norm_precisions(compute_dtype)
    compiling = is_compiling()
    external_fake = not compiling and is_external_fake(input)
    training = needs_grad(*operands)
    binding = bind_adaptive_layer_norm(
        input,
        conditioning,
        compute_dtype,
        input_precision,
        compiling=compiling,
        external_fake=external_fake,
    )
    if binding is None:
        raise unsupported(
            "adaptive_layer_norm",
            "requires CUDA operands with exact leading dimensions or one unit conditioning "
            "sample axis, launchable "
            "normalization widths and forward tiles, and launchable backward tiles for training",
            device=input.device,
            input_dtype=input.dtype,
            input_shape=tuple(input.shape),
            conditioning_shape=tuple(conditioning.shape),
            conditioning_device=conditioning.device,
        )

    if statically_known_true(input.numel() == 0):
        return _empty_output(operands, compute_dtype, input_precision, native_matmul_state, compiling)

    deferred_dtype = None
    if (compiling or external_fake) and not statically_known_true(input.numel() > 0):
        deferred_dtype = compute_dtype
    else:
        operands = _prepare_adaptive_layer_norm_operands(*operands, compute_dtype, tracing=compiling or external_fake)
    input, conditioning, conditioning_projection_weight, conditioning_scale_bias, conditioning_norm_weight = operands

    if training or compiling or external_fake:
        args = (
            *operands,
            float(input_norm_eps),
            float(conditioning_norm_eps),
            input_precision,
            native_matmul_state,
        )
        if training:
            if plain_tensor_call(*operands):
                return _EagerCompactAdaptiveLayerNorm.apply(*args, binding)
            needs = [value is not None and value.requires_grad for value in operands]
            return _compact_forward(*args, compiling, needs, deferred_dtype)[0]
        return _adaptive_layer_norm_forward(*args, compiling, deferred_dtype)
    return triton_adaptive_layer_norm(
        *operands,
        input_norm_eps,
        conditioning_norm_eps,
        input_precision,
        binding=binding,
    )


def _empty_output(operands, dtype, precision, native_state, compiling):
    if not needs_grad(*operands):
        return empty_contiguous(operands[0].shape, device=operands[0].device, dtype=dtype)
    needs = [value is not None and value.requires_grad for value in operands]
    # Empty activations use the same adjoint boundary without saving normalization rows.
    return _compact_forward(*operands, 0.0, 0.0, precision, native_state, compiling, needs, dtype)[0]


def _validate_dtype(operands):
    input, *others = operands
    require_no_forward_mode("adaptive_layer_norm", *operands)
    require_same_device("adaptive_layer_norm", input, *others)
    require_strided("adaptive_layer_norm", *operands)
    if input.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "adaptive_layer_norm",
            "requires a float16, bfloat16, or float32 activation",
            input_dtype=input.dtype,
        )
    autocast_dtype = cuda_autocast_target_dtype(input)
    operand_dtypes = tuple(operand.dtype for operand in operands if operand is not None)
    compatible = (
        all(dtype == input.dtype for dtype in operand_dtypes)
        if autocast_dtype is None
        else all(dtype in STANDARD_FLOAT_DTYPES for dtype in operand_dtypes)
    )
    if not compatible:
        raise unsupported(
            "adaptive_layer_norm",
            "requires every operand in one dtype outside CUDA float16/bfloat16 autocast; "
            "inside autocast its target dtype governs every operand and the output",
            input_dtype=input.dtype,
            operand_dtypes=operand_dtypes,
        )
    return autocast_dtype or input.dtype


def _check_shapes(
    hidden_size: int,
    conditioning_size: int,
    conditioning_projection_weight: Tensor,
    conditioning_scale_bias: Tensor,
    conditioning_norm_weight: Tensor | None,
) -> None:
    require_shape_match(
        conditioning_scale_bias.shape, (hidden_size,), "conditioning_scale_bias must match activation width"
    )
    require_shape_match(
        conditioning_projection_weight.shape,
        (2 * hidden_size, conditioning_size),
        "conditioning_projection_weight must match the activation and conditioning widths",
    )
    if conditioning_norm_weight is not None:
        require_shape_match(
            conditioning_norm_weight.shape,
            (conditioning_size,),
            "conditioning_norm_weight must match conditioning width",
        )
