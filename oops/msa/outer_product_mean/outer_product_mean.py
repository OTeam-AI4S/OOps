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
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    empty_with_dependencies,
    require_no_forward_mode,
    require_same_device,
    require_shape_match,
    require_strided,
    unsupported,
)

from .dense import _dispatch_outer_product_mean
from .layout import (
    _compact_projection_operand,
    _compact_work_operand,
    _dense_output_live,
    _prepare_projection_operands,
    _require_projection_shapes,
    _resolve_projection_dtype,
)


def outer_product_mean(
    msa: Tensor | NestedTensor,
    msa_mask: Tensor | NestedTensor | None = None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    left_weight: Tensor,
    right_weight: Tensor,
    output_weight: Tensor,
    left_bias: Tensor | None = None,
    right_bias: Tensor | None = None,
    output_bias: Tensor | None = None,
    msa_norm_eps: float = 1e-5,
    denominator_eps: float = 1e-3,
    divide_before_projection: bool = True,
    clamp_denominator: bool = False,
    outer_dtype: torch.dtype | None = None,
) -> Tensor | NestedTensor:
    r"""Apply an outer-product mean update to an MSA representation.

    MSA sequences are reduced to square pair features, with configurable projection
    bias and denominator conventions for AF2/AF3-style blocks.

    Args:
        msa: Dense ``(B, S, N, C)`` features or DanLing ``NestedTensor`` elements
            ``(*static_prefix, S_i, N_i, C)`` with explicit S/N ragged axes, or
            N-ragged elements with one static S across the batch.
        msa_mask: Optional multiplicative mask ``(B, S, N)`` or matching nested
            elements. ``None`` uses unit weights; floating masks are differentiable.
        msa_norm_weight: Contiguous normalization scale ``(C,)`` on the MSA device.
        msa_norm_bias: Contiguous normalization bias ``(C,)`` on the MSA device.
        left_weight: Left projection matrix ``(H, C)``.
        right_weight: Right projection matrix ``(H, C)``.
        output_weight: Pair projection matrix ``(P, H * H)``.
        left_bias: Optional left projection bias ``(H,)``.
        right_bias: Optional right projection bias ``(H,)``.
        output_bias: Optional pair projection bias ``(P,)``.
        msa_norm_eps: Epsilon for MSA normalization.
        denominator_eps: Added to the pair count for post-projection division.
            A positive offset representable in FP32 avoids zero-count denominators.
        divide_before_projection: If ``True``, divide the outer product by the
            count clamped to at least one, then apply the output projection. If
            ``False``, apply the projection before denominator division.
        clamp_denominator: For post-projection division, clamp
            ``count + denominator_eps`` to at least one.
        outer_dtype: Outer-product dtype. ``None`` uses the prepared projection
            dtype; ``torch.float32`` keeps projected features in FP32 through the
            outer contraction.

    Returns:
        Pair updates ``(B, N, N, P)`` on the input device in the prepared output
        projection dtype. Nested elements have shape ``(*static_prefix, N_i, N_i, P)``. No residual
        addition is applied.

    Raises:
        ValueError: Shapes, devices, representations, or nested topologies disagree.
        OOpsUnsupportedError: Device, dtype, layout, normalization/contraction
            launch domain, or forward-mode differentiation is unsupported, or
            captured native matmul precision changes during the execution.

    Notes:
        CUDA float16, bfloat16, and float32 inputs are served. All operands share
        the MSA device. Projection weights/biases match the MSA dtype outside CUDA
        half autocast; autocast casts eligible floating projections to its target
        dtype and preserves master-parameter gradients. Normalization affine
        parameters may match the MSA dtype or use FP32. MSA values may be strided. Zero MSA depth preserves square
        pair shapes; zero token axes return empty pair axes. Zero output channels
        preserve the pair axes and return an empty feature axis.
        Zero MSA channels leave the left and right projection biases in place.
        A zero hidden width leaves an empty outer contraction. The output bias
        still follows the selected division convention.
        Nested results preserve static-prefix axes; their packed leading and
        prefix strides need not be contiguous. Nested CUDA Graph replay uses
        fixed input and mask topology. Warm up the kernels before capture.

        Normalization uses FP32 variance and affine arithmetic, then rounds
        to the projection dtype. Left/right projections round before mask
        multiplication. The pair count sums products of mask values over sequences
        in FP32. For pre-projection division, the outer sum in ``outer_dtype`` is
        divided in FP32 before casting the quotient to the output projection dtype.
        Dividing before or after a biased output projection gives different
        affine semantics; neither convention implies a zero output for a fully
        masked pair when a projection bias is present.

        Floating reductions may differ in low bits from the PyTorch composition.
        FP32 follows captured scoped matmul precision; IEEE precision does not
        promise bitwise IEEE results. FP16/BF16 contractions follow the relevant
        captured native matmul controls. First-order reverse mode includes floating
        masks; forward-mode AD is unsupported. Dynamic fullgraph supports dense
        tensors and packed nested layouts. For nonempty calls, relevant matmul
        settings must remain unchanged throughout execution. Unsupported calls
        have no reference fallback.

    Examples:
        >>> import torch
        >>> from oops import outer_product_mean
        >>> if torch.cuda.is_available():
        ...     msa = torch.ones(1, 3, 4, 16, device="cuda")
        ...     parameters = dict(
        ...         msa_norm_weight=torch.ones(16, device="cuda"),
        ...         msa_norm_bias=torch.zeros(16, device="cuda"),
        ...         left_weight=torch.ones(4, 16, device="cuda"),
        ...         right_weight=torch.ones(4, 16, device="cuda"),
        ...         output_weight=torch.ones(8, 16, device="cuda"),
        ...     )
        ...     result = outer_product_mean(msa, **parameters)
        ...     assert result.shape == (1, 4, 4, 8)
    """
    dense_exact = type(msa) is Tensor and (msa_mask is None or type(msa_mask) is Tensor)
    if not dense_exact:
        if isinstance(msa, NestedTensor):
            if msa_mask is not None and not isinstance(msa_mask, NestedTensor):
                raise ValueError("outer_product_mean msa and msa_mask must both be NestedTensor or both be dense")
            from .nested import _outer_product_mean_nested

            return _outer_product_mean_nested(
                msa,
                msa_mask,
                msa_norm_weight=msa_norm_weight,
                msa_norm_bias=msa_norm_bias,
                left_weight=left_weight,
                right_weight=right_weight,
                output_weight=output_weight,
                left_bias=left_bias,
                right_bias=right_bias,
                output_bias=output_bias,
                msa_norm_eps=msa_norm_eps,
                denominator_eps=denominator_eps,
                divide_before_projection=divide_before_projection,
                clamp_denominator=clamp_denominator,
                outer_dtype=outer_dtype,
            )
        if isinstance(msa_mask, NestedTensor):
            raise ValueError("outer_product_mean msa and msa_mask must both be NestedTensor or both be dense")

    weights = (msa_norm_weight, msa_norm_bias, left_weight, right_weight, output_weight)
    projection_biases = (left_bias, right_bias)
    _check_shapes(msa, msa_mask, weights, projection_biases, output_bias)
    require_no_forward_mode("outer_product_mean", msa, msa_mask, *weights, *projection_biases, output_bias)
    operands = (msa, msa_mask, *weights, *projection_biases, output_bias)
    require_same_device("outer_product_mean", msa, *operands[1:])
    if not msa.is_cuda:
        raise unsupported(
            "outer_product_mean",
            "requires CUDA operands",
            device=msa.device,
        )
    if msa.dtype not in STANDARD_FLOAT_DTYPES:
        raise unsupported(
            "outer_product_mean",
            "requires a float16, bfloat16, or float32 msa",
            msa_dtype=msa.dtype,
        )
    norm_dtypes = (msa_norm_weight.dtype, msa_norm_bias.dtype)
    if any(dtype not in (msa.dtype, torch.float32) for dtype in norm_dtypes):
        raise unsupported(
            "outer_product_mean",
            "requires each msa_norm affine operand in the msa dtype or float32",
            msa_dtype=msa.dtype,
            norm_dtypes=norm_dtypes,
        )
    projection_operands = (left_weight, right_weight, output_weight, left_bias, right_bias, output_bias)
    projection_dtype = _resolve_projection_dtype(msa, projection_operands, outer_dtype=outer_dtype)
    require_strided("outer_product_mean", msa)
    batch, _, tokens, _ = msa.shape
    channels = output_weight.shape[0]
    if statically_known_true((batch == 0) | (tokens == 0) | (channels == 0)):
        require_strided("outer_product_mean", *projection_operands)
        output = torch.empty((batch, tokens, tokens, channels), device=msa.device, dtype=projection_dtype)
        return empty_with_dependencies(output, *operands).to(projection_dtype)
    output_shape = None
    if (
        torch.compiler.is_compiling()
        and not statically_known_true((batch > 0) & (tokens > 0) & (channels > 0))
        and (msa_mask is None or msa_mask.layout is torch.strided)
    ):
        require_strided("outer_product_mean", *projection_operands)
        output_shape = [batch, tokens, tokens, channels]
        live = _dense_output_live(output_shape)
        msa = _compact_work_operand(msa, live)
        msa_mask = None if msa_mask is None else _compact_work_operand(msa_mask, live)
        projection_operands = (
            _compact_projection_operand(left_weight, projection_dtype, live),
            _compact_projection_operand(right_weight, projection_dtype, live),
            _compact_projection_operand(output_weight, projection_dtype, live),
            _compact_projection_operand(left_bias, projection_dtype, live),
            _compact_projection_operand(right_bias, projection_dtype, live),
            _compact_projection_operand(output_bias, projection_dtype, live),
        )
    left_weight, right_weight, output_weight, left_bias, right_bias, output_bias = _prepare_projection_operands(
        projection_dtype, *projection_operands
    )
    return _dispatch_outer_product_mean(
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
        msa_norm_eps=msa_norm_eps,
        denominator_eps=denominator_eps,
        divide_before_projection=divide_before_projection,
        clamp_denominator=clamp_denominator,
        outer_dtype=outer_dtype,
        output_shape=output_shape,
    )


def _check_shapes(
    msa: Tensor,
    msa_mask: Tensor | None,
    weights: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    projection_biases: tuple[Tensor | None, Tensor | None],
    output_bias: Tensor | None,
) -> None:
    if msa.dim() != 4:
        raise ValueError("msa must have shape (B, S, N, msa_size)")
    if msa_mask is not None:
        require_shape_match(msa_mask.shape, msa.shape[:-1], "msa_mask shape must match msa.shape[:-1]")
    _require_projection_shapes(msa.shape[-1], weights, *projection_biases, output_bias)
