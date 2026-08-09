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

from typing import Literal

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime.nested import rectangular_packed_values, rectangular_values

from ._contract import _require_dense_shapes, _validate_operands, _validate_precision
from .dense import _pair_weighted_average_dense
from .layout import _compact_pair_mask
from .nested import _pair_weighted_average_nested, _rectangular_pair_operands


def pair_weighted_average(
    msa: Tensor | NestedTensor,
    pair: Tensor | NestedTensor,
    pair_mask: Tensor | NestedTensor | None = None,
    *,
    msa_norm_weight: Tensor,
    msa_norm_bias: Tensor,
    pair_norm_weight: Tensor,
    pair_norm_bias: Tensor,
    value_weight: Tensor,
    gate_weight: Tensor,
    pair_logits_weight: Tensor,
    output_weight: Tensor,
    num_heads: int,
    msa_norm_eps: float = 1e-5,
    pair_norm_eps: float = 1e-5,
    mask_value: float = -1e6,
    mask_mode: Literal["replace", "add"] = "replace",
    mask_in_projection_dtype: bool = False,
) -> Tensor | NestedTensor:
    r"""Average MSA values over key tokens using pair-derived attention weights.

    The MSA update combines pair-logit softmax, value averaging, sigmoid gating,
    and an output projection, without residual addition or dropout.

    Args:
        msa: Dense ``(B, *prefix, M, N, C)`` MSA features or DanLing
            ``NestedTensor`` elements ``(*prefix, M_i, N_i, C)`` with a
            static prefix. Either or both of M and N may be ragged, in either
            packed order.
        pair: Dense ``(*pair_prefix, N, N, P)`` pair features whose leading
            axes broadcast to ``(B, *prefix)``, or square nested
            ``(*prefix, N_i, N_i, P)`` elements with the MSA's static prefix.
        pair_mask: Optional bool or floating mask broadcastable to
            ``(B, *prefix, N, N)`` or matching nested
            elements. Values equal to zero select masked logits; masks are not
            differentiable.
        msa_norm_weight: MSA normalization scale ``(C,)``.
        msa_norm_bias: MSA normalization bias ``(C,)``.
        pair_norm_weight: Pair normalization scale ``(P,)``.
        pair_norm_bias: Pair normalization bias ``(P,)``.
        value_weight: Bias-free value projection ``(H * D, C)``.
        gate_weight: Bias-free gate projection ``(H * D, C)``.
        pair_logits_weight: Bias-free pair-logit projection ``(H, P)``.
        output_weight: Bias-free output projection ``(C, H * D)``.
        num_heads: Positive head count ``H``, dividing the value projection width.
        msa_norm_eps: Epsilon for MSA normalization.
        pair_norm_eps: Epsilon for pair normalization.
        mask_value: Finite FP32 value applied to masked logits. Ignored without ``pair_mask``.
        mask_mode: ``"replace"`` sets masked logits to ``mask_value``. ``"add"`` adds
            ``mask_value`` to the masked logits.
        mask_in_projection_dtype: Round the mask value and the masked logits to
            the projection dtype before softmax. When ``pair_mask`` is supplied,
            the value must fit that dtype.

    Returns:
        MSA updates with the input shape, device, and nested topology, in the
        prepared projection dtype.

    Raises:
        ValueError: Shapes, devices, head count, or dense/nested topology disagree,
            or the mask mode or value is invalid.
        RuntimeError: Dense prefixes cannot broadcast or a compiled shape check fails.
        OOpsUnsupportedError: Device, dtype, layout, channel/launch limits, or
            forward-mode differentiation is unsupported; a nested wrapper is
            rankless and empty; or captured native matmul precision changes.

    Notes:
        Nonempty calls serve CUDA float16, bfloat16, or float32 activations
        with positive MSA and pair widths and head count. A zero per-head
        value width produces a zero update with connected gradients.
        All operands share a device. Dense pair prefixes may broadcast to the MSA
        prefix. Dense and packed features, parameters, and masks may be strided.

        Softmax and, by default, masking use FP32 arithmetic. The default replacement is
        ``-1e6``. A fully masked row in replacement mode averages all keys
        uniformly before probability rounding and has zero gradient to its pair
        logits. Additive mode retains gradients through masked pair logits. If
        addition overflows to negative infinity across an entire row, its
        softmax probabilities are NaN.

        Both normalizations use FP32 centered variance and affine arithmetic. MSA
        normalization rounds to its input dtype, then the projection dtype; pair
        normalization rounds directly to the projection dtype. Outside autocast,
        activations and projections share a dtype. Each scale and bias may
        independently use that dtype or FP32. CUDA half autocast preserves input
        dtype through normalization, chooses projection/output dtype, and
        permits affines in the target dtype. Gate projection,
        sigmoid, multiplication, and output projection accumulate in FP32, with a
        projection-dtype rounding after the gated product and output projection.

        First-order reverse mode is supported; forward-mode AD is unsupported.
        Dynamic fullgraph supports dense and packed nested batch layouts
        with fixed feature widths.
        Shared gradients accumulate in FP32 before final casts. Floating reductions
        may differ in low bits from the PyTorch composition. For nonempty calls,
        native FP32 and relevant FP16/BF16 matmul settings must remain unchanged
        throughout forward/backward. Empty dense inputs and zero-sized nested
        elements preserve zero-gradient connections. Unsupported calls have no
        reference fallback.

    Examples:
        >>> import torch
        >>> from oops import pair_weighted_average
        >>> if torch.cuda.is_available():
        ...     msa = torch.ones(1, 3, 4, 16, device="cuda")
        ...     pair = torch.ones(1, 4, 4, 16, device="cuda")
        ...     scale = torch.ones(16, device="cuda")
        ...     bias = torch.zeros(16, device="cuda")
        ...     parameters = dict(
        ...         msa_norm_weight=scale, msa_norm_bias=bias,
        ...         pair_norm_weight=scale, pair_norm_bias=bias,
        ...         value_weight=torch.ones(32, 16, device="cuda"),
        ...         gate_weight=torch.ones(32, 16, device="cuda"),
        ...         pair_logits_weight=torch.ones(2, 16, device="cuda"),
        ...         output_weight=torch.ones(16, 32, device="cuda"),
        ...     )
        ...     result = pair_weighted_average(msa, pair, num_heads=2, **parameters)
        ...     assert result.shape == msa.shape
    """
    if mask_mode not in ("replace", "add"):
        raise ValueError("pair_weighted_average mask_mode must be 'replace' or 'add'")
    additive_mask = mask_mode == "add"
    weights: tuple[Tensor, ...] = (
        msa_norm_weight,
        msa_norm_bias,
        pair_norm_weight,
        pair_norm_bias,
        value_weight,
        gate_weight,
        pair_logits_weight,
        output_weight,
    )
    rectangular_msa = None
    dense_exact = type(msa) is Tensor and type(pair) is Tensor and (pair_mask is None or type(pair_mask) is Tensor)
    if not dense_exact:
        if isinstance(msa, NestedTensor):
            if not isinstance(pair, NestedTensor):
                raise ValueError("pair_weighted_average msa and pair must both be NestedTensor or both be dense")
            if pair_mask is not None and not isinstance(pair_mask, NestedTensor):
                raise ValueError("pair_weighted_average nested msa and pair require a matching NestedTensor pair_mask")
            if msa.ragged_dims:
                return _pair_weighted_average_nested(
                    msa,
                    pair,
                    pair_mask,
                    weights,
                    num_heads=num_heads,
                    msa_norm_eps=msa_norm_eps,
                    pair_norm_eps=pair_norm_eps,
                    mask_value=mask_value,
                    additive_mask=additive_mask,
                    mask_in_projection_dtype=mask_in_projection_dtype,
                )
            rectangular_msa = msa
            pair, pair_mask = _rectangular_pair_operands(msa, pair, pair_mask)
            msa = rectangular_values(msa)
        if isinstance(pair, NestedTensor) or isinstance(pair_mask, NestedTensor):
            raise ValueError("pair_weighted_average msa and pair must both be NestedTensor or both be dense")
    _require_dense_shapes(msa, pair, pair_mask)
    _validate_operands(msa, pair, pair_mask, weights, num_heads)
    pair_mask = None if pair_mask is None else _compact_pair_mask(pair_mask)
    projection_dtype = _validate_precision(msa, pair, pair_mask, weights, mask_value, mask_in_projection_dtype)
    output = _pair_weighted_average_dense(
        msa,
        pair,
        pair_mask,
        weights,
        num_heads=num_heads,
        msa_norm_eps=msa_norm_eps,
        pair_norm_eps=pair_norm_eps,
        mask_value=mask_value,
        additive_mask=additive_mask,
        mask_in_projection_dtype=mask_in_projection_dtype,
        projection_dtype=projection_dtype,
    )
    if rectangular_msa is not None:
        return rectangular_msa.packed_like(rectangular_packed_values(rectangular_msa, output))
    return output
