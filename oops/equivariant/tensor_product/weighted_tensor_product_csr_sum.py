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

from oops.runtime import (
    STANDARD_FLOAT_DTYPES,
    is_compiling,
    is_tracing,
    require_no_forward_mode,
    require_same_device,
    require_shape,
    unsupported,
)
from oops.sparse.csr import canonical_row_offsets as _canonical_row_offsets
from oops.sparse.csr import validate_cached_segment_ids as _validate_cached_segment_ids

from . import triton as _triton_equivariant
from .autocast import _deferred_autocast_dtype, _prepare_native_autocast_operands
from .layout import _check_tensor_product_components


def weighted_tensor_product_csr_sum(
    features: Tensor,
    basis: Tensor,
    radial_weights: Tensor,
    row_offsets: Tensor,
    *,
    num_segments: int | None = None,
    segment_ids: Tensor | None = None,
) -> Tensor:
    r"""Contract edge tensor products and sum them into CSR destination rows.

    Args:
        features: Strided CUDA float16, bfloat16, or float32 tensor shaped
            ``(E, Cin, dim_in)``.
        basis: Strided tensor shaped ``(E, dim_in, F, dim_out)`` on the same
            device and in the same dtype as the features outside CUDA autocast.
        radial_weights: Strided tensor shaped ``(E, Cout, Cin * F)`` sharing
            the feature device and prepared dtype.
        row_offsets: CUDA int32 or int64 vector shaped ``(N + 1,)``
            satisfying the CSR contract, starting at zero and ending at ``E``.
        num_segments: Output row count. Defaults to ``N``; a larger count appends
            empty rows.
        segment_ids: Optional CUDA int32 or int64 vector shaped
            ``(E,)``, caching the row mapping defined by ``row_offsets``.

    Returns:
        Tensor shaped ``(num_segments or N, Cout, dim_out)`` on the feature device
        and in the prepared operand dtype. Empty rows are zero.

    Raises:
        ValueError: Devices, edge counts, contraction dimensions, ranks, CSR
            metadata shapes, or the requested segment count disagree.
        TypeError: Tensor-product operands are not floating point or their dtypes
            disagree outside supported CUDA autocast.
        OOpsUnsupportedError: Device, dtype, layout, tensor extent, or forward-mode
            differentiation is unsupported, or captured contraction precision
            disagrees with the active policy.

    Notes:
        The mathematical result is the weighted tensor product of each edge,
        summed over its CSR row. Broadcasting is unsupported. CPU and float64
        inputs have no fallback. CUDA half autocast casts eligible operands to the
        region's target dtype through differentiable casts; gradients return to
        the original leaf dtypes. Reverse mode supports higher-order gradients
        for all three floating operands; forward-mode differentiation is
        unsupported. Empty edge and contraction axes retain their output shapes
        and zero gradients. Dynamic fullgraph compilation supports data-dependent
        edge counts.

        Contractions and row sums accumulate in float32, then round to the operand
        dtype. Contraction precision follows the relevant PyTorch matmul settings.
        Reductions support deterministic algorithms. Floating-point rounding may
        differ with batch geometry, including ``num_segments``.

        Metadata contents are not validated by this operator. Row offsets must be
        non-decreasing and ``segment_ids`` must describe the same rows. Invalid
        values are outside the numerical contract and are not guaranteed to raise.
        Use ``validate_csr_metadata`` to validate metadata explicitly.

    Examples:
        >>> import torch
        >>> from oops import weighted_tensor_product_csr_sum
        >>> if torch.cuda.is_available():
        ...     features = torch.ones(2, 1, 1, device="cuda")
        ...     basis = torch.ones(2, 1, 1, 1, device="cuda")
        ...     radial_weights = torch.full((2, 1, 1), 3.0, device="cuda")
        ...     row_offsets = torch.tensor([0, 2], device="cuda", dtype=torch.int64)
        ...     output = weighted_tensor_product_csr_sum(features, basis, radial_weights, row_offsets)
        ...     torch.testing.assert_close(output, torch.full((1, 1, 1), 6.0, device="cuda"))
    """
    require_no_forward_mode("weighted_tensor_product_csr_sum", features, basis, radial_weights)
    require_same_device(
        "weighted_tensor_product_csr_sum",
        features,
        basis,
        radial_weights,
        row_offsets,
        segment_ids,
    )
    compiling = is_compiling()
    if compiling:
        for tensor in (features, radial_weights):
            torch._dynamo.mark_static(tensor, -2)
            torch._dynamo.mark_static(tensor, -1)
        torch._dynamo.mark_static(basis, -2)
        torch._dynamo.mark_static(basis, -1)
    prepared_dtype = _deferred_autocast_dtype(features, basis, radial_weights, symbolic=False)
    if prepared_dtype is None:
        features, basis, radial_weights = _prepare_native_autocast_operands(features, basis, radial_weights)
    tracing = is_tracing(features)
    _check_tensor_product_csr_inputs(features, basis, radial_weights, deferred_autocast=prepared_dtype is not None)
    offsets, inferred_segments, out_segments = _canonical_row_offsets(
        row_offsets,
        device=features.device,
        num_edges=features.shape[0],
        num_segments=num_segments,
    )
    _validate_cached_segment_ids(segment_ids, row_offsets, features.shape[0])
    dtype = prepared_dtype or features.dtype
    if not (
        features.is_cuda
        and dtype in STANDARD_FLOAT_DTYPES
        and features.layout == basis.layout == radial_weights.layout == torch.strided
    ):
        raise unsupported(
            "weighted_tensor_product_csr_sum",
            "requires strided CUDA float16/bfloat16/float32 edge-aligned tensors sharing one "
            "dtype and a CUDA int32/int64 row-offset vector",
            dtype=features.dtype,
            device=features.device,
            features_shape=tuple(features.shape),
            basis_shape=tuple(basis.shape),
            radial_weights_shape=tuple(radial_weights.shape),
        )
    return _triton_equivariant.triton_weighted_tensor_product_csr_sum(
        features,
        basis,
        radial_weights,
        offsets,
        out_segments,
        inferred_segments,
        segment_ids,
        tracing=tracing,
        dtype=dtype,
    )


def _check_tensor_product_csr_inputs(
    features: Tensor, basis: Tensor, radial_weights: Tensor, *, deferred_autocast: bool
) -> None:
    if features.ndim != 3:
        raise ValueError(f"features must have shape (E, Cin, dim_in), got {tuple(features.shape)}")
    if basis.ndim != 4:
        raise ValueError(f"basis must have shape (E, dim_in, F, dim_out), got {tuple(basis.shape)}")
    if radial_weights.ndim != 3:
        raise ValueError("radial_weights must have shape (E, Cout, Cin * F), " f"got {tuple(radial_weights.shape)}")
    message = "features, basis, and radial_weights must share the same edge dimension E"
    require_shape(basis.shape[0] == features.shape[0], message)
    require_shape(radial_weights.shape[0] == features.shape[0], message)
    _check_tensor_product_components(features, basis, radial_weights, deferred_autocast=deferred_autocast)
