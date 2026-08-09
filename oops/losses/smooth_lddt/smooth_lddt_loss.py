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

from typing import Literal, overload

import torch
from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import require_no_forward_mode, require_same_device, require_shape, unsupported

from .nested import _smooth_lddt_loss_nested
from .triton import supports_smooth_lddt_loss_dense, triton_smooth_lddt_loss_dense

_OPERATOR = "smooth_lddt_loss"


@overload
def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
    reduction: Literal["mean", "none"] = "mean",
    return_pair_weights: Literal[False] = False,
    return_pair_counts: Literal[False] = False,
) -> Tensor: ...


@overload
def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
    reduction: Literal["mean", "none"] = "mean",
    return_pair_weights: Literal[True],
    return_pair_counts: Literal[False] = False,
) -> tuple[Tensor, Tensor]: ...


@overload
def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
    reduction: Literal["mean", "none"] = "mean",
    return_pair_weights: Literal[False] = False,
    return_pair_counts: Literal[True],
) -> tuple[Tensor, Tensor]: ...


@overload
def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
    reduction: Literal["mean", "none"] = "mean",
    return_pair_weights: bool = False,
    return_pair_counts: bool = False,
) -> Tensor | tuple[Tensor, Tensor]: ...


def smooth_lddt_loss(
    predicted_coordinates: Tensor,
    true_coordinates: Tensor,
    is_nucleotide: Tensor,
    coordinates_mask: Tensor,
    *,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
    reduction: Literal["mean", "none"] = "mean",
    return_pair_weights: bool = False,
    return_pair_counts: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    r"""Compute a masked smooth-LDDT loss over all atom pairs within each sample.

    Args:
        predicted_coordinates: CUDA coordinates of shape ``(B, A, 3)``
            or a NestedTensor with ``(S, A_i, 3)`` elements, in float16, bfloat16, or float32.
        true_coordinates: Coordinates on the prediction device with shape ``(B, A, 3)``
            or ``(B // multiplicity, A, 3)``. Nested truth elements can have ``S``
            samples or one shared sample. The storage dtype is independent of the prediction dtype.
        is_nucleotide: Boolean or float16/bfloat16/float32 indicators of shape
            ``(B, A)`` or matching nested atom axes. Nonzero values select ``nucleic_acid_cutoff`` for each row.
        coordinates_mask: Boolean or float16/bfloat16/float32 atom weights of shape
            ``(B, A)`` or matching nested atom axes, on the coordinate device.
            Boolean false excludes pairs involving that atom.
        nucleic_acid_cutoff: Ground-truth distance cutoff for nucleotide rows.
        other_cutoff: Ground-truth distance cutoff for other rows.
        multiplicity: Positive integer sample multiplicity that divides ``B``.
            Truth, indicators, and masks may share a row across a group of samples.
            Nested operands use their explicit sample axis.
        reduction: ``"mean"`` averages sample losses. ``"none"`` retains each sample's loss.
        return_pair_weights: Also return each sample's sum of eligible pair weights.
        return_pair_counts: Also return each sample's exact ``int64`` count of eligible
            directed pairs for boolean ``coordinates_mask``.

    Returns:
        By default, returns the float32 loss on the coordinate device. The mean
        is scalar. Per-sample losses have shape ``(B,)`` for dense inputs and
        ``(B, S)`` for nested inputs.

        ``return_pair_weights=True`` returns ``(loss, pair_weights)`` with float32
        sums of eligible pair weights before denominator clamping.
        ``return_pair_counts=True`` returns ``(loss, pair_counts)`` with exact int64
        counts of eligible directed pairs. Both statistics are non-differentiable
        and retain the per-sample shape regardless of ``reduction``.
        Samples without eligible pairs have loss one and zero weight or count.
        The mean loss of an empty input is one.

    Raises:
        TypeError: If ``return_pair_weights`` or ``return_pair_counts`` is not a bool.
        ValueError: If both return options are enabled or pair counts are requested
            with a non-boolean ``coordinates_mask``. Also raised for mismatched devices,
            invalid prediction rank, multiplicity or reduction, or incompatible layouts.
        OOpsUnsupportedError: If inputs are outside the supported dtype, shape, layout, or device domain,
            forward-mode AD is requested, or strict determinism is unsupported
            for the supplied shape.

    Notes:
        Each sample's loss is one minus the weighted mean of
        ``sigmoid(t - abs(d_pred - d_true))`` over thresholds ``t = 0.5, 1, 2, 4``
        and eligible directed pairs. Diagonal pairs and pairs at or beyond the
        row's ground-truth cutoff are excluded. Pair weights are ``mask_i * mask_j``
        and the denominator is clamped to at least one.
        Strided inputs are accepted. Forward coordinate, score, and reduction arithmetic uses float32.
        Nested operands share atom lengths ``A_i`` and have a static sample count ``S``.
        Nested indicators and masks have elements ``(A_i,)``, ``(1, A_i)``, or ``(S, A_i)``.
        CUDA autocast does not narrow caller-owned inputs or change the output dtype.
        First-order reverse-mode gradients are supported for prediction, truth,
        and floating masks and return in each input's storage dtype. Boolean masks
        and the nonzero nucleotide indicator are not differentiable. Forward-mode
        and higher-order AD are unsupported. Forward and first-order reverse mode
        support ``torch.compile(fullgraph=True, dynamic=True)`` over batch and atom counts.
        The Ada forward uses fixed-order accumulation. On other targets, strict
        deterministic mode rejects forwards that use multiple contributing blocks
        per sample. ``warn_only=True`` warns and continues in that case.

    Examples:
        >>> import torch
        >>> from oops import smooth_lddt_loss
        >>> if torch.cuda.is_available():
        ...     coordinates = torch.zeros(1, 2, 3, device="cuda")
        ...     nucleotide = torch.zeros(1, 2, dtype=torch.bool, device="cuda")
        ...     mask = torch.ones(1, 2, device="cuda")
        ...     loss = smooth_lddt_loss(coordinates, coordinates, nucleotide, mask)
        ...     assert loss.shape == () and loss.dtype == torch.float32
    """
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be 'mean' or 'none'")
    if not isinstance(return_pair_weights, bool):
        raise TypeError("return_pair_weights must be a bool")
    if not isinstance(return_pair_counts, bool):
        raise TypeError("return_pair_counts must be a bool")
    if return_pair_weights and return_pair_counts:
        raise ValueError("return_pair_weights and return_pair_counts cannot both be True")
    if not isinstance(multiplicity, int) or isinstance(multiplicity, bool) or multiplicity <= 0:
        raise ValueError("multiplicity must be a positive integer")
    per_sample = reduction == "none"
    if any(
        isinstance(operand, NestedTensor)
        for operand in (predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask)
    ):
        return _smooth_lddt_loss_nested(
            predicted_coordinates,
            true_coordinates,
            is_nucleotide,
            coordinates_mask,
            nucleic_acid_cutoff=nucleic_acid_cutoff,
            other_cutoff=other_cutoff,
            multiplicity=multiplicity,
            per_sample=per_sample,
            return_pair_weights=return_pair_weights,
            return_pair_counts=return_pair_counts,
        )
    require_no_forward_mode(_OPERATOR, predicted_coordinates, true_coordinates, coordinates_mask)
    require_same_device(
        _OPERATOR,
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
    )
    if predicted_coordinates.dim() != 3:
        raise ValueError(
            f"predicted_coordinates must have shape (batch, atoms, 3), got {tuple(predicted_coordinates.shape)}"
        )
    batch, atoms, channels = predicted_coordinates.shape
    require_shape(
        channels == 3,
        f"predicted_coordinates must have shape (batch, atoms, 3), got {tuple(predicted_coordinates.shape)}",
    )
    if multiplicity != 1:
        require_shape(batch % multiplicity == 0, "batch must be divisible by multiplicity")
    for name, operand, rank in (
        ("true_coordinates", true_coordinates, 3),
        ("is_nucleotide", is_nucleotide, 2),
        ("coordinates_mask", coordinates_mask, 2),
    ):
        if operand.dim() != rank:
            expected = "(batch, atoms, 3)" if rank == 3 else "(batch, atoms)"
            raise ValueError(f"{name} must have shape {expected}")
        rows = operand.shape[0]
        if multiplicity == 1:
            require_shape(rows == batch, f"{name} batch size must match predicted_coordinates")
        else:
            require_shape(
                (rows == batch) | (rows * multiplicity == batch),
                f"{name} must have batch B or B // multiplicity",
            )
        require_shape(operand.shape[1] == atoms, f"{name} atom dimension must match predicted_coordinates")
        if rank == 3:
            require_shape(operand.shape[2] == 3, f"{name} must have shape (batch, atoms, 3)")

    if not supports_smooth_lddt_loss_dense(
        predicted_coordinates, true_coordinates, is_nucleotide, coordinates_mask, multiplicity=multiplicity
    ):
        raise unsupported(
            _OPERATOR,
            "requires CUDA float16/bfloat16/float32 coordinates and boolean or "
            "float16/bfloat16/float32 indicators and masks",
            dtype=predicted_coordinates.dtype,
            device=predicted_coordinates.device,
            predicted_coordinates_shape=tuple(predicted_coordinates.shape),
            true_coordinates_shape=tuple(true_coordinates.shape),
            is_nucleotide_shape=tuple(is_nucleotide.shape),
            coordinates_mask_shape=tuple(coordinates_mask.shape),
        )
    if return_pair_counts and coordinates_mask.dtype is not torch.bool:
        raise ValueError("return_pair_counts requires a boolean coordinates_mask")
    return triton_smooth_lddt_loss_dense(
        predicted_coordinates,
        true_coordinates,
        is_nucleotide,
        coordinates_mask,
        nucleic_acid_cutoff=nucleic_acid_cutoff,
        other_cutoff=other_cutoff,
        multiplicity=multiplicity,
        per_sample=per_sample,
        return_pair_weights=return_pair_weights,
        return_pair_counts=return_pair_counts,
    )
