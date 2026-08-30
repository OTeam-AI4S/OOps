# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from danling.tensors import NestedTensor
from torch import Tensor

from oops.runtime import unsupported

from ._metadata import _prepare_cuda_mask_operand
from .native import _cpu_pair_mask_from_msa_mask
from .nested import _pair_mask_from_msa_mask_nested
from .triton import dense_msa_pair_mask


def pair_mask_from_msa_mask(msa_mask: Tensor | NestedTensor) -> Tensor | NestedTensor:
    r"""Reduce MSA validity and form the outer token conjunction.

    Args:
        msa_mask: Dense validity values shaped ``(..., M, N)``, or a
            NestedTensor with ``(M_i, N_i)`` elements. Either element axis
            may be ragged. Nonzero values count as true.

    Returns:
        A bool tensor shaped ``(..., N, N)``, or a NestedTensor containing
        explicit packed ``(N_i, N_i)`` elements. The result equals
        ``pair_mask_from_token_mask(token_mask_from_msa_mask(msa_mask))``.

    Raises:
        ValueError: The dense rank or nested logical topology is malformed.
        OOpsUnsupportedError: Storage is on an unsupported device, layout, or
            dtype, or its launch extent is unsupported.

    Notes:
        Dense inputs accept CPU or strided CUDA floating, complex, integer, or
        boolean tensors. Nested inputs require CUDA storage and preserve
        sample topology. Empty MSA axes produce false output; empty token
        axes remain empty. Both representations support full-graph compilation.
        Outputs are non-differentiable.

    Examples:
        >>> import torch
        >>> from oops import pair_mask_from_msa_mask
        >>> mask = torch.tensor([[1, 0], [0, 0]])
        >>> pair_mask_from_msa_mask(mask).tolist()
        [[True, False], [False, False]]
    """
    if not isinstance(msa_mask, NestedTensor):
        if msa_mask.dim() < 2:
            raise ValueError("pair_mask_from_msa_mask msa_mask must have at least two dimensions")
        if msa_mask.is_cuda:
            return dense_msa_pair_mask(_prepare_cuda_mask_operand(msa_mask, "pair_mask_from_msa_mask"))
        if msa_mask.device.type == "cpu":
            return _cpu_pair_mask_from_msa_mask(msa_mask)
        raise unsupported("pair_mask_from_msa_mask", "requires CPU or CUDA tensors", device=msa_mask.device)
    return _pair_mask_from_msa_mask_nested(msa_mask)
