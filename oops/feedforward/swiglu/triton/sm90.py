# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

from torch import Tensor

from oops._errors import OOpsUnsupportedError
from oops.matmul.triton.sm90 import grouped_input_descriptor, grouped_weight_descriptor
from oops.runtime import HALF_DTYPES

from .dispatch import GateUpDescriptors, GateUpTile


def _prepare_gate_up(
    input: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    tile: GateUpTile,
    single_gate: bool,
    need_up_projection: bool,
) -> tuple[GateUpTile, GateUpDescriptors | None]:
    if input.dtype not in HALF_DTYPES:
        return (tile if single_gate else GateUpTile(64, 32, 16, 1, paired_weights=True)), None

    block = 64
    if input.shape[0] != 0:
        try:
            input_desc = grouped_input_descriptor(input, tile.rows, block)
            gate_desc, gate_transposed = grouped_weight_descriptor(gate_weight, block, block)
            up_desc, up_transposed = (
                grouped_weight_descriptor(up_weight, block, block) if need_up_projection else (None, False)
            )
        except OOpsUnsupportedError:
            pass
        else:
            return (
                GateUpTile(tile.rows, block, block, 3, separate_projections=True),
                (input_desc, gate_desc, up_desc, gate_transposed, up_transposed),
            )
    if single_gate:
        return tile, None
    # Partial output tiles need fewer live loads per thread on the pointer path.
    partial = gate_weight.shape[1] % block != 0
    inputs = tile.inputs if partial else block
    warps = 8 if partial and tile.rows >= block and input.stride(1) == 1 else None
    return replace(tile, outputs=block, inputs=inputs, separate_projections=True, num_warps=warps), None
