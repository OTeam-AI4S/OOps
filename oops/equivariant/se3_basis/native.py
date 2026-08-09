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
from torch.nn import functional as F

from ..clebsch_gordan import _cached_clebsch_gordan
from ..spherical_harmonics.native import spherical_harmonics_vjp
from ..spherical_harmonics.spherical_harmonics import spherical_harmonics
from .layout import _basis_frequency_offset, _basis_outputs


def _se3_basis_native(
    relative_positions: Tensor, max_degree: int, *, use_pad_trick: bool, fully_fused: bool
) -> dict[str, Tensor]:
    bands = range(max_degree + 1)
    specs = _basis_outputs(max_degree, use_pad_trick, fully_fused)
    dtype = relative_positions.dtype
    device = relative_positions.device
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    pairs = {}
    fused = {
        spec.key: torch.zeros((*relative_positions.shape[:-1], *spec.shape), device=device, dtype=dtype)
        for spec in specs[len(bands) ** 2 :]
    }
    with torch.autocast(device.type, enabled=False):
        harmonics = spherical_harmonics(
            relative_positions.to(work_dtype), 2 * max_degree, normalization="integral", return_list=True
        )
        for incoming in bands:
            for outgoing in bands:
                blocks = []
                for degree in range(abs(incoming - outgoing), incoming + outgoing + 1):
                    coupling = _cached_clebsch_gordan(degree, incoming, outgoing, dtype=work_dtype, device=device)
                    blocks.append(torch.einsum("...h,hio->...io", harmonics[degree], coupling))
                pair = torch.stack(blocks, dim=-2).to(dtype)
                pairs[f"{incoming},{outgoing}"] = F.pad(pair, (0, 1)) if use_pad_trick else pair
                rows, columns, by_out, by_in = _pair_slices(incoming, outgoing)
                fused[f"out{outgoing}_fused"][..., rows, by_out, : 2 * outgoing + 1] = pair
                fused[f"in{incoming}_fused"][..., by_in, columns] = pair
    if fully_fused:
        offset = 0
        for outgoing in bands:
            out = fused[f"out{outgoing}_fused"]
            stop = offset + out.shape[-2]
            fused["fully_fused"][..., offset:stop, outgoing**2 : (outgoing + 1) ** 2] = out[..., : 2 * outgoing + 1]
            offset = stop
    return {**pairs, **fused}


def _se3_basis_vjp(
    relative_positions: Tensor, grad_basis: list[Tensor | None], max_degree: int, fully_fused: bool
) -> Tensor:
    bands = max_degree + 1
    pairs = bands * bands
    whole = grad_basis[-1] if fully_fused else None
    device = relative_positions.device
    dtype = torch.float64 if relative_positions.dtype == torch.float64 else torch.float32
    gradients: list[Tensor | None] = [None] * (2 * max_degree + 1)
    offset = 0
    with torch.autocast(device.type, enabled=False):
        for outgoing in range(bands):
            width = 2 * outgoing + 1
            out = grad_basis[pairs + outgoing]
            stop = offset + _basis_frequency_offset(outgoing, bands)
            fused = None if whole is None else whole[..., offset:stop, outgoing**2 : (outgoing + 1) ** 2]
            for incoming in range(bands):
                pair = grad_basis[incoming * bands + outgoing]
                source = grad_basis[pairs + bands + incoming]
                if pair is None and source is None and out is None and fused is None:
                    continue
                rows, columns, by_out, by_in = _pair_slices(incoming, outgoing)
                # All four layouts contain the same unpadded pair block.
                parts = []
                if pair is not None:
                    parts.append(pair[..., :width].to(dtype))
                if out is not None:
                    parts.append(out[..., rows, by_out, :width].to(dtype))
                if source is not None:
                    parts.append(source[..., by_in, columns].to(dtype))
                if fused is not None:
                    parts.append(fused[..., rows, by_out, :].to(dtype))
                combined = sum(parts[1:], parts[0])
                for factor, degree in enumerate(range(abs(incoming - outgoing), incoming + outgoing + 1)):
                    coupling = _cached_clebsch_gordan(degree, incoming, outgoing, dtype=dtype, device=device)
                    value = torch.einsum("...io,hio->...h", combined[..., factor, :], coupling)
                    previous = gradients[degree]
                    gradients[degree] = value if previous is None else previous + value
            offset = stop
        grad_harmonics = torch.cat(
            [
                (
                    grad
                    if grad is not None
                    else torch.zeros((), dtype=dtype, device=device).expand(
                        *relative_positions.shape[:-1], 2 * degree + 1
                    )
                )
                for degree, grad in enumerate(gradients)
            ],
            dim=-1,
        )
        return spherical_harmonics_vjp(relative_positions, grad_harmonics, 2 * max_degree)


def _pair_slices(incoming: int, outgoing: int) -> tuple[slice, slice, slice, slice]:
    count = 2 * min(incoming, outgoing) + 1
    first_out = _basis_frequency_offset(outgoing, incoming)
    first_in = _basis_frequency_offset(incoming, outgoing)
    return (
        slice(incoming**2, (incoming + 1) ** 2),
        slice(outgoing**2, (outgoing + 1) ** 2),
        slice(first_out, first_out + count),
        slice(first_in, first_in + count),
    )
