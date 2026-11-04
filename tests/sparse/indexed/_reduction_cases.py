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

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def reference(values, indices, size, *, base=None):
    output = (
        values.new_zeros((size, *values.shape[1:]), dtype=torch.float64)
        if base is None
        else base.to(torch.float64).clone()
    )
    if not indices.numel():
        return output.to(values.dtype) + values.reshape(-1)[:0].sum()
    return output.index_add(0, indices.long(), values.to(torch.float64)).to(values.dtype)


def make_case(device, dtype, kind, index_dtype=torch.int64):
    torch.manual_seed(2731)
    size, edges, channels = 7, 19, 13
    if kind in ("wide", "negated", "negated-vector"):
        size, edges, channels = 64, 1543, 131
    elif kind == "dense":
        size, edges, channels = 4, 1053, 64
    elif kind == "carry-span":
        size, edges, channels = 1, 30000, 33
    elif kind == "large-radix":
        size, edges, channels = 65537, 30000, 33
    elif kind == "empty-edges":
        edges = 0
    elif kind == "empty-rows":
        size = edges = 0
    elif kind == "empty-features":
        channels = 0
    indices = (
        torch.randint(size, (edges,), device=device, dtype=index_dtype)
        if size
        else torch.empty(edges, device=device, dtype=index_dtype)
    )
    if kind == "sorted":
        indices = indices.sort().values
    elif kind == "broadcast":
        indices = indices[:1].expand(edges)
    elif kind == "negated":
        indices = indices.clamp_max(size - 2)
    if kind in ("wide", "dense", "negated", "negated-vector", "carry-span", "large-radix"):
        values = torch.randn(edges, channels, device=device, dtype=dtype) * 0.1
        base = torch.randn(size, channels, device=device, dtype=dtype)
        if kind == "negated":
            base[-1] = 0.0
            base, values = -base, -values
        elif kind == "negated-vector":
            base, values = -base[:, 0], -values[:, 0]
    else:
        values = torch.randn(channels, edges, device=device, dtype=dtype).T
        base = torch.randn(channels, size, device=device, dtype=dtype).T
    return base, values, indices


def tolerance(dtype, kind="regular"):
    if dtype in (torch.float16, torch.bfloat16):
        return {"atol": 5e-2, "rtol": 2e-2}
    if dtype == torch.float32:
        tol = 1e-4 if kind in ("carry-span", "large-radix") else 2e-5
        return {"atol": tol, "rtol": tol}
    return {"atol": 2e-11, "rtol": 2e-11}
