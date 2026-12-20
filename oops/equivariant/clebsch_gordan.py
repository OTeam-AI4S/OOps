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

from oops.runtime import cuda_device_context, plain_tensor_call, require_integer
from oops.runtime.capture import copy_captured_metadata

from .coefficients import _MAX_COUPLED_CACHE_ENTRIES, coupling_coefficients, cpu_coupling_tensor

_CUDA_COUPLING_CACHE: dict[tuple[int, int, int, torch.dtype, torch.device], Tensor] = {}
_CUDA_ZERO = torch.device("cuda", 0)
_SINGLE_CUDA_DEVICE: bool | None = None


def _resolve_cuda_device(device: torch.device | str) -> torch.device | None:
    global _SINGLE_CUDA_DEVICE
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if device.index is not None:
            return device
    elif device == "cuda":
        pass
    elif isinstance(device, str) and device == "cuda:0":
        return _CUDA_ZERO
    else:
        return None
    if _SINGLE_CUDA_DEVICE is None:
        _SINGLE_CUDA_DEVICE = torch.cuda.device_count() == 1
    if _SINGLE_CUDA_DEVICE:
        return _CUDA_ZERO
    return torch.device("cuda", torch.cuda.current_device())


def _copy_captured_coefficients(cpu_coefficients: Tensor, device: torch.device) -> Tensor:
    raw = cpu_coefficients.contiguous().view(torch.uint8).reshape(-1)
    num_bytes = raw.numel()
    padded_bytes = ((num_bytes + 7) // 8) * 8
    if padded_bytes != num_bytes:
        buffer = torch.zeros(padded_bytes, dtype=torch.uint8, device="cpu")
        buffer[:num_bytes].copy_(raw)
        raw = buffer
    words = copy_captured_metadata(raw.view(torch.int64), device)
    return words.view(torch.uint8)[:num_bytes].view(cpu_coefficients.dtype).reshape(cpu_coefficients.shape)


def clebsch_gordan(
    l1: int,
    l2: int,
    l3: int,
    *,
    parity: tuple[int, int, int] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    r"""Construct a real Clebsch–Gordan block in the e3nn Wigner 3j convention.

    Args:
        l1: Degree of the first input.
        l2: Degree of the second input.
        l3: Degree of the output.
        parity: Optional input and output parities ``(p1, p2, p3)``, each +1 or -1.
            Omitting this argument applies only the rotation selection rule.
        dtype: Floating output dtype. Defaults to the PyTorch default floating dtype.
        device: Output device. Defaults to the PyTorch default device.

    Returns:
        Tensor of shape ``(2*l1+1, 2*l2+1, 2*l3+1)`` with unit Frobenius norm.
        A path forbidden by ``p1 * p2 != p3`` gives an all-zero block.

    Raises:
        ValueError: Degrees are not nonnegative integers, the triangle inequality
            is violated, or the specified parities are invalid.
        TypeError: The output dtype is not floating point.

    Examples:
        >>> from oops import clebsch_gordan
        >>> clebsch_gordan(1, 1, 2).shape
        torch.Size([3, 3, 5])
    """
    return _resolve_clebsch_gordan(l1, l2, l3, parity=parity, dtype=dtype, device=device, clone_cached=True)


def _cached_clebsch_gordan(
    l1: int,
    l2: int,
    l3: int,
    *,
    parity: tuple[int, int, int] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    return _resolve_clebsch_gordan(l1, l2, l3, parity=parity, dtype=dtype, device=device, clone_cached=False)


def _resolve_clebsch_gordan(
    l1: int,
    l2: int,
    l3: int,
    *,
    parity: tuple[int, int, int] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    clone_cached: bool,
) -> Tensor:
    can_cache = plain_tensor_call()
    if can_cache and type(l1) is int and type(l2) is int and type(l3) is int and parity is None:
        fast_dtype = torch.get_default_dtype() if dtype is None else dtype
        if device is not None:
            cuda_device = _resolve_cuda_device(device)
            if cuda_device is not None:
                cached = _CUDA_COUPLING_CACHE.get((l1, l2, l3, fast_dtype, cuda_device))
                if cached is not None:
                    return cached.clone() if clone_cached else cached
            elif (device == "cpu" or (isinstance(device, torch.device) and device.type == "cpu")) and (
                min(l1, l2, l3) >= 0 and abs(l1 - l2) <= l3 <= l1 + l2 and fast_dtype.is_floating_point
            ):
                cached_cpu = cpu_coupling_tensor(l1, l2, l3, dtype=fast_dtype)
                return cached_cpu.clone() if clone_cached else cached_cpu

    l1 = require_integer(l1, "l1")
    l2 = require_integer(l2, "l2")
    l3 = require_integer(l3, "l3")
    if min(l1, l2, l3) < 0 or not abs(l1 - l2) <= l3 <= l1 + l2:
        raise ValueError("degrees must be nonnegative and satisfy abs(l1 - l2) <= l3 <= l1 + l2")
    resolved_dtype = torch.get_default_dtype() if dtype is None else dtype
    if not resolved_dtype.is_floating_point:
        raise TypeError("clebsch_gordan requires a floating dtype")
    shape = (2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1)
    if parity is not None:
        if len(parity) != 3 or any(sign not in (-1, 1) for sign in parity):
            raise ValueError("parity must contain three signs, each +1 or -1")
        if parity[0] * parity[1] != parity[2]:
            return torch.zeros(shape, dtype=resolved_dtype, device=device)

    if not can_cache:
        _, values = coupling_coefficients(int(l1), int(l2), int(l3))
        return torch.tensor(values, dtype=resolved_dtype, device=device).reshape(shape)

    l1, l2, l3 = int(l1), int(l2), int(l3)
    resolved_device = torch.get_default_device() if device is None else torch.device(device)
    if resolved_device.type == "cuda":
        if resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        key = (l1, l2, l3, resolved_dtype, resolved_device)
        coefficients = _CUDA_COUPLING_CACHE.get(key)
        if coefficients is None:
            cpu_coefficients = cpu_coupling_tensor(l1, l2, l3, dtype=resolved_dtype)
            with cuda_device_context(resolved_device):
                if torch.cuda.is_current_stream_capturing():
                    return _copy_captured_coefficients(cpu_coefficients, resolved_device)
                with torch.inference_mode(False), torch.no_grad():
                    # Finish the host-to-device copy before publishing the block to other streams.
                    coefficients = cpu_coefficients.to(device=resolved_device, memory_format=torch.contiguous_format)
                if len(_CUDA_COUPLING_CACHE) >= _MAX_COUPLED_CACHE_ENTRIES:
                    _CUDA_COUPLING_CACHE.pop(next(iter(_CUDA_COUPLING_CACHE)))
                _CUDA_COUPLING_CACHE[key] = coefficients
    else:
        coefficients = cpu_coupling_tensor(l1, l2, l3, dtype=resolved_dtype)
        if resolved_device.type != "cpu":
            return coefficients.to(device=resolved_device)
    return coefficients.clone() if clone_cached else coefficients
