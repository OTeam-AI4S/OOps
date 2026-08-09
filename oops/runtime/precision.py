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

r"""Floating-point matmul precision policy and native state ABI."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

import torch
from torch import Tensor
from triton.backends.nvidia.compiler import CUDAOptions

from oops.core import TargetDescriptor

from .dtypes import HALF_DTYPES, NativeMatmulDomain
from .predicates import is_compiling
from .validation import unsupported


@torch.compiler.assume_constant_result
def cuda_wide_matmul_requires_fp32(dtype: torch.dtype) -> bool:
    r"""Identify when a CUDA half matmul with float32 output requires float32 operands."""
    return dtype is torch.float16 and torch.backends.cuda.matmul.allow_fp16_accumulation


def float32_accumulating_matmul(left: Tensor, right: Tensor, *, batched: bool = False) -> Tensor:
    r"""Contract matrices with an output and accumulator no narrower than float32.

    The compute dtype is the promoted operand dtype, at least float32, independent of CUDA
    autocast. ``batched=False`` accepts matrices; ``batched=True`` accepts matrix batches.
    """
    compute_dtype = torch.promote_types(torch.promote_types(left.dtype, right.dtype), torch.float32)
    wide_half_output = (
        left.dtype is right.dtype
        and left.dtype in HALF_DTYPES
        and left.is_cuda
        and right.is_cuda
        and not cuda_wide_matmul_requires_fp32(left.dtype)
    )
    with torch.autocast("cuda", enabled=False):
        if batched:
            if wide_half_output:
                return torch.bmm(left, right, out_dtype=compute_dtype)
            return torch.bmm(left.to(compute_dtype), right.to(compute_dtype))
        if wide_half_output:
            return torch.mm(left, right, out_dtype=compute_dtype)
        return torch.mm(left.to(compute_dtype), right.to(compute_dtype))


_TRITON_ALLOWED_DOT_PRECISIONS = frozenset(CUDAOptions.allowed_dot_input_precisions)
FLOAT32_DOT_AUTO = "auto"
FLOAT32_DOT_IEEE = "ieee"
FLOAT32_DOT_TF32 = "tf32"
FLOAT32_DOT_TF32X3 = "tf32x3"
FLOAT32_DOT_BF16X3 = "bf16x3"
FLOAT32_DOT_BF16X6 = "bf16x6"
FLOAT32_DOT_BF16X9 = "bf16x9"
FLOAT32_DOT_BLACKWELL = (
    FLOAT32_DOT_BF16X9 if FLOAT32_DOT_BF16X9 in _TRITON_ALLOWED_DOT_PRECISIONS else FLOAT32_DOT_BF16X6
)
FLOAT32_DOT_PRECISIONS = tuple(
    mode
    for mode in (
        FLOAT32_DOT_TF32X3,
        FLOAT32_DOT_BF16X9,
        FLOAT32_DOT_BF16X6,
        FLOAT32_DOT_BF16X3,
        FLOAT32_DOT_IEEE,
        FLOAT32_DOT_TF32,
    )
    if mode in _TRITON_ALLOWED_DOT_PRECISIONS
)
FLOAT32_DOT_SETTINGS = (FLOAT32_DOT_AUTO, *FLOAT32_DOT_PRECISIONS)
COMPENSATED_FLOAT32_DOTS = tuple(
    mode
    for mode in (FLOAT32_DOT_TF32X3, FLOAT32_DOT_BF16X9, FLOAT32_DOT_BF16X6, FLOAT32_DOT_BF16X3)
    if mode in _TRITON_ALLOWED_DOT_PRECISIONS
)
_FLOAT32_DOT_TO_CODE = {mode: index for index, mode in enumerate(FLOAT32_DOT_PRECISIONS)}


def _validate_float32_dot_precision(precision: str) -> str:
    if not isinstance(precision, str) or precision not in FLOAT32_DOT_SETTINGS:
        valid = ", ".join(repr(item) for item in FLOAT32_DOT_SETTINGS)
        raise ValueError(f"float32_dot_precision must be one of {valid}; got {precision!r}")
    return precision


def _capability_auto_float32_dot(major: int, minor: int) -> str:
    if major < 8:
        return FLOAT32_DOT_IEEE
    if major == 8:
        # SM80 has an 8x TF32-to-FP32 ratio; SM86/SM87/SM89 (128 FP32 cores/SM) has <= 2x.
        return FLOAT32_DOT_TF32X3 if minor == 0 else FLOAT32_DOT_IEEE
    if major == 9:
        return FLOAT32_DOT_TF32X3
    return FLOAT32_DOT_BLACKWELL


@cache
def _cached_cuda_auto_float32_dot(index: int) -> str:
    major, minor = torch.cuda.get_device_capability(index)
    return _capability_auto_float32_dot(int(major), int(minor))


def auto_float32_dot_precision(
    target: tuple[int, int] | TargetDescriptor | torch.device | None = None,
) -> str:
    r"""Select the device-optimal ``"highest"``-tier Triton FP32 ``tl.dot`` precision."""
    if isinstance(target, tuple):
        major, minor = target
        return _capability_auto_float32_dot(int(major), int(minor))
    if isinstance(target, TargetDescriptor):
        arch = target.architecture
        if target.backend != "cuda" or not arch.startswith("sm") or not arch[2:].isdigit():
            return FLOAT32_DOT_IEEE
        digits = int(arch[2:])
        return supported_triton_dot_precision(_capability_auto_float32_dot(digits // 10, digits % 10), target)
    if isinstance(target, torch.device):
        if target.type != "cuda" or not torch.cuda.is_available():
            return FLOAT32_DOT_IEEE
        index = torch.cuda.current_device() if target.index is None else target.index
        return _cached_cuda_auto_float32_dot(index)
    if not torch.cuda.is_available():
        return FLOAT32_DOT_IEEE
    return _cached_cuda_auto_float32_dot(torch.cuda.current_device())


def _resolve_float32_dot_precision(
    float32_dot: str | None = None,
    target: tuple[int, int] | TargetDescriptor | torch.device | None = None,
) -> str:
    selected = get_float32_dot_precision() if float32_dot is None else _validate_float32_dot_precision(float32_dot)
    return auto_float32_dot_precision(target) if selected == FLOAT32_DOT_AUTO else selected


class _Float32DotLocal(threading.local):
    def __init__(self) -> None:
        self.stack: list[str] = []


_float32_dot_local = _Float32DotLocal()
_FLOAT32_DOT_TLS_KEY = "oops.float32_dot_precision"
_float32_dot_precision = _validate_float32_dot_precision(os.environ.get("OOPS_FLOAT32_DOT_PRECISION", FLOAT32_DOT_AUTO))


def get_float32_dot_precision() -> str:
    r"""Return the current thread's Triton FP32 dot precision, falling back to the process default."""
    stack = _float32_dot_local.stack
    if not stack and not is_compiling() and torch._C._is_key_in_tls(_FLOAT32_DOT_TLS_KEY):
        stack = torch._C._get_obj_in_tls(_FLOAT32_DOT_TLS_KEY)
    return stack[-1] if stack else _float32_dot_precision


def set_float32_dot_precision(precision: str) -> None:
    r"""Set the process-wide Triton ``tl.dot`` FP32 precision used under PyTorch ``"highest"`` matmul precision."""
    global _float32_dot_precision
    _float32_dot_precision = _validate_float32_dot_precision(precision)
    if _float32_dot_local.stack:
        _float32_dot_local.stack[-1] = _float32_dot_precision


@contextmanager
def float32_dot_precision(precision: str) -> Iterator[None]:
    r"""Override Triton FP32 dot precision on this thread. Tasks on the same thread share the override."""
    stack = _float32_dot_local.stack
    stack.append(_validate_float32_dot_precision(precision))
    inherited = None
    if len(stack) == 1:
        # A CUDA autograd worker can inherit the caller's stack through PyTorch TLS.
        # Keep the worker's override private and restore the inherited stack on exit.
        if torch._C._is_key_in_tls(_FLOAT32_DOT_TLS_KEY):
            inherited = torch._C._get_obj_in_tls(_FLOAT32_DOT_TLS_KEY)
        torch._C._stash_obj_in_tls(_FLOAT32_DOT_TLS_KEY, stack)
    try:
        yield
    finally:
        stack.pop()
        if inherited is not None:
            torch._C._stash_obj_in_tls(_FLOAT32_DOT_TLS_KEY, inherited)
        elif not stack:
            torch._C._remove_obj_from_tls(_FLOAT32_DOT_TLS_KEY)


_NATIVE_MATMUL_STATE_VERSION = 1
_NATIVE_MATMUL_DOMAINS = {
    torch.float32: NativeMatmulDomain.FP32,
    torch.float16: NativeMatmulDomain.FP16,
    torch.bfloat16: NativeMatmulDomain.BF16,
}
_NATIVE_MATMUL_FP32_DOMAIN = int(NativeMatmulDomain.FP32)
_NATIVE_MATMUL_FP16_DOMAIN = int(NativeMatmulDomain.FP16)
_NATIVE_MATMUL_BF16_DOMAIN = int(NativeMatmulDomain.BF16)
_NATIVE_MATMUL_TRITON_FP32_DOMAIN = int(NativeMatmulDomain.TRITON_FP32)
_NATIVE_MATMUL_DOMAIN_MASK = int(
    NativeMatmulDomain.FP32 | NativeMatmulDomain.FP16 | NativeMatmulDomain.BF16 | NativeMatmulDomain.TRITON_FP32
)

# Token bits: version [56:62], controls [8:55], domains [0:7]; bit 63 is clear.
_NATIVE_MATMUL_STATE_VERSION_SHIFT = 56
_NATIVE_MATMUL_STATE_VERSION_MASK = 0x7F << _NATIVE_MATMUL_STATE_VERSION_SHIFT
_NATIVE_MATMUL_FP32_TF32 = 1 << 8
_NATIVE_MATMUL_FP16_REDUCED_REDUCTION = 1 << 9
_NATIVE_MATMUL_FP16_SPLIT_K_REDUCTION = 1 << 10
_NATIVE_MATMUL_FP16_ACCUMULATION = 1 << 11
_NATIVE_MATMUL_BF16_REDUCED_REDUCTION = 1 << 12
_NATIVE_MATMUL_BF16_SPLIT_K_REDUCTION = 1 << 13
_NATIVE_MATMUL_FP32_DOT_SHIFT = 14
_NATIVE_MATMUL_FP32_DOT_MASK = 0x7 << _NATIVE_MATMUL_FP32_DOT_SHIFT
_NATIVE_MATMUL_STATE_PAYLOAD_MASK = (
    _NATIVE_MATMUL_DOMAIN_MASK
    | _NATIVE_MATMUL_FP32_TF32
    | _NATIVE_MATMUL_FP16_REDUCED_REDUCTION
    | _NATIVE_MATMUL_FP16_SPLIT_K_REDUCTION
    | _NATIVE_MATMUL_FP16_ACCUMULATION
    | _NATIVE_MATMUL_BF16_REDUCED_REDUCTION
    | _NATIVE_MATMUL_BF16_SPLIT_K_REDUCTION
    | _NATIVE_MATMUL_FP32_DOT_MASK
)
_NATIVE_MATMUL_STATE_MASK = _NATIVE_MATMUL_STATE_VERSION_MASK | _NATIVE_MATMUL_STATE_PAYLOAD_MASK


def native_matmul_domain(dtype: torch.dtype) -> NativeMatmulDomain:
    r"""Return the mutable precision domain for one native CUDA matmul operand dtype."""
    try:
        return _NATIVE_MATMUL_DOMAINS[dtype]
    except KeyError:
        raise unsupported("native_matmul_domain", "has no native matmul precision controls", dtype=dtype) from None


def triton_matmul_domain(dtype: torch.dtype) -> NativeMatmulDomain:
    r"""Return the mutable precision domain for one Triton ``tl.dot`` operand dtype."""
    domain = native_matmul_domain(dtype)
    return domain | NativeMatmulDomain.TRITON_FP32 if dtype is torch.float32 else domain


def current_native_matmul_precision_state(domains: int | NativeMatmulDomain, float32_dot: str | None = None) -> int:
    r"""Read a versioned token for the requested mutable native CUDA matmul state."""
    selected = int(domains)
    if selected <= 0 or selected & ~_NATIVE_MATMUL_DOMAIN_MASK:
        raise ValueError(f"invalid native matmul precision domains: {selected}")
    matmul = torch.backends.cuda.matmul
    state = (_NATIVE_MATMUL_STATE_VERSION << _NATIVE_MATMUL_STATE_VERSION_SHIFT) | selected
    if selected & (_NATIVE_MATMUL_FP32_DOMAIN | _NATIVE_MATMUL_TRITON_FP32_DOMAIN):
        fp32 = _scoped_float32_matmul_state()
        if fp32 == "tf32":
            state |= _NATIVE_MATMUL_FP32_TF32
        elif fp32 == "ieee":
            if selected & _NATIVE_MATMUL_TRITON_FP32_DOMAIN:
                dot_mode = _resolve_float32_dot_precision(float32_dot)
                state |= _FLOAT32_DOT_TO_CODE[dot_mode] << _NATIVE_MATMUL_FP32_DOT_SHIFT
        else:
            raise unsupported(
                "native matmul precision",
                "received an unknown effective scoped FP32 precision",
                precision=fp32,
            )
    if selected & _NATIVE_MATMUL_FP16_DOMAIN:
        state |= int(matmul.allow_fp16_reduced_precision_reduction) * _NATIVE_MATMUL_FP16_REDUCED_REDUCTION
        state |= int(matmul.allow_fp16_reduced_precision_reduction_split_k) * _NATIVE_MATMUL_FP16_SPLIT_K_REDUCTION
        state |= int(matmul.allow_fp16_accumulation) * _NATIVE_MATMUL_FP16_ACCUMULATION
    if selected & _NATIVE_MATMUL_BF16_DOMAIN:
        state |= int(matmul.allow_bf16_reduced_precision_reduction) * _NATIVE_MATMUL_BF16_REDUCED_REDUCTION
        state |= int(matmul.allow_bf16_reduced_precision_reduction_split_k) * _NATIVE_MATMUL_BF16_SPLIT_K_REDUCTION
    return state


@torch.compiler.assume_constant_result
def _captured_native_matmul_precision_state_only(domains: int) -> int:
    return current_native_matmul_precision_state(domains)


@torch.compiler.assume_constant_result
def _captured_native_matmul_precision_state_triton(domains: int, float32_dot: str) -> int:
    return current_native_matmul_precision_state(domains, float32_dot)


def captured_native_matmul_precision_state(domains: int | NativeMatmulDomain) -> int:
    r"""Capture native matmul state in a compiled semantic custom-op ABI."""
    selected = int(domains)
    if selected & _NATIVE_MATMUL_TRITON_FP32_DOMAIN:
        return _captured_native_matmul_precision_state_triton(selected, get_float32_dot_precision())
    return _captured_native_matmul_precision_state_only(selected)


def require_native_matmul_precision_state(operator: str, expected: int) -> None:
    r"""Reject a semantic phase when mutable native matmul state changed after capture."""
    if type(expected) is not int:
        _invalid_native_matmul_state(expected)
    current = current_native_matmul_precision_state(_native_matmul_domains_from_state(expected))
    if current != expected:
        raise unsupported(
            operator,
            "requires native matmul precision state to remain unchanged for one operator execution",
            forward_precision=expected,
            backward_precision=current,
        )


def native_matmul_fp16_accumulation_enabled(state: int) -> bool:
    r"""Decode the validated FP16 accumulation control from a native-matmul state token."""
    if type(state) is not int:
        _invalid_native_matmul_state(state)
    domains = _native_matmul_domains_from_state(state)
    if not domains & _NATIVE_MATMUL_FP16_DOMAIN:
        raise ValueError("native matmul state does not carry the FP16 domain")
    return bool(state & _NATIVE_MATMUL_FP16_ACCUMULATION)


def triton_dot_precision(dtype: torch.dtype, float32_dot: str | None, state: int) -> str:
    r"""Resolve one Triton dot lowering from a captured native precision-state token."""
    if dtype in HALF_DTYPES:
        return FLOAT32_DOT_IEEE
    if dtype is not torch.float32:
        raise unsupported("triton_dot_precision", "has no implemented Triton dot precision policy", dtype=dtype)
    domains = _native_matmul_domains_from_state(state)
    if not (domains & (_NATIVE_MATMUL_FP32_DOMAIN | _NATIVE_MATMUL_TRITON_FP32_DOMAIN)):
        raise ValueError("FP32 Triton dot precision requires the FP32 native-matmul state domain")
    if state & _NATIVE_MATMUL_FP32_TF32:
        return FLOAT32_DOT_TF32
    if float32_dot is not None:
        return _resolve_float32_dot_precision(float32_dot)
    if not (domains & _NATIVE_MATMUL_TRITON_FP32_DOMAIN):
        raise ValueError("FP32 Triton dot precision requires the TRITON_FP32 precision-state domain")
    code = (state & _NATIVE_MATMUL_FP32_DOT_MASK) >> _NATIVE_MATMUL_FP32_DOT_SHIFT
    if code >= len(FLOAT32_DOT_PRECISIONS):
        _invalid_native_matmul_state(state)
    return FLOAT32_DOT_PRECISIONS[code]


def require_triton_dot_precision(
    operator: str,
    dtype: torch.dtype,
    float32_dot: str | None,
    expected: str,
) -> None:
    r"""Reject a captured precision policy that differs from the active policy."""
    if dtype in HALF_DTYPES:
        if float32_dot is not None:
            _validate_float32_dot_precision(float32_dot)
        current = FLOAT32_DOT_IEEE
    elif dtype is torch.float32:
        current = _current_triton_float32_dot_precision(_resolve_float32_dot_precision(float32_dot))
    else:
        raise unsupported(operator, "has no implemented Triton dot precision policy", dtype=dtype)
    if current != expected:
        raise unsupported(
            operator,
            "requires effective Triton dot precision to match the captured forward lowering",
            captured_precision=expected,
            current_precision=current,
        )


@torch.compiler.assume_constant_result
def _matmul_precision(dtype: torch.dtype, float32_dot: str) -> str:
    if dtype in HALF_DTYPES:
        return FLOAT32_DOT_IEEE
    if dtype is torch.float32:
        return _current_triton_float32_dot_precision(_resolve_float32_dot_precision(float32_dot))
    raise unsupported("matmul_precision", "has no implemented Triton dot precision policy", dtype=dtype)


def matmul_precision(dtype: torch.dtype, float32_dot: str | None = None) -> str:
    r"""Return the dot precision for ``dtype`` under the active CUDA matmul policy."""
    if dtype in HALF_DTYPES and float32_dot is None:
        return FLOAT32_DOT_IEEE
    selected = get_float32_dot_precision() if float32_dot is None else _validate_float32_dot_precision(float32_dot)
    return _matmul_precision(dtype, selected)


def supported_triton_dot_precision(precision: str, target: TargetDescriptor) -> str:
    r"""Fall back to IEEE dot lowering when ``target`` lacks the required Tensor Core ISA."""
    if precision in (FLOAT32_DOT_TF32, FLOAT32_DOT_TF32X3) and "tf32_tensor_core" not in target.features:
        return FLOAT32_DOT_IEEE
    if (
        precision in (FLOAT32_DOT_BF16X3, FLOAT32_DOT_BF16X6, FLOAT32_DOT_BF16X9)
        and "bf16_tensor_core" not in target.features
    ):
        return FLOAT32_DOT_IEEE
    return precision


def _scoped_float32_matmul_state() -> str:
    r"""Resolve the effective scoped CUDA matmul setting without reading deprecated allow_tf32."""
    backend = torch.backends.cuda.matmul.fp32_precision
    if backend != "none":
        return backend
    generic = torch.backends.fp32_precision  # type: ignore[attr-defined]
    if generic != "none":
        return generic
    # Unspecified scoped controls inherit IEEE.
    return "ieee"


def _invalid_native_matmul_state(state: object) -> None:
    raise unsupported(
        "native matmul precision",
        "received an invalid or stale precision-state ABI",
        state=state,
    )


def _native_matmul_domains_from_state(state: int) -> int:
    version = (state & _NATIVE_MATMUL_STATE_VERSION_MASK) >> _NATIVE_MATMUL_STATE_VERSION_SHIFT
    domains = state & _NATIVE_MATMUL_DOMAIN_MASK
    if state < 0 or state & ~_NATIVE_MATMUL_STATE_MASK or version != _NATIVE_MATMUL_STATE_VERSION or domains == 0:
        _invalid_native_matmul_state(state)
    return domains


def _current_triton_float32_dot_precision(float32_dot: str) -> str:
    r"""Map the live effective scoped FP32 setting without constructing a native-state token."""
    fp32 = _scoped_float32_matmul_state()
    if fp32 == "tf32":
        return "tf32"
    if fp32 == "ieee":
        return float32_dot
    raise unsupported("triton_dot_precision", "received an unknown FP32 precision state", state=fp32)
