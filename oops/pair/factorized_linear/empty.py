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

from oops.runtime import empty_contiguous, is_tracing


def _empty_factorized_linear(pair, token, weight, bias, shape, dtype):
    if is_tracing(pair):
        return _empty_factorized(pair, token, weight, bias, list(shape), dtype)
    return _EmptyFactorizedLinear.apply(pair, token, weight, bias, shape, dtype)


def _empty_output(pair, token, weight, bias, shape, dtype):
    del token, weight, bias
    return empty_contiguous(shape, device=pair.device, dtype=dtype)


def _empty_setup(ctx, inputs, output):
    del output
    ctx.gradient_metadata = tuple(
        None if value is None else (value.shape, value.device, value.dtype) for value in inputs[:4]
    )
    ctx.set_materialize_grads(False)


def _empty_backward(ctx, upstream):
    grads = tuple(
        (
            torch.zeros((), device=spec[1], dtype=spec[2]).expand(spec[0])
            if needed and spec is not None and upstream is not None
            else None
        )
        for spec, needed in zip(ctx.gradient_metadata, ctx.needs_input_grad[:4], strict=True)
    )
    return (*grads, None, None)


_empty_factorized = torch.library.custom_op(
    "oops::_factorized_linear_empty",
    _empty_output,
    mutates_args=(),
    schema="(Tensor pair, Tensor token, Tensor weight, Tensor? bias, SymInt[] shape, ScalarType dtype) -> Tensor",
)
_empty_factorized.register_fake(_empty_output)
_empty_factorized.register_autograd(_empty_backward, setup_context=_empty_setup)

_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
_NEGATIVE_DISPATCH.impl("_factorized_linear_empty", torch.library.fallthrough_kernel)


class _EmptyFactorizedLinear(torch.autograd.Function):
    generate_vmap_rule = True

    forward = staticmethod(_empty_output)
    backward = staticmethod(_empty_backward)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _empty_setup(ctx, inputs, output)
        ctx.save_for_forward(output)

    @staticmethod
    def jvp(ctx, *_tangents):
        (output,) = ctx.saved_tensors
        return empty_contiguous(output.shape, device=output.device, dtype=output.dtype)
