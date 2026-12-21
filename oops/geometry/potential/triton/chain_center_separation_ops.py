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

import math

import torch
import torch.autograd.forward_ad as forward_ad
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import (
    broadcast_shapes,
    empty_contiguous,
    forward_mode_active,
    functorch_transforms_active,
    independent_grad_views,
    is_compiling,
    native_autograd,
    needs_grad,
    plain_tensor_call,
)

from ..layout import fast_broadcast_shapes
from ..native import _chain_center_separation_native
from .chain_center_separation_generic import (
    _check_chain_center_separation_backward_determinism,
    _check_chain_center_separation_forward_determinism,
    _run_chain_center_separation_backward,
    _run_chain_center_separation_forward,
)


def _storage_chains(num_chains: int) -> int:
    return torch.sym_max(num_chains, 1) if isinstance(num_chains, torch.SymInt) else max(num_chains, 1)


def _chain_center_separation_fake_metadata(
    coordinates: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    *,
    compute_gradient: bool,
) -> tuple[tuple[int, ...], int, int, torch.dtype]:
    pair_shape = broadcast_shapes(
        (*coordinates.shape[:-2], chain_pair_index.shape[1]),
        lower_bound.shape,
        slope.shape,
        symbolic=True,
    )
    energy_shape = pair_shape[:-1]
    energy_rows = math.prod(energy_shape)
    broadcast_pairs = pair_shape[-1]
    batches = math.prod(coordinates.shape[:-2])
    work_dtype = torch.float64 if coordinates.dtype is torch.float64 else torch.float32
    _check_chain_center_separation_forward_determinism(
        batches,
        coordinates.shape[-2],
        energy_rows,
        broadcast_pairs,
        compute_gradient=compute_gradient,
        warn=False,
    )
    if statically_known_true((energy_rows == 0) | (broadcast_pairs == 0)):
        return energy_shape, 0, 0, work_dtype
    storage_chains = _storage_chains(num_chains)
    return energy_shape, batches, storage_chains, work_dtype


@torch.library.custom_op(
    "oops::_chain_center_separation_energy_forward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor coordinates, Tensor atom_chain, Tensor atom_mask, SymInt num_chains, "
    "Tensor chain_pair_index, Tensor lower_bound, Tensor slope) -> (Tensor, Tensor, Tensor)",
)
def _chain_center_separation_energy_forward(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    energy, _, centers, counts = _run_chain_center_separation_forward(
        coordinates, atom_chain, atom_mask, num_chains, chain_pair_index, lower_bound, slope, compute_gradient=False
    )
    return energy, centers, counts


@_chain_center_separation_energy_forward.register_fake
def _chain_center_separation_energy_forward_fake(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    del atom_chain, atom_mask
    energy_shape, batches, storage_chains, work_dtype = _chain_center_separation_fake_metadata(
        coordinates, num_chains, chain_pair_index, lower_bound, slope, compute_gradient=False
    )
    device = coordinates.device
    return (
        empty_contiguous(energy_shape, device=device, dtype=coordinates.dtype),
        empty_contiguous((batches, storage_chains, 3), device=device, dtype=work_dtype),
        empty_contiguous((storage_chains,), device=device, dtype=torch.int64),
    )


@torch.library.custom_op(
    "oops::_chain_center_separation_gradient_forward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor coordinates, Tensor atom_chain, Tensor atom_mask, SymInt num_chains, "
    "Tensor chain_pair_index, Tensor lower_bound, Tensor slope) -> (Tensor, Tensor, Tensor, Tensor)",
)
def _chain_center_separation_gradient_forward(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    energy, atom_gradient, centers, counts = _run_chain_center_separation_forward(
        coordinates, atom_chain, atom_mask, num_chains, chain_pair_index, lower_bound, slope, compute_gradient=True
    )
    assert atom_gradient is not None
    return energy, atom_gradient, centers, counts


@_chain_center_separation_gradient_forward.register_fake
def _chain_center_separation_gradient_forward_fake(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del atom_chain, atom_mask
    energy_shape, batches, storage_chains, work_dtype = _chain_center_separation_fake_metadata(
        coordinates, num_chains, chain_pair_index, lower_bound, slope, compute_gradient=True
    )
    device = coordinates.device
    return (
        empty_contiguous(energy_shape, device=device, dtype=coordinates.dtype),
        empty_contiguous(coordinates.shape, device=device, dtype=coordinates.dtype),
        empty_contiguous((batches, storage_chains, 3), device=device, dtype=work_dtype),
        empty_contiguous((storage_chains,), device=device, dtype=torch.int64),
    )


@torch.library.custom_op(
    "oops::_chain_center_separation_backward",
    mutates_args=(),
    device_types="cuda",
    schema="(Tensor centers, Tensor counts, Tensor atom_chain, Tensor atom_mask, Tensor chain_pair_index, "
    "Tensor lower_bound, Tensor slope, Tensor? upstream_energy, Tensor? upstream_atom_gradient, "
    "SymInt[] coordinates_shape, bool need_coordinates, bool need_lower_bound, bool need_slope) -> "
    "(Tensor?, Tensor?, Tensor?)",
)
def _chain_center_separation_backward(
    centers: Tensor,
    counts: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    upstream_energy: Tensor | None,
    upstream_atom_gradient: Tensor | None,
    coordinates_shape: list[int],
    need_coordinates: bool,
    need_lower_bound: bool,
    need_slope: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    return _run_chain_center_separation_backward(
        centers,
        counts,
        atom_chain,
        atom_mask,
        chain_pair_index,
        lower_bound,
        slope,
        upstream_energy,
        upstream_atom_gradient,
        tuple(coordinates_shape),
        need_coordinates,
        need_lower_bound,
        need_slope,
    )


@_chain_center_separation_backward.register_fake
def _chain_center_separation_backward_fake(
    centers: Tensor,
    counts: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    upstream_energy: Tensor | None,
    upstream_atom_gradient: Tensor | None,
    coordinates_shape: list[int],
    need_coordinates: bool,
    need_lower_bound: bool,
    need_slope: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    del centers, counts, atom_chain, atom_mask, upstream_energy
    coords_tuple = tuple(coordinates_shape)
    batches = math.prod(coords_tuple[:-2])
    num_atoms = coords_tuple[-2]
    pair_shape = broadcast_shapes(
        (*coords_tuple[:-2], chain_pair_index.shape[1]),
        lower_bound.shape,
        slope.shape,
        symbolic=True,
    )
    energy_rows = math.prod(pair_shape[:-1])
    broadcast_pairs = pair_shape[-1]
    _check_chain_center_separation_backward_determinism(
        batches,
        num_atoms,
        energy_rows,
        broadcast_pairs,
        lower_bound.numel(),
        slope.numel(),
        has_upstream_atom_gradient=upstream_atom_gradient is not None,
        need_coordinates=need_coordinates,
        need_lower_bound=need_lower_bound,
        need_slope=need_slope,
        warn=False,
    )
    device = lower_bound.device
    dtype = lower_bound.dtype
    return (
        empty_contiguous(coords_tuple, device=device, dtype=dtype) if need_coordinates else None,
        empty_contiguous(lower_bound.shape, device=device, dtype=dtype) if need_lower_bound else None,
        empty_contiguous(slope.shape, device=device, dtype=dtype) if need_slope else None,
    )


def _chain_center_separation_higher_order_backward(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    needs: tuple[bool, bool, bool],
    upstream_energy: Tensor | None,
    upstream_atom_gradient: Tensor | None,
    *,
    compute_gradient: bool,
) -> tuple[Tensor | None, None, None, None, None, Tensor | None, Tensor | None]:
    operands = (coordinates, lower_bound, slope)
    with native_autograd():
        leaves = tuple(
            operand.detach().requires_grad_() if need and not operand.requires_grad else operand
            for operand, need in zip(operands, needs, strict=True)
        )
        views = independent_grad_views(leaves, needs)
        active = tuple(view for view, need in zip(views, needs, strict=True) if need and view is not None)
        if not active:
            return None, None, None, None, None, None, None
        coord_view, lower_view, slope_view = (
            view if view is not None else operand for view, operand in zip(views, operands, strict=True)
        )
        result = _chain_center_separation_native(
            coord_view,
            atom_chain,
            atom_mask,
            num_chains,
            chain_pair_index,
            lower_view,
            slope_view,
            compute_gradient,
        )
        if compute_gradient:
            assert isinstance(result, tuple)
            energy, atom_gradient = result
            pairs = [
                (out, up)
                for out, up in ((energy, upstream_energy), (atom_gradient, upstream_atom_gradient))
                if up is not None and out.requires_grad
            ]
        else:
            assert isinstance(result, Tensor)
            pairs = [(result, upstream_energy)] if upstream_energy is not None and result.requires_grad else []
        if not pairs:
            grad_coordinates, grad_lower_bound, grad_slope = (
                torch.zeros_like(operand) if need else None for operand, need in zip(operands, needs, strict=True)
            )
            return grad_coordinates, None, None, None, None, grad_lower_bound, grad_slope
        outputs, cotangents = zip(*pairs, strict=True)
        computed = iter(
            torch.autograd.grad(
                outputs,
                active,
                cotangents,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
                materialize_grads=True,
            )
        )
    grad_coordinates, grad_lower_bound, grad_slope = (next(computed) if need else None for need in needs)
    return grad_coordinates, None, None, None, None, grad_lower_bound, grad_slope


def _chain_center_separation_energy_setup_context(ctx, inputs, output):
    coordinates, atom_chain, atom_mask, num_chains, chain_pair_index, lower_bound, slope = inputs
    _energy, centers, counts = output
    ctx.mark_non_differentiable(centers, counts)
    ctx.set_materialize_grads(False)
    ctx.coordinates_shape = tuple(coordinates.shape)
    ctx.num_chains = num_chains
    ctx.pair_broadcast_shape = None
    ctx.save_for_backward(coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope)
    ctx.eager = False


def _chain_center_separation_energy_autograd_backward(
    ctx,
    upstream,
    _upstream_centers=None,
    _upstream_counts=None,
):
    if upstream is None:
        return None, None, None, None, None, None, None
    coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope = ctx.saved_tensors
    need_coordinates = ctx.needs_input_grad[0]
    need_lower_bound = ctx.needs_input_grad[5]
    need_slope = ctx.needs_input_grad[6]
    if torch.is_grad_enabled() or forward_mode_active(upstream):
        return _chain_center_separation_higher_order_backward(
            coordinates,
            atom_chain,
            atom_mask,
            ctx.num_chains,
            chain_pair_index,
            lower_bound,
            slope,
            (need_coordinates, need_lower_bound, need_slope),
            upstream,
            None,
            compute_gradient=False,
        )
    if ctx.eager:
        grad_coordinates, grad_lower_bound, grad_slope = _run_chain_center_separation_backward(
            centers,
            counts,
            atom_chain,
            atom_mask,
            chain_pair_index,
            lower_bound,
            slope,
            upstream,
            None,
            ctx.coordinates_shape,
            need_coordinates,
            need_lower_bound,
            need_slope,
            pair_broadcast_shape=ctx.pair_broadcast_shape,
            allow_shared_storage=True,
        )
    else:
        grad_coordinates, grad_lower_bound, grad_slope = _chain_center_separation_backward(
            centers,
            counts,
            atom_chain,
            atom_mask,
            chain_pair_index,
            lower_bound,
            slope,
            upstream,
            None,
            list(ctx.coordinates_shape),
            need_coordinates,
            need_lower_bound,
            need_slope,
        )
    return grad_coordinates, None, None, None, None, grad_lower_bound, grad_slope


torch.library.register_autograd(
    _chain_center_separation_energy_forward,
    _chain_center_separation_energy_autograd_backward,
    setup_context=_chain_center_separation_energy_setup_context,
)


def _chain_center_separation_gradient_setup_context(ctx, inputs, output):
    coordinates, atom_chain, atom_mask, num_chains, chain_pair_index, lower_bound, slope = inputs
    _energy, _atom_gradient, centers, counts = output
    ctx.mark_non_differentiable(centers, counts)
    ctx.set_materialize_grads(False)
    ctx.coordinates_shape = tuple(coordinates.shape)
    ctx.num_chains = num_chains
    ctx.pair_broadcast_shape = None
    ctx.save_for_backward(coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope)
    ctx.eager = False


def _chain_center_separation_gradient_autograd_backward(
    ctx,
    upstream_energy,
    upstream_atom_gradient,
    _upstream_centers=None,
    _upstream_counts=None,
):
    if upstream_energy is None and upstream_atom_gradient is None:
        return None, None, None, None, None, None, None
    coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope = ctx.saved_tensors
    need_coordinates = ctx.needs_input_grad[0]
    need_lower_bound = ctx.needs_input_grad[5] and upstream_energy is not None
    need_slope = ctx.needs_input_grad[6]
    if torch.is_grad_enabled() or forward_mode_active(upstream_energy, upstream_atom_gradient):
        return _chain_center_separation_higher_order_backward(
            coordinates,
            atom_chain,
            atom_mask,
            ctx.num_chains,
            chain_pair_index,
            lower_bound,
            slope,
            (need_coordinates, need_lower_bound, need_slope),
            upstream_energy,
            upstream_atom_gradient,
            compute_gradient=True,
        )
    if ctx.eager:
        grad_coordinates, grad_lower_bound, grad_slope = _run_chain_center_separation_backward(
            centers,
            counts,
            atom_chain,
            atom_mask,
            chain_pair_index,
            lower_bound,
            slope,
            upstream_energy,
            upstream_atom_gradient,
            ctx.coordinates_shape,
            need_coordinates,
            need_lower_bound,
            need_slope,
            pair_broadcast_shape=ctx.pair_broadcast_shape,
            allow_shared_storage=True,
        )
    else:
        grad_coordinates, grad_lower_bound, grad_slope = _chain_center_separation_backward(
            centers,
            counts,
            atom_chain,
            atom_mask,
            chain_pair_index,
            lower_bound,
            slope,
            upstream_energy,
            upstream_atom_gradient,
            list(ctx.coordinates_shape),
            need_coordinates,
            need_lower_bound,
            need_slope,
        )
    return grad_coordinates, None, None, None, None, grad_lower_bound, grad_slope


torch.library.register_autograd(
    _chain_center_separation_gradient_forward,
    _chain_center_separation_gradient_autograd_backward,
    setup_context=_chain_center_separation_gradient_setup_context,
)


class _EagerChainCenterSeparationEnergy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coordinates,
        atom_chain,
        atom_mask,
        num_chains,
        chain_pair_index,
        lower_bound,
        slope,
    ):
        energy, _, centers, counts = _run_chain_center_separation_forward(
            coordinates,
            atom_chain,
            atom_mask,
            num_chains,
            chain_pair_index,
            lower_bound,
            slope,
            compute_gradient=False,
            allow_shared_storage=True,
        )
        ctx.set_materialize_grads(False)
        ctx.coordinates_shape = tuple(coordinates.shape)
        ctx.num_chains = num_chains
        ctx.pair_broadcast_shape = (
            *energy.shape,
            fast_broadcast_shapes((chain_pair_index.shape[1],), lower_bound.shape[-1:], slope.shape[-1:])[-1],
        )
        ctx.save_for_backward(coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope)
        ctx.eager = True
        return energy

    @staticmethod
    def backward(ctx, upstream):
        return _chain_center_separation_energy_autograd_backward(ctx, upstream)


class _EagerChainCenterSeparationGradient(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coordinates,
        atom_chain,
        atom_mask,
        num_chains,
        chain_pair_index,
        lower_bound,
        slope,
    ):
        energy, atom_gradient, centers, counts = _run_chain_center_separation_forward(
            coordinates,
            atom_chain,
            atom_mask,
            num_chains,
            chain_pair_index,
            lower_bound,
            slope,
            compute_gradient=True,
            allow_shared_storage=True,
        )
        assert atom_gradient is not None
        ctx.set_materialize_grads(False)
        ctx.coordinates_shape = tuple(coordinates.shape)
        ctx.num_chains = num_chains
        ctx.pair_broadcast_shape = (
            *energy.shape,
            fast_broadcast_shapes((chain_pair_index.shape[1],), lower_bound.shape[-1:], slope.shape[-1:])[-1],
        )
        ctx.save_for_backward(coordinates, centers, counts, atom_chain, atom_mask, chain_pair_index, lower_bound, slope)
        ctx.eager = True
        return energy, atom_gradient

    @staticmethod
    def backward(ctx, upstream_energy, upstream_atom_gradient):
        return _chain_center_separation_gradient_autograd_backward(ctx, upstream_energy, upstream_atom_gradient)


_NEGATIVE_DISPATCH = torch.library.Library("oops", "IMPL", "Negative")
for _op in (
    "_chain_center_separation_energy_forward",
    "_chain_center_separation_gradient_forward",
    "_chain_center_separation_backward",
):
    _NEGATIVE_DISPATCH.impl(_op, torch.library.fallthrough_kernel)


def triton_chain_center_separation(
    coordinates: Tensor,
    atom_chain: Tensor,
    atom_mask: Tensor,
    num_chains: int,
    chain_pair_index: Tensor,
    lower_bound: Tensor,
    slope: Tensor,
    *,
    compute_gradient: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    tensors = (coordinates, atom_chain, atom_mask, chain_pair_index, lower_bound, slope)
    arguments = (coordinates, atom_chain, atom_mask, num_chains, chain_pair_index, lower_bound, slope)
    if forward_ad._current_level < 0 and plain_tensor_call(*tensors):
        if needs_grad(coordinates, lower_bound, slope):
            if compute_gradient:
                return _EagerChainCenterSeparationGradient.apply(*arguments)
            return _EagerChainCenterSeparationEnergy.apply(*arguments)
        energy, atom_gradient, _, _ = _run_chain_center_separation_forward(
            *arguments, compute_gradient=compute_gradient, allow_shared_storage=True
        )
        if compute_gradient:
            assert atom_gradient is not None
            return energy, atom_gradient
        return energy
    if forward_mode_active(coordinates, lower_bound, slope) or (not is_compiling() and functorch_transforms_active()):
        pair_shape = fast_broadcast_shapes(
            (*coordinates.shape[:-2], chain_pair_index.shape[1]),
            lower_bound.shape,
            slope.shape,
        )
        _check_chain_center_separation_forward_determinism(
            math.prod(coordinates.shape[:-2]),
            coordinates.shape[-2],
            math.prod(pair_shape[:-1]),
            pair_shape[-1],
            compute_gradient=compute_gradient,
            warn=True,
        )
        return _chain_center_separation_native(*arguments, compute_gradient)
    if compute_gradient:
        energy, atom_gradient, _, _ = _chain_center_separation_gradient_forward(*arguments)
        return energy, atom_gradient
    energy, _, _ = _chain_center_separation_energy_forward(*arguments)
    return energy
