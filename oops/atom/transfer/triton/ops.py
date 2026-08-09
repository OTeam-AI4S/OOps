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

from .assignment_ops import (
    _assignment_contract_cuda,
    _assignment_contract_cuda_fake,
    _assignment_vjp_finish_cuda,
    _assignment_vjp_finish_cuda_fake,
    _AssignmentContractAD,
    _contract_backward,
    _contract_setup_context,
    _vmap_assignment_contract,
    _vmap_assignment_contract_impl,
    triton_assignment_contract,
)
from .broadcast_ops import (
    _NEGATIVE_DISPATCH,
    _dense_broadcast_backward,
    _dense_broadcast_setup_context,
    _dense_token_to_atom_broadcast_cuda,
    _dense_token_to_atom_broadcast_cuda_fake,
    _DenseTokenBroadcastAD,
    _nested_broadcast_backward,
    _nested_broadcast_setup_context,
    _nested_token_to_atom_broadcast_cuda,
    _nested_token_to_atom_broadcast_cuda_fake,
    _NestedTokenBroadcastAD,
    _vmap_dense_broadcast,
    _vmap_dense_broadcast_impl,
    triton_token_to_atom_broadcast_dense,
    triton_token_to_atom_broadcast_nested,
)
from .reduce_dense_ops import (
    _dense_atom_to_token_reduce_backward_cuda,
    _dense_atom_to_token_reduce_backward_cuda_fake,
    _dense_atom_to_token_reduce_cuda,
    _dense_atom_to_token_reduce_cuda_fake,
    _dense_reduce_backward,
    _dense_reduce_setup_context,
    _DenseAtomReduceAD,
    _vmap_dense_reduce,
    _vmap_dense_reduce_impl,
    triton_atom_to_token_reduce_dense,
)
from .reduce_nested_ops import (
    _nested_atom_to_token_reduce_backward_cuda,
    _nested_atom_to_token_reduce_backward_cuda_fake,
    _nested_atom_to_token_reduce_cuda,
    _nested_atom_to_token_reduce_cuda_fake,
    _nested_reduce_backward,
    _nested_reduce_setup_context,
    triton_atom_to_token_reduce_nested,
)

__all__ = [
    "_AssignmentContractAD",
    "_DenseAtomReduceAD",
    "_DenseTokenBroadcastAD",
    "_NEGATIVE_DISPATCH",
    "_NestedTokenBroadcastAD",
    "_assignment_contract_cuda",
    "_assignment_contract_cuda_fake",
    "_assignment_vjp_finish_cuda",
    "_assignment_vjp_finish_cuda_fake",
    "_contract_backward",
    "_contract_setup_context",
    "_dense_atom_to_token_reduce_backward_cuda",
    "_dense_atom_to_token_reduce_backward_cuda_fake",
    "_dense_atom_to_token_reduce_cuda",
    "_dense_atom_to_token_reduce_cuda_fake",
    "_dense_broadcast_backward",
    "_dense_broadcast_setup_context",
    "_dense_reduce_backward",
    "_dense_reduce_setup_context",
    "_dense_token_to_atom_broadcast_cuda",
    "_dense_token_to_atom_broadcast_cuda_fake",
    "_nested_atom_to_token_reduce_backward_cuda",
    "_nested_atom_to_token_reduce_backward_cuda_fake",
    "_nested_atom_to_token_reduce_cuda",
    "_nested_atom_to_token_reduce_cuda_fake",
    "_nested_broadcast_backward",
    "_nested_broadcast_setup_context",
    "_nested_reduce_backward",
    "_nested_reduce_setup_context",
    "_nested_token_to_atom_broadcast_cuda",
    "_nested_token_to_atom_broadcast_cuda_fake",
    "_vmap_assignment_contract",
    "_vmap_assignment_contract_impl",
    "_vmap_dense_broadcast",
    "_vmap_dense_broadcast_impl",
    "_vmap_dense_reduce",
    "_vmap_dense_reduce_impl",
    "triton_assignment_contract",
    "triton_atom_to_token_reduce_dense",
    "triton_atom_to_token_reduce_nested",
    "triton_token_to_atom_broadcast_dense",
    "triton_token_to_atom_broadcast_nested",
]
