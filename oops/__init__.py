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

from ._edition import _warn_internal_users
from ._errors import OOpsUnsupportedError
from ._version import __version__
from .atom.layout import AtomTokenLayout, validate_atom_to_token
from .atom.transfer.atom_to_token_mean import atom_to_token_mean
from .atom.transfer.token_to_atom_broadcast import token_to_atom_broadcast
from .atom.window.token_pair_to_atom_window_gather import token_pair_to_atom_window_gather
from .attention.gate.gate_attention_output import gate_attention_output
from .attention.pair_bias.gated_pair_bias_attention import gated_pair_bias_attention
from .attention.pair_bias.pair_bias_attention import pair_bias_attention
from .attention.triangle.triangle_attention import triangle_attention
from .equivariant.clebsch_gordan import clebsch_gordan
from .equivariant.irreps import Irrep, Irreps
from .equivariant.se3_basis.se3_basis import se3_basis
from .equivariant.spherical_harmonics.spherical_harmonics import spherical_harmonics
from .equivariant.tensor_product.equivariant_tensor_product import equivariant_tensor_product
from .equivariant.tensor_product.instructions import TensorProductInstruction, degree_dimension
from .equivariant.tensor_product.plan import TensorProductPlan
from .equivariant.tensor_product.tensor_product import tensor_product
from .equivariant.tensor_product.weighted_tensor_product import weighted_tensor_product
from .equivariant.tensor_product.weighted_tensor_product_csr_sum import weighted_tensor_product_csr_sum
from .feedforward.swiglu.grouped_swiglu import grouped_swiglu
from .feedforward.swiglu.swiglu import swiglu
from .feedforward.transition.transition import transition
from .geometry.alignment.affine_gap_alignment import affine_gap_alignment
from .geometry.dihedral.indexed_signed_dihedral import indexed_signed_dihedral, indexed_signed_dihedral_with_gradient
from .geometry.distance.indexed_distance import indexed_distance, indexed_distance_with_gradient
from .geometry.knn.masked_knn import masked_knn
from .geometry.lddt.inter_residue_lddt_counts import inter_residue_lddt_counts
from .geometry.norm.smoothed_vector_norm import smoothed_vector_norm
from .geometry.potential.chain_center_separation import chain_center_separation
from .geometry.potential.linear_flat_bottom_derivative import linear_flat_bottom_derivative
from .geometry.potential.linear_flat_bottom_energy import linear_flat_bottom_energy
from .geometry.search.gdt_paths import gdt_paths
from .geometry.search.tm_fit_weights import tm_fit_weights
from .geometry.search.tm_search import tm_search
from .losses.cross_entropy.cross_entropy import cross_entropy
from .losses.smooth_lddt.smooth_lddt_loss import smooth_lddt_loss
from .mask.pair_mask_from_msa_mask import pair_mask_from_msa_mask
from .mask.pair_mask_from_token_mask import pair_mask_from_token_mask
from .matmul.grouped_mm import grouped_mm
from .moe.moe_combine import moe_combine
from .moe.moe_dispatch import moe_dispatch
from .moe.routed_swiglu import routed_swiglu
from .msa.categorical_projection.categorical_msa_projection import categorical_msa_projection
from .msa.outer_product_mean.outer_product_mean import outer_product_mean
from .msa.pair_weighted_average.pair_weighted_average import pair_weighted_average
from .normalization.adaptive_layer_norm.adaptive_layer_norm import adaptive_layer_norm
from .normalization.layer_norm.layer_norm import layer_norm
from .pair.factorized_linear.factorized_linear import factorized_linear
from .pair.norm_projection.norm_projection import norm_projection
from .pair.triangle_multiplication.triangle_multiplication import triangle_multiplication
from .reduction.weighted_mean.weighted_mean import weighted_mean
from .runtime import float32_dot_precision, get_float32_dot_precision, set_float32_dot_precision
from .sparse.csr import CSRGraph, regular_csr_graph, validate_csr_metadata
from .sparse.indexed.indexed_sum import indexed_sum
from .sparse.segment.segment_softmax_csr import segment_softmax_csr
from .sparse.segment.segment_sum_csr import segment_sum_csr

_warn_internal_users()

__all__ = [
    "AtomTokenLayout",
    "CSRGraph",
    "Irrep",
    "Irreps",
    "OOpsUnsupportedError",
    "TensorProductInstruction",
    "TensorProductPlan",
    "__version__",
    "adaptive_layer_norm",
    "affine_gap_alignment",
    "atom_to_token_mean",
    "categorical_msa_projection",
    "chain_center_separation",
    "clebsch_gordan",
    "cross_entropy",
    "degree_dimension",
    "equivariant_tensor_product",
    "factorized_linear",
    "float32_dot_precision",
    "gate_attention_output",
    "gated_pair_bias_attention",
    "gdt_paths",
    "get_float32_dot_precision",
    "grouped_mm",
    "grouped_swiglu",
    "indexed_distance",
    "indexed_distance_with_gradient",
    "indexed_signed_dihedral",
    "indexed_signed_dihedral_with_gradient",
    "indexed_sum",
    "inter_residue_lddt_counts",
    "layer_norm",
    "linear_flat_bottom_derivative",
    "linear_flat_bottom_energy",
    "masked_knn",
    "moe_combine",
    "moe_dispatch",
    "norm_projection",
    "outer_product_mean",
    "pair_bias_attention",
    "pair_mask_from_msa_mask",
    "pair_mask_from_token_mask",
    "pair_weighted_average",
    "regular_csr_graph",
    "routed_swiglu",
    "se3_basis",
    "segment_softmax_csr",
    "segment_sum_csr",
    "set_float32_dot_precision",
    "smooth_lddt_loss",
    "smoothed_vector_norm",
    "spherical_harmonics",
    "swiglu",
    "tensor_product",
    "tm_fit_weights",
    "tm_search",
    "token_pair_to_atom_window_gather",
    "token_to_atom_broadcast",
    "transition",
    "triangle_attention",
    "triangle_multiplication",
    "validate_atom_to_token",
    "validate_csr_metadata",
    "weighted_mean",
    "weighted_tensor_product",
    "weighted_tensor_product_csr_sum",
]
