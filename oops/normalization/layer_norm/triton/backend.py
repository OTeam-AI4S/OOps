# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from . import generic, kernel

LAYER_NORM_STATE_FIELDS = 3
layer_norm_epsilon = generic._layer_norm_epsilon
layer_norm_apply_rstd = kernel._layer_norm_apply_rstd
layer_norm_state = kernel._layer_norm_state
layer_norm_value = kernel._layer_norm_value
load_layer_norm_state = kernel._load_layer_norm_state
store_layer_norm_state = kernel._store_layer_norm_state
layer_norm_row_addressing = generic._row_addressing
layer_norm_row_bases = kernel._row_bases

layer_norm_forward_into = generic._layer_norm_forward_into
layer_norm_backward = generic._backward
