# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from oops.core import TargetDescriptor, TargetSelector

_SM89 = TargetSelector(backend="cuda", architectures=("sm89",))


def _supports_target(target: TargetDescriptor) -> bool:
    return _SM89.matches(target)
