# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from ._edition import _warn_internal_users
from ._errors import OOpsUnsupportedError
from ._version import __version__

_warn_internal_users()

__all__ = [
    "OOpsUnsupportedError",
    "__version__",
]
