# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Errors raised by OOps operators."""

from __future__ import annotations


class OOpsUnsupportedError(NotImplementedError):
    r"""Signal that an operator cannot serve the requested execution contract.

    Operators use this ``NotImplementedError`` subclass for unsupported devices,
    dtypes, layouts, launch limits, differentiation modes, or precision states.
    Invalid argument relationships may instead raise ``ValueError`` or ``TypeError``.
    Modules with a documented native fallback may catch this exception.
    """
