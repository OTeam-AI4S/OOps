# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch

from ..coefficients import coupling_coefficients


@dataclass(frozen=True, slots=True)
class BasisOutput:
    key: str
    shape: tuple[int, int, int]
    per_edge: int
    kind: int


def _basis_frequency_offset(fixed_degree: int, other_degree: int) -> int:
    lower = min(other_degree, fixed_degree + 1)
    return lower * lower + max(other_degree - lower, 0) * (2 * fixed_degree + 1)


@torch.compiler.assume_constant_result
def _basis_outputs(max_degree: int, padded: bool, fully_fused: bool) -> tuple[BasisOutput, ...]:
    return _cached_basis_outputs(max_degree, padded, fully_fused)


@lru_cache(maxsize=128)
def _cached_basis_outputs(max_degree: int, padded: bool, fully_fused: bool) -> tuple[BasisOutput, ...]:
    bands = range(max_degree + 1)
    width = (max_degree + 1) ** 2
    shapes = [
        (f"{incoming},{outgoing}", (2 * incoming + 1, 2 * min(incoming, outgoing) + 1, 2 * outgoing + 1 + int(padded)))
        for incoming in bands
        for outgoing in bands
    ]
    shapes.extend(
        (
            f"out{outgoing}_fused",
            (width, _basis_frequency_offset(outgoing, max_degree + 1), 2 * outgoing + 1 + int(padded)),
        )
        for outgoing in bands
    )
    shapes.extend(
        (f"in{incoming}_fused", (2 * incoming + 1, _basis_frequency_offset(incoming, max_degree + 1), width))
        for incoming in bands
    )
    if fully_fused:
        shapes.append(("fully_fused", (width, sum(_basis_frequency_offset(d, max_degree + 1) for d in bands), width)))
    return tuple(
        BasisOutput(key, shape, prod(shape), index if max_degree else 0) for index, (key, shape) in enumerate(shapes)
    )


@lru_cache(maxsize=32)
def _basis_coefficients(max_degree: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...], int]:
    bands = range(max_degree + 1)
    offsets: list[int] = []
    entries: list[list[tuple[int, float]]] = []
    for incoming in bands:
        incoming_width = 2 * incoming + 1
        for outgoing in bands:
            outgoing_width = 2 * outgoing + 1
            frequencies = 2 * min(incoming, outgoing) + 1
            offsets.append(len(entries))
            pair_entries: list[list[tuple[int, float]]] = [
                [] for _ in range(incoming_width * frequencies * outgoing_width)
            ]
            for factor, harmonic in enumerate(range(abs(incoming - outgoing), incoming + outgoing + 1)):
                shape, values = coupling_coefficients(harmonic, incoming, outgoing)
                for order in range(shape[0]):
                    for i in range(incoming_width):
                        for o in range(outgoing_width):
                            coefficient = values[(order * incoming_width + i) * outgoing_width + o]
                            if coefficient:
                                index = (i * frequencies + factor) * outgoing_width + o
                                pair_entries[index].append((harmonic * harmonic + order, coefficient))
            entries.extend(pair_entries)
    terms = max(map(len, entries))
    indices, values = [], []
    for entry in entries:
        for index, coefficient in entry:
            indices.append(index)
            values.append(coefficient)
        indices.extend([-1] * (terms - len(entry)))
        values.extend([0.0] * (terms - len(entry)))
    return tuple(offsets), tuple(indices), tuple(values), terms


@lru_cache(maxsize=32)
def _basis_slots(max_degree: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    r"""Locate the active rectangle and coefficient rows for each output frequency."""
    offsets, _, _, _ = _basis_coefficients(max_degree)
    bands = max_degree + 1
    pairs = bands * bands
    groups: list[list[int]] = [[] for _ in range(pairs + 2 * bands + 1)]
    # The fully fused layout groups frequencies first by output degree, then input degree.
    for outgoing in range(bands):
        for incoming in range(bands):
            pair = incoming * bands + outgoing
            rows, columns = 2 * incoming + 1, 2 * outgoing + 1
            count = 2 * min(incoming, outgoing) + 1
            for group, row, column in (
                (pair, 0, 0),
                (pairs + outgoing, incoming**2, 0),
                (pairs + bands + incoming, 0, outgoing**2),
                (-1, incoming**2, outgoing**2),
            ):
                for factor in range(count):
                    base = offsets[pair] + factor * columns
                    groups[group].extend((row, row + rows, column, column + columns, base, count * columns))
    starts: list[int] = []
    slots: list[int] = []
    for entries in groups:
        starts.append(len(slots) // 6)
        slots.extend(entries)
    return tuple(starts), tuple(slots)


@lru_cache(maxsize=32)
def _adjoint_coefficients(max_degree: int) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[float, ...]]:
    offsets, harmonic_indices, coefficients, terms = _basis_coefficients(max_degree)
    bands = range(max_degree + 1)
    placements: list[tuple[int, int]] = []
    cell_indices: list[int] = []
    weights: list[float] = []
    for incoming in bands:
        for outgoing in bands:
            pair_id = incoming * len(bands) + outgoing
            cells = (2 * incoming + 1) * (2 * min(incoming, outgoing) + 1) * (2 * outgoing + 1)
            first = abs(incoming - outgoing) ** 2
            last = (incoming + outgoing + 1) ** 2
            entries: list[list[tuple[int, float]]] = [[] for _ in range(last - first)]
            for cell in range(cells):
                start = (offsets[pair_id] + cell) * terms
                for offset in range(start, start + terms):
                    harmonic = harmonic_indices[offset]
                    if harmonic >= 0:
                        entries[harmonic - first].append((cell, coefficients[offset]))
            terms_per_harmonic = max(map(len, entries))
            placements.append((len(cell_indices), terms_per_harmonic))
            for row in entries:
                for cell, coefficient in row:
                    cell_indices.append(cell)
                    weights.append(coefficient)
                cell_indices.extend([-1] * (terms_per_harmonic - len(row)))
                weights.extend([0.0] * (terms_per_harmonic - len(row)))
    return tuple(placements), tuple(cell_indices), tuple(weights)
