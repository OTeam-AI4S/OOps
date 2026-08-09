# OOps
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from oops.runtime import cuda_device_context, is_compiling, is_external_fake, require_integer, require_shape
from oops.sparse.csr import CSRGraph

type AtomTokenPlanKind = Literal["regular", "sorted"]


@dataclass(frozen=True, slots=True)
class AtomTokenPlan:

    kind: AtomTokenPlanKind
    num_tokens: int
    width: int
    uniform_width: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("regular", "sorted"):
            raise ValueError(f"unknown atom-token plan kind: {self.kind}")
        num_tokens = require_integer(self.num_tokens, "num_tokens")
        width = require_integer(self.width, "width")
        require_shape(num_tokens >= 0, "atom-token plan num_tokens must be non-negative")
        require_shape(width > 0, "atom-token plan width must be positive")
        uniform_valid = self.uniform_width == 0
        if self.kind == "sorted":
            uniform_valid = uniform_valid | (self.uniform_width == width)
        require_shape(uniform_valid, "implicit offsets require a uniform sorted segment plan")
        object.__setattr__(self, "num_tokens", num_tokens)
        object.__setattr__(self, "width", width)


def atom_token_plan(kind: AtomTokenPlanKind, num_tokens: int, width: int, uniform_width: int = 0) -> AtomTokenPlan:
    if not is_compiling() and all(type(size) is int for size in (num_tokens, width, uniform_width)):
        return _cached_atom_token_plan(kind, num_tokens, width, uniform_width)
    return AtomTokenPlan(kind, num_tokens, width, uniform_width)


@dataclass(frozen=True, slots=True, eq=False)
class AtomTokenSortedLayout:
    r"""``permutation[s]`` identifies the original atom at sorted position ``s``.

    ``inverse_permutation`` undoes that ordering; offsets bound sorted tokens.
    ``max_atoms_per_token`` is the largest offset gap.
    """

    sorted_atom_to_token: Tensor
    token_offsets: Tensor
    max_atoms_per_token: int
    permutation: Tensor | None = None
    inverse_permutation: Tensor | None = None

    def __post_init__(self) -> None:
        if self.sorted_atom_to_token.dtype != torch.long or self.sorted_atom_to_token.dim() != 1:
            raise ValueError("sorted_atom_to_token must be a 1-D long tensor")
        if not self.sorted_atom_to_token.is_contiguous():
            raise ValueError("sorted_atom_to_token must be contiguous")
        atoms = self.sorted_atom_to_token.numel()
        if self.token_offsets.dtype != torch.long or self.token_offsets.dim() != 1:
            raise ValueError("token_offsets must be a 1-D long tensor")
        require_shape(self.token_offsets.numel() > 0, "token_offsets must have shape (num_tokens + 1,)")
        if self.token_offsets.device != self.sorted_atom_to_token.device:
            raise ValueError("token_offsets must be on the same device as sorted_atom_to_token")
        max_atoms_per_token = require_integer(self.max_atoms_per_token, "max_atoms_per_token")
        require_shape(max_atoms_per_token > 0, "max_atoms_per_token must be positive")
        object.__setattr__(self, "max_atoms_per_token", max_atoms_per_token)
        if (self.permutation is None) != (self.inverse_permutation is None):
            raise ValueError("permutation and inverse_permutation must be given together")
        for name, tensor in (
            ("permutation", self.permutation),
            ("inverse_permutation", self.inverse_permutation),
        ):
            if tensor is None:
                continue
            _check_sorted_layout_permutation(tensor, name, atoms)
            if tensor.device != self.sorted_atom_to_token.device:
                raise ValueError(f"{name} must be on the same device as sorted_atom_to_token")


@dataclass(frozen=True, slots=True, eq=False)
class AtomTokenLayout:
    r"""Describe a shared local atom-to-token mapping and reusable layout metadata.

    Args:
        atom_to_token: One-dimensional long indices shaped ``(A,)``.
        num_tokens: Non-negative token count.
        atoms_per_token: Optional positive width declaring the canonical
            mapping ``atom_index // atoms_per_token``. Its atom count must be
            ``num_tokens * atoms_per_token``.
        sorted_layout: Optional sorted mapping, token offsets, and paired
            permutations for an irregular layout, with the same atom count
            and device as ``atom_to_token``.

    Attributes:
        atom_to_token: Caller-owned mapping tensor.
        num_tokens: Declared token extent.
        atoms_per_token: Canonical regular width, or None.
        sorted_layout: Reordering metadata, or None.

    Raises:
        ValueError: Index rank/dtype, token extent, declared regular width,
            or sorted metadata shapes/devices are inconsistent.

    Notes:
        Construction checks tensor metadata, not all index values. Regular
        and sorted declarations are trusted: use ``regular`` or
        ``from_atom_to_token`` to construct them and ``validate_atom_to_token``
        for untrusted contents. The dataclass is frozen, but its tensors are
        mutable; callers must keep trusted declarations consistent with them.
        Instances compare by identity because tensor value equality is
        ambiguous for a metadata container.

    Examples:
        >>> from oops import AtomTokenLayout
        >>> layout = AtomTokenLayout.regular(2, 2)
        >>> layout.atom_to_token.tolist()
        [0, 0, 1, 1]
    """

    atom_to_token: Tensor
    num_tokens: int
    atoms_per_token: int | None = None
    sorted_layout: AtomTokenSortedLayout | None = None

    def __post_init__(self) -> None:
        if self.atom_to_token.dtype != torch.long:
            raise ValueError("atom_to_token must be a long tensor")
        if self.atom_to_token.dim() != 1:
            raise ValueError("atom_to_token must be a 1-D tensor")
        num_tokens = require_integer(self.num_tokens, "num_tokens")
        require_shape(num_tokens >= 0, "num_tokens must be non-negative")
        require_shape(
            (num_tokens > 0) | (self.atom_to_token.numel() == 0),
            "atom_to_token must be empty when num_tokens is zero",
        )
        object.__setattr__(self, "num_tokens", num_tokens)

        if self.sorted_layout is not None:
            sorted_layout = self.sorted_layout
            require_shape(
                sorted_layout.sorted_atom_to_token.numel() == self.atom_to_token.numel(),
                "sorted_layout must reorder exactly as many atoms as atom_to_token",
            )
            if sorted_layout.sorted_atom_to_token.device != self.atom_to_token.device:
                raise ValueError("sorted_layout must be on the same device as atom_to_token")
            require_shape(
                sorted_layout.token_offsets.numel() == num_tokens + 1,
                "sorted_layout token_offsets size must equal num_tokens + 1",
            )

        if self.atoms_per_token is None:
            return
        atoms_per_token = require_integer(self.atoms_per_token, "atoms_per_token")
        require_shape(atoms_per_token > 0, "atoms_per_token must be positive")
        require_shape(
            self.atom_to_token.numel() == num_tokens * atoms_per_token,
            "regular atom_to_token size must equal num_tokens * atoms_per_token",
        )
        object.__setattr__(self, "atoms_per_token", atoms_per_token)

    @classmethod
    def regular(
        cls,
        num_tokens: int,
        atoms_per_token: int,
        *,
        device: torch.device | str | None = None,
    ) -> AtomTokenLayout:
        r"""Construct the canonical contiguous atom-to-token layout.

        Args:
            num_tokens: Non-negative number of tokens.
            atoms_per_token: Positive number of consecutive atoms for each token.
            device: Mapping device; None follows PyTorch's default device.

        Returns:
            An ``AtomTokenLayout`` with long indices
            ``arange(num_tokens * atoms_per_token) // atoms_per_token`` and
            trusted regular metadata.

        Raises:
            ValueError: Counts are non-integer, ``num_tokens`` is negative, or
                ``atoms_per_token`` is not positive.

        Examples:
            >>> from oops import AtomTokenLayout
            >>> AtomTokenLayout.regular(2, 2).atom_to_token.tolist()
            [0, 0, 1, 1]
        """
        num_tokens = require_integer(num_tokens, "num_tokens")
        atoms_per_token = require_integer(atoms_per_token, "atoms_per_token")
        require_shape(num_tokens >= 0, "num_tokens must be non-negative")
        require_shape(atoms_per_token > 0, "atoms_per_token must be positive")
        atom_to_token = _regular_mapping(num_tokens, atoms_per_token, device)
        return cls(atom_to_token, num_tokens, atoms_per_token)

    @classmethod
    def from_atom_to_token(
        cls,
        atom_to_token: Tensor,
        *,
        num_tokens: int | None = None,
        detect_regular: bool = True,
        sort: bool = False,
    ) -> AtomTokenLayout:
        r"""Build reusable layout metadata from existing atom-to-token indices.

        Args:
            atom_to_token: One-dimensional long mapping shaped ``(A,)``.
            num_tokens: Token count; inferred from the maximum id when omitted,
                with zero tokens for an empty mapping.
            detect_regular: Check for canonical contiguous ordering and record
                its ``atoms_per_token`` when present.
            sort: Record sorted metadata and stable permutations for a layout
                not detected as regular. An already sorted mapping needs no
                permutation.

        Returns:
            An ``AtomTokenLayout`` retaining the input mapping and optional
            regular or sorted metadata on its device.

        Raises:
            ValueError: The mapping rank/dtype or declared extent is invalid,
                or checked CPU sorted construction receives out-of-range ids.

        Notes:
            Inferring token count, detecting regularity, or sorting metadata can
            inspect CUDA contents on the host. Build reusable layouts upstream;
            this construction is not a full-graph operator. Without ``sort=True``,
            arbitrary index contents are not validated by construction. CUDA
            sorted metadata may be absent for out-of-range ids; validate untrusted
            indices explicitly.

        Examples:
            >>> import torch
            >>> from oops import AtomTokenLayout
            >>> mapping = torch.tensor([1, 0, 1])
            >>> layout = AtomTokenLayout.from_atom_to_token(mapping, num_tokens=2, sort=True)
            >>> layout.sorted_layout.sorted_atom_to_token.tolist()
            [0, 1, 1]
        """
        if atom_to_token.dtype != torch.long:
            raise ValueError("atom_to_token must be a long tensor")
        if atom_to_token.dim() != 1:
            raise ValueError("atom_to_token must be a 1-D tensor")
        tokens = _num_tokens(atom_to_token, num_tokens)
        atoms_per_token = _regular_atoms_per_token(atom_to_token, tokens) if detect_regular else None
        sorted_layout = None
        if atoms_per_token is None and tokens > 0 and atom_to_token.numel() > 0:
            if sort:
                sorted_layout = _sorted_atom_token_layout(
                    atom_to_token,
                    tokens,
                    sort=not _is_nondecreasing(atom_to_token),
                )
            elif (
                detect_regular
                and not is_compiling()
                and not is_external_fake(atom_to_token)
                and _is_in_bounds_nondecreasing(atom_to_token, tokens)
            ):
                sorted_layout = _sorted_atom_token_layout(atom_to_token, tokens, sort=False)
        return cls(atom_to_token, tokens, atoms_per_token, sorted_layout)


def validate_atom_to_token(
    atom_to_token: Tensor | AtomTokenLayout,
    *,
    num_tokens: int | None = None,
) -> None:
    r"""Validate token-id range and any declared canonical regular layout.

    Args:
        atom_to_token: Long indices shaped ``(A,)`` or ``(..., A)``, or an
            ``AtomTokenLayout`` carrying its token count and optional regular
            width.
        num_tokens: Token count, required for bare indices. If supplied with
            a layout, it must equal the layout's count.

    Returns:
        None when every index lies in ``[0, num_tokens)`` and a declared
        regular width exactly matches ``atom_index // atoms_per_token``.

    Raises:
        ValueError: Rank/dtype/count is invalid, an id is outside its extent,
            or a regular declaration disagrees with the mapping. Content
            errors include the offending position and value.

    Notes:
        CPU and CUDA mappings are accepted. CUDA validation synchronizes with
        the host and is not full-graph traceable. Validate reusable metadata
        where it is constructed. Invalid mappings are outside transfer
        operators' numerical contract. Sorted-layout permutations are not
        checked here.

    Examples:
        >>> import torch
        >>> from oops import validate_atom_to_token
        >>> validate_atom_to_token(torch.tensor([0, 0, 1]), num_tokens=2)
    """
    atoms_per_token = None
    if isinstance(atom_to_token, AtomTokenLayout):
        if num_tokens is not None and require_integer(num_tokens, "num_tokens") != atom_to_token.num_tokens:
            raise ValueError("num_tokens must match AtomTokenLayout.num_tokens")
        atoms_per_token = atom_to_token.atoms_per_token
        num_tokens = atom_to_token.num_tokens
        atom_to_token = atom_to_token.atom_to_token
    if atom_to_token.dtype != torch.long:
        raise ValueError("atom_to_token must be a long tensor")
    if atom_to_token.dim() < 1:
        raise ValueError("atom_to_token must have shape (N_atom,) or (..., N_atom)")
    if num_tokens is None:
        raise ValueError("num_tokens is required to check a bare atom_to_token index")
    tokens = require_integer(num_tokens, "num_tokens")
    if tokens < 0:
        raise ValueError("num_tokens must be non-negative")
    if atom_to_token.numel() == 0:
        return

    # A matching canonical layout also proves the range. Only locate offending
    # atoms on the error path, keeping successful CUDA validation to one sync.
    if atoms_per_token is not None:
        expected = _regular_mapping(tokens, atoms_per_token, atom_to_token.device)
        if torch.equal(atom_to_token, expected):
            return
    low_token, high_token = torch.stack(torch.aminmax(atom_to_token)).tolist()
    if low_token < 0:
        low_atom = atom_to_token.argmin().item()
        raise ValueError(f"every atom_to_token entry must lie in [0, {tokens}), got [{low_atom}] = {low_token}")
    if high_token >= tokens:
        high_atom = atom_to_token.argmax().item()
        raise ValueError(f"every atom_to_token entry must lie in [0, {tokens}), got [{high_atom}] = {high_token}")
    if atoms_per_token is not None:
        irregular_atom = (atom_to_token != expected).max(dim=0).indices.item()
        irregular_token = atom_to_token[irregular_atom].item()
        raise ValueError(
            f"atoms_per_token={atoms_per_token} means atom_to_token[i] == i // {atoms_per_token}, got "
            f"[{irregular_atom}] = {irregular_token} where {irregular_atom // atoms_per_token} was expected"
        )


@lru_cache(maxsize=256)
def _cached_atom_token_plan(kind: AtomTokenPlanKind, num_tokens: int, width: int, uniform_width: int) -> AtomTokenPlan:
    return AtomTokenPlan(kind, num_tokens, width, uniform_width)


def _num_tokens(atom_to_token: Tensor, num_tokens: int | None) -> int:
    if num_tokens is not None:
        return require_integer(num_tokens, "num_tokens")
    if atom_to_token.numel() == 0:
        return 0
    return int(atom_to_token.max().item()) + 1


def _regular_mapping(num_tokens: int, width: int, device: torch.device | str | None) -> Tensor:
    atoms = num_tokens * width
    mapping = torch.arange(atoms, device=device, dtype=torch.long)
    if not statically_known_true(atoms == 0):
        mapping.div_(width, rounding_mode="floor")
    return mapping


def _regular_atoms_per_token(atom_to_token: Tensor, num_tokens: int) -> int | None:
    atoms = atom_to_token.numel()
    if num_tokens <= 0 or atoms % num_tokens:
        return None
    atoms_per_token = atoms // num_tokens
    if atoms_per_token <= 0:
        return None
    expected = _regular_mapping(num_tokens, atoms_per_token, atom_to_token.device)
    return atoms_per_token if torch.equal(atom_to_token, expected) else None


def _is_nondecreasing(atom_to_token: Tensor) -> bool:
    if atom_to_token.numel() < 2:
        return True
    return bool(torch.all(atom_to_token[1:] >= atom_to_token[:-1]).item())


def _is_in_bounds_nondecreasing(atom_to_token: Tensor, num_tokens: int) -> bool:
    atoms = atom_to_token.numel()
    if atoms == 0 or num_tokens <= 0:
        return False
    in_bounds = (atom_to_token[0] >= 0) & (atom_to_token[-1] < num_tokens)
    if atoms >= 2:
        in_bounds = in_bounds & torch.all(atom_to_token[1:] >= atom_to_token[:-1])
    return bool(in_bounds.item())


def _sorted_atom_token_layout(
    atom_to_token: Tensor,
    num_tokens: int,
    *,
    sort: bool,
) -> AtomTokenSortedLayout | None:
    if atom_to_token.numel() == 0 or num_tokens <= 0:
        return None
    if sort and atom_to_token.is_cuda:
        from ._stable_radix import _stable_atom_ordering

        # The token extent bounds the significant radix digits. Check unclamped
        # input limits alongside the segment width before exposing any metadata.
        with cuda_device_context(atom_to_token.device):
            permutation, token_offsets = _stable_atom_ordering(
                atom_to_token.resolve_neg(), num_tokens, compact_order=True
            )
        permutation = permutation.long()
        minimum, maximum = torch.aminmax(atom_to_token)
        sorted_atom_to_token = atom_to_token.index_select(0, permutation)
    else:
        graph = CSRGraph.from_edges(atom_to_token, num_rows=num_tokens, sort=sort)
        token_offsets = graph.row_offsets
        sorted_atom_to_token = graph.segment_ids
        assert sorted_atom_to_token is not None
        permutation = graph.source_index
        minimum, maximum = sorted_atom_to_token[0], sorted_atom_to_token[-1]
    counts = token_offsets[1:] - token_offsets[:-1]
    low, high, max_atoms_per_token = torch.stack((minimum, maximum, counts.max())).tolist()
    if low < 0 or high >= num_tokens or max_atoms_per_token <= 0:
        return None
    return AtomTokenSortedLayout(
        sorted_atom_to_token=sorted_atom_to_token.contiguous(),
        token_offsets=token_offsets.to(dtype=torch.long),
        max_atoms_per_token=max_atoms_per_token,
        permutation=permutation,
        inverse_permutation=None if permutation is None else _inverse_atom_permutation(permutation),
    )


def _inverse_atom_permutation(permutation: Tensor) -> Tensor:
    if permutation.is_cuda:
        from .triton.layout import invert_permutation

        return invert_permutation(permutation)
    positions = torch.arange(permutation.numel(), dtype=torch.long, device=permutation.device)
    return torch.empty_like(permutation).scatter_(0, permutation, positions)


def _check_sorted_layout_permutation(tensor: Tensor, name: str, atoms: int) -> None:
    if tensor.dtype != torch.long or tensor.dim() != 1:
        raise ValueError(f"{name} must be a 1-D long tensor")
    require_shape(tensor.numel() == atoms, f"{name} must have one entry per atom")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
