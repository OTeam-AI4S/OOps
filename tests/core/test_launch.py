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

import pytest
import torch

from oops.core import (
    CoreLaunchContext,
    CoreLaunchRule,
    CoreTileConfig,
    LaunchProfile,
    LaunchProfileDelta,
    TargetDescriptor,
    TargetProfile,
    TargetResources,
    TargetSelector,
    select_core_tile,
    select_launch_candidates,
)


def _target(
    architecture: str,
    *,
    backend: str = "cuda",
    variant: str | None = None,
    features: frozenset[str] = frozenset(),
) -> TargetDescriptor:
    return TargetDescriptor(
        backend=backend,
        architecture=architecture,
        variant=variant,
        features=features,
        resources=TargetResources(shared_memory_per_block=1),
    )


class TestCoreLaunch:
    @pytest.mark.parametrize(
        ("context", "constraints", "matches"),
        [
            (CoreLaunchContext(num_rows=64, channels=32), {}, True),
            (
                CoreLaunchContext(num_rows=64, channels=32, tokens=512, dtype=torch.bfloat16),
                {"min_tokens": 512, "dtypes": (torch.bfloat16,)},
                True,
            ),
            (CoreLaunchContext(num_rows=64, channels=32), {"min_tokens": 512}, False),
            (CoreLaunchContext(num_rows=64, channels=32, tokens=256), {"min_tokens": 512}, False),
            (
                CoreLaunchContext(num_rows=64, channels=32, tokens=512, dtype=torch.float16),
                {"min_tokens": 512, "dtypes": (torch.bfloat16,)},
                False,
            ),
        ],
        ids=["unconstrained", "matching", "missing", "below-minimum", "wrong-dtype"],
    )
    def test_predicates(self, context: CoreLaunchContext, constraints: dict, matches: bool) -> None:
        assert CoreLaunchRule(CoreTileConfig("matched", block_rows=32), **constraints).is_preferred(context) is matches

    def test_selection(self) -> None:
        default = CoreTileConfig("default", block_rows=16)
        target_default = CoreTileConfig("target-default", block_rows=16)
        first = CoreTileConfig("first", block_rows=32)
        second = CoreTileConfig("second", block_rows=64)
        context = CoreLaunchContext(num_rows=2048, channels=128)
        generic: LaunchProfile[CoreLaunchContext, CoreTileConfig] = LaunchProfile(
            default,
            (CoreLaunchRule(second, min_rows=512),),
        )
        sm80 = TargetProfile(
            TargetSelector(backend="cuda", architectures=("sm80",)),
            LaunchProfileDelta(rules=(CoreLaunchRule(first, min_rows=1024),), default=target_default),
        )
        target = _target("sm80")

        assert select_core_tile(context, generic, target=target, target_deltas=(sm80,)) == first
        assert select_core_tile(CoreLaunchContext(768, 128), generic, target=target, target_deltas=(sm80,)) == second
        small = CoreLaunchContext(1, 1)
        candidates = select_launch_candidates(small, generic, target_deltas=(sm80,))
        expected = {target_default, first, second, default}
        assert len(candidates) == len(expected) and set(candidates) == expected
        assert select_core_tile(small, generic, target=target, target_deltas=(sm80,)) == target_default
        assert select_core_tile(context, generic, target=_target("sm90"), target_deltas=(sm80,)) == second

    def test_selector_matches_target(self) -> None:
        selector = TargetSelector(
            backend="cuda",
            architectures=("sm90",),
            variants=("a",),
            required_features=frozenset(("tensor_memory",)),
        )
        assert selector.matches(_target("sm90", variant="a", features=frozenset(("tensor_memory",))))
        assert not selector.matches(_target("sm90", features=frozenset(("tensor_memory",))))
        assert not selector.matches(_target("sm90", variant="a"))
        assert not selector.matches(
            _target("sm90", backend="rocm", variant="a", features=frozenset(("tensor_memory",)))
        )
