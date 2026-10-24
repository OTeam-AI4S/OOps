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

import contextlib
import threading

import pytest
import torch

from oops import (
    float32_dot_precision,
    get_float32_dot_precision,
    grouped_mm,
    set_float32_dot_precision,
)


class TestFloat32DotPrecision:
    def test_state_and_context(self) -> None:
        assert get_float32_dot_precision() == "auto"
        for mode in ("auto", "tf32", "tf32x3", "ieee"):
            try:
                set_float32_dot_precision(mode)
                assert get_float32_dot_precision() == mode
            finally:
                set_float32_dot_precision("auto")
        with float32_dot_precision("ieee"):
            with contextlib.suppress(RuntimeError), float32_dot_precision("tf32"):
                assert get_float32_dot_precision() == "tf32"
                raise RuntimeError
            assert get_float32_dot_precision() == "ieee"
        assert get_float32_dot_precision() == "auto"

    def test_compiled_switch(self, cuda: torch.device) -> None:
        if torch.cuda.get_device_capability(cuda)[0] < 8:
            pytest.skip("TF32 requires Ampere or newer")
        scale = 1 + 2**-12
        x = torch.ones(16, 16, device=cuda, requires_grad=True)
        weight = (torch.eye(16, device=cuda) * scale).unsqueeze(0)
        offsets = torch.tensor([0, 16], device=cuda)
        compiled = torch.compile(grouped_mm, fullgraph=True)
        for mode, value in (("ieee", scale), ("tf32", 1.0)):
            with float32_dot_precision(mode):
                output = compiled(x, weight, offsets)
                (grad,) = torch.autograd.grad(output.sum(), x)
            expected = torch.full_like(x, value)
            assert torch.equal(output, expected) and torch.equal(grad, expected)

    def test_thread_isolation(self, cuda: torch.device) -> None:
        events = [threading.Event() for _ in range(3)]
        observed: dict[str, tuple[str, ...]] = {}

        def worker(
            name: str, mode: str, wait_before: threading.Event | None, signal: threading.Event, wait_in: threading.Event
        ) -> None:
            if wait_before is not None:
                assert wait_before.wait(timeout=10.0)
            with float32_dot_precision(mode):
                before = get_float32_dot_precision()
                signal.set()
                assert wait_in.wait(timeout=10.0)
                x = torch.randn(11, 16, device=cuda, dtype=torch.float32, requires_grad=True)
                w = torch.randn(2, 16, 16, device=cuda, dtype=torch.float32, requires_grad=True)
                grouped_mm(x, w, torch.tensor([0, 5, 11], device=cuda)).sum().backward()
                assert x.grad is not None and x.grad.isfinite().all()
                during = get_float32_dot_precision()
            observed[name] = (before, during, get_float32_dot_precision())

        def first() -> None:
            worker("first", "tf32x3", None, events[0], events[1])
            events[2].set()

        threads = [
            threading.Thread(target=first),
            threading.Thread(target=worker, args=("second", "ieee", events[0], events[1], events[2])),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert observed["first"] == ("tf32x3", "tf32x3", "auto")
        assert observed["second"] == ("ieee", "ieee", "auto")
        assert get_float32_dot_precision() == "auto"

    def test_backward_context(self, cuda: torch.device) -> None:
        observed: list[str] = []

        def hook(_grad: torch.Tensor) -> None:
            observed.append(get_float32_dot_precision())
            with float32_dot_precision("tf32"):
                observed.append(get_float32_dot_precision())
            observed.append(get_float32_dot_precision())

        x = torch.randn(16, 32, device=cuda, requires_grad=True)
        weight = torch.randn(2, 64, 32, device=cuda)
        offsets = torch.tensor([0, 8, 16], device=cuda)
        with float32_dot_precision("tf32x3"):
            result = grouped_mm(x, weight, offsets)
            result.register_hook(hook)
            result.sum().backward()
            assert get_float32_dot_precision() == "tf32x3"
        assert observed == ["tf32x3", "tf32", "tf32x3"]
