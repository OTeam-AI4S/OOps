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

from oops import (
    float32_dot_precision,
    get_float32_dot_precision,
    set_float32_dot_precision,
)


class TestFloat32DotPrecision:
    @pytest.mark.parametrize("mode", ("auto", "tf32", "tf32x3", "ieee"))
    def test_default_and_set(self, mode: str) -> None:
        assert get_float32_dot_precision() == "auto"
        try:
            set_float32_dot_precision(mode)
            assert get_float32_dot_precision() == mode
        finally:
            set_float32_dot_precision("auto")
        assert get_float32_dot_precision() == "auto"

    def test_nested_context(self) -> None:
        default = get_float32_dot_precision()
        with float32_dot_precision("ieee"):
            with pytest.raises(RuntimeError), float32_dot_precision("tf32"):
                assert get_float32_dot_precision() == "tf32"
                raise RuntimeError
            assert get_float32_dot_precision() == "ieee"
        assert get_float32_dot_precision() == default

    def test_invalid_mode(self) -> None:
        with pytest.raises(ValueError, match="float32_dot_precision"):
            set_float32_dot_precision("invalid")
        with pytest.raises(ValueError, match="float32_dot_precision"), float32_dot_precision("invalid"):
            pass
