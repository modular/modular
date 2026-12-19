# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests that the session's accelerator dump method sets the dump defines."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, call

import pytest
from max.engine import InferenceSession


@pytest.mark.parametrize(
    "forms",
    [
        pytest.param("asm,cuda.ptxas_info", id="string"),
        pytest.param(["asm", "cuda.ptxas_info"], id="list"),
    ],
)
def test_dump_accel_sets_the_defines(
    forms: str | list[str], tmp_path: Path
) -> None:
    session = MagicMock()
    path = tmp_path / "%"
    InferenceSession._dump_accel(session, forms, path)
    assert session._set_mojo_define.call_args_list == [
        call("DUMP_ACCEL", "ALL"),
        call("DUMP_ACCEL_FORMS", "asm,cuda.ptxas_info"),
        call("DUMP_ACCEL_PATH", str(path)),
    ]


def test_dump_accel_prints_without_a_path() -> None:
    session = MagicMock()
    InferenceSession._dump_accel(session, "asm")
    assert session._set_mojo_define.call_args_list == [
        call("DUMP_ACCEL", "ALL"),
        call("DUMP_ACCEL_FORMS", "asm"),
        call("DUMP_ACCEL_PATH", ""),
    ]


def test_dump_accel_needs_a_percent(tmp_path: Path) -> None:
    session = MagicMock()
    with pytest.raises(ValueError, match="needs a `%`"):
        InferenceSession._dump_accel(session, "llvm", tmp_path / "out")
    session._set_mojo_define.assert_not_called()
