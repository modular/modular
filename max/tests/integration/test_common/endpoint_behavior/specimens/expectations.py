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
"""Lets a specimen test declare the row that it must produce.

A specimen suite is written with the framework and run in its own pytest
session. The framework's tests then compare each row of the results file
with the declaration next to the test, so the plugin never judges its own
tests.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import TypeVar

_F = TypeVar("_F", bound=Callable[..., object])

_DECLARED: dict[str, dict[str, dict[str, object]]] = {}


def expect_row(test_id: str, **fields: object) -> Callable[[_F], _F]:
    """Declares the row that a specimen test must produce.

    Args:
        test_id: The id that the row must have.
        **fields: The fields of the row that must be equal to these values.
            For ``error``, the value must be a part of the field.

    Returns:
        A decorator that leaves the test as it is.
    """

    def declare(function: _F) -> _F:
        rows = _DECLARED.setdefault(function.__module__, {})
        assert test_id not in rows, f"{test_id} is declared twice"
        rows[test_id] = fields
        return function

    return declare


def declared_rows(module: ModuleType) -> dict[str, dict[str, object]]:
    """Returns the rows that the tests of a specimen module declare.

    Args:
        module: The specimen module, imported.

    Returns:
        The declared fields of each row, by test id.
    """
    return dict(_DECLARED.get(module.__name__, {}))
