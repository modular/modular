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
"""The markers that declare an endpoint behavior test and its group."""

from __future__ import annotations

from typing import Literal

import pytest
from test_common.endpoint_behavior.gate import ANY as ANY
from test_common.endpoint_behavior.gate import ResultType

TEST_MARKER = "behavior_test"
GROUP_MARKER = "behavior_group"


def one_of(*labels: str) -> dict[str, list[str]]:
    """Accepts any of the given category labels."""
    return {"one_of": list(labels)}


def none_of(*labels: str) -> dict[str, list[str]]:
    """Excludes the given category labels."""
    return {"none_of": list(labels)}


class behavior:
    """Declares a scalar observation and its inherited baseline."""

    @staticmethod
    def verdict(*, default: bool | Literal["any"]) -> pytest.MarkDecorator:
        """Declares a boolean observation."""
        return pytest.mark.behavior_test(
            result=ResultType.VERDICT, default=default
        )

    @staticmethod
    def number(
        *, default: str, unit: str | None = None
    ) -> pytest.MarkDecorator:
        """Declares a finite measurement and an interval or ANY."""
        return pytest.mark.behavior_test(
            result=ResultType.NUMBER, default=default, unit=unit
        )

    @staticmethod
    def category(
        *, default: dict[str, list[str]] | Literal["any"]
    ) -> pytest.MarkDecorator:
        """Declares a single label with an inclusion or exclusion rule."""
        return pytest.mark.behavior_test(
            result=ResultType.CATEGORY, default=default
        )


def group(*, description: str, name: str | None = None) -> pytest.MarkDecorator:
    """Describes the group that a test class or a test module forms.

    Use it as a class decorator, or assign it to ``pytestmark`` in a module.
    A test id is the group name and the test name, such as
    ``tool_calling/required_produces_call``.

    Args:
        description: What the tests of the group have in common.
        name: The group name. Without one, the name comes from the class
            name without ``Test``, or from the file name without ``test_``.

    Returns:
        The decorator.
    """
    return pytest.mark.behavior_group(description=description, name=name)


def register_markers(config: pytest.Config) -> None:
    """Tells pytest about the two markers, so that it does not warn.

    Args:
        config: The pytest configuration of the session.
    """
    config.addinivalue_line(
        "markers", f"{TEST_MARKER}: declares an endpoint behavior test."
    )
    config.addinivalue_line(
        "markers", f"{GROUP_MARKER}: describes a group of behavior tests."
    )
