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

from datetime import date

import pytest
from test_common.endpoint_behavior.gate import ResultType

TEST_MARKER = "behavior_test"
GROUP_MARKER = "behavior_group"


def behavior_test(
    *,
    description: str,
    result: ResultType,
    default: object,
    pending: bool = False,
    deadline: date | str | None = None,
) -> pytest.MarkDecorator:
    """Declares an endpoint behavior test.

    The test is an ``async def`` that takes the ``report`` fixture and
    reports exactly one result of the declared type. It observes and does
    not judge: the baseline says which result is correct.

    .. code-block:: python

        @behavior_test(
            description="tool_choice=required produces a tool call",
            result=ResultType.VERDICT,
            default=True,
        )
        async def test_required_produces_call(client, report):
            response = await client.chat(QUESTION, tool_choice="required")
            report.verdict(bool(response.tool_calls))

    Args:
        description: What the test observes, in one sentence.
        result: The type of the result.
        default: The baseline that judges the result in a run without a
            model profile. It has the form of the result type: ``True`` or
            ``False`` for a verdict, an interval such as ``"[0.95, 1]"`` for
            a number, and ``{"one_of": [...]}`` for a category.
        pending: Whether the result is recorded and does not gate. Use it
            for a new test while its values are collected. It applies to a
            run without a profile and to each profile that has no row for
            the test. A row in a profile takes precedence.
        deadline: The last day on which the pending result is not overdue,
            as a date or as text such as ``"2027-01-15"``. An overdue
            result fails the run. Only a pending test has a deadline.

    Returns:
        The decorator.
    """
    return pytest.mark.behavior_test(
        description=description,
        result=result,
        default=default,
        pending=pending,
        deadline=deadline,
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
