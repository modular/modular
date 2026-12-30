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
"""Specimen tests that use the repeat loop and the random generator."""

from __future__ import annotations

import random

from test_common.endpoint_behavior.attempts import attempts
from test_common.endpoint_behavior.markers import ANY, behavior
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.specimens.endpoint_script import (
    RATE_LIMITED,
    SERVER_ERROR,
    TOOL_CALL,
    user,
)
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient

_LIMIT = 10**9


@expect_row(
    "specimen_helpers/rate_of_a_loop",
    status="ok",
    value=0.5,
    outcome="match",
    message=(
        "2 of 4. First failed assertion, attempt 2: AssertionError: no tool call"
    ),
)
@behavior.number(default="[0.5, 0.5]")
async def test_rate_of_a_loop(client: EndpointClient, report: Report) -> None:
    """A pass rate from a loop in which every second attempt fails"""
    sent = 0

    async def attempt() -> bool:
        nonlocal sent
        sent += 1
        response = await client.chat(user(TOOL_CALL if sent % 2 else "hello"))
        assert response.tool_calls, "no tool call"
        return True

    tally = await attempts(4, attempt)
    assert tally.api_errors == 0, tally.summary
    report(tally.rate, tally.summary)


@expect_row(
    "specimen_helpers/rate_limit_in_a_loop",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="2 of 2 passed. API errors on 1 of 3 attempts",
)
@behavior.number(default=ANY)
async def test_rate_limit_in_a_loop(
    client: EndpointClient, report: Report
) -> None:
    """Requires a complete sample even when every observation passed."""
    messages = iter(["before limit", RATE_LIMITED, "after limit"])

    async def attempt() -> bool:
        response = await client.chat(user(next(messages)))
        return bool(response.content)

    tally = await attempts(3, attempt)
    assert tally.api_errors == 0, tally.summary
    report(tally.rate, tally.summary)


@expect_row(
    "specimen_helpers/endpoint_failure_in_a_loop",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="ServerError",
)
@behavior.number(default=ANY)
async def test_endpoint_failure_in_a_loop(
    client: EndpointClient, report: Report
) -> None:
    """A failure of the endpoint in a loop is not a failed attempt"""
    sent = 0

    async def attempt() -> bool:
        nonlocal sent
        sent += 1
        response = await client.chat(
            user(SERVER_ERROR if sent == 2 else "hello")
        )
        return bool(response.content)

    tally = await attempts(5, attempt)
    assert tally.api_errors == 0, tally.summary
    report(tally.rate, tally.summary)


@expect_row(
    "specimen_helpers/mistake_in_a_loop",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error=(
        "AttemptError: attempt 2 of 3 raised, after 1 of 1 passed:"
        " ValueError: cannot read xxx"
    ),
)
@behavior.number(default=ANY)
async def test_mistake_in_a_loop(
    client: EndpointClient, report: Report
) -> None:
    """A mistake of the test in a loop is not a failed attempt"""
    sent = 0

    async def attempt() -> bool:
        nonlocal sent
        sent += 1
        response = await client.chat(user("hello"))
        if sent == 2:
            # The text is longer than a row holds.
            raise ValueError(f"cannot read {'x' * 300}")
        return bool(response.content)

    tally = await attempts(3, attempt)
    assert tally.api_errors == 0, tally.summary
    report(tally.rate, tally.summary)


@expect_row(
    "specimen_helpers/random_input", status="ok", outcome="observe_only"
)
@behavior.number(default=ANY)
async def test_random_input(rng: random.Random, report: Report) -> None:
    """An input from the random generator of the test"""
    report(rng.randrange(_LIMIT))


@expect_row(
    "specimen_helpers/other_random_input", status="ok", outcome="observe_only"
)
@behavior.number(default=ANY)
async def test_other_random_input(rng: random.Random, report: Report) -> None:
    """Another test gets other inputs from the same seed"""
    report(rng.randrange(_LIMIT))
