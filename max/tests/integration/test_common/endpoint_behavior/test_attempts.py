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
"""Tests for the repeat loop of a test that reports a pass rate."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import cast
from unittest.mock import patch

import pytest
from test_common.endpoint_behavior.attempts import (
    Attempt,
    AttemptError,
    Tally,
    attempts,
)
from test_common.endpoint_client.responses import (
    ConnectionFailed,
    EndpointError,
    EndpointRefused,
    Exchange,
    Response,
)


def scripted(*steps: bool | BaseException) -> Callable[[], Awaitable[bool]]:
    """Makes an attempt that returns or raises the steps in order."""
    left = list(steps)

    async def attempt() -> bool:
        step = left.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    return attempt


def run(count: int, attempt: Callable[[], Awaitable[bool]]) -> Tally:
    return asyncio.run(attempts(count, attempt))


def refused(status: int) -> EndpointRefused:
    exchange = Exchange(
        method="POST",
        path="/v1/chat/completions",
        request={},
        stream=False,
        status=status,
        response_text="",
        elapsed_ms=0.1,
    )
    response = Response(status=status, headers={}, text="", elapsed_ms=0.1)
    return EndpointRefused(f"HTTP {status}", exchange, response)


def test_every_attempt_that_returns_true_passes() -> None:
    tally = run(3, scripted(True, True, True))

    assert tally.outcomes == (Attempt(True),) * 3
    assert (tally.total, tally.observed, tally.failed, tally.api_errors) == (
        3,
        3,
        0,
        0,
    )
    assert (tally.passed, tally.rate) == (3, 1.0)
    assert tally.summary == "3 of 3"


def test_attempt_that_returns_false_or_fails_an_assert_fails() -> None:
    tally = run(
        4,
        scripted(
            True,
            False,
            AssertionError("no tool call in the response"),
            AssertionError(),
        ),
    )

    assert tally.outcomes == (
        Attempt(True),
        Attempt(False),
        Attempt(False, "AssertionError: no tool call in the response"),
        Attempt(False, "AssertionError"),
    )
    assert (tally.passed, tally.rate) == (1, 0.25)
    assert tally.summary == (
        "1 of 4. First failed assertion, attempt 3:"
        " AssertionError: no tool call in the response"
    )


def test_other_exception_leaves_the_loop_and_names_the_attempt() -> None:
    mistake = KeyError("arguments")
    attempt = scripted(True, False, True, mistake, True)

    # Five attempts with a mistake in the test are not a rate of 0.4.
    with pytest.raises(AttemptError) as raised:
        run(5, attempt)

    assert str(raised.value) == (
        "attempt 4 of 5 raised, after 2 of 3 passed: KeyError: 'arguments'"
    )
    assert raised.value.__cause__ is mistake
    # The fifth attempt did not run, so its step is the next one.
    assert run(1, attempt).outcomes == (Attempt(True),)


def test_attempt_error_excludes_rate_limits_from_observations() -> None:
    with pytest.raises(AttemptError) as raised:
        run(3, scripted(True, refused(429), KeyError("arguments")))

    assert str(raised.value) == (
        "attempt 3 of 3 raised, after 1 of 1 passed: KeyError: 'arguments'"
    )


def test_exception_in_the_first_attempt_names_it() -> None:
    with pytest.raises(AttemptError) as raised:
        run(3, scripted(TypeError("x" * 500)))

    # The counts come before a text that a row can cut.
    assert str(raised.value).startswith(
        "attempt 1 of 3 raised, after 0 of 0 passed: TypeError: xxx"
    )
    assert str(raised.value).endswith("xxx...")


def test_message_of_an_attempt_is_the_first_line_of_its_exception() -> None:
    # pytest rewrites an assert in a test file, and adds its values.
    rewritten = AssertionError("no tool call\nassert []\n +  where [] = ...")

    tally = run(1, scripted(rewritten))

    assert tally.outcomes == (Attempt(False, "AssertionError: no tool call"),)


def test_message_of_an_attempt_has_a_fixed_limit() -> None:
    line = f"got {'x' * 500}"

    tally = run(2, scripted(AssertionError(line), AssertionError("x" * 184)))

    long, at_the_limit = (outcome.message for outcome in tally.outcomes)
    assert long == f"AssertionError: got {'x' * 177}..."
    assert at_the_limit == f"AssertionError: {'x' * 184}"
    assert len(long) == len(at_the_limit) == 200


def test_failures_without_a_message_give_only_the_counts() -> None:
    assert run(2, scripted(False, False)).summary == "0 of 2"


def test_rate_limits_count_as_attempts_but_not_observations() -> None:
    attempt = scripted(
        True, refused(429), False, AssertionError("bad JSON"), True
    )
    tally = run(4, attempt)

    assert (tally.total, tally.observed, tally.api_errors) == (4, 3, 1)
    assert (tally.passed, tally.failed, tally.rate) == (1, 2, 1 / 3)
    assert tally.outcomes[1] == Attempt(None, "EndpointRefused: HTTP 429")
    assert tally.summary == (
        "1 of 3 passed. API errors on 1 of 4 attempts."
        " First failed assertion, attempt 4: AssertionError: bad JSON"
    )
    # No replacement request for the refused attempt.
    assert run(1, attempt).passed == 1


def test_all_attempts_rate_limited_have_no_pass_rate() -> None:
    tally = run(2, scripted(refused(429), refused(429)))

    assert (tally.passed, tally.failed, tally.observed) == (0, 0, 0)
    assert tally.api_errors == tally.total == 2
    assert tally.summary == "0 of 0 passed. API errors on 2 of 2 attempts"
    with pytest.raises(ValueError, match="at least one observation"):
        _ = tally.rate


@pytest.mark.parametrize("status", [401, 403, 408])
def test_other_refusals_still_stop_the_loop(status: int) -> None:
    refusal = refused(status)
    attempt = scripted(refused(429), refusal, True)
    with pytest.raises(EndpointRefused) as raised:
        run(3, attempt)
    assert raised.value is refusal
    assert run(1, attempt).passed == 1


def test_delay_only_between_attempts() -> None:
    events: list[float | str] = []

    async def sleep(seconds: float) -> None:
        events.append(seconds)

    steps = scripted(refused(429), AssertionError(), True)

    async def attempt() -> bool:
        events.append("attempt")
        return await steps()

    with patch.object(asyncio, "sleep", sleep):
        asyncio.run(attempts(3, attempt, delay_seconds=0.25))
        run(2, scripted(True, True))
    assert events == ["attempt", 0.25, "attempt", 0.25, "attempt"]


@pytest.mark.parametrize("delay", [-1.0, float("inf"), float("nan")])
def test_invalid_delay_stops_before_the_first_attempt(delay: float) -> None:
    with pytest.raises(ValueError, match="delay_seconds"):
        asyncio.run(attempts(1, scripted(), delay_seconds=delay))


def test_failure_of_the_endpoint_leaves_the_loop() -> None:
    exchange = Exchange(
        method="POST",
        path="/v1/chat/completions",
        request={},
        stream=False,
        status=None,
        response_text="",
        elapsed_ms=1.0,
        error="the connection broke",
    )
    calls = 0

    async def attempt() -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionFailed("the connection broke", exchange)
        return True

    # Ten attempts with one failure of the endpoint are not a rate of 0.9.
    with pytest.raises(EndpointError, match="the connection broke"):
        run(10, attempt)
    assert calls == 2


def test_attempts_do_not_overlap() -> None:
    running = 0

    async def attempt() -> bool:
        nonlocal running
        running += 1
        alone = running == 1
        await asyncio.sleep(0)
        running -= 1
        return alone

    assert run(5, attempt).passed == 5


def test_attempt_must_say_whether_it_passed() -> None:
    async def says_nothing() -> None:
        return None

    # The cast gives the loop what a type checker would refuse.
    attempt = cast("Callable[[], Awaitable[bool]]", says_nothing)
    with pytest.raises(TypeError, match="An attempt returned None"):
        run(1, attempt)


@pytest.mark.parametrize("count", [0, -1])
def test_loop_needs_one_attempt_or_more(count: int) -> None:
    with pytest.raises(ValueError, match=f"is {count} and not 1 or more"):
        run(count, scripted())
