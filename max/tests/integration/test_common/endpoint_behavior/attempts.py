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
"""A repeat loop for a test that reports a pass rate.

Each test decides whether it has enough observations to report a rate.
The test below requires an observation for every attempt.

.. code-block:: python

    @behavior.number(default="[0.9, 1]", unit="fraction")
    async def test_tool_arguments_parse(client, report) -> None:
        '''Reports the fraction of calls with parseable arguments.'''
        tally = await attempts(10, lambda: arguments_parse(client))
        assert tally.api_errors == 0, tally.summary
        report(tally.rate, tally.summary)

HTTP 429 consumes one attempt without a model observation. Other endpoint
errors stop the loop so a service outage cannot lower the model's pass
rate. Unexpected exceptions also stop the loop. Counting a test bug as
a failure on every attempt could produce a pass rate of zero and satisfy
a ``"[0, 0]"`` baseline without observing the model.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from test_common.endpoint_behavior.results import first_line
from test_common.endpoint_client.responses import EndpointError, EndpointRefused


class AttemptError(Exception):
    """An unexpected exception in an attempt.

    The text names the attempt and the exception, which is also the cause.
    """


@dataclass(frozen=True)
class Attempt:
    """How one attempt ended.

    ``passed`` is ``None`` when a nonfatal API error prevented an observation.
    ``message`` holds the first line of an exception, cut at a fixed length.
    """

    passed: bool | None
    message: str | None = None


@dataclass(frozen=True)
class Tally:
    """The attempts of one loop, in order."""

    outcomes: tuple[Attempt, ...]

    @property
    def total(self) -> int:
        """The number of attempts, including those with API errors."""
        return len(self.outcomes)

    @property
    def api_errors(self) -> int:
        """The number of attempts that ended with a nonfatal API error."""
        return sum(outcome.passed is None for outcome in self.outcomes)

    @property
    def observed(self) -> int:
        """The number of attempts that produced a pass or a failure."""
        return self.total - self.api_errors

    @property
    def passed(self) -> int:
        """The number of attempts that passed."""
        return sum(outcome.passed is True for outcome in self.outcomes)

    @property
    def failed(self) -> int:
        """The number of observed failures."""
        return self.observed - self.passed

    @property
    def rate(self) -> float:
        """The fraction of observations that passed.

        Raises:
            ValueError: If no attempt produced an observation.
        """
        observed = self.observed
        if not observed:
            raise ValueError("A pass rate requires at least one observation.")
        return self.passed / observed

    @property
    def summary(self) -> str:
        """The counts, and the first attempt in which an ``assert`` failed.

        The text is for the message of the test's report, so that a row
        with a low pass rate says why an attempt failed. An attempt that
        returned ``False`` has no message, so an earlier attempt than the
        one named here can have failed.
        """
        counts = f"{self.passed} of {self.observed}"
        api_errors = self.api_errors
        if api_errors:
            counts += (
                f" passed. API errors on {api_errors} of {self.total} attempts"
            )
        for number, outcome in enumerate(self.outcomes, start=1):
            if outcome.passed is False and outcome.message is not None:
                return (
                    f"{counts}. First failed assertion, attempt {number}:"
                    f" {outcome.message}"
                )
        return counts


def _first_line(error: Exception) -> str:
    name = type(error).__name__
    text = str(error)
    return first_line(f"{name}: {text}" if text else name)


async def attempts(
    count: int,
    attempt: Callable[[], Awaitable[bool]],
    *,
    delay_seconds: float = 0,
) -> Tally:
    """Runs an attempt several times, one after the other.

    An attempt passes when it returns ``True``. It fails when it returns
    ``False`` or when an ``assert`` in it fails, and the text of the
    ``assert`` is kept as the message of the attempt. An attempt that can
    get output from the model that it cannot read, such as text that is
    not JSON, turns that into ``False`` or a failed ``assert`` itself.

    HTTP 429 is the only nonfatal API error. The loop records it and
    moves on to the next scheduled attempt without retrying the request.

    Args:
        count: How many times to run the attempt.
        attempt: Makes one attempt and says whether it passed.
        delay_seconds: Time to wait between consecutive attempts.

    Returns:
        The outcome of every attempt.

    Raises:
        EndpointError: If the endpoint fails for any reason except HTTP 429.
        AttemptError: If an attempt raises any other exception that is not
            an ``AssertionError``. No further attempt runs.
        TypeError: If an attempt returns a value that is not a ``bool``.
        ValueError: If ``count`` is less than 1 or ``delay_seconds`` is
            negative or nonfinite.
    """
    if count < 1:
        raise ValueError(
            f"The number of attempts is {count} and not 1 or more."
        )
    if not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("delay_seconds must be finite and nonnegative.")
    outcomes: list[Attempt] = []
    for number in range(1, count + 1):
        if number > 1 and delay_seconds:
            await asyncio.sleep(delay_seconds)
        try:
            passed = await attempt()
        except AssertionError as error:
            outcomes.append(Attempt(False, _first_line(error)))
            continue
        except EndpointRefused as error:
            if error.response.status != 429:
                raise
            outcomes.append(Attempt(None, _first_line(error)))
            continue
        except EndpointError:
            raise
        except Exception as error:
            before = Tally(tuple(outcomes))
            # The exception text is last, because a row cuts a long error
            # at its end.
            raise AttemptError(
                f"attempt {number} of {count} raised, after {before.passed} of"
                f" {before.observed} passed: {_first_line(error)}"
            ) from error
        if not isinstance(passed, bool):
            # A helper that returns nothing would count as a failure without
            # a message, or as a pass, and neither is what its author meant.
            raise TypeError(
                f"An attempt returned {passed!r}. It must return True or False."
            )
        outcomes.append(Attempt(passed))
    return Tally(tuple(outcomes))
