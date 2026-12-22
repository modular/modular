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

A test that samples model output reports a fraction and not one verdict.
``attempts`` runs one attempt several times and counts the passes:

.. code-block:: python

    @behavior.number(default="[0.9, 1]", unit="fraction")
    async def test_tool_arguments_parse(client, report) -> None:
        '''Reports the fraction of calls with parseable arguments.'''
        tally = await attempts(10, lambda: arguments_parse(client))
        report(tally.rate, tally.summary)

An attempt fails when it returns ``False`` or when an ``assert`` in it
fails. Any other exception is not a failed attempt. It leaves the loop, so
the test gets status ``error``:

- An ``EndpointError`` is a fault of the endpoint. If it passes before the
  test ends, the health check does not find it, and the row would record a
  lower pass rate as the behavior of the model.
- Any other exception is most often a mistake in the test. Counted as a
  failure, it gives a pass rate of 0 from a test that observed nothing,
  and a baseline of ``"[0, 0]"`` or ``any`` accepts that row.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from test_common.endpoint_behavior.results import first_line
from test_common.endpoint_client.responses import EndpointError


class AttemptError(Exception):
    """An attempt raised an exception that is not a failed ``assert``.

    The text names the attempt and the exception, which is also the cause.
    """


@dataclass(frozen=True)
class Attempt:
    """How one attempt ended.

    ``message`` is the failed ``assert`` of an attempt, and ``None`` for an
    attempt that returned. It holds the first line of the exception text,
    cut at a fixed length. In a test file, pytest adds the values of a
    failed ``assert`` on further lines, and the text that an attempt gives
    to its ``assert`` can hold a whole response.
    """

    passed: bool
    message: str | None = None


@dataclass(frozen=True)
class Tally:
    """The attempts of one loop, in order."""

    outcomes: tuple[Attempt, ...]

    @property
    def passed(self) -> int:
        """The number of attempts that passed."""
        return sum(outcome.passed for outcome in self.outcomes)

    @property
    def rate(self) -> float:
        """The fraction of the attempts that passed."""
        return self.passed / len(self.outcomes)

    @property
    def summary(self) -> str:
        """The counts, and the first attempt in which an ``assert`` failed.

        The text is for the message of the test's report, so that a row
        with a low pass rate says why an attempt failed. An attempt that
        returned ``False`` has no message, so an earlier attempt than the
        one named here can have failed.
        """
        counts = f"{self.passed} of {len(self.outcomes)}"
        for number, outcome in enumerate(self.outcomes, start=1):
            if outcome.message is not None:
                return (
                    f"{counts}. First exception, attempt {number}:"
                    f" {outcome.message}"
                )
        return counts


def _first_line(error: Exception) -> str:
    name = type(error).__name__
    text = str(error)
    return first_line(f"{name}: {text}" if text else name)


async def attempts(count: int, attempt: Callable[[], Awaitable[bool]]) -> Tally:
    """Runs an attempt several times, one after the other.

    An attempt passes when it returns ``True``. It fails when it returns
    ``False`` or when an ``assert`` in it fails, and the text of the
    ``assert`` is kept as the message of the attempt. An attempt that can
    get output from the model that it cannot read, such as text that is
    not JSON, turns that into ``False`` or a failed ``assert`` itself.

    Args:
        count: How many times to run the attempt.
        attempt: Makes one attempt and says whether it passed.

    Returns:
        The outcome of every attempt.

    Raises:
        EndpointError: If the endpoint fails in an attempt. No further
            attempt runs.
        AttemptError: If an attempt raises any other exception that is not
            an ``AssertionError``. No further attempt runs.
        TypeError: If an attempt returns a value that is not a ``bool``.
        ValueError: If ``count`` is less than 1.
    """
    if count < 1:
        raise ValueError(
            f"The number of attempts is {count} and not 1 or more."
        )
    outcomes: list[Attempt] = []
    for number in range(1, count + 1):
        try:
            passed = await attempt()
        except AssertionError as error:
            outcomes.append(Attempt(False, _first_line(error)))
            continue
        except EndpointError:
            raise
        except Exception as error:
            before = sum(outcome.passed for outcome in outcomes)
            # The exception text is last, because a row cuts a long error
            # at its end.
            raise AttemptError(
                f"attempt {number} of {count} raised, after {before} of"
                f" {number - 1} passed: {_first_line(error)}"
            ) from error
        if not isinstance(passed, bool):
            # A helper that returns nothing would count as a failure without
            # a message, or as a pass, and neither is what its author meant.
            raise TypeError(
                f"An attempt returned {passed!r}. It must return True or False."
            )
        outcomes.append(Attempt(passed))
    return Tally(tuple(outcomes))
