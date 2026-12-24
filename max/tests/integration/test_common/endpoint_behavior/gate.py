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
"""Judges the result of an endpoint behavior test against a baseline.

This module is the only place that decides whether a result matches. It does
not import pytest, so code that runs no test can use the same rules.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

Value = bool | int | float | str

ANY = "any"
PENDING = "pending"


class ResultType(str, Enum):
    """The type of the one result that a test reports."""

    VERDICT = "verdict"
    NUMBER = "number"
    CATEGORY = "category"


class Status(str, Enum):
    """Whether a test produced a value."""

    OK = "ok"
    ERROR = "error"
    NOT_RUN = "not_run"


class Outcome(str, Enum):
    """How one result compares with its baseline."""

    OBSERVE_ONLY = "observe_only"
    MATCH = "match"
    MISMATCH = "mismatch"
    ERROR = "error"
    PENDING = "pending"
    OVERDUE = "overdue"
    NOT_RUN = "not_run"


class Conclusion(str, Enum):
    """The conclusion of a whole run."""

    PASS = "pass"
    FAIL = "fail"
    INCOMPLETE = "incomplete"


class BaselineError(ValueError):
    """A baseline is not written in the form that its result type needs."""


_NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|inf)"
_INTERVAL = re.compile(
    rf"\s*([\[(])\s*({_NUMBER})\s*,\s*({_NUMBER})\s*([\])])\s*"
)


def _parse_bound(text: str) -> int | float:
    # An exact integer pin can round to a neighboring value as a float.
    try:
        return int(text) if text.lstrip("+-").isdecimal() else float(text)
    except ValueError as error:
        raise BaselineError(str(error)) from error


@dataclass(frozen=True)
class Interval:
    """A range of numbers, with each end included or excluded."""

    low: int | float
    high: int | float
    includes_low: bool
    includes_high: bool

    @classmethod
    def parse(cls, text: str) -> Interval:
        """Reads an interval in the standard notation.

        A square bracket includes the end and a round bracket excludes it,
        as in ``[0.95, 1]`` or ``[0, 200)``. An open side is ``inf`` or
        ``-inf`` with a round bracket.

        Args:
            text: The interval as text.

        Returns:
            The interval.

        Raises:
            BaselineError: If the text is not an interval, or the interval
                holds no number.
        """
        match = _INTERVAL.fullmatch(text)
        if match is None:
            raise BaselineError(
                f'{text!r} is not an interval such as "[0.95, 1]" or "[0, 200)"'
            )
        interval = cls(
            low=_parse_bound(match[2]),
            high=_parse_bound(match[3]),
            includes_low=match[1] == "[",
            includes_high=match[4] == "]",
        )
        if (interval.includes_low and abs(interval.low) == math.inf) or (
            interval.includes_high and abs(interval.high) == math.inf
        ):
            raise BaselineError(
                f"{text!r} includes an infinite end; write it with a round"
                " bracket"
            )
        if interval.low > interval.high or (
            interval.low == interval.high
            and not (interval.includes_low and interval.includes_high)
        ):
            raise BaselineError(f"{text!r} holds no number")
        return interval

    def side(self, value: float) -> str | None:
        """Says on which side of the interval a number is.

        Args:
            value: The number.

        Returns:
            ``"below"`` or ``"above"``, or ``None`` when the number is
            inside the interval.
        """
        if value < self.low or (value == self.low and not self.includes_low):
            return "below"
        if value > self.high or (value == self.high and not self.includes_high):
            return "above"
        return None


@dataclass(frozen=True)
class Baseline:
    """What a result must be to match.

    ``expect`` is a verdict, an interval, or a set of labels. ``None``
    accepts every value. ``written`` is the form that a person wrote, which
    a result row records.
    """

    result_type: ResultType
    expect: bool | Interval | frozenset[str] | None
    written: object
    exclude: bool = False


@dataclass(frozen=True)
class Pending:
    """A baseline that is not settled yet.

    The result is recorded and does not gate. After the deadline, if there
    is one, the result is overdue, and that fails the run.
    """

    deadline: date | None = None

    @property
    def written(self) -> str:
        """The form that a result row records."""
        return PENDING

    def overdue(self, today: date) -> bool:
        """Says whether the deadline has passed.

        The deadline is the last day that is not overdue.
        """
        return self.deadline is not None and today > self.deadline


@dataclass(frozen=True)
class Judgement:
    """The outcome of one result.

    ``direction`` is ``"below"`` or ``"above"`` for a number outside its
    interval. A verdict or a category has no direction.
    """

    outcome: Outcome
    direction: str | None = None


def parse_expect(result_type: ResultType, expect: object) -> Baseline:
    """Reads the baseline of one result type.

    A verdict baseline is ``True`` or ``False``. A number baseline is an
    interval as a string. A category baseline is ``{"one_of": [...]}`` or
    ``{"none_of": [...]}`` to exclude labels. The word ``"any"`` accepts every value of the type.

    Args:
        result_type: The result type that the baseline is for.
        expect: The baseline as written.

    Returns:
        The baseline.

    Raises:
        BaselineError: If the baseline does not have the form of the type.
    """
    if isinstance(expect, str) and expect == ANY:
        return Baseline(result_type, None, ANY)
    if result_type is ResultType.VERDICT:
        if not isinstance(expect, bool):
            raise BaselineError(f"{expect!r} is not True or False")
        return Baseline(result_type, expect, expect)
    if result_type is ResultType.NUMBER:
        if not isinstance(expect, str):
            raise BaselineError(
                f"{expect!r} is not an interval as a quoted string, such as"
                ' "[0.95, 1]", or "[41, 41]" for one exact number'
            )
        return Baseline(result_type, Interval.parse(expect), expect.strip())
    operator = (
        "none_of"
        if isinstance(expect, Mapping) and "none_of" in expect
        else "one_of"
    )
    labels = expect.get(operator) if isinstance(expect, Mapping) else None
    if (
        not isinstance(expect, Mapping)
        or set(expect) != {operator}
        or not isinstance(labels, list | tuple)
        or not labels
        or not all(isinstance(label, str) and label for label in labels)
    ):
        raise BaselineError(
            f'{expect!r} is not a list of labels such as {{"one_of":'
            ' ["rejected"]}'
        )
    return Baseline(
        result_type,
        frozenset(labels),
        {operator: sorted(labels)},
        exclude=operator == "none_of",
    )


def parse_deadline(written: object) -> date:
    """Reads the deadline of a pending row.

    Args:
        written: A date, or a date as text such as ``"2027-01-15"``.

    Returns:
        The deadline, which is the last day that is not overdue.

    Raises:
        BaselineError: If the value is not a date.
    """
    if isinstance(written, date) and not isinstance(written, datetime):
        return written
    if isinstance(written, str):
        try:
            return date.fromisoformat(written.strip())
        except ValueError:
            pass
    raise BaselineError(f"{written!r} is not a date such as 2027-01-15")


def check_value(result_type: ResultType, value: object) -> str | None:
    """Checks that a reported value is a value of its result type.

    Args:
        result_type: The result type.
        value: The reported value.

    Returns:
        The reason why the value is not valid, or ``None`` when it is.
    """
    if result_type is ResultType.VERDICT:
        if not isinstance(value, bool):
            return f"a verdict is True or False, and not {value!r}"
    elif result_type is ResultType.NUMBER:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return f"a number is an int or a float, and not {value!r}"
        if isinstance(value, float) and not math.isfinite(value):
            return f"a number is finite, and not {value!r}"
    elif not isinstance(value, str) or not value:
        return f"a category is a label that is not empty, and not {value!r}"
    return None


def judge(
    status: Status,
    value: Value | None,
    baseline: Baseline | Pending,
    today: date,
) -> Judgement:
    """Compares one result with its baseline.

    Args:
        status: The status of the result.
        value: The reported value. It is ignored unless the status is
            ``ok``.
        baseline: The baseline of the result's type, or a pending baseline.
        today: The date of the run, which decides whether a pending result
            is overdue.

    Returns:
        The outcome. A result without a value never matches, and it is an
        error also when its baseline is pending.
    """
    if status is Status.NOT_RUN:
        return Judgement(Outcome.NOT_RUN)
    if status is Status.ERROR or value is None:
        return Judgement(Outcome.ERROR)
    if isinstance(baseline, Pending):
        return Judgement(
            Outcome.OVERDUE if baseline.overdue(today) else Outcome.PENDING
        )
    expect = baseline.expect
    if expect is None:
        return Judgement(Outcome.OBSERVE_ONLY)
    if isinstance(expect, Interval):
        assert not isinstance(value, str)
        side = expect.side(value)
        return Judgement(
            Outcome.MATCH if side is None else Outcome.MISMATCH, side
        )
    if isinstance(expect, frozenset):
        matches = (value in expect) != baseline.exclude
    else:
        matches = value is expect
    return Judgement(Outcome.MATCH if matches else Outcome.MISMATCH)


def conclude(outcomes: Iterable[Outcome]) -> Conclusion:
    """Gives the conclusion of a run from the outcomes of its results.

    A mismatch, an error or an overdue result fails the run. This takes
    precedence, so a run that a test broke partway is a fail and not an
    incomplete. A pending result does not change the conclusion.

    A run without a result is incomplete. It checked nothing, so it must
    not read as a pass: a filter with a mistake in it leaves such a run.

    Args:
        outcomes: The outcome of every selected test.

    Returns:
        The conclusion.
    """
    seen = set(outcomes)
    if seen & {Outcome.MISMATCH, Outcome.ERROR, Outcome.OVERDUE}:
        return Conclusion.FAIL
    if not seen or Outcome.NOT_RUN in seen:
        return Conclusion.INCOMPLETE
    return Conclusion.PASS
