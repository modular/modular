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
"""Tests for the gate that judges a result against a baseline."""

from __future__ import annotations

import math
from datetime import date, datetime

import pytest
from test_common.endpoint_behavior.gate import (
    BaselineError,
    Conclusion,
    Interval,
    Judgement,
    Outcome,
    Pending,
    ResultType,
    Status,
    Value,
    check_value,
    conclude,
    judge,
    parse_deadline,
    parse_expect,
)

INF = math.inf
TODAY = date(2026, 12, 3)


@pytest.mark.parametrize(
    ("text", "interval"),
    [
        ("[0.95, 1]", Interval(0.95, 1, True, True)),
        ("[41, 41]", Interval(41, 41, True, True)),
        ("(0, 1]", Interval(0, 1, False, True)),
        ("[0, 200)", Interval(0, 200, True, False)),
        ("[100, inf)", Interval(100, INF, True, False)),
        ("(-inf, -1.5e2]", Interval(-INF, -150, False, True)),
        (" ( .5 ,2 ) ", Interval(0.5, 2, False, False)),
    ],
)
def test_interval_reads_the_standard_notation(
    text: str, interval: Interval
) -> None:
    assert Interval.parse(text) == interval


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("0.95", "is not an interval"),
        ("[0.95]", "is not an interval"),
        ("[0.95, 1", "is not an interval"),
        ("[a, 1]", "is not an interval"),
        ("[nan, 1]", "is not an interval"),
        ("[0, inf]", "includes an infinite end"),
        ("[-inf, 0)", "includes an infinite end"),
        ("[2, 1]", "holds no number"),
        ("[1, 1)", "holds no number"),
        ("(1, 1)", "holds no number"),
    ],
)
def test_interval_rejects_text_that_is_not_an_interval(
    text: str, reason: str
) -> None:
    with pytest.raises(BaselineError, match=reason):
        Interval.parse(text)


@pytest.mark.parametrize(
    ("text", "value", "side"),
    [
        ("[0.95, 1]", 0.95, None),
        ("[0.95, 1]", 1, None),
        ("[0.95, 1]", 0.94, "below"),
        ("[0.95, 1]", 1.01, "above"),
        ("(0, 200)", 0, "below"),
        ("(0, 200)", 200, "above"),
        ("[100, inf)", 1e300, None),
        ("(-inf, 0]", -1e300, None),
    ],
)
def test_interval_says_on_which_side_a_number_is(
    text: str, value: float, side: str | None
) -> None:
    assert Interval.parse(text).side(value) == side


@pytest.mark.parametrize("value", [2**53 + 1, -(2**53 + 1), 10**400])
def test_exact_integer_pin_distinguishes_neighbors(value: int) -> None:
    assert check_value(ResultType.NUMBER, value) is None
    pin = Interval.parse(f"[{value}, {value}]")
    assert pin.side(value) is None
    assert pin.side(value - 1) == "below"
    assert pin.side(value + 1) == "above"


@pytest.mark.parametrize(
    ("result_type", "expect", "written"),
    [
        (ResultType.VERDICT, True, True),
        (ResultType.VERDICT, False, False),
        (ResultType.NUMBER, " [0.95, 1] ", "[0.95, 1]"),
        (
            ResultType.CATEGORY,
            {"one_of": ["rejected", "accepted"]},
            {"one_of": ["accepted", "rejected"]},
        ),
        (ResultType.VERDICT, "any", "any"),
        (ResultType.NUMBER, "any", "any"),
        (ResultType.CATEGORY, "any", "any"),
    ],
)
def test_baseline_keeps_the_form_that_was_written(
    result_type: ResultType, expect: object, written: object
) -> None:
    assert parse_expect(result_type, expect).written == written


@pytest.mark.parametrize(
    ("result_type", "expect", "reason"),
    [
        (ResultType.VERDICT, "true", "is not True or False"),
        (ResultType.VERDICT, 1, "is not True or False"),
        (ResultType.VERDICT, None, "is not True or False"),
        (ResultType.NUMBER, 41, "is not an interval as a quoted string"),
        (ResultType.NUMBER, [0.95, 1], "is not an interval as a quoted string"),
        (ResultType.NUMBER, "above 1", "is not an interval such as"),
        (ResultType.CATEGORY, "rejected", "is not a list of labels"),
        (ResultType.CATEGORY, ["rejected"], "is not a list of labels"),
        (ResultType.CATEGORY, {"one_of": []}, "is not a list of labels"),
        (ResultType.CATEGORY, {"one_of": [""]}, "is not a list of labels"),
        (ResultType.CATEGORY, {"one_of": [1]}, "is not a list of labels"),
        (ResultType.CATEGORY, {"any_of": ["a"]}, "is not a list of labels"),
        (
            ResultType.CATEGORY,
            {"one_of": ["a"], "reason": "x"},
            "is not a list of labels",
        ),
    ],
)
def test_baseline_of_the_wrong_form_is_rejected(
    result_type: ResultType, expect: object, reason: str
) -> None:
    with pytest.raises(BaselineError, match=reason):
        parse_expect(result_type, expect)


@pytest.mark.parametrize(
    ("result_type", "value", "reason"),
    [
        (ResultType.VERDICT, True, None),
        (ResultType.VERDICT, 1, "a verdict is True or False"),
        (ResultType.VERDICT, "yes", "a verdict is True or False"),
        (ResultType.NUMBER, 3, None),
        (ResultType.NUMBER, 0.5, None),
        (ResultType.NUMBER, True, "a number is an int or a float"),
        (ResultType.NUMBER, "3", "a number is an int or a float"),
        (ResultType.NUMBER, math.nan, "a number is finite"),
        (ResultType.NUMBER, INF, "a number is finite"),
        (ResultType.CATEGORY, "rejected", None),
        (ResultType.CATEGORY, "", "a category is a label"),
        (ResultType.CATEGORY, True, "a category is a label"),
    ],
)
def test_value_must_be_a_value_of_its_type(
    result_type: ResultType, value: object, reason: str | None
) -> None:
    found = check_value(result_type, value)

    assert (found is None) if reason is None else (reason in str(found))


@pytest.mark.parametrize(
    ("result_type", "expect", "value", "judgement"),
    [
        (ResultType.VERDICT, True, True, Judgement(Outcome.MATCH)),
        (ResultType.VERDICT, False, False, Judgement(Outcome.MATCH)),
        (ResultType.VERDICT, False, True, Judgement(Outcome.MISMATCH)),
        (ResultType.VERDICT, "any", False, Judgement(Outcome.OBSERVE_ONLY)),
        (ResultType.NUMBER, "[0.95, 1]", 1, Judgement(Outcome.MATCH)),
        (
            ResultType.NUMBER,
            "[0.95, 1]",
            0.9,
            Judgement(Outcome.MISMATCH, "below"),
        ),
        (
            ResultType.NUMBER,
            "[0, 200)",
            200,
            Judgement(Outcome.MISMATCH, "above"),
        ),
        (ResultType.NUMBER, "any", -7, Judgement(Outcome.OBSERVE_ONLY)),
        (
            ResultType.CATEGORY,
            {"one_of": ["rejected", "truncated"]},
            "truncated",
            Judgement(Outcome.MATCH),
        ),
        (
            ResultType.CATEGORY,
            {"one_of": ["rejected"]},
            "accepted",
            Judgement(Outcome.MISMATCH),
        ),
        (
            ResultType.CATEGORY,
            {"none_of": ["empty"]},
            "text",
            Judgement(Outcome.MATCH),
        ),
        (
            ResultType.CATEGORY,
            {"none_of": ["empty"]},
            "empty",
            Judgement(Outcome.MISMATCH),
        ),
        (
            ResultType.CATEGORY,
            "any",
            "accepted",
            Judgement(Outcome.OBSERVE_ONLY),
        ),
    ],
)
def test_result_is_judged_against_its_baseline(
    result_type: ResultType, expect: object, value: Value, judgement: Judgement
) -> None:
    baseline = parse_expect(result_type, expect)

    assert judge(Status.OK, value, baseline, TODAY) == judgement


@pytest.mark.parametrize(
    ("status", "outcome"),
    [(Status.ERROR, Outcome.ERROR), (Status.NOT_RUN, Outcome.NOT_RUN)],
)
def test_result_without_a_value_never_matches(
    status: Status, outcome: Outcome
) -> None:
    # False is the value a broken test would most easily be mistaken for.
    for expect in (False, "any"):
        baseline = parse_expect(ResultType.VERDICT, expect)

        assert judge(status, None, baseline, TODAY) == Judgement(outcome)
        assert judge(status, False, baseline, TODAY) == Judgement(outcome)


@pytest.mark.parametrize(
    ("deadline", "outcome"),
    [
        (None, Outcome.PENDING),
        (date(2026, 12, 4), Outcome.PENDING),
        # The deadline is the last day that is not overdue.
        (TODAY, Outcome.PENDING),
        (date(2026, 12, 2), Outcome.OVERDUE),
    ],
)
def test_pending_result_does_not_gate_until_its_deadline_has_passed(
    deadline: date | None, outcome: Outcome
) -> None:
    pending = Pending(deadline)

    assert pending.written == "pending"
    assert pending.overdue(TODAY) is (outcome is Outcome.OVERDUE)
    for value in (True, False, 0.5, "rejected"):
        assert judge(Status.OK, value, pending, TODAY) == Judgement(outcome)


@pytest.mark.parametrize(
    ("status", "outcome"),
    [(Status.ERROR, Outcome.ERROR), (Status.NOT_RUN, Outcome.NOT_RUN)],
)
def test_pending_result_without_a_value_is_not_pending(
    status: Status, outcome: Outcome
) -> None:
    # Pending means that the value is not settled. A test that gives no
    # value is broken, whatever its baseline.
    for deadline in (None, date(2000, 1, 1)):
        judgement = judge(status, None, Pending(deadline), TODAY)

        assert judgement == Judgement(outcome)


@pytest.mark.parametrize(
    "written", [date(2027, 1, 15), "2027-01-15", " 2027-01-15 "]
)
def test_deadline_is_a_date_or_a_date_as_text(written: object) -> None:
    assert parse_deadline(written) == date(2027, 1, 15)


@pytest.mark.parametrize(
    "written",
    ["soon", "2027-13-01", "01/15/2027", 20270115, None, datetime(2027, 1, 15)],
)
def test_deadline_that_is_not_a_date_is_rejected(written: object) -> None:
    with pytest.raises(BaselineError, match="is not a date such as 2027-01-15"):
        parse_deadline(written)


@pytest.mark.parametrize(
    ("outcomes", "conclusion"),
    [
        ([], Conclusion.INCOMPLETE),
        ([Outcome.MATCH, Outcome.MATCH], Conclusion.PASS),
        ([Outcome.MATCH, Outcome.MISMATCH], Conclusion.FAIL),
        ([Outcome.MATCH, Outcome.ERROR], Conclusion.FAIL),
        ([Outcome.MATCH, Outcome.NOT_RUN], Conclusion.INCOMPLETE),
        ([Outcome.NOT_RUN, Outcome.NOT_RUN], Conclusion.INCOMPLETE),
        ([Outcome.ERROR, Outcome.NOT_RUN], Conclusion.FAIL),
        ([Outcome.NOT_RUN, Outcome.MISMATCH], Conclusion.FAIL),
        ([Outcome.PENDING, Outcome.PENDING], Conclusion.PASS),
        ([Outcome.MATCH, Outcome.PENDING], Conclusion.PASS),
        ([Outcome.MATCH, Outcome.OVERDUE], Conclusion.FAIL),
        ([Outcome.PENDING, Outcome.NOT_RUN], Conclusion.INCOMPLETE),
        ([Outcome.OVERDUE, Outcome.NOT_RUN], Conclusion.FAIL),
    ],
)
def test_run_conclusion_follows_from_the_outcomes(
    outcomes: list[Outcome], conclusion: Conclusion
) -> None:
    assert conclude(outcomes) == conclusion
