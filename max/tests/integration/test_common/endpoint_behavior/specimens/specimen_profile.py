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
"""Specimen tests that a model profile judges.

``PROFILE`` is the profile file of the run. The framework's tests write it
to a directory and name it with ``--profile``. Each test declares the row
that it must produce with that profile.
"""

from __future__ import annotations

from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.profiles import Parameters
from test_common.endpoint_behavior.specimens.endpoint_script import user
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient

PROFILE_NAME = "specimen-profile"
MODEL = "specimen-model"
PROFILE = """\
profile: specimen-profile
description: The profile that judges the specimen tests
parameters:
  model: specimen-model
  max_context_length: 4096
  max_output_tokens: 512
baselines:
  specimen_profile/row_with_the_default:
    expect: true
  specimen_profile/row_that_differs_with_a_reason:
    expect: false
    reason: This deployment answers without content.
  specimen_profile/row_that_differs_without_a_reason:
    expect: false
  specimen_profile/row_that_accepts_every_value:
    expect: any
    reason: The value changes during a rollout.
  specimen_profile/row_of_another_type:
    expect: true
  specimen_profile/row_that_the_result_does_not_match:
    expect: {one_of: [length]}
    reason: This deployment cuts every answer.
  specimen_profile/pending_row:
    expect: pending
  specimen_profile/pending_row_before_its_deadline:
    expect: pending
    deadline: "2999-12-31"
    reason: The value is collected until the deadline.
  specimen_profile/pending_row_after_its_deadline:
    expect: pending
    deadline: 2000-01-01
  specimen_profile/pending_row_of_a_test_that_raises:
    expect: pending
  specimen_profile/pending_test_with_a_row:
    expect: false
    reason: This profile has its value.
  specimen_profile/overdue_test_with_a_pending_row:
    expect: pending
  specimen_profile/context_length_of_the_profile:
    expect: "[4096, 4096]"
"""

_PAST = "2000-01-01"


@expect_row(
    "specimen_profile/row_with_the_default",
    outcome="match",
    baseline=True,
    default=True,
    reason=None,
)
@behavior_test(
    description="A row that has the default of the test",
    result=ResultType.VERDICT,
    default=True,
)
async def test_row_with_the_default(
    client: EndpointClient, report: Report
) -> None:
    response = await client.chat(user("hello"))
    report.verdict(bool(response.content))


@expect_row(
    "specimen_profile/row_that_differs_with_a_reason",
    value=False,
    outcome="match",
    baseline=False,
    default=True,
    reason="This deployment answers without content.",
)
@behavior_test(
    description="A row that expects another value than the default",
    result=ResultType.VERDICT,
    default=True,
)
async def test_row_that_differs_with_a_reason(report: Report) -> None:
    report.verdict(False)


@expect_row(
    "specimen_profile/row_that_differs_without_a_reason",
    status="ok",
    value=False,
    outcome="match",
    baseline=False,
    default=True,
    reason=None,
)
@behavior_test(
    description="A row without a reason still judges with its own value",
    result=ResultType.VERDICT,
    default=True,
)
async def test_row_that_differs_without_a_reason(report: Report) -> None:
    report.verdict(False)


@expect_row(
    "specimen_profile/row_that_accepts_every_value",
    value=0.25,
    outcome="match",
    baseline="any",
    default="[0.9, 1]",
)
@behavior_test(
    description="A row that accepts every value of the type",
    result=ResultType.NUMBER,
    default="[0.9, 1]",
)
async def test_row_that_accepts_every_value(report: Report) -> None:
    report.number(0.25)


@expect_row(
    "specimen_profile/row_of_another_type",
    status="error",
    outcome="error",
    phase="setup",
    baseline=None,
    error="is not a number baseline: True is not an interval",
)
@behavior_test(
    description="A row whose value has the form of another result type",
    result=ResultType.NUMBER,
    default="[0.9, 1]",
)
async def test_row_of_another_type(report: Report) -> None:
    report.number(1)


@expect_row(
    "specimen_profile/row_that_the_result_does_not_match",
    value="stop",
    outcome="mismatch",
    baseline={"one_of": ["length"]},
    default={"one_of": ["stop"]},
)
@behavior_test(
    description="A result that matches the default and not the row",
    result=ResultType.CATEGORY,
    default={"one_of": ["stop"]},
)
async def test_row_that_the_result_does_not_match(report: Report) -> None:
    report.category("stop")


@expect_row(
    "specimen_profile/no_row",
    status="error",
    outcome="error",
    phase="setup",
    baseline=None,
    default=True,
    error="the profile specimen-profile has no row for this test, and the"
    " test is not marked pending",
)
@behavior_test(
    description="A test that the profile has no row for",
    result=ResultType.VERDICT,
    default=True,
)
async def test_no_row(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/pending_row",
    status="ok",
    value=False,
    outcome="pending",
    baseline="pending",
    default=True,
    deadline=None,
)
@behavior_test(
    description="A pending row records a value that is not the default",
    result=ResultType.VERDICT,
    default=True,
)
async def test_pending_row(report: Report) -> None:
    report.verdict(False)


@expect_row(
    "specimen_profile/pending_row_before_its_deadline",
    outcome="pending",
    baseline="pending",
    deadline="2999-12-31",
    reason="The value is collected until the deadline.",
)
@behavior_test(
    description="A pending row with a deadline that has not passed",
    result=ResultType.VERDICT,
    default=True,
)
async def test_pending_row_before_its_deadline(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/pending_row_after_its_deadline",
    status="ok",
    value=True,
    outcome="overdue",
    baseline="pending",
    deadline=_PAST,
)
@behavior_test(
    description="A pending row with a deadline that has passed",
    result=ResultType.VERDICT,
    default=True,
)
async def test_pending_row_after_its_deadline(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/pending_row_of_a_test_that_raises",
    status="error",
    outcome="error",
    phase="call",
    baseline="pending",
    error="RuntimeError: the test broke",
)
@behavior_test(
    description="A pending row does not excuse a test without a value",
    result=ResultType.VERDICT,
    default=True,
)
async def test_pending_row_of_a_test_that_raises(report: Report) -> None:
    raise RuntimeError("the test broke")


@expect_row(
    "specimen_profile/pending_test_without_a_row",
    status="ok",
    value="stop",
    outcome="pending",
    baseline="pending",
    default={"one_of": ["length"]},
    deadline=None,
)
@behavior_test(
    description="A pending test needs no row",
    result=ResultType.CATEGORY,
    default={"one_of": ["length"]},
    pending=True,
)
async def test_pending_test_without_a_row(report: Report) -> None:
    report.category("stop")


@expect_row(
    "specimen_profile/pending_test_with_a_row",
    value=True,
    outcome="mismatch",
    baseline=False,
    deadline=None,
)
@behavior_test(
    description="A row with a value gates a test that is marked pending",
    result=ResultType.VERDICT,
    default=True,
    pending=True,
    deadline="2999-12-31",
)
async def test_pending_test_with_a_row(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/overdue_test_without_a_row",
    status="ok",
    outcome="overdue",
    baseline="pending",
    deadline=_PAST,
)
@behavior_test(
    description="A pending test past the deadline of its marker",
    result=ResultType.VERDICT,
    default=True,
    pending=True,
    deadline=_PAST,
)
async def test_overdue_test_without_a_row(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/overdue_test_with_a_pending_row",
    outcome="pending",
    baseline="pending",
    deadline=None,
)
@behavior_test(
    description="A pending row replaces the deadline of the marker",
    result=ResultType.VERDICT,
    default=True,
    pending=True,
    deadline=_PAST,
)
async def test_overdue_test_with_a_pending_row(report: Report) -> None:
    report.verdict(True)


@expect_row(
    "specimen_profile/context_length_of_the_profile",
    value=4096,
    outcome="match",
    baseline="[4096, 4096]",
)
@behavior_test(
    description="A test reads a parameter of the profile as an input",
    result=ResultType.NUMBER,
    default="[4096, 4096]",
)
async def test_context_length_of_the_profile(
    profile: Parameters, report: Report
) -> None:
    report.number(profile.max_context_length, unit="tokens")
