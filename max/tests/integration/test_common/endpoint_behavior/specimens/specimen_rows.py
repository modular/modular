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
"""Specimen tests that produce every kind of row.

This file is not collected with the framework's tests. They run it in its
own pytest session against a stub endpoint and compare each row of the
results file with the row that the test declares here.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from test_common.endpoint_behavior.markers import ANY, behavior, group, one_of
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.specimens.endpoint_script import (
    REJECTION,
    SERVER_ERROR,
    SLOW_STREAM,
    STREAM,
    TOOL_CALL,
    user,
)
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient
from test_common.endpoint_client.responses import (
    ChatResponse,
    EndpointError,
    Exchange,
    StreamedChatResponse,
)

HELLO = user("hello")
# A strong reference keeps the task alive until the plugin counts and cancels
# it. asyncio holds running tasks weakly.
LEFT_RUNNING: list[asyncio.Task[StreamedChatResponse]] = []


@expect_row(
    "specimen_rows/verdict_that_matches",
    group="specimen_rows",
    description="The default answer of the stub is ok",
    result_type="verdict",
    status="ok",
    value=True,
    baseline=True,
    outcome="match",
    direction=None,
    message="",
    error=None,
    phase=None,
)
@behavior.verdict(default=True)
async def test_verdict_that_matches(
    client: EndpointClient, report: Report
) -> None:
    """The default answer of the stub is ok"""
    response = await client.chat(HELLO)
    report(response.content == "ok")


@expect_row(
    "specimen_rows/verdict_that_differs",
    status="ok",
    value=False,
    baseline=True,
    outcome="mismatch",
    direction=None,
    message="no tool call in the response",
)
@behavior.verdict(default=True)
async def test_verdict_that_differs(
    client: EndpointClient, report: Report
) -> None:
    """An answer without tools has a tool call"""
    response = await client.chat(HELLO)
    report(bool(response.tool_calls), "no tool call in the response")


@expect_row(
    "specimen_rows/number_inside_its_interval",
    result_type="number",
    status="ok",
    value=0.9,
    unit=None,
    baseline="[0.8, 1]",
    outcome="match",
    direction=None,
    message="9 of 10",
)
@behavior.number(default="[0.8, 1]")
async def test_number_inside_its_interval(report: Report) -> None:
    """A pass rate inside its interval"""
    report(9 / 10, "9 of 10")


@expect_row(
    "specimen_rows/number_below_its_interval",
    status="ok",
    value=0.5,
    outcome="mismatch",
    direction="below",
)
@behavior.number(default="[0.8, 1]")
async def test_number_below_its_interval(report: Report) -> None:
    """A pass rate below its interval"""
    report(0.5)


@expect_row(
    "specimen_rows/number_above_its_interval",
    status="ok",
    value=10,
    unit="tokens",
    baseline="[0, 10)",
    outcome="mismatch",
    direction="above",
)
@behavior.number(default="[0, 10)", unit="tokens")
async def test_number_above_its_interval(report: Report) -> None:
    """A count at the excluded end of its interval"""
    report(10)


@expect_row(
    "specimen_rows/number_with_any_baseline",
    status="ok",
    value=-3,
    baseline="any",
    outcome="observe_only",
)
@behavior.number(default=ANY)
async def test_number_with_any_baseline(report: Report) -> None:
    """A number that no baseline limits"""
    report(-3)


@expect_row(
    "specimen_rows/rejection_is_a_value",
    result_type="category",
    status="ok",
    value="rejected",
    baseline={"one_of": ["rejected"]},
    outcome="match",
)
@behavior.category(default=one_of("rejected"))
async def test_rejection_is_a_value(
    client: EndpointClient, report: Report
) -> None:
    """A request that the server rejects with status 400"""
    response = await client.chat(user(REJECTION))
    report("rejected" if response.status == 400 else "accepted")


@expect_row(
    "specimen_rows/category_outside_its_set",
    status="ok",
    value="accepted",
    baseline={"one_of": ["rejected", "truncated"]},
    outcome="mismatch",
    direction=None,
)
@behavior.category(default=one_of("truncated", "rejected"))
async def test_category_outside_its_set(
    client: EndpointClient, report: Report
) -> None:
    """An accepted request where the baseline allows two others"""
    response = await client.chat(HELLO)
    report("rejected" if response.status == 400 else "accepted")


@expect_row(
    "specimen_rows/failed_assert",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="AssertionError",
)
@behavior.verdict(default=False)
async def test_failed_assert(client: EndpointClient, report: Report) -> None:
    """A failed assert is an error and not a false verdict"""
    response = await client.chat(HELLO)
    assert response.content == "something else"
    report(True)


@expect_row(
    "specimen_rows/exception_after_the_report",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="RuntimeError: after the report",
)
@behavior.verdict(default=True)
async def test_exception_after_the_report(report: Report) -> None:
    """An exception after the report still gives an error"""
    report(True)
    raise RuntimeError("after the report")


@expect_row(
    "specimen_rows/no_report",
    status="error",
    outcome="error",
    phase="call",
    error="returned without a report",
)
@behavior.verdict(default=True)
async def test_no_report(report: Report) -> None:
    """A test that returns without a report"""


@expect_row(
    "specimen_rows/two_reports",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="reported 2 results",
)
@behavior.verdict(default=True)
async def test_two_reports(report: Report) -> None:
    """A test that reports twice"""
    report(True)
    report(True)


@expect_row(
    "specimen_rows/report_of_another_type",
    result_type="verdict",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="a verdict is True or False",
)
@behavior.verdict(default=True)
async def test_report_of_another_type(report: Report) -> None:
    """A report of a type that the marker does not declare"""
    report(1)


@expect_row(
    "specimen_rows/value_that_is_not_finite",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="a number is finite",
)
@behavior.number(default=ANY)
async def test_value_that_is_not_finite(report: Report) -> None:
    """A number that is not finite"""
    report(float("nan"))


@expect_row(
    "specimen_rows/skip_inside_the_test",
    status="error",
    outcome="error",
    phase="call",
    error="pytest.skip and pytest.xfail are not allowed",
)
@behavior.verdict(default=True)
async def test_skip_inside_the_test(report: Report) -> None:
    """pytest.skip inside a test"""
    pytest.skip("this model has no tools")


@expect_row(
    "specimen_rows/xfail_inside_the_test",
    status="error",
    outcome="error",
    phase="call",
    error="pytest.skip and pytest.xfail are not allowed",
)
@behavior.verdict(default=True)
async def test_xfail_inside_the_test(report: Report) -> None:
    """pytest.xfail inside a test"""
    pytest.xfail("known to fail")


@expect_row(
    "specimen_rows/xfail_marker_on_a_test_that_fails",
    status="error",
    outcome="error",
    phase="call",
    error="pytest.skip and pytest.xfail are not allowed",
)
@pytest.mark.xfail(reason="known to fail")
@behavior.verdict(default=True)
async def test_xfail_marker_on_a_test_that_fails(report: Report) -> None:
    """An xfail marker on a test that fails"""
    raise RuntimeError("as the marker says")


@expect_row(
    "specimen_rows/strict_xfail_marker_on_a_test_that_passes",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="XPASS(strict)",
)
@pytest.mark.xfail(strict=True, reason="known to fail")
@behavior.verdict(default=True)
async def test_strict_xfail_marker_on_a_test_that_passes(
    report: Report,
) -> None:
    """A strict xfail marker on a test that passes"""
    report(True)


@expect_row(
    "specimen_rows/message_that_is_an_exception",
    status="ok",
    value="failed",
    outcome="match",
    message="POST /v1/chat/completions returned status 500",
)
@behavior.category(default=one_of("failed"))
async def test_message_that_is_an_exception(
    client: EndpointClient, report: Report
) -> None:
    """A report whose message is the exception that the test caught"""
    try:
        await client.chat(user(SERVER_ERROR))
    except EndpointError as error:
        report("failed", error)


@expect_row(
    "specimen_rows/report_that_the_plugin_cannot_read",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="the endpoint behavior plugin failed: AttributeError",
)
@behavior.verdict(default=True)
async def test_report_that_the_plugin_cannot_read(report: Report) -> None:
    """A fault inside the plugin costs one row and not the run"""
    report(True)
    vars(report).clear()


@expect_row(
    "specimen_rows/server_error_is_not_a_value",
    status="error",
    value=None,
    outcome="error",
    phase="call",
    error="ServerError",
)
@behavior.verdict(default=False)
async def test_server_error_is_not_a_value(
    client: EndpointClient, report: Report
) -> None:
    """A 5xx response that the test does not catch"""
    response = await client.chat(user(SERVER_ERROR))
    report(response.ok)


@expect_row(
    "specimen_rows/server_error_that_the_test_observes",
    status="ok",
    value="failed",
    outcome="match",
)
@behavior.category(default=one_of("failed"))
async def test_server_error_that_the_test_observes(
    client: EndpointClient, report: Report
) -> None:
    """A 5xx response that the test catches and reports"""
    try:
        await client.chat(user(SERVER_ERROR))
    except EndpointError:
        report("failed")
    else:
        report("answered")


@pytest.fixture
async def broken_setup() -> None:
    raise RuntimeError("the fixture broke in setup")


@expect_row(
    "specimen_rows/fixture_that_breaks_in_setup",
    status="error",
    value=None,
    outcome="error",
    phase="setup",
    error="RuntimeError: the fixture broke in setup",
    duration_s=None,
)
@behavior.verdict(default=True)
async def test_fixture_that_breaks_in_setup(
    broken_setup: None, report: Report
) -> None:
    """A fixture that raises before the test"""
    report(True)


@pytest.fixture
async def second_report(report: Report) -> AsyncIterator[None]:
    yield
    report(False)


@expect_row(
    "specimen_rows/report_in_teardown",
    status="error",
    value=None,
    outcome="error",
    phase="teardown",
    error="another result during teardown",
)
@behavior.verdict(default=True)
async def test_report_in_teardown(second_report: None, report: Report) -> None:
    """A fixture that reports again after the test matched"""
    report(True)


@pytest.fixture
async def broken_cleanup() -> AsyncIterator[None]:
    yield
    raise RuntimeError("the fixture broke in cleanup")


@expect_row(
    "specimen_rows/fixture_that_breaks_in_cleanup",
    status="error",
    value=None,
    outcome="error",
    phase="teardown",
    error="RuntimeError: the fixture broke in cleanup",
)
@behavior.verdict(default=True)
async def test_fixture_that_breaks_in_cleanup(
    broken_cleanup: None, report: Report
) -> None:
    """A fixture that raises after the test reported"""
    report(True)


@expect_row(
    "specimen_rows/task_left_running",
    status="error",
    value=None,
    outcome="error",
    phase="teardown",
    error="left 1 task(s) running",
)
@behavior.verdict(default=True)
async def test_task_left_running(
    client: EndpointClient, report: Report
) -> None:
    """A test that starts a request and does not wait for it"""
    LEFT_RUNNING.append(
        asyncio.create_task(client.chat_stream(user(SLOW_STREAM)))
    )
    await asyncio.sleep(0.05)
    report(True)


@expect_row(
    "specimen_rows/number_of_each_parameter[1]", value=1, outcome="match"
)
@expect_row(
    "specimen_rows/number_of_each_parameter[2]",
    value=2,
    outcome="mismatch",
    direction="above",
)
@pytest.mark.parametrize("count", [1, 2])
@behavior.number(default="[1, 1]")
async def test_number_of_each_parameter(count: int, report: Report) -> None:
    """A parametrized test gives one row per parameter"""
    report(count)


@group(
    description="One streamed request that two tests observe", name="streaming"
)
class TestSharedStream:
    @pytest.fixture(scope="class")
    async def stream(self, client: EndpointClient) -> StreamedChatResponse:
        return await client.chat_stream(user(STREAM))

    @expect_row(
        "streaming/ends_with_the_marker",
        group="streaming",
        status="ok",
        value=True,
        outcome="match",
    )
    @behavior.verdict(default=True)
    async def test_ends_with_the_marker(
        self, stream: StreamedChatResponse, report: Report
    ) -> None:
        """The stream ends with the [DONE] marker"""
        report(stream.done)

    @expect_row(
        "streaming/content",
        group="streaming",
        status="ok",
        value="ab",
        outcome="match",
    )
    @behavior.category(default=one_of("ab"))
    async def test_content(
        self, stream: StreamedChatResponse, report: Report
    ) -> None:
        """The content of the stream's chunks, joined"""
        report(stream.content or "empty")


@group(description="Tool calling through the chat completions API")
class TestToolCalling:
    @pytest.fixture
    async def answer(self, client: EndpointClient) -> ChatResponse:
        return await client.chat(user(TOOL_CALL), tool_choice="required")

    @expect_row(
        "tool_calling/required_produces_call",
        group="tool_calling",
        status="ok",
        value=True,
        outcome="match",
    )
    @behavior.verdict(default=True)
    async def test_required_produces_call(
        self, answer: ChatResponse, report: Report
    ) -> None:
        """tool_choice=required produces a tool call"""
        report(bool(answer.tool_calls), "no tool call in the response")


@group(
    description="The client's list of exchanges is the history of the run",
    name="exchanges",
)
class TestExchanges:
    @pytest.fixture(scope="class")
    async def prepared(self, client: EndpointClient) -> Exchange:
        await client.chat(HELLO)
        return client.exchanges[-1]

    @expect_row(
        "exchanges/own_request_adds_one_record",
        group="exchanges",
        status="ok",
        value=1,
        outcome="match",
    )
    @behavior.number(default="[1, 1]")
    async def test_own_request_adds_one_record(
        self, prepared: Exchange, client: EndpointClient, report: Report
    ) -> None:
        """A test reads its own records from the length it noted"""
        before = len(client.exchanges)
        await client.chat(HELLO)
        report(len(client.exchanges[before:]))

    @expect_row(
        "exchanges/history_keeps_earlier_requests",
        group="exchanges",
        status="ok",
        value=True,
        outcome="match",
    )
    @behavior.verdict(default=True)
    async def test_history_keeps_earlier_requests(
        self, prepared: Exchange, client: EndpointClient, report: Report
    ) -> None:
        """A request from before this test is still in the list"""
        report(any(sent is prepared for sent in client.exchanges))


class TestJSONOutput:
    @expect_row(
        "json_output/group_name_from_the_class",
        group="json_output",
        status="ok",
        outcome="match",
    )
    @behavior.verdict(default=True)
    async def test_group_name_from_the_class(self, report: Report) -> None:
        """A class without a group marker still names the group"""
        report(True)
