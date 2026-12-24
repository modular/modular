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
"""Specimen tests that all match, in two groups.

The framework's tests run this file for a run that passes and for runs
with a test selection.
"""

from __future__ import annotations

from test_common.endpoint_behavior.markers import behavior, group, one_of
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.specimens.endpoint_script import (
    TOOL_CALL,
    user,
)
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient

pytestmark = group(description="Plain chat completions", name="chat")


@expect_row("chat/answers", group="chat", status="ok", outcome="match")
@behavior.verdict(default=True)
async def test_answers(client: EndpointClient, report: Report) -> None:
    """A chat completion has content"""
    response = await client.chat(user("hello"))
    report(bool(response.content))


@expect_row("chat/finish_reason", group="chat", value="stop", outcome="match")
@behavior.category(default=one_of("stop"))
async def test_finish_reason(client: EndpointClient, report: Report) -> None:
    """The finish reason of a short answer"""
    response = await client.chat(user("hello"))
    report(response.finish_reason or "none")


@group(description="Tool calling through the chat completions API")
class TestToolCalling:
    @expect_row(
        "tool_calling/required_produces_call",
        group="tool_calling",
        status="ok",
        outcome="match",
    )
    @behavior.verdict(default=True)
    async def test_required_produces_call(
        self, client: EndpointClient, report: Report
    ) -> None:
        """tool_choice=required produces a tool call"""
        response = await client.chat(user(TOOL_CALL), tool_choice="required")
        report(bool(response.tool_calls))
