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
"""Specimen tests for an endpoint that goes down inside a shared fixture.

A test whose setup fails ends before the health check that follows every
test. The check then runs before the next test that reaches its own setup.
"""

from __future__ import annotations

import pytest
from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.specimens.endpoint_script import (
    OUTAGE_NOW,
    user,
)
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient
from test_common.endpoint_client.responses import ChatResponse


class TestSharedRequest:
    @pytest.fixture(scope="class")
    async def answer(self, client: EndpointClient) -> ChatResponse:
        return await client.chat(user(OUTAGE_NOW))

    @expect_row(
        "shared_request/first_use",
        status="error",
        outcome="error",
        phase="setup",
        error="ServerError",
        position=1,
    )
    @behavior_test(
        description="The first test that needs the shared request",
        result=ResultType.VERDICT,
        default=True,
    )
    async def test_first_use(
        self, answer: ChatResponse, report: Report
    ) -> None:
        report.verdict(answer.ok)

    @expect_row(
        "shared_request/second_use",
        status="error",
        outcome="error",
        phase="setup",
        error="ServerError",
        position=2,
    )
    @behavior_test(
        description="The second test that needs the shared request",
        result=ResultType.VERDICT,
        default=True,
    )
    async def test_second_use(
        self, answer: ChatResponse, report: Report
    ) -> None:
        report.verdict(answer.ok)


@expect_row(
    "specimen_outage_in_fixture/after_the_class",
    status="not_run",
    outcome="not_run",
    position=None,
)
@behavior_test(
    description="A test after the class whose fixture met the outage",
    result=ResultType.VERDICT,
    default=True,
)
async def test_after_the_class(client: EndpointClient, report: Report) -> None:
    report.verdict((await client.chat(user("hello"))).ok)
