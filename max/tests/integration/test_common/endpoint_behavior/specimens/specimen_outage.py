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
"""Specimen tests for an endpoint that goes down after a test.

The declared rows are for an endpoint that does not come back within the
recovery wait.
"""

from __future__ import annotations

from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_behavior.specimens.endpoint_script import (
    OUTAGE,
    user,
)
from test_common.endpoint_behavior.specimens.expectations import expect_row
from test_common.endpoint_client.client import EndpointClient


@expect_row(
    "specimen_outage/before_the_outage",
    status="ok",
    outcome="match",
    position=1,
)
@behavior_test(
    description="A test that runs while the endpoint works",
    result=ResultType.VERDICT,
    default=True,
)
async def test_before_the_outage(
    client: EndpointClient, report: Report
) -> None:
    report.verdict((await client.chat(user("hello"))).ok)


@expect_row(
    "specimen_outage/breaks_the_endpoint",
    status="error",
    value=None,
    outcome="error",
    phase="health_check",
    error="the endpoint failed the health check after the test",
    position=2,
)
@behavior_test(
    description="A test whose request takes the endpoint down",
    result=ResultType.VERDICT,
    default=True,
)
async def test_breaks_the_endpoint(
    client: EndpointClient, report: Report
) -> None:
    report.verdict((await client.chat(user(OUTAGE))).ok)


@expect_row(
    "specimen_outage/first_after_the_outage",
    status="not_run",
    value=None,
    outcome="not_run",
    error=None,
    phase=None,
    position=None,
    duration_s=None,
)
@behavior_test(
    description="The first test after the outage",
    result=ResultType.VERDICT,
    default=True,
)
async def test_first_after_the_outage(
    client: EndpointClient, report: Report
) -> None:
    report.verdict((await client.chat(user("hello"))).ok)


@expect_row(
    "specimen_outage/second_after_the_outage",
    status="not_run",
    outcome="not_run",
    position=None,
)
@behavior_test(
    description="The second test after the outage",
    result=ResultType.VERDICT,
    default=True,
)
async def test_second_after_the_outage(
    client: EndpointClient, report: Report
) -> None:
    report.verdict((await client.chat(user("hello"))).ok)
