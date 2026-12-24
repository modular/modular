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
"""The one test of the example suite."""

from __future__ import annotations

from test_common.endpoint_behavior.markers import behavior, group
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_client.client import EndpointClient

pytestmark = group(description="An example group")


@behavior.verdict(default=True)
async def test_chat_answers(client: EndpointClient, report: Report) -> None:
    """A chat completion has status 200"""
    response = await client.chat(
        [{"role": "user", "content": "Say hello."}], max_tokens=8
    )
    report(response.status == 200, f"status {response.status}")
