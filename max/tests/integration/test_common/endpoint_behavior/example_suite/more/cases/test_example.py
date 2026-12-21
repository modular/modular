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
"""The one test of the example suite, with its inputs in two files."""

from __future__ import annotations

from pathlib import Path

from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test, group
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_client.client import EndpointClient

pytestmark = group(description="An example group")

# Each file that a test reads is in `data` of the suite.
HERE = Path(__file__).parent
QUESTION = (HERE / "question.txt").read_text().strip()
LIMIT = int((HERE.parent / "limit.txt").read_text())


@behavior_test(
    description="A chat completion has status 200",
    result=ResultType.VERDICT,
    default=True,
)
async def test_chat_answers(client: EndpointClient, report: Report) -> None:
    response = await client.chat(
        [{"role": "user", "content": QUESTION}], max_tokens=LIMIT
    )
    report.verdict(response.status == 200, f"status {response.status}")
