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
"""Specimen tests for a run whose process dies in the second test."""

from __future__ import annotations

import os

from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test
from test_common.endpoint_behavior.plugin import Report


@behavior_test(
    description="A test that finishes before the process dies",
    result=ResultType.VERDICT,
    default=True,
)
async def test_finishes(report: Report) -> None:
    report.verdict(True)


@behavior_test(
    description="A test that takes the process down",
    result=ResultType.VERDICT,
    default=True,
)
async def test_kills_the_process(report: Report) -> None:
    os._exit(3)
