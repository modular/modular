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

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from max.serve.telemetry import common

_TELEMETRY = "MODULAR_TELEMETRY_ENABLED"
_CRASH_REPORTING = "MODULAR_CRASH_REPORTING_ENABLED"


@pytest.mark.parametrize("usage_telemetry", ["true", "false"])
def test_disable_usage_telemetry_keeps_crash_reporting(
    monkeypatch: pytest.MonkeyPatch, usage_telemetry: str
) -> None:
    monkeypatch.setenv(_TELEMETRY, usage_telemetry)
    monkeypatch.delenv(_CRASH_REPORTING, raising=False)
    # Like the engine, crash reporting defaults to the usage telemetry switch.
    monkeypatch.setattr(
        common,
        "_engine_telemetry",
        SimpleNamespace(
            is_crash_reporting_enabled=lambda: os.environ[_TELEMETRY] == "true"
        ),
    )

    common.disable_usage_telemetry()

    assert os.environ[_TELEMETRY] == "false"
    assert os.environ[_CRASH_REPORTING] == usage_telemetry
