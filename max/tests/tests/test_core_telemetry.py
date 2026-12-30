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

"""Covers the max._core.telemetry nanobind boundary.

Most values are covered on the C++ side by TelemetryTest; these cases pin the
Python-facing return types and that the logs export settings come as one
consistent pair.
"""

import pytest
from max._core import telemetry


def test_is_enabled_returns_bool() -> None:
    assert isinstance(telemetry.is_enabled(), bool)


def test_is_crash_reporting_enabled_returns_bool() -> None:
    assert isinstance(telemetry.is_crash_reporting_enabled(), bool)


def test_logs_export_filters_headers_for_its_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=secret")
    monkeypatch.setenv(
        "MODULAR_TELEMETRY_EXPORTERS_LOGS_HTTP_ENDPOINT",
        "https://telemetry.modular.com",
    )
    assert telemetry.logs_export() == ("https://telemetry.modular.com", [])

    monkeypatch.setenv(
        "MODULAR_TELEMETRY_EXPORTERS_LOGS_HTTP_ENDPOINT",
        "http://collector.internal:4318",
    )
    assert telemetry.logs_export() == (
        "http://collector.internal:4318",
        [("authorization", "secret")],
    )


def test_is_modular_endpoint() -> None:
    assert telemetry.is_modular_endpoint("https://telemetry.modular.com/v1")
    assert not telemetry.is_modular_endpoint("http://collector.internal:4318")
