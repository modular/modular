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
# GENERATED FILE, DO NOT EDIT MANUALLY!
# ===----------------------------------------------------------------------=== #

"""Reads the usage telemetry settings that the MAX engine uses."""

def is_enabled() -> bool:
    """
    Returns whether usage telemetry is enabled.

    Reads the same setting as the MAX engine: the
    ``MODULAR_TELEMETRY_ENABLED`` environment variable, then the
    ``[telemetry] enabled`` key of ``modular.cfg``. Release builds default
    to enabled and development builds to disabled.
    """

def is_crash_reporting_enabled() -> bool:
    """
    Returns whether crash reporting is enabled.

    Reads the same setting as the MAX engine: the
    ``MODULAR_CRASH_REPORTING_ENABLED`` environment variable, then the
    ``[crash_reporting] enabled`` key of ``modular.cfg``. Defaults to
    :func:`is_enabled`.
    """

def logs_export() -> tuple[str, list[tuple[str, str]]]:
    """
    Returns where the MAX engine exports logs and the headers it sends.

    The first item is the OTLP/HTTP base URL. The second is the operator's
    ``OTEL_EXPORTER_OTLP_HEADERS`` and ``OTEL_EXPORTER_OTLP_LOGS_HEADERS``,
    or none when that URL is Modular's collector. Returns ``("", [])`` when
    the configuration can't be read.
    """

def is_modular_endpoint(endpoint: str) -> bool:
    """
    Returns whether ``endpoint`` is Modular's collector.

    Exports there never carry the operator's OTLP headers.
    """
