# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.ffi import CStringSpan

from ..plugin import RawDriver
from ..plugins import (
    ContextHandle,
    HALFunction,
    HALSymbolGroup,
    PluginResultCode,
)
from ..status import STATUS_SUCCESS, HALError
from .traits import TraceCaptureV1


struct RawPluginTraceCapture(HALSymbolGroup, TraceCaptureV1):
    """Trace-capture entry points of `M_driver_trace_capture.h`."""

    comptime manifest_group = "trace_capture"
    comptime manifest_required = False

    var trace_capture_start: HALFunction[
        "M_driver_trace_capture_start",
        def(
            context: ContextHandle,
            path: CStringSpan[_],
        ) thin abi("C") -> PluginResultCode,
        required=True,
    ]
    var trace_capture_stop: HALFunction[
        "M_driver_trace_capture_stop",
        def(context: ContextHandle) thin abi("C") -> PluginResultCode,
        required=True,
    ]

    def start_capture(
        self, driver: RawDriver, context: ContextHandle, var path: String
    ) raises HALError:
        var status = self.trace_capture_start.get()(
            context, path.as_c_string_span()
        )
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(
                    t"failed to start trace capture to '{path}': {err.message}"
                ),
            )

    def stop_capture(
        self, driver: RawDriver, context: ContextHandle
    ) raises HALError:
        var status = self.trace_capture_stop.get()(context)
        if status != STATUS_SUCCESS:
            var err = driver.get_status_message(status)
            raise HALError(
                err.status,
                message=String(t"failed to stop trace capture: {err.message}"),
            )
