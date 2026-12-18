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
"""Backend-dispatching Metal GPU trace capture.

Each helper forwards to the legacy AsyncRT capture or to the HAL Metal
extension, as `use_legacy_backend` selects.
"""

from .device_context import DeviceContext, use_legacy_backend
from max._driver.max_license.hal.extensions.device_print import (
    RawPluginDevicePrint,
)
from max._driver.max_license.hal.extensions.traits import extension
from max._driver.max_license.hal.extensions.trace_capture import (
    RawPluginTraceCapture,
)
from max._driver.max_license.hal.status import STATUS_UNSUPPORTED
from max.gpu.host._legacy._metal_capture import (
    _end_metal_trace_capture as _legacy_end_metal_trace_capture,
    _set_metal_gpu_print_enabled as _legacy_set_metal_gpu_print_enabled,
    _start_metal_trace_capture as _legacy_start_metal_trace_capture,
)


def _start_metal_trace_capture(ctx: DeviceContext, path: String) raises:
    """Starts a Metal GPU capture writing to `path` (a `.gputrace` file).

    Args:
        ctx: The Metal device context whose work is captured.
        path: Output file path; use a `.gputrace` extension for replay.

    Raises:
        If `ctx` is not a Metal context, its plugin does not export trace
        capture, capture is unavailable (set `MTL_CAPTURE_ENABLED=1` before
        launch), or a capture is already active.
    """
    comptime if use_legacy_backend():
        _legacy_start_metal_trace_capture(ctx, path)
    else:
        # A context boxed under another target's type would read the wrong
        # extension struct, so check the runtime API first.
        if ctx.api() != "metal":
            raise Error("Metal capture needs a Metal device context")
        comptime Ext = type_of(ctx._impl._context[].extensions())
        comptime if Ext.has[RawPluginTraceCapture]():
            # Metal captures only command buffers created after the start, so
            # drain earlier work rather than let it straddle the boundary.
            ctx.synchronize()
            try:
                extension[RawPluginTraceCapture](
                    ctx._impl._context[].extensions()
                ).start_capture(
                    ctx._impl._context[].raw_driver()[],
                    ctx._impl._context[].handle(),
                    path,
                )
            except e:
                # A standard status carries no plugin message, so name the fix
                # here as the legacy backend does.
                if e.status == STATUS_UNSUPPORTED:
                    raise Error(
                        "Metal GPU trace capture is unavailable; set"
                        " MTL_CAPTURE_ENABLED=1 before launching the process"
                    )
                raise e
        else:
            raise Error("Metal capture needs a Metal device context")


def _end_metal_trace_capture(ctx: DeviceContext) raises:
    """Ends the active Metal GPU capture and finalizes the `.gputrace` file.

    Args:
        ctx: The Metal device context with an active capture.

    Raises:
        If `ctx` is not a Metal context, its plugin does not export trace
        capture, or no capture is active.
    """
    comptime if use_legacy_backend():
        _legacy_end_metal_trace_capture(ctx)
    else:
        if ctx.api() != "metal":
            raise Error("Metal capture needs a Metal device context")
        comptime Ext = type_of(ctx._impl._context[].extensions())
        comptime if Ext.has[RawPluginTraceCapture]():
            # Committed work still running at the stop would truncate the
            # trace.
            ctx.synchronize()
            extension[RawPluginTraceCapture](
                ctx._impl._context[].extensions()
            ).stop_capture(
                ctx._impl._context[].raw_driver()[],
                ctx._impl._context[].handle(),
            )
        else:
            raise Error("Metal capture needs a Metal device context")


def _set_metal_gpu_print_enabled(ctx: DeviceContext, enabled: Bool) raises:
    """Enables or disables Metal GPU `print` for this context.

    Metal refuses trace captures once a kernel that can print has run with
    print on (under the legacy backend, any kernel), so disable print before
    such a launch in a process that captures. A kernel compiled with
    assertions enabled can print, because a failing assertion prints its
    message, so it counts too.
    Disabling also avoids `os_log` overhead during perf runs.
    Under the HAL, copies of `ctx` share the setting and other contexts keep
    their own.

    Args:
        ctx: The Metal device context.
        enabled: `False` to disable GPU print, `True` to re-enable it.

    Raises:
        If `ctx` is not a Metal context, or its plugin cannot toggle device
        print.
    """
    comptime if use_legacy_backend():
        _legacy_set_metal_gpu_print_enabled(ctx, enabled)
    else:
        if ctx.api() != "metal":
            raise Error("Metal GPU print control needs a Metal device context")
        comptime Ext = type_of(ctx._impl._context[].extensions())
        comptime if Ext.has[RawPluginDevicePrint]():
            extension[RawPluginDevicePrint](
                ctx._impl._context[].extensions()
            ).set_enabled(
                ctx._impl._context[].raw_driver()[],
                ctx._impl._context[].handle(),
                enabled,
            )
        else:
            raise Error("Metal GPU print control needs a Metal plugin")
