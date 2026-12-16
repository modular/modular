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
"""QAIC (Qualcomm AI) device profiling functions for Mojo.

This module provides low-level access to QAIC JIT Profiling API.
"""

from std.ffi import CStringSpan

from max.gpu.host import DeviceContext
from max.gpu.host import (
    _CString,
    _checked,
    _DeviceContextPtr,
)

from qaic_std._qaic_dynload import _get_qaic_function
from qaic_sdk.host.qaic_runtime_types import (
    QAIC_PROFILING_INFERENCE_LATENCY_TYPE,
    QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
    QAIC_PROFILING_TYPE_RESERVED,
)
from std.collections import OptionalReg
from std.sys.info import CompilationTarget

from qaic_max.hal.extensions import (
    DragonflyProfiling,
    SupportsDragonflyProfilingV1,
)
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)


def _extension[
    target: CompilationTarget, //
](ctx: DeviceContext[target]) raises -> DragonflyProfiling:
    var hal = ctx.unwrap_hal()
    comptime Ext = type_of(hal._context[].extensions())
    comptime if conforms_to(Ext, SupportsDragonflyProfilingV1):
        return rebind[DragonflyProfiling](
            hal._context[].extensions().dragonfly_profiling()
        )
    else:
        raise Error("QAIC profiling needs the dragonfly HAL plugin")


def _c_string(
    mut name: String,
) -> OptionalReg[ImmPointer[Int8, ImmUntrackedOrigin]]:
    if name.byte_length() == 0:
        return None
    return (
        name.as_c_string_span()
        .ptr()
        .unsafe_bitcast[Int8]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )


def _hal_profiling_active(ctx: DeviceContext) raises -> Bool:
    var hal = ctx.unwrap_hal()
    return _extension(ctx).active(
        hal._context[]._core[]._raw[], hal._context[]._core[]._handle
    )


# ===-----------------------------------------------------------------------===#
# QAIC JIT Profiling API
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qaic_start_profiling(
    ctx: DeviceContext,
    profiling_level: UInt32 = 1,
    profiling_type: UInt32 = QAIC_PROFILING_INFERENCE_TRACE_TYPE,
    var file_name_prefix: String = "",
    var profiling_dir: String = "",
) raises:
    """Starts QAIC JIT profiling for performance analysis.

    Starts hardware-level profiling that captures detailed execution traces
    of kernel dispatches, memory transfers, and synchronization events.
    The profiling data is written to files when `qaic_stop_profiling` is called.

    Args:
        ctx: The QAIC DeviceContext.
        profiling_level: Verbosity level (1-3, higher = more detail, only 1 supported).
        profiling_type: Type of profiling data to collect. As of SDK 1.23, JIT
            profiling supports only `QAIC_PROFILING_INFERENCE_TRACE_TYPE`; the
            other types return `QS_INVAL` (they apply to the non-JIT compiled
            network profiling path, not this one):
            - `QAIC_PROFILING_INFERENCE_TRACE_TYPE` (0x02): JSON trace format
              (the only type valid for JIT profiling; default).
            - `QAIC_PROFILING_INFERENCE_LATENCY_TYPE` (0x01): Latency samples
              (not supported for JIT profiling).
            - `QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE` (0x03): Raw stats
              (not supported for JIT profiling).
        file_name_prefix: Optional prefix for output files.
        profiling_dir: Optional output directory. Empty uses the runtime's
            default.

    Raises:
        If profiling is already active or initialization fails.

    Example:
        ```mojo
        # Start profiling with default settings (JSON trace)
        qaic_start_profiling(ctx)

        # Execute kernels...
        ctx.enqueue_function(my_kernel, ...)
        ctx.synchronize()

        # Stop profiling and write data
        qaic_stop_profiling(ctx)
        # The trace files are now in the profiling directory.
        ```
    """
    comptime if HAL_DEVICE_CONTEXT:
        if _hal_profiling_active(ctx):
            raise Error("QAIC profiling is already active")
        var hal = ctx.unwrap_hal()
        _extension(ctx).start(
            hal._context[]._core[]._raw[],
            hal._context[]._core[]._handle,
            profiling_level,
            profiling_type,
            _c_string(file_name_prefix),
            _c_string(profiling_dir),
        )
        # The SDK reads both names during the call.
        _ = file_name_prefix^
        _ = profiling_dir^
        return
    # The spans are formed before the branches because the lifetime checker
    # rejects an interior origin that only one path defines. See
    # https://github.com/modular/modular/issues/7582.
    var prefix_span = file_name_prefix.as_c_string_span()
    var dir_span = profiling_dir.as_c_string_span()
    var prefix_ptr: Optional[type_of(prefix_span)] = None
    var dir_ptr: Optional[type_of(dir_span)] = None

    if file_name_prefix.byte_length() > 0:
        prefix_ptr = prefix_span
    if profiling_dir.byte_length() > 0:
        dir_ptr = dir_span

    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_startProfiling",
            def(
                _DeviceContextPtr[mut=True],
                UInt32,
                UInt32,
                type_of(prefix_ptr),
                type_of(dir_ptr),
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            profiling_level,
            profiling_type,
            prefix_ptr,
            dir_ptr,
        )
    )


@inline(.always)
def qaic_stop_profiling(ctx: DeviceContext) raises:
    """Stops QAIC JIT profiling and dumps collected data.

    Stops the profiling session started with `qaic_start_profiling` and writes
    the collected profiling data to files in the `profiling_dir` given when
    profiling started.

    Args:
        ctx: The QAIC DeviceContext.

    Raises:
        If profiling is not active or stopping fails.

    Example:
        ```mojo
        qaic_start_profiling(ctx)
        # ... execute kernels ...
        qaic_stop_profiling(ctx)
        print("Profiling data written to /tmp/qti-aic-profiling/")
        ```
    """
    comptime if HAL_DEVICE_CONTEXT:
        if not _hal_profiling_active(ctx):
            raise Error("QAIC profiling is not active")
        var hal = ctx.unwrap_hal()
        _extension(ctx).stop(
            hal._context[]._core[]._raw[], hal._context[]._core[]._handle
        )
        return
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_stopProfiling",
            def(_DeviceContextPtr[mut=True]) thin -> _CString[],
        ]()(ctx._handle_ptr())
    )


@inline(.always)
def qaic_is_profiling_active(ctx: DeviceContext) -> Bool:
    """Checks if QAIC JIT profiling is currently active.

    Args:
        ctx: The QAIC DeviceContext.

    Returns:
        True if profiling is active, False otherwise.
    """
    comptime if HAL_DEVICE_CONTEXT:
        try:
            return _hal_profiling_active(ctx)
        except:
            return False
    return _get_qaic_function[
        "AsyncRT_DeviceContext_qaic_isProfilingActive",
        def(_DeviceContextPtr[mut=True]) thin -> Bool,
    ]()(ctx._handle_ptr())
