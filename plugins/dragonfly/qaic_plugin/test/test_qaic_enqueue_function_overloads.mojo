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
"""Tests for all DeviceContext.enqueue_function overloads on QAIC.

To run (requires QAIC hardware):
    mojo test_qaic_enqueue_function_overloads.mojo
"""

from std.compile import compile_info
from std.testing import TestSuite, assert_equal, assert_raises
from max.gpu.host import DeviceContext, DeviceBuffer, Dim
from qaic_max._qaic_target_info import default_qaic_accelerator
from max.gpu.host import DeviceExternalFunction

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import (
    _enqueue_function_non_device_passable,
    qaic_split,
)

from qaic_std.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    npu_work_range,
)

comptime N: Int = 16
comptime NUM_CORES: Int = 4
comptime CHUNK: Int = N // NUM_CORES


def vec_add_kernel(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
    c: Pointer[Float32, MutUnsafeAnyOrigin],
):
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]


def fill_chunk_kernel(buf: Pointer[Float32, MutUnsafeAnyOrigin]):
    for i in range(CHUNK):
        buf.unsafe_offset(i)[] = Float32(42)


def double_kernel(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
):
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        b.unsafe_offset(i)[] = a.unsafe_offset(i)[] * Float32(2)


def _make_sequential_dev_buf(
    ctx: DeviceContext, n: Int
) raises -> DeviceBuffer[.float32]:
    """Allocates a device buffer initialised to [1, 2, ..., n]."""
    var host = List(
        length=n, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    var dev = ctx.enqueue_create_buffer[.float32](n)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^
    return dev^


def _read_back(
    ctx: DeviceContext, dev: DeviceBuffer[.float32], n: Int
) raises -> List[Float32]:
    """Copies device buffer to a host list."""
    var host = List(length=n, fill=Float32(0))
    ctx.enqueue_copy(host, dev)
    ctx.synchronize()
    return host^


def test_precompiled_checked_args() raises:
    """Overload: enqueue_function(DeviceFunction, *DevicePassable, ...) with DeviceBuffer args.
    """
    var ctx = DeviceContext.qaic()
    var a_dev = _make_sequential_dev_buf(ctx, N)
    var b_dev = ctx.enqueue_create_buffer[.float32](N)
    var c_dev = ctx.enqueue_create_buffer[.float32](N)

    var b_host = List(length=N, fill=Float32(10))
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = b_host^

    var func = ctx.compile_function[vec_add_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        a_dev,
        b_dev,
        c_dev,
    )
    ctx.synchronize()

    var result = _read_back(ctx, c_dev, N)
    for i in range(N):
        assert_equal(result[i], Float32(i + 11))


def test_npu_any_type_args() raises:
    """Overload: enqueue_function(DeviceFunction[npu], *AnyType, ...) bypassing DevicePassable.
    """
    var ctx = DeviceContext.qaic()
    var buf = ctx.enqueue_create_buffer[.float32](N)

    var func = ctx.compile_function[fill_chunk_kernel]()
    # qaic_split returns List[QAicBufferDescriptor], which is not DevicePassable,
    # so this needs the NPU-specific any-type overload.
    _enqueue_function_non_device_passable(
        ctx,
        func,
        qaic_split(buf, NUM_CORES),
        grid_dim=Dim(NUM_CORES),
        block_dim=Dim(0x01),
    )
    ctx.synchronize()

    var result = _read_back(ctx, buf, N)
    for i in range(N):
        assert_equal(result[i], Float32(42))


def test_npu_precompiled_closure() raises:
    """Overload: enqueue_function(DeviceFunction[make_npu_wrapper_closure], closure, ...) NPU closure.
    """
    var ctx = DeviceContext.qaic()
    var a_dev = _make_sequential_dev_buf(ctx, N)
    var b_dev = ctx.enqueue_create_buffer[.float32](N)

    var scale: Float32 = 3.0
    # `unsafe_ptr()` now ties the pointer origin to the buffer borrow; erase
    # it so the captured pointers don't embed tracked mutable origins that the
    # closure enqueue's aliasing check rejects.
    var a = a_dev.unsafe_ptr().as_unsafe_any_origin()
    var b = b_dev.unsafe_ptr().as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def scale_closure() {var a, var b, var scale}:
        for i in range(N):
            b.unsafe_offset(i)[] = a.unsafe_offset(i)[] * scale

    var func = ctx.compile_closure[type_of(scale_closure)]()
    ctx.enqueue_closure(
        func, scale_closure, grid_dim=Dim(1), block_dim=Dim(0x01)
    )
    ctx.synchronize()
    # Keep `a_dev` alive until the closure completes. The closure reaches it
    # through a pointer that doesn't keep it alive.
    _ = a_dev^

    var result = _read_back(ctx, b_dev, N)
    for i in range(N):
        assert_equal(result[i], Float32(i + 1) * scale)


def test_inline_thin() raises:
    """Overload: enqueue_function[thin_func](*args, ...) compile-and-enqueue for module-level kernel.
    """
    var ctx = DeviceContext.qaic()
    var a_dev = _make_sequential_dev_buf(ctx, N)
    var b_dev = ctx.enqueue_create_buffer[.float32](N)

    ctx.enqueue_function[double_kernel](
        a_dev, b_dev, grid_dim=Dim(1), block_dim=Dim(0x01)
    )
    ctx.synchronize()

    var result = _read_back(ctx, b_dev, N)
    for i in range(N):
        assert_equal(result[i], Float32(i + 1) * Float32(2))


# TODO: test_inline_capturing — disabled pending capturing-kernel support.
# Exercises: enqueue_function[capturing_func](*args, ...) with a locally-defined kernel.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
