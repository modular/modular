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
"""End-to-end TileTensor NPU execution tests.

Validates the full round-trip for TileTensor kernels on the QAIC NPU:
  pack metadata -> dispatch -> verify output

Static layouts, which carry no runtime layout bytes:
1. TileTensor fill: scalar fill value -> TileTensor (1 TileTensor, 1 ptr)
2. TileTensor scale-in-place: TileTensor * scalar -> same TileTensor
3. TileTensor vector-add: A + B -> C  (3 static TileTensors)

Dynamic layouts, whose shape and stride travel to the device as metadata:
4. Bare-`Int` runtime dims reach the kernel correctly truncated
5. 8-byte dims survive both metadata alignments

To run:
    bazel test \\
        //plugins/dragonfly/qaic_plugin/test:test_tile_tensor.mojo.test
"""

from std.testing import TestSuite, assert_equal
from common import print_separator, print_test_header

from std.utils.coord import ComptimeInt

from layout import TensorEngine, TensorLayout, TileTensor, row_major
from layout.layout import RowMajorLayout

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration


# ===-----------------------------------------------------------------------===#
# Compile-time TileTensor type: 1x16, row-major, float32
# ===-----------------------------------------------------------------------===#

comptime _TT[Engine: TensorEngine] = TileTensor[
    .float32,
    RowMajorLayout[ComptimeInt[1], ComptimeInt[16]],
    MutUnsafeAnyOrigin,
    Engine=Engine,
]

comptime WIDTH: Int = 16


# ===-----------------------------------------------------------------------===#
# Kernel 1: fill TileTensor with a constant (1 TileTensor + 1 Pointer)
# ===-----------------------------------------------------------------------===#


def tt_fill[
    Engine: TensorEngine
](output: _TT[Engine], value: Pointer[Float32, MutUnsafeAnyOrigin],):
    """Fills every element of output with value[]."""
    var v = value[]
    for i in range(WIDTH):
        output[0, i] = v


# ===-----------------------------------------------------------------------===#
# Kernel 2: scale TileTensor in-place (1 TileTensor + 1 Pointer)
# ===-----------------------------------------------------------------------===#


def tt_scale_inplace[
    Engine: TensorEngine
](buf: _TT[Engine], scale: Pointer[Float32, MutUnsafeAnyOrigin],):
    """Multiplies every element of buf by scale[] in-place."""
    var s = scale[]
    for i in range(WIDTH):
        buf[0, i] = buf[0, i] * s


# ===-----------------------------------------------------------------------===#
# Kernel 3: vector add (3 TileTensors)
# ===-----------------------------------------------------------------------===#


def tt_vector_add[
    Engine: TensorEngine
](a: _TT[Engine], b: _TT[Engine], result: _TT[Engine],):
    """Computes result[i] = a[i] + b[i] for all i."""
    for i in range(WIDTH):
        result[0, i] = a[0, i] + b[0, i]


# ===-----------------------------------------------------------------------===#
# Static-layout tests
# ===-----------------------------------------------------------------------===#


def run_tt_fill() raises -> Bool:
    """Test 1: fill TileTensor with constant (1 TileTensor + 1 ptr arg)."""
    print("  Setting up buffers...")

    var ctx = DeviceContext.qaic()

    # Allocate device buffers
    var output_dev = ctx.enqueue_create_buffer[.float32](WIDTH)
    var value_dev = ctx.enqueue_create_buffer[.float32](1)

    # Initialise fill value and copy to device
    var value_host: List[Float32] = [Float32(42.0)]

    ctx.enqueue_copy(value_dev, value_host)
    ctx.synchronize()

    # This list's last use is an async copy; keep it alive past the sync.
    _ = value_host^

    # Construct TileTensor from DeviceBuffer
    var layout = row_major[1, 16]()
    var output_tt = TileTensor(output_dev, layout).as_unsafe_any_origin()

    # Dispatch
    print("  Dispatching tt_fill...")
    var func = ctx.compile_function[tt_fill[type_of(output_tt).Engine]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        output_tt,
        value_dev,
    )
    ctx.synchronize()

    # Read back and verify
    var result_host = List(length=WIDTH, fill=Float32(0))
    ctx.enqueue_copy(result_host, output_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(WIDTH):
        if abs(result_host[i] - Float32(42.0)) > Float32(0.001):
            print(
                "    MISMATCH at",
                i,
                ": got",
                result_host[i],
                "expected 42.0",
            )
            errors += 1

    if errors == 0:
        print("  PASS: all", WIDTH, "elements == 42.0")
        return True
    else:
        print("  FAIL:", errors, "mismatches")
        return False


def run_tt_scale_inplace() raises -> Bool:
    """Test 2: scale TileTensor in-place (1 TileTensor + 1 ptr, read+write)."""
    print("  Setting up buffers...")

    var ctx = DeviceContext.qaic()

    # Allocate device buffers
    var buf_dev = ctx.enqueue_create_buffer[.float32](WIDTH)
    var scale_dev = ctx.enqueue_create_buffer[.float32](1)

    # Initialise input data and copy to device
    var buf_host = List(
        length=WIDTH, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )  # 1.0 .. 16.0
    var scale_host: List[Float32] = [Float32(2.0)]

    ctx.enqueue_copy(buf_dev, buf_host)
    ctx.enqueue_copy(scale_dev, scale_host)
    ctx.synchronize()

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = buf_host^
    _ = scale_host^

    # Construct TileTensor from DeviceBuffer
    var layout = row_major[1, 16]()
    var buf_tt = TileTensor(buf_dev, layout).as_unsafe_any_origin()

    # Dispatch
    print("  Dispatching tt_scale_inplace...")
    var func = ctx.compile_function[tt_scale_inplace[type_of(buf_tt).Engine]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        buf_tt,
        scale_dev,
    )
    ctx.synchronize()

    # Read back and verify  (expected: 2, 4, 6, ... 32)
    var result_host = List(length=WIDTH, fill=Float32(0))
    ctx.enqueue_copy(result_host, buf_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(WIDTH):
        var expected = Float32(i + 1) * Float32(2.0)
        if abs(result_host[i] - expected) > Float32(0.001):
            print(
                "    MISMATCH at",
                i,
                ": got",
                result_host[i],
                "expected",
                expected,
            )
            errors += 1

    if errors == 0:
        print("  PASS: all", WIDTH, "elements correct")
        return True
    else:
        print("  FAIL:", errors, "mismatches")
        return False


def run_tt_vector_add() raises -> Bool:
    """Test 3: vector-add across 3 TileTensors."""
    print("  Setting up buffers...")

    var ctx = DeviceContext.qaic()

    var a_dev = ctx.enqueue_create_buffer[.float32](WIDTH)
    var b_dev = ctx.enqueue_create_buffer[.float32](WIDTH)
    var result_dev = ctx.enqueue_create_buffer[.float32](WIDTH)

    var a_host = List(
        length=WIDTH, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )  # 1 .. 16
    var b_host = List(
        length=WIDTH, fill_with=lambda (i: Int) -> Float32: Float32((i + 1) * 2)
    )  # 2 .. 32

    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = b_host^

    var layout = row_major[1, 16]()
    var a_tt = TileTensor(a_dev, layout).as_unsafe_any_origin()
    var b_tt = TileTensor(b_dev, layout).as_unsafe_any_origin()
    var result_tt = TileTensor(result_dev, layout).as_unsafe_any_origin()

    print("  Dispatching tt_vector_add (3 static TileTensors)...")
    var func = ctx.compile_function[tt_vector_add[type_of(a_tt).Engine]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        func,
        a_tt,
        b_tt,
        result_tt,
    )
    ctx.synchronize()

    var result_host = List(length=WIDTH, fill=Float32(0))
    ctx.enqueue_copy(result_host, result_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(WIDTH):
        var expected = Float32(i + 1) + Float32((i + 1) * 2)
        if abs(result_host[i] - expected) > Float32(0.001):
            print(
                "    MISMATCH at",
                i,
                ": got",
                result_host[i],
                "expected",
                expected,
            )
            errors += 1

    if errors == 0:
        print("  PASS: all", WIDTH, "elements correct")
        return True
    else:
        print("  FAIL:", errors, "mismatches")
        return False


def test_tile_tensor_e2e() raises:
    print_test_header("TileTensor E2E NPU Execution Tests")
    print()

    var total = 0
    var passed = 0

    total += 1
    print("Test 1: tt_fill (1 TileTensor output + scalar fill value)")
    if run_tt_fill():
        passed += 1
    print()

    total += 1
    print("Test 2: tt_scale_inplace (1 TileTensor read+write + scalar scale)")
    if run_tt_scale_inplace():
        passed += 1
    print()

    total += 1
    print("Test 3: tt_vector_add (3 static TileTensors)")
    if run_tt_vector_add():
        passed += 1
    print()

    print_separator()
    print("Results:", passed, "/", total, "tests passed")
    if passed == total:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print_separator()

    assert_equal(passed, total)


# ===-----------------------------------------------------------------------===#
# Dynamic-layout tests
#
# A dynamic `TileTensor` ships its shape and stride to the device as metadata.
# But the host and device sizes might differ, so this is exercising the
# serializer to make sure it handles these cases properly.
# ===-----------------------------------------------------------------------===#


def probe_dims[
    c_layout: TensorLayout,
](
    c_tensor: TileTensor[.float16, c_layout, MutUnsafeAnyOrigin],
    out_buf: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """Writes the kernel-visible shape/stride of `c_tensor` into `out_buf`."""
    out_buf.unsafe_offset(0)[] = Int32(c_tensor.dim(0))
    out_buf.unsafe_offset(1)[] = Int32(c_tensor.dim(1))
    out_buf.unsafe_offset(2)[] = Int32(c_tensor.layout.stride[0]().value())
    out_buf.unsafe_offset(3)[] = Int32(c_tensor.layout.stride[1]().value())


def store_int64_dims[
    layout: TensorLayout,
](
    tensor: TileTensor[.float16, layout, MutUnsafeAnyOrigin],
    out_buf: Pointer[Int64, MutUnsafeAnyOrigin],
):
    """Writes the kernel-visible 8-byte shape and stride of `tensor` into
    `out_buf[1:5]`."""
    out_buf.unsafe_offset(1)[] = Int64(tensor.dim(0))
    out_buf.unsafe_offset(2)[] = Int64(tensor.dim(1))
    out_buf.unsafe_offset(3)[] = Int64(tensor.layout.stride[0]().value())
    out_buf.unsafe_offset(4)[] = Int64(tensor.layout.stride[1]().value())


def probe_int64_dims[
    layout: TensorLayout,
](
    tensor: TileTensor[.float16, layout, MutUnsafeAnyOrigin],
    out_buf: Pointer[Int64, MutUnsafeAnyOrigin],
):
    """Writes the kernel-visible 8-byte shape and stride of `tensor` into
    `out_buf[1:5]`."""
    store_int64_dims(tensor, out_buf)


def probe_tagged_int64_dims[
    layout: TensorLayout,
](
    tag: UInt32,
    tensor: TileTensor[.float16, layout, MutUnsafeAnyOrigin],
    out_buf: Pointer[Int64, MutUnsafeAnyOrigin],
):
    """Writes `tag` into `out_buf[0]` and the kernel-visible 8-byte shape and
    stride of `tensor` into `out_buf[1:5]`."""
    out_buf.unsafe_offset(0)[] = Int64(tag)
    store_int64_dims(tensor, out_buf)


def test_tile_tensor_dynamic_dims() raises:
    """A dynamic `TileTensor` built with bare-`Int` runtime dims reaches the
    kernel with the dims the host sent."""
    with DeviceContext.qaic(device_id=0) as ctx:
        var M: Int32 = 1024
        var N: Int32 = 512

        var data_buf = ctx.enqueue_create_buffer[.float16](Int(M) * Int(N))
        var out_dev = ctx.enqueue_create_buffer[.int32](4)
        var out_host = List(length=4, fill=Int32(-1))
        ctx.enqueue_copy(out_dev, out_host)
        ctx.synchronize()

        # Bare `Int` runtime dims — the exact pattern the bug corrupted.
        var c_tensor = TileTensor(data_buf, row_major(Int(M), Int(N)))

        comptime func = probe_dims[c_tensor.LayoutType]
        var kernel = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_threads=1),
            kernel,
            c_tensor,
            out_dev,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()

        var d0 = out_host[0]
        var d1 = out_host[1]
        var s0 = out_host[2]
        var s1 = out_host[3]
        _ = data_buf
        _ = out_dev

        assert_equal(Int(d0), Int(M))
        assert_equal(Int(d1), Int(N))
        assert_equal(Int(s0), Int(N))
        assert_equal(Int(s1), 1)


def check_int64_dims[tagged: Bool]() raises:
    """Checks that a dynamic `TileTensor` with 8-byte dims reaches the kernel
    intact, with a `UInt32` before it when `tagged`."""
    with DeviceContext.qaic(device_id=0) as ctx:
        comptime M = 24
        comptime N = 40
        var data_buf = ctx.enqueue_create_buffer[.float16](M * N)
        var out_dev = ctx.enqueue_create_buffer[.int64](5)
        ctx.enqueue_memset(out_dev, -1)

        var tensor = TileTensor(data_buf, row_major(M, N)).make_dynamic[
            .int64
        ]()
        comptime if tagged:
            comptime func = probe_tagged_int64_dims[tensor.LayoutType]
            var kernel = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_threads=1),
                kernel,
                UInt32(7),
                tensor,
                out_dev,
            )
        else:
            comptime func = probe_int64_dims[tensor.LayoutType]
            var kernel = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_threads=1),
                kernel,
                tensor,
                out_dev,
            )

        var words = List[Int64](length=5, fill=0)
        ctx.enqueue_copy(words.unsafe_ptr(), out_dev)
        ctx.synchronize()
        _ = data_buf

        assert_equal(words[0], Int64(7) if tagged else Int64(-1))
        assert_equal(words[1], M)
        assert_equal(words[2], N)
        assert_equal(words[3], N)
        assert_equal(words[4], 1)


def test_tile_tensor_int64_dims() raises:
    """A dynamic `TileTensor` with 8-byte dims reaches the kernel intact
    wherever its metadata lands. The runtime packs inline slots at 4-byte
    granularity, so the metadata sits at 4 mod 8 in exactly one of the two
    runs: with and without a `UInt32` before it."""
    check_int64_dims[tagged=False]()
    check_int64_dims[tagged=True]()


# ===-----------------------------------------------------------------------===#
# Main
# ===-----------------------------------------------------------------------===#


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
