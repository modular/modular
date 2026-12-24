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
"""Tests asynchronous QAIC kernel enqueue.

Each test enqueues a chain of ``N_LAUNCHES`` dependent kernels without
synchronizing in between, then checks the final buffer. The tests check:

* FIFO ordering across submissions on the single QAIC stream: each launch
  reads what the previous one wrote.
* Lifetime of per-launch argument storage while submissions are in
  flight. On the pack path, every launch passes a different scale
  ``k = i + 1`` as a staged scalar arg (``meta_storage``), so a launch that
  reads a stale or freed copy gives a wrong sum. The closure path compiles
  one closure and launches it with the same captures every time.
* ``ctx.synchronize()`` waiting for all queued work, not just the last
  submit.

Build with ``-D QAIC_ASYNC_TIMING=True`` to also check that the enqueue
loop returns well before the device finishes. That check measures
wall-clock time, so it is off by default and does not run in CI:

    ./bazelw test --config=local-ai100 \
      --mojocopt=-D --mojocopt=QAIC_ASYNC_TIMING=True \
      //plugins/dragonfly/qaic_plugin/test:test_qaic_async_enqueue.mojo.test
"""

from std.sys import get_defined_bool
from std.testing import TestSuite, assert_equal, assert_true
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import npu_work_range


comptime N_LAUNCHES: Int = 20
comptime BUF_LEN: Int = 256 * 1024
comptime SCALE_SUM: Int = N_LAUNCHES * (N_LAUNCHES + 1) // 2

comptime TIMING = get_defined_bool["QAIC_ASYNC_TIMING"]()
# The first run includes the kernel load, so the check uses the best run.
comptime RUNS: Int = 3 if TIMING else 1
# The enqueue loop must take less than this fraction of enqueue + sync.
comptime MAX_ENQUEUE_FRACTION: Float64 = 0.25


def scaled_add_kernel(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
    c: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Float32,
    n: UInt32,
):
    var (start, end) = npu_work_range(Int(n))
    for i in range(start, end):
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + k * b.unsafe_offset(i)[]


def fill_pattern(ptr: MutPointer[Float32, _]):
    # Small integers keep every partial sum exact in float32.
    for i in range(BUF_LEN):
        ptr.unsafe_offset(i)[] = Float32(i % 7 + 1)


def assert_scaled_pattern(
    ctx: DeviceContext, buf: DeviceBuffer[.float32], factor: Int
) raises:
    var host = List(length=BUF_LEN, fill=Float32(0))
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    var errors = 0
    for i in range(BUF_LEN):
        if host[i] != Float32((i % 7 + 1) * factor):
            errors += 1
    assert_equal(errors, 0, "mismatched elements")


def check_enqueue_fraction(name: StaticString, fraction: Float64) raises:
    print(name, "best enqueue / (enqueue + sync) =", fraction)
    assert_true(
        fraction < MAX_ENQUEUE_FRACTION,
        String(name, ": enqueue_function looks blocking"),
    )


def test_pack_path() raises:
    """Ping-pongs ``out = in + k * a`` between two buffers."""
    var ctx = DeviceContext.qaic(device_id=0)
    var buf_x = ctx.enqueue_create_buffer[.float32](BUF_LEN)
    var buf_y = ctx.enqueue_create_buffer[.float32](BUF_LEN)
    var buf_a = ctx.enqueue_create_buffer[.float32](BUF_LEN)

    var host = List(length=BUF_LEN, fill=Float32(0))
    fill_pattern(host.unsafe_ptr())
    ctx.enqueue_copy(buf_a, host)

    var func = ctx.compile_function[scaled_add_kernel]()
    var n = UInt32(BUF_LEN)
    var best_fraction: Float64 = 1.0

    for _ in range(RUNS):
        ctx.enqueue_copy(buf_x, host)
        ctx.synchronize()

        var t0 = perf_counter_ns()
        for i in range(N_LAUNCHES):
            var k = Float32(i + 1)
            if i % 2 == 0:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_threads=1),
                    func,
                    buf_x,
                    buf_a,
                    buf_y,
                    k,
                    n,
                )
            else:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_threads=1),
                    func,
                    buf_y,
                    buf_a,
                    buf_x,
                    k,
                    n,
                )
        var t1 = perf_counter_ns()
        ctx.synchronize()
        var t2 = perf_counter_ns()
        best_fraction = min(
            best_fraction, Float64(t1 - t0) / Float64(max(t2 - t0, 1))
        )

        # N_LAUNCHES is even, so the last launch wrote buf_x.
        assert_scaled_pattern(ctx, buf_x, 1 + SCALE_SUM)

    comptime if TIMING:
        check_enqueue_fraction("pack", best_fraction)


def test_closure_path() raises:
    """Accumulates ``out += inc`` in place."""
    var ctx = DeviceContext.qaic(device_id=0)
    var inc_dev = ctx.enqueue_create_buffer[.float32](BUF_LEN)
    var out_dev = ctx.enqueue_create_buffer[.float32](BUF_LEN)

    var host = List(length=BUF_LEN, fill=Float32(0))
    fill_pattern(host.unsafe_ptr())
    ctx.enqueue_copy(inc_dev, host)
    var zeros = List(length=BUF_LEN, fill=Float32(0))

    var inc = inc_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var dst = out_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var size = Int32(BUF_LEN)

    def accum_kernel() {var inc, var dst, var size}:
        for i in range(Int(size)):
            dst.unsafe_offset(i)[] = (
                dst.unsafe_offset(i)[] + inc.unsafe_offset(i)[]
            )

    var func = ctx.compile_closure[type_of(accum_kernel)]()
    var best_fraction: Float64 = 1.0

    for _ in range(RUNS):
        ctx.enqueue_copy(out_dev, zeros)
        ctx.synchronize()

        var t0 = perf_counter_ns()
        for _ in range(N_LAUNCHES):
            # The closure body runs once on each hardware thread. Use one
            # thread, or each thread adds `inc` again.
            ctx.enqueue_closure(
                func,
                accum_kernel,
                grid_dim=Dim(1),
                block_dim=Dim(1),
                num_cores=1,
                thread_mask=0x01,
            )
        var t1 = perf_counter_ns()
        ctx.synchronize()
        var t2 = perf_counter_ns()
        best_fraction = min(
            best_fraction, Float64(t1 - t0) / Float64(max(t2 - t0, 1))
        )

        assert_scaled_pattern(ctx, out_dev, N_LAUNCHES)

    _ = inc_dev
    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^
    comptime if TIMING:
        check_enqueue_fraction("closure", best_fraction)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
