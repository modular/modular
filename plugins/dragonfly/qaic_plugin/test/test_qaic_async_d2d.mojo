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
"""Test stream-ordered cross-device copies and waits (`QAIC_ASYNC_D2H=1`).

A copy between two devices returns without waiting for either, follows the work
queued before it on both devices, and precedes the work queued after it. A
cross-device `enqueue_wait_for` orders the waiting device without a host wait.
Each kernel spins before it touches memory, so an unordered copy would see the
wrong value.
"""

from common import print_test_header

from std.os import getenv
from std.testing import assert_true
from std.time import perf_counter_ns

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration


comptime N: Int = 1024
comptime SPIN: UInt32 = 50_000_000


@inline(.always)
def spin_hash(n: UInt32, spin: UInt32) -> UInt32:
    """Burns `spin` dependent iterations the compiler can't fold away."""
    var h = n ^ spin
    for i in range(Int(spin)):
        h = (h ^ (h >> 13)) * 0x5BD1E995 + UInt32(i)
    return h


def fill_after_spin(
    buf: Pointer[Float32, MutUnsafeAnyOrigin],
    n: UInt32,
    value: Float32,
    spin: UInt32,
):
    """Spins, then writes `value` to `buf[0:n]`; `buf[n]` keeps the spin live.
    """
    var h = spin_hash(n, spin)
    for i in range(Int(n)):
        buf.unsafe_offset(i)[] = value
    buf.unsafe_offset(Int(n))[] = Float32(h & 0xFF)


def scale_after_spin(
    src: Pointer[Float32, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    n: UInt32,
    spin: UInt32,
):
    """Spins, then writes `dst[i] = 2 * src[i]` for `i` in [0, n)."""
    var h = spin_hash(n, spin)
    for i in range(Int(n)):
        dst.unsafe_offset(i)[] = src.unsafe_offset(i)[] * 2.0
    dst.unsafe_offset(Int(n))[] = Float32(h & 0xFF)


def check_all(
    host_ptr: Pointer[Float32, _], expected: Float32, what: String
) raises:
    for i in range(N):
        if host_ptr.unsafe_offset(i)[] != expected:
            raise Error(
                what,
                ": element ",
                i,
                " is ",
                host_ptr.unsafe_offset(i)[],
                ", expected ",
                expected,
            )


def ms(ns: Int) -> Float64:
    return Float64(ns) / 1_000_000.0


def main() raises:
    print_test_header("QAIC stream-ordered cross-device copies")
    var async_on = getenv("QAIC_ASYNC_D2H") == "1"
    print("QAIC_ASYNC_D2H:", async_on)

    var a = DeviceContext.qaic(device_id=0)
    var b = DeviceContext.qaic(device_id=1)
    var fill_a = a.compile_function[fill_after_spin]()
    var fill_b = b.compile_function[fill_after_spin]()
    var scale_b = b.compile_function[scale_after_spin]()

    var src_a = a.enqueue_create_buffer[.float32](N + 1)
    var dst_b = b.enqueue_create_buffer[.float32](N + 1)
    var out_b = b.enqueue_create_buffer[.float32](N + 1)
    var pinned_b = b.enqueue_create_host_buffer[.float32](N + 1)
    var n = UInt32(N)

    # Warm up both devices and time one spinning kernel.
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(0),
        SPIN,
    )
    b.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_b,
        dst_b,
        n,
        Float32(0),
        SPIN,
    )
    a.synchronize()
    b.synchronize()
    var tk0 = perf_counter_ns()
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(0),
        SPIN,
    )
    a.synchronize()
    var t_kernel = perf_counter_ns() - tk0
    print("spinning kernel:", ms(t_kernel), "ms")

    # 1. The copy follows the source device's queued kernel, the destination
    # device's next kernel reads what it copied, and none of it waits on the
    # host.
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(1),
        SPIN,
    )
    var tc0 = perf_counter_ns()
    b.enqueue_copy(dst_b, src_a)
    var t_copy = perf_counter_ns() - tc0
    b.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        scale_b,
        dst_b,
        out_b,
        n,
        UInt32(0),
    )
    b.enqueue_copy(pinned_b, out_b)
    b.synchronize()
    print("cross-device copy enqueue behind a running kernel:", ms(t_copy))
    check_all(pinned_b.unsafe_ptr(), 2, "copy after a source-device kernel")
    if async_on and t_kernel > 20_000_000:
        assert_true(
            t_copy * 4 < t_kernel,
            "a cross-device copy waited for the device",
        )

    # 2. A later source-device kernel overwriting the source doesn't leak into
    # the copy.
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(3),
        SPIN,
    )
    b.enqueue_copy(dst_b, src_a)
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(4),
        UInt32(0),
    )
    b.enqueue_copy(pinned_b, dst_b)
    b.synchronize()
    a.synchronize()
    check_all(pinned_b.unsafe_ptr(), 3, "copy before an overwriting kernel")

    # 3. The copy lands after a destination-device kernel queued before it
    # that writes the same buffer.
    b.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_b,
        dst_b,
        n,
        Float32(5),
        SPIN,
    )
    b.enqueue_copy(dst_b, src_a)
    b.enqueue_copy(pinned_b, dst_b)
    b.synchronize()
    check_all(pinned_b.unsafe_ptr(), 4, "copy after a destination kernel")

    # 4. A cross-device wait orders the waiting device after the other one,
    # without a host wait.
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(6),
        SPIN,
    )
    var tw0 = perf_counter_ns()
    b.enqueue_wait_for(a)
    var t_wait = perf_counter_ns() - tw0
    b.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_b,
        out_b,
        n,
        Float32(7),
        UInt32(0),
    )
    b.synchronize()
    var ta0 = perf_counter_ns()
    a.synchronize()
    var t_after = perf_counter_ns() - ta0
    print(
        "cross-device wait enqueue:",
        ms(t_wait),
        "ms; source still running after the waiter finished:",
        ms(t_after),
        "ms",
    )
    if async_on and t_kernel > 20_000_000:
        assert_true(
            t_wait * 4 < t_kernel, "a cross-device wait blocked the host"
        )
        assert_true(
            t_after * 4 < t_kernel,
            "the waiting device finished before the other device's work",
        )

    # 5. The same with the devices swapped.
    b.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_b,
        out_b,
        n,
        Float32(8),
        SPIN,
    )
    tw0 = perf_counter_ns()
    a.enqueue_wait_for(b)
    t_wait = perf_counter_ns() - tw0
    a.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill_a,
        src_a,
        n,
        Float32(9),
        UInt32(0),
    )
    a.synchronize()
    ta0 = perf_counter_ns()
    b.synchronize()
    t_after = perf_counter_ns() - ta0
    print(
        "swapped: wait enqueue:",
        ms(t_wait),
        "ms; other still running after the waiter finished:",
        ms(t_after),
        "ms",
    )
    if async_on and t_kernel > 20_000_000:
        assert_true(
            t_wait * 4 < t_kernel, "a cross-device wait blocked the host"
        )
        assert_true(
            t_after * 4 < t_kernel,
            "the waiting device finished before the other device's work",
        )

    # 6. Many copies and waits without a drain in between.
    for i in range(100):
        a.enqueue_function(
            NPUExecutionConfiguration(num_threads=1),
            fill_a,
            src_a,
            n,
            Float32(i),
            UInt32(0),
        )
        b.enqueue_copy(dst_b, src_a)
        if i % 10 == 9:
            b.enqueue_wait_for(a)
        if i % 10 == 4:
            a.enqueue_wait_for(b)
    b.enqueue_copy(pinned_b, dst_b)
    b.synchronize()
    a.synchronize()
    check_all(pinned_b.unsafe_ptr(), 99, "long chain")
    # `unsafe_ptr()` doesn't keep the buffer alive through the check.
    _ = pinned_b^
    print("PASS")
