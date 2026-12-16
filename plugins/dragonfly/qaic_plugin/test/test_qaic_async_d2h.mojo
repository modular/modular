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
"""Test stream-ordered host copies (`QAIC_ASYNC_D2H=1`).

A device-to-host copy into pinned memory returns without waiting for the
device, lands by the next `synchronize()`, and still reads what the work
submitted before it wrote. Host writes wait for kernels still reading their
destination. Each kernel spins before it touches memory, so an unordered copy
would see the wrong value.
"""

from common import print_test_header

from std.os import getenv
from std.testing import assert_equal, assert_true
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
    print_test_header("QAIC stream-ordered host copies")
    var async_on = getenv("QAIC_ASYNC_D2H") == "1"
    print("QAIC_ASYNC_D2H:", async_on)

    var ctx = DeviceContext.qaic(device_id=0)
    var fill = ctx.compile_function[fill_after_spin]()
    var scale = ctx.compile_function[scale_after_spin]()

    var dev = ctx.enqueue_create_buffer[.float32](N + 1)
    var dev2 = ctx.enqueue_create_buffer[.float32](N + 1)
    var pinned = ctx.enqueue_create_host_buffer[.float32](N + 1)
    var pinned2 = ctx.enqueue_create_host_buffer[.float32](N + 1)
    var pageable = List(length=N + 1, fill=Float32(0))
    var n = UInt32(N)

    # Warm up, and time one spinning kernel.
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(0),
        SPIN,
    )
    ctx.synchronize()
    var tk0 = perf_counter_ns()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(0),
        SPIN,
    )
    ctx.synchronize()
    var t_kernel = perf_counter_ns() - tk0
    print("spinning kernel:", ms(t_kernel), "ms")

    # 1. The copy returns before the kernel it follows finishes, and lands by
    # synchronize().
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(1),
        SPIN,
    )
    var tc0 = perf_counter_ns()
    ctx.enqueue_copy(pinned, dev)
    var t_copy = perf_counter_ns() - tc0
    ctx.synchronize()
    print("device-to-host enqueue behind a running kernel:", ms(t_copy), "ms")
    check_all(pinned.unsafe_ptr(), 1, "copy after kernel")
    if async_on and t_kernel > 20_000_000:
        assert_true(
            t_copy * 4 < t_kernel,
            "a pinned device-to-host copy waited for the device",
        )

    # 2. A later kernel overwriting the source doesn't leak into the copy.
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(2),
        SPIN,
    )
    ctx.enqueue_copy(pinned, dev)
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(3),
        UInt32(0),
    )
    ctx.synchronize()
    check_all(pinned.unsafe_ptr(), 2, "copy before an overwriting kernel")
    ctx.enqueue_copy(pinned, dev)
    ctx.synchronize()
    check_all(pinned.unsafe_ptr(), 3, "overwriting kernel")

    # 3. A pinned buffer a pending copy writes into, used as a host-to-device
    # source, carries the copied data.
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        fill,
        dev,
        n,
        Float32(4),
        SPIN,
    )
    ctx.enqueue_copy(pinned, dev)
    ctx.enqueue_copy(dev2, pinned)
    ctx.enqueue_copy(pinned2, dev2)
    ctx.synchronize()
    check_all(pinned2.unsafe_ptr(), 4, "pinned bounce")

    # 4. A host write waits for a kernel still reading its destination. Without
    # stream-ordered copies nothing orders the two, so only check it when on.
    for i in range(N + 1):
        pageable[i] = 5
    ctx.enqueue_copy(dev, pageable)
    ctx.synchronize()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_threads=1),
        scale,
        dev,
        dev2,
        n,
        SPIN,
    )
    for i in range(N + 1):
        pageable[i] = 7
    ctx.enqueue_copy(dev, pageable)
    ctx.enqueue_copy(pinned, dev2)
    ctx.synchronize()
    print("host write behind a reading kernel: kernel saw", pinned[0] / 2)
    if async_on:
        check_all(pinned.unsafe_ptr(), 10, "host write behind a reading kernel")

    # 5. Many submissions and copies without a drain in between.
    for i in range(200):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_threads=1),
            fill,
            dev,
            n,
            Float32(i),
            UInt32(0),
        )
        if i % 10 == 9:
            ctx.enqueue_copy(pinned, dev)
    ctx.synchronize()
    check_all(pinned.unsafe_ptr(), 199, "long chain")
    # `unsafe_ptr()` doesn't keep the buffers alive through the checks.
    _ = pinned^
    _ = pinned2^

    # This list's last use is an async copy; keep it alive past the sync.
    _ = pageable^
    print("PASS")
