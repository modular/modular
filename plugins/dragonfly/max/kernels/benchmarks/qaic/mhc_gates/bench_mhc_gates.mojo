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
"""Wall-clock per-call time of the stock `hyper_connection.gates` kernel
on AI100.

Target: AI100 (aic100), `DRAGONFLY_NUM_CORES` NSPs,
the `hc_mult` of 4 and the 20 Sinkhorn iterations of GLM-5.3-Flash,
over 1 token (decode), 8 and 64 (speculative verify and a small batch),
and 1024 and 4096 (prefill chunks).

The kernel is called through its launcher (`mhc_gates`),
the function the registered op calls,
so the bench times whichever kernel version the tree holds
and includes the per-call host dispatch production pays.
The empty kernel is launched the same way,
as the floor each row is read against,
at each `launches` count the rows use.

Each row is `RUNS` timed windows after one untimed warm-up window.
A window enqueues `launches` back-to-back calls and synchronizes once,
and its time is divided by `launches`.
Outputs are checked for non-finite values afterwards as a sanity check only,
since the kernel test owns correctness.

One line per row:

```text
MHCGATESBENCH,<kernel>,<shape>,median_us=..,mean_us=..,min_us=..,max_us=..,n=..,launches=..,nonfinite=..
```
"""

from std.math import max, min
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.mhc import MIX_WIDTH, mhc_gates
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime RUNS: Int = 10
comptime SINKHORN_ITERS: Int = 20
comptime HC_EPS: Float32 = 1e-6


def _report(
    kernel: String,
    shape: String,
    times_us: List[Float64],
    launches: Int,
    nonfinite: Int,
):
    var total = Float64(0)
    var low = times_us[0]
    var high = times_us[0]
    for t in times_us:
        total += t
        low = min(low, t)
        high = max(high, t)
    var sorted_us = times_us.copy()
    sort(sorted_us)
    var mid = len(sorted_us) // 2
    var median = sorted_us[mid]
    if len(sorted_us) % 2 == 0:
        median = (sorted_us[mid - 1] + median) / 2
    print(
        "MHCGATESBENCH,",
        kernel,
        ",",
        shape,
        ",median_us=",
        median,
        ",mean_us=",
        total / Float64(len(times_us)),
        ",min_us=",
        low,
        ",max_us=",
        high,
        ",n=",
        len(times_us),
        ",launches=",
        launches,
        ",nonfinite=",
        nonfinite,
        sep="",
    )


def _device_buffer(
    ctx: DeviceContext,
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
) raises -> DeviceBuffer[.float32]:
    """Returns a device buffer of `count` values drawn from `[low, high]`."""
    var host = ctx.enqueue_create_host_buffer[.float32](count)
    ctx.synchronize()
    for i in range(count):
        seed = seed * 1103515245 + 12345
        var unit = Float32(Int(seed >> 8) % 1000001) * 1e-6
        host[i] = low + (high - low) * unit
    var device = ctx.enqueue_create_buffer[.float32](count)
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


def _count_nonfinite(
    ctx: DeviceContext, buffer: DeviceBuffer[.float32], count: Int
) raises -> Int:
    var host = ctx.enqueue_create_host_buffer[.float32](count)
    ctx.enqueue_copy(host, buffer)
    ctx.synchronize()
    var bad = 0
    for i in range(count):
        if not isfinite(host[i]):
            bad += 1
    return bad


def _bench_gates(
    ctx: DeviceContext, shape: String, tokens: Int, launches: Int
) raises -> Int:
    var seed: UInt32 = 20261217
    var mix = _device_buffer(ctx, tokens * MIX_WIDTH, seed, -12.0, 12.0)
    var base = _device_buffer(ctx, MIX_WIDTH, seed, -8.0, 3.0)
    var scale = _device_buffer(ctx, 3, seed, 0.04, 0.09)
    var pre = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var post = ctx.enqueue_create_buffer[.float32](tokens * 4)
    var comb = ctx.enqueue_create_buffer[.float32](tokens * 16)
    ctx.synchronize()

    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            mhc_gates[sinkhorn_iters=SINKHORN_ITERS](
                mix.unsafe_ptr().as_unsafe_any_origin(),
                base.unsafe_ptr().as_unsafe_any_origin(),
                scale.unsafe_ptr().as_unsafe_any_origin(),
                pre.unsafe_ptr().as_unsafe_any_origin(),
                post.unsafe_ptr().as_unsafe_any_origin(),
                comb.unsafe_ptr().as_unsafe_any_origin(),
                tokens,
                HC_EPS,
                ctx,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(Float64(end - start) / (Float64(launches) * 1000.0))

    var nonfinite = _count_nonfinite(ctx, pre, tokens * 4)
    nonfinite += _count_nonfinite(ctx, post, tokens * 4)
    nonfinite += _count_nonfinite(ctx, comb, tokens * 16)
    _report("gates", shape, times_us, launches, nonfinite)
    return nonfinite


def empty_kernel(unused: ImmPointer[Float32, ImmUnsafeUntrackedOrigin]):
    """Returns at once on every thread: the cost of a launch and nothing else.
    """
    return


def _bench_launch_floor(ctx: DeviceContext, launches: Int) raises:
    var buffer = ctx.enqueue_create_buffer[.float32](32)
    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        # Compiled per call, as the launcher does,
        # so the floor carries the host-side function lookup of the gates rows.
        for _ in range(launches):
            var compiled = ctx.compile_function[empty_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                buffer,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(Float64(end - start) / (Float64(launches) * 1000.0))
    # The launches read `buffer` until the last sync.
    _ = buffer^
    _report("empty_kernel", "launch_floor", times_us, launches, 0)


def main() raises:
    with DeviceContext.qaic() as ctx:
        for launches in [20, 10, 4]:
            _bench_launch_floor(ctx, launches)
        var nonfinite = 0
        nonfinite += _bench_gates(ctx, "decode_T1", 1, 20)
        nonfinite += _bench_gates(ctx, "verify_T8", 8, 20)
        nonfinite += _bench_gates(ctx, "batch_T64", 64, 20)
        nonfinite += _bench_gates(ctx, "prefill_T1024", 1024, 10)
        nonfinite += _bench_gates(ctx, "prefill_T4096", 4096, 4)
        if nonfinite > 0:
            raise Error(
                "bench_mhc_gates: ", nonfinite, " non-finite output values"
            )
