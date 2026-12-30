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
"""Costs of the device primitives a decode kernel strings together.

A decode layer is a chain of short phases, so its time goes to fixed costs
more than to bytes: DMA submits and waits, small transfers' round trips,
thread syncs, the all-core barrier and scalar DDR accesses. Each is timed
on its own here, in the core's PCYCLE cycles (the counter the layer phase
profiler reads), as the best of several launches:

  barrier        one `global_barrier` over every core and thread
  hvx_sync       one `sync_hvx_threads` of a core's HVX threads
  submit         one unwaited linear DMA submit of a 5.5 KB row
  drain16        an ordered submit plus its wait after 16 queued rows
  roundtrip      a 5.5 KB transfer submitted and waited, back to back
  batch6_1wait   six rows, the last one ordered, one wait
  batch6_6wait   six rows, each waited
  roundtrip64k   a 64000 B transfer submitted and waited
  ddr_store      one scalar store to DDR, 128 B apart
  ddr_load       one dependent scalar load from DDR, a shuffled chain
  vec_load_row   a 5.5 KB row read from DDR with independent vector loads
  submit_par4    four rows submitted by each of four threads at once, the
                 slowest thread's time per submit

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/linalg:bench_device_primitives
"""

from std.utils import StaticTuple
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.rms_norm import NUM_COMPUTE_THREADS
from builtin_kernels.qaic.utils import (
    DRAGONFLY_NUM_CORES,
    global_barrier,
    read_cycle_counter,
)
from qaic_max.dma import DMAOps
from qaic_max.sync import sync_hvx_threads
from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

comptime ROW: Int = 5632
comptime BIG: Int = 64000
comptime N: Int = 16
comptime REPS: Int = 64
comptime CHAIN: Int = 256
comptime STRIDE_WORDS: Int = 16
comptime NSTAT: Int = 16
comptime NAMES: Int = 12


def _kern(
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    chain: Pointer[UInt64, MutUnsafeAnyOrigin],
    scratch: Pointer[UInt64, MutUnsafeAnyOrigin],
    stats: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var core = Int(npu_core_idx())
    var th = Int(npu_thread_idx())
    var vtcm = VTCMAllocator()
    var buf = vtcm.alloc(N * ROW + BIG)

    global_barrier[DRAGONFLY_NUM_CORES]()
    var t0 = read_cycle_counter()
    for _ in range(REPS):
        global_barrier[DRAGONFLY_NUM_CORES]()
    var t1 = read_cycle_counter()
    if core == 0 and th == 0:
        stats[] = (t1 - t0) // UInt64(REPS)

    if th < NUM_COMPUTE_THREADS:
        sync_hvx_threads(UInt32(th))
        var s0 = read_cycle_counter()
        for _ in range(REPS):
            sync_hvx_threads(UInt32(th))
        var s1 = read_cycle_counter()
        if core == 0 and th == 0:
            stats.unsafe_offset(1)[] = (s1 - s0) // UInt64(REPS)

    if core == 0 and th == 0:
        var a = read_cycle_counter()
        for i in range(N):
            _ = DMAOps.submit_linear(
                0,
                src.unsafe_offset(i * ROW),
                UInt32(ROW),
                buf.unsafe_offset(i * ROW),
                False,
                0,
            )
        var b = read_cycle_counter()
        var h = DMAOps.submit_linear(0, src, UInt32(ROW), buf, True, 1)
        _ = DMAOps.wait(h)
        var c = read_cycle_counter()
        stats.unsafe_offset(2)[] = (b - a) // UInt64(N)
        stats.unsafe_offset(3)[] = c - b

        a = read_cycle_counter()
        for i in range(N):
            h = DMAOps.submit_linear(
                0,
                src.unsafe_offset(i * ROW),
                UInt32(ROW),
                buf.unsafe_offset(i * ROW),
                True,
                0,
            )
            _ = DMAOps.wait(h)
        b = read_cycle_counter()
        stats.unsafe_offset(4)[] = (b - a) // UInt64(N)

        a = read_cycle_counter()
        for i in range(6):
            h = DMAOps.submit_linear(
                0,
                src.unsafe_offset(i * ROW),
                UInt32(ROW),
                buf.unsafe_offset(i * ROW),
                i == 5,
                UInt32(1 if i == 5 else 0),
            )
        _ = DMAOps.wait(h)
        b = read_cycle_counter()
        stats.unsafe_offset(5)[] = b - a

        var hs = StaticTuple[UInt32, 6]()
        a = read_cycle_counter()
        for i in range(6):
            hs[i] = DMAOps.submit_linear(
                0,
                src.unsafe_offset(i * ROW),
                UInt32(ROW),
                buf.unsafe_offset(i * ROW),
                True,
                0,
            )
        for i in range(6):
            _ = DMAOps.wait(hs[i])
        b = read_cycle_counter()
        stats.unsafe_offset(6)[] = b - a

        a = read_cycle_counter()
        h = DMAOps.submit_linear(
            0, src, UInt32(BIG), buf.unsafe_offset(N * ROW), True, 0
        )
        _ = DMAOps.wait(h)
        b = read_cycle_counter()
        stats.unsafe_offset(7)[] = b - a

        a = read_cycle_counter()
        for i in range(CHAIN):
            scratch.unsafe_offset(i * STRIDE_WORDS)[] = UInt64(i)
        b = read_cycle_counter()
        stats.unsafe_offset(8)[] = (b - a) // UInt64(CHAIN)

        var idx = 0
        a = read_cycle_counter()
        for _ in range(CHAIN):
            idx = Int(chain.unsafe_offset(idx * STRIDE_WORDS)[])
        b = read_cycle_counter()
        stats.unsafe_offset(9)[] = (b - a) // UInt64(CHAIN)
        stats.unsafe_offset(10)[] = UInt64(idx)

        var row = src.unsafe_bitcast[Float16]()
        var acc = SIMD[DType.float16, 64](0)
        a = read_cycle_counter()
        for v in range(ROW // 128):
            acc += row.unsafe_load[width=64](v * 64)
        b = read_cycle_counter()
        stats.unsafe_offset(11)[] = b - a
        stats.unsafe_offset(12)[] = UInt64(
            Int(acc.reduce_add().cast[DType.float32]()) & 1
        )
    global_barrier[DRAGONFLY_NUM_CORES]()

    if core == 0 and th < NUM_COMPUTE_THREADS:
        sync_hvx_threads(UInt32(th))
        var a = read_cycle_counter()
        var h: UInt32 = 0
        for i in range(4):
            h = DMAOps.submit_linear(
                UInt32(th),
                src.unsafe_offset((th * 4 + i) * ROW),
                UInt32(ROW),
                buf.unsafe_offset((th * 4 + i) * ROW),
                i == 3,
                UInt32(1 if i == 3 else 0),
            )
        var b = read_cycle_counter()
        _ = DMAOps.wait(h)
        if th == 0:
            stats.unsafe_offset(13)[] = (b - a) // 4
    global_barrier[DRAGONFLY_NUM_CORES]()


def main() raises:
    var names = [
        "barrier",
        "hvx_sync",
        "submit",
        "drain16",
        "roundtrip",
        "batch6_1wait",
        "batch6_6wait",
        "roundtrip64k",
        "ddr_store",
        "ddr_load",
        "chain_end",
        "vec_load_row",
        "checksum",
        "submit_par4",
    ]
    var src_host = List(
        length=N * ROW + BIG, fill_with=lambda (i: Int) -> UInt8: UInt8(i % 251)
    )
    var chain_host = List(length=CHAIN * STRIDE_WORDS, fill=UInt64(0))
    # A full cycle through the 256 slots in a scattered order (an odd stride
    # mod 256), so no line is reread before the chain wraps.
    for i in range(CHAIN):
        chain_host[i * STRIDE_WORDS] = UInt64((i + 97) % CHAIN)
    var stats_host = List(length=NSTAT, fill=UInt64(0))
    var best = List(length=NSTAT, fill=UInt64(0xFFFFFFFFFFFFFFFF))

    with DeviceContext.qaic() as ctx:
        var src_d = ctx.enqueue_create_buffer[.uint8](N * ROW + BIG)
        var chain_d = ctx.enqueue_create_buffer[.uint64](CHAIN * STRIDE_WORDS)
        var scratch_d = ctx.enqueue_create_buffer[.uint64](CHAIN * STRIDE_WORDS)
        var stats_d = ctx.enqueue_create_buffer[.uint64](NSTAT)
        ctx.enqueue_copy(src_d, src_host)
        ctx.enqueue_copy(chain_d, chain_host)
        ctx.synchronize()
        var compiled = ctx.compile_function[_kern]()
        for _ in range(5):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                src_d.unsafe_ptr().as_unsafe_any_origin(),
                chain_d.unsafe_ptr().as_unsafe_any_origin(),
                scratch_d.unsafe_ptr().as_unsafe_any_origin(),
                stats_d.unsafe_ptr().as_unsafe_any_origin(),
            )
            ctx.synchronize()
            ctx.enqueue_copy(stats_host, stats_d)
            ctx.synchronize()
            for i in range(NSTAT):
                if stats_host[i] < best[i]:
                    best[i] = stats_host[i]
        _ = src_d^
        _ = chain_d^
        _ = scratch_d^
        _ = stats_d^

    print("primitive cycles")
    for i in range(len(names)):
        print(names[i], best[i])
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = src_host^
    _ = chain_host^
