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
"""DDR -> VTCM streaming bandwidth the way decode GEMVs stream weights.

Every HVX thread of every core streams its share of a 64 MB buffer into a
VTCM ring with no compute, keeping `depth` transfers of `tile` bytes in
flight, and the kernel reports the slowest worker's time; the aggregate
rate is the buffer's bytes over that time. Two layouts: each worker reads
one contiguous run, or tiles are dealt cores-first across workers (worker
`w` reads tiles `w`, `w + workers`, ...), as the decode GEMVs deal them.
Timed on the UTIMER because the PCYCLE rate differs between targets.

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/linalg:bench_dma_stream
"""

from std.utils import StaticTuple
from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.rms_norm import NUM_COMPUTE_THREADS
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps
from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator
from utimer import UTIMER_HZ, read_utimer

comptime BUF_BYTES: Int = 64 << 20
comptime MAX_DEPTH: Int = 4


def _stream[
    tile: Int, depth: Int, dealt: Bool
](
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    stats: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var core = Int(npu_core_idx())
    var th = Int(npu_thread_idx())
    global_barrier[DRAGONFLY_NUM_CORES]()
    if th < NUM_COMPUTE_THREADS:
        var vtcm = VTCMAllocator()
        var ring = vtcm.alloc(NUM_COMPUTE_THREADS * depth * tile)
        var mine = ring.unsafe_offset(th * depth * tile)
        comptime workers = DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
        comptime tiles = BUF_BYTES // tile
        comptime per = tiles // workers
        var w = core + DRAGONFLY_NUM_CORES * th
        var handles = StaticTuple[UInt32, MAX_DEPTH]()

        @__allow_legacy_any_origin_fields
        def addr(i: Int) {imm w, imm src} -> Pointer[UInt8, MutUnsafeAnyOrigin]:
            comptime if dealt:
                return src.unsafe_offset((w + i * workers) * tile)
            else:
                return src.unsafe_offset((w * per + i) * tile)

        var t0 = read_utimer()
        for i in range(min(depth, per)):
            handles[i] = DMAOps.submit_linear(
                UInt32(th),
                addr(i),
                UInt32(tile),
                mine.unsafe_offset(i * tile),
                True,
                0,
            )
        for i in range(per):
            _ = DMAOps.wait(handles[i % depth])
            if i + depth < per:
                handles[i % depth] = DMAOps.submit_linear(
                    UInt32(th),
                    addr(i + depth),
                    UInt32(tile),
                    mine.unsafe_offset((i % depth) * tile),
                    True,
                    0,
                )
        var t1 = read_utimer()
        stats.unsafe_offset(w)[] = t1 - t0
    global_barrier[DRAGONFLY_NUM_CORES]()


def _run[
    tile: Int, depth: Int, dealt: Bool
](
    ctx: DeviceContext,
    src: DeviceBuffer[DType.uint8],
    stats: DeviceBuffer[DType.uint64],
    stats_h: MutPointer[UInt64, _],
) raises:
    var compiled = ctx.compile_function[_stream[tile, depth, dealt]]()
    var best: UInt64 = 0xFFFFFFFFFFFFFFFF
    for _ in range(3):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            compiled,
            src.unsafe_ptr().as_unsafe_any_origin(),
            stats.unsafe_ptr().as_unsafe_any_origin(),
        )
        ctx.synchronize()
        ctx.enqueue_copy(stats_h, stats)
        ctx.synchronize()
        var worst: UInt64 = 0
        for w in range(DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS):
            worst = max(worst, stats_h.unsafe_offset(w)[])
        best = min(best, worst)
    comptime per = (BUF_BYTES // tile) // (
        DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
    )
    var bytes = per * tile * DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
    print(
        tile,
        depth,
        "dealt" if dealt else "contiguous",
        per,
        Float64(bytes) / (Float64(Int(best)) / Float64(UTIMER_HZ)) / 1.0e9,
    )


def main() raises:
    var stats_h = List(
        length=DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS, fill=UInt64(0)
    )
    with DeviceContext.qaic() as ctx:
        var src = ctx.enqueue_create_buffer[.uint8](BUF_BYTES)
        var stats = ctx.enqueue_create_buffer[.uint64](
            DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
        )
        ctx.synchronize()
        print("tile depth layout tiles_per_worker GB/s")
        comptime for t in range(3):
            comptime tile = 9600 if t == 0 else (44800 if t == 1 else 70400)
            comptime for d in range(1, MAX_DEPTH + 1):
                _run[tile, d, True](ctx, src, stats, stats_h.unsafe_ptr())
            _run[tile, 2, False](ctx, src, stats, stats_h.unsafe_ptr())
        _ = src^
        _ = stats^
