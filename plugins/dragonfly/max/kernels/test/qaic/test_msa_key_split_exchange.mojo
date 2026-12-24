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
#
# The cross-core exchange of the MSA prefill key split, isolated: decode's
# binary tree over every core, where at round `r` the core whose low `r` bits
# are set and bit `r` clear sends its whole partial to `core | bit`, one
# multicast syncpoint per tree edge, and every core takes a full-mask core
# barrier after every round. The payload is integers and the merge a
# word-wise add, so the root must end with the exact sum of every core's
# contribution.
#
# The payload sizes are the kernel's at q in {9, 16, 40, 64} and group 16
# (5, 8, 20 and 32 blocks of 32 rows of fp16 O and fp32 m, l), plus one
# block and an empty item. The items repeat in one launch, so every syncpoint
# is reused, and the launch runs twice.

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import HMX_ALIGNMENT
from qaic_max.qshim import (
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_wait_on_multicast,
)
from qaic_max.sync import (
    _syncht,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator
from std.math import iota as std_iota
from std.sys import exit
from max.gpu.host import DeviceContext

from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    FA_NUM_HVX,
    FA_THREAD_MASK_SB,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime BLOCK_WORDS: Int = 32 * (2 * 128 + 8) // 4
comptime MAX_BLOCKS: Int = 32
comptime N_SIZES: Int = 6
comptime REPEATS: Int = 3
comptime REC_WORDS: Int = 16
comptime MAGIC: UInt32 = 0x5EEDF00D
comptime VW: Int = 32


@inline(.always)
def _n_blocks(i: Int) -> Int:
    var sizes = SIMD[DType.int32, 8](5, 8, 20, 32, 1, 0, 0, 0)
    return Int(sizes[i])


@inline(.always)
def _pattern(word0: Int) -> SIMD[DType.uint32, VW]:
    return (
        (std_iota[DType.uint32, VW]() + UInt32(word0)) & UInt32(4095)
    ) + UInt32(1)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _fill_own(
    own: MutPointer[UInt32, _],
    words: Int,
    core: Int,
    tid: Int,
):
    for v in range(tid, words // VW, FA_NUM_HVX):
        own.unsafe_store[width=VW, alignment=HVX_VECTOR_SIZE](
            v * VW, _pattern(v * VW) * UInt32(core + 1)
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _add_words(
    dst: MutPointer[UInt32, _],
    src: ImmPointer[UInt32, _],
    words: Int,
    tid: Int,
):
    for v in range(tid, words // VW, FA_NUM_HVX):
        dst.unsafe_store[width=VW, alignment=HVX_VECTOR_SIZE](
            v * VW,
            dst.unsafe_load[width=VW, alignment=HVX_VECTOR_SIZE](v * VW)
            + src.unsafe_load[width=VW, alignment=HVX_VECTOR_SIZE](v * VW),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _count_bad(own: ImmPointer[UInt32, _], words: Int, n_cores: Int) -> Int:
    var bad = SIMD[DType.uint32, VW](0)
    var mult = UInt32(n_cores * (n_cores + 1) // 2)
    for w in range(0, words, VW):
        var got = own.unsafe_load[width=VW, alignment=HVX_VECTOR_SIZE](w)
        bad += got.ne(_pattern(w) * mult).select(
            SIMD[DType.uint32, VW](1), SIMD[DType.uint32, VW](0)
        )
    return Int(bad.reduce_add())


@inline(.always)
def _bar(thread_id: UInt32):
    _syncht()
    sync_threads[Int(FA_THREAD_MASK_SB), long_pause=False](thread_id)


def exchange_probe_kernel(rec: MutPointer[UInt32, MutUnsafeUntrackedOrigin]):
    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var tid = Int(thread_id)
    var is_dma = thread_id == UInt32(hmx_thread_id())
    var is_hvx = thread_id < UInt32(FA_NUM_HVX)
    var n_cores = Int(npu_num_cores())
    var full = UInt32((1 << n_cores) - 1)
    var rounds = 0
    while (1 << rounds) < n_cores:
        rounds += 1
    var root = core_id == n_cores - 1

    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    var vtcm_origin = Int(vtcm.base)
    var own = vtcm.alloc[UInt32](MAX_BLOCKS * BLOCK_WORDS)
    var peer = vtcm.alloc[UInt32](MAX_BLOCKS * BLOCK_WORDS)
    var mc_offsets = vtcm.alloc[
        Pointer[UInt32, MutUnsafeAnyOrigin], alignment=8
    ](n_cores)
    var dstoff = vtcm.alloc[UInt32, alignment=8](1)
    if is_dma:
        for c in range(n_cores):
            mc_offsets.unsafe_offset(c)[] = Pointer[
                UInt32, MutUnsafeAnyOrigin
            ].unsafe_dangling()
        dstoff[] = UInt32(Int(peer) - vtcm_origin)

    var bad_by_size = SIMD[DType.uint32, 8](0)
    var status = UInt32(0)
    for it in range(REPEATS * N_SIZES):
        var words = _n_blocks(it % N_SIZES) * BLOCK_WORDS
        if is_hvx:
            _fill_own(own, words, core_id, tid)
        _bar(thread_id)
        for r in range(rounds):
            var bit = 1 << r
            var lowmask = bit - 1
            var in_tree = (core_id & lowmask) == lowmask
            var is_recv = in_tree and (core_id & bit) != 0
            var sp_edge = UInt32(
                n_cores - (n_cores >> r) + (core_id >> (r + 1))
            )
            if is_dma and words > 0:
                if in_tree and not is_recv:
                    var dest = core_id | bit
                    mc_offsets.unsafe_offset(dest)[] = dstoff
                    status |= qshim_multicast_xfer(
                        thread_id,
                        own.unsafe_bitcast[UInt8](),
                        mc_offsets,
                        UInt32(1) << UInt32(dest),
                        sp_edge,
                        UInt32(words * 4),
                    )
                elif is_recv:
                    status |= qshim_wait_on_multicast(sp_edge)
            _bar(thread_id)
            if is_hvx and is_recv:
                _add_words(own, peer, words, tid)
            _bar(thread_id)
            if is_dma:
                status |= qshim_sync_nsps(full)
            _bar(thread_id)
        if thread_id == 0 and root:
            bad_by_size[it % N_SIZES] += UInt32(_count_bad(own, words, n_cores))
        # The next item's fill overwrites what thread 0 is checking.
        _bar(thread_id)

    if thread_id == 0:
        rec.unsafe_offset(core_id * REC_WORDS + 0)[] = UInt32(core_id)
        rec.unsafe_offset(core_id * REC_WORDS + 4)[] = UInt32(n_cores)
        rec.unsafe_offset(core_id * REC_WORDS + 7)[] = MAGIC
        for i in range(N_SIZES):
            rec.unsafe_offset(core_id * REC_WORDS + 8 + i)[] = bad_by_size[i]
    if is_dma:
        rec.unsafe_offset(core_id * REC_WORDS + 5)[] = status


def main() raises:
    print("== test_msa_key_split_exchange: tree reduce over all cores ==")
    comptime N = DRAGONFLY_NUM_CORES
    var host = List(length=N * REC_WORDS, fill=UInt32(0))
    var ok = True
    with DeviceContext.qaic() as ctx:
        var dev = ctx.enqueue_create_buffer[.uint32](N * REC_WORDS)
        var compiled = ctx.compile_function[exchange_probe_kernel]()
        for launch in range(2):
            # Cleared before each launch, so the second cannot pass on the
            # first one's records.
            for i in range(N * REC_WORDS):
                host[i] = 0
            ctx.enqueue_copy(dev, host)
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=N, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
                ),
                compiled,
                dev,
            )
            ctx.enqueue_copy(host, dev)
            ctx.synchronize()
            for c in range(N):
                var b = c * REC_WORDS
                var core_ok = (
                    host[b + 7] == MAGIC
                    and Int(host[b + 0]) == c
                    and host[b + 5] == 0
                    and Int(host[b + 4]) == N
                )
                var line = String("  core ", c, " bad words by size:")
                for i in range(N_SIZES):
                    line += String(" ", host[b + 8 + i])
                    if host[b + 8 + i] != 0:
                        core_ok = False
                if not core_ok:
                    ok = False
                    print(
                        line,
                        " status=",
                        host[b + 5],
                        " ran=",
                        host[b + 7] == MAGIC,
                    )
            print("  launch", launch, "->", "PASS" if ok else "FAIL")
        _ = dev^
    print("==== summary:", "PASS" if ok else "FAIL", "====")
    if not ok:
        exit(1)
