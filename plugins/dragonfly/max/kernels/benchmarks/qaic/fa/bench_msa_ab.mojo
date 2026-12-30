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
# Wall time of MSA block-sparse prefill (`msa_prefill_ragged_paged_dispatch`)
# at the MiniMax-M3 per-device shape (group 16, one kv head, D = 128, block =
# page = 128, topk = 16).
#
# Each token draws its diagonal block plus distinct blocks from a window
# behind it, which keeps the neighbor reuse a real selection has; a uniform
# draw would overstate the chunk union.
#
# Timing follows `bench_fa_paged_prod_wall`: a `perf_counter_ns` window around
# `OUTER` enqueues, divided by `OUTER`. Four variants share one binary: the
# pipelined kernel (`default`), the serialized schedule (`serialized`), and
# for short prefills the key split forced on (`split`: every core on a slice
# of the blocks, partials reduced across cores) or off (`nosplit`). Each runs
# over the fp16 cache and over the same cache quantized to MXINT8
# (`mxint8_<variant>`, absmax scales as the cache writer produces them), so
# the int8 arms differ from the fp16 ones only in the K/V fetch and convert.
# Emits `BSAMPLE ... ns=` lines; take the median offline.


from std.math import ceildiv, max, min, sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.msa_prefill import (
    MSA_KEY_SPLIT_TOKENS,
    msa_prefill_ragged_paged_dispatch,
)
from builtin_kernels.qaic.attention.msa_prefill import (
    msa_prefill_ragged_paged_mxint8_dispatch,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime G = 16
comptime D = 128
comptime BLK = 128
comptime TOPK = 16
comptime MXB = mxint8_block[D]()
comptime ARM_DEFAULT = 0
comptime ARM_SERIALIZED = 1
comptime ARM_SPLIT = 2
comptime ARM_NO_SPLIT = 3
comptime N_VARIANTS = 4
# Arm `a` is variant `a % N_VARIANTS` over the fp16 cache for `a <
# N_VARIANTS`, over the MXINT8 cache above it.
comptime N_ARMS = 2 * N_VARIANTS
comptime KS_FORCED = 1024
comptime WARMUP = 2
comptime OUTER = 5
comptime REPS = 8
comptime LOCAL_WINDOW_BLOCKS = 64


struct Rng(Copyable, Movable):
    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def below(mut self, n: Int) -> Int:
        return Int(self.next_u32()) % n


def _synthetic(q: Int, prefix: Int, sel: MutPointer[Int32, _]):
    var rng = Rng(UInt32(q * 31 + prefix + 1))
    for i in range(q):
        var diag = (prefix + i) // BLK
        var lo = max(0, diag - LOCAL_WINDOW_BLOCKS)
        var n = 0
        sel.unsafe_offset(i * TOPK)[] = Int32(diag)
        n = 1
        var tries = 0
        while n < min(TOPK, diag - lo + 1) and tries < 1000:
            tries += 1
            var c = Int32(lo + rng.below(diag - lo))
            var dup = False
            for k in range(n):
                if sel.unsafe_offset(i * TOPK + k)[] == c:
                    dup = True
            if not dup:
                sel.unsafe_offset(i * TOPK + n)[] = c
                n += 1
        for k in range(n, TOPK):
            sel.unsafe_offset(i * TOPK + k)[] = Int32(-1)


def _quantize_mxint8(
    kv: ImmPointer[Float16, _],
    codes: MutPointer[Int8, _],
    scales: MutPointer[Float16, _],
    n_blocks: Int,
):
    for blk in range(n_blocks):
        var e0 = blk * MXB
        var amax = Float32(0)
        for d in range(MXB):
            amax = max(amax, abs(kv.unsafe_offset(e0 + d)[].cast[.float32]()))
        var s = Float16(max(amax, Float32(1.0e-3)) / 127).cast[.float32]()
        scales.unsafe_offset(blk)[] = Float16(s)
        for d in range(MXB):
            var x = kv.unsafe_offset(e0 + d)[].cast[.float32]() / s
            var c = min(127, Int(abs(x) + 0.5))
            codes.unsafe_offset(e0 + d)[] = Int8(c if x >= 0 else -c)


def bench_shape(ctx: DeviceContext, q: Int, prefix: Int) raises:
    var pages = ceildiv(prefix + q, BLK)
    var q_elems = q * G * D
    var kv_elems = pages * 2 * BLK * D
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    var codes_host = List(length=kv_elems, fill=Int8(0))
    var sc_host = List(length=kv_elems // MXB, fill=Float16(0))
    var sel_host = List(length=q * TOPK, fill=Int32(0))
    var lut_host = List(
        length=pages,
        fill_with=lambda (p: Int) {imm} -> UInt32: UInt32(pages - 1 - p),
    )
    var qoff_host: List[UInt32] = [0, UInt32(q)]
    var clen_host: List[UInt32] = [UInt32(prefix)]
    var rng = Rng(7)
    for i in range(q_elems):
        q_host[i] = Float16(Float32(rng.below(2048)) / 1024.0 - 1.0)
    for i in range(kv_elems):
        kv_host[i] = Float16(Float32(rng.below(2048)) / 2048.0 - 0.5)
    _synthetic(q, prefix, sel_host.unsafe_ptr())
    _quantize_mxint8(
        kv_host.unsafe_ptr(),
        codes_host.unsafe_ptr(),
        sc_host.unsafe_ptr(),
        kv_elems // MXB,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var codes_dev = ctx.enqueue_create_buffer[.int8](kv_elems)
    var sc_dev = ctx.enqueue_create_buffer[.float16](kv_elems // MXB)
    var sel_dev = ctx.enqueue_create_buffer[.int32](q * TOPK)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](pages)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](2)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](1)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(codes_dev, codes_host)
    ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.synchronize()

    var q_p = q_dev.unsafe_ptr()
    var kv_p = kv_dev.unsafe_ptr()
    var codes_p = codes_dev.unsafe_ptr()
    var sc_p = sc_dev.unsafe_ptr()
    var o_p = o_dev.unsafe_ptr()
    var qoff_p = qoff_dev.unsafe_ptr()
    var clen_p = clen_dev.unsafe_ptr()
    var lut_p = lut_dev.unsafe_ptr()
    var sel_p = sel_dev.unsafe_ptr()

    def launch[arm: Int]() raises {imm}:
        comptime variant = arm % N_VARIANTS
        comptime ks = KS_FORCED if variant == ARM_SPLIT else (
            0 if variant == ARM_NO_SPLIT else MSA_KEY_SPLIT_TOKENS
        )
        comptime if arm < N_VARIANTS:
            msa_prefill_ragged_paged_dispatch[
                num_cores=DRAGONFLY_NUM_CORES,
                group=G,
                n_kv_heads=1,
                head_dim=D,
                page_size=BLK,
                topk=TOPK,
                pipelined=variant != ARM_SERIALIZED,
                key_split_tokens=ks,
            ](
                ctx,
                q_p,
                kv_p,
                o_p,
                qoff_p,
                clen_p,
                lut_p,
                sel_p,
                q,
                pages,
                1,
                UInt32(0),
                1,
                Float32(1) / sqrt(Float32(D)),
            )
        else:
            msa_prefill_ragged_paged_mxint8_dispatch[
                num_cores=DRAGONFLY_NUM_CORES,
                group=G,
                n_kv_heads=1,
                head_dim=D,
                page_size=BLK,
                topk=TOPK,
                pipelined=variant != ARM_SERIALIZED,
                key_split_tokens=ks,
            ](
                ctx,
                q_p,
                codes_p,
                sc_p,
                o_p,
                qoff_p,
                clen_p,
                lut_p,
                sel_p,
                q,
                pages,
                1,
                UInt32(0),
                1,
                Float32(1) / sqrt(Float32(D)),
                # The scales share the value pages.
                lut_p,
                pages,
            )

    def time_arm[arm: Int](rep: Int) raises {imm}:
        var t0 = perf_counter_ns()
        for _ in range(OUTER):
            launch[arm]()
        ctx.synchronize()
        var ns = Int(perf_counter_ns() - t0) // OUTER
        var name: StaticString
        comptime if arm == ARM_DEFAULT:
            name = "default"
        elif arm == ARM_SERIALIZED:
            name = "serialized"
        elif arm == ARM_SPLIT:
            name = "split"
        elif arm == ARM_NO_SPLIT:
            name = "nosplit"
        elif arm == N_VARIANTS + ARM_DEFAULT:
            name = "mxint8_default"
        elif arm == N_VARIANTS + ARM_SERIALIZED:
            name = "mxint8_serialized"
        elif arm == N_VARIANTS + ARM_SPLIT:
            name = "mxint8_split"
        else:
            name = "mxint8_nosplit"
        print(
            "BSAMPLE q=",
            q,
            " prefix=",
            prefix,
            " arm=",
            name,
            " rep=",
            rep,
            " ns=",
            ns,
        )

    for _ in range(WARMUP):
        comptime for a in range(N_ARMS):
            launch[a]()
    ctx.synchronize()
    for rep in range(REPS):
        for slot in range(N_ARMS):
            var arm = (rep + slot) % N_ARMS
            comptime for a in range(N_ARMS):
                if arm == a:
                    time_arm[a](rep)

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = q_dev^
    _ = o_dev^
    _ = kv_dev^
    _ = codes_dev^
    _ = sc_dev^
    _ = sel_dev^
    _ = lut_dev^
    _ = qoff_dev^
    _ = clen_dev^
    _ = q_host^
    _ = kv_host^
    _ = codes_host^
    _ = sc_host^
    _ = sel_host^
    _ = lut_host^
    _ = qoff_host^
    _ = clen_host^


def main() raises:
    with DeviceContext.qaic() as ctx:
        for prefix in [80000, 4096]:
            for q in [9, 16, 32, 48, 64]:
                bench_shape(ctx, q, prefix)
        bench_shape(ctx, 8192, 80000)
        bench_shape(ctx, 2048, 0)
        bench_shape(ctx, 8192, 0)
