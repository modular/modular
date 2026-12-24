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

# Paired A/B of the two block-sparse decode engines through the dispatcher.
#
# Per case (cache dtype, shard, batch, draft tokens, kv length) four arms run in
# one binary, rotated every round so drift cancels:
#   hvx   the HVX decode kernel at the cores per unit the dispatcher picks,
#   hmx   the HMX decode kernel at the cores per unit the dispatcher picks,
#   null  the HVX arm again, so the noise floor of the A/B is measured,
#   auto  the dispatcher's own choice of engine and cores per unit.
# Each (KV head, token) lists its newest block plus 15 random earlier ones in
# score order, -1 padded, as the M3 indexer does; a cache of at most 16 blocks
# lists every block.
#
# Every round prints its raw times (`ENGM ... hvx= hmx= null=`) for offline
# median, IQR and sign test.
#
# Target family: dragonfly (Hexagon v68 HVX + HMX).

from std.math import ceildiv
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    SPARSE_DECODE_AUTO,
    SPARSE_DECODE_HMX,
    SPARSE_DECODE_HVX,
    flash_attention_sparse_decode_dispatch,
    sparse_decode_cores_per_unit,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime PAGE_SIZE = 128
comptime TOPK = 16
comptime OUTER = 12
comptime WARMUP = 2
comptime ROUNDS = 16


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def bench_case[
    n_heads: Int, n_kv_heads: Int, int8: Bool
](ctx: DeviceContext, batch: Int, draft_tokens: Int, kv_len: Int) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = 128
    comptime KV_BYTES = 1 if int8 else 2
    comptime SB = D // mxint8_block[D]()
    var rows = batch * draft_tokens
    var nblocks = ceildiv(kv_len, PAGE_SIZE)
    var q_elems = rows * H * D
    var kv_elems = nblocks * batch * 2 * PAGE_SIZE * Hkv * D
    var scale_elems = 1
    comptime if int8:
        scale_elems = nblocks * batch * 2 * PAGE_SIZE * Hkv * SB
    var rng = Rng(s=UInt32(0xE16E5EED))
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems * KV_BYTES, fill=UInt8(0))
    var scale_host = List(length=scale_elems, fill=Float16(0))
    var qoff_host = List(length=batch + 1, fill=UInt32(0))
    var clen_host = List(length=batch, fill=UInt32(0))
    var lut_host = List(length=batch * nblocks, fill=UInt32(0))
    var sel_host = List(length=Hkv * rows * TOPK, fill=Int32(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    comptime if int8:
        for i in range(kv_elems):
            kv_host[i] = UInt8(rng.next_u32() & 0x7F)
        for i in range(scale_elems):
            scale_host[i] = Float16(0.01)
    else:
        var kv_f16 = kv_host.unsafe_ptr().unsafe_bitcast[Float16]()
        for i in range(kv_elems):
            kv_f16.unsafe_offset(i)[] = Float16(rng.next_unit() - 0.5)
        scale_host[0] = Float16(0)
    qoff_host[0] = UInt32(0)
    var ids = List(length=max(nblocks, TOPK), fill=Int32(0))
    for b in range(batch):
        qoff_host[b + 1] = UInt32((b + 1) * draft_tokens)
        clen_host[b] = UInt32(kv_len - draft_tokens)
        for p in range(nblocks):
            lut_host[b * nblocks + p] = UInt32(b * nblocks + p)
        for t in range(draft_tokens):
            var r = b * draft_tokens + t
            var own_block = (kv_len - draft_tokens + t) // PAGE_SIZE
            for h in range(Hkv):
                var list = (h * rows + r) * TOPK
                if nblocks <= TOPK:
                    for i in range(TOPK):
                        sel_host[list + i] = Int32(
                            i
                        ) if i <= own_block else Int32(-1)
                else:
                    var count = 0
                    ids[count] = Int32(own_block)
                    count += 1
                    while count < TOPK:
                        var blk = Int32(rng.next_u32() % UInt32(own_block))
                        var seen = False
                        for j in range(count):
                            if ids[j] == blk:
                                seen = True
                        if not seen:
                            ids[count] = blk
                            count += 1
                    for i in range(TOPK - 1, 0, -1):
                        var j = Int(rng.next_u32() % UInt32(i + 1))
                        var tmp = ids[i]
                        ids[i] = ids[j]
                        ids[j] = tmp
                    for i in range(TOPK):
                        sel_host[list + i] = ids[i]

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.uint8](kv_elems * KV_BYTES)
    var scale_dev = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * nblocks)
    var sel_dev = ctx.enqueue_create_buffer[.int32](Hkv * rows * TOPK)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(scale_dev, scale_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.synchronize()

    var live = min(TOPK, nblocks)
    var g_hvx = sparse_decode_cores_per_unit(
        rows, Hkv, live, DRAGONFLY_NUM_CORES, False
    )
    var g_hmx = sparse_decode_cores_per_unit(
        rows, Hkv, live, DRAGONFLY_NUM_CORES, True
    )
    var times = List[Float64]()
    for _ in range(4):
        times.append(Float64(0))
    for rep in range(WARMUP + ROUNDS):
        for slot in range(4):
            # Arm 0 hvx, 1 hmx, 2 null (hvx), 3 auto (the dispatcher's own
            # choice of engine); the order rotates.
            var arm = (slot + rep) % 4
            var t0 = perf_counter_ns()
            for _ in range(OUTER):
                comptime for e in range(3):
                    comptime engine = SPARSE_DECODE_HMX if e == 1 else (
                        SPARSE_DECODE_AUTO if e == 2 else SPARSE_DECODE_HVX
                    )
                    comptime forced = -1
                    if (
                        (e == 0 and (arm == 0 or arm == 2))
                        or (e == 1 and arm == 1)
                        or (e == 2 and arm == 3)
                    ):
                        flash_attention_sparse_decode_dispatch[
                            num_cores=DRAGONFLY_NUM_CORES,
                            n_heads=H,
                            n_kv_heads=Hkv,
                            head_dim=D,
                            page_size=PAGE_SIZE,
                            selected_block_count=TOPK,
                            kv_is_int8=int8,
                            engine=engine,
                            unit_cores=forced,
                        ](
                            ctx,
                            q_dev.unsafe_ptr().as_unsafe_any_origin(),
                            kv_dev.unsafe_ptr()
                            .unsafe_bitcast[Float16]()
                            .as_unsafe_any_origin(),
                            o_dev.unsafe_ptr().as_unsafe_any_origin(),
                            qoff_dev.unsafe_ptr().as_unsafe_any_origin(),
                            clen_dev.unsafe_ptr().as_unsafe_any_origin(),
                            lut_dev.unsafe_ptr().as_unsafe_any_origin(),
                            sel_dev.unsafe_ptr().as_unsafe_any_origin(),
                            nblocks,
                            1,
                            UInt32(0),
                            batch,
                            rows,
                            Float16(0.0884),
                            scale_dev.unsafe_ptr().as_unsafe_any_origin(),
                        )
            ctx.synchronize()
            times[arm] = Float64(perf_counter_ns() - t0) / Float64(OUTER)
        if rep >= WARMUP:
            print(
                "ENGM",
                "mx8" if int8 else "fp16",
                "H=",
                H,
                "Hkv=",
                Hkv,
                "B=",
                batch,
                "T=",
                draft_tokens,
                "kv=",
                kv_len,
                "ghvx=",
                g_hvx,
                "ghmx=",
                g_hmx,
                "hvx=",
                Int(times[0]),
                "hmx=",
                Int(times[1]),
                "null=",
                Int(times[2]),
                "auto=",
                Int(times[3]),
            )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = scale_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^
    _ = sel_host^


def sweep[n_heads: Int, n_kv_heads: Int, int8: Bool](ctx: DeviceContext) raises:
    for b in [1, 2, 4, 8, 16]:
        for kv in [4096, 32768]:
            bench_case[n_heads, n_kv_heads, int8](ctx, b, 1, kv)
    for b in [1, 4]:
        for t in [3]:
            for kv in [4096, 32768]:
                bench_case[n_heads, n_kv_heads, int8](ctx, b, t, kv)


def main() raises:
    print(
        "== bench_fa_sparse_engines: HVX vs HMX sparse decode, topk", TOPK, "=="
    )
    with DeviceContext.qaic() as ctx:
        sweep[16, 1, False](ctx)
        sweep[16, 1, True](ctx)
        sweep[64, 4, False](ctx)
        sweep[64, 4, True](ctx)
