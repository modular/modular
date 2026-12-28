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

# Paired A/B of MiniMax M3 block-sparse decode on both AI100 decode engines.
#
# Per case (engine, shape, batch, draft tokens, kv length) three arms run in one
# binary, rotated every round so drift cancels:
#   dense   the dense decode kernel over the whole cache,
#   sparse  the same kernel with `selected_block_count = K` lists. If the cache
#           has at most K blocks every block is listed, ascending, so the arm
#           walks the dense tiles and isolates the cost of the sparse machinery;
#           otherwise each (KV head, token) lists its newest block plus K - 1
#           random earlier ones in score (shuffled) order with the -1 padding at
#           the tail, the M3 indexer's output,
#   null    the dense kernel again, so the noise floor of the A/B is measured.
# Draft tokens are units of their own inside one launch (as in msa_1q): the
# request has T query rows, each with its own list and position `cache_length +
# t`, all reading the request's pages.
#
# `-D UNIT_CORES=g` builds the distribution with g cores per (token, KV head)
# unit (0 = the default distribution); one binary per g.
#
# Every round prints its three raw times (`M1S ... dense= sparse= null=`) for
# offline median, IQR and sign test.
#
# Target family: dragonfly (Hexagon v68 HVX + HMX).

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.sys import get_defined_int
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged_quantised import (
    DEQ_TABLE_HWORDS,
    fa_decode_hvx_ragged_paged_fp8,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime HVX_FP16 = 0
comptime HVX_MX8 = 1
comptime HMX_FP16 = 2
comptime HMX_MX8 = 3

comptime UNIT_CORES = get_defined_int["UNIT_CORES", 0]()
# Which cases run: 0 the grid the unit-size rule was fitted on, 1 a held-out grid
# of other batch sizes, draft counts and depths, 2 short caches (2 to 12 live
# blocks) at unit counts neither of those has.
comptime GRID = get_defined_int["GRID", 0]()
# All 16 cores on one HMX unit is the default instantiation; naming it twice
# would instantiate identical device code under two parameter values.
comptime HMX_UNIT_CORES = 0 if UNIT_CORES == 16 else UNIT_CORES
comptime PAGE_SIZE = 128
comptime TOPK = 16
# Most query rows in one launch (batch times draft tokens).
comptime MAX_REQUESTS = 64
comptime OUTER = 6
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


def engine_name(kind: Int) -> String:
    if kind == HVX_FP16:
        return String("hvx_fp16")
    elif kind == HVX_MX8:
        return String("hvx_mx8")
    elif kind == HMX_FP16:
        return String("hmx_fp16")
    return String("hmx_mx8")


def attention_kernel[
    kind: Int,
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    selected_block_count: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    paged_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    total_rows: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    comptime mx_block = mxint8_block[head_dim]()
    comptime if kind == HVX_FP16:
        fa_decode_hvx_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            max_batch=MAX_REQUESTS,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            selected_block_count=selected_block_count,
            hvx_unit_cores=UNIT_CORES,
        ](
            q,
            kv_blocks,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch_size,
            scale,
            selected_blocks=selected_blocks,
            total_rows=total_rows,
        )
    elif kind == HVX_MX8:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            max_batch=MAX_REQUESTS,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_mxint8=True,
            mx_block=mx_block,
            selected_block_count=selected_block_count,
            hvx_unit_cores=UNIT_CORES,
        ](
            q,
            kv_blocks.unsafe_bitcast[UInt8](),
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch_size,
            scale,
            deq_table,
            mx_scale=paged_scale,
            selected_blocks=selected_blocks,
            total_rows=total_rows,
        )
    elif kind == HMX_FP16:
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            max_batch=MAX_REQUESTS,
            fa_decode_hmx_kv_split=True,
            selected_block_count=selected_block_count,
            hmx_dec_unit_cores=HMX_UNIT_CORES,
        ](
            q,
            kv_blocks,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch_size,
            scale,
            selected_blocks=selected_blocks,
        )
    else:
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            max_batch=MAX_REQUESTS,
            fa_decode_hmx_kv_split=True,
            kv_is_int8=True,
            mx_block=mx_block,
            selected_block_count=selected_block_count,
            hmx_dec_unit_cores=HMX_UNIT_CORES,
        ](
            q,
            kv_blocks,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch_size,
            scale,
            kv_scales=paged_scale,
            selected_blocks=selected_blocks,
        )


def bench_case[
    kind: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    selected_block_count: Int,
](ctx: DeviceContext, batch: Int, draft_tokens: Int, kv_len: Int) raises:
    """`kv_len` is the context length after this step; with `draft_tokens` T
    token t of a request attends to `kv_len - T + t + 1` keys."""
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime K = selected_block_count
    comptime INT8 = kind == HVX_MX8 or kind == HMX_MX8
    comptime KV_BYTES = 1 if INT8 else 2
    comptime SB = D // mxint8_block[D]()
    var rows = batch * draft_tokens
    var nblocks = ceildiv(kv_len, PAGE_SIZE)
    var q_elems = rows * H * D
    var kv_elems = nblocks * batch * 2 * PAGE_SIZE * Hkv * D
    var scale_elems = 1
    comptime if INT8:
        scale_elems = nblocks * batch * 2 * PAGE_SIZE * Hkv * SB
    var rng = Rng(s=UInt32(0xAB5EED01))

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems * KV_BYTES, fill=UInt8(0))
    var scale_host = List(length=scale_elems, fill=Float16(0))
    var qoff_host = List(length=batch + 1, fill=UInt32(0))
    var clen_host = List(length=batch, fill=UInt32(0))
    var lut_host = List(length=batch * nblocks, fill=UInt32(0))
    var sel_host = List(length=Hkv * rows * K, fill=Int32(0))
    var deq_host = List(length=DEQ_TABLE_HWORDS, fill=Float16(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    comptime if INT8:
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
    var ids = List(length=max(nblocks, K), fill=Int32(0))
    for b in range(batch):
        qoff_host[b + 1] = UInt32((b + 1) * draft_tokens)
        clen_host[b] = UInt32(kv_len - draft_tokens)
        for p in range(nblocks):
            lut_host[b * nblocks + p] = UInt32(b * nblocks + p)
        for t in range(draft_tokens):
            var r = b * draft_tokens + t
            var own_block = (kv_len - draft_tokens + t) // PAGE_SIZE
            for h in range(Hkv):
                var list = (h * rows + r) * K
                if nblocks <= K:
                    for i in range(K):
                        sel_host[list + i] = Int32(
                            i
                        ) if i <= own_block else Int32(-1)
                else:
                    # The newest block plus K - 1 distinct random earlier
                    # ones, in score order.
                    var count = 0
                    ids[count] = Int32(own_block)
                    count += 1
                    while count < K:
                        var blk = Int32(rng.next_u32() % UInt32(own_block))
                        var seen = False
                        for j in range(count):
                            if ids[j] == blk:
                                seen = True
                        if not seen:
                            ids[count] = blk
                            count += 1
                    for i in range(K - 1, 0, -1):
                        var j = Int(rng.next_u32() % UInt32(i + 1))
                        var tmp = ids[i]
                        ids[i] = ids[j]
                        ids[j] = tmp
                    for i in range(K):
                        sel_host[list + i] = ids[i]

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.uint8](kv_elems * KV_BYTES)
    var scale_dev = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * nblocks)
    var sel_dev = ctx.enqueue_create_buffer[.int32](Hkv * rows * K)
    var deq_dev = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(scale_dev, scale_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.enqueue_copy(deq_dev, deq_host)
    ctx.synchronize()

    comptime hmx = kind == HMX_FP16 or kind == HMX_MX8
    comptime block = Int(
        fa_ragged_paged_thread_mask[n_kv_heads=Hkv]()
    ) if hmx else Int(FA_DECODE_THREAD_MASK)
    comptime dense_fn = attention_kernel[kind, num_cores, H, Hkv, D, 0]
    comptime sparse_fn = attention_kernel[kind, num_cores, H, Hkv, D, K]
    var dense = ctx.compile_function[dense_fn]()
    var sparse = ctx.compile_function[sparse_fn]()

    var times = List[Float64]()
    for _ in range(3):
        times.append(Float64(0))
    for rep in range(WARMUP + ROUNDS):
        for slot in range(3):
            # Arm 0 dense, 1 sparse, 2 null (dense); the order rotates.
            var arm = (slot + rep) % 3
            var t0 = perf_counter_ns()
            for _ in range(OUTER):
                if arm == 1:
                    ctx.enqueue_function(
                        sparse,
                        q_dev,
                        kv_dev,
                        o_dev,
                        qoff_dev,
                        clen_dev,
                        lut_dev,
                        nblocks,
                        batch,
                        deq_dev,
                        scale_dev,
                        sel_dev,
                        rows,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(block),
                    )
                else:
                    ctx.enqueue_function(
                        dense,
                        q_dev,
                        kv_dev,
                        o_dev,
                        qoff_dev,
                        clen_dev,
                        lut_dev,
                        nblocks,
                        batch,
                        deq_dev,
                        scale_dev,
                        sel_dev,
                        rows,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(block),
                    )
            ctx.synchronize()
            times[arm] = Float64(perf_counter_ns() - t0) / Float64(OUTER)
        if rep >= WARMUP:
            print(
                "M1S",
                engine_name(kind),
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
                "G=",
                UNIT_CORES,
                "all=",
                1 if nblocks <= K else 0,
                "dense=",
                Int(times[0]),
                "sparse=",
                Int(times[1]),
                "null=",
                Int(times[2]),
            )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = scale_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^
    _ = sel_host^
    _ = deq_host^


def sweep[kind: Int, n_heads: Int, n_kv_heads: Int](ctx: DeviceContext) raises:
    """The M3 sizes for one engine and shard (D=128, topk 16, page 128)."""
    comptime if GRID == 0:
        # Plain decode.
        for b in [1, 8]:
            for kv in [2048, 8192, 32768]:
                bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, b, 1, kv)
        bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, 1, 1, 131072)
        comptime if n_kv_heads == 1:
            bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, 8, 1, 131072)
        # Draft tokens: T rows per request, each a unit of its own.
        for b in [1, 8]:
            for t in [2, 3, 4, 5]:
                bench_case[kind, n_heads, n_kv_heads, 128, TOPK](
                    ctx, b, t, 2048
                )
                bench_case[kind, n_heads, n_kv_heads, 128, TOPK](
                    ctx, b, t, 32768
                )
    comptime if GRID == 1:
        # Held out: batch sizes, draft counts and depths the rule never saw.
        for b in [2, 4, 6, 12, 16]:
            for kv in [4096, 16384]:
                bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, b, 1, kv)
        for b in [2, 4, 6]:
            bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, b, 1, 65536)
        for b in [2, 6, 12]:
            for t in [2, 3, 4]:
                for kv in [4096, 16384]:
                    bench_case[kind, n_heads, n_kv_heads, 128, TOPK](
                        ctx, b, t, kv
                    )
    comptime if GRID == 2:
        # Fewer live blocks than the list holds, and odd unit counts.
        for b in [1, 3, 5, 7, 12]:
            for kv in [256, 512, 1024, 1536]:
                bench_case[kind, n_heads, n_kv_heads, 128, TOPK](ctx, b, 1, kv)
        for b in [3, 7]:
            for t in [2, 3]:
                for kv in [512, 1536]:
                    bench_case[kind, n_heads, n_kv_heads, 128, TOPK](
                        ctx, b, t, kv
                    )


def main() raises:
    print("== bench_fa_sparse_ab: M3 block-sparse decode, topk", TOPK, "==")
    with DeviceContext.qaic() as ctx:
        sweep[HVX_FP16, 16, 1](ctx)
        sweep[HVX_MX8, 16, 1](ctx)
        sweep[HMX_FP16, 16, 1](ctx)
        sweep[HMX_MX8, 16, 1](ctx)
        sweep[HVX_FP16, 64, 4](ctx)
        sweep[HVX_MX8, 64, 4](ctx)
        sweep[HMX_FP16, 64, 4](ctx)
        sweep[HMX_MX8, 64, 4](ctx)
