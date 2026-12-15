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

# Wall-clock per-launch time of MLA speculative verify on the split-barrier
# HMX decode kernel (`fa_decode_hmx_kv_split`, instantiated at `draft_len` = the
# draft size, as `mla_decode_ragged_paged_dispatch` launches it), which packs a
# sequence's (draft token, head) rows into the M tiles, against
# the per-token baseline: the q_len 1 decode instantiation with every draft
# token as its own work item (its own sequence over the same pages, cache
# length `cache + s`), in ONE launch, so the baseline streams the cache once
# per token. Both run the partition the dispatcher picks for verify (2-D
# above 32 heads); the two are timed
# interleaved in one session, `perf_counter_ns` over OUTER back-to-back
# launches after WARMUP, median of REPS windows. Also reports the requested
# KV bytes per launch of each, the verify selector's pick, and the max
# difference between the two outputs.

from max.gpu.host import DeviceBuffer, Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    MLA_DECODE_HMX_1D,
    MLA_DECODE_MAX_SEQ_LEN,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    mla_decode_select_kernel,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime OUTER = 10
comptime WARMUP = 3
comptime REPS = 5
comptime PAGE: Int = 128
comptime QK_HEAD_DIM: Int = 192
# The kernel's verify pass capacity in M tiles (`_HMX_DEC_VERIFY_TILES`).
comptime VERIFY_TILES: Int = 8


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


def mla_hmx_kernel[
    H: Int, D: Int, OUT: Int, int8: Bool, head_groups: Int, max_q: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    flash_attention_ragged_paged[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=H,
        head_dim=D,
        n_kv_heads=1,
        page_size=PAGE,
        kv_is_int8=int8,
        mx_block=mxint8_block[D]() if int8 else 0,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=OUT,
        hmx_dec_head_groups=head_groups,
        draft_len=max_q,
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
        kv_scales,
    )


def _median(v: List[Int]) -> Int:
    var s = v.copy()
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[j] < s[i]:
                var t = s[i]
                s[i] = s[j]
                s[j] = t
    return s[len(s) // 2]


def _kv_rows[
    H: Int, head_groups: Int, draft: Int
](q_len: Int, cache: Int, packed: Bool) -> Int:
    """Cache rows the launch requests, summed over head groups: the packed
    kernel reads keys through each pass's last token once per pass, the
    baseline reads keys through each token once per token."""
    comptime hg = 1 if (head_groups == 1 or H <= 32) else H // 32
    comptime xrows = H if hg == 1 else 32
    comptime want = ceildiv(xrows * draft, 32)
    comptime vrows = (want if want < VERIFY_TILES else VERIFY_TILES) * 32
    var rows = 0
    if packed:
        var total = q_len * xrows
        for p in range(ceildiv(total, vrows)):
            var lo = p * vrows
            var n = min(vrows, total - lo)
            rows += hg * (cache + (lo + n - 1) // xrows + 1)
    else:
        for s in range(q_len):
            rows += hg * (cache + s + 1)
    return rows


def run_version[
    H: Int, D: Int, OUT: Int, int8: Bool, head_groups: Int, draft: Int
](ctx: DeviceContext, label: StaticString) raises:
    comptime k_pack = mla_hmx_kernel[H, D, OUT, int8, head_groups, draft]
    comptime k_base = mla_hmx_kernel[H, D, OUT, int8, head_groups, 1]
    var c_pack = ctx.compile_function[k_pack]()
    var c_base = ctx.compile_function[k_base]()
    comptime MASK = Int(fa_ragged_paged_thread_mask[n_kv_heads=1]())
    comptime SB = D // mxint8_block[D]()
    comptime row_bytes = (D + 2 * SB) if int8 else D * 2
    var scale_h = Float16(Float32(1) / std_sqrt(Float32(QK_HEAD_DIM)))

    var caches: List[Int] = [4096, 32768]
    var qls: List[Int] = [draft]
    for ci in range(len(caches)):
        var cache = caches[ci]
        var pages = ceildiv(cache + MLA_DECODE_MAX_SEQ_LEN, PAGE)
        var kv_elems = pages * PAGE * D
        var sc_elems = pages * PAGE * SB
        var rng = Rng(s=UInt32(0x5EED0000 + H * 64 + cache))
        var kv_host = List(length=kv_elems, fill=Float16(0))
        for i in range(kv_elems):
            kv_host[i] = Float16(rng.next_unit() - 0.5)
        var kv_i8 = List(length=kv_elems if int8 else 2, fill=UInt8(0))
        var sc_host = List(length=sc_elems if int8 else 1, fill=Float16(0))
        comptime if int8:
            for i in range(kv_elems):
                kv_i8[i] = UInt8(rng.next_u32() & 0xFF)
            for i in range(sc_elems):
                sc_host[i] = Float16(rng.next_unit() / Float32(127))
        var kv_dev = ctx.enqueue_create_buffer[.float16](
            kv_elems // 2 if int8 else kv_elems
        )
        var sc_dev = ctx.enqueue_create_buffer[.float16](
            sc_elems if int8 else 1
        )
        comptime if int8:
            ctx.enqueue_copy(
                kv_dev, kv_i8.unsafe_ptr().unsafe_bitcast[Float16]()
            )
            ctx.enqueue_copy(sc_dev, sc_host)
        else:
            ctx.enqueue_copy(kv_dev, kv_host)
        comptime QMAX = MLA_DECODE_MAX_SEQ_LEN
        var q_n = QMAX * H * D
        var o_n = QMAX * H * OUT
        var q_host = List(length=q_n, fill=Float16(0))
        for i in range(q_n):
            q_host[i] = Float16(rng.next_unit() - 0.5)
        var q_dev = ctx.enqueue_create_buffer[.float16](q_n)
        ctx.enqueue_copy(q_dev, q_host)
        var o_pack = ctx.enqueue_create_buffer[.float16](o_n)
        var o_base = ctx.enqueue_create_buffer[.float16](o_n)
        var oh_pack = List(length=o_n, fill=Float16(0))
        var oh_base = List(length=o_n, fill=Float16(0))
        # Packed: one sequence of `q_len` tokens. Baseline: `q_len`
        # sequences of one token over the same pages.
        var qo_p = List(length=2, fill=UInt32(0))
        var cl_p = List(length=1, fill=UInt32(0))
        var qo_b = List(length=QMAX + 1, fill=UInt32(0))
        var cl_b = List(length=QMAX, fill=UInt32(0))
        var lut = List(length=QMAX * pages, fill=UInt32(0))
        for s in range(QMAX):
            for p in range(pages):
                lut[s * pages + p] = UInt32(p)
        var qo_p_d = ctx.enqueue_create_buffer[.uint32](2)
        var cl_p_d = ctx.enqueue_create_buffer[.uint32](1)
        var qo_b_d = ctx.enqueue_create_buffer[.uint32](QMAX + 1)
        var cl_b_d = ctx.enqueue_create_buffer[.uint32](QMAX)
        var lut_d = ctx.enqueue_create_buffer[.uint32](QMAX * pages)
        ctx.enqueue_copy(lut_d, lut)
        ctx.synchronize()

        for qi in range(len(qls)):
            var ql = qls[qi]
            qo_p[0] = 0
            qo_p[1] = UInt32(ql)
            cl_p[0] = UInt32(cache)
            qo_b[0] = 0
            for s in range(ql):
                qo_b[s + 1] = UInt32(s + 1)
                cl_b[s] = UInt32(cache + s)
            ctx.enqueue_copy(qo_p_d, qo_p)
            ctx.enqueue_copy(cl_p_d, cl_p)
            ctx.enqueue_copy(qo_b_d, qo_b)
            ctx.enqueue_copy(cl_b_d, cl_b)
            ctx.synchronize()

            def pack() raises {imm}:
                ctx.enqueue_function(
                    c_pack,
                    q_dev,
                    kv_dev,
                    o_pack,
                    qo_p_d,
                    cl_p_d,
                    lut_d,
                    pages,
                    1,
                    scale_h,
                    sc_dev,
                    grid_dim=Dim(DRAGONFLY_NUM_CORES),
                    block_dim=Dim(MASK),
                )

            def base() raises {imm}:
                ctx.enqueue_function(
                    c_base,
                    q_dev,
                    kv_dev,
                    o_base,
                    qo_b_d,
                    cl_b_d,
                    lut_d,
                    pages,
                    ql,
                    scale_h,
                    sc_dev,
                    grid_dim=Dim(DRAGONFLY_NUM_CORES),
                    block_dim=Dim(MASK),
                )

            var w_pack = List[Int]()
            var w_base = List[Int]()
            for _ in range(REPS):
                for _ in range(WARMUP):
                    pack()
                ctx.synchronize()
                var t0 = perf_counter_ns()
                for _ in range(OUTER):
                    pack()
                ctx.synchronize()
                w_pack.append(Int(perf_counter_ns() - t0) // OUTER)
                for _ in range(WARMUP):
                    base()
                ctx.synchronize()
                var t1 = perf_counter_ns()
                for _ in range(OUTER):
                    base()
                ctx.synchronize()
                w_base.append(Int(perf_counter_ns() - t1) // OUTER)
            ctx.enqueue_copy(oh_pack, o_pack)
            ctx.enqueue_copy(oh_base, o_base)
            ctx.synchronize()
            var diff = Float32(0)
            for i in range(ql * H * OUT):
                var d = abs(
                    oh_pack[i].cast[.float32]() - oh_base[i].cast[.float32]()
                )
                if d != d:
                    d = Float32(1.0e30)
                diff = max(diff, d)
            var mp = _median(w_pack)
            var mb = _median(w_base)
            var bp = (
                _kv_rows[H, head_groups, draft](ql, cache, True) * row_bytes
            )
            var bb = (
                _kv_rows[H, head_groups, draft](ql, cache, False) * row_bytes
            )
            var sel = mla_decode_select_kernel[H, int8](1, pages * PAGE, ql)
            print(
                "  H=",
                H,
                " ",
                label,
                " int8" if int8 else " fp16",
                " cache=",
                cache,
                " q=",
                ql,
                " | packed us=",
                Float64(mp) / 1000.0,
                " per-token us=",
                Float64(mb) / 1000.0,
                " speedup=",
                Float64(mb) / Float64(mp),
                " | kv MB packed=",
                Float64(bp) / 1.0e6,
                " per-token=",
                Float64(bb) / 1.0e6,
                " | selector=",
                "1d" if sel == MLA_DECODE_HMX_1D else "2d",
                " | max|packed-per_token|=",
                diff,
            )
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = kv_host^
        _ = kv_i8^
        _ = sc_host^
        _ = q_host^
        _ = qo_p^
        _ = cl_p^
        _ = qo_b^
        _ = cl_b^
        _ = lut^


def main() raises:
    print("== bench_fa_mla_verify: packed verify vs per-token, 576 -> 512 ==")
    with DeviceContext.qaic() as ctx:
        comptime for i8 in range(2):
            comptime int8 = i8 == 1
            comptime for di in range(3):
                comptime draft = 2 << di
                run_version[16, 576, 512, int8, 0, draft](ctx, "one-block")
                run_version[32, 576, 512, int8, 0, draft](ctx, "one-block")
                run_version[64, 576, 512, int8, 0, draft](ctx, "2d")
                run_version[128, 576, 512, int8, 0, draft](ctx, "2d")
