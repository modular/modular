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

# Correctness test for decompressed MLA prefill on the ragged paged FA kernel
# (`flash_attention_ragged_paged[k_rope_dim=...]`). Everything is paged: K nope
# and V live in a rank-6 paged cache `[blocks, 2, 1, PAGE, H, D - R]`, and the
# per-head K is concat(K nope, K rope) where K rope is the trailing `R`
# columns of the paged latent cache `[blocks, 1, 1, PAGE, 1, 576]`, shared by
# every head. Both caches use one lookup table with scattered block ids. The
# latent columns outside the rope slice hold a large constant, so reading the
# wrong columns fails loudly. The fp32 reference is causal over the context.
# The int8 variant stores both caches as MXINT8 (block `mxint8_block[head_dim]`,
# per-(row, block) absmax scale) and the reference attends the dequantised
# values.

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime PAGE: Int = 128
comptime CACHE_DIM: Int = 576


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_half(mut self) -> Float16:
        return Float16(
            Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0) - 0.5
        )


def quantize_rows(
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    codes: Pointer[UInt8, MutUnsafeAnyOrigin],
    scales: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
    width: Int,
    blk: Int,
):
    """MXINT8-quantises `rows` contiguous `width`-wide rows in place: codes
    and per-(row, block) scales out, `x` replaced by the dequantised values.
    """
    var sb = width // blk
    for r in range(rows):
        for b in range(sb):
            var base = r * width + b * blk
            var amax = Float32(0)
            for d in range(blk):
                amax = max(
                    amax, abs(x.unsafe_offset(base + d)[].cast[.float32]())
                )
            var sc = Float16(amax / Float32(127)) if amax > 0 else Float16(1)
            scales.unsafe_offset(r * sb + b)[] = sc
            for d in range(blk):
                var qf = (
                    x.unsafe_offset(base + d)[].cast[.float32]()
                    / sc.cast[.float32]()
                )
                var qi = Int(qf + (Float32(0.5) if qf >= 0 else Float32(-0.5)))
                qi = min(127, max(-127, qi))
                codes.unsafe_offset(base + d)[] = UInt8(qi & 0xFF)
                x.unsafe_offset(base + d)[] = (
                    Float32(qi) * sc.cast[.float32]()
                ).cast[.float16]()


def mla_prefill_kernel[
    n_heads: Int, head_dim: Int, v_head_dim: Int, k_rope_dim: Int, int8: Bool
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    latent: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    latent_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention_ragged_paged[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_heads,
        page_size=PAGE,
        v_head_dim=v_head_dim,
        k_rope_dim=k_rope_dim,
        mla_cache_dim=CACHE_DIM,
        kv_is_int8=int8,
        mx_block=mxint8_block[head_dim]() if int8 else 0,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        1,
        UInt32(0),
        batch_size,
        scale,
        kv_scales=kv_scales,
        k_rope_cache=latent,
        k_rope_scales=latent_scales,
    )


def run_case[
    H: Int, D: Int, DV: Int, R: Int, int8: Bool
](
    ctx: DeviceContext,
    q_lens: List[Int],
    cache_lens: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    comptime DN = D - R
    var B = len(q_lens)
    var q_offs = List(length=B + 1, fill=UInt32(0))
    var c_lens = List(length=B, fill=UInt32(0))
    var max_pages = 1
    var total_blocks = 0
    for b in range(B):
        q_offs[b + 1] = q_offs[b] + UInt32(q_lens[b])
        c_lens[b] = UInt32(cache_lens[b])
        var pages = (cache_lens[b] + q_lens[b] + PAGE - 1) // PAGE
        max_pages = max(max_pages, pages)
        total_blocks += pages
    var total_q = Int(q_offs[B])

    # Scattered block ids (reverse allocation order) so a contiguous-page
    # assumption anywhere would read the wrong rows.
    var lut = List(length=B * max_pages, fill=UInt32(0))
    var next_block = 0
    for b in range(B):
        for p in range((cache_lens[b] + q_lens[b] + PAGE - 1) // PAGE):
            lut[b * max_pages + p] = UInt32(total_blocks - 1 - next_block)
            next_block += 1

    # kv_blocks `[blocks, 2, 1, PAGE, H, DN]`: K nope at dim-1 0, V at 1.
    comptime ROW = H * DN
    comptime BLK = 2 * PAGE * ROW
    var q_n = total_q * H * D
    var kv_n = total_blocks * BLK
    var c_n = total_blocks * PAGE * CACHE_DIM
    var o_n = total_q * H * DV
    var qh = List(length=q_n, fill=Float16(0))
    var kvh = List(length=kv_n, fill=Float16(0))
    var ch = List(length=c_n, fill=Float16(0))
    var oh = List(length=o_n, fill=Float16(0))
    var ref_o = List(length=o_n, fill=Float32(0))
    var rng = Rng(s=seed)
    for i in range(q_n):
        qh[i] = rng.next_half()
    for i in range(kv_n):
        kvh[i] = rng.next_half()
    for i in range(c_n):
        var col = i % CACHE_DIM
        ch[i] = rng.next_half() if col >= CACHE_DIM - R else Float16(50.0)
    comptime MXB = mxint8_block[D]()
    var kv_i8 = List(length=kv_n if int8 else 2, fill=UInt8(0))
    var c_i8 = List(length=c_n if int8 else 2, fill=UInt8(0))
    var kv_sc = List(length=kv_n // MXB if int8 else 1, fill=Float16(0))
    var c_sc = List(length=c_n // MXB if int8 else 1, fill=Float16(0))
    comptime if int8:
        quantize_rows(
            kvh.unsafe_ptr(),
            kv_i8.unsafe_ptr(),
            kv_sc.unsafe_ptr(),
            kv_n // DN,
            DN,
            MXB,
        )
        quantize_rows(
            ch.unsafe_ptr(),
            c_i8.unsafe_ptr(),
            c_sc.unsafe_ptr(),
            c_n // CACHE_DIM,
            CACHE_DIM,
            MXB,
        )

    # fp32 reference: causal over [0, cache_len + q_len) keys per sequence.
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(D))
    var max_kv = 0
    for b in range(B):
        max_kv = max(max_kv, cache_lens[b] + q_lens[b])
    var scores = List[Float32](length=max_kv, fill=0.0)
    for b in range(B):
        for h in range(H):
            for qr in range(q_lens[b]):
                var qrow = (Int(q_offs[b]) + qr) * H * D + h * D
                var last = cache_lens[b] + qr
                var mx = Float32(-1.0e30)
                for c in range(last + 1):
                    var blk = Int(lut[b * max_pages + c // PAGE])
                    var krow = blk * BLK + (c % PAGE) * ROW + h * DN
                    var s = Float32(0.0)
                    for d in range(DN):
                        s += (
                            qh[qrow + d].cast[.float32]()
                            * kvh[krow + d].cast[.float32]()
                        )
                    var rrow = (
                        (blk * PAGE + c % PAGE) * CACHE_DIM + CACHE_DIM - R
                    )
                    for d in range(R):
                        s += (
                            qh[qrow + DN + d].cast[.float32]()
                            * ch[rrow + d].cast[.float32]()
                        )
                    s *= inv_sqrt_d
                    scores[c] = s
                    mx = max(mx, s)
                var den = Float32(0.0)
                for c in range(last + 1):
                    scores[c] = std_exp(scores[c] - mx)
                    den += scores[c]
                var orow = (Int(q_offs[b]) + qr) * H * DV + h * DV
                for d in range(DV):
                    var acc = Float32(0.0)
                    for c in range(last + 1):
                        var blk = Int(lut[b * max_pages + c // PAGE])
                        acc += (
                            scores[c]
                            * kvh[
                                blk * BLK
                                + PAGE * ROW
                                + (c % PAGE) * ROW
                                + h * DN
                                + d
                            ].cast[.float32]()
                        )
                    ref_o[orow + d] = acc / den

    var q_d = ctx.enqueue_create_buffer[.float16](q_n)
    # int8 caches ride fp16-typed buffers of half the element count.
    var kv_d = ctx.enqueue_create_buffer[.float16](kv_n // 2 if int8 else kv_n)
    var c_d = ctx.enqueue_create_buffer[.float16](c_n // 2 if int8 else c_n)
    var kvs_d = ctx.enqueue_create_buffer[.float16](kv_n // MXB if int8 else 1)
    var cs_d = ctx.enqueue_create_buffer[.float16](c_n // MXB if int8 else 1)
    var o_d = ctx.enqueue_create_buffer[.float16](o_n)
    var qo_d = ctx.enqueue_create_buffer[.uint32](B + 1)
    var cl_d = ctx.enqueue_create_buffer[.uint32](B)
    var lut_d = ctx.enqueue_create_buffer[.uint32](B * max_pages)
    ctx.enqueue_copy(q_d, qh)
    comptime if int8:
        ctx.enqueue_copy(kv_d, kv_i8.unsafe_ptr().unsafe_bitcast[Float16]())
        ctx.enqueue_copy(c_d, c_i8.unsafe_ptr().unsafe_bitcast[Float16]())
        ctx.enqueue_copy(kvs_d, kv_sc)
        ctx.enqueue_copy(cs_d, c_sc)
    else:
        ctx.enqueue_copy(kv_d, kvh)
        ctx.enqueue_copy(c_d, ch)
    ctx.enqueue_copy(o_d, oh)
    ctx.enqueue_copy(qo_d, q_offs)
    ctx.enqueue_copy(cl_d, c_lens)
    ctx.enqueue_copy(lut_d, lut)
    ctx.synchronize()

    comptime kernel = mla_prefill_kernel[H, D, DV, R, int8]
    comptime MASK = fa_ragged_paged_thread_mask[n_kv_heads=H]()
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES, core_thread_mask=UInt32(MASK)
        ),
        compiled,
        q_d,
        kv_d,
        c_d,
        kvs_d,
        cs_d,
        o_d,
        qo_d,
        cl_d,
        lut_d,
        max_pages,
        B,
    )
    ctx.enqueue_copy(oh, o_d)
    ctx.synchronize()

    # NaN-safe max abs error (NaN > x is false, so test g != g first).
    var err = Float32(0.0)
    for i in range(o_n):
        var g = oh[i].cast[.float32]()
        if g != g:
            err = Float32(1.0e30)
            break
        err = max(err, abs(g - ref_o[i]))
    # Same fp16 floor as test_fa_ragged_paged.
    var passed = err <= Float32(2.0e-3)
    print(
        "  ",
        label,
        " H=",
        H,
        " qk=",
        D,
        " v=",
        DV,
        " rope=",
        R,
        " int8" if int8 else " fp16",
        " B=",
        B,
        " total_q=",
        total_q,
        " blocks=",
        total_blocks,
        " max_err=",
        err,
        " ->",
        "PASS" if passed else "FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = qh^
    _ = kvh^
    _ = kv_i8^
    _ = c_i8^
    _ = kv_sc^
    _ = c_sc^
    _ = ch^
    _ = q_offs^
    _ = c_lens^
    _ = lut^
    return passed


def run_geometry[
    H: Int, D: Int, DV: Int, R: Int, int8: Bool = False
](ctx: DeviceContext, label: String) raises -> Bool:
    var ok = run_case[H, D, DV, R, int8](ctx, [128], [0], 11, label + " single")
    # Ragged batch with variable prior cache lengths (chunked prefill over a
    # partly filled cache, page-straddling lengths, a short chunk).
    ok = (
        run_case[H, D, DV, R, int8](
            ctx, [70, 193, 64, 5], [0, 300, 150, 17], 23, label + " ragged"
        )
        and ok
    )
    return ok


def main() raises:
    print("== test_fa_mla_prefill: decompressed MLA prefill ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok = run_geometry[16, 192, 128, 64](ctx, "deepseek") and ok
        ok = run_geometry[32, 192, 128, 64](ctx, "deepseek") and ok
        ok = run_geometry[64, 192, 128, 64](ctx, "deepseek/kimi") and ok
        ok = run_geometry[128, 192, 128, 64](ctx, "deepseek") and ok
        ok = run_geometry[64, 256, 256, 0](ctx, "glm") and ok
        ok = run_geometry[16, 192, 128, 64, True](ctx, "deepseek") and ok
        ok = run_geometry[32, 192, 128, 64, True](ctx, "deepseek") and ok
        ok = run_geometry[64, 192, 128, 64, True](ctx, "deepseek/kimi") and ok
        ok = run_geometry[128, 192, 128, 64, True](ctx, "deepseek") and ok
        ok = run_geometry[64, 256, 256, 0, True](ctx, "glm") and ok
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
