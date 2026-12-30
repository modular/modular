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

# Correctness test for MLA speculative verify on the absorbed decode path: the
# split-barrier HMX decode kernel (`fa_decode_hmx_kv_split`) with
# `draft_len` = the draft size, which packs a sequence's (draft token,
# head) rows into the M tiles so each key tile is loaded and croutonised once
# for all the draft tokens of a pass, causal per row within the draft.
# Checked against an fp32 reference for ragged query runs of 1 to 8 over deep,
# variable cache lengths, on the 2-D and 1-D partitions, fp16 and MXINT8. The
# shallow cases are the causality canary. A decode batch (every q_len 1)
# through the verify kernel must match the q_len 1 decode kernel bit for bit.

from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    MLA_DECODE_HVX,
    MLA_DECODE_MAX_SEQ_LEN,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    mla_decode_select_kernel,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime PAGE: Int = 128
# The absorbed softmax scale is 1/sqrt(qk_head_dim), 128 nope + 64 rope.
comptime QK_HEAD_DIM: Int = 192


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


def run_case[
    H: Int, D: Int, OUT: Int, int8: Bool
](
    ctx: DeviceContext,
    q_lens: List[Int],
    cache_lens: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs one batch through the verify kernel (2-D, and 1-D above one
    M-tile of heads) and, for an all-decode batch, the q_len 1 decode kernel.
    """
    comptime MXB = mxint8_block[D]()
    var B = len(q_lens)
    var q_offs = List(length=B + 1, fill=UInt32(0))
    var c_lens = List(length=B, fill=UInt32(0))
    var max_pages = 1
    var total_blocks = 0
    var max_q = 1
    var all_decode = True
    for b in range(B):
        q_offs[b + 1] = q_offs[b] + UInt32(q_lens[b])
        c_lens[b] = UInt32(cache_lens[b])
        var pages = (cache_lens[b] + q_lens[b] + PAGE - 1) // PAGE
        max_pages = max(max_pages, pages)
        total_blocks += pages
        max_q = max(max_q, q_lens[b])
        all_decode = all_decode and q_lens[b] == 1
    var total_q = Int(q_offs[B])
    # Verify launches never take the HVX decode kernel.
    if (
        max_q > 1
        and mla_decode_select_kernel[H, int8](B, max_pages * PAGE, max_q)
        == MLA_DECODE_HVX
    ):
        print("  ", label, " routed a verify launch to the HVX kernel -> FAIL")
        return False

    var lut = List(length=B * max_pages, fill=UInt32(0))
    var next_block = 0
    for b in range(B):
        for p in range((cache_lens[b] + q_lens[b] + PAGE - 1) // PAGE):
            lut[b * max_pages + p] = UInt32(total_blocks - 1 - next_block)
            next_block += 1

    var q_n = total_q * H * D
    var kv_n = total_blocks * PAGE * D
    var o_n = total_q * H * OUT
    var qh = List(length=q_n, fill=Float16(0))
    var kvh = List(length=kv_n, fill=Float16(0))
    var kv_i8 = List(length=kv_n, fill=UInt8(0))
    var kv_sc = List(length=kv_n // MXB, fill=Float16(0))
    var oh = List(length=o_n, fill=Float16(0))
    var oh2 = List(length=o_n, fill=Float16(0))
    var ref_o = List(length=o_n, fill=Float32(0))
    var rng = Rng(s=seed)
    for i in range(q_n):
        qh[i] = rng.next_half()
    for i in range(kv_n):
        kvh[i] = rng.next_half()
    comptime if int8:
        # Per-(row, block) absmax MXINT8; the reference attends the
        # dequantised row.
        for r in range(kv_n // D):
            for blk in range(D // MXB):
                var base = r * D + blk * MXB
                var amax = Float32(0)
                for d in range(MXB):
                    amax = max(amax, abs(kvh[base + d].cast[.float32]()))
                var sc = Float16(amax / Float32(127)) if amax > 0 else Float16(
                    1
                )
                kv_sc[r * (D // MXB) + blk] = sc
                for d in range(MXB):
                    var qf = (
                        kvh[base + d].cast[.float32]() / sc.cast[.float32]()
                    )
                    var qi = Int(
                        qf + (Float32(0.5) if qf >= 0 else Float32(-0.5))
                    )
                    qi = min(127, max(-127, qi))
                    kv_i8[base + d] = UInt8(qi & 0xFF)
                    kvh[base + d] = (Float32(qi) * sc.cast[.float32]()).cast[
                        .float16
                    ]()

    # fp32 reference: query `s` of sequence `b` attends keys
    # [0, cache_len + s], K and V the same latent row, `OUT` leading columns.
    var scale = Float32(1.0) / std_sqrt(Float32(QK_HEAD_DIM))
    var max_kv = 0
    for b in range(B):
        max_kv = max(max_kv, cache_lens[b] + q_lens[b])
    var scores = List[Float32](length=max_kv, fill=0.0)
    var ref_max = Float32(0)
    for b in range(B):
        for s in range(q_lens[b]):
            var row = Int(q_offs[b]) + s
            var last = cache_lens[b] + s
            for h in range(H):
                var qb = (row * H + h) * D
                var mx = Float32(-1.0e30)
                for c in range(last + 1):
                    var blk = Int(lut[b * max_pages + c // PAGE])
                    var kb = (blk * PAGE + c % PAGE) * D
                    var acc = Float32(0)
                    for d in range(D):
                        acc += (
                            qh[qb + d].cast[.float32]()
                            * kvh[kb + d].cast[.float32]()
                        )
                    scores[c] = acc * scale
                    mx = max(mx, scores[c])
                var den = Float32(0)
                for c in range(last + 1):
                    scores[c] = std_exp(scores[c] - mx)
                    den += scores[c]
                var ob = (row * H + h) * OUT
                for d in range(OUT):
                    ref_o[ob + d] = 0
                for c in range(last + 1):
                    var blk = Int(lut[b * max_pages + c // PAGE])
                    var kb = (blk * PAGE + c % PAGE) * D
                    var p = scores[c] / den
                    for d in range(OUT):
                        ref_o[ob + d] += p * kvh[kb + d].cast[.float32]()
                for d in range(OUT):
                    ref_max = max(ref_max, abs(ref_o[ob + d]))

    var q_d = ctx.enqueue_create_buffer[.float16](q_n)
    var kv_d = ctx.enqueue_create_buffer[.float16](kv_n // 2 if int8 else kv_n)
    var sc_d = ctx.enqueue_create_buffer[.float16](kv_n // MXB)
    var o_d = ctx.enqueue_create_buffer[.float16](o_n)
    var o2_d = ctx.enqueue_create_buffer[.float16](o_n)
    var qo_d = ctx.enqueue_create_buffer[.uint32](B + 1)
    var cl_d = ctx.enqueue_create_buffer[.uint32](B)
    var lut_d = ctx.enqueue_create_buffer[.uint32](B * max_pages)
    ctx.enqueue_copy(q_d, qh)
    comptime if int8:
        ctx.enqueue_copy(kv_d, kv_i8.unsafe_ptr().unsafe_bitcast[Float16]())
        ctx.enqueue_copy(sc_d, kv_sc)
    else:
        ctx.enqueue_copy(kv_d, kvh)
    ctx.enqueue_copy(qo_d, q_offs)
    ctx.enqueue_copy(cl_d, c_lens)
    ctx.enqueue_copy(lut_d, lut)
    ctx.synchronize()

    comptime MASK = Int(fa_ragged_paged_thread_mask[n_kv_heads=1]())
    var scale_h = Float16(scale)

    def run[
        head_groups: Int, max_q: Int
    ](out_buf: DeviceBuffer[.float16]) raises {imm}:
        comptime k = mla_hmx_kernel[H, D, OUT, int8, head_groups, max_q]
        var compiled = ctx.compile_function[k]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES, core_thread_mask=UInt32(MASK)
            ),
            compiled,
            q_d,
            kv_d,
            out_buf,
            qo_d,
            cl_d,
            lut_d,
            max_pages,
            B,
            scale_h,
            sc_d,
        )
        ctx.synchronize()

    def max_err(got: Pointer[Float16, MutUnsafeAnyOrigin]) {imm} -> Float32:
        var err = Float32(0)
        for i in range(o_n):
            var g = got.unsafe_offset(i)[].cast[.float32]()
            if g != g:
                return Float32(1.0e30)
            err = max(err, abs(g - ref_o[i]))
        return err

    var ok = True
    comptime tol = Float32(1.0e-2)
    # 2-D partition (the shape rule), then 1-D when there is more than one
    # M-tile of heads.
    # 2-D at exactly the batch's draft size, as the dispatcher's ladder
    # instantiates it (the draft sizes these cases use).
    if max_q == 2:
        run[0, 2](o_d)
    elif max_q == 7:
        run[0, 7](o_d)
    else:
        run[0, MLA_DECODE_MAX_SEQ_LEN](o_d)
    ctx.enqueue_copy(oh, o_d)
    ctx.synchronize()
    var e2 = max_err(oh.unsafe_ptr())
    var e1 = Float32(0)
    comptime if H > 32:
        run[1, MLA_DECODE_MAX_SEQ_LEN](o2_d)
        ctx.enqueue_copy(oh2, o2_d)
        ctx.synchronize()
        e1 = max_err(oh2.unsafe_ptr())
    ok = e2 <= tol and e1 <= tol and max(e1, e2) <= Float32(0.1) * ref_max
    # Decode batch: the verify kernel equals the q_len 1 decode kernel.
    var same = True
    if all_decode:
        run[0, 1](o2_d)
        ctx.enqueue_copy(oh2, o2_d)
        ctx.synchronize()
        for i in range(o_n):
            if oh[i].to_bits() != oh2[i].to_bits():
                same = False
                break
        ok = ok and same
    print(
        "  ",
        label,
        " H=",
        H,
        " row=",
        D,
        " out=",
        OUT,
        " int8" if int8 else " fp16",
        " B=",
        B,
        " total_q=",
        total_q,
        " max_q=",
        max_q,
        " err_2d=",
        e2,
        " err_1d=",
        e1,
        " decode_bitexact=",
        ("yes" if same else "no") if all_decode else "n/a",
        " ->",
        "PASS" if ok else "FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = qh^
    _ = kvh^
    _ = kv_i8^
    _ = kv_sc^
    _ = q_offs^
    _ = c_lens^
    _ = lut^
    return ok


def run_geometry[
    H: Int, D: Int, OUT: Int, int8: Bool
](ctx: DeviceContext, label: String) raises -> Bool:
    # Ragged runs of 1 to 8 draft tokens over deep, variable, page-straddling
    # caches, then an all-decode batch for the bit-exact check.
    var ok = run_case[H, D, OUT, int8](
        ctx, [8, 3, 1, 5], [700, 2000, 129, 64], 11, label + " verify"
    )
    ok = (
        run_case[H, D, OUT, int8](
            ctx, [2, 4, 6, 7], [300, 1500, 31, 900], 23, label + " verify"
        )
        and ok
    )
    # Shallow caches, where attending past a token's own position would move
    # the output far outside tolerance.
    ok = (
        run_case[H, D, OUT, int8](ctx, [8, 5], [3, 0], 29, label + " shallow")
        and ok
    )
    ok = (
        run_case[H, D, OUT, int8](
            ctx, [2, 1, 2], [4000, 64, 3], 41, label + " draft2"
        )
        and ok
    )
    ok = (
        run_case[H, D, OUT, int8](
            ctx, [1, 1, 1], [500, 1200, 77], 37, label + " decode"
        )
        and ok
    )
    return ok


def main() raises:
    print("== test_fa_mla_verify: MLA speculative verify on absorbed decode ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        comptime for i8 in range(2):
            comptime int8 = i8 == 1
            ok = run_geometry[16, 576, 512, int8](ctx, "dsv3-tp8") and ok
            ok = run_geometry[64, 576, 512, int8](ctx, "kimi-tp1") and ok
            ok = run_geometry[128, 576, 512, int8](ctx, "dsv3-tp1") and ok
            ok = run_geometry[64, 512, 512, int8](ctx, "glm-nope") and ok
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
