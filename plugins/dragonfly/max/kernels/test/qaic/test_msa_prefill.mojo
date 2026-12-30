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
# Correctness gate for MSA block-sparse prefill
# (`msa_prefill_ragged_paged_dispatch`). Each query token of kv head `h`
# attends the keys of the blocks `q2k[h, token, :]` selects: batch-local ids,
# bottom-right causal, with `-1` and ids past the batch's last block dropped,
# and `O = 0` for a token that sees no key. The f64 host oracle follows the
# semantics of the SM100 suite's `_blocksparse_oracle`.
#
# Selections are shuffled (score order, not block order) and always hold the
# token's diagonal block, as the indexer's `local_blocks = 1` produces; the
# rest are drawn from every block of the batch, so some lie past the token's
# diagonal and must be masked whole. Dirty rows add `-1` padding and
# out-of-range ids, and a few tokens select only a block past their diagonal,
# so their output must be 0. Pages are assigned in reverse so no two logical
# pages are physically adjacent, and the cache rows past each sequence's end
# hold NaN, which must never be read. Each case runs the pipelined kernel
# twice and the serialized one once, and all three outputs must be
# bit-identical: pipelining may not change the arithmetic. The outputs start
# as NaN, so a row the kernel skips, a zero row included, fails. The key-split
# cases (few tokens, every core on a slice of each item's blocks, partials
# reduced across cores) hold to the same gates.
#
# The MXINT8 cases quantize the cache and give the oracle the dequantized
# values. With lattice scales (`m * 2^-e`, `m` odd, at most 15) every
# `code * scale` is exact in fp16, so the int8 kernel, pipelined and
# serialized, must match the fp16 kernel run on the dequantized cache bit for
# bit. Absmax scales round that product, so those cases are held to the
# oracle's tolerance and to their own determinism only. The scales of the
# rows past each sequence's end are NaN.

from std.math import max, sqrt
from std.sys import exit
from std.utils.numerics import nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.msa_prefill import (
    MsaWorkItems,
    msa_invert_chunk_selection,
    msa_key_split_slice,
    msa_prefill_ragged_paged_dispatch,
    msa_prefill_ragged_paged_mxint8_dispatch,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from msa_test_utils import (
    BLK,
    D,
    KV_FP16,
    KV_MXINT8_ABSMAX,
    KV_MXINT8_LATTICE,
    MXB,
    Rng,
    Seq,
    fill_selection,
    msa_ref_f64,
    quantize_mxint8,
)


def run_case[
    G: Int,
    HKV: Int,
    TOPK: Int,
    CHUNK: Int = 0,
    KV: Int = KV_FP16,
    KEY_SPLIT: Int = 0,
    # Also runs the unsplit kernel and requires the outputs to differ
    # bitwise. The merge orders differ, so a match means the split gate never
    # opened and the case checked the unsplit path only.
    SPLIT_DIFFERS: Bool = False,
    head_dim: Int = D,
    # Pages the MXINT8 scales apart from the values, through their own wider
    # page table, as Jenga does; every other scale page is NaN, so a read
    # through the value page table fails.
    JENGA_SCALES: Bool = False,
](
    ctx: DeviceContext, seqs: List[Seq], dirty: Bool, seed: UInt32
) raises -> Bool:
    comptime assert not SPLIT_DIFFERS or (
        KEY_SPLIT > 0 and KV == KV_FP16
    ), "the split/unsplit comparison runs the fp16 kernel"
    comptime assert (
        head_dim == D or KV == KV_FP16
    ), "the MXINT8 quantizer is sized for the module head_dim"
    comptime assert (
        not JENGA_SCALES or KV != KV_FP16
    ), "only an MXINT8 cache has scales to page"
    comptime D = head_dim
    comptime H = G * HKV
    var batch = len(seqs)
    var total_q = 0
    var max_pages_per_seq = 0
    var total_pages = 0
    for b in range(batch):
        total_q += seqs[b].q_len
        var pages_b = (seqs[b].cache_len + seqs[b].q_len + BLK - 1) // BLK
        total_pages += pages_b
        max_pages_per_seq = max(max_pages_per_seq, pages_b)
    var q_elems = total_q * H * D
    var page_elems = 2 * BLK * HKV * D
    var kv_elems = total_pages * page_elems
    var sel_elems = HKV * total_q * TOPK

    var rng = Rng(seed)
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    # Every output starts as NaN, so a row the kernel never writes fails,
    # including the rows of tokens that see no key and must read 0.
    var o_host = List(length=q_elems, fill=nan[DType.float16]())
    var o_host_2 = List(length=q_elems, fill=nan[DType.float16]())
    var o_host_3 = List(length=q_elems, fill=Float16(0))
    var o_host_4 = List(length=q_elems, fill=Float16(0))
    var o_ref = List(length=q_elems, fill=Float32(0))
    var qoff_host = List(length=batch + 1, fill=UInt32(0))
    var clen_host = List(length=batch, fill=UInt32(0))
    var lut_host = List(length=batch * max_pages_per_seq, fill=UInt32(0))
    var sel_host = List(length=sel_elems, fill=Int32(0))
    # Logits of order one at scale 1/sqrt(D), so the softmax is not flat.
    for i in range(q_elems):
        q_host[i] = Float16(2 * rng.next_sym())
    for i in range(kv_elems):
        kv_host[i] = Float16(rng.next_sym())

    var next_page = total_pages
    var q0 = 0
    qoff_host[0] = UInt32(0)
    for b in range(batch):
        var seqlen_k = seqs[b].cache_len + seqs[b].q_len
        var num_blocks = (seqlen_k + BLK - 1) // BLK
        qoff_host[b + 1] = UInt32(q0 + seqs[b].q_len)
        clen_host[b] = UInt32(seqs[b].cache_len)
        for p in range(num_blocks):
            next_page -= 1
            lut_host[b * max_pages_per_seq + p] = UInt32(next_page)
        # Rows past the sequence end must never be read.
        var last = Int(lut_host[b * max_pages_per_seq + num_blocks - 1])
        for r in range(seqlen_k - (num_blocks - 1) * BLK, BLK):
            for kvi in range(2):
                for e in range(HKV * D):
                    kv_host[
                        last * page_elems
                        + kvi * BLK * HKV * D
                        + r * HKV * D
                        + e
                    ] = nan[DType.float16]()
        for i in range(seqs[b].q_len):
            for kh in range(HKV):
                fill_selection(
                    rng,
                    sel_host.unsafe_ptr().unsafe_offset(
                        (kh * total_q + q0 + i) * TOPK
                    ),
                    TOPK,
                    seqs[b].cache_len + i,
                    num_blocks,
                    dirty,
                )
        q0 += seqs[b].q_len

    var codes_host = List(length=kv_elems, fill=Int8(0))
    var sc_host = List(length=kv_elems // MXB, fill=Float16(0))
    comptime if KV != KV_FP16:
        quantize_mxint8(
            kv_host.unsafe_ptr(),
            codes_host.unsafe_ptr(),
            sc_host.unsafe_ptr(),
            total_pages * 2 * BLK,
            HKV,
            KV == KV_MXINT8_LATTICE,
        )

    var sc_page_elems = page_elems // MXB
    var n_sc_pages = 2 * total_pages + 5
    var slut_cols = max_pages_per_seq + 3
    var scj_host = List(
        length=n_sc_pages * sc_page_elems, fill=nan[DType.float16]()
    )
    var slut_host = List(length=batch * slut_cols, fill=UInt32(0))
    comptime if JENGA_SCALES:
        for b in range(batch):
            for p in range(slut_cols):
                var sp = n_sc_pages - 1
                if p < max_pages_per_seq:
                    sp -= Int(lut_host[b * max_pages_per_seq + p])
                slut_host[b * slut_cols + p] = UInt32(sp)
        for vp in range(total_pages):
            var sp = n_sc_pages - 1 - vp
            for e in range(sc_page_elems):
                scj_host[sp * sc_page_elems + e] = sc_host[
                    vp * sc_page_elems + e
                ]

    var scale = Float64(1) / sqrt(Float64(D))
    msa_ref_f64(
        q_host.unsafe_ptr(),
        kv_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        lut_host.unsafe_ptr(),
        sel_host.unsafe_ptr(),
        seqs,
        G,
        HKV,
        TOPK,
        total_q,
        max_pages_per_seq,
        scale,
        head_dim=D,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev_2 = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev_3 = ctx.enqueue_create_buffer[.float16](q_elems)
    var o_dev_4 = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * max_pages_per_seq)
    var sel_dev = ctx.enqueue_create_buffer[.int32](sel_elems)
    var codes_dev = ctx.enqueue_create_buffer[.int8](kv_elems)
    var sc_dev = ctx.enqueue_create_buffer[.float16](kv_elems // MXB)
    var scj_dev = ctx.enqueue_create_buffer[.float16](
        n_sc_pages * sc_page_elems
    )
    var slut_dev = ctx.enqueue_create_buffer[.uint32](batch * slut_cols)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    comptime if KV != KV_FP16:
        ctx.enqueue_copy(codes_dev, codes_host)
        ctx.enqueue_copy(sc_dev, sc_host)
    comptime if JENGA_SCALES:
        ctx.enqueue_copy(scj_dev, scj_host)
        ctx.enqueue_copy(slut_dev, slut_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(o_dev_2, o_host_2)
    ctx.enqueue_copy(o_dev_3, o_host_2)
    ctx.enqueue_copy(o_dev_4, o_host_2)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.enqueue_copy(sel_dev, sel_host)
    ctx.synchronize()

    var q_p = q_dev.unsafe_ptr()
    var kv_p = kv_dev.unsafe_ptr()
    var qoff_p = qoff_dev.unsafe_ptr()
    var clen_p = clen_dev.unsafe_ptr()
    var lut_p = lut_dev.unsafe_ptr()
    var sel_p = sel_dev.unsafe_ptr()
    var codes_p = codes_dev.unsafe_ptr()
    var sc_p = sc_dev.unsafe_ptr().as_unsafe_any_origin()
    var slut_p = lut_p.as_unsafe_any_origin()
    var slut_stride = max_pages_per_seq
    comptime if JENGA_SCALES:
        sc_p = scj_dev.unsafe_ptr().as_unsafe_any_origin()
        slut_p = slut_dev.unsafe_ptr().as_unsafe_any_origin()
        slut_stride = slut_cols

    def launch[
        pipelined: Bool, key_split: Int = KEY_SPLIT
    ](out_p: MutPointer[Float16, _]) raises {imm}:
        msa_prefill_ragged_paged_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            chunk_tokens=CHUNK,
            pipelined=pipelined,
            key_split_tokens=key_split,
        ](
            ctx,
            q_p,
            kv_p,
            out_p,
            qoff_p,
            clen_p,
            lut_p,
            sel_p,
            total_q,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch,
            Float32(scale),
        )
        ctx.synchronize()

    @__allow_legacy_any_origin_fields
    def launch_mxint8[
        pipelined: Bool
    ](out_p: MutPointer[Float16, _]) raises {imm}:
        msa_prefill_ragged_paged_mxint8_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            chunk_tokens=CHUNK,
            pipelined=pipelined,
            key_split_tokens=KEY_SPLIT,
        ](
            ctx,
            q_p,
            codes_p,
            sc_p,
            out_p,
            qoff_p,
            clen_p,
            lut_p,
            sel_p,
            total_q,
            max_pages_per_seq,
            1,
            UInt32(0),
            batch,
            Float32(scale),
            slut_p,
            slut_stride,
        )
        ctx.synchronize()

    comptime if KV == KV_FP16:
        launch[True](o_dev.unsafe_ptr())
        launch[True](o_dev_2.unsafe_ptr())
        launch[False](o_dev_3.unsafe_ptr())
        comptime if SPLIT_DIFFERS:
            launch[True, 0](o_dev_4.unsafe_ptr())
    else:
        # The first output is the fp16 kernel on the dequantized cache when
        # the dequant is exact.
        comptime if KV == KV_MXINT8_LATTICE:
            launch[True](o_dev.unsafe_ptr())
        else:
            launch_mxint8[True](o_dev.unsafe_ptr())
        launch_mxint8[True](o_dev_2.unsafe_ptr())
        launch_mxint8[False](o_dev_3.unsafe_ptr())
    ctx.enqueue_copy(o_host, o_dev)
    ctx.enqueue_copy(o_host_2, o_dev_2)
    ctx.enqueue_copy(o_host_3, o_dev_3)
    ctx.enqueue_copy(o_host_4, o_dev_4)
    ctx.synchronize()

    var err = Float32(0)
    var ref_max = Float32(0)
    var det_ok = True
    var finite = True
    var worst = 0
    var n_diff = 0
    var n_bad = 0
    var n_vs_unsplit = 0
    for i in range(q_elems):
        var got = o_host[i].cast[.float32]()
        if got != got:
            finite = False
        if abs(got - o_ref[i]) > err:
            worst = i
        if not (abs(got - o_ref[i]) <= 0.01):
            n_bad += 1
        if o_host[i] != o_host_3[i]:
            n_diff += 1
        err = max(err, abs(got - o_ref[i]))
        ref_max = max(ref_max, abs(o_ref[i]))
        var bits = o_host[i].to_bits()
        if bits != o_host_2[i].to_bits() or bits != o_host_3[i].to_bits():
            det_ok = False
        comptime if SPLIT_DIFFERS:
            var unsplit = o_host_4[i]
            if unsplit != unsplit:
                finite = False
            if bits != unsplit.to_bits():
                n_vs_unsplit += 1
    var split_ok = not SPLIT_DIFFERS or n_vs_unsplit > 0
    # The dense MLA decode suite's tolerance: absolute, plus relative so a
    # near-zero output cannot pass.
    var passed = (
        finite
        and err <= Float32(1.0e-2)
        and err <= Float32(0.1) * ref_max
        and det_ok
        and split_ok
    )
    print(
        "  G=",
        G,
        " Hkv=",
        HKV,
        " topk=",
        TOPK,
        " chunk=",
        CHUNK,
        " key_split=",
        KEY_SPLIT,
        " kv=",
        "fp16" if KV
        == KV_FP16 else (
            "mxint8-lattice" if KV == KV_MXINT8_LATTICE else "mxint8-absmax"
        ),
        " B=",
        batch,
        " total_q=",
        total_q,
        " dirty=",
        dirty,
        " jenga_scales=" if JENGA_SCALES else "",
        "yes" if JENGA_SCALES else "",
        " max_abs_err=",
        err,
        " ref_max=",
        ref_max,
        " det=",
        "yes" if det_ok else "no",
        (
            String(
                " differs_from_unsplit=", n_vs_unsplit
            ) if SPLIT_DIFFERS else String()
        ),
        " ->",
        "PASS" if passed else "FAIL",
    )

    if not passed:
        var tok = worst // (H * D)
        var hd = worst % (H * D)
        print(
            "    worst idx=",
            worst,
            " tok=",
            tok,
            " head=",
            hd // D,
            " d=",
            hd % D,
            " got=",
            o_host[worst],
            " serial=",
            o_host_3[worst],
            " ref=",
            o_ref[worst],
            " q=",
            q_host[worst],
            " n_bad=",
            n_bad,
            " n_diff=",
            n_diff,
            " of ",
            q_elems,
        )
        var line = String("    bad rows (tok,head):")
        var shown = 0
        for t in range(total_q):
            for hh in range(H):
                var bad = False
                for d in range(D):
                    var i = (t * H + hh) * D + d
                    if not (abs(o_host[i].cast[.float32]() - o_ref[i]) <= 0.01):
                        bad = True
                if bad and shown < 24:
                    line += String(" ", t, ",", hh)
                    shown += 1
        print(line)
    # The launches only see raw pointers; keep the buffers alive past them.
    _ = o_dev_3^
    _ = o_dev_4^
    _ = q_dev^
    _ = kv_dev^
    _ = qoff_dev^
    _ = clen_dev^
    _ = lut_dev^
    _ = sel_dev^
    _ = codes_dev^
    _ = sc_dev^
    _ = scj_dev^
    _ = slut_dev^
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = scj_host^
    _ = slut_host^
    _ = codes_host^
    _ = sc_host^
    _ = kv_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^
    _ = sel_host^
    return passed


def test_inversion() -> Bool:
    """Checks the local inversion against a direct scan, duplicates included."""
    comptime TOPK = 6
    comptime PAGE = 16
    var rng = Rng(5)
    var n_tok = 40
    var first_qpos = 50
    var num_blocks = (first_qpos + n_tok + PAGE - 1) // PAGE + 1
    var q2k = List(length=n_tok * TOPK, fill=Int32(0))
    var blk_list = List(length=num_blocks, fill=Int32(0))
    var blk_ptr = List(length=num_blocks + 1, fill=Int32(0))
    var tok_list = List(length=n_tok * TOPK, fill=Int32(0))
    var cursor = List(length=num_blocks, fill=Int32(0))
    var last_tok = List(length=num_blocks, fill=Int32(0))
    for i in range(n_tok * TOPK):
        # Ids from -1 through num_blocks + 1, repeats allowed.
        q2k[i] = Int32(rng.below(num_blocks + 3) - 1)
    var n_list = msa_invert_chunk_selection[TOPK, PAGE](
        q2k.unsafe_ptr(),
        n_tok,
        first_qpos,
        num_blocks,
        blk_list.unsafe_ptr(),
        blk_ptr.unsafe_ptr(),
        tok_list.unsafe_ptr(),
        cursor.unsafe_ptr(),
        last_tok.unsafe_ptr(),
    )
    var ok = blk_ptr[0] == 0
    var li = 0
    for blk in range(num_blocks):
        var want = List[Int]()
        for t in range(n_tok):
            if blk > (first_qpos + t) // PAGE:
                continue
            for s in range(TOPK):
                if Int(q2k[t * TOPK + s]) == blk:
                    want.append(t)
                    break
        if len(want) == 0:
            continue
        if li >= n_list or Int(blk_list[li]) != blk:
            ok = False
            break
        var e0 = Int(blk_ptr[li])
        if Int(blk_ptr[li + 1]) - e0 != len(want):
            ok = False
            break
        for k in range(len(want)):
            if Int(tok_list[e0 + k]) != want[k]:
                ok = False
        li += 1
    ok = ok and li == n_list
    print("  inversion: n_list=", n_list, " ->", "PASS" if ok else "FAIL")
    return ok


def _check_work_items[
    HKV: Int, TPT: Int
](seqs: List[Seq], n_cores: Int, max_tokens: Int) -> Bool:
    """Checks that the cores' work items cover every (kv head, token) once,
    within the chunk cap, and returns whether they do."""
    var batch = len(seqs)
    var qoff = List(length=batch + 1, fill=UInt32(0))
    var clen = List(length=batch, fill=UInt32(0))
    var total_q = 0
    qoff[0] = 0
    for b in range(batch):
        total_q += seqs[b].q_len
        qoff[b + 1] = UInt32(total_q)
        clen[b] = UInt32(seqs[b].cache_len)
    var seen = List[Int](length=HKV * total_q, fill=0)
    var ok = True
    for core in range(n_cores):
        var items = MsaWorkItems[16, BLK, TPT, HKV](
            qoff.unsafe_ptr(),
            clen.unsafe_ptr(),
            batch,
            n_cores,
            core,
            max_tokens,
        )
        while items.next():
            if items.n_tok <= 0 or items.n_tok > max_tokens:
                ok = False
            var q0 = Int(qoff[items.b])
            for t in range(items.tok0, items.tok0 + items.n_tok):
                seen[items.h * total_q + q0 + t] += 1
    for i in range(HKV * total_q):
        if seen[i] != 1:
            ok = False
    return ok


def test_work_items() -> Bool:
    """Checks the edge-balanced partition covers each token exactly once."""
    var ok = _check_work_items[1, 2](
        [Seq(4000, 0), Seq(100, 0), Seq(100, 0)], 16, 906
    )
    ok = _check_work_items[1, 2]([Seq(8192, 80000)], 16, 906) and ok
    ok = _check_work_items[1, 2]([Seq(2048, 0)], 16, 906) and ok
    ok = _check_work_items[1, 2]([Seq(32768, 0)], 16, 906) and ok
    ok = _check_work_items[1, 2]([Seq(3, 0), Seq(1, 500)], 16, 906) and ok
    # An empty segment inside a ragged batch, and a single core.
    ok = (
        _check_work_items[2, 4](
            [Seq(40, 100), Seq(0, 300), Seq(77, 0)], 16, 906
        )
        and ok
    )
    ok = (
        _check_work_items[2, 4]([Seq(40, 100), Seq(0, 300), Seq(77, 0)], 1, 32)
        and ok
    )
    ok = (
        _check_work_items[2, 16](
            [Seq(333, 500), Seq(77, 0), Seq(1000, 2000)], 16, 40
        )
        and ok
    )
    print("  work items: ->", "PASS" if ok else "FAIL")
    return ok


def test_key_split_slices() -> Bool:
    """Checks that the cores' block slices partition every block list."""
    var ok = True
    var rng = Rng(3)
    var blk_ptr = List(length=65, fill=Int32(0))
    for trial in range(40):
        var n_list = trial % 33 if trial < 33 else rng.below(64)
        blk_ptr[0] = 0
        for i in range(n_list):
            blk_ptr[i + 1] = blk_ptr[i] + Int32(1 + rng.below(40))
        var next = 0
        for rank in range(16):
            var lo_hi = msa_key_split_slice[2](
                blk_ptr.unsafe_ptr(), n_list, rank, 16
            )
            if lo_hi[0] != next or lo_hi[1] < lo_hi[0]:
                ok = False
            next = lo_hi[1]
        if next != n_list:
            ok = False
    print("  key split slices: ->", "PASS" if ok else "FAIL")
    return ok


def main() raises:
    print("== test_msa_prefill: MSA block-sparse prefill ==")
    var ok = test_inversion()
    ok = test_work_items() and ok
    ok = test_key_split_slices() and ok
    with DeviceContext.qaic() as ctx:
        # Pure prefill, a cache shorter than topk blocks, then a q that is
        # not a multiple of the chunk.
        ok = run_case[16, 1, 16](ctx, [Seq(1000, 0)], False, 7) and ok
        ok = run_case[16, 1, 16](ctx, [Seq(128, 0)], True, 9) and ok
        # Chunked prefill against a prefix, dirty selections.
        ok = run_case[16, 1, 16](ctx, [Seq(512, 4096)], True, 11) and ok
        # A ragged batch with a forced short chunk: several chunks per
        # sequence, partial last chunks and partial last pages.
        ok = (
            run_case[16, 1, 16, 40](
                ctx, [Seq(300, 0), Seq(129, 1000), Seq(64, 2000)], True, 13
            )
            and ok
        )
        # topk = 32 merges into the fp16 accumulator.
        ok = run_case[16, 1, 32](ctx, [Seq(256, 8000)], True, 17) and ok
        # Narrow groups (more tokens per M tile) and two kv heads.
        ok = (
            run_case[8, 1, 4](ctx, [Seq(200, 77), Seq(1000, 0)], True, 19)
            and ok
        )
        ok = run_case[2, 2, 4](ctx, [Seq(333, 500)], True, 23) and ok
        ok = run_case[4, 2, 16](ctx, [Seq(200, 1000)], True, 29) and ok
        # Groups that are not a power of two pad each token's rows: G=1 and
        # G=3 leave the second row of a pair dead, G=5 also a whole pair.
        ok = run_case[1, 2, 4](ctx, [Seq(150, 300)], True, 31) and ok
        ok = (
            run_case[3, 2, 8, 40](ctx, [Seq(200, 0), Seq(77, 700)], True, 37)
            and ok
        )
        ok = run_case[5, 1, 8](ctx, [Seq(130, 400)], True, 41) and ok
        # One token per M tile.
        ok = run_case[32, 1, 8](ctx, [Seq(64, 600)], True, 43) and ok
        # Four kv heads at G=16, the unsharded production shape.
        ok = run_case[16, 4, 16](ctx, [Seq(64, 2000)], True, 47) and ok
        # head_dim=256 strides each channel crouton over the HVX threads
        # instead of giving each thread one.
        ok = (
            run_case[12, 2, 16, head_dim=256](
                ctx, [Seq(300, 0), Seq(64, 1000)], True, 251
            )
            and ok
        )
        # MXINT8 cache: the ragged multi-chunk batch, four kv heads (scale
        # rows strided by kv head), and absmax scales on a long prefix.
        ok = (
            run_case[16, 1, 16, 40, KV_MXINT8_LATTICE](
                ctx, [Seq(300, 0), Seq(129, 1000), Seq(64, 2000)], True, 13
            )
            and ok
        )
        ok = (
            run_case[16, 4, 16, 0, KV_MXINT8_LATTICE](
                ctx, [Seq(64, 2000)], True, 47
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, 40, KV_MXINT8_ABSMAX](
                ctx, [Seq(200, 4000), Seq(57, 0)], True, 53
            )
            and ok
        )
        # Jenga scale paging: the scales live on their own pages, found
        # through their own page table, on the ragged multi-chunk batch and
        # on the key split's reduce.
        ok = (
            run_case[16, 1, 16, 40, KV_MXINT8_ABSMAX, JENGA_SCALES=True](
                ctx, [Seq(300, 0), Seq(129, 1000), Seq(64, 2000)], True, 113
            )
            and ok
        )
        ok = (
            run_case[16, 4, 16, 0, KV_MXINT8_LATTICE, JENGA_SCALES=True](
                ctx, [Seq(64, 2000)], True, 127
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, 0, KV_MXINT8_ABSMAX, 1024, JENGA_SCALES=True](
                ctx, [Seq(16, 4096)], True, 131
            )
            and ok
        )
        # Page tables wider than the old 1040-column limit (a 128K context),
        # on one sequence and on a batch whose long sequences sit around a
        # short one, so the streamed page-table row switches and reloads. The
        # MXINT8 cache shares the row logic; one case covers it.
        ok = run_case[16, 1, 16](ctx, [Seq(40, 200000)], True, 101) and ok
        ok = (
            run_case[16, 1, 16, 40](
                ctx,
                [Seq(9, 150000), Seq(64, 500), Seq(33, 170000)],
                True,
                103,
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=1024](
                ctx, [Seq(9, 170000), Seq(5, 3000)], True, 107
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_ABSMAX](
                ctx, [Seq(40, 200000), Seq(9, 300)], True, 109
            )
            and ok
        )
        # Key split: fewer tokens than cores can share by chunks, so every
        # core runs a slice of each item's blocks and the partials reduce
        # across cores. q = 9 at prefix 0 lists one block, so all cores but
        # one bring an empty partial; the ragged batch has several items per
        # launch, and the MXINT8 case shares the reduce.
        comptime KS = 1024
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=KS](ctx, [Seq(9, 4096)], True, 59)
            and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=KS, SPLIT_DIFFERS=True](
                ctx, [Seq(16, 4096)], True, 61
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=KS](ctx, [Seq(40, 8000)], True, 67)
            and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=KS](ctx, [Seq(9, 0)], True, 71) and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT=KS](
                ctx, [Seq(5, 3000), Seq(9, 0), Seq(17, 700)], True, 73
            )
            and ok
        )
        ok = (
            run_case[4, 2, 16, KEY_SPLIT=KS](
                ctx, [Seq(12, 2000), Seq(3, 129)], True, 79
            )
            and ok
        )
        # A padded group: G=5 leaves three dead rows per token in the
        # exchanged partials.
        ok = (
            run_case[5, 1, 8, KEY_SPLIT=KS, SPLIT_DIFFERS=True](
                ctx, [Seq(12, 2000)], True, 89
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, 0, KV_MXINT8_LATTICE, KS](
                ctx, [Seq(16, 4096)], True, 83
            )
            and ok
        )
        print("==== summary:", "PASS" if ok else "FAIL", "====")
        if not ok:
            exit(1)
