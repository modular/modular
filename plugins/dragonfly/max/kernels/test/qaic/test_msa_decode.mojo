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
# Correctness gate for MSA decode and speculative verify
# (`msa_decode_ragged_paged_dispatch`): the prefill kernel at its default
# chunk cap, one instantiation for every launch whose sequences carry at
# most 8 query tokens, with the key split keyed on the launch's item count:
# below `MSA_DECODE_KEY_SPLIT_ITEMS` items every core walks every item on a
# slice of its blocks and the partials reduce across cores. Wider launches
# partition items without an exchange. `q_len = 1` is decode, where
# causal masking reduces to the cache-end tail clamp (a decode token sits at
# its sequence's end, so no in-range block lies past its diagonal); `q_len`
# in [2, 8] is verify, where draft token `t` sits at
# `cache_lengths[b] + t` and the per-row causal mask is real. The f64 host
# oracle and the selection, page and NaN machinery are `msa_test_utils`',
# shared with the prefill suite.
#
# Decode coverage: batch sizes 1 to 32 at distinct cache lengths; caches
# shorter than `topk` blocks (`-1` padding); out-of-range ids; partial and
# page-aligned last pages (the tail clamp and its zero-fill); and decode
# tokens whose selections are all invalid — a `-1`-padded row plus one
# out-of-range id — whose items list no block and whose stored rows must be
# exactly 0. On pure decode the horizon filter cannot fire (a decode token's
# diagonal is its last block), so the decode cases exercise the range and
# `-1` filters; the verify cases below exercise the horizon filter for real. Verify coverage: uniform and
# ragged `q_len` (2, 4, 8), batches mixing decode and verify sequences, and
# a draft window crossing a block boundary, so early draft tokens hold
# in-range blocks past their diagonals that must be masked whole. A case
# whose every draft row holds the first token's selection checks the union
# dedup: the profiled kernel's K/V block count must equal the host model's
# (the same `MsaWorkItems` partition, one fetch per distinct block per
# piece), and the oracle catches a double-attended block, which would
# double its softmax weight. The slice partition itself
# (`msa_key_split_slice`) is `test_msa_prefill`'s gate, shared.
#
# Key-split coverage: singleton cases use the tuned split reach, and the
# multi-item `SPLIT_DIFFERS` cases force the reach to the core count. The
# default no-split boundary includes two sequences at one kv head and one
# sequence at two heads, as well as the wider launches. The `SPLIT_DIFFERS` cases
# — lone decode, and verify at `q_len` 4 and at `q_len` 8, the
# exchange-fit boundary — also run the same kernel with the split compiled
# out and require the outputs to differ bitwise: the split's merge order
# differs, so a match means the gate never opened and the case checked the
# unsplit path only. The `EQ_UNSPLIT` cases require bit-identity with the
# split compiled out, proving the no-split reach behaves exactly like the
# unsplit kernel. A one-block cache puts a single listed block under the
# split, so all cores but one bring an empty partial through the whole
# tree.
#
# Every case runs the pipelined kernel twice and the serialized one once,
# and all outputs must be bit-identical: pipelining may not change the
# arithmetic. The MXINT8 cases quantize the cache and give the oracle the
# dequantized values; with lattice scales the int8 arms must match the fp16
# kernel on the dequantized cache bit for bit, and absmax scales hold to
# the oracle's tolerance and their own determinism only.

from std.math import max, min, sqrt
from std.sys import exit
from std.utils.numerics import nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention._mha_per_tile import BM
from builtin_kernels.qaic.attention.msa_prefill import (
    MSA_DECODE_KEY_SPLIT_ITEMS,
    MSA_MAX_SPEC_DRAFT,
    MSA_PROF_BLOCKS,
    MSA_PROF_SLOTS,
    MSA_PROF_THREADS,
    MsaWorkItems,
    msa_chunk_tokens_cap,
    msa_decode_ragged_paged_dispatch,
    msa_decode_ragged_paged_mxint8_dispatch,
    msa_padded_group,
    msa_prefill_ragged_paged_dispatch,
    msa_prefill_ragged_paged_profiled_dispatch,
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


def _decode_batch(batch: Int) -> List[Seq]:
    """Returns `batch` single-token sequences at distinct cache lengths."""
    var seqs = List[Seq]()
    for b in range(batch):
        seqs.append(Seq(1, 2000 + 137 * b))
    return seqs^


def _verify_batch(q_len: Int, batch: Int) -> List[Seq]:
    """Returns `batch` verify sequences of a uniform `q_len`, at distinct
    cache lengths."""
    var seqs = List[Seq]()
    for b in range(batch):
        seqs.append(Seq(q_len, 3000 + 137 * b))
    return seqs^


def _expected_kv_fetches[
    G: Int, HKV: Int, TOPK: Int
](
    qoff: ImmPointer[UInt32, _],
    clen: ImmPointer[UInt32, _],
    sel: ImmPointer[Int32, _],
    seqs: List[Seq],
    total_q: Int,
    max_pages_per_seq: Int,
    n_cores: Int,
) -> Int:
    """Returns the K/V blocks the kernel DMAs for this launch: per work-item
    piece — the same `MsaWorkItems` partition the kernel walks — the union
    of the selection ids that survive their token's horizon and the range
    filter, one fetch per distinct block per piece.

    `n_cores` is the rank count of that partition: the launch's core count
    when no split runs, and 1 when the key split does (every core walks
    every item as one piece, and each listed block is fetched once by its
    slice's owner, so one rank's model already counts every fetch).
    """
    comptime tpt = BM // msa_padded_group[G]()
    # The kernel hands its chunk cap to `MsaWorkItems` as `max_tokens`; the
    # cap only enters the partition through the piece size, and a decode
    # item is at most 8 tokens, so it never binds here.
    comptime cap = msa_chunk_tokens_cap[G, D, BLK, TOPK]()
    var total = 0
    for core in range(n_cores):
        var items = MsaWorkItems[TOPK, BLK, tpt, HKV](
            qoff, clen, len(seqs), n_cores, core, cap
        )
        while items.next():
            var b = items.b
            var cache_len = Int(clen.unsafe_offset(b)[])
            var seqlen_k = cache_len + seqs[b].q_len
            var num_blocks = min((seqlen_k + BLK - 1) // BLK, max_pages_per_seq)
            var seen = List[Bool](length=num_blocks, fill=False)
            var q0 = Int(qoff.unsafe_offset(b)[])
            for t in range(items.tok0, items.tok0 + items.n_tok):
                var row = sel.unsafe_offset((items.h * total_q + q0 + t) * TOPK)
                var horizon = (cache_len + t) // BLK
                for s in range(TOPK):
                    var id = Int(row.unsafe_offset(s)[])
                    if id < 0 or id >= num_blocks or id > horizon:
                        continue
                    if seen[id]:
                        continue
                    seen[id] = True
                    total += 1
    return total


def run_case[
    G: Int,
    HKV: Int,
    TOPK: Int,
    KV: Int = KV_FP16,
    # Every draft token's row holds its sequence's first token's selection,
    # so the tokens share blocks and the inversion must dedup the union.
    SHARED: Bool = False,
    # Overwrites each sequence's second draft token's row with `-1`s and one
    # id past the token's diagonal — in range where the window crosses a
    # block boundary, out of range otherwise; either filter drops it, so the
    # token sees no key and its output row must be 0 while the first draft
    # token's is not.
    PAST_DIAG_EARLY: Bool = False,
    # Overwrites each single-token sequence's row with `-1`s and one
    # out-of-range id: the token selects nothing, so its item lists no
    # block, fetches no K/V, and its stored row must be 0. (The dirty
    # mechanism cannot produce this on pure decode: a decode token's
    # diagonal is its last block, so no in-range id lies past its horizon.)
    DEAD_DECODE: Bool = False,
    # Checks the profiled kernel's K/V block count against the host model
    # (`_expected_kv_fetches`). fp16 only.
    CHECK_FETCHES: Bool = False,
    # Also runs the same kernel with the key split compiled out (the prefill
    # dispatch at `key_split_tokens = 0`) and requires the outputs to differ
    # bitwise, proving this case's launch took the split path. fp16 only,
    # and not with `CHECK_FETCHES` (which reuses the fourth output buffer).
    SPLIT_DIFFERS: Bool = False,
    # The same unsplit run, required bit-identical: the no-split reach
    # (`batch * n_kv_heads` at or above the configured reach) must behave exactly
    # like the split compiled out. fp16 only.
    EQ_UNSPLIT: Bool = False,
    KEY_SPLIT_MAX_ITEMS: Int = MSA_DECODE_KEY_SPLIT_ITEMS,
    # Pages the MXINT8 scales apart from the values, through their own wider
    # page table, as Jenga does; every other scale page is NaN, so a read
    # through the value page table fails.
    JENGA_SCALES: Bool = False,
](
    ctx: DeviceContext, seqs: List[Seq], dirty: Bool, seed: UInt32
) raises -> Bool:
    comptime assert (
        not CHECK_FETCHES or KV == KV_FP16
    ), "the fetch count check runs the fp16 kernel"
    comptime assert not (SPLIT_DIFFERS or EQ_UNSPLIT) or (
        KV == KV_FP16 and not CHECK_FETCHES
    ), "the split/unsplit comparison runs the fp16 kernel"
    comptime assert (
        not JENGA_SCALES or KV != KV_FP16
    ), "only an MXINT8 cache has scales to page"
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
        if SHARED:
            # A later draft token's horizon is weaker than the first's, so
            # the first token's row is visible to every token it is copied
            # to.
            for i in range(1, seqs[b].q_len):
                for kh in range(HKV):
                    var src = sel_host.unsafe_ptr().unsafe_offset(
                        (kh * total_q + q0) * TOPK
                    )
                    var dst = sel_host.unsafe_ptr().unsafe_offset(
                        (kh * total_q + q0 + i) * TOPK
                    )
                    for s in range(TOPK):
                        dst.unsafe_offset(s)[] = src.unsafe_offset(s)[]
        if PAST_DIAG_EARLY and seqs[b].q_len >= 2:
            var past = (seqs[b].cache_len + 1) // BLK + 1
            for kh in range(HKV):
                var row = sel_host.unsafe_ptr().unsafe_offset(
                    (kh * total_q + q0 + 1) * TOPK
                )
                for s in range(TOPK):
                    row.unsafe_offset(s)[] = Int32(-1)
                row.unsafe_offset(0)[] = Int32(past)
        if DEAD_DECODE and seqs[b].q_len == 1:
            for kh in range(HKV):
                var row = sel_host.unsafe_ptr().unsafe_offset(
                    (kh * total_q + q0) * TOPK
                )
                for s in range(TOPK):
                    row.unsafe_offset(s)[] = Int32(-1)
                row.unsafe_offset(0)[] = Int32(num_blocks)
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

    def launch[pipelined: Bool](out_p: MutPointer[Float16, _]) raises {imm}:
        msa_decode_ragged_paged_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            pipelined=pipelined,
            key_split_max_items=KEY_SPLIT_MAX_ITEMS,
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
        msa_decode_ragged_paged_mxint8_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            pipelined=pipelined,
            key_split_max_items=KEY_SPLIT_MAX_ITEMS,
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

    def launch_unsplit(out_p: MutPointer[Float16, _]) raises {imm}:
        # The same kernel with the split compiled out: prefill mode at
        # `key_split_tokens = 0` never splits, so on a no-split launch its
        # output must be bit-identical to the decode arm's, and on a split
        # one it is the unsplit reference.
        msa_prefill_ragged_paged_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            pipelined=True,
            key_split_tokens=0,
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

    comptime if KV == KV_FP16:
        launch[True](o_dev.unsafe_ptr())
        launch[True](o_dev_2.unsafe_ptr())
        launch[False](o_dev_3.unsafe_ptr())
        comptime if SPLIT_DIFFERS or EQ_UNSPLIT:
            launch_unsplit(o_dev_4.unsafe_ptr())
    else:
        comptime if KV == KV_MXINT8_LATTICE:
            # The first output is the fp16 kernel on the dequantized cache,
            # which the int8 arms must match bit for bit.
            launch[True](o_dev.unsafe_ptr())
        else:
            launch_mxint8[True](o_dev.unsafe_ptr())
        launch_mxint8[True](o_dev_2.unsafe_ptr())
        launch_mxint8[False](o_dev_3.unsafe_ptr())
        comptime if KV == KV_MXINT8_LATTICE:
            launch_mxint8[True](o_dev_4.unsafe_ptr())
    ctx.enqueue_copy(o_host, o_dev)
    ctx.enqueue_copy(o_host_2, o_dev_2)
    ctx.enqueue_copy(o_host_3, o_dev_3)
    ctx.enqueue_copy(o_host_4, o_dev_4)
    ctx.synchronize()

    var fetch_ok = True
    comptime if CHECK_FETCHES:
        # The profiled dispatch in decode mode (`key_split_items`, the
        # verify-window fit) is this decode instantiation with the phase
        # counters on, so the split runs here too: every core walks every
        # item as one piece (the kernel builds its work items over a single
        # rank when splitting) and fetches exactly the listed blocks its
        # slice holds, and the slices partition each list — so the expected
        # count is the same host model at one rank, the per-item union sum,
        # and a dropped or double-fetched slice breaks it.
        var expect = _expected_kv_fetches[G, HKV, TOPK](
            qoff_host.unsafe_ptr(),
            clen_host.unsafe_ptr(),
            sel_host.unsafe_ptr(),
            seqs,
            total_q,
            max_pages_per_seq,
            1,
        )
        comptime n_prof = DRAGONFLY_NUM_CORES * MSA_PROF_THREADS * MSA_PROF_SLOTS
        var prof_dev = ctx.enqueue_create_buffer[.uint64](n_prof)
        var prof_host = List(length=n_prof, fill=UInt64(0))
        msa_prefill_ragged_paged_profiled_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=G,
            n_kv_heads=HKV,
            head_dim=D,
            page_size=BLK,
            topk=TOPK,
            key_split_tokens=MSA_MAX_SPEC_DRAFT,
            key_split_items=True,
        ](
            ctx,
            q_p,
            kv_p,
            o_dev_4.unsafe_ptr(),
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
            prof_dev.unsafe_ptr(),
        )
        ctx.enqueue_copy(prof_host, prof_dev)
        ctx.synchronize()
        var fetched = 0
        for core in range(DRAGONFLY_NUM_CORES):
            fetched += Int(
                prof_host[
                    (core * MSA_PROF_THREADS) * MSA_PROF_SLOTS + MSA_PROF_BLOCKS
                ]
            )
        fetch_ok = fetched == expect
        print(
            "  fetches: got ",
            fetched,
            " expected ",
            expect,
            " ->",
            "PASS" if fetch_ok else "FAIL",
        )
        _ = prof_dev^

    var zero_ok = True
    comptime if PAST_DIAG_EARLY or DEAD_DECODE:
        # The dead tokens' rows must be exactly 0 (not merely within
        # tolerance: the accumulator reset is what leaves them), and a
        # past-diagonal case's first token must not be 0, so the case cannot
        # pass on a skipped store.
        var tok = 0
        for b in range(batch):
            comptime if PAST_DIAG_EARLY:
                if seqs[b].q_len >= 2:
                    for hh in range(H):
                        var first_nz = False
                        for d in range(D):
                            if o_host[((tok + 1) * H + hh) * D + d] != Float16(
                                0
                            ):
                                zero_ok = False
                            if o_host[(tok * H + hh) * D + d] != Float16(0):
                                first_nz = True
                        if not first_nz:
                            zero_ok = False
            comptime if DEAD_DECODE:
                if seqs[b].q_len == 1:
                    for hh in range(H):
                        for d in range(D):
                            if o_host[(tok * H + hh) * D + d] != Float16(0):
                                zero_ok = False
            tok += seqs[b].q_len

    var err = Float32(0)
    var ref_max = Float32(0)
    var det_ok = True
    var finite = True
    var worst = 0
    var n_vs_unsplit = 0
    for i in range(q_elems):
        var got = o_host[i].cast[.float32]()
        if got != got:
            finite = False
        if abs(got - o_ref[i]) > err:
            worst = i
        err = max(err, abs(got - o_ref[i]))
        ref_max = max(ref_max, abs(o_ref[i]))
        var bits = o_host[i].to_bits()
        if bits != o_host_2[i].to_bits() or bits != o_host_3[i].to_bits():
            det_ok = False
        comptime if KV == KV_MXINT8_LATTICE:
            if bits != o_host_4[i].to_bits():
                det_ok = False
        comptime if SPLIT_DIFFERS or EQ_UNSPLIT:
            if bits != o_host_4[i].to_bits():
                n_vs_unsplit += 1
    var vs_unsplit_ok = True
    comptime if SPLIT_DIFFERS:
        # The split's merge order differs from the unsplit one's, so a
        # bitwise match means the gate never opened and the case checked
        # the unsplit path only.
        vs_unsplit_ok = n_vs_unsplit > 0
    comptime if EQ_UNSPLIT:
        vs_unsplit_ok = n_vs_unsplit == 0
    # The dense MLA decode suite's tolerance: absolute, plus relative so a
    # near-zero output cannot pass.
    var passed = (
        finite
        and err <= Float32(1.0e-2)
        and err <= Float32(0.1) * ref_max
        and det_ok
        and zero_ok
        and fetch_ok
        and vs_unsplit_ok
    )
    print(
        "  G=",
        G,
        " Hkv=",
        HKV,
        " topk=",
        TOPK,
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
        " shared=",
        SHARED,
        " past_diag=",
        PAST_DIAG_EARLY,
        " dead=",
        DEAD_DECODE,
        " max_abs_err=",
        err,
        " ref_max=",
        ref_max,
        " det=",
        "yes" if det_ok else "no",
        (
            String(" diffs_vs_unsplit=", n_vs_unsplit) if SPLIT_DIFFERS
            or EQ_UNSPLIT else String()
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
        )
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


def main() raises:
    print("== test_msa_decode: MSA decode and speculative verify ==")
    with DeviceContext.qaic() as ctx:
        # Single-token decode: batch 1 through 32 at distinct cache lengths,
        # dirty selections on the small batches (out-of-range ids, `-1`
        # padding; a past-diagonal-only row cannot fire here, since a decode
        # token's diagonal is the last block).
        var ok = run_case[16, 1, 16](ctx, _decode_batch(1), True, 7)
        ok = run_case[16, 1, 16](ctx, _decode_batch(2), True, 9) and ok
        ok = run_case[16, 1, 16](ctx, _decode_batch(4), True, 11) and ok
        ok = run_case[16, 1, 16](ctx, _decode_batch(8), False, 13) and ok
        ok = run_case[16, 1, 16](ctx, _decode_batch(16), True, 17) and ok
        ok = run_case[16, 1, 16](ctx, _decode_batch(31), False, 19) and ok
        ok = run_case[16, 1, 16](ctx, _decode_batch(32), True, 23) and ok
        # Caches shorter than topk blocks (all-block selections padded with
        # `-1`), a partial last page (tail clamp and zero-fill) and a
        # page-aligned cache end.
        ok = (
            run_case[16, 1, 16](
                ctx,
                [Seq(1, 0), Seq(1, 100), Seq(1, 128), Seq(1, 129)],
                True,
                29,
            )
            and ok
        )
        # Decode tokens that select nothing: all `-1`s and one out-of-range
        # id, beside a live verify sequence. Their items list no block and
        # fetch no K/V, and the stored rows must be exactly 0.
        ok = (
            run_case[16, 1, 16, DEAD_DECODE=True](
                ctx, [Seq(1, 4096), Seq(8, 2000), Seq(1, 100)], False, 149
            )
            and ok
        )
        # Speculative verify: uniform q_len 2, 4 and 8; a ragged batch mixing
        # decode and verify sequences; a draft window crossing a block
        # boundary, so early draft tokens hold in-range blocks past their
        # diagonals that must be masked whole, and the cache-end tail clamp
        # runs inside the window.
        ok = run_case[16, 1, 16](ctx, _verify_batch(2, 4), False, 37) and ok
        ok = run_case[16, 1, 16](ctx, _verify_batch(4, 4), True, 41) and ok
        ok = run_case[16, 1, 16](ctx, _verify_batch(8, 4), True, 43) and ok
        ok = (
            run_case[16, 1, 16](
                ctx,
                [
                    Seq(1, 3000),
                    Seq(2, 125),
                    Seq(8, 0),
                    Seq(5, 777),
                    Seq(1, 128),
                ],
                True,
                47,
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16](
                ctx, [Seq(8, 125), Seq(8, 128), Seq(8, 0)], True, 53
            )
            and ok
        )
        # A draft token whose only selection is past its diagonal: in range
        # at the boundary-crossing cache, out of range at the others, so both
        # filters are exercised. Its output row is 0, earlier tokens' not.
        ok = (
            run_case[16, 1, 16, PAST_DIAG_EARLY=True](
                ctx, [Seq(8, 125), Seq(8, 4096), Seq(2, 3000)], False, 59
            )
            and ok
        )
        # Draft tokens sharing blocks: every row holds the first token's
        # selection, so each listed block is fetched once per piece (checked
        # against the profiled kernel's block count) and attended once per
        # token (the oracle catches a double-counted block).
        ok = (
            run_case[16, 1, 16, SHARED=True, CHECK_FETCHES=True](
                ctx, [Seq(8, 4096)], False, 61
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, SHARED=True](
                ctx,
                [Seq(1, 3000), Seq(8, 125), Seq(4, 4096), Seq(8, 0)],
                True,
                67,
            )
            and ok
        )
        # Group coverage at q_len 1 and 8, exercising the dead-row paths
        # (a padded group at G=1 leaves the second row of each pair dead).
        ok = run_case[1, 1, 16](ctx, [Seq(1, 1000)], True, 71) and ok
        ok = run_case[2, 1, 16](ctx, [Seq(1, 1000)], True, 73) and ok
        ok = run_case[4, 1, 16](ctx, [Seq(1, 1000)], True, 79) and ok
        ok = run_case[8, 1, 16](ctx, [Seq(1, 1000)], True, 83) and ok
        ok = run_case[32, 1, 16](ctx, [Seq(1, 1000)], True, 89) and ok
        ok = run_case[1, 1, 16](ctx, [Seq(8, 1000)], True, 97) and ok
        ok = run_case[2, 1, 16](ctx, [Seq(8, 1000)], True, 101) and ok
        ok = run_case[4, 1, 16](ctx, [Seq(8, 1000)], True, 103) and ok
        ok = run_case[8, 1, 16](ctx, [Seq(8, 1000)], True, 107) and ok
        ok = run_case[32, 1, 16](ctx, [Seq(8, 1000)], True, 109) and ok
        # Two kv heads: the selection strided by total_q rows per kv head and
        # ragged verify rows through input_row_offsets; then a narrower
        # selection than the production topk.
        ok = (
            run_case[16, 2, 16](
                ctx,
                [Seq(1, 3000), Seq(8, 5000), Seq(2, 125), Seq(1, 0)],
                True,
                113,
            )
            and ok
        )
        ok = (
            run_case[16, 1, 4](ctx, [Seq(1, 2000), Seq(8, 4000)], True, 127)
            and ok
        )
        # Forced multi-item splits retain coverage beyond the tuned reach.
        # A launch splits only while its items are fewer than the cores, so
        # the forced batches stay below the core count.
        # `SPLIT_DIFFERS` runs the same kernel
        # with the split compiled out and requires the outputs to differ
        # bitwise, proving the gate opened; a one-block cache lists a single
        # block, so all cores but one bring an empty partial through the
        # whole tree. `EQ_UNSPLIT` holds the tuned boundary and wider
        # launches: the decode arm must be bit-identical to the split
        # compiled out.
        ok = (
            run_case[16, 1, 16, SPLIT_DIFFERS=True](
                ctx, [Seq(1, 4096)], False, 151
            )
            and ok
        )
        ok = (
            run_case[
                16,
                1,
                16,
                SPLIT_DIFFERS=True,
                KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES,
            ](
                ctx,
                _verify_batch(4, min(8, DRAGONFLY_NUM_CORES - 1)),
                False,
                157,
            )
            and ok
        )
        # `q_len = 8` sits on the exchange-fit boundary (`max_seq_tok ==
        # KS_TOK`), so an off-by-one in the predicate's comparison never
        # splits it and this case fails.
        ok = (
            run_case[
                16,
                1,
                16,
                SPLIT_DIFFERS=True,
                KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES,
            ](
                ctx,
                _verify_batch(8, min(4, DRAGONFLY_NUM_CORES - 1)),
                False,
                181,
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES](
                ctx, [Seq(8, 0), Seq(1, 0)], False, 163
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, EQ_UNSPLIT=True](
                ctx, _decode_batch(2), False, 191
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, EQ_UNSPLIT=True](
                ctx, _verify_batch(8, 2), False, 193
            )
            and ok
        )
        ok = (
            run_case[16, 2, 16, EQ_UNSPLIT=True](
                ctx, [Seq(8, 4096)], False, 197
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, EQ_UNSPLIT=True](
                ctx, _decode_batch(16), False, 167
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, EQ_UNSPLIT=True](
                ctx, _decode_batch(32), True, 173
            )
            and ok
        )
        # Two kv heads: 8 sequences are 16 items, the no-split boundary.
        ok = (
            run_case[16, 2, 16, EQ_UNSPLIT=True](
                ctx, _verify_batch(1, 8), True, 179
            )
            and ok
        )
        # MXINT8 cache: lattice scales must match the fp16 kernel on the
        # dequantized cache bit for bit (decode and verify); absmax scales
        # hold to the oracle's tolerance and their own determinism.
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_LATTICE](
                ctx, [Seq(1, 4096)], True, 199
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_ABSMAX](
                ctx, [Seq(8, 4096)], True, 211
            )
            and ok
        )
        ok = (
            run_case[
                16,
                1,
                16,
                KV=KV_MXINT8_LATTICE,
                KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES,
            ](ctx, _decode_batch(8), True, 131)
            and ok
        )
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_LATTICE](
                ctx, [Seq(8, 4000), Seq(8, 125)], True, 137
            )
            and ok
        )
        ok = (
            run_case[
                16,
                1,
                16,
                KV=KV_MXINT8_ABSMAX,
                KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES,
            ](ctx, [Seq(1, 4000), Seq(8, 4000)], True, 139)
            and ok
        )
        # Jenga scale paging: the scales live on their own pages, found
        # through their own page table, on decode, verify and the key split.
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_LATTICE, JENGA_SCALES=True](
                ctx, _decode_batch(4), True, 149
            )
            and ok
        )
        ok = (
            run_case[16, 1, 16, KV=KV_MXINT8_ABSMAX, JENGA_SCALES=True](
                ctx, [Seq(8, 4096)], True, 151
            )
            and ok
        )
        ok = (
            run_case[
                16,
                1,
                16,
                KV=KV_MXINT8_ABSMAX,
                KEY_SPLIT_MAX_ITEMS=DRAGONFLY_NUM_CORES,
                JENGA_SCALES=True,
            ](ctx, [Seq(1, 4000), Seq(8, 4000)], True, 157)
            and ok
        )
        print("==== summary:", "PASS" if ok else "FAIL", "====")
        if not ok:
            exit(1)
