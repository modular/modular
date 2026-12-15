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
"""The MSA indexer's dragonfly entry points (`qaic.attention.msa_indexer`):
every dispatch arm (direct, partial then merge, scores then select) for
bf16, fp16, e4m3 and NVFP4 K, flat and paged, at each unit width the
default entries pick (`msa_ns`), prefill and decode steps, against the
dragonfly model bitwise; the fused entry and the score-then-top-k entries
agree; the width rule's cases on the host; and every host guard
refuses."""

from std.memory import bitcast
from std.sys.defines import get_defined_int
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from msa_test_utils import POISON, Case, addr, download, index_errors, upload
from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.msa_indexer import (
    KSource,
    MSA_N_AUTO,
    MSA_SEL_MAXC,
    msa_indexer_prefill_score_dragonfly,
    msa_indexer_prefill_dragonfly,
    msa_indexer_prefill_topk_dragonfly,
    msa_pick_n,
    msa_prefill_dispatch,
)
from builtin_kernels.qaic.attention.msa_indexer_ops import (
    KDT_BF16,
    KDT_E4M3,
    KDT_F16,
    KDT_NVFP4,
    MODE_DIRECT,
    MODE_PARTIAL,
    MODE_SCORE,
    UPtr,
)
from qaic_max.target import NPU_NUM_CORES

comptime H = 4
comptime D = 128
comptime BS = 128
comptime ENTRY_DT = get_defined_int["MSA_ENTRY_DT", -1]()
"""The index-K dtype (`KDT_*`) whose launches this build covers, or -1 for
every one. Each dtype compiles every width its entries pick from, so the
targets split by dtype."""


def covers(DT: Int) -> Bool:
    return ENTRY_DT < 0 or ENTRY_DT == DT


def q_dtype(DT: Int) -> DType:
    if DT == KDT_F16:
        return DType.float16
    return DType.bfloat16 if DT == KDT_BF16 else DType.float8_e4m3fn


def k_dtype(DT: Int) -> DType:
    if DT == KDT_NVFP4:
        return DType.uint8
    return q_dtype(DT)


def mode_name(m: Int) -> String:
    if m == MODE_DIRECT:
        return "direct"
    if m == MODE_PARTIAL:
        return "partial+merge"
    return "score+select"


def run_entry[
    DT: Int, PAGED: Bool
](
    tag: String,
    extends: List[Int],
    prefixes: List[Int],
    topk: Int,
    init: Int,
    local_: Int,
    want_mode: Int,
    override: Int = 0,
    mnb_min: Int = 1,
    seed: UInt32 = 7,
    want_n: Int = 128,
    want_sn: Int = -1,
) raises -> Int:
    """The fused entry, then the score entry and the top-k entry on fresh
    buffers: the scores bitwise equal to the model (poison past each
    row's blocks), both index sets equal to the model's top-k and to each
    other. The fused dispatch must take `want_mode` at width `want_n`, and
    the score entry width `want_sn` (`want_n` when negative), so a rule
    change cannot quietly stop a width running through either entry."""
    comptime QDT = q_dtype(DT)
    comptime KDTY = k_dtype(DT)
    comptime FP4 = DT == KDT_NVFP4
    var c = Case[DT](H, D, BS, extends, prefixes, init, local_, seed, mnb_min)
    var d = msa_prefill_dispatch[H, BS, MSA_N_AUTO, KDTY](
        c.batch, c.maxq, c.mnb, topk, override
    )
    var want = c.topk(topk)
    var nsc = H * c.total_q * c.mnb
    var nout = H * c.total_q * topk
    var kl = c.layout(PAGED)
    var iro32 = List[Int32](length=c.batch + 1, fill=0)
    var pre32 = List[Int32](length=c.batch + 1, fill=0)
    for b in range(c.batch + 1):
        iro32[b] = Int32(c.iro[b])
        pre32[b] = Int32(c.prefixes[b]) if b < c.batch else 0
    var out_f: List[Int32]
    var out_s: List[Int32]
    var sc: List[UInt32]
    with DeviceContext.qaic() as ctx:
        var dq = upload(ctx, c.inp.qb)
        var dk = upload(ctx, kl.pool)
        var drows = upload(ctx, kl.rows)
        var dks = upload(ctx, kl.scales)
        var dsrows = upload(ctx, kl.srows)
        var diro = upload(ctx, iro32)
        var dpre = upload(ctx, pre32)
        var dsc = ctx.enqueue_create_buffer[DType.uint32](nsc)
        var dout = ctx.enqueue_create_buffer[DType.int32](nout)
        var k: KSource[KDTY]
        comptime if PAGED:
            k = KSource[KDTY].paged(
                addr(dk),
                len(kl.pool),
                addr(drows),
                kl.max_pages,
                kl.stride,
                kl.offset,
            )
        else:
            k = KSource[KDTY].flat(addr(dk), len(kl.pool), addr(drows))
        comptime if FP4:
            k = k.with_scales(
                addr(dks),
                len(kl.scales),
                addr(dsrows) if PAGED else addr(drows),
                kl.sstride,
                kl.soffset,
            )
        dsc.enqueue_fill(bitcast[DType.uint32](POISON))
        dout.enqueue_fill(Int32(-2))
        msa_indexer_prefill_dragonfly[QDT, H, D, BS](
            ctx,
            addr(dq),
            k,
            addr(diro),
            addr(dpre),
            addr(dsc),
            addr(dout),
            c.batch,
            c.total_q,
            c.maxq,
            c.mnb,
            topk,
            init,
            local_,
            c.sm,
            override,
        )
        ctx.synchronize()
        out_f = download(ctx, dout, nout)
        dsc.enqueue_fill(bitcast[DType.uint32](POISON))
        dout.enqueue_fill(Int32(-2))
        msa_indexer_prefill_score_dragonfly[QDT, H, D, BS](
            ctx,
            addr(dq),
            k,
            addr(diro),
            addr(dpre),
            addr(dsc),
            c.batch,
            c.total_q,
            c.maxq,
            c.mnb,
            init,
            local_,
            c.sm,
        )
        ctx.synchronize()
        sc = download(ctx, dsc, nsc)
        msa_indexer_prefill_topk_dragonfly[H, BS](
            ctx,
            addr(diro),
            addr(dpre),
            addr(dsc),
            addr(dout),
            c.batch,
            c.total_q,
            c.mnb,
            topk,
        )
        ctx.synchronize()
        out_s = download(ctx, dout, nout)
        _ = dq^
        _ = dk^
        _ = drows^
        _ = dks^
        _ = dsrows^
        _ = diro^
        _ = dpre^
        _ = dsc^
        _ = dout^
    var bad_sc = c.score_errors(sc, "score")
    var bad_f = index_errors(out_f, want, topk, "fused")
    var bad_s = index_errors(out_s, want, topk, "score+topk")
    var bad_fs = index_errors(out_f, out_s, topk, "fused vs score+topk")
    var sn = msa_pick_n[H, BS, KDTY](c.batch, c.maxq, c.mnb, 0)
    var sn_want = want_n if want_sn < 0 else want_sn
    var bad_mode = 0 if (
        d.mode == want_mode and d.n == want_n and sn == sn_want
    ) else 1
    var selected = 0
    for i in range(nout):
        if want[i] >= 0:
            selected += 1
    print(
        "msa_entry",
        tag,
        "| dispatch",
        mode_name(d.mode),
        "chunks",
        d.num_chunks,
        "N",
        d.n,
        "(want",
        mode_name(want_mode),
        "N",
        want_n,
        ") | score entry N",
        sn,
        "(want",
        sn_want,
        ")",
        "| rows",
        H * c.total_q,
        "max_num_blocks",
        c.mnb,
        "topk",
        topk,
        "selected",
        selected,
        "| scores off the model",
        bad_sc,
        "| fused off",
        bad_f,
        "| score+topk off",
        bad_s,
        "| fused vs score+topk",
        bad_fs,
    )
    assert_true(selected > 0, "a vacuous case")
    return bad_sc + bad_f + bad_s + bad_fs + bad_mode


# The host-rule tests pin the core count their cases were tuned on, so the
# rule is checked against those numbers on any part; the device entries
# below run the rule at the device's own count.
comptime _TUNED_CORES = 16


def test_dispatch() raises:
    """The parent's rule on the host: one chunk is direct; a top-k of at
    most 16 over a deep row splits; a wider one scores. An override is
    clamped to the merge's caps; a top-k past the row is direct. At a fixed
    128 rows a unit."""
    var d = msa_prefill_dispatch[H, BS, 128](3, 512, 7, 16, cores=_TUNED_CORES)
    assert_equal(d.mode, MODE_DIRECT)
    d = msa_prefill_dispatch[H, BS, 128](4, 96, 64, 4, cores=_TUNED_CORES)
    assert_equal(d.mode, MODE_PARTIAL)
    assert_equal(d.num_chunks, 4)
    d = msa_prefill_dispatch[H, BS, 128](1, 32, 1025, 16, cores=_TUNED_CORES)
    assert_equal(d.mode, MODE_PARTIAL)
    assert_equal(d.num_chunks, 16)
    d = msa_prefill_dispatch[H, BS, 128](4, 96, 64, 4, 100, cores=_TUNED_CORES)
    assert_equal(d.num_chunks, 8)
    d = msa_prefill_dispatch[H, BS, 128](1, 32, 3, 12, cores=_TUNED_CORES)
    assert_equal(d.mode, MODE_DIRECT)
    d = msa_prefill_dispatch[H, BS, 128](
        1, 32, 40000, 1, 9999, cores=_TUNED_CORES
    )
    assert_equal(d.num_chunks, MSA_SEL_MAXC)
    d = msa_prefill_dispatch[H, BS, 128](2, 260, 3, 20, cores=_TUNED_CORES)
    assert_equal(d.mode, MODE_SCORE)
    d = msa_prefill_dispatch[H, BS, 128](2, 260, 3, 20, 5, cores=_TUNED_CORES)
    assert_equal(d.num_chunks, 5)


def test_width_rule() raises:
    """`msa_pick_n` on the host: a wider unit only when the longest request
    fills its query tile, its tickets cover the cores, and its merge stays
    small beside the row; the score entry (`topk` 0) never merges. Any
    ascending width list works; one width is always taken."""
    comptime assert MSA_N_AUTO == 0
    # One query tile of 32 positions does not fill a 512-row unit.
    assert_equal(msa_pick_n[H, BS](1, 32, 1025, 16, cores=_TUNED_CORES), 128)
    # It fills, but one ticket leaves cores idle; sixteen requests do not.
    assert_equal(msa_pick_n[H, BS](1, 128, 4, 16, cores=_TUNED_CORES), 128)
    assert_equal(msa_pick_n[H, BS](15, 128, 4, 16, cores=_TUNED_CORES), 128)
    assert_equal(msa_pick_n[H, BS](16, 128, 4, 16, cores=_TUNED_CORES), 512)
    assert_equal(msa_pick_n[H, BS](1, 4096, 32, 16, cores=_TUNED_CORES), 512)
    # 512 rows split 272 blocks into 3 chunks where 128 rows took one: 48
    # merge candidates a row are refused at top-16, 12 are taken at top-4,
    # and the score entry does not merge. Two requests split them into 2
    # chunks: 32 candidates are still refused.
    assert_equal(msa_pick_n[H, BS](1, 2048, 272, 16, cores=_TUNED_CORES), 128)
    assert_equal(msa_pick_n[H, BS](1, 2048, 272, 4, cores=_TUNED_CORES), 512)
    assert_equal(msa_pick_n[H, BS](1, 2048, 272, 0, cores=_TUNED_CORES), 512)
    assert_equal(msa_pick_n[H, BS](2, 2048, 272, 16, cores=_TUNED_CORES), 128)
    # Where 128 rows already merge, more candidates do not refuse a step.
    assert_equal(msa_pick_n[H, BS](1, 1024, 2056, 16, cores=_TUNED_CORES), 512)
    assert_equal(msa_pick_n[H, BS](1, 256, 514, 16, cores=_TUNED_CORES), 512)
    # Fewer cores take the wider unit sooner.
    assert_equal(msa_pick_n[H, BS](1, 128, 4, 16, cores=1), 512)
    # NVFP4's conversion bounds the scorer: a step that idles cores still
    # pays while busy cores times width grows (16 busy at 128 rows, 8 at
    # 512), but not once it stops growing (16 at 512, 8 at 1024); a
    # merge never refuses it.
    comptime FP4 = DType.uint8
    assert_equal(msa_pick_n[H, BS](1, 256, 258, 16, cores=_TUNED_CORES), 128)
    assert_equal(
        msa_pick_n[H, BS, FP4](1, 256, 258, 16, cores=_TUNED_CORES), 512
    )
    assert_equal(msa_pick_n[H, BS, FP4](8, 256, 2, 16, cores=_TUNED_CORES), 512)
    assert_equal(
        msa_pick_n[H, BS, FP4](16, 256, 2, 16, cores=_TUNED_CORES), 1024
    )
    assert_equal(
        msa_pick_n[H, BS, FP4](1, 2048, 272, 16, cores=_TUNED_CORES), 1024
    )
    # Other width lists.
    comptime ALL: List[Int] = [32, 128, 512, 1024]
    assert_equal(
        msa_pick_n[H, BS, NS=ALL](1, 4096, 32, 16, cores=_TUNED_CORES), 1024
    )
    assert_equal(
        msa_pick_n[H, BS, NS=ALL](1, 128, 4, 16, cores=_TUNED_CORES), 32
    )
    comptime ONE: List[Int] = [512]
    assert_equal(
        msa_pick_n[H, BS, NS=ONE](1, 1, 1, 16, cores=_TUNED_CORES), 512
    )
    # The dispatch reports the width it plans for.
    assert_equal(
        msa_prefill_dispatch[H, BS](16, 128, 4, 16, cores=_TUNED_CORES).n, 512
    )
    assert_equal(
        msa_prefill_dispatch[H, BS, 32](16, 128, 4, 16, cores=_TUNED_CORES).n,
        32,
    )


def test_bf16() raises:
    comptime if covers(KDT_BF16):
        var bad = 0
        bad += run_entry[KDT_BF16, False](
            "bf16_direct", [300, 100, 512], [0, 700, 0], 16, 1, 1, MODE_DIRECT
        )
        bad += run_entry[KDT_BF16, True](
            "bf16_partial_paged",
            [64, 96, 0, 1],
            [3000, 1000, 7, 129],
            4,
            1,
            1,
            MODE_PARTIAL,
            mnb_min=64,
        )
        bad += run_entry[KDT_BF16, False](
            "bf16_partial_c3",
            [64, 96, 0, 1, 37],
            [500, 1000, 7, 129, 2000],
            8,
            2,
            1,
            MODE_PARTIAL,
            override=3,
            mnb_min=64,
        )
        bad += run_entry[KDT_BF16, True](
            "bf16_select_paged", [37, 260], [300, 0], 20, 1, 0, MODE_SCORE
        )
        bad += run_entry[KDT_BF16, False](
            "bf16_direct_short", [5, 3], [0, 100], 12, 0, 1, MODE_DIRECT
        )
        bad += run_entry[KDT_BF16, False](
            "bf16_partial_decode",
            [1, 1, 1],
            [17000, 31, 9000],
            16,
            0,
            1,
            MODE_PARTIAL,
        )
        bad += run_entry[KDT_BF16, False](
            "bf16_direct_w512",
            [512, 300, 129, 600],
            [0, 700, 5, 0],
            16,
            1,
            1,
            MODE_DIRECT,
            want_n=512,
        )
        bad += run_entry[KDT_BF16, True](
            "bf16_partial_w512_paged",
            [128, 5, 0, 1],
            [12160, 300, 7, 129],
            1,
            0,
            1,
            MODE_PARTIAL,
            want_n=512,
        )
        bad += run_entry[KDT_BF16, False](
            "bf16_select_w512",
            [512, 300, 129, 600],
            [0, 700, 5, 0],
            20,
            1,
            0,
            MODE_SCORE,
            want_n=512,
        )
        assert_equal(bad, 0)


def test_f16() raises:
    comptime if covers(KDT_F16):
        var bad = 0
        bad += run_entry[KDT_F16, False](
            "f16_direct", [300, 100, 512], [0, 700, 0], 16, 1, 1, MODE_DIRECT
        )
        bad += run_entry[KDT_F16, True](
            "f16_partial_paged",
            [64, 96, 0, 1],
            [3000, 1000, 7, 129],
            4,
            1,
            1,
            MODE_PARTIAL,
            mnb_min=64,
        )
        bad += run_entry[KDT_F16, False](
            "f16_partial_decode",
            [1, 1, 1],
            [17000, 31, 9000],
            16,
            0,
            1,
            MODE_PARTIAL,
        )
        bad += run_entry[KDT_F16, False](
            "f16_direct_w1024",
            [1024, 1024, 1000, 1024],
            [4096, 4000, 4096, 4096],
            16,
            0,
            1,
            MODE_DIRECT,
            want_n=1024,
        )
        bad += run_entry[KDT_F16, True](
            "f16_select_paged", [37, 260], [300, 0], 20, 1, 0, MODE_SCORE
        )
        assert_equal(bad, 0)


def test_e4m3() raises:
    comptime if covers(KDT_E4M3):
        var bad = 0
        bad += run_entry[KDT_E4M3, True](
            "e4m3_direct_paged",
            [64, 96, 0, 1],
            [500, 1000, 7, 129],
            8,
            0,
            1,
            MODE_DIRECT,
        )
        bad += run_entry[KDT_E4M3, False](
            "e4m3_partial",
            [300, 100, 0, 1],
            [2000, 0, 5, 129],
            16,
            1,
            1,
            MODE_PARTIAL,
            mnb_min=128,
            want_n=512,
        )
        bad += run_entry[KDT_E4M3, False](
            "e4m3_select",
            [129, 5, 0, 40],
            [4500, 3, 10, 900],
            32,
            2,
            1,
            MODE_SCORE,
            want_n=512,
        )
        bad += run_entry[KDT_E4M3, True](
            "e4m3_partial_w512_paged",
            [300, 100, 0, 1],
            [1500, 40, 5, 129],
            16,
            1,
            0,
            MODE_PARTIAL,
            mnb_min=128,
            seed=11,
            want_n=512,
        )
        assert_equal(bad, 0)


def test_nvfp4() raises:
    comptime if covers(KDT_NVFP4):
        var bad = 0
        bad += run_entry[KDT_NVFP4, False](
            "nvfp4_direct",
            [300, 100, 0, 1],
            [500, 1001, 7, 128],
            16,
            1,
            1,
            MODE_DIRECT,
            want_n=1024,
        )
        bad += run_entry[KDT_NVFP4, True](
            "nvfp4_partial_paged",
            [37, 260, 3],
            [300, 0, 2000],
            4,
            1,
            0,
            MODE_PARTIAL,
            mnb_min=40,
            seed=9,
            want_n=1024,
        )
        bad += run_entry[KDT_NVFP4, True](
            "nvfp4_select_paged",
            [200, 3, 1],
            [129, 0, 1000],
            24,
            1,
            2,
            MODE_SCORE,
            seed=3,
            want_n=512,
        )
        bad += run_entry[KDT_NVFP4, False](
            "nvfp4_partial_flat",
            [64, 96, 0, 1],
            [501, 1000, 7, 129],
            8,
            0,
            1,
            MODE_PARTIAL,
            mnb_min=64,
        )
        bad += run_entry[KDT_NVFP4, True](
            "nvfp4_partial_paged_w128",
            [64, 96, 0, 1],
            [700, 1000, 3, 129],
            8,
            1,
            0,
            MODE_PARTIAL,
            mnb_min=64,
            seed=5,
        )
        assert_equal(bad, 0)


def fused[
    N: Int = MSA_N_AUTO
](
    ctx: DeviceContext,
    p: UPtr,
    k: KSource[DType.bfloat16],
    batch: Int,
    total_q: Int,
    mnb: Int,
    topk: Int,
    init: Int = 0,
    local_: Int = 0,
    scale: Float32 = Float32(0.125),
    cores: Int = NPU_NUM_CORES,
    max_seqlen_q: Int = 1,
    override: Int = 0,
) raises:
    """The bf16 fused entry on placeholder tensors, for the guards."""
    msa_indexer_prefill_dragonfly[DType.bfloat16, H, D, BS, N](
        ctx,
        p,
        k,
        p,
        p,
        p,
        p,
        batch,
        total_q,
        max_seqlen_q,
        mnb,
        topk,
        init,
        local_,
        scale,
        override,
        cores,
    )


def test_guards() raises:
    """Every host contract refuses with its message, before anything
    launches."""
    comptime if covers(KDT_BF16):
        with DeviceContext.qaic() as ctx:
            var buf = ctx.enqueue_create_buffer[DType.uint8](4096)
            var p = addr(buf)
            var sm = Float32(0.125)
            var kf = KSource[DType.bfloat16].flat(p, 4096, p)
            var kp = KSource[DType.bfloat16].paged(p, 4096, p, 8, 1024, 512)

            with assert_raises(contains="num_cores (0)"):
                fused(ctx, p, kf, 1, 1, 1, 16, cores=0)
            with assert_raises(contains="must be in [1, "):
                fused(ctx, p, kf, 1, 1, 1, 16, cores=NPU_NUM_CORES + 1)
            with assert_raises(
                contains="batch and total_q must be non-negative"
            ):
                fused(ctx, p, kf, -1, 1, 1, 16)
            with assert_raises(contains="max_num_blocks must be at least 1"):
                fused(ctx, p, kf, 1, 1, 0, 16)
            with assert_raises(contains="32-bit key positions"):
                fused(ctx, p, kf, 1, 1, 1 << 24, 16)
            with assert_raises(contains="topk (0) must be at least 1"):
                fused(ctx, p, kf, 1, 1, 1, 0)
            with assert_raises(contains="max_seqlen_q must be non-negative"):
                fused(ctx, p, kf, 1, 1, 1, 16, max_seqlen_q=-1)
            with assert_raises(contains="init_blocks and local_blocks"):
                fused(ctx, p, kf, 1, 1, 1, 16, init=-1)
            with assert_raises(contains="init_blocks and local_blocks"):
                fused(ctx, p, kf, 1, 1, 1, 16, local_=-1)
            for bad_scale in [Float32(0), Float32(-1), Float32(2.0**70)]:
                with assert_raises(contains="sm_scale"):
                    fused(ctx, p, kf, 1, 1, 1, 16, scale=bad_scale)
            with assert_raises(contains="sm_scale"):
                fused(ctx, p, kf, 1, 1, 1, 16, scale=Float32.max * 2)
            with assert_raises(contains="sm_scale"):
                fused(ctx, p, kf, 1, 1, 1, 16, scale=Float32(0) / Float32(0))
            with assert_raises(contains="index-Q spans"):
                fused(ctx, p, kf, 1, 1 << 22, 1, 1)
            with assert_raises(contains="score spans"):
                fused(ctx, p, kf, 1, 1 << 16, 1 << 14, 1)
            with assert_raises(contains="the index-K pool spans"):
                fused(
                    ctx,
                    p,
                    KSource[DType.bfloat16].flat(p, 1 << 31, p),
                    1,
                    1,
                    1,
                    16,
                )
            # A page table narrower than the score row is the caller's to size
            # (the parent takes it too); an empty batch passes every guard.
            fused(ctx, p, kp, 0, 0, 9, 16)
            # The scorer's tickets are 32-bit: by the heuristic (at 128 rows,
            # 2048 query tiles, 32768 requests, 64 chunks: 2^32; at the 512
            # the default picks, a quarter of that, so 2^18 query positions
            # make 2048 tiles, 128 chunks) and by an override.
            with assert_raises(contains="32-bit tickets"):
                fused[128](
                    ctx,
                    p,
                    kf,
                    1 << 15,
                    (1 << 16) + (1 << 15) - 1,
                    1 << 10,
                    32,
                    max_seqlen_q=1 << 16,
                )
            assert_equal(msa_pick_n[H, BS](1 << 15, 1 << 18, 1 << 10, 32), 512)
            with assert_raises(contains="32-bit tickets"):
                fused(
                    ctx,
                    p,
                    kf,
                    1 << 15,
                    (1 << 16) + (1 << 15) - 1,
                    1 << 10,
                    32,
                    max_seqlen_q=1 << 18,
                )
            with assert_raises(contains="32-bit tickets"):
                fused(ctx, p, kf, 1, 1, 1, 20, override=1 << 31)
            with assert_raises(contains="32-bit tickets"):
                msa_indexer_prefill_score_dragonfly[DType.bfloat16, H, D, BS](
                    ctx, p, kf, p, p, p, 1, 1, 1, 1, 0, 0, sm, 1 << 31
                )
            with assert_raises(contains="the page table spans"):
                fused(
                    ctx,
                    p,
                    KSource[DType.bfloat16].paged(
                        p, 4096, p, 1 << 29, 1024, 512
                    ),
                    1,
                    1,
                    1,
                    16,
                )
            with assert_raises(
                contains="must be non-negative multiples of 128"
            ):
                fused(
                    ctx,
                    p,
                    KSource[DType.bfloat16].paged(p, 4096, p, 8, 1000, 512),
                    1,
                    1,
                    1,
                    16,
                )
            with assert_raises(
                contains="must be non-negative multiples of 128"
            ):
                fused(
                    ctx,
                    p,
                    KSource[DType.bfloat16].paged(p, 4096, p, 8, 1024, 64),
                    1,
                    1,
                    1,
                    16,
                )
            with assert_raises(contains="max_pages must be non-negative"):
                fused(
                    ctx,
                    p,
                    KSource[DType.bfloat16].paged(p, 4096, p, -1, 1024, 512),
                    1,
                    1,
                    1,
                    16,
                )
            with assert_raises(contains="exceeds the select kernel's row"):
                fused(ctx, p, kf, 1, 1, MSA_SEL_MAXC + 1, 20)
            with assert_raises(contains="out_idxs spans"):
                fused(ctx, p, kf, 1, 1 << 20, 1, 1 << 9)
            # The score entry shares the scorer's checks.
            with assert_raises(contains="index-Q spans"):
                msa_indexer_prefill_score_dragonfly[DType.bfloat16, H, D, BS](
                    ctx, p, kf, p, p, p, 1, 1 << 22, 1, 1, 0, 0, sm
                )
            with assert_raises(contains="sm_scale"):
                msa_indexer_prefill_score_dragonfly[DType.bfloat16, H, D, BS](
                    ctx, p, kf, p, p, p, 1, 1, 1, 1, 0, 0, Float32(-0.5)
                )
            with assert_raises(contains="32-bit key positions"):
                msa_indexer_prefill_score_dragonfly[DType.bfloat16, H, D, BS](
                    ctx, p, kf, p, p, p, 1, 1, 1, 1 << 24, 0, 0, sm
                )
            # The top-k entry: its own spans and the select row.
            with assert_raises(contains="topk (0) must be at least 1"):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1, 1, 0
                )
            with assert_raises(contains="out_idxs spans"):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1 << 20, 1, 1 << 9
                )
            with assert_raises(contains="score spans"):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1 << 16, 1 << 14, 1
                )
            with assert_raises(contains="exceeds the select kernel's row"):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1, MSA_SEL_MAXC + 1, 4
                )
            with assert_raises(contains="32-bit key positions"):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1, 1 << 24, 4
                )
            with assert_raises(
                contains=String("num_cores (", NPU_NUM_CORES + 1, ")")
            ):
                msa_indexer_prefill_topk_dragonfly[H, BS](
                    ctx, p, p, p, p, 1, 1, 1, 4, NPU_NUM_CORES + 1
                )
            # Within the guards, an empty batch launches nothing.
            msa_indexer_prefill_dragonfly[DType.bfloat16, H, D, BS](
                ctx, p, kf, p, p, p, p, 0, 0, 0, 1, 16, 0, 0, sm
            )
            _ = buf^
        print("msa_entry guards: every refusal raised")


def test_guards_nvfp4() raises:
    """NVFP4's own refusals: the scales, the scale pool and the paged
    alignments."""
    comptime if covers(KDT_NVFP4):
        with DeviceContext.qaic() as ctx:
            var buf = ctx.enqueue_create_buffer[DType.uint8](4096)
            var p = addr(buf)
            var sm = Float32(0.125)
            var k4 = KSource[DType.uint8].flat(p, 4096, p)
            for k4n in [k4, KSource[DType.uint8].paged(p, 4096, p, 8, 1024, 0)]:
                with assert_raises(contains="needs its scales"):
                    msa_indexer_prefill_dragonfly[
                        DType.float8_e4m3fn, H, D, BS
                    ](
                        ctx,
                        p,
                        k4n,
                        p,
                        p,
                        p,
                        p,
                        1,
                        1,
                        1,
                        1,
                        16,
                        0,
                        0,
                        sm,
                    )
            with assert_raises(contains="the NVFP4 scale pool spans"):
                msa_indexer_prefill_dragonfly[DType.float8_e4m3fn, H, D, BS](
                    ctx,
                    p,
                    k4.with_scales(p, 1 << 31, p),
                    p,
                    p,
                    p,
                    p,
                    1,
                    1,
                    1,
                    1,
                    16,
                    0,
                    0,
                    sm,
                )
            var k4p = KSource[DType.uint8].paged(p, 4096, p, 8, 1026, 0)
            with assert_raises(contains="must be non-negative multiples of 4"):
                msa_indexer_prefill_dragonfly[DType.float8_e4m3fn, H, D, BS](
                    ctx,
                    p,
                    k4p.with_scales(p, 4096, p, 64, 0),
                    p,
                    p,
                    p,
                    p,
                    1,
                    1,
                    1,
                    1,
                    16,
                    0,
                    0,
                    sm,
                )
            var k4s = KSource[DType.uint8].paged(p, 4096, p, 8, 1024, 0)
            with assert_raises(contains="scale_page_stride (60)"):
                msa_indexer_prefill_dragonfly[DType.float8_e4m3fn, H, D, BS](
                    ctx,
                    p,
                    k4s.with_scales(p, 4096, p, 60, 0),
                    p,
                    p,
                    p,
                    p,
                    1,
                    1,
                    1,
                    1,
                    16,
                    0,
                    0,
                    sm,
                )
            _ = buf^
        print("msa_entry nvfp4 guards: every refusal raised")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
