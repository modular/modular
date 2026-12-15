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

# Block-sparse decode dispatch: the cores-per-unit rule, the launch checks, and
# the launches the dispatcher makes (engine chosen by shape, forced HVX and
# forced HMX) against the fp32 sparse reference.

from std.math import ceildiv

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention._mha_per_tile import SPARSE_MAX_QUERY_ROWS
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    SPARSE_DECODE_AUTO,
    SPARSE_DECODE_HMX,
    SPARSE_DECODE_HVX,
    flash_attention_sparse_decode_dispatch,
    sparse_decode_cores_per_unit,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from sparse_test_utils import (
    Rng,
    SELECT_EMPTY_ROWS,
    SELECT_ROW_SUBSETS,
    fill_indexer_lists,
    sparse_reference_fp32,
)

comptime PAGE = 128
comptime TOPK = 16
comptime D = 128


def rule_cases() -> List[Int]:
    """Rows of [rows, n_kv_heads, live blocks, hmx, expected cores per unit] on
    16 cores, flattened, from the modelled cost (`sparse_decode_cores_per_unit`)
    worked out by the fit script, which evaluates the same integer model."""
    var flat = List[Int]()
    for v in [
        1,
        1,
        4,
        0,
        2,
        1,
        1,
        4,
        1,
        2,
        1,
        1,
        16,
        0,
        8,
        1,
        1,
        16,
        1,
        8,
        1,
        4,
        4,
        0,
        2,
        1,
        4,
        4,
        1,
        2,
        1,
        4,
        16,
        0,
        4,
        1,
        4,
        16,
        1,
        4,
        2,
        1,
        4,
        0,
        2,
        2,
        1,
        4,
        1,
        2,
        2,
        1,
        16,
        0,
        8,
        2,
        1,
        16,
        1,
        8,
        2,
        4,
        4,
        0,
        2,
        2,
        4,
        4,
        1,
        2,
        2,
        4,
        16,
        0,
        2,
        2,
        4,
        16,
        1,
        2,
        3,
        1,
        4,
        0,
        2,
        3,
        1,
        4,
        1,
        2,
        3,
        1,
        16,
        0,
        4,
        3,
        1,
        16,
        1,
        4,
        3,
        4,
        4,
        0,
        1,
        3,
        4,
        4,
        1,
        1,
        3,
        4,
        16,
        0,
        1,
        3,
        4,
        16,
        1,
        1,
        5,
        1,
        4,
        0,
        2,
        5,
        1,
        4,
        1,
        2,
        5,
        1,
        16,
        0,
        2,
        5,
        1,
        16,
        1,
        2,
        5,
        4,
        4,
        0,
        1,
        5,
        4,
        4,
        1,
        1,
        5,
        4,
        16,
        0,
        2,
        5,
        4,
        16,
        1,
        2,
        8,
        1,
        4,
        0,
        2,
        8,
        1,
        4,
        1,
        2,
        8,
        1,
        16,
        0,
        2,
        8,
        1,
        16,
        1,
        2,
        8,
        4,
        4,
        0,
        1,
        8,
        4,
        4,
        1,
        1,
        8,
        4,
        16,
        0,
        1,
        8,
        4,
        16,
        1,
        1,
        12,
        1,
        4,
        0,
        1,
        12,
        1,
        4,
        1,
        1,
        12,
        1,
        16,
        0,
        1,
        12,
        1,
        16,
        1,
        1,
        12,
        4,
        4,
        0,
        1,
        12,
        4,
        4,
        1,
        1,
        12,
        4,
        16,
        0,
        1,
        12,
        4,
        16,
        1,
        1,
        16,
        1,
        4,
        0,
        1,
        16,
        1,
        4,
        1,
        1,
        16,
        1,
        16,
        0,
        1,
        16,
        1,
        16,
        1,
        1,
        16,
        4,
        4,
        0,
        1,
        16,
        4,
        4,
        1,
        1,
        16,
        4,
        16,
        0,
        1,
        16,
        4,
        16,
        1,
        1,
        24,
        1,
        4,
        0,
        1,
        24,
        1,
        4,
        1,
        1,
        24,
        1,
        16,
        0,
        2,
        24,
        1,
        16,
        1,
        2,
        24,
        4,
        4,
        0,
        1,
        24,
        4,
        4,
        1,
        1,
        24,
        4,
        16,
        0,
        1,
        24,
        4,
        16,
        1,
        1,
        40,
        1,
        4,
        0,
        1,
        40,
        1,
        4,
        1,
        1,
        40,
        1,
        16,
        0,
        2,
        40,
        1,
        16,
        1,
        1,
        40,
        4,
        4,
        0,
        1,
        40,
        4,
        4,
        1,
        1,
        40,
        4,
        16,
        0,
        1,
        40,
        4,
        16,
        1,
        1,
        64,
        1,
        4,
        0,
        1,
        64,
        1,
        4,
        1,
        1,
        64,
        1,
        16,
        0,
        1,
        64,
        1,
        16,
        1,
        1,
        64,
        4,
        4,
        0,
        1,
        64,
        4,
        4,
        1,
        1,
        64,
        4,
        16,
        0,
        1,
        64,
        4,
        16,
        1,
        1,
        160,
        1,
        4,
        0,
        1,
        160,
        1,
        4,
        1,
        1,
        160,
        1,
        16,
        0,
        1,
        160,
        1,
        16,
        1,
        1,
        160,
        4,
        4,
        0,
        1,
        160,
        4,
        4,
        1,
        1,
        160,
        4,
        16,
        0,
        1,
        160,
        4,
        16,
        1,
        1,
    ]:
        flat.append(v)
    return flat^


def check_rule() -> Bool:
    var ok = True
    var flat = rule_cases()
    var count = len(flat) // 5
    for i in range(count):
        var rows = flat[5 * i]
        var hkv = flat[5 * i + 1]
        var blocks = flat[5 * i + 2]
        var hmx = flat[5 * i + 3] == 1
        var want = flat[5 * i + 4]
        var g = sparse_decode_cores_per_unit(rows, hkv, blocks, 16, hmx)
        if g != want:
            print(
                "RULE MISMATCH rows=",
                rows,
                "Hkv=",
                hkv,
                "blocks=",
                blocks,
                "hmx=",
                hmx,
                "got",
                g,
                "want",
                want,
            )
            ok = False
    # A smaller chip never picks a unit larger than its cores.
    for rows in [1, 2, 8]:
        if sparse_decode_cores_per_unit(rows, 1, 16, 4, True) > 4:
            print("RULE MISMATCH: unit larger than the cores")
            ok = False
    print("  rule cases:", count, "PASS" if ok else "FAIL")
    return ok


def max_abs_diff(
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float32, MutUnsafeAnyOrigin],
    n: Int,
) -> Float32:
    var m = Float32(0)
    for i in range(n):
        var g = a.unsafe_offset(i)[].cast[.float32]()
        # `NaN > m` is false, so a NaN output (an empty row's 0/0) would pass.
        if g != g:
            return Float32(1.0e30)
        var e = abs(g - b.unsafe_offset(i)[])
        if e > m:
            m = e
    return m


def run_dispatch[
    n_heads: Int,
    n_kv_heads: Int,
    engine: Int,
    selection: Int = SELECT_ROW_SUBSETS,
](
    ctx: DeviceContext,
    kv_lens: List[Int],
    tokens: Int,
    seed: UInt32,
    label: String,
) raises -> Bool:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    var batch = len(kv_lens)
    var max_kv = 0
    for b in range(batch):
        max_kv = max(max_kv, kv_lens[b])
    var max_pages = ceildiv(max_kv, PAGE)
    var rows = batch * tokens
    var q_elems = rows * H * D
    var kv_elems = max_pages * batch * 2 * PAGE * Hkv * D
    var rng = Rng(s=seed)
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    # A sentinel, not zero: an empty row's reference is 0.
    var o_host = List(length=q_elems, fill=Float16(-7.0))
    var o_ref = List(length=q_elems, fill=Float32(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)
    var qoff = List(length=batch + 1, fill=UInt32(0))
    var clen = List(length=batch, fill=UInt32(0))
    var lut = List(length=batch * max_pages, fill=UInt32(0))
    for b in range(batch):
        qoff[b + 1] = UInt32((b + 1) * tokens)
        clen[b] = UInt32(kv_lens[b] - tokens)
        for i in range(max_pages):
            lut[b * max_pages + i] = UInt32(b * max_pages + (max_pages - 1 - i))
    var sel = List(length=Hkv * rows * TOPK, fill=Int32(0))
    fill_indexer_lists(
        sel.unsafe_ptr(),
        Hkv,
        batch,
        qoff.unsafe_ptr(),
        clen.unsafe_ptr(),
        TOPK,
        PAGE,
        selection,
        rng,
    )
    sparse_reference_fp32(
        q_host.unsafe_ptr(),
        kv_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        qoff.unsafe_ptr(),
        clen.unsafe_ptr(),
        lut.unsafe_ptr(),
        sel.unsafe_ptr(),
        TOPK,
        max_pages,
        batch,
        H,
        Hkv,
        D,
        PAGE,
        0,
    )
    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * max_pages)
    var sel_dev = ctx.enqueue_create_buffer[.int32](Hkv * rows * TOPK)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, qoff)
    ctx.enqueue_copy(clen_dev, clen)
    ctx.enqueue_copy(lut_dev, lut)
    ctx.enqueue_copy(sel_dev, sel)
    flash_attention_sparse_decode_dispatch[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PAGE,
        selected_block_count=TOPK,
        engine=engine,
    ](
        ctx,
        q_dev.unsafe_ptr().as_unsafe_any_origin(),
        kv_dev.unsafe_ptr().as_unsafe_any_origin(),
        o_dev.unsafe_ptr().as_unsafe_any_origin(),
        qoff_dev.unsafe_ptr().as_unsafe_any_origin(),
        clen_dev.unsafe_ptr().as_unsafe_any_origin(),
        lut_dev.unsafe_ptr().as_unsafe_any_origin(),
        sel_dev.unsafe_ptr().as_unsafe_any_origin(),
        max_pages,
        1,
        UInt32(0),
        batch,
        rows,
        Float16(1.0) / Float16(11.313708),
    )
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()
    var err = max_abs_diff(o_host.unsafe_ptr(), o_ref.unsafe_ptr(), q_elems)
    var ok = err < Float32(1.0e-2)
    print(
        "  ",
        label,
        " rows=",
        rows,
        " max_abs_err=",
        err,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = qoff^
    _ = clen^
    _ = lut^
    _ = sel^
    return ok


def run_dispatch_int8[
    n_heads: Int, n_kv_heads: Int, engine: Int
](
    ctx: DeviceContext,
    kv_lens: List[Int],
    tokens: Int,
    seed: UInt32,
    label: String,
) raises -> Bool:
    """An MXINT8 cache (one scale per row at head_dim 128) against the fp32
    reference over the dequantised cache."""
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime SB = D // mxint8_block[D]()
    var batch = len(kv_lens)
    var max_kv = 0
    for b in range(batch):
        max_kv = max(max_kv, kv_lens[b])
    var max_pages = ceildiv(max_kv, PAGE)
    var rows = batch * tokens
    var q_elems = rows * H * D
    var kv_elems = max_pages * batch * 2 * PAGE * Hkv * D
    var scale_elems = max_pages * batch * 2 * PAGE * Hkv * SB
    var rng = Rng(s=seed)
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_i8 = List(length=kv_elems, fill=UInt8(0))
    var kv_deq = List(length=kv_elems, fill=Float16(0))
    var scale_host = List(length=scale_elems, fill=Float16(0))
    # A sentinel, not zero: an empty row's reference is 0.
    var o_host = List(length=q_elems, fill=Float16(-7.0))
    var o_ref = List(length=q_elems, fill=Float32(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(scale_elems):
        scale_host[i] = Float16(0.005 + 0.01 * rng.next_unit())
    for i in range(kv_elems):
        var byte = UInt8(rng.next_u32() & 0x7F)
        kv_i8[i] = byte
        kv_deq[i] = Float16(
            Float32(Int(byte)) * scale_host[i // (D // SB)].cast[.float32]()
        )
    var qoff = List(length=batch + 1, fill=UInt32(0))
    var clen = List(length=batch, fill=UInt32(0))
    var lut = List(length=batch * max_pages, fill=UInt32(0))
    for b in range(batch):
        qoff[b + 1] = UInt32((b + 1) * tokens)
        clen[b] = UInt32(kv_lens[b] - tokens)
        for i in range(max_pages):
            lut[b * max_pages + i] = UInt32(b * max_pages + (max_pages - 1 - i))
    var sel = List(length=Hkv * rows * TOPK, fill=Int32(0))
    fill_indexer_lists(
        sel.unsafe_ptr(),
        Hkv,
        batch,
        qoff.unsafe_ptr(),
        clen.unsafe_ptr(),
        TOPK,
        PAGE,
        SELECT_ROW_SUBSETS,
        rng,
    )
    sparse_reference_fp32(
        q_host.unsafe_ptr(),
        kv_deq.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        qoff.unsafe_ptr(),
        clen.unsafe_ptr(),
        lut.unsafe_ptr(),
        sel.unsafe_ptr(),
        TOPK,
        max_pages,
        batch,
        H,
        Hkv,
        D,
        PAGE,
        0,
    )
    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var scale_dev = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch * max_pages)
    var sel_dev = ctx.enqueue_create_buffer[.int32](Hkv * rows * TOPK)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_i8)
    ctx.enqueue_copy(scale_dev, scale_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, qoff)
    ctx.enqueue_copy(clen_dev, clen)
    ctx.enqueue_copy(lut_dev, lut)
    ctx.enqueue_copy(sel_dev, sel)
    flash_attention_sparse_decode_dispatch[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PAGE,
        selected_block_count=TOPK,
        kv_is_int8=True,
        engine=engine,
    ](
        ctx,
        q_dev.unsafe_ptr().as_unsafe_any_origin(),
        kv_dev.unsafe_ptr().unsafe_bitcast[Float16]().as_unsafe_any_origin(),
        o_dev.unsafe_ptr().as_unsafe_any_origin(),
        qoff_dev.unsafe_ptr().as_unsafe_any_origin(),
        clen_dev.unsafe_ptr().as_unsafe_any_origin(),
        lut_dev.unsafe_ptr().as_unsafe_any_origin(),
        sel_dev.unsafe_ptr().as_unsafe_any_origin(),
        max_pages,
        1,
        UInt32(0),
        batch,
        rows,
        Float16(1.0) / Float16(11.313708),
        scale_dev.unsafe_ptr().as_unsafe_any_origin(),
    )
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()
    var err = max_abs_diff(o_host.unsafe_ptr(), o_ref.unsafe_ptr(), q_elems)
    var peak = Float32(0)
    for i in range(q_elems):
        peak = max(peak, abs(o_ref[i]))
    # The widen and the scale multiply run in fp16, so the bound is relative to
    # the output magnitude, as in the quantised decode test.
    var ok = err < Float32(1.0e-3) or err < Float32(1.5e-2) * peak
    print(
        "  ",
        label,
        " rows=",
        rows,
        " max_abs_err=",
        err,
        " peak=",
        peak,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_i8^
    _ = scale_host^
    _ = qoff^
    _ = clen^
    _ = lut^
    _ = sel^
    return ok


def launch_raises(
    ctx: DeviceContext, batch: Int, rows: Int, pages: Int, expected: String
) raises -> Bool:
    """Whether the dispatcher raises, before enqueueing anything, for a launch
    with these sizes, and the error names `expected`. The buffers are never
    read: a raise precedes the launch.
    """
    var q = ctx.enqueue_create_buffer[.float16](8)
    var kv = ctx.enqueue_create_buffer[.float16](8)
    var o = ctx.enqueue_create_buffer[.float16](8)
    var u = ctx.enqueue_create_buffer[.uint32](8)
    var s = ctx.enqueue_create_buffer[.int32](8)
    try:
        flash_attention_sparse_decode_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=16,
            n_kv_heads=1,
            head_dim=D,
            page_size=PAGE,
            selected_block_count=TOPK,
        ](
            ctx,
            q.unsafe_ptr().as_unsafe_any_origin(),
            kv.unsafe_ptr().as_unsafe_any_origin(),
            o.unsafe_ptr().as_unsafe_any_origin(),
            u.unsafe_ptr().as_unsafe_any_origin(),
            u.unsafe_ptr().as_unsafe_any_origin(),
            u.unsafe_ptr().as_unsafe_any_origin(),
            s.unsafe_ptr().as_unsafe_any_origin(),
            pages,
            1,
            UInt32(0),
            batch,
            rows,
            Float16(1.0),
        )
    except e:
        var message = String(e)
        if expected in message:
            print("  raised as expected:", message)
            return True
        print("  raised without", expected, ":", message)
        return False
    return False


def check_raises(ctx: DeviceContext) raises -> Bool:
    """Every launch the dispatcher rejects: rows past the capacity, fewer rows
    than requests, a batch of 0 or past the cap, a page table of 0 or past the
    cap. Each one raises on the host, and the error names the argument."""
    var ok = True
    var labels = List[String]()
    var batches = List[Int]()
    var rows = List[Int]()
    var pages = List[Int]()
    var expected = List[String]()
    labels.append(String("rows over SPARSE_MAX_QUERY_ROWS"))
    batches.append(2)
    rows.append(SPARSE_MAX_QUERY_ROWS + 1)
    pages.append(4)
    expected.append(String("total_rows="))
    labels.append(String("rows below the batch"))
    batches.append(2)
    rows.append(1)
    pages.append(4)
    expected.append(String("total_rows="))
    labels.append(String("batch of 0"))
    batches.append(0)
    rows.append(0)
    pages.append(4)
    expected.append(String("batch_size="))
    labels.append(String("batch over the cap"))
    batches.append(33)
    rows.append(33)
    pages.append(4)
    expected.append(String("batch_size="))
    labels.append(String("page table of 0"))
    batches.append(2)
    rows.append(2)
    pages.append(0)
    expected.append(String("max_pages_per_seq="))
    labels.append(String("page table over the cap"))
    batches.append(2)
    rows.append(2)
    pages.append(1025)
    expected.append(String("max_pages_per_seq="))
    for i in range(len(labels)):
        if not launch_raises(ctx, batches[i], rows[i], pages[i], expected[i]):
            print(
                "  dispatch did not reject with the expected error:", labels[i]
            )
            ok = False
    print(
        "  unsupported launches raise (",
        len(labels),
        "cases ):",
        "PASS" if ok else "FAIL",
    )
    return ok


def main() raises:
    print("== test_fa_sparse_decode_dispatch ==")
    var ok = check_rule()
    with DeviceContext.qaic() as ctx:
        ok = check_raises(ctx) and ok
        var b1 = List[Int]()
        b1.append(2048)
        var b8 = List[Int]()
        for kv in [2048, 4100, 8200, 3000, 130, 6000, 2048, 9000]:
            b8.append(kv)
        var b32 = List[Int]()
        for _ in range(32):
            b32.append(1024)
        # Engine chosen by shape (HMX where selectable), then each engine forced.
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_AUTO](
                ctx, b1, 1, UInt32(0x51), String("auto shard B=1")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_AUTO](
                ctx, b8, 1, UInt32(0x52), String("auto shard B=8")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_AUTO](
                ctx, b8, 3, UInt32(0x53), String("auto shard B=8 T=3")
            )
            and ok
        )
        ok = (
            run_dispatch[64, 4, SPARSE_DECODE_AUTO](
                ctx, b8, 5, UInt32(0x54), String("auto full B=8 T=5")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_AUTO](
                ctx,
                b32,
                5,
                UInt32(0x55),
                String("auto shard B=32 T=5 (160 rows)"),
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_HVX](
                ctx, b1, 1, UInt32(0x56), String("hvx shard B=1")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_HVX](
                ctx, b8, 3, UInt32(0x57), String("hvx shard B=8 T=3")
            )
            and ok
        )
        ok = (
            run_dispatch[64, 4, SPARSE_DECODE_HVX](
                ctx, b8, 1, UInt32(0x58), String("hvx full B=8")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_HMX](
                ctx, b8, 3, UInt32(0x59), String("hmx shard B=8 T=3")
            )
            and ok
        )
        ok = (
            run_dispatch[64, 4, SPARSE_DECODE_HMX](
                ctx, b8, 1, UInt32(0x5A), String("hmx full B=8")
            )
            and ok
        )
        ok = (
            run_dispatch[16, 1, SPARSE_DECODE_AUTO, SELECT_EMPTY_ROWS](
                ctx,
                b8,
                3,
                UInt32(0x5B),
                String("auto shard empty rows B=8 T=3"),
            )
            and ok
        )
        # MXINT8 cache, both engines.
        ok = (
            run_dispatch_int8[16, 1, SPARSE_DECODE_AUTO](
                ctx, b8, 1, UInt32(0x61), String("int8 auto shard B=8")
            )
            and ok
        )
        ok = (
            run_dispatch_int8[16, 1, SPARSE_DECODE_HVX](
                ctx, b8, 3, UInt32(0x62), String("int8 hvx shard B=8 T=3")
            )
            and ok
        )
        ok = (
            run_dispatch_int8[16, 1, SPARSE_DECODE_HMX](
                ctx, b8, 3, UInt32(0x63), String("int8 hmx shard B=8 T=3")
            )
            and ok
        )
        ok = (
            run_dispatch_int8[64, 4, SPARSE_DECODE_AUTO](
                ctx, b8, 1, UInt32(0x64), String("int8 auto full B=8")
            )
            and ok
        )
        ok = (
            run_dispatch_int8[64, 4, SPARSE_DECODE_HVX](
                ctx, b8, 1, UInt32(0x65), String("int8 hvx full B=8")
            )
            and ok
        )
    print("== summary:", "PASS" if ok else "FAIL")
    if not ok:
        raise Error("sparse decode dispatch failed")
