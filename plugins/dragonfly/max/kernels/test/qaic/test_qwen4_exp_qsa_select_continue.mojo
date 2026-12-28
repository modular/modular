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
# Fused QSA prefill score+select (resident and streaming bodies) at chunked
# positions up to 28k context, launched repeatedly; each launch must finish and
# match the production score and select. One SoC: --config=remote-ai100.

from std.builtin.sort import sort
from std.math import abs
from std.testing import assert_equal

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import NPU_ALL_THREADS

from builtin_kernels.qaic.attention.qsa.block_score import (
    QSA_SCORE_HMX_KEY_TILE,
    qsa_block_score_pool_npu_hmx,
)
from builtin_kernels.qaic.qwen4_exp.qsa_prefill import (
    QSA_V3_LONG_PAGES,
    QSA_V3_PAGES,
    qsa_score_select_prefill_body,
    qsa_score_select_prefill_stream_body,
)
from builtin_kernels.qaic.qwen4_exp.qsa_select import qsa_select_body
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime F16P = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32P = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32P = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32P = Pointer[UInt32, MutUnsafeAnyOrigin]

comptime IDX_H = 4
comptime IDX_D = 128
comptime RATIO = 4
comptime WIDTH = 2051
comptime TOPK_BLOCKS = 512
comptime INV_SCALE = Float32(0.0625)


def _sample(index: Int, salt: UInt32) -> Float16:
    var bits = UInt32(index) + salt
    bits ^= bits >> 16
    bits *= 0x7FEB352D
    bits ^= bits >> 15
    bits *= 0x846CA68B
    bits ^= bits >> 16
    return (Float32(Int(bits & 1023)) / 512 - 1.0).cast[.float16]()


def score_kernel(
    scores: F32P,
    q: F16P,
    pool: F16P,
    pool_rows: U32P,
    pos: I32P,
    offsets: U32P,
    batch: Int,
    ncols: Int,
    max_blocks: Int,
    stride: Int,
):
    qsa_block_score_pool_npu_hmx[
        IDX_H, IDX_D, RATIO, QSA_SCORE_HMX_KEY_TILE, DRAGONFLY_NUM_CORES, False
    ](
        scores,
        q,
        pool,
        pool_rows,
        pos,
        offsets,
        ncols,
        batch,
        max_blocks,
        stride,
        INV_SCALE,
    )


def select_kernel(
    scores: F32P, sel: I32P, counts: I32P, pos: I32P, total: Int, ncols: Int
):
    qsa_select_body[DRAGONFLY_NUM_CORES](scores, sel, counts, pos, total, ncols)


def fused_kernel(
    bits: U32P,
    q: F16P,
    pool: F16P,
    pool_rows: U32P,
    pos: I32P,
    offsets: U32P,
    rows: Int,
    batch: Int,
    max_blocks: Int,
    stride: Int,
):
    qsa_score_select_prefill_body[
        IDX_H, IDX_D, RATIO, DRAGONFLY_NUM_CORES, QSA_V3_PAGES
    ](
        bits,
        q,
        pool,
        pool_rows,
        pos,
        offsets,
        rows,
        batch,
        max_blocks,
        stride,
        INV_SCALE,
    )


def stream_kernel(
    bits: U32P,
    q: F16P,
    pool: F16P,
    pool_rows: U32P,
    pos: I32P,
    offsets: U32P,
    rows: Int,
    batch: Int,
    max_blocks: Int,
    stride: Int,
):
    qsa_score_select_prefill_stream_body[
        IDX_H, IDX_D, RATIO, DRAGONFLY_NUM_CORES, QSA_V3_LONG_PAGES
    ](
        bits,
        q,
        pool,
        pool_rows,
        pos,
        offsets,
        rows,
        batch,
        max_blocks,
        stride,
        INV_SCALE,
    )


def _run_case(
    ctx: DeviceContext,
    batch: Int,
    start: Int,
    new_rows: Int,
    max_blocks: Int,
    stream: Bool,
    launches: Int,
) raises:
    var stride = max_blocks + 16
    var ncols = max_blocks + 512
    var nw = QSA_V3_LONG_PAGES if stream else QSA_V3_PAGES
    var rows = batch * new_rows
    var pool_n = batch * stride * IDX_D
    var q_n = rows * IDX_H * IDX_D
    var q_h = List(
        length=q_n, fill_with=lambda (i: Int) -> Float16: _sample(i, 41)
    )
    var pool_h = List(
        length=pool_n, fill_with=lambda (i: Int) -> Float16: _sample(i, 43)
    )
    var pos_h = List(
        length=rows,
        fill_with=lambda (i: Int) {start, new_rows} -> Int32: Int32(
            start + i % new_rows
        ),
    )
    var off_h = List(
        length=batch + 1,
        fill_with=lambda (s: Int) {new_rows} -> UInt32: UInt32(s * new_rows),
    )
    var prow_h = List(
        length=batch, fill_with=lambda (s: Int) -> UInt32: UInt32(s)
    )

    var q_d = ctx.enqueue_create_buffer[.float16](q_n)
    var pool_d = ctx.enqueue_create_buffer[.float16](pool_n)
    var pos_d = ctx.enqueue_create_buffer[.int32](rows)
    var off_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var prow_d = ctx.enqueue_create_buffer[.uint32](batch)
    var scores_d = ctx.enqueue_create_buffer[.float32](rows * ncols)
    var sel_d = ctx.enqueue_create_buffer[.int32](rows * WIDTH)
    var cnt_d = ctx.enqueue_create_buffer[.int32](rows)
    var bits_d = ctx.enqueue_create_buffer[.uint32](rows * nw)
    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(pool_d, pool_h)
    ctx.enqueue_copy(pos_d, pos_h)
    ctx.enqueue_copy(off_d, off_h)
    ctx.enqueue_copy(prow_d, prow_h)
    bits_d.enqueue_fill(UInt32(0xA5A5A5A5))
    ctx.synchronize()

    ctx.enqueue_function[score_kernel](
        scores_d.unsafe_ptr(),
        q_d.unsafe_ptr(),
        pool_d.unsafe_ptr(),
        prow_d.unsafe_ptr(),
        pos_d.unsafe_ptr(),
        off_d.unsafe_ptr(),
        batch,
        ncols,
        max_blocks,
        stride,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.enqueue_function[select_kernel](
        scores_d.unsafe_ptr(),
        sel_d.unsafe_ptr(),
        cnt_d.unsafe_ptr(),
        pos_d.unsafe_ptr(),
        rows,
        ncols,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    for _ in range(launches):
        if stream:
            ctx.enqueue_function[stream_kernel](
                bits_d.unsafe_ptr(),
                q_d.unsafe_ptr(),
                pool_d.unsafe_ptr(),
                prow_d.unsafe_ptr(),
                pos_d.unsafe_ptr(),
                off_d.unsafe_ptr(),
                rows,
                batch,
                max_blocks,
                stride,
                grid_dim=DRAGONFLY_NUM_CORES,
                block_dim=NPU_ALL_THREADS,
            )
        else:
            ctx.enqueue_function[fused_kernel](
                bits_d.unsafe_ptr(),
                q_d.unsafe_ptr(),
                pool_d.unsafe_ptr(),
                prow_d.unsafe_ptr(),
                pos_d.unsafe_ptr(),
                off_d.unsafe_ptr(),
                rows,
                batch,
                max_blocks,
                stride,
                grid_dim=DRAGONFLY_NUM_CORES,
                block_dim=NPU_ALL_THREADS,
            )
    ctx.synchronize()

    var sel = List(length=rows * WIDTH, fill=Int32(0))
    var cnt = List(length=rows, fill=Int32(0))
    var bits = List(length=rows * nw, fill=UInt32(0))
    ctx.enqueue_copy(sel, sel_d)
    ctx.enqueue_copy(cnt, cnt_d)
    ctx.enqueue_copy(bits, bits_d)
    ctx.synchronize()

    # Block-level compare. A differing row is a near-tie when every differing
    # block's reference score is within 2 ulp of the 512th-largest score.
    var bad = 0
    var ties = 0
    var scores_h = List(length=1, fill=Float32(0))
    var have_scores = False
    var rset = List[Bool](length=(start + new_rows) // RATIO + 2, fill=False)
    for t in range(rows):
        var p = Int(pos_h[t])
        var nb = p // RATIO + 1
        var complete = (p + 1) // RATIO
        for b in range(nb):
            rset[b] = False
        for j in range(Int(cnt[t])):
            var k = Int(sel[t * WIDTH + j])
            if k >= 0 and k <= p:
                rset[k // RATIO] = True
        var ndiff = 0
        var n_got = 0
        var n_want = 0
        for b in range(complete):
            var word = bits[t * nw + b // 32]
            var got = ((word >> UInt32(b % 32)) & UInt32(1)) != 0
            n_got += 1 if got else 0
            n_want += 1 if rset[b] else 0
        for b in range(nb):
            var word = bits[t * nw + b // 32]
            var got = ((word >> UInt32(b % 32)) & UInt32(1)) != 0
            if got != rset[b]:
                ndiff += 1
        if ndiff == 0:
            continue
        if not have_scores:
            scores_h = List(length=rows * ncols, fill=Float32(0))
            ctx.enqueue_copy(scores_h, scores_d)
            ctx.synchronize()
            have_scores = True
        var sc = List[Float32](capacity=complete)
        for b in range(complete):
            sc.append(scores_h[t * ncols + b])
        sort(sc)
        var kth = Float32(0)
        var k1 = Float32(0)
        if complete > TOPK_BLOCKS:
            kth = sc[complete - TOPK_BLOCKS]
            k1 = sc[complete - TOPK_BLOCKS - 1]
        print(
            "QSA_SELECT_DIFF row=",
            t,
            " pos=",
            p,
            " complete=",
            complete,
            " ndiff=",
            ndiff,
            " stream_blocks=",
            n_got,
            " ref_blocks=",
            n_want,
            " kth=",
            kth,
            " kth+1=",
            k1,
        )
        var near = True
        var shown = 0
        for b in range(nb):
            var word = bits[t * nw + b // 32]
            var got = ((word >> UInt32(b % 32)) & UInt32(1)) != 0
            if got == rset[b]:
                continue
            var score = Float32(0)
            if b < complete:
                score = scores_h[t * ncols + b]
            if b >= complete or abs(score - kth) > kth * 2.4e-7:
                near = False
            if shown < 12:
                shown += 1
                var side = StaticString("ref_only")
                if got:
                    side = "stream_only"
                print(
                    "  block=",
                    b,
                    " side=",
                    side,
                    " ref_score=",
                    score,
                    " minus_kth=",
                    score - kth,
                )
        if near:
            ties += 1
        else:
            bad += 1
    print(
        "QSA_SELECT_CONTINUE stream=",
        stream,
        " batch=",
        batch,
        " start=",
        start,
        " rows=",
        rows,
        " max_blocks=",
        max_blocks,
        " near_tie_rows=",
        ties,
        " bad_rows=",
        bad,
    )
    assert_equal(bad, 0)
    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = q_d^
    _ = pool_d^
    _ = pos_d^
    _ = off_d^
    _ = prow_d^
    _ = scores_d^
    _ = sel_d^
    _ = cnt_d^
    _ = bits_d^
    _ = q_h^
    _ = pool_h^
    _ = off_h^
    _ = prow_h^


def main() raises:
    with DeviceContext.qaic() as ctx:
        # Resident body: the original case, then a context that fits the
        # window under the 32k config's max_blocks, then its 8192-key edge.
        _run_case(ctx, 1, 2048, 1024, 1024, False, 300)
        _run_case(ctx, 2, 2048, 1024, 1024, False, 300)
        _run_case(ctx, 1, 2048, 1024, 8192, False, 50)
        _run_case(ctx, 1, 0, 8192, 8192, False, 12)
        # Streaming body: the same small case, ragged batch, then the chunks
        # of an 8k, 16k, 24k and 28k context at the 32k config's max_blocks.
        _run_case(ctx, 1, 2048, 1024, 1024, True, 300)
        _run_case(ctx, 2, 8192, 1024, 8192, True, 50)
        _run_case(ctx, 1, 0, 8192, 8192, True, 12)
        _run_case(ctx, 1, 8192, 8192, 8192, True, 12)
        _run_case(ctx, 1, 16384, 8192, 8192, True, 12)
        _run_case(ctx, 1, 24576, 3584, 8192, True, 12)
