# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests `cp_merge_topk` on its own, against a host reference.

The kernel takes each rank's `k` selection scores (rank-major columns of a
`[T, dcp * k]` matrix) plus each rank's physical selection rows, and writes
the packed selection: the rows of this rank's candidates that are in the
group's top-k, compacted to the front of each row, in column order, then `-1`,
with the count in a last column. The reference is the plain definition:
order every candidate by descending score with ties to the lowest column, take
the `min(k, candidates)` best, and keep this rank's share of them in column
order (dropping a candidate whose physical row is `-1`). The cases reach the
parts of that definition a random matrix does not: a tie plateau straddling
the threshold, `-inf` padding (a `-inf` never selects, whatever its physical
row), fewer candidates than `k`, `-1` rows, and `halves = 2`, whose scale rows
must travel with their value rows.

The merge is the same kernel on gfx950 and on SM100 -- nothing here is
vendor-specific -- so the test is registered on both.
"""

from std.random import random_ui64, seed
from std.testing import assert_equal, assert_true
from std.utils.numerics import neg_inf

from layout import TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from nn.attention.gpu.cp_merge_topk import cp_merge_topk


@fieldwise_init
struct _Cand(Copyable, Movable):
    """One candidate: its score and its column in the gathered matrix."""

    var score: Float32
    var col: Int32


def _higher(a: _Cand, b: _Cand) -> Bool:
    """Orders by descending score, then by ascending column (the merge's tie).
    """
    if a.score != b.score:
        return a.score > b.score
    return a.col < b.col


def _rank_ptr(ctx: DeviceContext, rank: Int) raises -> DeviceBuffer[.int32]:
    var rank_dev = ctx.enqueue_create_buffer[.int32](1)
    with rank_dev.map_to_host() as h:
        h[0] = Int32(rank)
    return rank_dev^


def _check[
    dcp: Int, top_k: Int, halves: Int = 1
](
    label: String,
    scores_host: List[BFloat16],
    local_rows_host: List[Int32],
    rows: Int,
    ctx: DeviceContext,
) raises:
    """Runs every rank's merge and checks every output slot against the reference.
    """
    comptime N = dcp * top_k
    comptime W = halves * top_k
    comptime PW = W + 1
    assert_equal(len(scores_host), rows * N, "test bug: scores shape")
    assert_equal(len(local_rows_host), rows * W, "test bug: rows shape")
    var case_id = t"dcp={dcp} k={top_k} {label}"

    var sel_host = ctx.enqueue_create_host_buffer[.int32](rows * PW)
    # The group's top-k per row, in column order.
    var winners = List[List[Int]]()
    for t in range(rows):
        winners.append(_winners(scores_host, t, N, top_k))

    for r in range(dcp):
        var rank_dev = _rank_ptr(ctx, r)
        var rows_dev = ctx.enqueue_create_buffer[.int32](rows * W)
        with rows_dev.map_to_host() as h:
            for i in range(rows * W):
                h[i] = local_rows_host[i]
        var scores_dev = ctx.enqueue_create_buffer[.bfloat16](rows * N)
        with scores_dev.map_to_host() as h:
            for i in range(rows * N):
                h[i] = scores_host[i]
        var sel_dev = ctx.enqueue_create_buffer[.int32](rows * PW)
        sel_dev.enqueue_fill(Int32(-2))
        cp_merge_topk[dcp, top_k, halves](
            TileTensor(sel_dev, row_major(rows, PW)),
            TileTensor(rows_dev, row_major(rows, W)).as_imm(),
            TileTensor(scores_dev, row_major(rows, N)).as_imm(),
            rank_dev.unsafe_ptr().as_imm(),
            ctx,
        )
        ctx.enqueue_copy(sel_host, sel_dev)
        ctx.synchronize()

        # This rank's share of the group's top-k, in column order.
        var rank_base = r * top_k
        for t in range(rows):
            var want = List[Int32]()
            var want_cols = List[Int]()
            for c in winners[t]:
                if c < rank_base or c >= rank_base + top_k:
                    continue
                var j_local = c - rank_base
                if local_rows_host[t * W + j_local] < 0:
                    continue
                want_cols.append(c)
                want.append(local_rows_host[t * W + j_local])
            var n = Int(sel_host[t * PW + W])
            assert_equal(
                n,
                len(want),
                String(
                    t"{case_id}: rank {r} row {t} length,"
                    t" got {n} want {len(want)}"
                ),
            )
            for j in range(top_k):
                var value = Int(sel_host[t * PW + j])
                if j < len(want):
                    assert_equal(
                        Int32(value),
                        want[j],
                        String(
                            t"{case_id}: rank {r} row {t}"
                            t" slot {j} row, got {value} want {want[j]}"
                        ),
                    )
                    comptime if halves == 2:
                        # The kept value row's scale row moved with it. Read
                        # only where the layout carries scale rows: with one
                        # part, `PW` past `top_k` is the next row's window.
                        var scale = Int(sel_host[t * PW + top_k + j])
                        var j_local = want_cols[j] - rank_base
                        assert_equal(
                            Int32(scale),
                            local_rows_host[t * W + top_k + j_local],
                            String(
                                t"{case_id}: rank {r}"
                                t" row {t} slot {j} lost its scale row"
                            ),
                        )
                else:
                    assert_equal(
                        value,
                        -1,
                        String(
                            t"{case_id}: rank {r} row {t}"
                            t" slot {j} past the length must be -1"
                        ),
                    )
                    comptime if halves == 2:
                        var scale = Int(sel_host[t * PW + top_k + j])
                        assert_equal(
                            scale,
                            -1,
                            String(
                                t"{case_id}: rank {r}"
                                t" row {t} scale slot {j} past the"
                                t" length must be -1"
                            ),
                        )
        _ = rank_dev^
        _ = rows_dev^
        _ = scores_dev^
        _ = sel_dev^


def _winners(
    scores: List[BFloat16], t: Int, n_cand: Int, top_k: Int
) -> List[Int]:
    """The `min(top_k, candidates)` columns the merge selects, in column order.
    """
    var cands = List[_Cand](capacity=n_cand)
    for c in range(n_cand):
        var score = scores[t * n_cand + c].cast[.float32]()
        if score == neg_inf[.bfloat16]().cast[.float32]():
            continue
        cands.append(_Cand(score, Int32(c)))
    sort(cands, _higher)
    var n_win = min(top_k, len(cands))
    var out = List[Int](capacity=n_win)
    for i in range(n_win):
        out.append(Int(cands[i].col))
    sort(out)
    return out^


def _random_scores[
    dcp: Int, top_k: Int
](rows: Int, scale: Int) -> List[BFloat16]:
    """`[rows, dcp * top_k]` scores over `2001` distinct values.

    The values stay distinct in f32 but not all in bf16, so rounding to bf16
    adds ties; the reference reads the bf16 values the kernel sees, so both
    agree.
    """
    var out = List[BFloat16](capacity=rows * dcp * top_k)
    for _ in range(rows * dcp * top_k):
        var v = Int(random_ui64(0, UInt64(2001))) - 1000
        out.append(BFloat16(Float32(v) / Float32(scale)))
    return out^


def _valid_rows[top_k: Int, halves: Int](rows: Int) -> List[Int32]:
    """Distinct selections, none of them `-1`, with a distinct scale row each.
    """
    var out = List[Int32](capacity=rows * halves * top_k)
    for t in range(rows):
        for h in range(halves):
            for j in range(top_k):
                out.append(Int32(100000 * (t + 1) + 1000 * h + j))
    return out^


def _test_random[
    dcp: Int, top_k: Int, halves: Int = 1
](rows: Int, ctx: DeviceContext) raises:
    var scores = _random_scores[dcp, top_k](rows, 17)
    var local = _valid_rows[top_k, halves](rows)
    _check[dcp, top_k, halves](
        String(t"random halves={halves}"), scores, local, rows, ctx
    )


def _test_threshold_ties[
    dcp: Int, top_k: Int
](rows: Int, ctx: DeviceContext) raises:
    """A plateau straddles the threshold.

    The first `top_k / 4` candidates score `2` and the rest `1`, so the
    selection is the quarter that is strictly above plus the lowest-column
    three quarters of the plateau.
    """
    comptime N = dcp * top_k
    var scores = List[BFloat16](capacity=rows * N)
    for _ in range(rows):
        for c in range(N):
            scores.append(BFloat16(2.0) if c < top_k // 4 else BFloat16(1.0))
    var local = _valid_rows[top_k, 1](rows)
    _check[dcp, top_k]("threshold ties", scores, local, rows, ctx)


def _test_neg_inf_padding[
    dcp: Int, top_k: Int
](rows: Int, ctx: DeviceContext) raises:
    """Ranks 1.. give no candidates, and every third column of rank 0 is `-inf`.

    A `-inf` column keeps its physical row, so this also pins that a `-inf`
    never selects however valid its row is.
    """
    comptime N = dcp * top_k
    var scores = List[BFloat16](capacity=rows * N)
    for _ in range(rows):
        for c in range(N):
            if c >= top_k or c % 3 == 0:
                scores.append(neg_inf[.bfloat16]())
            else:
                scores.append(BFloat16(1.0))
    var local = _valid_rows[top_k, 1](rows)
    _check[dcp, top_k]("neg_inf padding", scores, local, rows, ctx)


def _test_fewer_candidates_than_k[
    dcp: Int, top_k: Int
](rows: Int, ctx: DeviceContext) raises:
    """Only `top_k / 4` candidates: every one of them is selected."""
    comptime N = dcp * top_k
    var scores = List[BFloat16](capacity=rows * N)
    for _ in range(rows):
        for c in range(N):
            if c < top_k // 4:
                scores.append(BFloat16(3.0))
            else:
                scores.append(neg_inf[.bfloat16]())
    var local = _valid_rows[top_k, 1](rows)
    _check[dcp, top_k]("fewer than k", scores, local, rows, ctx)


def _test_dropped_rows[
    dcp: Int, top_k: Int
](rows: Int, ctx: DeviceContext) raises:
    """Every other local selection is `-1`: it wins a slot but is not kept."""
    var scores = _random_scores[dcp, top_k](rows, 11)
    var local = List[Int32](capacity=rows * top_k)
    for t in range(rows):
        for j in range(top_k):
            local.append(Int32(-1) if j % 2 == 0 else Int32(t * 1000 + j))
    _check[dcp, top_k]("dropped rows", scores, local, rows, ctx)


def _test_halves[dcp: Int, top_k: Int](rows: Int, ctx: DeviceContext) raises:
    """`halves = 2`: a kept value row drags its scale row along."""
    comptime N = dcp * top_k
    var scores = _random_scores[dcp, top_k](rows, 23)
    var local = List[Int32](capacity=rows * 2 * top_k)
    for t in range(rows):
        for j in range(top_k):
            local.append(Int32(t * 10000 + j))
        for j in range(top_k):
            local.append(Int32(t * 10000 + j + 5000))
    _check[dcp, top_k, 2]("halves", scores, local, rows, ctx)


def main() raises:
    seed(7)
    with DeviceContext() as ctx:
        comptime K31_K = 2048
        # The main select path at the K3.1 production shape: at the group's
        # maximum dcp 8, `dcp * k` is exactly the 16384 candidates the kernel
        # stages.
        _test_random[8, K31_K](8, ctx)
        # The corners: a tie plateau straddling the threshold, fewer
        # candidates than k, -inf padding (rank 1 holds none at all), -1
        # rows, and halves = 2.
        _test_threshold_ties[4, 64](4, ctx)
        _test_fewer_candidates_than_k[4, 64](4, ctx)
        _test_neg_inf_padding[2, 64](4, ctx)
        _test_dropped_rows[4, 64](4, ctx)
        _test_halves[4, 64](4, ctx)
