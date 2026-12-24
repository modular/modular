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
# The routed rows' per-expert norm and combine against the unfused chain, bit
# for bit: at one token; at 19 and 147, the fewest and the most tokens whose
# slots take the norm's 256-thread blocks on B200 while the tokens alone
# would take its 1024-thread blocks; and at 4737, more tokens than the grid
# has blocks. On a GPU with 20 to 1,176 SMs, at least one of 19 and 147
# still straddles that tier.
# Then each planted fault, which must fail.
#
# A token has no local slot, one, all of them, or a mix, and some tokens'
# slots read one row twice. Every row no local slot reads holds NaN, as does
# the weight of the expert no slot routes to, and the output, so a read
# that should not happen, or a skipped token, shows. The reference norms
# each row on the GPU with the launch `mogg.call.rowwise` gives a float32
# `rms_norm` of bf16 rows, and finishes each slot on the host: its expert's
# weight, the bf16 round, the router weight, and the float32 sum over k in
# order. A second hidden size, not a multiple of any block's span,
# runs the ragged tail of each row.

from std.math import rsqrt
from std.memory import bitcast
from std.random import rand, random_float64, seed
from std.sys import size_of
from std.testing import assert_true
from std.utils.coord import ComptimeInt, Coord, DynamicCoord
from std.utils.numerics import nan

from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu.host import DeviceContext

from algorithm import rowwise
from builtin_kernels.monoids import ReduceSum
from builtin_kernels.routed_rows_rms_norm import (
    expert_norm_poisons,
    routed_rows_expert_rms_norm_finalize,
)

# Ergo's hidden size and top-k.
comptime ergo_hidden = 8192
comptime ragged_hidden = 4104
comptime top_k = 8
comptime experts = 4
comptime empty_expert = 2
comptime eps = Float32(1e-6)


def reference_inv_rms[
    hidden: Int
](
    rows: ImmTileTensor[DType.bfloat16, ...],
    inv: MutTileTensor[DType.float32, ...],
    ctx: DeviceContext,
) raises:
    """Writes each row's `rsqrt(mean(x^2) + eps)` from the norm's launch."""
    comptime dtype = DType.bfloat16
    comptime accum = DType.float32
    comptime simd_width = rowwise.pick_simd_width[
        ReduceSum[accum, 1],
        ctx.target,
        ReduceSum[accum, 1]._simd_budget_hint,
        dtype,
        accum,
    ]()
    var axis_size_accum = Scalar[accum](hidden)

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var rows, var inv, var axis_size_accum
    }:
        comptime row_rank = row_coords.rank
        var r = Int(row_coords[0])

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var rows} -> SIMD[
            dtype, width
        ]:
            return rows.load[
                width=width, alignment=alignment * size_of[dtype]()
            ](idx)

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
        ) {} -> SIMD[accum, width]:
            var f = tile.cast[accum]()
            return f * f

        var row = rowwise.Row[
            params, accum, dtype, 1, row_rank, keep_tile=True
        ](row_coords, ComptimeInt[hidden](), ctx_p, load)
        var ssq = row.reduce[ReduceSum[accum, params.simd_width]](
            square, load
        ).acc[0]
        var inv_rms = rsqrt(ssq / axis_size_accum + eps)

        @inline(.always)
        def write[
            width: Int
        ](tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var inv, var inv_rms, var r
        }:
            if Int(idx[1]) == 0:
                inv.store[width=1](Coord(r), inv_rms)

        row.elementwise(write, load)

    rowwise.launch[
        axis=1,
        simd_width=simd_width,
        num_phases=2,
        computationally_expensive=True,
        dtype_size=size_of[dtype](),
    ](body, rows.layout.shape_coord(), ctx)


def check[
    poison: Int, hidden: Int = ergo_hidden
](tokens: Int, ctx: DeviceContext) raises -> Int:
    """Returns the output channels that differ from the reference in a bit."""
    var slots = tokens * top_k
    var n = max(slots, 1)
    var t_rows = max(tokens, 1)
    var x_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n * hidden)
    var gamma_h = ctx.enqueue_create_host_buffer[DType.float32](
        experts * hidden
    )
    var restore_h = ctx.enqueue_create_host_buffer[DType.uint32](n)
    var expert_h = ctx.enqueue_create_host_buffer[DType.int32](n)
    var w_h = ctx.enqueue_create_host_buffer[DType.bfloat16](n)
    var inv_h = ctx.enqueue_create_host_buffer[DType.float32](n)
    var out_h = ctx.enqueue_create_host_buffer[DType.float32](t_rows * hidden)
    ctx.synchronize()
    seed(tokens)

    # Shape 0 has no local slot, 1 one, 2 all, 3 a mix with at least one of
    # each. Another device's slots name expert `experts` or more.
    for t in range(tokens):
        var shape = (t + 3) % 4
        for k in range(top_k):
            var s = t * top_k + k
            var local = shape == 2 or (shape == 1 and k == t % top_k)
            if shape == 3:
                local = k == 0 or (k != 1 and random_float64() < 0.5)
            var e = (t + k) % (experts - 1)
            expert_h[s] = Int32(e + Int(e >= empty_expert)) if local else Int32(
                experts + s % 3
            )
            restore_h[s] = UInt32((s * 7919 + tokens) % slots)
        if shape == 2 and t % 8 == 7:
            restore_h[t * top_k + 1] = restore_h[t * top_k]

    var read = List[Bool](length=n, fill=False)
    for s in range(slots):
        if Int(expert_h[s]) < experts:
            read[Int(restore_h[s])] = True
    for r in range(slots):
        var base = r * hidden
        if read[r]:
            rand(x_h.unsafe_ptr().unsafe_offset(base), hidden)
            for c in range(hidden):
                x_h[base + c] = (x_h[base + c] - 0.5) * 6.0
        else:
            for c in range(hidden):
                x_h[base + c] = nan[DType.bfloat16]()
    rand(gamma_h.unsafe_ptr(), experts * hidden)
    for i in range(experts * hidden):
        gamma_h[i] = 0.75 + 0.5 * gamma_h[i]
    for c in range(hidden):
        gamma_h[empty_expert * hidden + c] = nan[DType.float32]()
    var w_f = List[Float32](length=n, fill=0)
    rand(w_f.unsafe_ptr(), slots)
    for s in range(slots):
        w_h[s] = w_f[s].cast[DType.bfloat16]()
    for i in range(t_rows * hidden):
        out_h[i] = nan[DType.float32]()

    var x_d = ctx.enqueue_create_buffer[DType.bfloat16](n * hidden)
    var gamma_d = ctx.enqueue_create_buffer[DType.float32](experts * hidden)
    var restore_d = ctx.enqueue_create_buffer[DType.uint32](n)
    var expert_d = ctx.enqueue_create_buffer[DType.int32](n)
    var w_d = ctx.enqueue_create_buffer[DType.bfloat16](n)
    var inv_d = ctx.enqueue_create_buffer[DType.float32](n)
    var out_d = ctx.enqueue_create_buffer[DType.float32](t_rows * hidden)
    ctx.enqueue_copy(x_d, x_h)
    ctx.enqueue_copy(gamma_d, gamma_h)
    ctx.enqueue_copy(restore_d, restore_h)
    ctx.enqueue_copy(expert_d, expert_h)
    ctx.enqueue_copy(w_d, w_h)
    ctx.enqueue_copy(out_d, out_h)

    var x = TileTensor(x_d, row_major(slots, Idx[hidden])).as_imm()
    routed_rows_expert_rms_norm_finalize[poison=poison](
        TileTensor(out_d, row_major(tokens, Idx[hidden])),
        x,
        TileTensor(gamma_d, row_major(experts, Idx[hidden])).as_imm(),
        TileTensor(restore_d, row_major(slots)).as_imm(),
        TileTensor(expert_d, row_major(slots)).as_imm(),
        TileTensor(w_d, row_major(tokens, Idx[top_k])).as_imm(),
        eps,
        ctx,
    )
    reference_inv_rms[hidden](x, TileTensor(inv_d, row_major(slots)), ctx)
    ctx.enqueue_copy(out_h, out_d)
    ctx.enqueue_copy(inv_h, inv_d)
    ctx.synchronize()

    var bad = 0
    var acc = List[Float32](length=hidden, fill=0)
    for t in range(tokens):
        for c in range(hidden):
            acc[c] = 0
        for k in range(top_k):
            var s = t * top_k + k
            var e = Int(expert_h[s])
            var r = Int(restore_h[s])
            for c in range(hidden):
                var term = Float32(0)
                if e < experts:
                    var normed = (
                        x_h[r * hidden + c].cast[DType.float32]() * inv_h[r]
                    )
                    term = (normed * gamma_h[e * hidden + c]).cast[
                        DType.bfloat16
                    ]().cast[DType.float32]() * w_h[s].cast[DType.float32]()
                acc[c] += term
        for c in range(hidden):
            bad += Int(
                bitcast[DType.uint32](out_h[t * hidden + c])
                != bitcast[DType.uint32](acc[c])
            )
    print(
        "  poison ",
        poison,
        " hidden ",
        hidden,
        " tokens ",
        tokens,
        ": ",
        bad,
        " of ",
        tokens * hidden,
        " channels differ",
        sep="",
    )
    _ = x_d
    _ = gamma_d
    _ = restore_d
    _ = expert_d
    _ = w_d
    _ = inv_d
    _ = out_d
    return bad


def main() raises:
    with DeviceContext() as ctx:
        var failed = 0
        for tokens in [0, 1, 19, 147, 4737]:
            failed += Int(check[0](tokens, ctx) != 0)
        for tokens in [1, 19, 4737]:
            failed += Int(check[0, ragged_hidden](tokens, ctx) != 0)
        assert_true(failed == 0, String(failed, " cases failed"))
        # Only tokens that straddle the tier guard the launch shape (fault
        # 2): there the tokens alone would take another block size, and so
        # another sum order. A changed sum moves a bf16 round in few
        # channels, so the fewest (19) and the most (147) such tokens both
        # run. One token is the smallest case.
        comptime for poison in range(1, expert_norm_poisons + 1):
            var caught = 0
            for tokens in [1, 19, 147]:
                caught += Int(check[poison](tokens, ctx) != 0)
            assert_true(
                caught > 0, String("poison ", poison, ": no case failed")
            )
            print("poison", poison, "caught by", caught, "cases")
        print("All tests passed!")
