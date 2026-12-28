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

"""In-forward checkpoints of the varlen causal conv1d (Nemotron-H's width 4,
channels last, SiLU, bf16 window pool).

Prefill and decode batches, decode-only batches and mixed verify batches under
the row rule run through the plain and the checkpoint launch. Bit for bit: a
checkpoint changes no output and no other pool row; each checkpoint is the
window of the launch cut at `t`; resuming from it reproduces the long run's
outputs and final window.
"""

from std.math import cos, log, sqrt

from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from state_space.mamba2_checkpoints import Checkpoints
from state_space.varlen_causal_conv1d import causal_conv1d_varlen_fwd_gpu

comptime DIM = 256
comptime WIDTH = 4
comptime W1 = WIDTH - 1
comptime C = 2
comptime LAYERS = 3
comptime LAYER = 2
comptime SLOTS = 32
comptime STATE = DIM * W1


struct Rng:
    var s: UInt64

    def __init__(out self, seed: Int):
        self.s = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    def next(mut self) -> UInt64:
        self.s += 0x9E3779B97F4A7C15
        var z = self.s
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def uniform(mut self) -> Float32:
        return Float32(self.next() >> 40) * Float32(1.0 / 16777216.0)

    def normal(mut self) -> Float32:
        var u1 = max(self.uniform(), Float32(1e-7))
        var u2 = self.uniform()
        return sqrt(-2.0 * log(u1)) * cos(Float32(6.283185307179586) * u2)


@fieldwise_init
struct Row(Copyable, Movable):
    var seq: Int
    var start: Int
    var length: Int
    var slot: Int
    var init: Bool
    var update: Bool
    var t0: Int
    var t1: Int
    var t2: Int
    var row0: Int
    var row1: Int
    var row2: Int

    def t(self, c: Int) -> Int:
        """The `t` of slot `c`, -1 for none."""
        return self.t0 if c == 0 else (self.t1 if c == 1 else self.t2)

    def ck(self, c: Int) -> Int:
        """The pool row that takes slot `c`."""
        return self.row0 if c == 0 else (self.row1 if c == 1 else self.row2)


def row(
    seq: Int,
    start: Int,
    length: Int,
    slot: Int,
    init: Bool,
    update: Bool = True,
    t0: Int = -1,
    t1: Int = -1,
    t2: Int = -1,
    row0: Int = 0,
    row1: Int = 0,
    row2: Int = 0,
) -> Row:
    return Row(
        seq, start, length, slot, init, update, t0, t1, t2, row0, row1, row2
    )


def run[
    ROW_RULE: Bool, CHECKPOINT: Bool, NC: Int = C
](
    ctx: DeviceContext,
    seqs: List[List[BFloat16]],
    rows: List[Row],
    weight: List[BFloat16],
    bias: List[BFloat16],
    mut pool: List[BFloat16],
    num_draft_tokens: Int = 0,
) raises -> List[BFloat16]:
    """Runs one launch of `rows` on `pool`, in place; returns the output."""
    var batch = len(rows)
    var total = 0
    for r in rows:
        total += r.length
    var T = max(total, 1)
    var h_x = ctx.enqueue_create_host_buffer[DType.bfloat16](T * DIM)
    var h_qsl = ctx.enqueue_create_host_buffer[DType.int32](batch + 1)
    var h_his = ctx.enqueue_create_host_buffer[DType.bool](batch)
    var h_us = ctx.enqueue_create_host_buffer[DType.bool](batch)
    var h_slot = ctx.enqueue_create_host_buffer[DType.uint32](batch)
    var h_tok = ctx.enqueue_create_host_buffer[DType.int32](batch * NC)
    var h_rows = ctx.enqueue_create_host_buffer[DType.uint32](
        LAYERS * batch * NC
    )
    var h_pool = ctx.enqueue_create_host_buffer[DType.bfloat16](SLOTS * STATE)
    var h_w = ctx.enqueue_create_host_buffer[DType.bfloat16](DIM * WIDTH)
    var h_b = ctx.enqueue_create_host_buffer[DType.bfloat16](DIM)
    ctx.synchronize()
    var off = 0
    for b in range(batch):
        ref r = rows[b]
        h_qsl[b] = Int32(off)
        h_his[b] = r.init
        h_us[b] = r.update
        h_slot[b] = UInt32(r.slot)
        for c in range(NC):
            h_tok[b * NC + c] = Int32(r.t(c))
        for l in range(LAYERS):
            var own = l != LAYER
            for c in range(NC):
                h_rows[(l * batch + b) * NC + c] = UInt32(
                    r.slot if own else r.ck(c)
                )
        for t in range(r.length):
            for k in range(DIM):
                h_x[(off + t) * DIM + k] = seqs[r.seq][(r.start + t) * DIM + k]
        off += r.length
    h_qsl[batch] = Int32(off)
    for i in range(SLOTS * STATE):
        h_pool[i] = pool[i]
    for i in range(DIM * WIDTH):
        h_w[i] = weight[i]
    for i in range(DIM):
        h_b[i] = bias[i]

    var d_x = ctx.enqueue_create_buffer[DType.bfloat16](T * DIM)
    var d_qsl = ctx.enqueue_create_buffer[DType.int32](batch + 1)
    var d_his = ctx.enqueue_create_buffer[DType.bool](batch)
    var d_us = ctx.enqueue_create_buffer[DType.bool](batch)
    var d_slot = ctx.enqueue_create_buffer[DType.uint32](batch)
    var d_tok = ctx.enqueue_create_buffer[DType.int32](batch * NC)
    var d_rows = ctx.enqueue_create_buffer[DType.uint32](LAYERS * batch * NC)
    var d_pool = ctx.enqueue_create_buffer[DType.bfloat16](SLOTS * STATE)
    var d_w = ctx.enqueue_create_buffer[DType.bfloat16](DIM * WIDTH)
    var d_b = ctx.enqueue_create_buffer[DType.bfloat16](DIM)
    var d_out = ctx.enqueue_create_buffer[DType.bfloat16](T * DIM)
    ctx.enqueue_copy(d_x, h_x)
    ctx.enqueue_copy(d_qsl, h_qsl)
    ctx.enqueue_copy(d_his, h_his)
    ctx.enqueue_copy(d_us, h_us)
    ctx.enqueue_copy(d_slot, h_slot)
    ctx.enqueue_copy(d_tok, h_tok)
    ctx.enqueue_copy(d_rows, h_rows)
    ctx.enqueue_copy(d_pool, h_pool)
    ctx.enqueue_copy(d_w, h_w)
    ctx.enqueue_copy(d_b, h_b)
    ctx.enqueue_memset(d_out, BFloat16(0))

    var x_t = TileTensor(d_x, row_major(T, DIM))
    var w_t = TileTensor(d_w, row_major(DIM, WIDTH))
    var b_t = TileTensor(d_b, row_major(DIM))
    var qsl_t = TileTensor(d_qsl, row_major(batch + 1))
    var his_t = TileTensor(d_his, row_major(batch))
    var us_t = TileTensor(d_us, row_major(batch))
    var slot_t = TileTensor(d_slot, row_major(batch))
    var pool_t = TileTensor(d_pool, row_major(SLOTS, DIM, W1))
    var out_t = TileTensor(d_out, row_major(T, DIM))

    def x_fn[
        width: Int, alignment: Int
    ](i: Int, j: Int) {var x_t} -> SIMD[DType.bfloat16, width]:
        return x_t.load[width=width]((i, j))

    def slot_fn[
        width: Int, alignment: Int
    ](b: Int) {var slot_t} -> SIMD[DType.uint32, width]:
        return slot_t.load[width=width]((b,))

    var checkpoints = Checkpoints.none()
    comptime if CHECKPOINT:
        checkpoints = Checkpoints(
            NC,
            LAYER,
            batch,
            Int(d_tok.unsafe_ptr()),
            Int(d_rows.unsafe_ptr()),
        )
    causal_conv1d_varlen_fwd_gpu[
        WIDTH,
        silu_activation=True,
        channels_last=True,
        ROW_RULE=ROW_RULE,
        CHECKPOINT=CHECKPOINT,
    ](
        w_t,
        b_t,
        qsl_t,
        his_t,
        us_t,
        pool_t,
        out_t,
        Int(x_t.unsafe_ptr()),
        DIM,
        x_fn,
        slot_fn,
        ctx,
        num_draft_tokens=num_draft_tokens,
        checkpoints=checkpoints,
    )

    var h_out = ctx.enqueue_create_host_buffer[DType.bfloat16](T * DIM)
    ctx.enqueue_copy(h_out, d_out)
    ctx.enqueue_copy(h_pool, d_pool)
    ctx.synchronize()
    for i in range(SLOTS * STATE):
        pool[i] = h_pool[i]
    var out = List[BFloat16](capacity=total * DIM)
    for i in range(total * DIM):
        out.append(h_out[i])
    _ = d_x^
    _ = d_tok^
    _ = d_rows^
    return out^


def same(
    what: String,
    a: List[BFloat16],
    a_off: Int,
    b: List[BFloat16],
    b_off: Int,
    n: Int,
) raises:
    for i in range(n):
        if a[a_off + i].to_bits() != b[b_off + i].to_bits():
            raise Error(
                what,
                ": differs at ",
                i,
                ": ",
                a[a_off + i],
                " vs ",
                b[b_off + i],
            )


def check[
    ROW_RULE: Bool, NC: Int = C
](
    ctx: DeviceContext,
    name: String,
    seqs: List[List[BFloat16]],
    rows: List[Row],
    weight: List[BFloat16],
    bias: List[BFloat16],
    init_pool: List[BFloat16],
    num_draft_tokens: Int = 0,
) raises:
    var plain_pool = init_pool.copy()
    var plain = run[ROW_RULE, False, NC](
        ctx, seqs, rows, weight, bias, plain_pool, num_draft_tokens
    )
    var ck_pool = init_pool.copy()
    var ck = run[ROW_RULE, True, NC](
        ctx, seqs, rows, weight, bias, ck_pool, num_draft_tokens
    )
    same(name + " ckpt vs plain output", plain, 0, ck, 0, len(plain))
    var is_ckpt = List[Bool](length=SLOTS, fill=False)
    for r in rows:
        for c in range(NC):
            if r.t(c) > 0:
                is_ckpt[r.ck(c)] = True
    for s in range(SLOTS):
        if not is_ckpt[s]:
            same(
                name + " pool row " + String(s),
                plain_pool,
                s * STATE,
                ck_pool,
                s * STATE,
                STATE,
            )
    var off = 0
    var checked = 0
    for r in rows:
        var real = r.length
        comptime if ROW_RULE:
            if r.length > num_draft_tokens + 1:
                real = r.length - num_draft_tokens
        for c in range(NC):
            var t = r.t(c)
            var ck_row = r.ck(c)
            if t <= 0:
                continue
            checked += 1
            var what = String(name, " row@", off, " t=", t)
            var cut_pool = init_pool.copy()
            var cut = List[Row]()
            cut.append(row(r.seq, r.start, t, r.slot, r.init))
            _ = run[False, False](ctx, seqs, cut, weight, bias, cut_pool)
            same(
                what + " cut",
                cut_pool,
                r.slot * STATE,
                ck_pool,
                ck_row * STATE,
                STATE,
            )
            comptime if not ROW_RULE:
                var res_pool = ck_pool.copy()
                var res = List[Row]()
                res.append(row(r.seq, r.start + t, real - t, ck_row, True))
                var res_out = run[False, False](
                    ctx, seqs, res, weight, bias, res_pool
                )
                same(
                    what + " resume",
                    ck,
                    (off + t) * DIM,
                    res_out,
                    0,
                    (real - t) * DIM,
                )
                same(
                    what + " resume final",
                    ck_pool,
                    r.slot * STATE,
                    res_pool,
                    ck_row * STATE,
                    STATE,
                )
        off += r.length
    print(name, ": ", checked, " checkpoints bit-exact", sep="")


def main() raises:
    var ctx = DeviceContext()
    var rng = Rng(11)
    var seqs = List[List[BFloat16]]()
    for n in [200, 70, 1, 9, 600, 5]:
        var s = List[BFloat16](capacity=n * DIM)
        for _ in range(n * DIM):
            s.append(rng.normal().cast[DType.bfloat16]())
        seqs.append(s^)
    var weight = List[BFloat16]()
    for _ in range(DIM * WIDTH):
        weight.append((0.5 * rng.normal()).cast[DType.bfloat16]())
    var bias = List[BFloat16]()
    for _ in range(DIM):
        bias.append((0.1 * rng.normal()).cast[DType.bfloat16]())
    var pool = List[BFloat16]()
    for _ in range(SLOTS * STATE):
        pool.append(rng.normal().cast[DType.bfloat16]())

    # Checkpoints before the window fills (t = 1, 2), from the stored window
    # or zeros, across the 64-token tiles, one and two per row.
    var mixed = List[Row]()
    mixed.append(row(0, 0, 200, 0, True, t0=1, t1=130, row0=10, row1=11))
    mixed.append(row(1, 0, 70, 1, False, t0=2, t1=64, row0=12, row1=13))
    mixed.append(row(2, 0, 1, 2, True))
    mixed.append(row(3, 0, 9, 3, True, t0=3, row0=14))
    mixed.append(row(4, 100, 500, 4, True, t0=128, t1=499, row0=15, row1=16))
    check[False](ctx, "prefill+decode", seqs, mixed, weight, bias, pool)

    # A decode-only launch through the checkpoint op asks for none.
    var decode = List[Row]()
    for b in range(4):
        decode.append(row(2 if b % 2 == 0 else 5, 0, 1, b, True))
    check[False](ctx, "decode", seqs, decode, weight, bias, pool)

    # A mixed verify batch: prefill rows with K placeholder drafts beside
    # verify rows of K + 1, which take no checkpoint.
    comptime K = 3
    var verify = List[Row]()
    verify.append(
        row(0, 0, 150 + K, 0, True, False, t0=2, t1=149, row0=10, row1=11)
    )
    verify.append(row(5, 0, K + 1, 1, True, False))
    verify.append(row(4, 0, 300 + K, 2, False, False, t0=200, row0=12))
    check[True](ctx, "verify", seqs, verify, weight, bias, pool, K)

    # One slot, and three, among them adjacent ones and one before the
    # window fills: the generic layout and the late check that loads the
    # tokens itself.
    var one = List[Row]()
    one.append(row(0, 0, 200, 0, True, t0=130, row0=10))
    one.append(row(2, 0, 1, 2, True))
    one.append(row(3, 0, 9, 3, True, t0=1, row0=14))
    check[False, 1](ctx, "C=1", seqs, one, weight, bias, pool)
    var three = List[Row]()
    three.append(
        row(0, 0, 200, 0, True, t0=1, t1=2, t2=130, row0=10, row1=11, row2=12)
    )
    three.append(row(2, 0, 1, 2, True))
    three.append(
        row(
            4,
            100,
            500,
            4,
            True,
            t0=63,
            t1=64,
            t2=65,
            row0=13,
            row1=14,
            row2=15,
        )
    )
    check[False, 3](ctx, "C=3", seqs, three, weight, bias, pool)
    print("VARLEN_CONV1D_CHECKPOINTS ALL OK")
