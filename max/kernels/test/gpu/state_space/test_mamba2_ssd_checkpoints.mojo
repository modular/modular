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

"""In-forward checkpoints of the Mamba-2 SSD scan, on every algorithm.

Each algorithm (the token-serial scan, the chunked scan on the row kernels,
sm100 on B200 and MI355's on gfx950, and on B200 the chunked scan on the
generic tensor-core kernels) runs prefill and
decode batches, and mixed verify batches under the row rule, through the
plain and the checkpoint launch. Bit for bit:
- a checkpoint changes no output and no other pool row;
- each checkpoint equals the final state of the same algorithm's launch cut
  at `t`;
- resuming from a checkpoint reproduces the long run's outputs and final
  state. The chunked scan resumes bit for bit from a checkpoint at a chunk
  end; one inside a chunk regroups the tokens after it, so there the resumed
  run is checked against the long run within the chunked scan's tolerance.
"""

from std.math import ceildiv, cos, exp, log, sqrt

from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from state_space.mamba2_checkpoints import Checkpoints
from state_space.mamba2_ssd_chunked import (
    CHUNK,
    mamba2_ssd_chunked_fwd_inplace_gpu,
)
from state_space.mamba2_ssd_scan import (
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split,
    ssd_scan_tile_channels,
    ssd_scan_tile_split,
)

comptime H = 8
comptime P = 64
comptime G = 2
comptime N = 128
comptime XW = H * P + 2 * G * N
"""A row of the conv output `[x | B | C]` the scan reads."""
comptime C = 2
comptime LAYERS = 3
comptime LAYER = 1
comptime SLOTS = 32
comptime STATE = H * P * N

comptime SERIAL = 0
comptime CHUNKED_ROWS = 1
comptime CHUNKED_GENERIC = 2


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
struct Seq(Copyable, Movable):
    """One sequence's tokens: conv output rows and `dt`."""

    var xbc: List[BFloat16]
    var dt: List[BFloat16]
    var length: Int


def make_seq(length: Int, mut rng: Rng) -> Seq:
    var xbc = List[BFloat16](capacity=length * XW)
    for _ in range(length * XW):
        xbc.append(rng.normal().cast[DType.bfloat16]())
    var dt = List[BFloat16](capacity=length * H)
    for _ in range(length * H):
        dt.append((rng.normal() - 1.0).cast[DType.bfloat16]())
    return Seq(xbc^, dt^, length)


@fieldwise_init
struct Row(Copyable, Movable):
    """One row of a launch: tokens `[start, start + length)` of a sequence."""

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


@fieldwise_init
struct Weights(Copyable, Movable):
    var A: List[BFloat16]
    var D: List[BFloat16]
    var dt_bias: List[BFloat16]


def run[
    ALGO: Int, ROW_RULE: Bool, CHECKPOINT: Bool, NC: Int = C
](
    ctx: DeviceContext,
    seqs: List[Seq],
    rows: List[Row],
    w: Weights,
    mut pool: List[Float32],
    num_draft_tokens: Int = 0,
) raises -> List[BFloat16]:
    """Runs one launch of `rows` on `pool`, in place; returns `y`."""
    var batch = len(rows)
    var total = 0
    for r in rows:
        total += r.length
    var T = max(total, 1)
    var h_xbc = ctx.enqueue_create_host_buffer[DType.bfloat16](T * XW)
    var h_dt = ctx.enqueue_create_host_buffer[DType.bfloat16](T * H)
    var h_qsl = ctx.enqueue_create_host_buffer[DType.int32](batch + 1)
    var h_his = ctx.enqueue_create_host_buffer[DType.bool](batch)
    var h_us = ctx.enqueue_create_host_buffer[DType.bool](batch)
    var h_slot = ctx.enqueue_create_host_buffer[DType.uint32](batch)
    var h_tok = ctx.enqueue_create_host_buffer[DType.int32](batch * NC)
    var h_rows = ctx.enqueue_create_host_buffer[DType.uint32](
        LAYERS * batch * NC
    )
    var h_pool = ctx.enqueue_create_host_buffer[DType.float32](SLOTS * STATE)
    var h_A = ctx.enqueue_create_host_buffer[DType.bfloat16](H)
    var h_D = ctx.enqueue_create_host_buffer[DType.bfloat16](H)
    var h_dtb = ctx.enqueue_create_host_buffer[DType.bfloat16](H)
    ctx.synchronize()
    var off = 0
    for b in range(batch):
        ref r = rows[b]
        ref s = seqs[r.seq]
        h_qsl[b] = Int32(off)
        h_his[b] = r.init
        h_us[b] = r.update
        h_slot[b] = UInt32(r.slot)
        for c in range(NC):
            h_tok[b * NC + c] = Int32(r.t(c))
        for l in range(LAYERS):
            # Other layers' rows name the row's own slot: a launch that read
            # the table at the wrong layer would overwrite its live state.
            var own = l != LAYER
            for c in range(NC):
                h_rows[(l * batch + b) * NC + c] = UInt32(
                    r.slot if own else r.ck(c)
                )
        for t in range(r.length):
            for k in range(XW):
                h_xbc[(off + t) * XW + k] = s.xbc[(r.start + t) * XW + k]
            for k in range(H):
                h_dt[(off + t) * H + k] = s.dt[(r.start + t) * H + k]
        off += r.length
    h_qsl[batch] = Int32(off)
    for i in range(SLOTS * STATE):
        h_pool[i] = pool[i]
    for i in range(H):
        h_A[i] = w.A[i]
        h_D[i] = w.D[i]
        h_dtb[i] = w.dt_bias[i]

    var d_xbc = ctx.enqueue_create_buffer[DType.bfloat16](T * XW)
    var d_dt = ctx.enqueue_create_buffer[DType.bfloat16](T * H)
    var d_qsl = ctx.enqueue_create_buffer[DType.int32](batch + 1)
    var d_his = ctx.enqueue_create_buffer[DType.bool](batch)
    var d_us = ctx.enqueue_create_buffer[DType.bool](batch)
    var d_slot = ctx.enqueue_create_buffer[DType.uint32](batch)
    var d_tok = ctx.enqueue_create_buffer[DType.int32](batch * NC)
    var d_rows = ctx.enqueue_create_buffer[DType.uint32](LAYERS * batch * NC)
    var d_pool = ctx.enqueue_create_buffer[DType.float32](SLOTS * STATE)
    var d_A = ctx.enqueue_create_buffer[DType.bfloat16](H)
    var d_D = ctx.enqueue_create_buffer[DType.bfloat16](H)
    var d_dtb = ctx.enqueue_create_buffer[DType.bfloat16](H)
    var d_y = ctx.enqueue_create_buffer[DType.bfloat16](T * H * P)
    ctx.enqueue_copy(d_xbc, h_xbc)
    ctx.enqueue_copy(d_dt, h_dt)
    ctx.enqueue_copy(d_qsl, h_qsl)
    ctx.enqueue_copy(d_his, h_his)
    ctx.enqueue_copy(d_us, h_us)
    ctx.enqueue_copy(d_slot, h_slot)
    ctx.enqueue_copy(d_tok, h_tok)
    ctx.enqueue_copy(d_rows, h_rows)
    ctx.enqueue_copy(d_pool, h_pool)
    ctx.enqueue_copy(d_A, h_A)
    ctx.enqueue_copy(d_D, h_D)
    ctx.enqueue_copy(d_dtb, h_dtb)
    ctx.enqueue_memset(d_y, BFloat16(0))

    var dt_t = TileTensor(d_dt, row_major(T, H))
    var A_t = TileTensor(d_A, row_major(H))
    var D_t = TileTensor(d_D, row_major(H))
    var dtb_t = TileTensor(d_dtb, row_major(H))
    var y_t = TileTensor(d_y, row_major(T, H, P))
    var pool_t = TileTensor(d_pool, row_major(SLOTS, H, P, N))
    var qsl_t = TileTensor(d_qsl, row_major(batch + 1))
    var his_t = TileTensor(d_his, row_major(batch))
    var us_t = TileTensor(d_us, row_major(batch))
    var slot_t = TileTensor(d_slot, row_major(batch))

    # x, B and C are column slices of the one conv output, read through its
    # address so the three readers do not alias one buffer.
    var xbc_addr = Int(d_xbc.unsafe_ptr())

    @always_inline
    def xbc_at[
        width: Int
    ](addr: Int, t: Int, k: Int) -> SIMD[DType.bfloat16, width]:
        return (
            Pointer[BFloat16, ImmUnsafeUntrackedOrigin](
                unsafe_from_address=addr
            )
            .unsafe_offset(t * XW + k)
            .unsafe_load[width=width, alignment=2](0)
        )

    def x_fn[
        width: Int, alignment: Int
    ](t: Int, h: Int, p: Int) {var xbc_addr} -> SIMD[DType.bfloat16, width]:
        return xbc_at[width](xbc_addr, t, h * P + p)

    def dt_fn[
        width: Int, alignment: Int
    ](t: Int, h: Int) {var dt_t} -> SIMD[DType.bfloat16, width]:
        return dt_t.load[width=width, alignment=alignment * 2]((t, h))

    def b_fn[
        width: Int, alignment: Int
    ](t: Int, g: Int, n: Int) {var xbc_addr} -> SIMD[DType.bfloat16, width]:
        return xbc_at[width](xbc_addr, t, H * P + g * N + n)

    def c_fn[
        width: Int, alignment: Int
    ](t: Int, g: Int, n: Int) {var xbc_addr} -> SIMD[DType.bfloat16, width]:
        return xbc_at[width](xbc_addr, t, H * P + G * N + g * N + n)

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

    def serial[SKIP: Bool]() raises {imm}:
        var has_prefill = total > batch
        comptime for mode in range(2):
            comptime prefill = mode == 1
            comptime SPLIT = ssd_scan_tile_split(
                N,
                prefill,
                ctx.target.is_nvidia_gpu(),
                ctx.target.is_amd_gpu(),
            )
            comptime CH = ssd_scan_tile_channels(
                N,
                prefill,
                ctx.target.is_nvidia_gpu(),
                ctx.target.is_amd_gpu(),
            )
            comptime ROWS = 128 // SPLIT
            if has_prefill == prefill:
                comptime kernel = mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split[
                    DType.bfloat16,
                    DType.float32,
                    N,
                    SPLIT,
                    A_t.LayoutType,
                    D_t.LayoutType,
                    dtb_t.LayoutType,
                    y_t.LayoutType,
                    pool_t.LayoutType,
                    qsl_t.LayoutType,
                    his_t.LayoutType,
                    us_t.LayoutType,
                    y_t.Engine,
                    type_of(x_fn),
                    type_of(dt_fn),
                    type_of(b_fn),
                    type_of(c_fn),
                    type_of(slot_fn),
                    True,
                    prefill,
                    CH_PER_THREAD=CH,
                    ROW_RULE=ROW_RULE,
                    SKIP_LONG_ROWS=SKIP,
                    CHECKPOINT=CHECKPOINT and not SKIP,
                ]
                ctx.enqueue_function[kernel](
                    Int32(G),
                    Int32(num_draft_tokens),
                    A_t,
                    D_t,
                    dtb_t,
                    y_t,
                    pool_t,
                    qsl_t,
                    his_t,
                    us_t,
                    Int32(checkpoints.slots),
                    Int32(checkpoints.layer),
                    Int64(checkpoints.tokens_addr),
                    Int64(checkpoints.rows_addr),
                    host_args=(x_fn, dt_fn, b_fn, c_fn, slot_fn),
                    grid_dim=(ceildiv(P, ROWS * CH), H, batch),
                    block_dim=(SPLIT, ROWS, 1),
                )

    comptime if ALGO == SERIAL:
        serial[False]()
    else:
        var base = Int(d_xbc.unsafe_ptr())
        # The row path: sm100 kernels on B200, the MI355 kernels on gfx950.
        var rows_path = ALGO == CHUNKED_ROWS
        mamba2_ssd_chunked_fwd_inplace_gpu[
            N, dt_softplus=True, ROW_RULE=ROW_RULE, CHECKPOINT=CHECKPOINT
        ](
            ctx,
            total,
            batch,
            G,
            A_t,
            D_t,
            dtb_t,
            y_t,
            pool_t,
            qsl_t,
            his_t,
            us_t,
            x_fn,
            dt_fn,
            b_fn,
            c_fn,
            slot_fn,
            x_addr=base if rows_path else 0,
            x_ld=XW,
            b_addr=base + 2 * H * P if rows_path else 0,
            c_addr=base + 2 * (H * P + G * N) if rows_path else 0,
            bc_ld=XW,
            num_draft_tokens=num_draft_tokens,
            checkpoints=checkpoints,
        )
        comptime if ROW_RULE:
            # As the op does: the verify rows take the plain serial scan.
            serial[True]()

    var h_y = ctx.enqueue_create_host_buffer[DType.bfloat16](T * H * P)
    ctx.enqueue_copy(h_y, d_y)
    ctx.enqueue_copy(h_pool, d_pool)
    ctx.synchronize()
    for i in range(SLOTS * STATE):
        pool[i] = h_pool[i]
    var y = List[BFloat16](capacity=total * H * P)
    for i in range(total * H * P):
        y.append(h_y[i])
    _ = d_xbc^
    _ = d_dt^
    _ = d_tok^
    _ = d_rows^
    return y^


def same_bits(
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
                ": output differs at ",
                i,
                ": ",
                a[a_off + i],
                " vs ",
                b[b_off + i],
            )


def same_row(
    what: String, a: List[Float32], ra: Int, b: List[Float32], rb: Int
) raises:
    for i in range(STATE):
        if a[ra * STATE + i].to_bits() != b[rb * STATE + i].to_bits():
            raise Error(
                what,
                ": state differs at ",
                i,
                ": ",
                a[ra * STATE + i],
                " vs ",
                b[rb * STATE + i],
            )


def close_bits(
    what: String,
    a: List[BFloat16],
    a_off: Int,
    b: List[BFloat16],
    b_off: Int,
    n: Int,
) raises -> Float32:
    """Checks outputs within the chunked scan's tolerance; returns the max
    absolute difference."""
    var top = Float32(0)
    for i in range(n):
        top = max(top, abs(Float32(a[a_off + i])))
    var worst = Float32(0)
    for i in range(n):
        var d = abs(Float32(a[a_off + i]) - Float32(b[b_off + i]))
        worst = max(worst, d)
        if d > 0.03 * abs(Float32(a[a_off + i])) + 0.01 * top:
            raise Error(what, ": output off at ", i, " by ", d)
    return worst


def close_row(
    what: String, a: List[Float32], ra: Int, b: List[Float32], rb: Int
) raises -> Float32:
    var top = Float32(0)
    for i in range(STATE):
        top = max(top, abs(a[ra * STATE + i]))
    var worst = Float32(0)
    for i in range(STATE):
        var d = abs(a[ra * STATE + i] - b[rb * STATE + i])
        worst = max(worst, d)
        if d > 0.03 * abs(a[ra * STATE + i]) + 0.01 * top:
            raise Error(what, ": state off at ", i, " by ", d)
    return worst


def check[
    ALGO: Int, ROW_RULE: Bool, NC: Int = C
](
    ctx: DeviceContext,
    name: String,
    seqs: List[Seq],
    rows: List[Row],
    w: Weights,
    init_pool: List[Float32],
    num_draft_tokens: Int = 0,
) raises:
    """Runs `rows` plain and with checkpoints and checks the contract."""
    var plain_pool = init_pool.copy()
    var plain_y = run[ALGO, ROW_RULE, False, NC](
        ctx, seqs, rows, w, plain_pool, num_draft_tokens
    )
    var ck_pool = init_pool.copy()
    var ck_y = run[ALGO, ROW_RULE, True, NC](
        ctx, seqs, rows, w, ck_pool, num_draft_tokens
    )
    # 1. No output and no pool row other than the checkpoints changes.
    same_bits(name + " ckpt vs plain", plain_y, 0, ck_y, 0, len(plain_y))
    var is_ckpt = List[Bool](length=SLOTS, fill=False)
    for r in rows:
        for c in range(NC):
            if r.t(c) > 0:
                is_ckpt[r.ck(c)] = True
    for s in range(SLOTS):
        if is_ckpt[s]:
            continue
        same_row(name + " pool row " + String(s), plain_pool, s, ck_pool, s)

    var off = 0
    var checked = 0
    var worst = Float32(0)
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
            # 2. The checkpoint is the final state of a launch cut at `t`.
            var cut_pool = init_pool.copy()
            var cut = List[Row]()
            cut.append(row(r.seq, r.start, t, r.slot, r.init))
            _ = run[ALGO, False, False](ctx, seqs, cut, w, cut_pool)
            same_row(what + " cut", cut_pool, r.slot, ck_pool, ck_row)
            # 3. Resuming from it reproduces the long run.
            comptime if not ROW_RULE:
                var res_pool = ck_pool.copy()
                var res = List[Row]()
                res.append(row(r.seq, r.start + t, real - t, ck_row, True))
                var res_y = run[ALGO, False, False](ctx, seqs, res, w, res_pool)
                var exact = ALGO == SERIAL or t % CHUNK == 0
                if exact:
                    same_bits(
                        what + " resume",
                        ck_y,
                        (off + t) * H * P,
                        res_y,
                        0,
                        (real - t) * H * P,
                    )
                    same_row(
                        what + " resume final",
                        ck_pool,
                        r.slot,
                        res_pool,
                        ck_row,
                    )
                else:
                    worst = max(
                        worst,
                        close_bits(
                            what + " resume",
                            ck_y,
                            (off + t) * H * P,
                            res_y,
                            0,
                            (real - t) * H * P,
                        ),
                    )
                    worst = max(
                        worst,
                        close_row(
                            what + " resume final",
                            ck_pool,
                            r.slot,
                            res_pool,
                            ck_row,
                        ),
                    )
        off += r.length
    print(
        name,
        ": ",
        checked,
        " checkpoints bit-exact vs cut; max |resume - long| inside a chunk = ",
        worst,
        sep="",
    )


def suite[ALGO: Int](ctx: DeviceContext, label: String) raises:
    var rng = Rng(7 + ALGO)
    var seqs = List[Seq]()
    for n in [700, 300, 1, 513, 260, 40, 1100, 8]:
        seqs.append(make_seq(n, rng))
    var A = List[BFloat16]()
    var D = List[BFloat16]()
    var dtb = List[BFloat16]()
    for _ in range(H):
        A.append((-(0.5 + 4.0 * rng.uniform())).cast[DType.bfloat16]())
        D.append(rng.normal().cast[DType.bfloat16]())
        dtb.append((0.5 * rng.normal()).cast[DType.bfloat16]())
    var w = Weights(A^, D^, dtb^)
    var pool = List[Float32](capacity=SLOTS * STATE)
    for _ in range(SLOTS * STATE):
        pool.append(0.3 * rng.normal())

    # Prefill rows beside a decode row: checkpoints at chunk ends, inside
    # chunks, at token 1, one and two per row, a row with none.
    var mixed = List[Row]()
    mixed.append(row(0, 0, 700, 0, True, t0=256, t1=640, row0=10, row1=11))
    mixed.append(row(1, 0, 300, 1, False, t0=100, row0=12))
    mixed.append(row(2, 0, 1, 2, True))
    mixed.append(row(3, 0, 513, 3, True, t0=1, t1=512, row0=13, row1=14))
    mixed.append(row(4, 0, 260, 4, True))
    mixed.append(row(5, 0, 40, 5, True, t0=8, t1=33, row0=15, row1=16))
    check[ALGO, False](ctx, label + " prefill+decode", seqs, mixed, w, pool)

    # A row resuming mid-sequence, as a follow-up turn does from a tail.
    var resumed = List[Row]()
    resumed.append(row(6, 300, 800, 6, True, t0=212, t1=724, row0=17, row1=18))
    resumed.append(row(7, 0, 8, 7, True, t0=3, row0=19))
    check[ALGO, False](ctx, label + " resumed", seqs, resumed, w, pool)

    # A mixed verify batch: prefill rows with K placeholder drafts beside
    # verify rows of K + 1, which take no checkpoint.
    comptime K = 3
    var verify = List[Row]()
    verify.append(
        row(0, 0, 303, 0, True, False, t0=100, t1=256, row0=10, row1=11)
    )
    verify.append(row(1, 0, K + 1, 1, True, False))
    verify.append(
        row(6, 0, 513 + K, 3, True, False, t0=256, t1=400, row0=12, row1=13)
    )
    verify.append(row(5, 0, K + 1, 5, True, False))
    check[ALGO, True](ctx, label + " verify", seqs, verify, w, pool, K)

    # One slot, and three: the tables' generic layout and the late check
    # that loads the tokens itself. Three checkpoints in one chunk, then
    # three adjacent ones inside one 8-token stage.
    var one = List[Row]()
    one.append(row(0, 0, 700, 0, True, t0=640, row0=10))
    one.append(row(2, 0, 1, 2, True))
    one.append(row(5, 0, 40, 5, True, t0=17, row0=15))
    check[ALGO, False, 1](ctx, label + " C=1", seqs, one, w, pool)
    var three = List[Row]()
    three.append(
        row(
            0,
            0,
            700,
            0,
            True,
            t0=100,
            t1=200,
            t2=256,
            row0=10,
            row1=11,
            row2=12,
        )
    )
    three.append(row(2, 0, 1, 2, True))
    three.append(
        row(6, 300, 800, 6, True, t0=5, t1=6, t2=7, row0=13, row1=14, row2=15)
    )
    three.append(
        row(5, 0, 40, 5, True, t0=8, t1=9, t2=33, row0=16, row1=17, row2=18)
    )
    check[ALGO, False, 3](ctx, label + " C=3", seqs, three, w, pool)


def main() raises:
    var ctx = DeviceContext()
    comptime if ctx.target.is_amd_gpu["gfx950"]():
        # The chunked scan's only path on AMD is the MI355 kernels.
        suite[SERIAL](ctx, "serial")
        suite[CHUNKED_ROWS](ctx, "chunked mi355")
    else:
        if ctx.device().get_name() != "NVIDIA B200":
            print("skipped: the chunked SSD kernels run on B200 and MI355")
            return
        suite[SERIAL](ctx, "serial")
        suite[CHUNKED_ROWS](ctx, "chunked sm100")
        suite[CHUNKED_GENERIC](ctx, "chunked generic")
    print("MAMBA2_SSD_CHECKPOINTS ALL OK")
