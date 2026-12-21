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
"""In-forward checkpoints of `short_conv_ring` and Inkling's fused prologue.

Each batch runs twice, through the plain op and through its checkpoint form
with a `[batch, 2]` request table. A checkpoint changes no output, no cache
entry and no ring slot but its own, bit for bit. Then each checkpoint is
graded against a cut run, the row's first `t` tokens alone from the same
ring: every entry of a position at or after zero matches it, and every other
entry keeps the fresh slot's contents. And hit == cold: a run resumed from
the checkpoint over the rest of the row reproduces the long run's outputs
and cache entries past `t` and its final ring, bit for bit.

The batches mix decode rows, verify rows, empty rows and prompt chunks
shorter and longer than the ring, from position zero and from deep in a
sequence. Some rings hold a rejected draft's entries past the chunk start,
as a verify leaves them; a checkpoint copies those as a cut forward would.
"""

from std.math import ceildiv
from std.testing import assert_true

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.short_conv_ring import (
    ConvRingCheckpoints,
    fused_qk_rms_norm_short_conv_ragged_paged,
    short_conv_ring,
)

comptime DT = DType.bfloat16
comptime W = 4
"""Conv taps."""
comptime R = 6
"""Ring length: `W - 1` plus a rollback of three draft tokens."""
comptime S = 2
"""Checkpoint slots per row."""
comptime LAYERS = 2
comptime LAYER = 1
"""The slot-table row the launches read."""
comptime FRESH = Float32(-777.0)
"""What a slot no forward wrote holds."""

comptime CH = 64
"""`short_conv_ring`'s channels."""

comptime QH = 4
comptime KVH = 2
comptime HD = 64
comptime KV = KVH * HD
"""The fused prologue's K (and V) width."""
comptime QKVR = QH * HD + 2 * KV + 16
"""`qkvr`'s columns: Q, K, V, then 16 the op ignores."""
comptime PAGE = 16
comptime MAX_PAGES = 32


def _val(seq: Int, pos: Int, ch: Int) -> Float32:
    """A deterministic, bf16-exact input for `seq`'s token at `pos`."""
    var h = (
        UInt64(seq) * 1000003 + UInt64(pos) * 7919 + UInt64(ch) * 104729 + 12345
    )
    h ^= h >> 13
    h *= 0x9E3779B97F4A7C15
    h ^= h >> 29
    var u = Float64(Int(h & 0xFFFF)) / 65535.0
    return Float32(u * 2.0 - 1.0).cast[DType.bfloat16]().cast[DType.float32]()


def _in[
    dtype: DType
](ptr: MutPointer[Scalar[dtype], _]) -> ImmPointer[
    Scalar[dtype], ImmUnsafeUntrackedOrigin
]:
    return ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()


def _mut[
    dtype: DType
](ptr: MutPointer[Scalar[dtype], _]) -> MutPointer[
    Scalar[dtype], MutUnsafeUntrackedOrigin
]:
    return ptr.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def _ring_position(end: Int, j: Int) -> Int:
    """The position entry `j` holds in a ring whose last input is at
    `end - 1`."""
    var base = end - R
    return base + ((j - base) % R + R) % R


struct _Batch(Copyable, Movable):
    """One launch's rows: the sequence each reads, its chunk's first
    position and length, its live ring slot, and its checkpoint requests
    and slots, `[rows, S]` row-major."""

    var seqs: List[Int]
    var starts: List[Int]
    var lens: List[Int]
    var slots: List[Int]
    var ck_tokens: List[Int]
    var ck_slots: List[Int]

    def __init__(out self):
        self.seqs = List[Int]()
        self.starts = List[Int]()
        self.lens = List[Int]()
        self.slots = List[Int]()
        self.ck_tokens = List[Int]()
        self.ck_slots = List[Int]()

    def add(
        mut self, seq: Int, start: Int, length: Int, slot: Int, t0: Int, t1: Int
    ):
        self.seqs.append(seq)
        self.starts.append(start)
        self.lens.append(length)
        self.slots.append(slot)
        self.ck_tokens.append(t0)
        self.ck_tokens.append(t1)
        self.ck_slots.append(0)
        self.ck_slots.append(0)

    def rows(self) -> Int:
        return len(self.starts)

    def total(self) -> Int:
        var n = 0
        for x in self.lens:
            n += x
        return n

    def first_token(self, b: Int) -> Int:
        var n = 0
        for i in range(b):
            n += self.lens[i]
        return n


def _fill_ring(
    mut pool: List[Float32],
    slot: Int,
    channels: Int,
    seq: Int,
    start: Int,
    stale: Int,
):
    """Writes `slot` as the forward that ended at `start` left it, then
    `stale` rejected drafts past it, as a verify writes them."""
    for p in range(max(0, start - R), start + stale):
        var s = seq if p < start else seq + 5000
        for ch in range(channels):
            pool[(slot * R + p % R) * channels + ch] = _val(s, p, ch)


# ===-----------------------------------------------------------------------===#
# short_conv_ring
# ===-----------------------------------------------------------------------===#


def _conv_run[
    checkpoint: Bool, commit: Bool = True
](
    ctx: DeviceContext,
    batch: _Batch,
    pool_in: List[Float32],
    mut out_h: List[Float32],
    mut pool_h: List[Float32],
) raises:
    """Runs `batch` through `short_conv_ring` (its checkpoint form with
    `checkpoint`) on a copy of `pool_in`."""
    var rows = batch.rows()
    var total = batch.total()
    var n_tok = max(total, 1) * CH
    var n_slots = len(pool_in) // (R * CH)

    var x_h = List(length=n_tok, fill=Scalar[DT](0))
    var pos_h = List(length=max(total, 1), fill=UInt32(0))
    var off_h = List(length=rows + 1, fill=UInt32(0))
    var w_h = List(length=CH * W, fill=Scalar[DT](0))
    var cr_h = List(length=LAYERS * rows, fill=UInt32(12345))
    var ct_h = List(length=rows * S, fill=Int32(-1))
    var cs_h = List(length=rows * S, fill=UInt32(0))
    var at = 0
    for b in range(rows):
        off_h[b + 1] = off_h[b] + UInt32(batch.lens[b])
        cr_h[LAYER * rows + b] = UInt32(batch.slots[b])
        for i in range(batch.lens[b]):
            var p = batch.starts[b] + i
            pos_h[at] = UInt32(p)
            for ch in range(CH):
                x_h[at * CH + ch] = _val(batch.seqs[b], p, ch).cast[DT]()
            at += 1
        for c in range(S):
            ct_h[b * S + c] = Int32(batch.ck_tokens[b * S + c])
            cs_h[b * S + c] = UInt32(batch.ck_slots[b * S + c])
    for ch in range(CH):
        for w in range(W):
            w_h[ch * W + w] = (_val(999, w, ch) * 0.5).cast[DT]()

    var x_d = ctx.enqueue_create_buffer[DT](n_tok)
    var pos_d = ctx.enqueue_create_buffer[DType.uint32](len(pos_h))
    var off_d = ctx.enqueue_create_buffer[DType.uint32](rows + 1)
    var w_d = ctx.enqueue_create_buffer[DT](CH * W)
    var cr_d = ctx.enqueue_create_buffer[DType.uint32](LAYERS * rows)
    var ct_d = ctx.enqueue_create_buffer[DType.int32](rows * S)
    var cs_d = ctx.enqueue_create_buffer[DType.uint32](rows * S)
    var pool_d = ctx.enqueue_create_buffer[DType.float32](len(pool_in))
    var out_d = ctx.enqueue_create_buffer[DT](n_tok)
    out_d.enqueue_fill(0)
    ctx.enqueue_copy(x_d, x_h)
    ctx.enqueue_copy(pos_d, pos_h)
    ctx.enqueue_copy(off_d, off_h)
    ctx.enqueue_copy(w_d, w_h)
    ctx.enqueue_copy(cr_d, cr_h)
    ctx.enqueue_copy(ct_d, ct_h)
    ctx.enqueue_copy(cs_d, cs_h)
    ctx.enqueue_copy(pool_d, pool_in)

    var checkpoints = ConvRingCheckpoints.none()
    comptime if checkpoint:
        checkpoints = ConvRingCheckpoints(
            _in(ct_d.unsafe_ptr()), _in(cs_d.unsafe_ptr()), S
        )
    short_conv_ring[commit=commit, checkpoint=checkpoint](
        TileTensor(_in(x_d.unsafe_ptr()), row_major(Int64(total), Idx[CH])),
        TileTensor(_in(w_d.unsafe_ptr()), row_major(Idx[CH], Idx[W])),
        TileTensor(
            _mut(pool_d.unsafe_ptr()),
            row_major(Int64(n_slots), Idx[R], Idx[CH]),
        ),
        TileTensor(_in(off_d.unsafe_ptr()), row_major(Int64(rows + 1))),
        TileTensor(_in(pos_d.unsafe_ptr()), row_major(Int64(total))),
        TileTensor(_in(cr_d.unsafe_ptr()), row_major(Idx[LAYERS], Int64(rows))),
        UInt32(LAYER),
        TileTensor(_mut(out_d.unsafe_ptr()), row_major(Int64(total), Idx[CH])),
        ctx,
        checkpoints,
    )
    var out_raw = List(length=n_tok, fill=Scalar[DT](0))
    pool_h = List(length=len(pool_in), fill=Float32(0))
    ctx.enqueue_copy(out_raw, out_d)
    ctx.enqueue_copy(pool_h, pool_d)
    ctx.synchronize()
    out_h = List(length=n_tok, fill=Float32(0))
    for i in range(n_tok):
        out_h[i] = out_raw[i].cast[DType.float32]()
    _ = x_d^
    _ = pos_d^
    _ = off_d^
    _ = w_d^
    _ = cr_d^
    _ = ct_d^
    _ = cs_d^
    _ = pool_d^
    _ = out_d^


def _slot_equal(
    a: List[Float32],
    sa: Int,
    b: List[Float32],
    sb: Int,
    channels: Int,
    end: Int,
) -> Bool:
    """Whether slot `sa` of `a` and slot `sb` of `b` agree on every entry
    of a position at or after zero, for a ring ending at `end`."""
    for j in range(R):
        if _ring_position(end, j) < 0:
            continue
        for ch in range(channels):
            if (
                a[(sa * R + j) * channels + ch]
                != b[(sb * R + j) * channels + ch]
            ):
                return False
    return True


def _below_zero_fresh(
    a: List[Float32], slot: Int, channels: Int, end: Int
) -> Bool:
    """Whether every entry of a position below zero still holds `FRESH`."""
    for j in range(R):
        if _ring_position(end, j) >= 0:
            continue
        for ch in range(channels):
            if a[(slot * R + j) * channels + ch] != FRESH:
                return False
    return True


def _slot_fresh(a: List[Float32], slot: Int, channels: Int) -> Bool:
    for i in range(R * channels):
        if a[slot * R * channels + i] != FRESH:
            return False
    return True


def _test_conv(
    ctx: DeviceContext, label: String, var batch: _Batch, stales: List[Int]
) raises:
    """Grades `batch`'s checkpoints through `short_conv_ring`."""
    print("short_conv_ring:", label)
    var rows = batch.rows()
    var n_slots = rows * (1 + S)
    for b in range(rows):
        for c in range(S):
            batch.ck_slots[b * S + c] = rows + b * S + c
    var pool0 = List(length=n_slots * R * CH, fill=FRESH)
    for b in range(rows):
        _fill_ring(
            pool0, batch.slots[b], CH, batch.seqs[b], batch.starts[b], stales[b]
        )

    var plain = batch.copy()
    for i in range(len(plain.ck_tokens)):
        plain.ck_tokens[i] = -1
    var out_p = List[Float32]()
    var pool_p = List[Float32]()
    _conv_run[False](ctx, plain, pool0, out_p, pool_p)
    var out_c = List[Float32]()
    var pool_c = List[Float32]()
    _conv_run[True](ctx, batch, pool0, out_c, pool_c)

    for i in range(batch.total() * CH):
        assert_true(out_c[i] == out_p[i], "a checkpoint changed an output")
    # Without the commit: the same checkpoints, the same outputs as the plain
    # op without it, and every live ring as it was.
    var out_pn = List[Float32]()
    var pool_pn = List[Float32]()
    _conv_run[False, commit=False](ctx, plain, pool0, out_pn, pool_pn)
    var out_n = List[Float32]()
    var pool_n = List[Float32]()
    _conv_run[True, commit=False](ctx, batch, pool0, out_n, pool_n)
    for i in range(batch.total() * CH):
        assert_true(out_n[i] == out_pn[i], "commit=False: an output changed")
    for i in range(rows * R * CH):
        assert_true(pool_n[i] == pool0[i], "commit=False: a live ring changed")
    for i in range(rows * R * CH, n_slots * R * CH):
        assert_true(
            pool_n[i] == pool_c[i], "commit=False: a checkpoint differs"
        )
    for b in range(rows):
        for i in range(R * CH):
            var at = batch.slots[b] * R * CH + i
            assert_true(
                pool_c[at] == pool_p[at], "a checkpoint changed a live ring"
            )

    for b in range(rows):
        var start = batch.starts[b]
        var length = batch.lens[b]
        var first = batch.first_token(b)
        for c in range(S):
            var t = batch.ck_tokens[b * S + c]
            var ck = batch.ck_slots[b * S + c]
            if t <= 0:
                assert_true(
                    _slot_fresh(pool_c, ck, CH), "an unasked slot was written"
                )
                continue
            # The cut run: the row's first t tokens alone.
            var cut = _Batch()
            cut.add(batch.seqs[b], start, t, batch.slots[b], -1, -1)
            var out_x = List[Float32]()
            var pool_x = List[Float32]()
            _conv_run[False](ctx, cut, pool0, out_x, pool_x)
            assert_true(
                _slot_equal(pool_c, ck, pool_x, batch.slots[b], CH, start + t),
                String("row ", b, " t = ", t, ": checkpoint != cut ring"),
            )
            assert_true(
                _below_zero_fresh(pool_c, ck, CH, start + t),
                "a checkpoint wrote an entry below position zero",
            )
            # hit == cold: resume from the checkpoint over the rest.
            var rest = _Batch()
            rest.add(batch.seqs[b], start + t, length - t, ck, -1, -1)
            var out_r = List[Float32]()
            var pool_r = List[Float32]()
            _conv_run[False](ctx, rest, pool_c, out_r, pool_r)
            for i in range((length - t) * CH):
                assert_true(
                    out_r[i] == out_c[(first + t) * CH + i],
                    String("row ", b, " t = ", t, ": resumed output differs"),
                )
            assert_true(
                _slot_equal(
                    pool_r, ck, pool_c, batch.slots[b], CH, start + length
                ),
                String("row ", b, " t = ", t, ": resumed ring differs"),
            )


# ===-----------------------------------------------------------------------===#
# fused_qk_rms_norm_short_conv_ragged_paged
# ===-----------------------------------------------------------------------===#


def _qkvr_val(seq: Int, pos: Int, col: Int) -> Float32:
    """`qkvr`'s value: Q, K and V each read their own sequence stream."""
    if col < QH * HD:
        return _val(seq * 3, pos, col)
    if col < QH * HD + KV:
        return _val(seq * 3 + 1, pos, col - QH * HD)
    if col < QH * HD + 2 * KV:
        return _val(seq * 3 + 2, pos, col - QH * HD - KV)
    return Float32(0)


def _fused_run[
    checkpoint: Bool, commit: Bool = True
](
    ctx: DeviceContext,
    batch: _Batch,
    lut_rows: List[Int],
    k_pool_in: List[Float32],
    v_pool_in: List[Float32],
    blocks_in: List[Scalar[DT]],
    mut q_h: List[Float32],
    mut k_pool_h: List[Float32],
    mut v_pool_h: List[Float32],
    mut blocks_h: List[Scalar[DT]],
) raises:
    """Runs `batch` through the fused prologue (its checkpoint form with
    `checkpoint`) on copies of the rings and the cache. Row `b`'s pages
    are those of `lut_rows[b]`'s page row; its cache length is its start.
    K's checkpoint slots are the request's, V's are those plus one."""
    var rows = batch.rows()
    var total = batch.total()
    var n_slots = len(k_pool_in) // (R * KV)
    var num_blocks = len(blocks_in) // (2 * PAGE * KV)

    var x_h = List(length=max(total, 1) * QKVR, fill=Scalar[DT](0))
    var pos_h = List(length=max(total, 1), fill=UInt32(0))
    var off_h = List(length=rows + 1, fill=UInt32(0))
    var cl_h = List(length=rows, fill=UInt32(0))
    var lut_h = List(length=rows * MAX_PAGES, fill=UInt32(0))
    var kw_h = List(length=KV * W, fill=Scalar[DT](0))
    var vw_h = List(length=KV * W, fill=Scalar[DT](0))
    var qg_h = List(length=HD, fill=Scalar[DT](0))
    var kg_h = List(length=HD, fill=Scalar[DT](0))
    var cr_h = List(length=LAYERS * rows, fill=UInt32(12345))
    var ct_h = List(length=rows * S, fill=Int32(-1))
    var ks_h = List(length=rows * S, fill=UInt32(0))
    var vs_h = List(length=rows * S, fill=UInt32(0))
    var at = 0
    var max_prompt = 0
    var max_cache = 0
    for b in range(rows):
        off_h[b + 1] = off_h[b] + UInt32(batch.lens[b])
        cl_h[b] = UInt32(batch.starts[b])
        max_prompt = max(max_prompt, batch.lens[b])
        max_cache = max(max_cache, batch.starts[b])
        cr_h[LAYER * rows + b] = UInt32(batch.slots[b])
        for page in range(MAX_PAGES):
            lut_h[b * MAX_PAGES + page] = UInt32(lut_rows[b] * MAX_PAGES + page)
        for i in range(batch.lens[b]):
            var p = batch.starts[b] + i
            pos_h[at] = UInt32(p)
            for col in range(QKVR):
                x_h[at * QKVR + col] = _qkvr_val(batch.seqs[b], p, col).cast[
                    DT
                ]()
            at += 1
        for c in range(S):
            ct_h[b * S + c] = Int32(batch.ck_tokens[b * S + c])
            ks_h[b * S + c] = UInt32(batch.ck_slots[b * S + c])
            vs_h[b * S + c] = UInt32(batch.ck_slots[b * S + c] + 1)
    for ch in range(KV):
        for w in range(W):
            kw_h[ch * W + w] = (_val(998, w, ch) * 0.5).cast[DT]()
            vw_h[ch * W + w] = (_val(997, w, ch) * 0.5).cast[DT]()
    for i in range(HD):
        qg_h[i] = (_val(996, 0, i) + 1.5).cast[DT]()
        kg_h[i] = (_val(995, 0, i) + 1.5).cast[DT]()

    var x_d = ctx.enqueue_create_buffer[DT](len(x_h))
    var pos_d = ctx.enqueue_create_buffer[DType.uint32](len(pos_h))
    var off_d = ctx.enqueue_create_buffer[DType.uint32](rows + 1)
    var cl_d = ctx.enqueue_create_buffer[DType.uint32](rows)
    var lut_d = ctx.enqueue_create_buffer[DType.uint32](len(lut_h))
    var kw_d = ctx.enqueue_create_buffer[DT](KV * W)
    var vw_d = ctx.enqueue_create_buffer[DT](KV * W)
    var qg_d = ctx.enqueue_create_buffer[DT](HD)
    var kg_d = ctx.enqueue_create_buffer[DT](HD)
    var ls_d = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var cr_d = ctx.enqueue_create_buffer[DType.uint32](LAYERS * rows)
    var ct_d = ctx.enqueue_create_buffer[DType.int32](rows * S)
    var ks_d = ctx.enqueue_create_buffer[DType.uint32](rows * S)
    var vs_d = ctx.enqueue_create_buffer[DType.uint32](rows * S)
    var kp_d = ctx.enqueue_create_buffer[DType.float32](len(k_pool_in))
    var vp_d = ctx.enqueue_create_buffer[DType.float32](len(v_pool_in))
    var bl_d = ctx.enqueue_create_buffer[DT](len(blocks_in))
    var q_d = ctx.enqueue_create_buffer[DT](max(total, 1) * QH * HD)
    q_d.enqueue_fill(0)
    ls_d.enqueue_fill(1)
    ctx.enqueue_copy(x_d, x_h)
    ctx.enqueue_copy(pos_d, pos_h)
    ctx.enqueue_copy(off_d, off_h)
    ctx.enqueue_copy(cl_d, cl_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.enqueue_copy(kw_d, kw_h)
    ctx.enqueue_copy(vw_d, vw_h)
    ctx.enqueue_copy(qg_d, qg_h)
    ctx.enqueue_copy(kg_d, kg_h)
    ctx.enqueue_copy(cr_d, cr_h)
    ctx.enqueue_copy(ct_d, ct_h)
    ctx.enqueue_copy(ks_d, ks_h)
    ctx.enqueue_copy(vs_d, vs_h)
    ctx.enqueue_copy(kp_d, k_pool_in)
    ctx.enqueue_copy(vp_d, v_pool_in)
    ctx.enqueue_copy(bl_d, blocks_in)

    comptime kv_params = KVCacheStaticParams(num_heads=KVH, head_size=HD)
    comptime Collection = PagedKVCacheCollection[
        DT,
        kv_params,
        PAGE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var blocks_tt = TileTensor(
        bl_d,
        row_major(
            Int64(num_blocks),
            Idx[2],
            Int64(1),
            Idx[PAGE],
            Idx[KVH],
            Idx[HD],
        ),
    )
    var collection = Collection(
        rebind[Collection.blocks_tt_type](blocks_tt.as_unsafe_any_origin()),
        TileTensor(cl_d, row_major(Int64(rows)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_d, row_major(Int64(rows), Int64(MAX_PAGES)))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(max_prompt),
        UInt32(max_cache),
    )

    var k_checkpoints = ConvRingCheckpoints.none()
    var v_checkpoints = ConvRingCheckpoints.none()
    comptime if checkpoint:
        k_checkpoints = ConvRingCheckpoints(
            _in(ct_d.unsafe_ptr()), _in(ks_d.unsafe_ptr()), S
        )
        v_checkpoints = ConvRingCheckpoints(
            _in(ct_d.unsafe_ptr()), _in(vs_d.unsafe_ptr()), S
        )
    fused_qk_rms_norm_short_conv_ragged_paged[
        multiply_before_cast=True,
        apply_log_scaling=False,
        commit=commit,
        checkpoint=checkpoint,
    ](
        TileTensor(_in(x_d.unsafe_ptr()), row_major(Int64(total), Idx[QKVR])),
        collection,
        TileTensor(_in(qg_d.unsafe_ptr()), row_major(Idx[HD])),
        TileTensor(_in(kg_d.unsafe_ptr()), row_major(Idx[HD])),
        TileTensor(_in(kw_d.unsafe_ptr()), row_major(Idx[KV], Idx[W])),
        TileTensor(_in(vw_d.unsafe_ptr()), row_major(Idx[KV], Idx[W])),
        TileTensor(
            _mut(kp_d.unsafe_ptr()), row_major(Int64(n_slots), Idx[R], Idx[KV])
        ),
        TileTensor(
            _mut(vp_d.unsafe_ptr()), row_major(Int64(n_slots), Idx[R], Idx[KV])
        ),
        Float32(1e-6),
        UInt32(0),
        TileTensor(_in(off_d.unsafe_ptr()), row_major(Int64(rows + 1))),
        TileTensor(_in(pos_d.unsafe_ptr()), row_major(Int64(total))),
        TileTensor(_in(cr_d.unsafe_ptr()), row_major(Idx[LAYERS], Int64(rows))),
        TileTensor(_in(cr_d.unsafe_ptr()), row_major(Idx[LAYERS], Int64(rows))),
        UInt32(LAYER),
        UInt32(LAYER),
        TileTensor(_in(ls_d.unsafe_ptr()), row_major(Int64(total))),
        TileTensor(
            _mut(q_d.unsafe_ptr()), row_major(Int64(total), Idx[QH], Idx[HD])
        ),
        ctx,
        k_checkpoints,
        v_checkpoints,
    )
    var q_raw = List(length=max(total, 1) * QH * HD, fill=Scalar[DT](0))
    k_pool_h = List(length=len(k_pool_in), fill=Float32(0))
    v_pool_h = List(length=len(v_pool_in), fill=Float32(0))
    blocks_h = List(length=len(blocks_in), fill=Scalar[DT](0))
    ctx.enqueue_copy(q_raw, q_d)
    ctx.enqueue_copy(k_pool_h, kp_d)
    ctx.enqueue_copy(v_pool_h, vp_d)
    ctx.enqueue_copy(blocks_h, bl_d)
    ctx.synchronize()
    q_h = List(length=len(q_raw), fill=Float32(0))
    for i in range(len(q_raw)):
        q_h[i] = q_raw[i].cast[DType.float32]()
    _ = x_d^
    _ = pos_d^
    _ = off_d^
    _ = cl_d^
    _ = lut_d^
    _ = kw_d^
    _ = vw_d^
    _ = qg_d^
    _ = kg_d^
    _ = ls_d^
    _ = cr_d^
    _ = ct_d^
    _ = ks_d^
    _ = vs_d^
    _ = kp_d^
    _ = vp_d^
    _ = bl_d^
    _ = q_d^


def _blocks_equal(a: List[Scalar[DT]], b: List[Scalar[DT]]) -> Bool:
    for i in range(len(a)):
        if a[i].cast[DType.float32]() != b[i].cast[DType.float32]():
            return False
    return True


def _test_fused(
    ctx: DeviceContext, label: String, var batch: _Batch, stales: List[Int]
) raises:
    """Grades `batch`'s K and V checkpoints through the fused prologue. K's
    checkpoint `(b, c)` goes to slot `rows + 2 * (b * S + c)`, V's to the
    next one."""
    print("fused_qk_rms_norm_short_conv:", label)
    var rows = batch.rows()
    var n_slots = rows + 2 * rows * S
    for b in range(rows):
        for c in range(S):
            batch.ck_slots[b * S + c] = rows + 2 * (b * S + c)
    var k_pool0 = List(length=n_slots * R * KV, fill=FRESH)
    var v_pool0 = List(length=n_slots * R * KV, fill=FRESH)
    for b in range(rows):
        var seq = batch.seqs[b]
        _fill_ring(
            k_pool0, batch.slots[b], KV, seq * 3 + 1, batch.starts[b], stales[b]
        )
        _fill_ring(
            v_pool0, batch.slots[b], KV, seq * 3 + 2, batch.starts[b], stales[b]
        )
    var lut_rows = List[Int]()
    for b in range(rows):
        lut_rows.append(b)
    var blocks0 = List(
        length=rows * MAX_PAGES * 2 * PAGE * KV, fill=Scalar[DT](-3.0)
    )

    var plain = batch.copy()
    for i in range(len(plain.ck_tokens)):
        plain.ck_tokens[i] = -1
    var q_p = List[Float32]()
    var kp_p = List[Float32]()
    var vp_p = List[Float32]()
    var bl_p = List[Scalar[DT]]()
    _fused_run[False](
        ctx, plain, lut_rows, k_pool0, v_pool0, blocks0, q_p, kp_p, vp_p, bl_p
    )
    var q_c = List[Float32]()
    var kp_c = List[Float32]()
    var vp_c = List[Float32]()
    var bl_c = List[Scalar[DT]]()
    _fused_run[True](
        ctx, batch, lut_rows, k_pool0, v_pool0, blocks0, q_c, kp_c, vp_c, bl_c
    )
    for i in range(len(q_c)):
        assert_true(q_c[i] == q_p[i], "a checkpoint changed Q")
    # Without the commit: the same checkpoints and every live ring as it was.
    var q_n = List[Float32]()
    var kp_n = List[Float32]()
    var vp_n = List[Float32]()
    var bl_n = List[Scalar[DT]]()
    _fused_run[True, commit=False](
        ctx, batch, lut_rows, k_pool0, v_pool0, blocks0, q_n, kp_n, vp_n, bl_n
    )
    for i in range(rows * R * KV):
        assert_true(
            kp_n[i] == k_pool0[i] and vp_n[i] == v_pool0[i],
            "commit=False: a live ring changed",
        )
    for i in range(rows * R * KV, n_slots * R * KV):
        assert_true(
            kp_n[i] == kp_c[i] and vp_n[i] == vp_c[i],
            "commit=False: a checkpoint differs",
        )
    assert_true(_blocks_equal(bl_c, bl_p), "a checkpoint changed the cache")
    for b in range(rows):
        for i in range(R * KV):
            var at = batch.slots[b] * R * KV + i
            assert_true(
                kp_c[at] == kp_p[at] and vp_c[at] == vp_p[at],
                "a checkpoint changed a live ring",
            )

    for b in range(rows):
        var start = batch.starts[b]
        var length = batch.lens[b]
        var first = batch.first_token(b)
        for c in range(S):
            var t = batch.ck_tokens[b * S + c]
            var ck = batch.ck_slots[b * S + c]
            if t <= 0:
                assert_true(
                    _slot_fresh(kp_c, ck, KV) and _slot_fresh(vp_c, ck + 1, KV),
                    "an unasked slot was written",
                )
                continue
            var cut = _Batch()
            cut.add(batch.seqs[b], start, t, batch.slots[b], -1, -1)
            var row_lut: List[Int] = [b]
            var q_x = List[Float32]()
            var kp_x = List[Float32]()
            var vp_x = List[Float32]()
            var bl_x = List[Scalar[DT]]()
            _fused_run[False](
                ctx,
                cut,
                row_lut,
                k_pool0,
                v_pool0,
                blocks0,
                q_x,
                kp_x,
                vp_x,
                bl_x,
            )
            assert_true(
                _slot_equal(kp_c, ck, kp_x, batch.slots[b], KV, start + t)
                and _slot_equal(
                    vp_c, ck + 1, vp_x, batch.slots[b], KV, start + t
                ),
                String("row ", b, " t = ", t, ": checkpoint != cut ring"),
            )
            assert_true(
                _below_zero_fresh(kp_c, ck, KV, start + t)
                and _below_zero_fresh(vp_c, ck + 1, KV, start + t),
                "a checkpoint wrote an entry below position zero",
            )
            # hit == cold: the cut run's cache, then the rest resumed from
            # the checkpoint, is the long run's.
            var rest = _Batch()
            rest.add(batch.seqs[b], start + t, length - t, ck, -1, -1)
            rest.slots[0] = ck
            # The rest reads K's checkpoint slot for K and V's for V: put
            # V's checkpoint where the rest's V ring slot is.
            var vp_rest = vp_c.copy()
            for i in range(R * KV):
                vp_rest[ck * R * KV + i] = vp_c[(ck + 1) * R * KV + i]
            var q_r = List[Float32]()
            var kp_r = List[Float32]()
            var vp_r = List[Float32]()
            var bl_r = List[Scalar[DT]]()
            _fused_run[False](
                ctx, rest, row_lut, kp_c, vp_rest, bl_x, q_r, kp_r, vp_r, bl_r
            )
            # Only row b's pages: the other rows' are the long run's alone.
            var page_elems = 2 * PAGE * KV
            for i in range(MAX_PAGES * page_elems):
                var at = b * MAX_PAGES * page_elems + i
                assert_true(
                    bl_r[at].cast[DType.float32]()
                    == bl_c[at].cast[DType.float32](),
                    String("row ", b, " t = ", t, ": resumed cache differs"),
                )
            for i in range((length - t) * QH * HD):
                assert_true(
                    q_r[i] == q_c[(first + t) * QH * HD + i],
                    "resumed Q differs",
                )
            assert_true(
                _slot_equal(kp_r, ck, kp_c, batch.slots[b], KV, start + length)
                and _slot_equal(
                    vp_r, ck, vp_c, batch.slots[b], KV, start + length
                ),
                String("row ", b, " t = ", t, ": resumed ring differs"),
            )


def _case(
    ctx: DeviceContext, label: String, batch: _Batch, stales: List[Int]
) raises:
    _test_conv(ctx, label, batch.copy(), stales)
    _test_fused(ctx, label, batch.copy(), stales)


def _test_empty(ctx: DeviceContext) raises:
    """A launch with no tokens and no requests: both checkpoint forms
    launch, and no ring slot changes."""
    print("empty batch")
    var batch = _Batch()
    for b in range(3):
        batch.add(seq=31 + b, start=40 * b, length=0, slot=b, t0=-1, t1=-1)
    var n_slots = 3 * (1 + 2 * S)
    var pool0 = List(length=n_slots * R * CH, fill=FRESH)
    var out = List[Float32]()
    var pool = List[Float32]()
    _conv_run[True](ctx, batch, pool0, out, pool)
    for i in range(len(pool0)):
        assert_true(pool[i] == FRESH, "an empty launch wrote a ring slot")
    var k_pool0 = List(length=n_slots * R * KV, fill=FRESH)
    var v_pool0 = List(length=n_slots * R * KV, fill=FRESH)
    var blocks0 = List(
        length=3 * MAX_PAGES * 2 * PAGE * KV, fill=Scalar[DT](-3.0)
    )
    var lut_rows: List[Int] = [0, 1, 2]
    var q = List[Float32]()
    var kp = List[Float32]()
    var vp = List[Float32]()
    var bl = List[Scalar[DT]]()
    _fused_run[True](
        ctx, batch, lut_rows, k_pool0, v_pool0, blocks0, q, kp, vp, bl
    )
    for i in range(len(k_pool0)):
        assert_true(
            kp[i] == FRESH and vp[i] == FRESH,
            "an empty launch wrote a ring slot",
        )
    assert_true(_blocks_equal(bl, blocks0), "an empty launch wrote the cache")


def main() raises:
    with DeviceContext() as ctx:
        # Prefill chunks: from position zero, shorter and longer than the
        # ring, checkpoints inside and past the chunk start's ring window, a
        # decode row and an empty row beside them.
        var a = _Batch()
        a.add(seq=1, start=0, length=9, slot=0, t0=4, t1=8)
        a.add(seq=2, start=37, length=3, slot=1, t0=1, t1=2)
        a.add(seq=3, start=100, length=40, slot=2, t0=5, t1=32)
        a.add(seq=4, start=5, length=1, slot=3, t0=-1, t1=-1)
        a.add(seq=5, start=64, length=0, slot=4, t0=-1, t1=-1)
        a.add(seq=6, start=12, length=17, slot=5, t0=16, t1=-1)
        a.add(seq=7, start=2, length=4, slot=6, t0=1, t1=3)
        _case(ctx, "prefill", a, [0, 0, 0, 0, 0, 0, 0])

        # A verify batch: a decode token and its drafts over rings that hold
        # rejected drafts, beside prompt chunks that checkpoint.
        var v = _Batch()
        v.add(seq=11, start=50, length=3, slot=0, t0=-1, t1=-1)
        v.add(seq=12, start=20, length=1, slot=1, t0=-1, t1=-1)
        v.add(seq=13, start=130, length=11, slot=2, t0=1, t1=10)
        v.add(seq=14, start=7, length=2, slot=3, t0=1, t1=-1)
        v.add(seq=15, start=3, length=3, slot=4, t0=-1, t1=-1)
        v.add(seq=16, start=257, length=6, slot=5, t0=2, t1=5)
        _case(ctx, "verify", v, [3, 2, 2, 1, 0, 3])

        # One long prompt chunk, checkpointed at two page boundaries.
        var p = _Batch()
        p.add(seq=21, start=128, length=300, slot=0, t0=128, t1=256)
        _case(ctx, "long", p, [1])

        _test_empty(ctx)
    print("PASS")
