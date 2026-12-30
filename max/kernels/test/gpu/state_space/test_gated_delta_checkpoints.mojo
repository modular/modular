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
"""In-forward checkpoints on the token-serial gated delta recurrence.

`gated_delta_recurrence_fwd_checkpoint_gpu` writes a row's state after its
first `t` tokens to a checkpoint row and walks on from the stored (pool
dtype) state. Each case runs a batch with the checkpoint kernel and with the
plain one, and checks:

- Nothing moves in a row that takes no checkpoint, nor in a row's tokens
  before its first one, nor in a pool slot that is neither a checkpoint nor
  the final state of a row that takes one.
- Each checkpoint matches, bit for bit, the final state of the chain of
  plain calls cut at the row's checkpoints, each resumed from the one
  before, and the long call's outputs past each checkpoint and its final
  state match that chain's: a call resumed from a checkpoint reproduces the
  call that wrote it.
- Past a checkpoint the long call stays within `TOL` of the plain call,
  which walks on from the unrounded state.

The batches mix prompt rows with decode rows, at a bf16 and a float32 pool,
and with checkpoints at the first token, mid-row and the last token but one.
"""

from std.math import sqrt
from std.random import random_float64, seed
from std.testing import assert_true

from layout import TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from state_space.gated_delta import (
    gated_delta_recurrence_fwd_checkpoint_gpu,
    gated_delta_recurrence_fwd_gpu,
)

comptime KD = 128
comptime VD = 128
comptime NK = 2
comptime NV = 4
comptime KEY_DIM = NK * KD
comptime VALUE_DIM = NV * VD
comptime CONV_DIM = 2 * KEY_DIM + VALUE_DIM
comptime SLOTS = 2
comptime TOL = 0.02


struct _Tokens(Movable):
    """A stream of tokens' inputs, shared by every batch a case builds."""

    var qkv: List[Float32]
    var decay: List[Float32]
    var beta: List[Float32]

    def __init__(out self, n: Int):
        self.qkv = List(length=n * CONV_DIM, fill=Float32(0))
        self.decay = List(length=n * NV, fill=Float32(0))
        self.beta = List(length=n * NV, fill=Float32(0))
        for i in range(n * CONV_DIM):
            self.qkv[i] = Float32(random_float64(-1.0, 1.0))
        for i in range(n * NV):
            self.decay[i] = Float32(random_float64(0.6, 1.0))
            self.beta[i] = Float32(random_float64(0.05, 0.95))


def _run[
    state_dtype: DType
](
    ctx: DeviceContext,
    src: _Tokens,
    rows: List[Tuple[Int, Int, Int]],
    ck_tokens: List[Int],
    num_slots: Int,
    mut pool: List[Scalar[state_dtype]],
    mut out: List[Float32],
) raises:
    """Runs one batch: row `b` takes `rows[b] = (first, length, slot)`, the
    tokens `[first, first + length)` of `src`, in pool slot `slot`. Without
    `ck_tokens` the plain kernel runs; with them (row-major `[batch, SLOTS]`)
    the checkpoint kernel, and checkpoint `(b, c)` goes to pool row
    `num_slots - len(ck_tokens) + b * SLOTS + c`."""
    var bs = len(rows)
    var total = 0
    for r in rows:
        total += r[1]
    var qkv = List(length=total * CONV_DIM, fill=Float32(0))
    var decay = List(length=total * NV, fill=Float32(0))
    var beta = List(length=total * NV, fill=Float32(0))
    var offsets = List(length=bs + 1, fill=UInt32(0))
    var slots = List(length=bs, fill=UInt32(0))
    var n_ck = max(len(ck_tokens), 1)
    var ct = List(length=n_ck, fill=Int32(-1))
    var cr = List(length=n_ck, fill=UInt32(0))
    var dst = 0
    for b in range(bs):
        for t in range(rows[b][1]):
            var s = rows[b][0] + t
            for c in range(CONV_DIM):
                qkv[(dst + t) * CONV_DIM + c] = src.qkv[s * CONV_DIM + c]
            for h in range(NV):
                decay[(dst + t) * NV + h] = src.decay[s * NV + h]
                beta[(dst + t) * NV + h] = src.beta[s * NV + h]
        dst += rows[b][1]
        offsets[b + 1] = UInt32(dst)
        slots[b] = UInt32(rows[b][2])
    for i in range(len(ck_tokens)):
        ct[i] = Int32(ck_tokens[i])
        cr[i] = UInt32(num_slots - len(ck_tokens) + i)

    var qkv_d = ctx.enqueue_create_buffer[DType.float32](len(qkv))
    var decay_d = ctx.enqueue_create_buffer[DType.float32](len(decay))
    var beta_d = ctx.enqueue_create_buffer[DType.float32](len(beta))
    var offsets_d = ctx.enqueue_create_buffer[DType.uint32](bs + 1)
    var slots_d = ctx.enqueue_create_buffer[DType.uint32](bs)
    var ct_d = ctx.enqueue_create_buffer[DType.int32](n_ck)
    var cr_d = ctx.enqueue_create_buffer[DType.uint32](n_ck)
    var pool_d = ctx.enqueue_create_buffer[state_dtype](len(pool))
    var out_d = ctx.enqueue_create_buffer[DType.float32](total * VALUE_DIM)
    with ctx.push_context():
        ctx.enqueue_copy(qkv_d, qkv)
        ctx.enqueue_copy(decay_d, decay)
        ctx.enqueue_copy(beta_d, beta)
        ctx.enqueue_copy(offsets_d, offsets)
        ctx.enqueue_copy(slots_d, slots)
        ctx.enqueue_copy(ct_d, ct)
        ctx.enqueue_copy(cr_d, cr)
        ctx.enqueue_copy(pool_d, pool)

    var qkv_tt = TileTensor(qkv_d, row_major(total, CONV_DIM))
    var decay_tt = TileTensor(decay_d, row_major(total, NV))
    var beta_tt = TileTensor(beta_d, row_major(total, NV))
    var offsets_tt = TileTensor(offsets_d, row_major(bs + 1))
    var slots_tt = TileTensor(slots_d, row_major(bs))
    var pool_tt = TileTensor(pool_d, row_major(num_slots, NV, KD, VD))
    var out_tt = TileTensor(out_d, row_major(total, VALUE_DIM))
    if len(ck_tokens) > 0:
        ctx.enqueue_function[
            gated_delta_recurrence_fwd_checkpoint_gpu[
                DType.float32,
                state_dtype,
                KD,
                VD,
                out_tt.LayoutType,
                qkv_tt.LayoutType,
                decay_tt.LayoutType,
                beta_tt.LayoutType,
                pool_tt.LayoutType,
                slots_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.Engine,
            ]
        ](
            Int32(bs),
            Int32(NV),
            Int32(NK),
            Int32(KEY_DIM),
            out_tt,
            pool_tt,
            slots_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            offsets_tt,
            Int32(SLOTS),
            cr_d.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            ct_d.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            grid_dim=(bs * NV,),
            block_dim=(VD,),
        )
    else:
        ctx.enqueue_function[
            gated_delta_recurrence_fwd_gpu[
                DType.float32,
                state_dtype,
                KD,
                VD,
                out_tt.LayoutType,
                qkv_tt.LayoutType,
                decay_tt.LayoutType,
                beta_tt.LayoutType,
                pool_tt.LayoutType,
                slots_tt.LayoutType,
                offsets_tt.LayoutType,
                out_tt.Engine,
            ]
        ](
            Int32(bs),
            Int32(NV),
            Int32(NK),
            Int32(KEY_DIM),
            out_tt,
            pool_tt,
            slots_tt,
            qkv_tt,
            decay_tt,
            beta_tt,
            offsets_tt,
            grid_dim=(bs * NV,),
            block_dim=(VD,),
        )
    out = List(length=total * VALUE_DIM, fill=Float32(0))
    ctx.enqueue_copy(out, out_d)
    ctx.enqueue_copy(pool, pool_d)
    ctx.synchronize()
    _ = qkv^
    _ = decay^
    _ = beta^
    _ = offsets^
    _ = slots^
    _ = ct^
    _ = cr^
    # The checkpoint operands reach the kernel as raw pointers.
    _ = ct_d^
    _ = cr_d^


comptime SLOT_ELEMS = NV * KD * VD


def _same_slot[
    dtype: DType
](a: List[Scalar[dtype]], sa: Int, b: List[Scalar[dtype]], sb: Int) -> Bool:
    for i in range(SLOT_ELEMS):
        if a[sa * SLOT_ELEMS + i] != b[sb * SLOT_ELEMS + i]:
            return False
    return True


def _same_out(
    a: List[Float32], ta: Int, b: List[Float32], tb: Int, n: Int
) -> Bool:
    for i in range(n * VALUE_DIM):
        if a[ta * VALUE_DIM + i] != b[tb * VALUE_DIM + i]:
            return False
    return True


def _rel_err(
    a: List[Float32], ta: Int, b: List[Float32], tb: Int, n: Int
) -> Float64:
    var r_sq = Float64(0.0)
    var d_sq = Float64(0.0)
    for i in range(n * VALUE_DIM):
        var w = Float64(a[ta * VALUE_DIM + i])
        var d = w - Float64(b[tb * VALUE_DIM + i])
        r_sq += w * w
        d_sq += d * d
    return sqrt(d_sq) / (sqrt(r_sq) + 1e-12)


def _case[
    state_dtype: DType
](ctx: DeviceContext, lens: List[Int], ck: List[Int], label: String) raises:
    """Runs a batch of rows of `lens` tokens in slots 0.., with the
    `[batch, SLOTS]` checkpoint tokens `ck` and without, and checks it."""
    var bs = len(lens)
    var n_ck = bs * SLOTS
    var num_slots = bs + n_ck + 1
    var total = 0
    for n in lens:
        total += n
    var src = _Tokens(total)
    var pool0 = List(length=num_slots * SLOT_ELEMS, fill=Scalar[state_dtype](0))
    for i in range(len(pool0)):
        pool0[i] = Scalar[state_dtype](random_float64(-0.1, 0.1))
    var rows = List[Tuple[Int, Int, Int]]()
    var first = List[Int]()
    var at = 0
    for b in range(bs):
        rows.append((at, lens[b], b))
        first.append(at)
        at += lens[b]

    var pool_a = pool0.copy()
    var out_a = List[Float32]()
    _run(ctx, src, rows, List[Int](), num_slots, pool_a, out_a)
    var pool_b = pool0.copy()
    var out_b = List[Float32]()
    _run(ctx, src, rows, ck, num_slots, pool_b, out_b)

    var moved = List(length=num_slots, fill=False)
    for b in range(bs):
        var t0 = ck[b * SLOTS]
        var until = lens[b] if t0 == -1 else t0
        assert_true(
            _same_out(out_a, first[b], out_b, first[b], until),
            String(label, ": row ", b, " moved before its checkpoints"),
        )
        if t0 != -1:
            moved[b] = True
            var err = _rel_err(
                out_a, first[b] + t0, out_b, first[b] + t0, lens[b] - t0
            )
            print(label, ": row", b, "past its checkpoints, rel err", err)
            assert_true(err < TOL, String(label, ": row ", b, " drifted"))
    for i in range(n_ck):
        if ck[i] != -1:
            moved[num_slots - n_ck + i] = True
    for s in range(num_slots):
        if not moved[s]:
            assert_true(
                _same_slot(pool_a, s, pool_b, s),
                String(label, ": pool slot ", s, " changed"),
            )

    # The cut chain: plain calls cut at each checkpoint, each resumed from
    # the one before.
    for b in range(bs):
        var pts = List[Int]()
        for c in range(SLOTS):
            if ck[b * SLOTS + c] != -1:
                pts.append(ck[b * SLOTS + c])
        if len(pts) == 0:
            continue
        pts.append(lens[b])
        var chain = pool0.copy()
        var prev = 0
        for c in range(len(pts)):
            var t = pts[c]
            var piece = List[Tuple[Int, Int, Int]]()
            piece.append((first[b] + prev, t - prev, b))
            var out_r = List[Float32]()
            _run(ctx, src, piece, List[Int](), num_slots, chain, out_r)
            assert_true(
                _same_out(out_r, 0, out_b, first[b] + prev, t - prev),
                String(label, ": row ", b, " tokens ", prev, "..", t),
            )
            var got = b if t == lens[b] else num_slots - n_ck + b * SLOTS + c
            assert_true(
                _same_slot(chain, b, pool_b, got),
                String(label, ": row ", b, " state at ", t),
            )
            prev = t
        print(label, ": row", b, "cut chain at", pts, "matches")


def main() raises:
    seed(11)
    with DeviceContext() as ctx:
        comptime for state_dtype in [DType.bfloat16, DType.float32]:
            var tag = String(state_dtype)
            # Prompt rows: two checkpoints, one at the first token, none,
            # and one at the last token but one.
            _case[state_dtype](
                ctx,
                [100, 48, 37, 20],
                [32, 80, 1, -1, -1, -1, 19, -1],
                tag + " prefill",
            )
            # A mixed batch: prompt rows among decode rows.
            _case[state_dtype](
                ctx,
                [1, 70, 1, 1, 33],
                [-1, -1, 16, 64, -1, -1, -1, -1, 16, 32],
                tag + " mixed",
            )
