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
"""Device correctness for `moe.ffn.mega.combine.mxfp4`, the MXFP4 decode arm
of the fused routed-experts launch (`ffn_gemv_combine_dispatch` with
`B_MXFP4`), at the GPT-OSS-120B per-device decode shapes: hidden 2880 (a
ragged 22.5-chunk K), moe_dim 768 and 576 (the TP=4 shards), top_k 4 of 128
expert slots, 1 / 4 / 16 tokens (4 / 16 / 64 sorted rows), swigluoai.

Grids are random E2M1 codes and E8M0 scale bytes on the fixed chunk grid
(`qaic/mxfp4.mojo`'s layout contract), padded the way the packer pads. The
reference decodes those grids on the host and runs the whole layer in fp64
(gate/up matmul, swigluoai, down matmul, router-weighted combine), rounding to
fp16 where the kernel stores fp16. Every case runs twice: on the expert-sorted
copy of `x` (`A_GATHER=False`) and on the unsorted `x` gathered on load
(`A_GATHER=True`), which must agree with the same reference.

Bias cases add per-expert `gate|up` and `down` biases: the first is added to
each routed row in fp16 before swigluoai, the second to each routed slot's
fp16 partial before the router-weighted combine, matching the unfused path.

Routing leaves most of the 128 slots inactive (expert id -1) and gives some
active experts no rows, so empty spans are exercised alongside ragged ones.
The HMX arm does not exist for MXFP4, so the decode bound is also checked as
a predicate: 17 tokens (68 rows) and 69 rows must fall outside the arm.

Run with:
  ./bazelw test --config=remote-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ffn_mega_moe_mxfp4.mojo.test
"""

from std.math import abs, ceildiv, exp, exp2, max, min
from std.testing import assert_true

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ffn_mega_moe import (
    FFN_GEMV_ARM_MAX_ROWS,
    ffn_gemv_arm_applies,
    ffn_gemv_combine_dispatch,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_activation import get_ffn_activation
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_CODE_BYTES: Int = 2048
comptime CHUNK_BYTES: Int = 2176
comptime FILLER_SCALE: Int = 127

comptime OAI_ALPHA: Float32 = 1.702
comptime OAI_LIMIT: Float32 = 7.0
comptime act = get_ffn_activation["swigluoai", OAI_ALPHA, OAI_LIMIT]

comptime TOP_K: Int = 4
comptime HIDDEN: Int = 2880
comptime NUM_SLOTS: Int = 128
comptime NUM_ACTIVE: Int = 16


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_bytes(N: Int, K: Int) -> Int:
    return ceildiv(N, TILE_ROWS) * ceildiv(K, CHUNK_K) * CHUNK_BYTES


def _build_grid(
    mut rng: UInt32,
    grid: MutPointer[UInt8, _],
    N: Int,
    K: Int,
    scale_lo: Int,
    scale_hi: Int,
):
    """Fills one `[ceildiv(N, 32)] x [ceildiv(K, 128)]` chunk grid. Values and
    scales past `K` take the packer's padding (code 0, scale byte 127), so a
    kernel that wrongly reads them sees a fixture a real checkpoint gives."""
    var tiles = ceildiv(N, TILE_ROWS)
    var chunks = ceildiv(K, CHUNK_K)
    for t in range(tiles):
        for ci in range(chunks):
            var base = (t * chunks + ci) * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                var live = ci * CHUNK_K + (s // 32) * 32 < K
                grid.unsafe_offset(base + s)[] = UInt8(
                    scale_lo
                    + Int(_next_rand(rng) % UInt32(scale_hi - scale_lo + 1))
                ) if live else UInt8(FILLER_SCALE)
            for b in range(CHUNK_CODE_BYTES):
                var packed = 0
                for half in range(2):
                    var v = 2 * b + half
                    var k = 2 * (v // 64) + (v % 2)
                    var code = 0
                    if ci * CHUNK_K + k < K:
                        code = Int(_next_rand(rng) & 15)
                    packed |= code << (4 * half)
                grid.unsafe_offset(base + CHUNK_SCALES + b)[] = UInt8(packed)


def _decode_grid(
    grid: ImmPointer[UInt8, _],
    dst: MutPointer[Float32, _],
    N: Int,
    K: Int,
):
    """Decodes a chunk grid to a row-major fp32 `[N, K]`: value `v` of a chunk
    is element `(row, k)` with `v = 64 * (k // 2) + 2 * row + (k % 2)`, in
    byte `128 + v // 2` (low nibble when `v` is even), scaled by byte
    `row + 32 * (k // 32)`."""
    var chunks = ceildiv(K, CHUNK_K)
    for row in range(N):
        var t = row // TILE_ROWS
        var r = row % TILE_ROWS
        for k in range(K):
            var base = (t * chunks + k // CHUNK_K) * CHUNK_BYTES
            var kk = k % CHUNK_K
            var v = 64 * (kk // 2) + 2 * r + (kk % 2)
            var byte = Int(grid.unsafe_offset(base + CHUNK_SCALES + v // 2)[])
            var code = (byte >> 4) if (v % 2 == 1) else (byte & 15)
            var e = (code >> 1) & 3
            var m = code & 1
            var mag = Float32(0.5) * Float32(m)
            if e > 0:
                mag = (Float32(1.0) + Float32(0.5) * Float32(m)) * Float32(
                    1 << (e - 1)
                )
            if code & 8 != 0:
                mag = -mag
            var s = Int(grid.unsafe_offset(base + r + 32 * (kk // 32))[])
            dst.unsafe_offset(row * K + k)[] = mag * exp2(Float32(s - 127))


def _half(x: Float64) -> Float64:
    return Float64(Float16(x))


def _check[
    moe_dim: Int, has_gu_bias: Bool, has_down_bias: Bool
](
    label: String,
    num_tokens: Int,
    gather: Bool,
    gu_h: ImmPointer[UInt8, _],
    dn_h: ImmPointer[UInt8, _],
    mut rng: UInt32,
) raises:
    comptime leg = ceildiv(moe_dim, TILE_ROWS) * TILE_ROWS
    comptime gu_unit = _grid_bytes(2 * leg, HIDDEN)
    comptime dn_unit = _grid_bytes(HIDDEN, moe_dim)
    var total = num_tokens * TOP_K

    # `NUM_ACTIVE` experts at spread slots, each token picking TOP_K distinct
    # ones; with 16 active and at most 64 picks some active experts get no
    # rows, and the other 112 slots are inactive.
    var pos = List[Int]()
    for a in range(NUM_ACTIVE):
        pos.append(a * NUM_SLOTS // NUM_ACTIVE)
    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            var a = Int(_next_rand(rng) % UInt32(NUM_ACTIVE))
            var dup = False
            for c in chosen:
                if c == a:
                    dup = True
            if not dup:
                chosen.append(a)
        for c in chosen:
            route.append(c)
    var m_per_slot = List[Int]()
    var eid_list = List[Int]()
    for _ in range(NUM_SLOTS):
        m_per_slot.append(0)
        eid_list.append(-1)
    for a in range(NUM_ACTIVE):
        eid_list[pos[a]] = a
    for i in range(total):
        m_per_slot[pos[route[i]]] += 1
    var starts_h = List(length=NUM_SLOTS + 1, fill=UInt32(0))
    var eids_h = List(length=NUM_SLOTS, fill=Int32(0))
    for e in range(NUM_SLOTS):
        starts_h[e + 1] = starts_h[e] + UInt32(m_per_slot[e])
        eids_h[e] = Int32(eid_list[e])
    var cursor = List[Int]()
    for e in range(NUM_SLOTS):
        cursor.append(Int(starts_h[e]))
    # `order[p]` is the token-major slot of sorted row `p`.
    var order = List[Int]()
    for _ in range(total):
        order.append(0)
    for i in range(total):
        var slot = pos[route[i]]
        order[cursor[slot]] = i
        cursor[slot] += 1
    var restore_h = List(length=total, fill=UInt32(0))
    var teo_h = List(length=total, fill=UInt32(0))
    for p in range(total):
        restore_h[order[p]] = UInt32(p)
        teo_h[p] = UInt32(order[p])

    var x_h = List(length=num_tokens * HIDDEN, fill=Float16(0))
    var a_h = List(length=total * HIDDEN, fill=Float16(0))
    var w_h = List(length=total, fill=Float16(0))
    for i in range(num_tokens * HIDDEN):
        x_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)
    # The expert-sorted copy the permuted load reads is exactly what the
    # gathered load builds on the fly: row p is token `order[p] // TOP_K`.
    for p in range(total):
        for c in range(HIDDEN):
            a_h[p * HIDDEN + c] = x_h[(order[p] // TOP_K) * HIDDEN + c]
    for i in range(total):
        w_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 2048.0 + 0.25)

    # Biases are small multiples of 1/64 so fp16 holds them exactly.
    var gub_h = List(length=NUM_ACTIVE * 2 * leg, fill=Float16(0))
    var dnb_h = List(length=NUM_ACTIVE * HIDDEN, fill=Float16(0))
    for i in range(NUM_ACTIVE * 2 * leg):
        gub_h[i] = Float16(
            Float64(Int(_next_rand(rng) & 63) - 32) / 64.0
        ) if has_gu_bias else Float16(0)
    for i in range(NUM_ACTIVE * HIDDEN):
        dnb_h[i] = Float16(
            Float64(Int(_next_rand(rng) & 63) - 32) / 64.0
        ) if has_down_bias else Float16(0)

    # Reference, per sorted row: partial[p] = down(act(gate_up(x))) in fp16.
    var partial = List(length=total * HIDDEN, fill=Float64(0))
    var wgu = List(length=2 * leg * HIDDEN, fill=Float32(0))
    var wdn = List(length=HIDDEN * moe_dim, fill=Float32(0))
    var act_row = List(length=moe_dim, fill=Float64(0))
    for a in range(NUM_ACTIVE):
        var lo = Int(starts_h[pos[a]])
        var hi = Int(starts_h[pos[a] + 1])
        if lo == hi:
            continue
        _decode_grid(
            gu_h.unsafe_offset(a * gu_unit), wgu.unsafe_ptr(), 2 * leg, HIDDEN
        )
        _decode_grid(
            dn_h.unsafe_offset(a * dn_unit), wdn.unsafe_ptr(), HIDDEN, moe_dim
        )
        for p in range(lo, hi):
            for j in range(moe_dim):
                var g = Float64(0)
                var u = Float64(0)
                for c in range(HIDDEN):
                    var xv = Float64(a_h[p * HIDDEN + c])
                    g += xv * Float64(wgu[j * HIDDEN + c])
                    u += xv * Float64(wgu[(leg + j) * HIDDEN + c])
                var gb = _half(g)
                var ub = _half(u)
                comptime if has_gu_bias:
                    gb = _half(gb + Float64(gub_h[a * 2 * leg + j]))
                    ub = _half(ub + Float64(gub_h[a * 2 * leg + leg + j]))
                var gc = min(gb, Float64(OAI_LIMIT))
                var uc = min(max(ub, -Float64(OAI_LIMIT)), Float64(OAI_LIMIT))
                act_row[j] = _half(
                    gc / (1.0 + exp(-Float64(OAI_ALPHA) * gc)) * (uc + 1.0)
                )
            for n in range(HIDDEN):
                var d = Float64(0)
                for j in range(moe_dim):
                    d += act_row[j] * Float64(wdn[n * moe_dim + j])
                var pr = _half(d)
                comptime if has_down_bias:
                    pr = _half(pr + Float64(dnb_h[a * HIDDEN + n]))
                partial[p * HIDDEN + n] = pr

    var ref_c = List(length=num_tokens * HIDDEN, fill=Float64(0))
    var absmax = Float64(0)
    for t in range(num_tokens):
        for n in range(HIDDEN):
            var acc = Float64(0)
            for k in range(TOP_K):
                var p = Int(restore_h[t * TOP_K + k])
                acc += Float64(w_h[t * TOP_K + k]) * partial[p * HIDDEN + n]
            ref_c[t * HIDDEN + n] = acc
            absmax = max(absmax, abs(acc))

    var got = List(length=num_tokens * HIDDEN, fill=Float16(0))
    with DeviceContext.qaic() as ctx:
        var a_len = num_tokens * HIDDEN if gather else total * HIDDEN
        var a_d = ctx.enqueue_create_buffer[.float16](a_len)
        var w_d = ctx.enqueue_create_buffer[.float16](total)
        var gu_d = ctx.enqueue_create_buffer[.uint8](NUM_ACTIVE * gu_unit)
        var dn_d = ctx.enqueue_create_buffer[.uint8](NUM_ACTIVE * dn_unit)
        var starts_d = ctx.enqueue_create_buffer[.uint32](NUM_SLOTS + 1)
        var eids_d = ctx.enqueue_create_buffer[.int32](NUM_SLOTS)
        var restore_d = ctx.enqueue_create_buffer[.uint32](total)
        var teo_d = ctx.enqueue_create_buffer[.uint32](total)
        var partials_d = ctx.enqueue_create_buffer[.float16](total * HIDDEN)
        var c_d = ctx.enqueue_create_buffer[.float16](num_tokens * HIDDEN)
        var gub_d = ctx.enqueue_create_buffer[.float16](
            NUM_ACTIVE * 2 * leg if has_gu_bias else 1
        )
        var dnb_d = ctx.enqueue_create_buffer[.float16](
            NUM_ACTIVE * HIDDEN if has_down_bias else 1
        )
        comptime if has_gu_bias:
            ctx.enqueue_copy(gub_d, gub_h)
        comptime if has_down_bias:
            ctx.enqueue_copy(dnb_d, dnb_h)
        if gather:
            ctx.enqueue_copy(a_d, x_h)
        else:
            ctx.enqueue_copy(a_d, a_h)
        ctx.enqueue_copy(w_d, w_h)
        ctx.enqueue_copy(gu_d, gu_h)
        ctx.enqueue_copy(dn_d, dn_h)
        ctx.enqueue_copy(starts_d, starts_h)
        ctx.enqueue_copy(eids_d, eids_h)
        ctx.enqueue_copy(restore_d, restore_h)
        ctx.enqueue_copy(teo_d, teo_h)
        ctx.synchronize()
        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var w_p = w_d.unsafe_ptr().as_unsafe_any_origin()
        var gu_p = gu_d.unsafe_ptr().as_unsafe_any_origin()
        var dn_p = dn_d.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_d.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_d.unsafe_ptr().as_unsafe_any_origin()
        var restore_p = restore_d.unsafe_ptr().as_unsafe_any_origin()
        var teo_p = teo_d.unsafe_ptr().as_unsafe_any_origin()
        var partials_p = partials_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
        var gub_opt: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None
        var dnb_opt: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None
        comptime if has_gu_bias:
            gub_opt = gub_d.unsafe_ptr().as_unsafe_any_origin()
        comptime if has_down_bias:
            dnb_opt = dnb_d.unsafe_ptr().as_unsafe_any_origin()
        if gather:
            ffn_gemv_combine_dispatch[
                TOP_K=TOP_K,
                loss_scale_recip=1,
                act=act,
                B_MXFP4=True,
                A_GATHER=True,
                HAS_GU_BIAS=has_gu_bias,
                HAS_DOWN_BIAS=has_down_bias,
            ](
                ctx,
                a_p,
                gu_p,
                dn_p,
                c_p,
                partials_p,
                starts_p,
                eids_p,
                restore_p,
                w_p,
                NUM_SLOTS,
                HIDDEN,
                moe_dim,
                num_tokens,
                teo_p,
                gub_opt,
                dnb_opt,
            )
        else:
            ffn_gemv_combine_dispatch[
                TOP_K=TOP_K,
                loss_scale_recip=1,
                act=act,
                B_MXFP4=True,
                HAS_GU_BIAS=has_gu_bias,
                HAS_DOWN_BIAS=has_down_bias,
            ](
                ctx,
                a_p,
                gu_p,
                dn_p,
                c_p,
                partials_p,
                starts_p,
                eids_p,
                restore_p,
                w_p,
                NUM_SLOTS,
                HIDDEN,
                moe_dim,
                num_tokens,
                gu_bias=gub_opt,
                down_bias=dnb_opt,
            )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = w_d^
        _ = gu_d^
        _ = dn_d^
        _ = starts_d^
        _ = eids_d^
        _ = restore_d^
        _ = teo_d^
        _ = partials_d^
        _ = c_d^
        _ = gub_d^
        _ = dnb_d^

    # fp16 rounding of the stored gate|up, the fp16 activation and each
    # expert's fp16 partial put the error near 1e-3 of the output scale; a
    # wrong tile, row or expert is O(1) of it.
    var tol = 0.02 * absmax + 1e-4
    var max_err = Float64(0)
    var bad = 0
    for i in range(num_tokens * HIDDEN):
        var err = abs(Float64(got[i]) - ref_c[i])
        max_err = max(max_err, err)
        if err > tol:
            bad += 1
    print(
        label,
        "tokens=",
        num_tokens,
        "gather=",
        gather,
        "absmax=",
        absmax,
        "max_err=",
        max_err,
        "bad=",
        bad,
    )
    assert_true(absmax > 0.0, label + ": degenerate reference")
    assert_true(bad == 0, label + ": output differs from the reference")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = starts_h^
    _ = eids_h^
    _ = restore_h^
    _ = teo_h^
    _ = x_h^
    _ = gub_h^
    _ = dnb_h^
    _ = a_h^
    _ = w_h^


def _run_moe_dim[
    moe_dim: Int, has_gu_bias: Bool = False, has_down_bias: Bool = False
](label: String, scale_lo: Int, scale_hi: Int, tokens: List[Int]) raises:
    comptime leg = ceildiv(moe_dim, TILE_ROWS) * TILE_ROWS
    comptime gu_unit = _grid_bytes(2 * leg, HIDDEN)
    comptime dn_unit = _grid_bytes(HIDDEN, moe_dim)
    var rng = UInt32(0x4D58F4) ^ UInt32(moe_dim * 31 + scale_lo)
    var gu_h = List(length=NUM_ACTIVE * gu_unit, fill=UInt8(0))
    var dn_h = List(length=NUM_ACTIVE * dn_unit, fill=UInt8(0))
    for a in range(NUM_ACTIVE):
        _build_grid(
            rng,
            gu_h.unsafe_ptr().unsafe_offset(a * gu_unit),
            2 * leg,
            HIDDEN,
            scale_lo,
            scale_hi,
        )
        _build_grid(
            rng,
            dn_h.unsafe_ptr().unsafe_offset(a * dn_unit),
            HIDDEN,
            moe_dim,
            scale_lo,
            scale_hi,
        )
    for t in tokens:
        _check[moe_dim, has_gu_bias, has_down_bias](
            label, t, False, gu_h.unsafe_ptr(), dn_h.unsafe_ptr(), rng
        )
        _check[moe_dim, has_gu_bias, has_down_bias](
            label, t, True, gu_h.unsafe_ptr(), dn_h.unsafe_ptr(), rng
        )


def main() raises:
    # The arm bound at the model's shapes. The HMX arm does not exist for
    # MXFP4, so anything past these rows must be refused by the op.
    assert_true(
        FFN_GEMV_ARM_MAX_ROWS == 16 * TOP_K,
        "decode cap is no longer 16 tokens at top_k 4",
    )
    comptime for moe_dim in [768, 576]:
        comptime for gather in [False, True]:
            assert_true(
                ffn_gemv_arm_applies[B_MXFP4=True, A_GATHER=gather](
                    DRAGONFLY_NUM_CORES, NUM_SLOTS, 16 * TOP_K, HIDDEN, moe_dim
                ),
                "16 tokens must take the GEMV arm",
            )
            assert_true(
                not ffn_gemv_arm_applies[B_MXFP4=True, A_GATHER=gather](
                    DRAGONFLY_NUM_CORES, NUM_SLOTS, 17 * TOP_K, HIDDEN, moe_dim
                ),
                "17 tokens must fall outside the GEMV arm",
            )
            assert_true(
                not ffn_gemv_arm_applies[B_MXFP4=True, A_GATHER=gather](
                    DRAGONFLY_NUM_CORES, NUM_SLOTS, 69, HIDDEN, moe_dim
                ),
                "69 rows must fall outside the GEMV arm",
            )

    comptime for moe_dim in [768, 576]:
        assert_true(
            ffn_gemv_arm_applies[
                B_MXFP4=True,
                A_GATHER=True,
                HAS_GU_BIAS=True,
                HAS_DOWN_BIAS=True,
            ](DRAGONFLY_NUM_CORES, NUM_SLOTS, 16 * TOP_K, HIDDEN, moe_dim),
            "16 tokens with both biases must take the GEMV arm",
        )

    var decode_tokens = List[Int]()
    decode_tokens.append(1)
    decode_tokens.append(4)
    decode_tokens.append(16)
    _run_moe_dim[768]("moe_dim 768", 116, 120, decode_tokens)
    _run_moe_dim[576]("moe_dim 576", 116, 120, decode_tokens)

    # Larger scales push gate and up past the swigluoai limit of 7.
    var clamp_tokens = List[Int]()
    clamp_tokens.append(4)
    _run_moe_dim[768]("moe_dim 768 clamp", 123, 125, clamp_tokens)

    # Biases: both together at both shards, then each alone.
    _run_moe_dim[768, True, True]("moe_dim 768 bias", 116, 120, decode_tokens)
    _run_moe_dim[576, True, True]("moe_dim 576 bias", 116, 120, decode_tokens)
    var one_batch = List[Int]()
    one_batch.append(4)
    _run_moe_dim[768, True, False]("moe_dim 768 gu bias", 116, 120, one_batch)
    _run_moe_dim[768, False, True]("moe_dim 768 down bias", 116, 120, one_batch)
    print("All ffn mega moe mxfp4 tests passed.")
