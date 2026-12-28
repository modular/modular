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
"""Bit gate for `ffn_layer_gemv_dispatch`: its `[mlp | moe]` halves must equal,
to the bit, the two stand-alone ops it merges -- `ffn_shared_gemv_dispatch` for
the shared MLP and `ffn_gemv_combine_dispatch` (decode) or
`ffn_mega_combine_dispatch` (prefill, the same fallback the merged dispatch
takes) for the experts -- on the same grids, routing and activations. The merged
kernel runs the stand-alone ops' own per-tile helpers, so only the dealing
differs and every element must agree.

Grids are random codes and scale bytes on the fixed chunk grid
(`test_ffn_shared_gemv_mxfp6.mojo`'s builder). Routing is random over the
active experts, as `test_ffn_mega_moe.mojo` draws it.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ffn_layer_gemv_mxfp6.mojo.test
"""

from std.math import abs, ceildiv
from std.memory import bitcast
from std.testing import assert_true

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ffn_mega_moe import (
    FFN_GEMV_ARM_MAX_ROWS,
    ffn_gemv_combine_dispatch,
    ffn_layer_gemv_applies,
    ffn_layer_gemv_dispatch,
    ffn_mega_combine_dispatch,
    ffn_select_tile,
    ffn_shared_gemv_dispatch,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_bytes(N: Int, K: Int) -> Int:
    return ceildiv(N, TILE_ROWS) * ceildiv(K, CHUNK_K) * CHUNK_BYTES


def _build_grid(mut rng: UInt32, grid: MutPointer[UInt8, _], N: Int, K: Int):
    """One `[ceildiv(N, 32)] x [ceildiv(K, 128)]` chunk grid of random codes
    and scale bytes."""
    var T = ceildiv(N, TILE_ROWS)
    var CPT = ceildiv(K, CHUNK_K)
    var tile_bytes = CPT * CHUNK_BYTES
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(T):
        for ci in range(CPT):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = UInt8(_next_rand(rng) & 63) << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(), grid.unsafe_offset(base + CHUNK_SCALES)
            )


def _check[
    TOP_K: Int, hidden: Int, inter: Int, moe_dim: Int
](
    num_tokens: Int,
    num_slots: Int,
    num_active: Int,
    label: String,
    fixed_route: List[Int] = List[Int](),
) raises:
    comptime leg_s = ceildiv(inter, TILE_ROWS) * TILE_ROWS
    comptime leg_e = ceildiv(moe_dim, TILE_ROWS) * TILE_ROWS
    var total_tokens = num_tokens * TOP_K
    var rng = UInt32(0x1A7E12) ^ UInt32(num_tokens * 977 + num_active)

    # Routing, as test_ffn_mega_moe.mojo draws it: `num_active` experts at
    # spread slots, each token picking TOP_K distinct ones.
    var pos = List[Int]()
    for a in range(num_active):
        pos.append(a * num_slots // num_active)
    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            var a = Int(_next_rand(rng) % UInt32(num_active))
            var dup = False
            for c in chosen:
                if c == a:
                    dup = True
            if not dup:
                chosen.append(a)
        for c in chosen:
            route.append(c)
    if len(fixed_route) == total_tokens:
        route = fixed_route.copy()
    var m_per_slot = List[Int]()
    var eid_list = List[Int]()
    for _ in range(num_slots):
        m_per_slot.append(0)
        eid_list.append(-1)
    for a in range(num_active):
        eid_list[pos[a]] = a
    for i in range(total_tokens):
        m_per_slot[pos[route[i]]] += 1
    var starts_h = List(length=num_slots + 1, fill=UInt32(0))
    var eids_h = List(length=num_slots, fill=Int32(0))
    for e in range(num_slots):
        starts_h[e + 1] = starts_h[e] + UInt32(m_per_slot[e])
        eids_h[e] = Int32(eid_list[e])
    var cursor = List[Int]()
    for e in range(num_slots):
        cursor.append(Int(starts_h[e]))
    var order = List[Int]()
    for _ in range(total_tokens):
        order.append(0)
    for i in range(total_tokens):
        var slot = pos[route[i]]
        order[cursor[slot]] = i
        cursor[slot] += 1
    var restore_h = List(length=total_tokens, fill=UInt32(0))
    var teo_h = List(length=total_tokens, fill=UInt32(0))
    for p in range(total_tokens):
        restore_h[order[p]] = UInt32(p)
        teo_h[p] = UInt32(order[p])

    var x_h = List(length=num_tokens * hidden, fill=Float16(0))
    var a_h = List(length=total_tokens * hidden, fill=Float16(0))
    var w_h = List(length=total_tokens, fill=Float16(0))
    for i in range(num_tokens * hidden):
        x_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)
    for i in range(total_tokens * hidden):
        a_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)
    for i in range(total_tokens):
        w_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 2048.0 + 0.25)

    var sgu_bytes = _grid_bytes(2 * leg_s, hidden)
    var sdn_bytes = _grid_bytes(hidden, inter)
    var egu_unit = _grid_bytes(2 * leg_e, hidden)
    var edn_unit = _grid_bytes(hidden, moe_dim)
    var sgu_h = List(length=sgu_bytes, fill=UInt8(0))
    var sdn_h = List(length=sdn_bytes, fill=UInt8(0))
    var egu_h = List(length=num_active * egu_unit, fill=UInt8(0))
    var edn_h = List(length=num_active * edn_unit, fill=UInt8(0))
    _build_grid(rng, sgu_h.unsafe_ptr(), 2 * leg_s, hidden)
    _build_grid(rng, sdn_h.unsafe_ptr(), hidden, inter)
    for e in range(num_active):
        _build_grid(
            rng,
            egu_h.unsafe_ptr().unsafe_offset(e * egu_unit),
            2 * leg_e,
            hidden,
        )
        _build_grid(
            rng, edn_h.unsafe_ptr().unsafe_offset(e * edn_unit), hidden, moe_dim
        )

    var ref_lo = List(length=num_tokens * hidden, fill=Float16(0))
    var ref_hi = List(length=num_tokens * hidden, fill=Float16(0))
    var got = List(length=num_tokens * 2 * hidden, fill=Float16(0))
    var decode = ffn_layer_gemv_applies(
        DRAGONFLY_NUM_CORES,
        num_slots,
        num_tokens,
        TOP_K,
        hidden,
        inter,
        moe_dim,
    )

    with DeviceContext.qaic() as ctx:
        var x_d = ctx.enqueue_create_buffer[.float16](num_tokens * hidden)
        var a_d = ctx.enqueue_create_buffer[.float16](total_tokens * hidden)
        var w_d = ctx.enqueue_create_buffer[.float16](total_tokens)
        var sgu_d = ctx.enqueue_create_buffer[.uint8](sgu_bytes)
        var sdn_d = ctx.enqueue_create_buffer[.uint8](sdn_bytes)
        var egu_d = ctx.enqueue_create_buffer[.uint8](num_active * egu_unit)
        var edn_d = ctx.enqueue_create_buffer[.uint8](num_active * edn_unit)
        var starts_d = ctx.enqueue_create_buffer[.uint32](num_slots + 1)
        var eids_d = ctx.enqueue_create_buffer[.int32](num_slots)
        var restore_d = ctx.enqueue_create_buffer[.uint32](total_tokens)
        var teo_d = ctx.enqueue_create_buffer[.uint32](total_tokens)
        var gus_d = ctx.enqueue_create_buffer[.float16](num_tokens * 2 * leg_s)
        var gue_d = ctx.enqueue_create_buffer[.float16](
            total_tokens * 2 * leg_e
        )
        var partials_d = ctx.enqueue_create_buffer[.float16](
            total_tokens * hidden
        )
        var lo_d = ctx.enqueue_create_buffer[.float16](num_tokens * hidden)
        var hi_d = ctx.enqueue_create_buffer[.float16](num_tokens * hidden)
        var c_d = ctx.enqueue_create_buffer[.float16](num_tokens * 2 * hidden)
        ctx.enqueue_copy(x_d, x_h)
        ctx.enqueue_copy(a_d, a_h)
        ctx.enqueue_copy(w_d, w_h)
        ctx.enqueue_copy(sgu_d, sgu_h)
        ctx.enqueue_copy(sdn_d, sdn_h)
        ctx.enqueue_copy(egu_d, egu_h)
        ctx.enqueue_copy(edn_d, edn_h)
        ctx.enqueue_copy(starts_d, starts_h)
        ctx.enqueue_copy(eids_d, eids_h)
        ctx.enqueue_copy(restore_d, restore_h)
        ctx.enqueue_copy(teo_d, teo_h)
        ctx.synchronize()
        var x_p = x_d.unsafe_ptr().as_unsafe_any_origin()
        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var w_p = w_d.unsafe_ptr().as_unsafe_any_origin()
        var sgu_p = sgu_d.unsafe_ptr().as_unsafe_any_origin()
        var sdn_p = sdn_d.unsafe_ptr().as_unsafe_any_origin()
        var egu_p = egu_d.unsafe_ptr().as_unsafe_any_origin()
        var edn_p = edn_d.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_d.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_d.unsafe_ptr().as_unsafe_any_origin()
        var restore_p = restore_d.unsafe_ptr().as_unsafe_any_origin()
        var teo_p = teo_d.unsafe_ptr().as_unsafe_any_origin()
        var gus_p = gus_d.unsafe_ptr().as_unsafe_any_origin()
        var gue_p = gue_d.unsafe_ptr().as_unsafe_any_origin()

        # References: the two stand-alone ops.
        ffn_shared_gemv_dispatch[loss_scale_recip=1](
            ctx,
            lo_d.unsafe_ptr().as_unsafe_any_origin(),
            x_p,
            sgu_p,
            sdn_p,
            gus_p,
            num_tokens,
            hidden,
            inter,
        )
        if decode:
            ffn_gemv_combine_dispatch[TOP_K=TOP_K, loss_scale_recip=1](
                ctx,
                a_p,
                egu_p,
                edn_p,
                hi_d.unsafe_ptr().as_unsafe_any_origin(),
                partials_d.unsafe_ptr().as_unsafe_any_origin(),
                starts_p,
                eids_p,
                restore_p,
                w_p,
                num_slots,
                hidden,
                moe_dim,
                num_tokens,
            )
        else:
            var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, True)
            ffn_mega_combine_dispatch[
                TOP_K=TOP_K, loss_scale_recip=1, B_MXFP6=True
            ](
                ctx,
                a_p,
                egu_p.unsafe_bitcast[Float16](),
                edn_p.unsafe_bitcast[Float16](),
                hi_d.unsafe_ptr().as_unsafe_any_origin(),
                partials_d.unsafe_ptr().as_unsafe_any_origin(),
                starts_p,
                eids_p,
                restore_p,
                w_p,
                teo_p,
                num_slots,
                hidden,
                moe_dim,
                cfg.mc,
                cfg.kc1,
                cfg.nc2,
                cfg.ncg,
                cfg.ncgu,
                num_tokens,
                total_tokens,
                cfg.hmx_strips,
                cfg.nc1,
                cfg.arb,
                cfg.a_stages,
                cfg.bd_slots,
            )
        ctx.synchronize()
        ctx.enqueue_copy(ref_lo, lo_d)
        ctx.enqueue_copy(ref_hi, hi_d)
        ctx.synchronize()

        ffn_layer_gemv_dispatch[
            TOP_K=TOP_K, loss_scale_recip_s=1, loss_scale_recip_e=1
        ](
            ctx,
            c_d.unsafe_ptr().as_unsafe_any_origin(),
            x_p,
            a_p,
            sgu_p,
            sdn_p,
            egu_p,
            edn_p,
            gus_p,
            gue_p,
            starts_p,
            eids_p,
            restore_p,
            w_p,
            teo_p,
            num_slots,
            hidden,
            inter,
            moe_dim,
            num_tokens,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()
        _ = x_d^
        _ = a_d^
        _ = w_d^
        _ = sgu_d^
        _ = sdn_d^
        _ = egu_d^
        _ = edn_d^
        _ = starts_d^
        _ = eids_d^
        _ = restore_d^
        _ = teo_d^
        _ = gus_d^
        _ = gue_d^
        _ = partials_d^
        _ = lo_d^
        _ = hi_d^
        _ = c_d^

    var bad_lo = 0
    var bad_hi = 0
    var absmax: Float32 = 0.0
    for t in range(num_tokens):
        for c in range(hidden):
            var g_lo = got[t * 2 * hidden + c]
            var g_hi = got[t * 2 * hidden + hidden + c]
            var r_lo = ref_lo[t * hidden + c]
            var r_hi = ref_hi[t * hidden + c]
            if bitcast[.uint16, 1](g_lo) != bitcast[.uint16, 1](r_lo):
                bad_lo += 1
            if bitcast[.uint16, 1](g_hi) != bitcast[.uint16, 1](r_hi):
                bad_hi += 1
            if abs(Float32(r_lo)) > absmax:
                absmax = abs(Float32(r_lo))
            if abs(Float32(r_hi)) > absmax:
                absmax = abs(Float32(r_hi))
    print(
        label,
        "tokens=",
        num_tokens,
        "fused kernel" if decode else "prefill fallback",
        "-> shared bits_differ",
        bad_lo,
        "experts bits_differ",
        bad_hi,
        "(absmax",
        absmax,
        ")",
    )
    assert_true(bad_lo == 0 and bad_hi == 0, label)
    assert_true(absmax > 0.0, label + ": degenerate reference")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = starts_h^
    _ = eids_h^
    _ = restore_h^
    _ = teo_h^
    _ = x_h^
    _ = a_h^
    _ = w_h^
    _ = sgu_h^
    _ = sdn_h^
    _ = egu_h^
    _ = edn_h^


def main() raises:
    # Gemma4-26B-A4B per device at TP=4: shared 528, experts 176 of 128.
    _check[8, 2816, 528, 176](1, 128, 8, "gemma4 tp4 decode")
    _check[8, 2816, 528, 176](4, 128, 20, "gemma4 tp4 batch 4")
    _check[8, 2816, 528, 176](
        FFN_GEMV_ARM_MAX_ROWS // 8, 128, 24, "gemma4 tp4 row cap"
    )
    _check[8, 2816, 528, 176](
        FFN_GEMV_ARM_MAX_ROWS // 8 + 1, 128, 24, "gemma4 tp4 prefill fallback"
    )
    _check[3, 384, 96, 48](5, 9, 6, "small top_k=3")
    _check[8, 2816, 528, 176](20, 128, 8, "prefill 20 tokens, 8 active (skew)")
    _check[8, 2816, 528, 176](20, 128, 128, "prefill 20 tokens, 128 active")
    _check[8, 2816, 528, 176](20, 128, 9, "prefill 20 tokens, 9 active")
    # The routing of a real 20-token prefill step (layer 25 of the 26B-A4B
    # checkpoint) whose expert op hung on device: 57 active experts, at most
    # 14 tokens on one.
    var real_route: List[Int] = [
        17,
        75,
        31,
        53,
        35,
        50,
        125,
        3,
        16,
        57,
        37,
        13,
        31,
        85,
        107,
        89,
        75,
        61,
        124,
        63,
        81,
        116,
        118,
        54,
        36,
        7,
        63,
        42,
        56,
        26,
        18,
        54,
        103,
        86,
        47,
        102,
        34,
        54,
        55,
        16,
        4,
        78,
        118,
        44,
        25,
        7,
        11,
        42,
        42,
        78,
        36,
        28,
        11,
        52,
        47,
        7,
        25,
        28,
        20,
        22,
        82,
        29,
        120,
        9,
        113,
        46,
        120,
        29,
        28,
        108,
        22,
        25,
        28,
        120,
        24,
        60,
        46,
        82,
        25,
        42,
        120,
        7,
        46,
        29,
        42,
        113,
        36,
        20,
        24,
        7,
        42,
        29,
        120,
        36,
        20,
        47,
        120,
        24,
        42,
        29,
        20,
        7,
        105,
        36,
        7,
        36,
        42,
        54,
        56,
        125,
        63,
        100,
        24,
        7,
        42,
        29,
        36,
        20,
        60,
        120,
        7,
        36,
        42,
        120,
        29,
        18,
        90,
        56,
        120,
        24,
        42,
        79,
        60,
        29,
        46,
        36,
        7,
        42,
        24,
        120,
        36,
        29,
        20,
        46,
        42,
        120,
        7,
        29,
        24,
        36,
        79,
        20,
        7,
        36,
        42,
        56,
        26,
        63,
        120,
        48,
    ]
    _check[8, 2816, 528, 176](
        20, 128, 128, "real prefill routing (layer 25)", fixed_route=real_route
    )
    print("All ffn layer gemv tests passed.")
