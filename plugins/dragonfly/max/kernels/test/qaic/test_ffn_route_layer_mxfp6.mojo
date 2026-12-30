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
"""Bit gate for `gemma4_moe_route_ffn_kernel`
(`moe.gemma4_moe_route_ffn`) against the two dispatches it
chains, `gemma4_moe_route_dispatch` then `ffn_layer_gemv_dispatch`, on the
same inputs: the feed-forward partials, the residual stream, the shared MLP
input, the expert input, the top-k indices and weights must all match to
the bit, since the composite runs those dispatches' own phase functions.
The `split` cases run the whole-layer kernel's variant instead: the body
with `split_combine`, then `_combine_expert_partials`, which must give the
same feed-forward partials (the expert input is then its scratch).

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ffn_route_layer_mxfp6.mojo.test
"""

from std.math import ceildiv
from std.memory import bitcast
from std.testing import assert_true
from std.utils.numerics import isfinite
from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.ffn_mega_moe import (
    ffn_layer_gemv_dispatch,
    gemma4_moe_route_ffn_body,
    gemma4_moe_route_ffn_kernel,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_layer_gemv import (
    _NUM_COMPUTE_THREADS,
    _combine_expert_partials,
    _p2_expert_worker,
    _p2_plan,
    ffn_layer_spans_applies,
    phase1_issue_first,
)
from builtin_kernels.qaic.gemma4_moe_route import gemma4_moe_route_dispatch
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.qshim import INVALID_UDMA_HANDLE

comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
# Scale exponents and the fills below keep every intermediate inside fp16 at
# hidden=2816; wider ones saturate the feed-forward output to inf, which then
# compares equal to itself and gates nothing.
comptime SCALE_LO: Int = 110
comptime SCALE_HI: Int = 118


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _fill(
    mut rng: UInt32,
    p: MutPointer[Float16, _],
    n: Int,
    scale: Float64,
    offset: Float64 = 0.0,
):
    for i in range(n):
        p.unsafe_offset(i)[] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5) * scale
            + offset
        )


def _grid_bytes(N: Int, K: Int) -> Int:
    return ceildiv(N, TILE_ROWS) * ceildiv(K, CHUNK_K) * CHUNK_BYTES


def _build_grid(mut rng: UInt32, grid: MutPointer[UInt8, _], N: Int, K: Int):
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


def _diff_f16(
    got: ImmPointer[Float16, _],
    want: ImmPointer[Float16, _],
    n: Int,
) -> Int:
    var bad = 0
    for i in range(n):
        if bitcast[.uint16, 1](got.unsafe_offset(i)[]) != bitcast[.uint16, 1](
            want.unsafe_offset(i)[]
        ):
            bad += 1
    return bad


def _route_ffn_test_kernel[
    E: Int, TOP_K: Int, num_cores: Int, split: Bool, early: Bool
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    attn: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
):
    """The composite's entry point, or with `split` the whole-layer
    kernel's split route+feed-forward and its expert combine; with `early`
    as the whole-layer kernel runs it, phase 1's first round issued first
    and dealt off core 0, and phase 2's transfers issued at phase 1's
    end."""
    comptime if split:
        var p1_first = phase1_issue_first[num_cores](
            W_sgu, hidden, inter
        ) if early else INVALID_UDMA_HANDLE
        gemma4_moe_route_ffn_body[
            num_cores=num_cores,
            E=E,
            TOP_K=TOP_K,
            gelu_scale_s=1.0,
            gelu_scale_e=1.0,
            split_combine=True,
            one_row=early,
            early_p1=early,
            early_p2=early,
        ](
            c,
            residual_out,
            mlp_in,
            expert_in,
            router_idx,
            router_weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            restore_token_order,
            token_expert_order,
            expert_x,
            router_in,
            scores,
            gu_s,
            gu_e,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            router_w,
            per_expert_scale,
            W_sgu,
            W_sdn,
            W_egu,
            W_edn,
            root,
            num_rows,
            hidden,
            inter,
            moe_dim,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
            p1_first,
        )
        global_barrier[num_cores]()
        _combine_expert_partials[num_cores, TOP_K](
            c, expert_in, router_weight, num_rows, hidden
        )
    else:
        gemma4_moe_route_ffn_kernel[
            num_cores=num_cores,
            E=E,
            TOP_K=TOP_K,
            gelu_scale_s=1.0,
            gelu_scale_e=1.0,
        ](
            c,
            residual_out,
            mlp_in,
            expert_in,
            router_idx,
            router_weight,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
            restore_token_order,
            token_expert_order,
            expert_x,
            router_in,
            scores,
            gu_s,
            gu_e,
            attn,
            residual,
            gamma_post,
            gamma_ffn,
            gamma_exp,
            router_scale,
            router_w,
            per_expert_scale,
            W_sgu,
            W_sdn,
            W_egu,
            W_edn,
            root,
            num_rows,
            hidden,
            inter,
            moe_dim,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )


def _check[
    E: Int,
    TOP_K: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    split: Bool = False,
    early: Bool = False,
](num_rows: Int, label: String, repeats: Int = 1) raises:
    comptime leg_s = ceildiv(inter, TILE_ROWS) * TILE_ROWS
    comptime leg_e = ceildiv(moe_dim, TILE_ROWS) * TILE_ROWS
    var rng = UInt32(0xC0A1E5) ^ UInt32(num_rows * 613 + E)
    var n = num_rows * hidden
    var total = num_rows * TOP_K
    var attn_h = List(length=n, fill=Float16(0))
    var res_h = List(length=n, fill=Float16(0))
    var g_post = List(length=hidden, fill=Float16(0))
    var g_ffn = List(length=hidden, fill=Float16(0))
    var g_exp = List(length=hidden, fill=Float16(0))
    var r_scale = List(length=hidden, fill=Float16(0))
    var r_w = List(length=E * hidden, fill=Float16(0))
    var pes = List(length=E, fill=Float16(0))
    _fill(rng, attn_h.unsafe_ptr(), n, 1.0)
    _fill(rng, res_h.unsafe_ptr(), n, 1.0)
    _fill(rng, g_post.unsafe_ptr(), hidden, 0.5, 1.0)
    _fill(rng, g_ffn.unsafe_ptr(), hidden, 0.5, 1.0)
    _fill(rng, g_exp.unsafe_ptr(), hidden, 0.5, 1.0)
    _fill(rng, r_scale.unsafe_ptr(), hidden, 2.0)
    _fill(rng, r_w.unsafe_ptr(), E * hidden, 0.2)
    _fill(rng, pes.unsafe_ptr(), E, 0.5, 1.0)
    var sgu_bytes = _grid_bytes(2 * leg_s, hidden)
    var sdn_bytes = _grid_bytes(hidden, inter)
    var egu_unit = _grid_bytes(2 * leg_e, hidden)
    var edn_unit = _grid_bytes(hidden, moe_dim)
    var sgu_h = List(length=sgu_bytes, fill=UInt8(0))
    var sdn_h = List(length=sdn_bytes, fill=UInt8(0))
    var egu_h = List(length=E * egu_unit, fill=UInt8(0))
    var edn_h = List(length=E * edn_unit, fill=UInt8(0))
    _build_grid(rng, sgu_h.unsafe_ptr(), 2 * leg_s, hidden)
    _build_grid(rng, sdn_h.unsafe_ptr(), hidden, inter)
    for e in range(E):
        _build_grid(
            rng,
            egu_h.unsafe_ptr().unsafe_offset(e * egu_unit),
            2 * leg_e,
            hidden,
        )
        _build_grid(
            rng, edn_h.unsafe_ptr().unsafe_offset(e * edn_unit), hidden, moe_dim
        )
    comptime eps: Float32 = 1e-6
    var root = Float16(Float64(hidden) ** -0.5)

    var ref_c = List(length=num_rows * 2 * hidden, fill=Float16(0))
    var ref_ro = List(length=n, fill=Float16(0))
    var ref_mi = List(length=n, fill=Float16(0))
    var ref_ei = List(length=total * hidden, fill=Float16(0))
    var ref_w = List(length=total, fill=Float16(0))
    var ref_idx = List(length=total, fill=Int32(0))
    var got_c = List(length=num_rows * 2 * hidden, fill=Float16(0))
    var got_ro = List(length=n, fill=Float16(0))
    var got_mi = List(length=n, fill=Float16(0))
    var got_ei = List(length=total * hidden, fill=Float16(0))
    var got_w = List(length=total, fill=Float16(0))
    var got_idx = List(length=total, fill=Int32(0))

    with DeviceContext.qaic() as ctx:
        var attn_d = ctx.enqueue_create_buffer[.float16](n)
        var res_d = ctx.enqueue_create_buffer[.float16](n)
        var gp_d = ctx.enqueue_create_buffer[.float16](hidden)
        var gf_d = ctx.enqueue_create_buffer[.float16](hidden)
        var ge_d = ctx.enqueue_create_buffer[.float16](hidden)
        var rs_d = ctx.enqueue_create_buffer[.float16](hidden)
        var rw_d = ctx.enqueue_create_buffer[.float16](E * hidden)
        var pes_d = ctx.enqueue_create_buffer[.float16](E)
        var sgu_d = ctx.enqueue_create_buffer[.uint8](sgu_bytes)
        var sdn_d = ctx.enqueue_create_buffer[.uint8](sdn_bytes)
        var egu_d = ctx.enqueue_create_buffer[.uint8](E * egu_unit)
        var edn_d = ctx.enqueue_create_buffer[.uint8](E * edn_unit)
        ctx.enqueue_copy(attn_d, attn_h)
        ctx.enqueue_copy(res_d, res_h)
        ctx.enqueue_copy(gp_d, g_post)
        ctx.enqueue_copy(gf_d, g_ffn)
        ctx.enqueue_copy(ge_d, g_exp)
        ctx.enqueue_copy(rs_d, r_scale)
        ctx.enqueue_copy(rw_d, r_w)
        ctx.enqueue_copy(pes_d, pes)
        ctx.enqueue_copy(sgu_d, sgu_h)
        ctx.enqueue_copy(sdn_d, sdn_h)
        ctx.enqueue_copy(egu_d, egu_h)
        ctx.enqueue_copy(edn_d, edn_h)
        ctx.synchronize()

        # Two complete output/scratch sets: one for the two dispatches,
        # one for the composite.
        var c_d = List[DeviceBuffer[DType.float16]]()
        var ro_d = List[DeviceBuffer[DType.float16]]()
        var mi_d = List[DeviceBuffer[DType.float16]]()
        var ei_d = List[DeviceBuffer[DType.float16]]()
        var idx_d = List[DeviceBuffer[DType.int32]]()
        var w_d = List[DeviceBuffer[DType.float16]]()
        var esi_d = List[DeviceBuffer[DType.uint32]]()
        var eid_d = List[DeviceBuffer[DType.int32]]()
        var usage_d = List[DeviceBuffer[DType.uint32]]()
        var restore_d = List[DeviceBuffer[DType.uint32]]()
        var teo_d = List[DeviceBuffer[DType.uint32]]()
        var ex_d = List[DeviceBuffer[DType.float16]]()
        var rin_d = List[DeviceBuffer[DType.float16]]()
        var sc_d = List[DeviceBuffer[DType.float16]]()
        var gus_d = List[DeviceBuffer[DType.float16]]()
        var gue_d = List[DeviceBuffer[DType.float16]]()
        for _ in range(2):
            c_d.append(
                ctx.enqueue_create_buffer[.float16](num_rows * 2 * hidden)
            )
            ro_d.append(ctx.enqueue_create_buffer[.float16](n))
            mi_d.append(ctx.enqueue_create_buffer[.float16](n))
            ei_d.append(ctx.enqueue_create_buffer[.float16](total * hidden))
            idx_d.append(ctx.enqueue_create_buffer[.int32](total))
            w_d.append(ctx.enqueue_create_buffer[.float16](total))
            esi_d.append(ctx.enqueue_create_buffer[.uint32](E + 1))
            eid_d.append(ctx.enqueue_create_buffer[.int32](E))
            usage_d.append(ctx.enqueue_create_buffer[.uint32](2))
            restore_d.append(ctx.enqueue_create_buffer[.uint32](total))
            teo_d.append(ctx.enqueue_create_buffer[.uint32](total))
            ex_d.append(ctx.enqueue_create_buffer[.float16](n))
            rin_d.append(ctx.enqueue_create_buffer[.float16](n))
            sc_d.append(ctx.enqueue_create_buffer[.float16](num_rows * E))
            gus_d.append(
                ctx.enqueue_create_buffer[.float16](num_rows * 2 * leg_s)
            )
            gue_d.append(ctx.enqueue_create_buffer[.float16](total * 2 * leg_e))
        ctx.synchronize()

        # Reference: the two stand-alone dispatches.
        gemma4_moe_route_dispatch[E=E, TOP_K=TOP_K](
            ctx,
            ro_d[0].unsafe_ptr().as_unsafe_any_origin(),
            mi_d[0].unsafe_ptr().as_unsafe_any_origin(),
            ei_d[0].unsafe_ptr().as_unsafe_any_origin(),
            idx_d[0].unsafe_ptr().as_unsafe_any_origin(),
            w_d[0].unsafe_ptr().as_unsafe_any_origin(),
            esi_d[0].unsafe_ptr().as_unsafe_any_origin(),
            eid_d[0].unsafe_ptr().as_unsafe_any_origin(),
            usage_d[0].unsafe_ptr().as_unsafe_any_origin(),
            restore_d[0].unsafe_ptr().as_unsafe_any_origin(),
            teo_d[0].unsafe_ptr().as_unsafe_any_origin(),
            ex_d[0].unsafe_ptr().as_unsafe_any_origin(),
            rin_d[0].unsafe_ptr().as_unsafe_any_origin(),
            sc_d[0].unsafe_ptr().as_unsafe_any_origin(),
            attn_d.unsafe_ptr().as_unsafe_any_origin(),
            res_d.unsafe_ptr().as_unsafe_any_origin(),
            gp_d.unsafe_ptr().as_unsafe_any_origin(),
            gf_d.unsafe_ptr().as_unsafe_any_origin(),
            ge_d.unsafe_ptr().as_unsafe_any_origin(),
            rs_d.unsafe_ptr().as_unsafe_any_origin(),
            rw_d.unsafe_ptr().as_unsafe_any_origin(),
            pes_d.unsafe_ptr().as_unsafe_any_origin(),
            root,
            num_rows,
            hidden,
            eps,
            eps,
            eps,
            eps,
        )
        ffn_layer_gemv_dispatch[
            TOP_K=TOP_K,
            loss_scale_recip_s=1,
            loss_scale_recip_e=1,
            num_cores=num_cores,
        ](
            ctx,
            c_d[0].unsafe_ptr().as_unsafe_any_origin(),
            mi_d[0].unsafe_ptr().as_unsafe_any_origin(),
            ei_d[0].unsafe_ptr().as_unsafe_any_origin(),
            sgu_d.unsafe_ptr().as_unsafe_any_origin(),
            sdn_d.unsafe_ptr().as_unsafe_any_origin(),
            egu_d.unsafe_ptr().as_unsafe_any_origin(),
            edn_d.unsafe_ptr().as_unsafe_any_origin(),
            gus_d[0].unsafe_ptr().as_unsafe_any_origin(),
            gue_d[0].unsafe_ptr().as_unsafe_any_origin(),
            esi_d[0].unsafe_ptr().as_unsafe_any_origin(),
            eid_d[0].unsafe_ptr().as_unsafe_any_origin(),
            restore_d[0].unsafe_ptr().as_unsafe_any_origin(),
            w_d[0].unsafe_ptr().as_unsafe_any_origin(),
            teo_d[0].unsafe_ptr().as_unsafe_any_origin(),
            E,
            hidden,
            inter,
            moe_dim,
            num_rows,
        )
        ctx.synchronize()

        # The composite kernel.
        comptime npu_fn = _route_ffn_test_kernel[
            E, TOP_K, num_cores, split, early
        ]
        var compiled = ctx.compile_function[npu_fn]()
        for _ in range(repeats):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=num_cores),
                compiled,
                c_d[1].unsafe_ptr().as_unsafe_any_origin(),
                ro_d[1].unsafe_ptr().as_unsafe_any_origin(),
                mi_d[1].unsafe_ptr().as_unsafe_any_origin(),
                ei_d[1].unsafe_ptr().as_unsafe_any_origin(),
                idx_d[1].unsafe_ptr().as_unsafe_any_origin(),
                w_d[1].unsafe_ptr().as_unsafe_any_origin(),
                esi_d[1].unsafe_ptr().as_unsafe_any_origin(),
                eid_d[1].unsafe_ptr().as_unsafe_any_origin(),
                usage_d[1].unsafe_ptr().as_unsafe_any_origin(),
                restore_d[1].unsafe_ptr().as_unsafe_any_origin(),
                teo_d[1].unsafe_ptr().as_unsafe_any_origin(),
                ex_d[1].unsafe_ptr().as_unsafe_any_origin(),
                rin_d[1].unsafe_ptr().as_unsafe_any_origin(),
                sc_d[1].unsafe_ptr().as_unsafe_any_origin(),
                gus_d[1].unsafe_ptr().as_unsafe_any_origin(),
                gue_d[1].unsafe_ptr().as_unsafe_any_origin(),
                attn_d.unsafe_ptr().as_unsafe_any_origin(),
                res_d.unsafe_ptr().as_unsafe_any_origin(),
                gp_d.unsafe_ptr().as_unsafe_any_origin(),
                gf_d.unsafe_ptr().as_unsafe_any_origin(),
                ge_d.unsafe_ptr().as_unsafe_any_origin(),
                rs_d.unsafe_ptr().as_unsafe_any_origin(),
                rw_d.unsafe_ptr().as_unsafe_any_origin(),
                pes_d.unsafe_ptr().as_unsafe_any_origin(),
                sgu_d.unsafe_ptr().as_unsafe_any_origin(),
                sdn_d.unsafe_ptr().as_unsafe_any_origin(),
                egu_d.unsafe_ptr().as_unsafe_any_origin(),
                edn_d.unsafe_ptr().as_unsafe_any_origin(),
                root,
                num_rows,
                hidden,
                inter,
                moe_dim,
                eps,
                eps,
                eps,
                eps,
            )
        ctx.synchronize()
        ctx.enqueue_copy(ref_c, c_d[0])
        ctx.enqueue_copy(ref_ro, ro_d[0])
        ctx.enqueue_copy(ref_mi, mi_d[0])
        ctx.enqueue_copy(ref_ei, ei_d[0])
        ctx.enqueue_copy(ref_w, w_d[0])
        ctx.enqueue_copy(ref_idx, idx_d[0])
        ctx.enqueue_copy(got_c, c_d[1])
        ctx.enqueue_copy(got_ro, ro_d[1])
        ctx.enqueue_copy(got_mi, mi_d[1])
        ctx.enqueue_copy(got_ei, ei_d[1])
        ctx.enqueue_copy(got_w, w_d[1])
        ctx.enqueue_copy(got_idx, idx_d[1])
        ctx.synchronize()
        _ = attn_d^
        _ = res_d^
        _ = gp_d^
        _ = gf_d^
        _ = ge_d^
        _ = rs_d^
        _ = rw_d^
        _ = pes_d^
        _ = sgu_d^
        _ = sdn_d^
        _ = egu_d^
        _ = edn_d^

    var bad_c = _diff_f16(
        got_c.unsafe_ptr(), ref_c.unsafe_ptr(), num_rows * 2 * hidden
    )
    var bad_ro = _diff_f16(got_ro.unsafe_ptr(), ref_ro.unsafe_ptr(), n)
    var bad_mi = _diff_f16(got_mi.unsafe_ptr(), ref_mi.unsafe_ptr(), n)
    var bad_ei = 0 if split else _diff_f16(
        got_ei.unsafe_ptr(), ref_ei.unsafe_ptr(), total * hidden
    )
    var bad_w = _diff_f16(got_w.unsafe_ptr(), ref_w.unsafe_ptr(), total)
    var bad_idx = 0
    for i in range(total):
        if got_idx[i] != ref_idx[i]:
            bad_idx += 1
    var absmax: Float32 = 0.0
    var nonfinite = 0
    for i in range(num_rows * 2 * hidden):
        var v = Float32(ref_c[i])
        if not isfinite(v):
            nonfinite += 1
        if v < 0:
            v = -v
        if v > absmax:
            absmax = v
    print(
        label,
        "rows=",
        num_rows,
        "-> bits_differ: ffn",
        bad_c,
        "residual",
        bad_ro,
        "mlp_in",
        bad_mi,
        "expert_in",
        bad_ei,
        "weights",
        bad_w,
        "idx",
        bad_idx,
        "(ffn absmax",
        absmax,
        "non-finite",
        nonfinite,
        ")",
    )
    assert_true(
        bad_c == 0
        and bad_ro == 0
        and bad_mi == 0
        and bad_ei == 0
        and bad_w == 0
        and bad_idx == 0,
        label,
    )
    assert_true(absmax > 0.0, label + ": degenerate reference")
    assert_true(nonfinite == 0, label + ": reference overflowed")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = attn_h^
    _ = res_h^
    _ = g_post^
    _ = g_ffn^
    _ = g_exp^
    _ = r_scale^
    _ = r_w^
    _ = pes^
    _ = sgu_h^
    _ = sdn_h^
    _ = egu_h^
    _ = edn_h^


def _check_span_plan(
    num_cores: Int,
    total_tokens: Int,
    hidden: Int,
    expected_grouped: Bool,
    expected_rounds: Int,
    label: String,
) raises:
    var workers = num_cores * _NUM_COMPUTE_THREADS
    var plan = _p2_plan(
        workers,
        0,
        total_tokens,
        hidden,
        128,
        64,
        group_experts=True,
    )
    assert_true(plan.grouped == expected_grouped, label + ": grouping")
    var n_units = total_tokens * plan.n_spans
    assert_true(
        ceildiv(n_units, workers) == expected_rounds, label + ": rounds"
    )

    var unit_visits = List(length=n_units, fill=0)
    for nsp_id in range(num_cores):
        for thread_id in range(_NUM_COMPUTE_THREADS):
            var first = _p2_expert_worker(
                nsp_id, thread_id, num_cores, plan.grouped
            )
            for unit in range(first, n_units, workers):
                unit_visits[unit] += 1
    for visits in unit_visits:
        assert_true(visits == 1, label + ": unit coverage")

    var tile_visits = List(length=total_tokens * plan.row_tiles, fill=0)
    for unit in range(n_units):
        var slot = unit // plan.n_spans
        var first_tile = (unit % plan.n_spans) * plan.span_len
        var count = max(min(plan.span_len, plan.row_tiles - first_tile), 0)
        for tile in range(first_tile, first_tile + count):
            tile_visits[slot * plan.row_tiles + tile] += 1
    for visits in tile_visits:
        assert_true(visits == 1, label + ": tile coverage")

    if plan.grouped:
        for nsp_id in range(num_cores):
            for expert_round in range(expected_rounds):
                var local_slot = (
                    nsp_id * _NUM_COMPUTE_THREADS + expert_round * workers
                ) // plan.n_spans
                for thread_id in range(_NUM_COMPUTE_THREADS):
                    var unit = (
                        _p2_expert_worker(nsp_id, thread_id, num_cores, True)
                        + expert_round * workers
                    )
                    if unit < n_units:
                        assert_true(
                            unit // plan.n_spans == local_slot,
                            label + ": local slot",
                        )


def main() raises:
    assert_true(
        ffn_layer_spans_applies(4, 128, 1, 8, 2816, 528, 176),
        "four-core Gemma grouped launch budget",
    )
    _check_span_plan(16, 8, 2816, True, 1, "AI100 grouped")
    _check_span_plan(4, 8, 256, True, 2, "four-core grouped rounds")
    _check_span_plan(4, 3, 256, False, 1, "non-divisible fallback")
    _check_span_plan(4, 8, 2816, True, 2, "four-core Gemma grouped")
    _check[128, 8, 2816, 528, 176](1, "gemma4 tp4 decode")
    _check[128, 8, 2816, 528, 176](5, "gemma4 tp4 batch 5")
    _check[128, 8, 2816, 528, 176](8, "gemma4 tp4 batch 8")
    _check[8, 2, 256, 128, 64](3, "tiny")
    # Back-to-back launches, as a decode step issues them.
    _check[128, 8, 2816, 528, 176](
        1, "gemma4 tp4 decode x64 launches", repeats=64
    )
    _check[128, 8, 2816, 1056, 352](1, "gemma4 tp2 decode")
    # One expert span per worker at one row; several, through the span
    # double buffer, at five and eight.
    _check[128, 8, 2816, 528, 176, split=True](1, "gemma4 tp4 decode split")
    _check[128, 8, 2816, 528, 176, split=True](5, "gemma4 tp4 batch 5 split")
    _check[128, 8, 2816, 1056, 352, split=True](1, "gemma4 tp2 decode split")
    # Phase 1's first round issued early and dealt off core 0: 242 units,
    # 121 (some of the first round expert tiles) and 16 (under a round).
    _check[128, 8, 2816, 1056, 352, split=True, early=True](
        1, "gemma4 tp2 decode early"
    )
    _check[128, 8, 2816, 528, 176, split=True, early=True](
        1, "gemma4 tp4 decode early"
    )
    # TP1 has the largest grouped spans. The fused one-row launch takes the
    # early path only where `ffn_layer_spans_applies` admits it.
    if ffn_layer_spans_applies(DRAGONFLY_NUM_CORES, 128, 1, 8, 2816, 2112, 704):
        _check[128, 8, 2816, 2112, 704, split=True, early=True](
            1, "gemma4 tp1 decode early"
        )
    else:
        print("gemma4 tp1 decode early: skipped, VTCM budget")
    _check[8, 2, 256, 128, 64, split=True, early=True](1, "tiny early")
    _check[
        8,
        8,
        256,
        128,
        64,
        num_cores=4,
        split=True,
        early=True,
    ](1, "tiny four-core grouped rounds")
    _check[
        128,
        8,
        2816,
        528,
        176,
        num_cores=4,
        split=True,
        early=True,
    ](1, "gemma4 four-core grouped rounds")
    _check[
        8,
        3,
        256,
        128,
        64,
        num_cores=4,
        split=True,
        early=True,
    ](1, "tiny four-core non-divisible fallback")
    _check[128, 8, 2816, 1056, 352, split=True](8, "gemma4 tp2 batch 8 split")
    _check[8, 2, 256, 128, 64, split=True](3, "tiny split")
    print("All ffn route layer tests passed.")
