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
"""Bit gate for `gemma4_moe_route_dispatch` against the unfused chain it
replaces, each step the device op the graph runs: `rms_norm_fused_residual_add`
(post-attention norm + residual + pre-feed-forward norm), `rms_norm` (pre-expert
norm; the gate's weightless norm with a ones gamma), the two fp16 multiplies,
`gemv` (the router at decode) or `matmul` (prefill), `softmax`, `topk`,
`row_reduce` (the top-k sum), the fp16 divide and per-expert multiply,
`_moe_create_indices`, and a host gather. Every output must match to the bit.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_gemma4_moe_route.mojo.test
"""

from std.memory import bitcast
from std.testing import assert_true
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import elemwise_kernel
from builtin_kernels.qaic.gemma4_moe_route import (
    ROUTE_GEMV_MAX_ROWS,
    gemma4_moe_route_dispatch,
)
from builtin_kernels.qaic.matmul import matmul
from builtin_kernels.qaic.moe_create_indices import _moe_create_indices
from builtin_kernels.qaic.reduce import row_reduce
from builtin_kernels.qaic.rms_norm import rms_norm, rms_norm_fused_residual_add
from builtin_kernels.qaic.softmax.softmax import softmax
from builtin_kernels.qaic.topk import topk
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def _mul(
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[Float16, MutUnsafeAnyOrigin],
    size: Int,
    ctx: DeviceContext,
) raises:
    """`mo.mul`'s elementwise kernel, as `qaic.elemwise.add` dispatches its
    own op."""
    comptime func = elemwise_kernel[
        dtype=DType.float16, SIMD[DType.float16, _].__mul__, DRAGONFLY_NUM_CORES
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        output,
        a,
        b,
        size,
    )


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


def _count_diff_f16(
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


def _count_diff_u32(
    got: ImmPointer[UInt32, _],
    want: ImmPointer[UInt32, _],
    n: Int,
) -> Int:
    var bad = 0
    for i in range(n):
        if got.unsafe_offset(i)[] != want.unsafe_offset(i)[]:
            bad += 1
    return bad


def _check[
    E: Int, TOP_K: Int, length: Int
](num_rows: Int, label: String) raises:
    var rng = UInt32(0x60A7E) ^ UInt32(num_rows * 131 + E)
    var n = num_rows * length
    var total = num_rows * TOP_K
    var attn_h = List(length=n, fill=Float16(0))
    var res_h = List(length=n, fill=Float16(0))
    var g_post = List(length=length, fill=Float16(0))
    var g_ffn = List(length=length, fill=Float16(0))
    var g_exp = List(length=length, fill=Float16(0))
    var g_one = List(length=length, fill=Float16(1))
    var r_scale = List(length=length, fill=Float16(0))
    var r_w = List(length=E * length, fill=Float16(0))
    var pes = List(length=E, fill=Float16(0))
    _fill(rng, attn_h.unsafe_ptr(), n, 4.0)
    _fill(rng, res_h.unsafe_ptr(), n, 4.0)
    _fill(rng, g_post.unsafe_ptr(), length, 60.0)
    _fill(rng, g_ffn.unsafe_ptr(), length, 60.0)
    _fill(rng, g_exp.unsafe_ptr(), length, 60.0)
    _fill(rng, r_scale.unsafe_ptr(), length, 2.0)
    _fill(rng, r_w.unsafe_ptr(), E * length, 0.2)
    _fill(rng, pes.unsafe_ptr(), E, 0.5, 1.0)
    comptime eps_post: Float32 = 1e-6
    comptime eps_ffn: Float32 = 1e-6
    comptime eps_exp: Float32 = 2e-6
    comptime eps_gate: Float32 = 1e-6
    var root = Float16(Float64(length) ** -0.5)

    # Reference outputs.
    var ref_hid = List(length=n, fill=Float16(0))
    var ref_mlp = List(length=n, fill=Float16(0))
    var ref_expx = List(length=n, fill=Float16(0))
    var ref_w = List(length=total, fill=Float16(0))
    var ref_idx = List(length=total, fill=Int32(0))
    var ref_esi = List(length=E + 1, fill=UInt32(0))
    var ref_eid = List(length=E, fill=Int32(0))
    var ref_usage = List(length=2, fill=UInt32(0))
    var ref_restore = List(length=total, fill=UInt32(0))
    var ref_teo = List(length=total, fill=UInt32(0))
    var ref_expin = List(length=total * length, fill=Float16(0))
    # Fused outputs.
    var got_hid = List(length=n, fill=Float16(0))
    var got_mlp = List(length=n, fill=Float16(0))
    var got_expin = List(length=total * length, fill=Float16(0))
    var got_idx = List(length=total, fill=Int32(0))
    var got_w = List(length=total, fill=Float16(0))
    var got_esi = List(length=E + 1, fill=UInt32(0))
    var got_eid = List(length=E, fill=Int32(0))
    var got_usage = List(length=2, fill=UInt32(0))
    var got_restore = List(length=total, fill=UInt32(0))
    var got_teo = List(length=total, fill=UInt32(0))

    with DeviceContext.qaic() as ctx:
        var attn_d = ctx.enqueue_create_buffer[.float16](n)
        var res_d = ctx.enqueue_create_buffer[.float16](n)
        var gp_d = ctx.enqueue_create_buffer[.float16](length)
        var gf_d = ctx.enqueue_create_buffer[.float16](length)
        var ge_d = ctx.enqueue_create_buffer[.float16](length)
        var go_d = ctx.enqueue_create_buffer[.float16](length)
        var rs_d = ctx.enqueue_create_buffer[.float16](length)
        var rw_d = ctx.enqueue_create_buffer[.float16](E * length)
        var pes_d = ctx.enqueue_create_buffer[.float16](E)
        ctx.enqueue_copy(attn_d, attn_h)
        ctx.enqueue_copy(res_d, res_h)
        ctx.enqueue_copy(gp_d, g_post)
        ctx.enqueue_copy(gf_d, g_ffn)
        ctx.enqueue_copy(ge_d, g_exp)
        ctx.enqueue_copy(go_d, g_one)
        ctx.enqueue_copy(rs_d, r_scale)
        ctx.enqueue_copy(rw_d, r_w)
        ctx.enqueue_copy(pes_d, pes)
        ctx.synchronize()

        # ---- Reference chain ----
        var hid_d = ctx.enqueue_create_buffer[.float16](n)
        var mlp_d = ctx.enqueue_create_buffer[.float16](n)
        var expx_d = ctx.enqueue_create_buffer[.float16](n)
        var rin_d = ctx.enqueue_create_buffer[.float16](n)
        var rin2_d = ctx.enqueue_create_buffer[.float16](n)
        var rootv_d = ctx.enqueue_create_buffer[.float16](n)
        var scores_d = ctx.enqueue_create_buffer[.float16](num_rows * E)
        var probs_d = ctx.enqueue_create_buffer[.float16](num_rows * E)
        var vals_d = ctx.enqueue_create_buffer[.float16](total)
        var idx64_d = ctx.enqueue_create_buffer[.int64](total)
        var idx_d = ctx.enqueue_create_buffer[.int32](total)
        var sum_d = ctx.enqueue_create_buffer[.float16](num_rows)
        var w_d = ctx.enqueue_create_buffer[.float16](total)
        var esi_d = ctx.enqueue_create_buffer[.uint32](E + 1)
        var eid_d = ctx.enqueue_create_buffer[.int32](E)
        var usage_d = ctx.enqueue_create_buffer[.uint32](2)
        var restore_d = ctx.enqueue_create_buffer[.uint32](total)
        var teo_d = ctx.enqueue_create_buffer[.uint32](total)
        var rootv_h = List(length=n, fill=root)
        ctx.enqueue_copy(rootv_d, rootv_h)
        ctx.synchronize()
        rms_norm_fused_residual_add[num_cores=DRAGONFLY_NUM_CORES](
            mlp_d.unsafe_ptr().as_unsafe_any_origin(),
            hid_d.unsafe_ptr().as_unsafe_any_origin(),
            attn_d.unsafe_ptr().as_unsafe_any_origin(),
            res_d.unsafe_ptr().as_unsafe_any_origin(),
            gp_d.unsafe_ptr().as_unsafe_any_origin(),
            gf_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_post,
            eps_ffn,
            Float16(0),
            Float16(0),
            ctx,
        )
        rms_norm[num_cores=DRAGONFLY_NUM_CORES](
            hid_d.unsafe_ptr().as_unsafe_any_origin(),
            expx_d.unsafe_ptr().as_unsafe_any_origin(),
            ge_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_exp,
            Float16(0),
            ctx,
        )
        rms_norm[num_cores=DRAGONFLY_NUM_CORES](
            hid_d.unsafe_ptr().as_unsafe_any_origin(),
            rin_d.unsafe_ptr().as_unsafe_any_origin(),
            go_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_gate,
            Float16(0),
            ctx,
        )
        # `x * scale` with the [length] scale broadcast over rows, then
        # `* root`: two fp16 multiplies as the graph emits them.
        var scale_rows_h = List(length=n, fill=Float16(0))
        for r in range(num_rows):
            for k in range(length):
                scale_rows_h[r * length + k] = r_scale[k]
        var scale_rows_d = ctx.enqueue_create_buffer[.float16](n)
        ctx.enqueue_copy(scale_rows_d, scale_rows_h)
        ctx.synchronize()
        _mul(
            rin2_d.unsafe_ptr().as_unsafe_any_origin(),
            rin_d.unsafe_ptr().as_unsafe_any_origin(),
            scale_rows_d.unsafe_ptr().as_unsafe_any_origin(),
            n,
            ctx,
        )
        _mul(
            rin_d.unsafe_ptr().as_unsafe_any_origin(),
            rin2_d.unsafe_ptr().as_unsafe_any_origin(),
            rootv_d.unsafe_ptr().as_unsafe_any_origin(),
            n,
            ctx,
        )
        # `mo.matmul`'s dispatch: the fp16 GEMV at one row, HMX past it.
        matmul[num_cores=DRAGONFLY_NUM_CORES, tile_mode=1, b_transposed=True](
            scores_d.unsafe_ptr().as_unsafe_any_origin(),
            rin_d.unsafe_ptr().as_unsafe_any_origin(),
            rw_d.unsafe_ptr().as_unsafe_any_origin(),
            Int32(num_rows),
            Int32(length),
            Int32(E),
            ctx,
        )
        softmax[num_cores=DRAGONFLY_NUM_CORES](
            scores_d.unsafe_ptr().as_unsafe_any_origin(),
            probs_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            E,
            ctx,
        )
        topk(
            probs_d.unsafe_ptr().as_unsafe_any_origin(),
            vals_d.unsafe_ptr().as_unsafe_any_origin(),
            idx64_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            E,
            TOP_K,
            ctx,
        )
        row_reduce[
            op=SIMD.__add__,
            acc_dtype=DType.float32,
            num_cores=DRAGONFLY_NUM_CORES,
            do_mean=False,
        ](
            vals_d.unsafe_ptr().as_unsafe_any_origin(),
            sum_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            TOP_K,
            Float16(0),
            ctx,
        )
        ctx.synchronize()
        # The graph casts the int64 top-k indices to int32 for the sort.
        var idx64_h = List(length=total, fill=Int64(0))
        ctx.enqueue_copy(idx64_h, idx64_d)
        ctx.synchronize()
        for i in range(total):
            ref_idx[i] = Int32(idx64_h[i])
        ctx.enqueue_copy(idx_d, ref_idx)
        ctx.synchronize()
        var vals_h = List(length=total, fill=Float16(0))
        var sum_h = List(length=num_rows, fill=Float16(0))
        ctx.enqueue_copy(vals_h, vals_d)
        ctx.enqueue_copy(sum_h, sum_d)
        ctx.synchronize()
        # The graph's `vals / sum * gather(per_expert_scale, idx)`: fp16
        # elementwise ops, done here on the host in fp16.
        for r in range(num_rows):
            for k in range(TOP_K):
                var i = r * TOP_K + k
                var e = Int(ref_idx[i])
                ref_w[i] = (vals_h[i] / sum_h[r]) * pes[e]
        _moe_create_indices(
            idx_d.unsafe_ptr().as_unsafe_any_origin(),
            teo_d.unsafe_ptr().as_unsafe_any_origin(),
            esi_d.unsafe_ptr().as_unsafe_any_origin(),
            restore_d.unsafe_ptr().as_unsafe_any_origin(),
            eid_d.unsafe_ptr().as_unsafe_any_origin(),
            usage_d.unsafe_ptr().as_unsafe_any_origin(),
            total,
            E,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(ref_hid, hid_d)
        ctx.enqueue_copy(ref_mlp, mlp_d)
        ctx.enqueue_copy(ref_expx, expx_d)
        ctx.enqueue_copy(ref_esi, esi_d)
        ctx.enqueue_copy(ref_eid, eid_d)
        ctx.enqueue_copy(ref_usage, usage_d)
        ctx.enqueue_copy(ref_restore, restore_d)
        ctx.enqueue_copy(ref_teo, teo_d)
        ctx.synchronize()
        for p in range(total):
            var t = Int(ref_teo[p]) // TOP_K
            for k in range(length):
                ref_expin[p * length + k] = ref_expx[t * length + k]

        # ---- Fused ----
        var o_hid = ctx.enqueue_create_buffer[.float16](n)
        var o_mlp = ctx.enqueue_create_buffer[.float16](n)
        var o_expin = ctx.enqueue_create_buffer[.float16](total * length)
        var o_idx = ctx.enqueue_create_buffer[.int32](total)
        var o_w = ctx.enqueue_create_buffer[.float16](total)
        var o_esi = ctx.enqueue_create_buffer[.uint32](E + 1)
        var o_eid = ctx.enqueue_create_buffer[.int32](E)
        var o_usage = ctx.enqueue_create_buffer[.uint32](2)
        var o_restore = ctx.enqueue_create_buffer[.uint32](total)
        var o_teo = ctx.enqueue_create_buffer[.uint32](total)
        var s_expx = ctx.enqueue_create_buffer[.float16](n)
        var s_rin = ctx.enqueue_create_buffer[.float16](n)
        var s_scores = ctx.enqueue_create_buffer[.float16](num_rows * E)
        ctx.synchronize()
        gemma4_moe_route_dispatch[E=E, TOP_K=TOP_K](
            ctx,
            o_hid.unsafe_ptr().as_unsafe_any_origin(),
            o_mlp.unsafe_ptr().as_unsafe_any_origin(),
            o_expin.unsafe_ptr().as_unsafe_any_origin(),
            o_idx.unsafe_ptr().as_unsafe_any_origin(),
            o_w.unsafe_ptr().as_unsafe_any_origin(),
            o_esi.unsafe_ptr().as_unsafe_any_origin(),
            o_eid.unsafe_ptr().as_unsafe_any_origin(),
            o_usage.unsafe_ptr().as_unsafe_any_origin(),
            o_restore.unsafe_ptr().as_unsafe_any_origin(),
            o_teo.unsafe_ptr().as_unsafe_any_origin(),
            s_expx.unsafe_ptr().as_unsafe_any_origin(),
            s_rin.unsafe_ptr().as_unsafe_any_origin(),
            s_scores.unsafe_ptr().as_unsafe_any_origin(),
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
            length,
            eps_post,
            eps_ffn,
            eps_exp,
            eps_gate,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got_hid, o_hid)
        ctx.enqueue_copy(got_mlp, o_mlp)
        ctx.enqueue_copy(got_expin, o_expin)
        ctx.enqueue_copy(got_idx, o_idx)
        ctx.enqueue_copy(got_w, o_w)
        ctx.enqueue_copy(got_esi, o_esi)
        ctx.enqueue_copy(got_eid, o_eid)
        ctx.enqueue_copy(got_usage, o_usage)
        ctx.enqueue_copy(got_restore, o_restore)
        ctx.enqueue_copy(got_teo, o_teo)
        ctx.synchronize()
        # The kernels reach the device buffers through pointers that don't
        # keep them alive, and the host lists' last use is an async copy;
        # keep them all alive past the sync.
        _ = rootv_h^
        _ = scale_rows_h^
        _ = attn_d^
        _ = res_d^
        _ = gp_d^
        _ = gf_d^
        _ = ge_d^
        _ = go_d^
        _ = rs_d^
        _ = rw_d^
        _ = pes_d^
        _ = hid_d^
        _ = mlp_d^
        _ = expx_d^
        _ = rin_d^
        _ = rin2_d^
        _ = rootv_d^
        _ = scores_d^
        _ = probs_d^
        _ = vals_d^
        _ = idx64_d^
        _ = idx_d^
        _ = sum_d^
        _ = w_d^
        _ = esi_d^
        _ = eid_d^
        _ = usage_d^
        _ = restore_d^
        _ = teo_d^
        _ = scale_rows_d^
        _ = o_hid^
        _ = o_mlp^
        _ = o_expin^
        _ = o_idx^
        _ = o_w^
        _ = o_esi^
        _ = o_eid^
        _ = o_usage^
        _ = o_restore^
        _ = o_teo^
        _ = s_expx^
        _ = s_rin^
        _ = s_scores^

    var bad_hid = _count_diff_f16(got_hid.unsafe_ptr(), ref_hid.unsafe_ptr(), n)
    var bad_mlp = _count_diff_f16(got_mlp.unsafe_ptr(), ref_mlp.unsafe_ptr(), n)
    var bad_expin = _count_diff_f16(
        got_expin.unsafe_ptr(), ref_expin.unsafe_ptr(), total * length
    )
    var bad_w = _count_diff_f16(got_w.unsafe_ptr(), ref_w.unsafe_ptr(), total)
    var bad_idx = 0
    for i in range(total):
        if got_idx[i] != ref_idx[i]:
            bad_idx += 1
    var bad_eid = 0
    for e in range(E):
        if got_eid[e] != ref_eid[e]:
            bad_eid += 1
    var bad_tab = (
        _count_diff_u32(got_esi.unsafe_ptr(), ref_esi.unsafe_ptr(), E + 1)
        + _count_diff_u32(got_usage.unsafe_ptr(), ref_usage.unsafe_ptr(), 2)
        + _count_diff_u32(
            got_restore.unsafe_ptr(), ref_restore.unsafe_ptr(), total
        )
        + _count_diff_u32(got_teo.unsafe_ptr(), ref_teo.unsafe_ptr(), total)
        + bad_eid
    )
    print(
        label,
        "rows=",
        num_rows,
        "-> bits_differ: residual",
        bad_hid,
        "mlp_in",
        bad_mlp,
        "expert_in",
        bad_expin,
        "weights",
        bad_w,
        "idx",
        bad_idx,
        "tables",
        bad_tab,
        "(first idx",
        got_idx[0],
        got_idx[1],
        "weight0",
        Float32(got_w[0]),
        ")",
    )
    assert_true(
        bad_hid == 0
        and bad_mlp == 0
        and bad_expin == 0
        and bad_w == 0
        and bad_idx == 0
        and bad_tab == 0,
        label,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = attn_h^
    _ = res_h^
    _ = g_post^
    _ = g_ffn^
    _ = g_exp^
    _ = g_one^
    _ = r_w^


def main() raises:
    _check[128, 8, 2816](1, "gemma4 decode")
    _check[128, 8, 2816](5, "gemma4 batch 5 (in-kernel gemv)")
    _check[128, 8, 2816](ROUTE_GEMV_MAX_ROWS, "gemma4 row cap (in-kernel gemv)")
    _check[128, 8, 2816](
        ROUTE_GEMV_MAX_ROWS + 1, "gemma4 past the cap (matmul)"
    )
    _check[128, 8, 2816](70, "gemma4 prefill (matmul, rows per thread)")
    _check[128, 8, 2816](20, "gemma4 prefill 20 rows (matmul)")
    _check[128, 8, 2816](128, "gemma4 prefill 128 rows (matmul)")
    _check[8, 2, 256](3, "tiny")
    print("All gemma4 moe route tests passed.")
