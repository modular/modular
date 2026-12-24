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
"""Bit gate for `gemma4_moe_tail` (`moe.gemma4_moe_tail[.cat]`)
against the unfused chain it replaces, run on the same device: two
`rms_norm` launches, `add`, and `rms_norm_fused_residual_scale_norm`. Every
output element must match to the bit, since the fused kernel runs the same
`RMSNorm2Pass` code per step. Covers the production width at one row and
at enough rows to span several cores and several rows per thread, a ragged
width (a masked vector tail), the concatenated `[mlp | moe]` input through
its row stride, and the last-layer variant with the next norm off. The
`one_row` cases run the whole-layer kernel's `gemma4_moe_tail_one_row`
instead of the op.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_gemma4_moe_tail.mojo.test
"""

from std.math import abs
from std.memory import bitcast
from std.testing import assert_true
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import add
from builtin_kernels.qaic.gemma4_moe_tail import (
    gemma4_moe_tail,
    gemma4_moe_tail_one_row,
)
from builtin_kernels.qaic.rms_norm import (
    rms_norm,
    rms_norm_fused_residual_scale_norm,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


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
):
    for i in range(n):
        p.unsafe_offset(i)[] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5) * scale
        )


def _one_row_kernel[
    next_norm: Bool
](
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp: Pointer[Float16, MutUnsafeAnyOrigin],
    moe: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    length: Int,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post: Float32,
    eps_next: Float32,
):
    gemma4_moe_tail_one_row[next_norm=next_norm](
        normed,
        residual_out,
        mlp,
        moe,
        residual_in,
        gamma_mlp,
        gamma_moe,
        gamma_post,
        gamma_next,
        layer_scalar,
        length,
        eps_mlp,
        eps_moe,
        eps_post,
        eps_next,
    )


def _check[
    next_norm: Bool, cat: Bool, one_row: Bool = False
](num_rows: Int, length: Int, label: String) raises:
    var rng = UInt32(0x7A11) ^ UInt32(num_rows * 31 + length)
    var n = num_rows * length
    var stride = 2 * length if cat else length
    var in_h = List(length=num_rows * stride, fill=Float16(0))
    var ri_h = List(length=n, fill=Float16(0))
    var g_mlp = List(length=length, fill=Float16(0))
    var g_moe = List(length=length, fill=Float16(0))
    var g_post = List(length=length, fill=Float16(0))
    var g_next = List(length=length, fill=Float16(0))
    var scalar_h: List[Float16] = [Float16(0.75)]
    _fill(rng, in_h.unsafe_ptr(), num_rows * stride, 4.0)
    _fill(rng, ri_h.unsafe_ptr(), n, 4.0)
    # Gemma gammas are large (tens), so the norms' outputs are not tiny.
    _fill(rng, g_mlp.unsafe_ptr(), length, 60.0)
    _fill(rng, g_moe.unsafe_ptr(), length, 60.0)
    _fill(rng, g_post.unsafe_ptr(), length, 60.0)
    _fill(rng, g_next.unsafe_ptr(), length, 2.0)
    comptime eps_mlp: Float32 = 1e-6
    comptime eps_moe: Float32 = 2e-6
    comptime eps_post: Float32 = 1e-6
    comptime eps_next: Float32 = 5e-7

    # Separate mlp/moe matrices for the reference chain.
    var mlp_h = List(length=n, fill=Float16(0))
    var moe_h = List(length=n, fill=Float16(0))
    for r in range(num_rows):
        for c in range(length):
            comptime if cat:
                mlp_h[r * length + c] = in_h[r * stride + c]
                moe_h[r * length + c] = in_h[r * stride + length + c]
            else:
                mlp_h[r * length + c] = in_h[r * length + c]
                moe_h[r * length + c] = ri_h[(num_rows - 1 - r) * length + c]
    var ref_normed = List(length=n, fill=Float16(-1.0))
    var ref_r = List(length=n, fill=Float16(0))
    var got_normed = List(length=n, fill=Float16(-1.0))
    var got_r = List(length=n, fill=Float16(0))

    with DeviceContext.qaic() as ctx:
        var mlp_d = ctx.enqueue_create_buffer[.float16](n)
        var moe_d = ctx.enqueue_create_buffer[.float16](n)
        var ri_d = ctx.enqueue_create_buffer[.float16](n)
        var gm_d = ctx.enqueue_create_buffer[.float16](length)
        var ge_d = ctx.enqueue_create_buffer[.float16](length)
        var gp_d = ctx.enqueue_create_buffer[.float16](length)
        var gn_d = ctx.enqueue_create_buffer[.float16](length)
        var s_d = ctx.enqueue_create_buffer[.float16](1)
        var a_d = ctx.enqueue_create_buffer[.float16](n)
        var b_d = ctx.enqueue_create_buffer[.float16](n)
        var h_d = ctx.enqueue_create_buffer[.float16](n)
        var rn_d = ctx.enqueue_create_buffer[.float16](n)
        var rr_d = ctx.enqueue_create_buffer[.float16](n)
        ctx.enqueue_copy(mlp_d, mlp_h)
        ctx.enqueue_copy(moe_d, moe_h)
        ctx.enqueue_copy(ri_d, ri_h)
        ctx.enqueue_copy(gm_d, g_mlp)
        ctx.enqueue_copy(ge_d, g_moe)
        ctx.enqueue_copy(gp_d, g_post)
        ctx.enqueue_copy(gn_d, g_next)
        ctx.enqueue_copy(s_d, scalar_h)
        ctx.synchronize()

        # Reference: the unfused chain.
        rms_norm[num_cores=DRAGONFLY_NUM_CORES](
            mlp_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            gm_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_mlp,
            Float16(0),
            ctx,
        )
        rms_norm[num_cores=DRAGONFLY_NUM_CORES](
            moe_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            ge_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_moe,
            Float16(0),
            ctx,
        )
        add[num_cores=DRAGONFLY_NUM_CORES](
            h_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            n,
            ctx,
        )
        rms_norm_fused_residual_scale_norm[num_cores=DRAGONFLY_NUM_CORES](
            rn_d.unsafe_ptr().as_unsafe_any_origin(),
            rr_d.unsafe_ptr().as_unsafe_any_origin(),
            h_d.unsafe_ptr().as_unsafe_any_origin(),
            ri_d.unsafe_ptr().as_unsafe_any_origin(),
            gp_d.unsafe_ptr().as_unsafe_any_origin(),
            gn_d.unsafe_ptr().as_unsafe_any_origin(),
            s_d.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps_post,
            eps_next,
            Float16(0),
            Float16(0),
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(ref_r, rr_d)
        comptime if next_norm:
            ctx.enqueue_copy(ref_normed, rn_d)
        ctx.synchronize()

        # Fused.
        var in_d = ctx.enqueue_create_buffer[.float16](num_rows * stride)
        var out_n_d = ctx.enqueue_create_buffer[.float16](n)
        var out_r_d = ctx.enqueue_create_buffer[.float16](n)
        ctx.enqueue_copy(out_n_d, got_normed)
        ctx.synchronize()
        var mlp_p = mlp_d.unsafe_ptr().as_unsafe_any_origin()
        var moe_p = moe_d.unsafe_ptr().as_unsafe_any_origin()
        comptime if cat:
            ctx.enqueue_copy(in_d, in_h)
            ctx.synchronize()
            mlp_p = in_d.unsafe_ptr().as_unsafe_any_origin()
            moe_p = (
                in_d.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(length)
            )
        comptime if one_row:
            var compiled = ctx.compile_function[_one_row_kernel[next_norm]]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                out_n_d.unsafe_ptr().as_unsafe_any_origin(),
                out_r_d.unsafe_ptr().as_unsafe_any_origin(),
                mlp_p,
                moe_p,
                ri_d.unsafe_ptr().as_unsafe_any_origin(),
                gm_d.unsafe_ptr().as_unsafe_any_origin(),
                ge_d.unsafe_ptr().as_unsafe_any_origin(),
                gp_d.unsafe_ptr().as_unsafe_any_origin(),
                gn_d.unsafe_ptr().as_unsafe_any_origin(),
                s_d.unsafe_ptr().as_unsafe_any_origin(),
                length,
                eps_mlp,
                eps_moe,
                eps_post,
                eps_next,
            )
        else:
            gemma4_moe_tail[next_norm=next_norm](
                out_n_d.unsafe_ptr().as_unsafe_any_origin(),
                out_r_d.unsafe_ptr().as_unsafe_any_origin(),
                mlp_p,
                moe_p,
                ri_d.unsafe_ptr().as_unsafe_any_origin(),
                gm_d.unsafe_ptr().as_unsafe_any_origin(),
                ge_d.unsafe_ptr().as_unsafe_any_origin(),
                gp_d.unsafe_ptr().as_unsafe_any_origin(),
                gn_d.unsafe_ptr().as_unsafe_any_origin(),
                s_d.unsafe_ptr().as_unsafe_any_origin(),
                num_rows,
                length,
                stride,
                eps_mlp,
                eps_moe,
                eps_post,
                eps_next,
                ctx,
            )

        ctx.synchronize()
        ctx.enqueue_copy(got_r, out_r_d)
        ctx.enqueue_copy(got_normed, out_n_d)
        ctx.synchronize()
        _ = mlp_d^
        _ = moe_d^
        _ = ri_d^
        _ = gm_d^
        _ = ge_d^
        _ = gp_d^
        _ = gn_d^
        _ = s_d^
        _ = a_d^
        _ = b_d^
        _ = h_d^
        _ = rn_d^
        _ = rr_d^
        _ = in_d^
        _ = out_n_d^
        _ = out_r_d^

    var bad_r = 0
    var bad_n = 0
    var absmax: Float32 = 0.0
    for i in range(n):
        if bitcast[.uint16, 1](got_r[i]) != bitcast[.uint16, 1](ref_r[i]):
            bad_r += 1
        if bitcast[.uint16, 1](got_normed[i]) != bitcast[.uint16, 1](
            ref_normed[i]
        ):
            bad_n += 1
        var v = abs(Float32(ref_r[i]))
        if v > absmax:
            absmax = v
    print(
        label,
        "rows=",
        num_rows,
        "len=",
        length,
        "-> residual bits_differ",
        bad_r,
        "normed bits_differ",
        bad_n,
        "(residual absmax",
        absmax,
        ")",
    )
    assert_true(bad_r == 0 and bad_n == 0, label)
    assert_true(absmax > 0.0, label + ": degenerate reference")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = in_h^
    _ = ri_h^
    _ = g_mlp^
    _ = g_moe^
    _ = g_post^
    _ = g_next^
    _ = scalar_h^
    _ = mlp_h^
    _ = moe_h^


def main() raises:
    _check[True, False](1, 2816, "separate decode")
    _check[True, False](70, 2816, "separate many rows")
    _check[True, True](1, 2816, "cat decode")
    _check[True, True](37, 2816, "cat many rows")
    _check[True, False](5, 200, "separate ragged width")
    _check[False, True](1, 2816, "cat last layer (no next norm)")
    _check[False, False](9, 2816, "separate last layer (no next norm)")
    _check[True, True, one_row=True](1, 2816, "cat decode one row")
    _check[True, False, one_row=True](1, 200, "separate ragged one row")
    _check[False, True, one_row=True](1, 2816, "cat last layer one row")
    print("All gemma4 moe tail tests passed.")
