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
"""Device correctness for `ffn_shared_gemv_dispatch`, the dense MLP over
MXFP6 packed grids as one launch.

Both grids are built directly from random codes and scale bytes, as
`test_gemv_mxfp6.mojo` builds its fixtures, and the reference decodes those
same codes analytically in fp32: `gu = x @ dequant(Wgu).T`, `act =
gelu_tanh(gu[:, :inter]) * gu[:, leg : leg + inter] * scale`, `out = act @
dequant(Wd).T`. The grid's pad rows (`[inter, leg)` of each leg) and the
down grid's filler columns carry random codes rather than the checkpoint's
zero filler, so a kernel that forgot to zero its activation past `inter`
would fail here.

The device rounds `gu` and `act` to fp16 between the projections, so the
gate is a tolerance (1% of the reference's largest magnitude, plus a floor),
not a bit gate. The matrix covers the production TP=4 shape at one row,
at five rows, at the fused kernel's row cap, and one row past it (the HMX
fallback with the activation launch between the matmuls), plus a one-chunk
`inter` with a ragged `hidden`.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ffn_shared_gemv_mxfp6.mojo.test
"""

from std.math import abs, ceildiv, exp2, tanh
from std.testing import assert_true

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ffn_mega_moe import (
    FFN_GEMV_ARM_MAX_ROWS,
    ffn_shared_gemv_dispatch,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements

comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime GELU_SQRT_2_OVER_PI: Float32 = 0.7978845608028654
comptime GELU_COEFF: Float32 = 0.044715


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_times_pow2(code: Int, e2: Int) -> Float16:
    """E2M3 grid value of `code` times `2 ** e2`, rounded once to fp16 --
    the analytic decode `test_gemv_mxfp6.mojo` uses as its oracle."""
    var s = code >> 5
    var e = (code >> 3) & 3
    var m = code & 7
    var v: Float32
    if e == 0:
        v = Float32(m) / 8.0
    else:
        v = exp2(Float32(e - 1)) * (1.0 + Float32(m) / 8.0)
    if s != 0:
        v = -v
    return Float16(v * exp2(Float32(e2)))


def _gelu_tanh(x: Float32) -> Float32:
    return (
        0.5
        * x
        * (1.0 + tanh(GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)))
    )


def _build_grid(
    mut rng: UInt32,
    grid: MutPointer[UInt8, _],
    w: MutPointer[Float32, _],
    N: Int,
    K: Int,
):
    """Fills the `[ceildiv(N, 32)] x [ceildiv(K, 128)]` chunk grid from
    random codes and scale bytes, and `w[n, k]` (row-major `[N_pad, K_pad]`)
    with the decoded value of every slot, pad slots included."""
    var T = ceildiv(N, TILE_ROWS)
    var CPT = ceildiv(K, CHUNK_K)
    var K_pad = CPT * CHUNK_K
    var tile_bytes = CPT * CHUNK_BYTES
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(T):
        for ci in range(CPT):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for row in range(TILE_ROWS):
                for kl in range(CHUNK_K):
                    codes[64 * (kl // 2) + 2 * row + (kl % 2)] = UInt8(
                        _next_rand(rng) & 63
                    )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(), grid.unsafe_offset(base + CHUNK_SCALES)
            )
            for row in range(TILE_ROWS):
                for kl in range(CHUNK_K):
                    var pos = 64 * (kl // 2) + 2 * row + (kl % 2)
                    var x = Int(
                        grid.unsafe_offset(base + 32 * (kl // 32) + row)[]
                    )
                    w.unsafe_offset(
                        (t * TILE_ROWS + row) * K_pad + ci * CHUNK_K + kl
                    )[] = Float32(_grid_times_pow2(Int(codes[pos]), x - 127))


def _check[
    hidden: Int, inter: Int, loss_scale_recip: Int
](M: Int, label: String) raises:
    comptime leg = ceildiv(inter, TILE_ROWS) * TILE_ROWS
    comptime GU_N = 2 * leg
    comptime GU_T = ceildiv(GU_N, TILE_ROWS)
    comptime GU_CPT = ceildiv(hidden, CHUNK_K)
    comptime GU_BYTES = GU_T * GU_CPT * CHUNK_BYTES
    comptime GU_K_PAD = GU_CPT * CHUNK_K
    comptime DN_T = ceildiv(hidden, TILE_ROWS)
    comptime DN_CPT = ceildiv(inter, CHUNK_K)
    comptime DN_BYTES = DN_T * DN_CPT * CHUNK_BYTES
    comptime DN_K_PAD = DN_CPT * CHUNK_K
    comptime scale = 1.0 / Float32(loss_scale_recip)

    var rng = UInt32(0x51A7E000) ^ UInt32(M * 7919) ^ UInt32(inter)
    var x_h = List(length=M * hidden, fill=Float16(0))
    for i in range(M * hidden):
        x_h[i] = Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)
    var gu_grid = List(length=GU_BYTES, fill=UInt8(0))
    var gu_w = List(length=GU_T * TILE_ROWS * GU_K_PAD, fill=Float32(0))
    _build_grid(rng, gu_grid.unsafe_ptr(), gu_w.unsafe_ptr(), GU_N, hidden)
    var dn_grid = List(length=DN_BYTES, fill=UInt8(0))
    var dn_w = List(length=DN_T * TILE_ROWS * DN_K_PAD, fill=Float32(0))
    _build_grid(rng, dn_grid.unsafe_ptr(), dn_w.unsafe_ptr(), hidden, inter)

    # Reference: gate|up rows, activation over the real columns, down.
    var gu_ref = List(length=M * GU_N, fill=Float32(0))
    for m in range(M):
        for n in range(GU_N):
            var acc: Float32 = 0.0
            for k in range(hidden):
                acc += Float32(x_h[m * hidden + k]) * gu_w[n * GU_K_PAD + k]
            gu_ref[m * GU_N + n] = acc
    var act_ref = List(length=M * inter, fill=Float32(0))
    for m in range(M):
        for k in range(inter):
            act_ref[m * inter + k] = _gelu_tanh(gu_ref[m * GU_N + k]) * (
                gu_ref[m * GU_N + leg + k] * scale
            )
    var out_ref = List(length=M * hidden, fill=Float32(0))
    var max_ref: Float32 = 0.0
    for m in range(M):
        for n in range(hidden):
            var acc: Float32 = 0.0
            for k in range(inter):
                acc += act_ref[m * inter + k] * dn_w[n * DN_K_PAD + k]
            out_ref[m * hidden + n] = acc
            if abs(acc) > max_ref:
                max_ref = abs(acc)

    var out_h = List(length=M * hidden, fill=Float16(0))
    with DeviceContext.qaic() as ctx:
        var x_d = ctx.enqueue_create_buffer[.float16](M * hidden)
        var gu_d = ctx.enqueue_create_buffer[.uint8](GU_BYTES)
        var dn_d = ctx.enqueue_create_buffer[.uint8](DN_BYTES)
        var scratch_d = ctx.enqueue_create_buffer[.float16](M * GU_N)
        var out_d = ctx.enqueue_create_buffer[.float16](M * hidden)
        ctx.enqueue_copy(x_d, x_h)
        ctx.enqueue_copy(gu_d, gu_grid)
        ctx.enqueue_copy(dn_d, dn_grid)
        ctx.synchronize()
        ffn_shared_gemv_dispatch[loss_scale_recip=loss_scale_recip](
            ctx,
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            x_d.unsafe_ptr().as_unsafe_any_origin(),
            gu_d.unsafe_ptr().as_unsafe_any_origin(),
            dn_d.unsafe_ptr().as_unsafe_any_origin(),
            scratch_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            hidden,
            inter,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_h, out_d)
        ctx.synchronize()
        _ = x_d^
        _ = gu_d^
        _ = dn_d^
        _ = scratch_d^
        _ = out_d^

    var max_err: Float32 = 0.0
    var worst = 0
    for i in range(M * hidden):
        var d = abs(Float32(out_h[i]) - out_ref[i])
        if not (d <= max_err):
            max_err = d
            worst = i
    var tol = max_ref * 0.01 + 1e-3
    print(
        label,
        "M=",
        M,
        "-> max_err",
        max_err,
        "tol",
        tol,
        "ref_absmax",
        max_ref,
        "worst at",
        worst,
        "(got",
        Float32(out_h[worst]),
        "want",
        out_ref[worst],
        ")",
    )
    assert_true(max_err <= tol, label)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = x_h^
    _ = gu_grid^
    _ = dn_grid^


def main() raises:
    # Gemma4-26B-A4B shared MLP per device at TP=4: 528 of 2112 rows, not a
    # whole number of tiles nor of chunks.
    _check[2816, 528, 1](1, "gemma4 tp4 shared mlp decode")
    _check[2816, 528, 1](5, "gemma4 tp4 shared mlp batch")
    _check[2816, 528, 1](FFN_GEMV_ARM_MAX_ROWS, "gemma4 tp4 shared mlp row cap")
    _check[2816, 528, 1](
        FFN_GEMV_ARM_MAX_ROWS + 1, "gemma4 tp4 shared mlp prefill fallback"
    )
    # The dense model's loss scale, and a one-chunk inter with a ragged
    # hidden (a 32-row store tail).
    _check[2816, 528, 256](2, "gemma4 tp4 shared mlp loss scale")
    _check[200, 96, 1](3, "small ragged hidden")
    print("All ffn shared gemv tests passed.")
