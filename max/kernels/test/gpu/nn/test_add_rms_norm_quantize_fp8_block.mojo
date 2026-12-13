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
"""The fused add, RMSNorm and FP8 block quantize equals the unfused chain.

The chain is the graph compiler's: the residual add and RMSNorm as the rowwise
`rms_norm_residual_add` (the same rowwise reduction the plain `rms_norm` op
runs, with `multiply_before_cast=False`), then `quantize_dynamic_scaled_fp8`
over 128-column groups with the scale bound the graph passes. The fused op
must write the same bytes for the sum, the normalized row, the FP8 codes and
the group-major scales at every row count.

The edge runs add a row whose sum is zero, so every group scale is zero, and
a row with one outlier group whose maximum passes the scale bound, so the
scale is clamped.

The launcher also refuses operands the kernel would address wrongly: a scales
tensor whose group stride is not its padded row count, a gamma shorter than a
row, and a row operand whose row stride is padded. Each call must raise before
it launches.
"""

from std.math import ceildiv
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from std.utils.numerics import max_finite
from layout import Coord, Idx, TileTensor, row_major
from layout.layout import Layout
from builtin_kernels.rowwise_normalization import rms_norm_residual_add
from linalg.fp8_quantization import quantize_dynamic_scaled_fp8
from max.gpu.host import DeviceBuffer, DeviceContext
from nn.add_rms_norm_quantize_fp8_block import add_rms_norm_quantize_fp8_block

comptime COLS = 6144
comptime GROUPS = COLS // 128
comptime EPS = Float32(1e-5)
comptime SCALE_UB = Float32(1200.0)
comptime OUTLIER_GROUP = 5


def _mix(i: Int) -> Float32:
    var h = UInt64(i) * 0x9E3779B97F4A7C15
    h ^= h >> 29
    h *= 0xBF58476D1CE4E5B9
    h ^= h >> 32
    return Float32(Int(h % 20001) - 10000) / 10000


def _count_differ[
    dt: DType, bits: DType
](
    ctx: DeviceContext, a: DeviceBuffer[dt], b: DeviceBuffer[dt], n: Int
) raises -> Int:
    var ha = ctx.enqueue_create_host_buffer[dt](n)
    var hb = ctx.enqueue_create_host_buffer[dt](n)
    ctx.enqueue_copy(ha, a)
    ctx.enqueue_copy(hb, b)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        if bitcast[bits](ha[i]) != bitcast[bits](hb[i]):
            bad += 1
    return bad


def _run(ctx: DeviceContext, rows: Int, edges: Bool = False) raises:
    var n = rows * COLS
    var mpad = ceildiv(rows, 4) * 4
    var xh = ctx.enqueue_create_host_buffer[.bfloat16](n)
    var yh = ctx.enqueue_create_host_buffer[.bfloat16](n)
    var gh = ctx.enqueue_create_host_buffer[.bfloat16](COLS)
    for i in range(n):
        # A residual stream several times wider than the branch it absorbs,
        # with a per-row magnitude so rows reduce to different totals.
        var row_scale = Float32(1 + (i // COLS) % 7)
        xh[i] = (_mix(2 * i) * 4 * row_scale).cast[.bfloat16]()
        yh[i] = (_mix(2 * i + 1) * row_scale).cast[.bfloat16]()
    for c in range(COLS):
        gh[c] = (0.5 + _mix(n * 2 + c) * 0.25).cast[.bfloat16]()
    if edges:
        # Row 0 sums to zero: `y` is `-x`, so the group maxima are zero.
        for c in range(COLS):
            yh[c] = -xh[c]
        # Row 1 has one group 1e4 times larger, and gamma is 1e3 times larger
        # over it, so its normalized maximum passes SCALE_UB.
        var lo = OUTLIER_GROUP * 128
        for c in range(lo, lo + 128):
            xh[COLS + c] = (xh[COLS + c].cast[.float32]() * 1e4).cast[
                .bfloat16
            ]()
            gh[c] = (gh[c].cast[.float32]() * 1e3).cast[.bfloat16]()

    var xd = ctx.enqueue_create_buffer[.bfloat16](n)
    var yd = ctx.enqueue_create_buffer[.bfloat16](n)
    var gd = ctx.enqueue_create_buffer[.bfloat16](COLS)
    ctx.enqueue_copy(xd, xh)
    ctx.enqueue_copy(yd, yh)
    ctx.enqueue_copy(gd, gh)

    var sum_f = ctx.enqueue_create_buffer[.bfloat16](n)
    var normed_f = ctx.enqueue_create_buffer[.bfloat16](n)
    var fp8_f = ctx.enqueue_create_buffer[.float8_e4m3fn](n)
    var scales_f = ctx.enqueue_create_buffer[.float32](GROUPS * mpad)
    var sum_c = ctx.enqueue_create_buffer[.bfloat16](n)
    var normed_c = ctx.enqueue_create_buffer[.bfloat16](n)
    var fp8_c = ctx.enqueue_create_buffer[.float8_e4m3fn](n)
    var scales_c = ctx.enqueue_create_buffer[.float32](GROUPS * mpad)
    scales_f.enqueue_fill(Float32(0))
    scales_c.enqueue_fill(Float32(0))

    var x = TileTensor[mut=False](xd, row_major(rows, Idx[COLS]))
    var y = TileTensor[mut=False](yd, row_major(rows, Idx[COLS]))
    var gamma = TileTensor[mut=False](gd, row_major(Idx[COLS]))
    add_rms_norm_quantize_fp8_block(
        TileTensor(sum_f, row_major(rows, Idx[COLS])),
        TileTensor(normed_f, row_major(rows, Idx[COLS])),
        TileTensor(fp8_f, row_major(rows, Idx[COLS])),
        TileTensor(scales_f, row_major(Idx[GROUPS], mpad)),
        x,
        y,
        gamma,
        EPS,
        ctx,
    )

    # The chain: the add and the norm in one rowwise pass, then the quantize
    # reading the normalized row.
    var sum_t = TileTensor(sum_c, row_major(rows, Idx[COLS]))
    var normed_t = TileTensor(normed_c, row_major(rows, Idx[COLS]))

    @inline(.always)
    def in_x[
        width: Int, alignment: Int
    ](coords: Coord) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width](coords)

    @inline(.always)
    def in_y[
        width: Int, alignment: Int
    ](coords: Coord) {var y} -> SIMD[.bfloat16, width]:
        return y.load[width=width](coords)

    @inline(.always)
    def out_normed[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) {var normed_t} -> None:
        normed_t.store[alignment=alignment](coords, val)

    @inline(.always)
    def out_sum[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) {var sum_t} -> None:
        sum_t.store[alignment=alignment](coords, val)

    rms_norm_residual_add[
        DType.bfloat16,
        2,
        epsilon=EPS,
        weight_offset=Float32(0),
        multiply_before_cast=False,
    ](
        in_x,
        in_y,
        out_normed,
        out_sum,
        Coord(rows, Idx[COLS]),
        Idx[COLS],
        gamma,
        ctx,
    )

    var normed_r = TileTensor[mut=False](normed_c, row_major(rows, Idx[COLS]))

    @inline(.always)
    def quant_in[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var normed_r} -> SIMD[.bfloat16, width]:
        return normed_r.load[width=width](Coord(row, col))

    quantize_dynamic_scaled_fp8[group_size_or_per_token=128, num_cols=COLS](
        quant_in,
        TileTensor(fp8_c, row_major(rows, Idx[COLS])),
        TileTensor(scales_c, row_major(Idx[GROUPS], mpad)),
        SCALE_UB,
        ctx,
        rows,
    )
    ctx.synchronize()

    var bad_sum = _count_differ[.bfloat16, .uint16](ctx, sum_f, sum_c, n)
    var bad_normed = _count_differ[.bfloat16, .uint16](
        ctx, normed_f, normed_c, n
    )
    var bad_fp8 = _count_differ[.float8_e4m3fn, .uint8](ctx, fp8_f, fp8_c, n)
    var bad_scales = _count_differ[.float32, .uint32](
        ctx, scales_f, scales_c, GROUPS * mpad
    )
    if edges:
        var hs = ctx.enqueue_create_host_buffer[.float32](GROUPS * mpad)
        ctx.enqueue_copy(hs, scales_f)
        ctx.synchronize()
        # The edge rows reach the cases they are there for.
        for g in range(GROUPS):
            assert_equal(hs[g * mpad], Float32(0))
        assert_equal(
            hs[OUTLIER_GROUP * mpad + 1],
            SCALE_UB / max_finite[.float8_e4m3fn]().cast[.float32](),
        )
    print(
        "rows",
        rows,
        "edges",
        edges,
        "differ: sum",
        bad_sum,
        "normed",
        bad_normed,
        "fp8",
        bad_fp8,
        "scales",
        bad_scales,
    )
    assert_equal(bad_sum, 0)
    assert_equal(bad_normed, 0)
    assert_equal(bad_fp8, 0)
    assert_equal(bad_scales, 0)
    _ = xd^
    _ = yd^
    _ = gd^


def _run_rejections(ctx: DeviceContext) raises:
    comptime ROWS = 4
    comptime MPAD = 4
    comptime PAD = 8
    var n = ROWS * COLS
    var xd = ctx.enqueue_create_buffer[.bfloat16](n + ROWS * PAD)
    var gd = ctx.enqueue_create_buffer[.bfloat16](COLS)
    var sum_d = ctx.enqueue_create_buffer[.bfloat16](n + ROWS * PAD)
    var normed_d = ctx.enqueue_create_buffer[.bfloat16](n)
    var fp8_d = ctx.enqueue_create_buffer[.float8_e4m3fn](n)
    var scales_d = ctx.enqueue_create_buffer[.float32](GROUPS * (MPAD + PAD))
    xd.enqueue_fill(Scalar[.bfloat16](0))
    sum_d.enqueue_fill(Scalar[.bfloat16](0))
    gd.enqueue_fill(Scalar[.bfloat16](1))
    ctx.synchronize()

    var x = TileTensor[mut=False](xd, row_major(ROWS, Idx[COLS]))
    var gamma = TileTensor[mut=False](gd, row_major(Idx[COLS]))
    var sum_ok = TileTensor(sum_d, row_major(ROWS, Idx[COLS]))
    var normed = TileTensor(normed_d, row_major(ROWS, Idx[COLS]))
    var fp8 = TileTensor(fp8_d, row_major(ROWS, Idx[COLS]))
    var scales_ok = TileTensor(scales_d, row_major(Idx[GROUPS], MPAD))

    # A scales tensor whose group stride is wider than its row count.
    var scales_wide = TileTensor(
        scales_d, Layout(Coord(Idx[GROUPS], MPAD), Coord(MPAD + PAD, Idx[1]))
    )
    var raised_scales = False
    try:
        add_rms_norm_quantize_fp8_block(
            sum_ok, normed, fp8, scales_wide, x, x, gamma, EPS, ctx
        )
    except e:
        raised_scales = True
        assert_true("scales" in String(e))
    assert_true(raised_scales)

    # A gamma one group short of a row.
    var gamma_short = TileTensor[mut=False](gd, row_major(Idx[COLS - 128]))
    var raised_gamma = False
    try:
        add_rms_norm_quantize_fp8_block(
            sum_ok, normed, fp8, scales_ok, x, x, gamma_short, EPS, ctx
        )
    except e:
        raised_gamma = True
        assert_true("gamma" in String(e))
    assert_true(raised_gamma)

    # An output whose rows are padded, so row r does not start at r * 6144.
    var sum_padded = TileTensor(
        sum_d, Layout(Coord(ROWS, Idx[COLS]), Coord(COLS + PAD, Idx[1]))
    )
    var raised_rows = False
    try:
        add_rms_norm_quantize_fp8_block(
            sum_padded, normed, fp8, scales_ok, x, x, gamma, EPS, ctx
        )
    except e:
        raised_rows = True
        assert_true("sum_out" in String(e))
    assert_true(raised_rows)
    _ = xd^
    _ = gd^


def main() raises:
    with DeviceContext() as ctx:
        _run_rejections(ctx)
        _run(ctx, 1)
        _run(ctx, 2, edges=True)
        _run(ctx, 13, edges=True)
        _run(ctx, 13)
        _run(ctx, 148)
        _run(ctx, 257)
        _run(ctx, 1031)
        _run(ctx, 16384)
    print("PASS the fused add, norm and quantize equals the chain")
