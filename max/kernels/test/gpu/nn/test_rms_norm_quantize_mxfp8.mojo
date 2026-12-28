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
"""The fused RMSNorm and MXFP8 quantize equals the unfused chain, bit for bit.

The chain is the graph compiler's: the Gemma-style RMSNorm
(`weight_offset=1`, `multiply_before_cast=True`), then the production
`quantize_dynamic_block_scaled` over 32-column blocks. The norm is the
rowwise reduction the graph's plain `rms_norm` runs (`rms_norm_reference`
below): the same `rowwise.Row.reduce` of the squares, then the mean as the
sum divided by the width, which is how the graph's `rms_norm` forms it. Every
output byte starts as poison, so a byte either path skips, the padding rows'
scales included, shows up.

A norm that multiplies by the reciprocal of the width instead differs from the
graph's `rms_norm` in about one row in 500 at width 7168.

The dual launch must write, for each of its two inputs, what the single
launch writes for it alone.
"""

from std.math import ceildiv, rsqrt
from std.sys import size_of
from std.utils.coord import CoordLike, DynamicCoord
from std.utils.numerics import get_accum_type
from std.testing import assert_equal
from layout import Coord, Idx, TileTensor, row_major
from linalg.block_scaled_quantization import quantize_dynamic_block_scaled
from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.primitives.grid_controls import PDLLevel
from algorithm import rowwise
from algorithm.rowwise import strided_load
from builtin_kernels.monoids import ReduceSum
from nn.rms_norm_quantize_mxfp8 import (
    rms_norm_quantize_mxfp8,
    rms_norm_quantize_mxfp8_dual,
)

# 7168 runs the graph's block tier, 2048 its warp tier.
comptime BLOCK_TIER_COLS = 7168
comptime WARP_TIER_COLS = 2048
comptime EPS = Float32(1e-6)
comptime POISON = 0xAB


def _mix(i: Int) -> Float32:
    var h = UInt64(i) * 0x9E3779B97F4A7C15
    h ^= h >> 29
    h *= 0xBF58476D1CE4E5B9
    h ^= h >> 32
    return Float32(Int(h % 20001) - 10000) / 10000


def _fill_input(
    mut host: HostBuffer[.bfloat16],
    rows: Int,
    cols: Int,
    salt: Int,
    edges: Bool,
):
    for i in range(rows * cols):
        var r = i // cols
        var c = i % cols
        # A residual stream with a per-row magnitude, so rows reduce to
        # different totals, and a few columns that dominate their block.
        var v = _mix(i + salt) * Float32(1 + r % 7) * 3
        if c % 97 == 5:
            v *= 25
        host[i] = v.cast[.bfloat16]()
    if edges:
        for c in range(cols):
            # Row 0 is all zero, so every block is dead-zero.
            host[c] = Scalar[.bfloat16](0)
        if rows > 1:
            # Row 1 has an all-zero block and a block of tiny values.
            for c in range(MXFP8_SF_VECTOR_SIZE):
                host[cols + c] = Scalar[.bfloat16](0)
            for c in range(MXFP8_SF_VECTOR_SIZE, 2 * MXFP8_SF_VECTOR_SIZE):
                host[cols + c] = (_mix(c) * 1e-30).cast[.bfloat16]()
        if rows > 2:
            # Row 2 has one block a thousand times larger than the rest.
            for c in range(160, 160 + MXFP8_SF_VECTOR_SIZE):
                host[2 * cols + c] = (
                    host[2 * cols + c].cast[.float32]() * 1000
                ).cast[.bfloat16]()


def _count_differ(
    ctx: DeviceContext,
    a: DeviceBuffer[DType.uint8],
    b: DeviceBuffer[DType.uint8],
) raises -> Int:
    var bad = 0
    with a.map_to_host() as ha, b.map_to_host() as hb:
        for i in range(len(ha)):
            bad += Int(ha[i] != hb[i])
    return bad


def rms_norm_reference[
    dtype: DType,
    InputFn: ImplicitlyCopyable
    & RegisterPassable
    & (def[width: Int, alignment: Int](Coord) -> SIMD[dtype, width]),
    OutputFn: ImplicitlyCopyable
    & RegisterPassable
    & (
        def[
            width: SIMDLength, alignment: Int
        ](Coord, SIMD[dtype, width]) -> None
    ),
    AxisSizeT: CoordLike,
    /,
    epsilon: Float32,
    weight_offset: Float32,
](
    input_fn: InputFn,
    output_fn: OutputFn,
    shape: Coord,
    axis_size: AxisSizeT,
    gamma: TileTensor[mut=False, dtype, ...],
    ctx: DeviceContext,
) raises:
    """The graph's Gemma-style `rms_norm` over the last axis of a rank-2 input.

    It is `rms_norm_residual_add` of `graph_compiler.rowwise_normalization`
    without the residual, with the mean formed as the graph forms it.
    """
    comptime accum = get_accum_type[dtype]()
    comptime simd_width = rowwise.pick_simd_width[
        ReduceSum[accum, 1],
        ctx.target,
        64,
        dtype,
        accum,
    ]()
    var axis_size_accum = Scalar[accum](Int(axis_size))

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var axis_size,
        var gamma,
        var axis_size_accum,
        var input_fn,
        var output_fn,
    }:
        comptime row_rank = row_coords.rank

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var input_fn} -> SIMD[
            dtype, width
        ]:
            return input_fn[width, alignment](idx)

        var row = rowwise.Row[
            params, accum, dtype, 1, row_rank, keep_tile=True
        ](row_coords, axis_size, ctx_p, load)

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
        ) {} -> SIMD[accum, width]:
            var tile_accum = tile.cast[accum]()
            return tile_accum * tile_accum

        var ssq = row.reduce[ReduceSum[accum, params.simd_width]](
            square, load
        ).acc
        var inv_rms = rsqrt(
            ssq / axis_size_accum + comptime (epsilon.cast[accum]())
        )

        @inline(.always)
        def write[
            width: Int
        ](tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var gamma, var inv_rms, var output_fn, var ctx_p
        }:
            comptime alignment = ctx_p.element_alignment[dtype, width]()
            var col = Int(idx[1])
            var g_raw = strided_load[width, 1, alignment=alignment](
                gamma.ptr_at_offset(Coord(col))
            )
            var normed = tile.cast[accum]() * inv_rms.slice[width]()
            var gamma_with_offset = g_raw.cast[accum]() + comptime (
                weight_offset.cast[dtype]().cast[accum]()
            )
            output_fn[width, alignment](
                idx, (normed * gamma_with_offset).cast[dtype]()
            )

        row.elementwise(write, load)

    rowwise.launch[
        axis=1,
        simd_width=simd_width,
        num_phases=2,
        dtype_size=size_of[dtype](),
        computationally_expensive=True,
        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
    ](body, shape, ctx)


struct Case:
    var x: DeviceBuffer[DType.bfloat16]
    var codes_ref: DeviceBuffer[DType.uint8]
    var scales_ref: DeviceBuffer[DType.uint8]
    var codes_fused: DeviceBuffer[DType.uint8]
    var scales_fused: DeviceBuffer[DType.uint8]

    def __init__(
        out self,
        ctx: DeviceContext,
        rows: Int,
        cols: Int,
        salt: Int,
        edges: Bool,
    ) raises:
        var sf_cols = cols // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K)
        var n_scales = ceildiv(rows, SF_MN_GROUP_SIZE) * sf_cols * 128 * 4
        var host = ctx.enqueue_create_host_buffer[.bfloat16](rows * cols)
        _fill_input(host, rows, cols, salt, edges)
        self.x = ctx.enqueue_create_buffer[.bfloat16](rows * cols)
        ctx.enqueue_copy(self.x, host)
        self.codes_ref = ctx.enqueue_create_buffer[.uint8](rows * cols)
        self.codes_fused = ctx.enqueue_create_buffer[.uint8](rows * cols)
        self.scales_ref = ctx.enqueue_create_buffer[.uint8](n_scales)
        self.scales_fused = ctx.enqueue_create_buffer[.uint8](n_scales)
        self.codes_ref.enqueue_fill(POISON)
        self.codes_fused.enqueue_fill(POISON)
        self.scales_ref.enqueue_fill(POISON)
        self.scales_fused.enqueue_fill(POISON)


def _run_chain[
    cols: Int
](
    ctx: DeviceContext,
    rows: Int,
    mut c: Case,
    gamma: TileTensor[mut=False, .bfloat16, ...],
) raises:
    comptime sf_cols = cols // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K)
    var scales_layout = row_major(
        ceildiv(rows, SF_MN_GROUP_SIZE),
        Idx[sf_cols],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var normed_buf = ctx.enqueue_create_buffer[.bfloat16](rows * cols)
    var x = TileTensor[mut=False](c.x, row_major(rows, Idx[cols]))
    var normed_t = TileTensor(normed_buf, row_major(rows, Idx[cols]))

    @inline(.always)
    def in_x[
        width: Int, alignment: Int
    ](coords: Coord) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width](coords)

    @inline(.always)
    def out_normed[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) {var normed_t} -> None:
        normed_t.store[alignment=alignment](coords, val)

    rms_norm_reference[DType.bfloat16, epsilon=EPS, weight_offset=Float32(1)](
        in_x, out_normed, Coord(rows, Idx[cols]), Idx[cols], gamma, ctx
    )
    quantize_dynamic_block_scaled[SF_VECTOR_SIZE=MXFP8_SF_VECTOR_SIZE](
        TileTensor(
            c.codes_ref.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[cols]),
        ),
        TileTensor(
            c.scales_ref.unsafe_ptr().unsafe_bitcast[Scalar[MXFP8_SF_DTYPE]](),
            scales_layout,
        ),
        TileTensor(normed_buf, row_major(rows, Idx[cols])).as_imm(),
        Float32(1.0),
        ctx,
    )
    ctx.synchronize()
    _ = normed_buf^


def _check(
    ctx: DeviceContext, name: String, rows: Int, c: Case, edges: Bool
) raises:
    var bad_codes = _count_differ(ctx, c.codes_ref, c.codes_fused)
    var bad_scales = _count_differ(ctx, c.scales_ref, c.scales_fused)
    print(
        name,
        "rows",
        rows,
        "edges",
        edges,
        "differ: codes",
        bad_codes,
        "scales",
        bad_scales,
    )
    assert_equal(bad_codes, 0)
    assert_equal(bad_scales, 0)


def _run[cols: Int](ctx: DeviceContext, rows: Int, edges: Bool) raises:
    comptime sf_cols = cols // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K)
    var gh = ctx.enqueue_create_host_buffer[.bfloat16](cols)
    for c in range(cols):
        # Gemma weights are offsets around zero: the norm multiplies by
        # `1 + gamma`.
        gh[c] = (_mix(7 * cols + c) * 0.6).cast[.bfloat16]()
    var gd = ctx.enqueue_create_buffer[.bfloat16](cols)
    ctx.enqueue_copy(gd, gh)
    var gamma = TileTensor[mut=False](gd, row_major(Idx[cols]))

    var scales_layout = row_major(
        ceildiv(rows, SF_MN_GROUP_SIZE),
        Idx[sf_cols],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var a = Case(ctx, rows, cols, 0, edges)
    var b = Case(ctx, rows, cols, 12345, edges)
    _run_chain[cols](ctx, rows, a, gamma)
    _run_chain[cols](ctx, rows, b, gamma)

    rms_norm_quantize_mxfp8(
        TileTensor(
            a.codes_fused.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[cols]),
        ),
        TileTensor(
            a.scales_fused.unsafe_ptr().unsafe_bitcast[
                Scalar[MXFP8_SF_DTYPE]
            ](),
            scales_layout,
        ),
        TileTensor[mut=False](a.x, row_major(rows, Idx[cols])),
        gamma,
        EPS,
        ctx,
    )
    ctx.synchronize()
    _check(ctx, "single", rows, a, edges)

    a.codes_fused.enqueue_fill(POISON)
    a.scales_fused.enqueue_fill(POISON)
    rms_norm_quantize_mxfp8_dual(
        TileTensor(
            a.codes_fused.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[cols]),
        ),
        TileTensor(
            a.scales_fused.unsafe_ptr().unsafe_bitcast[
                Scalar[MXFP8_SF_DTYPE]
            ](),
            scales_layout,
        ),
        TileTensor[mut=False](a.x, row_major(rows, Idx[cols])),
        TileTensor(
            b.codes_fused.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[cols]),
        ),
        TileTensor(
            b.scales_fused.unsafe_ptr().unsafe_bitcast[
                Scalar[MXFP8_SF_DTYPE]
            ](),
            scales_layout,
        ),
        TileTensor[mut=False](b.x, row_major(rows, Idx[cols])),
        gamma,
        EPS,
        ctx,
    )
    ctx.synchronize()
    _check(ctx, "dual0", rows, a, edges)
    _check(ctx, "dual1", rows, b, edges)
    _ = gd^


def main() raises:
    with DeviceContext() as ctx:
        # Decode rows around the 32-row single-matmul-quantize cutoff, the
        # MiniMax decode batch, and counts around the 128-row scale tile.
        for rows in [1, 8, 33, 40, 48, 56, 64, 127, 128, 129, 147]:
            _run[BLOCK_TIER_COLS](ctx, rows, False)
        _run[BLOCK_TIER_COLS](ctx, 4099, False)
        _run[BLOCK_TIER_COLS](ctx, 40, True)
        _run[BLOCK_TIER_COLS](ctx, 64, True)
        for rows in [1, 8, 33, 129, 147]:
            _run[WARP_TIER_COLS](ctx, rows, False)
        _run[WARP_TIER_COLS](ctx, 4099, False)
        _run[WARP_TIER_COLS](ctx, 40, True)
    print("PASS the fused RMSNorm and MXFP8 quantize equals the chain")
