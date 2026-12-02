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
"""Fused row kernels for the DSpine bridge write.

The staged write runs one launch per elementwise step: the square, the
mean reduce, the normalize, the code length's square and sum, and the
code scale. Each intermediate round-trips HBM. These kernels collapse
each reduction-plus-normalize pair into one rowwise launch, folding
every row-level op into the body that already holds the row in
registers.

Bit-exactness: each fold runs the same `ReduceSum` monoid over the same
shape and axis the staged `mo.reduce.add` lowers to, so the reduction
order is the scaffolder's, unchanged. The row-level arithmetic after
each fold spells the same expression the staged graph emits.
"""

from std.utils.coord import Coord, DynamicCoord
from std.math import sqrt
from std.sys import size_of
from std.utils.numerics import get_accum_type

from algorithm import rowwise
from algorithm.reduce_op import ReduceOp, Reducer
from algorithm.rowwise_types import at_axis
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel

comptime _F32_TINY = 1.1754943508222875e-38
"""torch.finfo(torch.float32).tiny, the clamp floor of the bridge RMS."""


comptime _Sum[dtype: DType, W: Int] = _BridgeSum[dtype, W]
"""The sum monoid alias the rowwise folds take."""


struct _BridgeSum[dtype: DType, W: Int](ReduceOp):
    """The lane-wise fp32 sum monoid, matching `ReduceSum`'s order.

    The staged `mo.reduce.add` folds with `builtin_kernels`' `ReduceSum`:
    lane-wise `acc += val` over tiles, a `reduce_add` horizontal collapse,
    then a hardware `reducer.sum` across threads. This struct replicates
    that logic exactly, so a fold here is bit-identical to the staged
    reduction. `builtin_kernels` is not an import of this package, so the
    monoid is spelled locally.

    Parameters:
        dtype: The accumulator dtype.
        W: SIMD width of the lane-wise accumulator.
    """

    comptime Single = _BridgeSum[Self.dtype, 1]
    comptime width = Self.W

    var acc: SIMD[Self.dtype, Self.W]

    @inline(.always)
    def __init__(out self):
        self.acc = SIMD[Self.dtype, Self.W](0)

    @inline(.always)
    def accumulate[
        val_dtype: DType, w: Int
    ](
        mut self,
        val: SIMD[val_dtype, w],
        idx: SIMD[.int64, w] = SIMD[.int64, w](0),
    ):
        self.acc += Self.pad[
            Self.W,
            Self.dtype,
            Scalar[Self.dtype](0),
        ](val)

    @inline(.always)
    def join(mut self, other: Self):
        self.acc += other.acc

    @inline(.always)
    def __getitem__(self, j: Int) -> Self.Single:
        var r = Self.Single()
        r.acc[0] = self.acc[j]
        return r

    @inline(.always)
    def __setitem__(mut self, j: Int, s: Self.Single):
        self.acc[j] = s.acc[0]

    @inline(.always)
    def reduce(self) -> Self.Single:
        var r = Self.Single()
        r.acc[0] = self.acc.reduce_add()
        return r

    @inline(.always)
    def join_parallel[R: Reducer](mut self, reducer: R):
        comptime if Self.dtype in (
            DType.float16,
            DType.bfloat16,
            DType.float32,
            DType.int32,
            DType.uint32,
            DType.int64,
            DType.uint64,
        ):
            self.acc[0] = reducer.sum(self.acc[0])
        else:
            reducer.generic(self)
        self.acc = SIMD[Self.dtype, Self.W](self.acc[0])


def bridge_norm[
    dtype: DType,
    rank: Int,
    InputFn: ImplicitlyCopyable
    & RegisterPassable
    & (def[width: Int, alignment: Int](Coord) -> SIMD[.float32, width]),
    NormedFn: ImplicitlyCopyable
    & RegisterPassable
    & (
        def[
            width: SIMDLength, alignment: Int
        ](Coord, SIMD[dtype, width]) -> None
    ),
    RmsFn: ImplicitlyCopyable
    & RegisterPassable
    & (def[width: SIMDLength](Coord, SIMD[.float32, width]) -> None),
    /,
    reduce_dim: Int,
](
    input_fn: InputFn,
    normed_fn: NormedFn,
    rms_fn: RmsFn,
    shape: Coord,
    eps: Scalar[DType.float32],
    context: DeviceContext.Optional = DeviceContext.NoneValue,
) raises:
    """Fuses the bridge read's RMS and normalize into one launch.

    Computes `rms = sqrt(max(mean(f * f), tiny))` and
    `normalized = (f / (rms + eps)).cast(dtype)` per row, the staged
    write's first two steps, with `f` read once.

    Parameters:
        dtype: The normalized rows' element type.
        rank: The iteration domain's rank.
        InputFn: Loads `f` at a coord.
        NormedFn: Stores the normalized row.
        RmsFn: Stores the per-row RMS.
        reduce_dim: The row axis.

    Args:
        input_fn: Loads `f` at a coord.
        normed_fn: Stores the normalized row.
        rms_fn: Stores the per-row RMS.
        shape: The iteration domain.
        eps: The bridge epsilon.
        context: Device context.
    """
    comptime accum = DType.float32
    comptime assert shape.rank == rank, "shape.rank must be the same as rank"
    comptime assert shape.is_flat, "shape must be flat"
    comptime simd_width = rowwise.pick_simd_width[
        _Sum[accum, 1], context.T.target, 64, DType.float32, accum
    ]()
    var axis_size = Int(shape[reduce_dim])

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var axis_size, var eps, var input_fn, var normed_fn, var rms_fn
    }:
        comptime row_rank = row_coords.rank

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var input_fn} -> SIMD[
            DType.float32, width
        ]:
            return input_fn[width, alignment](idx)

        var row = rowwise.Row[
            params, accum, DType.float32, reduce_dim, row_rank, keep_tile=True
        ](row_coords, axis_size, ctx_p, load)

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[DType.float32, width],
            idx: DynamicCoord[DType.int, row_rank],
        ) {} -> SIMD[accum, width]:
            var tile_accum = tile.cast[accum]()
            return tile_accum * tile_accum

        var ssq = row.reduce[_Sum[accum, params.simd_width]](square, load).acc
        # The staged mean multiplies by 1/n; the clamp and sqrt follow.
        var mean = ssq[0] * (1.0 / Float32(axis_size)).cast[accum]()
        var rms = sqrt(max(mean, Scalar[accum](_F32_TINY)))
        # W-wide, so the terminal's per-width `slice` reads one lane.
        var denom_wide = SIMD[accum, params.simd_width](rms + eps.cast[accum]())

        # The per-row RMS scalar, stored once per row. `Row` is not
        # copyable, so the coord rides the closure instead.
        var row_coord = row.row_coord

        @inline(.always)
        def write_rms() {var rms, var rms_fn, var row_coord}:
            var oc = at_axis[reduce_dim](row_coord, 0)
            rms_fn[params.emit_tile_width](
                oc, SIMD[.float32, params.emit_tile_width](rms)
            )

        rowwise.once(write_rms, ctx_p)

        @inline(.always)
        def write[
            width: Int
        ](
            tile: SIMD[DType.float32, width],
            idx: DynamicCoord[DType.int, row_rank],
        ) {
            var denom_wide,
            var normed_fn,
            var ctx_p,
        }:
            comptime alignment = ctx_p.element_alignment[dtype, width]()
            # The staged expression: f / (rms + eps), then the state cast.
            normed_fn[width, alignment](
                idx,
                (tile.cast[accum]() / denom_wide.slice[width]()).cast[dtype](),
            )

        row.elementwise(write, load)

    rowwise.launch[
        axis=reduce_dim,
        simd_width=simd_width,
        num_phases=2,
        dtype_size=size_of[dtype](),
        computationally_expensive=True,
        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
    ](body, shape, context)


def bridge_codes[
    dtype: DType,
    rank: Int,
    InputFn: ImplicitlyCopyable
    & RegisterPassable
    & (def[width: Int, alignment: Int](Coord) -> SIMD[.float32, width]),
    OutputFn: ImplicitlyCopyable
    & RegisterPassable
    & (
        def[
            width: SIMDLength, alignment: Int
        ](Coord, SIMD[dtype, width]) -> None
    ),
    /,
    reduce_dim: Int,
](
    input_fn: InputFn,
    output_fn: OutputFn,
    shape: Coord,
    eps: Scalar[DType.float32],
    scale: Scalar[DType.float32],
    context: DeviceContext.Optional = DeviceContext.NoneValue,
) raises:
    """Fuses the bridge code length and scale into one launch.

    Computes `codes = (scale * projected / (sqrt(sum(projected^2)) +
    eps)).cast(dtype)` per row, the staged write's code step, with
    `projected` read once.

    Parameters:
        dtype: The code rows' element type.
        rank: The iteration domain's rank.
        InputFn: Loads `projected` at a coord.
        OutputFn: Stores the code row.
        reduce_dim: The row axis.

    Args:
        input_fn: Loads `projected` at a coord.
        output_fn: Stores the code row.
        shape: The iteration domain.
        eps: The bridge epsilon.
        scale: `sqrt(code_size)`.
        context: Device context.
    """
    comptime accum = DType.float32
    comptime assert shape.rank == rank, "shape.rank must be the same as rank"
    comptime assert shape.is_flat, "shape must be flat"
    comptime simd_width = rowwise.pick_simd_width[
        _Sum[accum, 1], context.T.target, 64, DType.float32, accum
    ]()
    var axis_size = Int(shape[reduce_dim])

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var axis_size, var eps, var scale, var input_fn, var output_fn
    }:
        comptime row_rank = row_coords.rank

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var input_fn} -> SIMD[
            DType.float32, width
        ]:
            return input_fn[width, alignment](idx)

        var row = rowwise.Row[
            params, accum, DType.float32, reduce_dim, row_rank, keep_tile=True
        ](row_coords, axis_size, ctx_p, load)

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[DType.float32, width],
            idx: DynamicCoord[DType.int, row_rank],
        ) {} -> SIMD[accum, width]:
            var tile_accum = tile.cast[accum]()
            return tile_accum * tile_accum

        var ssq = row.reduce[_Sum[accum, params.simd_width]](square, load).acc
        var length = sqrt(ssq[0])
        # W-wide, so the terminal's per-width `slice` reads one lane.
        var denom_wide = SIMD[accum, params.simd_width](
            length + eps.cast[accum]()
        )

        @inline(.always)
        def write[
            width: Int
        ](
            tile: SIMD[DType.float32, width],
            idx: DynamicCoord[DType.int, row_rank],
        ) {
            var scale,
            var denom_wide,
            var output_fn,
            var ctx_p,
        }:
            comptime alignment = ctx_p.element_alignment[dtype, width]()
            # The staged expression: (scale * projected) / (length + eps).
            var scaled = scale.cast[accum]() * tile.cast[accum]()
            output_fn[width, alignment](
                idx, (scaled / denom_wide.slice[width]()).cast[dtype]()
            )

        row.elementwise(write, load)

    rowwise.launch[
        axis=reduce_dim,
        simd_width=simd_width,
        num_phases=2,
        dtype_size=size_of[dtype](),
        computationally_expensive=True,
        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
    ](body, shape, context)
