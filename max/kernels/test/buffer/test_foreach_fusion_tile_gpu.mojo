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
"""GPU test for `foreach_fusion_tile`.

The functions below have the shape the graph compiler emits for a standalone
tile fusion: a `TileCompute` function that works in the slots `dst`, one staged
tile per operand and its scratch tiles.
A tile op writes through its first operand, so a value with a later user is
copied into a free slot first.
"""

from builtin_kernels.elementwise import Add, Cast, Mul
from builtin_primitives.primitives import foreach_fusion_tile
from extensibility import (
    IOSpec,
    ManagedTensorSlice,
    get_row_major_tensor_spec_static,
)
from extensibility.tile_compute import TileCompute
from layout import (
    Coord,
    TileTensor,
)
from layout.tile_tensor import _TileTensorLike
from max.gpu.host import DeviceContext
from std.testing import assert_equal
from std.utils.numerics import nan

comptime ROWS = 32
comptime COLS = 64
comptime NUM = ROWS * COLS


@always_inline
def _add_mul_abc[
    out_dtype: DType, //, *StagedTypes: _TileTensorLike
](
    index: Coord,
    dst: TileTensor[mut=True, out_dtype, ...],
    operands: Tuple[*StagedTypes],
):
    """`(lhs + rhs) * factor`: the result stays in `lhs`'s staged tile, slot 1,
    which the loop stores."""
    comptime Tile = TileTensor[
        out_dtype,
        type_of(dst)._LayoutType,
        MutAnyOrigin,
        Engine=type_of(dst)._Engine,
        address_space=type_of(dst).address_space,
    ]
    var tile1 = rebind[Tile](operands[0])
    var tile2 = rebind[Tile](operands[1])
    var tile3 = rebind[Tile](operands[2])
    _ = Add.elementwise(tile1, tile2)
    _ = Mul.elementwise(tile1, tile3)


@always_inline
def _add_mul_aba[
    out_dtype: DType, //, *StagedTypes: _TileTensorLike
](
    index: Coord,
    dst: TileTensor[mut=True, out_dtype, ...],
    operands: Tuple[*StagedTypes],
):
    """`(lhs + rhs) * lhs`: `lhs` has a later user, so it is copied into `dst`
    first."""
    comptime Tile = TileTensor[
        out_dtype,
        type_of(dst)._LayoutType,
        MutAnyOrigin,
        Engine=type_of(dst)._Engine,
        address_space=type_of(dst).address_space,
    ]
    var tile0 = rebind[Tile](dst)
    var tile1 = rebind[Tile](operands[0])
    var tile2 = rebind[Tile](operands[1])
    _ = Cast.elementwise(tile0, tile1)
    _ = Add.elementwise(tile0, tile2)
    _ = Mul.elementwise(tile0, tile1)


@always_inline
def _scratch_expr[
    out_dtype: DType, //, *StagedTypes: _TileTensorLike
](
    index: Coord,
    dst: TileTensor[mut=True, out_dtype, ...],
    operands: Tuple[*StagedTypes],
):
    """`((lhs + rhs) + lhs * rhs) * lhs`: `dst` holds the first sum and `rhs` is
    still read by the product, so the second copy of `lhs` takes a scratch
    tile. The result stays in the scratch tile, which the loop stores
    (`result_slot=3`)."""
    comptime Tile = TileTensor[
        out_dtype,
        type_of(dst)._LayoutType,
        MutAnyOrigin,
        Engine=type_of(dst)._Engine,
        address_space=type_of(dst).address_space,
    ]
    var tile0 = rebind[Tile](dst)
    var tile1 = rebind[Tile](operands[0])
    var tile2 = rebind[Tile](operands[1])
    var tile3 = rebind[Tile](operands[2])
    _ = Cast.elementwise(tile0, tile1)
    _ = Add.elementwise(tile0, tile2)
    _ = Cast.elementwise(tile3, tile1)
    _ = Mul.elementwise(tile3, tile2)
    _ = Add.elementwise(tile3, tile0)
    _ = Mul.elementwise(tile3, tile1)


def _lhs_value(index: Int) -> Float32:
    return Float32(index % 7) - 3


def _rhs_value(index: Int) -> Float32:
    return Float32(index % 5) + 1


def _factor_value(index: Int) -> Float32:
    return Float32(index % 3) - 1


comptime ADD_MUL_ABC = 0
"""`(lhs + rhs) * factor`, from `_add_mul_abc`."""
comptime ADD_MUL_ABA = 1
"""`(lhs + rhs) * lhs`, from `_add_mul_aba`."""
comptime ADD_MUL_SCRATCH = 2
"""`((lhs + rhs) + lhs * rhs) * lhs`, from `_scratch_expr`."""


@always_inline
def _expected[mode: Int](index: Int) -> Float32:
    comptime if mode == ADD_MUL_ABC:
        return (_lhs_value(index) + _rhs_value(index)) * _factor_value(index)
    elif mode == ADD_MUL_ABA:
        return (_lhs_value(index) + _rhs_value(index)) * _lhs_value(index)
    else:
        return (
            (_lhs_value(index) + _rhs_value(index))
            + _lhs_value(index) * _rhs_value(index)
        ) * _lhs_value(index)


comptime _spec = get_row_major_tensor_spec_static[.float32, 2, ROWS, COLS]()
comptime _MTS = ManagedTensorSlice[
    mut=True, io_spec=IOSpec.Unknown, static_spec=_spec
]


def _run[
    compute: TileCompute,
    scratch_dtypes: ParameterList[T=DType, ...],
    mode: Int,
    result_slot: Int = 0,
](ctx: DeviceContext) raises:
    var lhs_dev = ctx.enqueue_create_buffer[DType.float32](NUM)
    var rhs_dev = ctx.enqueue_create_buffer[DType.float32](NUM)
    var factor_dev = ctx.enqueue_create_buffer[DType.float32](NUM)
    var out_dev = ctx.enqueue_create_buffer[DType.float32](NUM)
    with lhs_dev.map_to_host() as lhs:
        for index in range(NUM):
            lhs[index] = _lhs_value(index)
    with rhs_dev.map_to_host() as rhs:
        for index in range(NUM):
            rhs[index] = _rhs_value(index)
    with factor_dev.map_to_host() as factor:
        for index in range(NUM):
            factor[index] = _factor_value(index)
    # A NaN equals no expected value, so an element that the loop does not
    # store fails the check.
    with out_dev.map_to_host() as host:
        for index in range(NUM):
            host[index] = nan[DType.float32]()

    # The graph compiler holds every tensor as a `ManagedTensorSlice` and
    # converts each capture with `to_tile_tensor()` at the call.
    var lhs = _MTS(lhs_dev.unsafe_ptr(), (ROWS, COLS))
    var rhs = _MTS(rhs_dev.unsafe_ptr(), (ROWS, COLS))
    var factor = _MTS(factor_dev.unsafe_ptr(), (ROWS, COLS))
    var out = _MTS(out_dev.unsafe_ptr(), (ROWS, COLS))
    var lhs_tile = lhs.to_tile_tensor()
    var rhs_tile = rhs.to_tile_tensor()
    var factor_tile = factor.to_tile_tensor()
    var out_tile = out.to_tile_tensor()

    # Only `ADD_MUL_ABC` reads `factor`, so only it takes a third operand.
    comptime if mode == ADD_MUL_ABC:
        foreach_fusion_tile[
            compute, scratch_dtypes=scratch_dtypes, result_slot=result_slot
        ](out_tile, lhs_tile, rhs_tile, factor_tile, ctx=ctx)
    else:
        foreach_fusion_tile[
            compute, scratch_dtypes=scratch_dtypes, result_slot=result_slot
        ](out_tile, lhs_tile, rhs_tile, ctx=ctx)

    var bad = 0
    with out_dev.map_to_host() as got:
        for index in range(NUM):
            if got[index] != _expected[mode](index):
                if bad < 4:
                    print(
                        "  [",
                        index,
                        "]: got",
                        got[index],
                        "expected",
                        _expected[mode](index),
                    )
                bad += 1
    assert_equal(bad, 0)
    _ = lhs_dev^
    _ = rhs_dev^
    _ = factor_dev^
    _ = out_dev^


def main() raises:
    with DeviceContext() as ctx:
        _run[
            _add_mul_abc,
            ParameterList.Of[T=DType](),
            ADD_MUL_ABC,
            result_slot=1,
        ](ctx)
        _run[_add_mul_aba, ParameterList.Of[T=DType](), ADD_MUL_ABA](ctx)
        _run[
            _scratch_expr,
            ParameterList.Of[DType.float32](),
            ADD_MUL_SCRATCH,
            result_slot=3,
        ](ctx)
    print("test_foreach_fusion_tile_gpu OK")
