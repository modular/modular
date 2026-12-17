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
"""NPU implementation of reduction operations."""

from std.math import align_down
from std.sys.info import simd_width_of

from std.utils.coord import Coord, CoordLike
from std.utils.index import StaticTuple

# ===-----------------------------------------------------------------------===#
# NPU reduce implementation
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _reduce_generator_npu[
    num_reductions: Int,
    init_type: DType,
    InputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[dtype: DType, width: Int](Coord) -> SIMD[dtype, width],
    OutputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[dtype: DType, width: SIMDLength](
        Coord, StaticTuple[SIMD[dtype, width], num_reductions]
    ) -> None,
    ReduceFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[ty: DType, width: SIMDLength, reduction_idx: Int](
        SIMD[ty, width], SIMD[ty, width]
    ) -> SIMD[ty, width],
    shape_types: TypeList[Trait=CoordLike, ...],
](
    shape: Coord[*shape_types],
    init: StaticTuple[Scalar[init_type], num_reductions],
    reduce_dim: Int,
    input_0_fn: InputFnType,
    output_0_fn: OutputFnType,
    reduce_function: ReduceFnType,
):
    """Reduces on NPU using sequential SIMD accumulate (no warp shuffles).

    NPU reduction strategy: Load data in HVX-width SIMD chunks, accumulate
    into SIMD registers, reduce the final SIMD vector to scalar, then handle
    scalar remainder for unaligned tails. Single-core, rank-1 only.

    Parameters:
        num_reductions: The number of fused reductions to perform.
        init_type: The initial accumulator value type.
        InputFnType: The type of the input closure.
        OutputFnType: The type of the output closure.
        ReduceFnType: The type of the reduction closure.
        shape_types: The element types of the shape `Coord`.

    Args:
        shape: The shape of the tensor we are reducing.
        init: The value to start the reduction from.
        reduce_dim: The dimension we are reducing.
        input_0_fn: The closure to access the input tensor.
        output_0_fn: The closure to store to the output tensor.
        reduce_function: The closure implementing the reduction.
    """
    comptime rank = Coord[*shape_types].rank
    comptime assert rank == 1, "NPU reduction currently supports rank 1 only"

    var reduce_size = Int(shape[0])

    # SIMD accumulate loop
    comptime simd_width = simd_width_of[init_type]()
    var simd_compatible_size = align_down(reduce_size, simd_width)

    # Initialize SIMD accumulators
    var accum = StaticTuple[SIMD[init_type, simd_width], num_reductions]()
    comptime for i in range(num_reductions):
        accum[i] = init[i]

    # Main SIMD accumulate loop
    for offset in range(0, simd_compatible_size, simd_width):
        var val = input_0_fn[init_type, simd_width](Coord(offset))
        comptime for i in range(num_reductions):
            accum[i] = reduce_function[init_type, simd_width, i](accum[i], val)

    # Reduce SIMD vectors to scalars
    var scalar_accum = StaticTuple[Scalar[init_type], num_reductions]()
    comptime for i in range(num_reductions):

        @inline(.always)
        def reduce_wrapper[
            width: SIMDLength
        ](lhs: SIMD[init_type, width], rhs: SIMD[init_type, width]) {
            var reduce_function
        } -> SIMD[init_type, width]:
            return reduce_function[init_type, width, i](lhs, rhs)

        scalar_accum[i] = accum[i].reduce(reduce_wrapper)

    # Scalar remainder loop for unaligned tail
    for offset in range(simd_compatible_size, reduce_size):
        var val = input_0_fn[init_type, 1](Coord(offset))
        comptime for i in range(num_reductions):
            scalar_accum[i] = reduce_function[init_type, 1, i](
                scalar_accum[i], val
            )

    # Write output
    var output_val = StaticTuple[SIMD[init_type, 1], num_reductions]()
    comptime for i in range(num_reductions):
        output_val[i] = scalar_accum[i]
    output_0_fn[init_type, 1](Coord(0), output_val)
