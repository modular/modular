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

from extensibility import Storable, Tensor
from layout.coord import Coord, CoordLike, DynamicCoord
from qaic_max.sync import sync_threads


@fieldwise_init
struct NoMatmulEpilogue(TrivialRegisterPassable):
    """Identity epilogue: passes values through unchanged."""

    @inline(.always)
    def __call__[
        w: SIMDLength, ot: DType
    ](self, row: Int, col: Int, v: SIMD[ot, w]) -> SIMD[ot, w]:
        return v


@inline(.always)
def matmul_no_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    """Free-function identity epilogue for the no-epilogue dispatch path.

    Passed as the `epilogue` argument when `has_epilogue=False`, allowing
    the compiler to infer `EpiType` from a plain function type rather than
    the `NoMatmulEpilogue` struct (which triggers a Mojo compiler crash
    in the trait-constraint inference path).
    """
    return val


struct EpilogueStore[
    _dtype: DType,
    EpiType: def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[
        ot, w
    ],
](Storable, Tensor):
    """A row-major `[rows, cols]` output whose `store` writes
    `epilogue(row, col, value)`.

    The matmul and GEMV bodies write their output through a `Storable`. This is
    the `Storable` for a caller that holds the output's pointer and an epilogue
    function rather than a fused output. `plain_store` builds one with nothing
    fused into the output.
    """

    comptime dtype: DType = Self._dtype
    comptime rank: Int = 2
    comptime _shape_types = TypeList.Splat[Trait=CoordLike, 2, Scalar[.int]]()
    comptime __shape_types = Self._shape_types.values

    var c: Pointer[Scalar[Self._dtype], MutUnsafeUntrackedOrigin]
    var dims: DynamicCoord[.int, 2]
    var epilogue: Self.EpiType

    @inline(.always)
    def __init__(
        out self,
        c: MutPointer[Scalar[Self._dtype], _],
        rows: Int,
        cols: Int,
        var epilogue: Self.EpiType,
    ):
        """Builds the store for a row-major `[rows, cols]` output.

        Args:
            c: The output.
            rows: The number of output rows.
            cols: The number of output columns, which is also the row pitch.
            epilogue: Computes each vector's stored value from its result.
        """
        self.c = c.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.dims = DynamicCoord[.int, 2](rows, cols)
        self.epilogue = epilogue^

    @inline(.always)
    def shape(self) -> Coord[*Self._shape_types]:
        """Returns the output's shape, `[rows, cols]`.

        Returns:
            The shape.
        """
        return self.dims

    @inline(.always)
    def store[
        width: Int, element_alignment: Int = 1
    ](self, idx: Coord, value: SIMD[Self.dtype, width]):
        """Writes `epilogue(row, col, value)` as the `width` output elements
        from `idx`, which is `(row, col)`.

        Parameters:
            width: The number of elements.
            element_alignment: The alignment of the store, in elements.

        Args:
            idx: The coordinate of the first element.
            value: The computed elements.
        """
        var row = Int(idx[0].value())
        var col = Int(idx[1].value())
        self.c.unsafe_offset(
            row * Int(self.dims[1].value()) + col
        ).unsafe_store[width=width](
            self.epilogue[width, Self.dtype](row, col, value)
        )


@inline(.always)
def plain_store[
    dtype: DType, //
](c: MutPointer[Scalar[dtype], _], rows: Int, cols: Int) -> EpilogueStore[
    dtype, type_of(matmul_no_epilogue)
]:
    """Returns the `Storable` for a row-major `[rows, cols]` output with
    nothing fused into it.

    Parameters:
        dtype: The element type.

    Args:
        c: The output.
        rows: The number of output rows.
        cols: The number of output columns, which is also the row pitch.

    Returns:
        An `EpilogueStore` that writes each value unchanged.
    """
    return EpilogueStore(c, rows, cols, matmul_no_epilogue)


@inline(.always)
def apply_epilogue[
    dtype: DType,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    Cc_out: Pointer[UInt8, MutUnsafeAnyOrigin],
    epilogue: EpiType,
    row_start: Int,
    col_start: Int,
    mc_curr: Int,
    nc: Int,
    thread_id: UInt32,
    is_hmx: Bool,
):
    """Applies elementwise epilogue to the row-major Cc_out tile in VTCM.

    HVX threads 0-3 split rows in round-robin (stride 4). Thread 4 (HMX/DMA)
    skips. Each row is processed as one SIMD[dtype, 32] vector (nc must equal 32).
    Ends with a barrier so the caller can safely DMA Cc_out.
    """
    comptime SIMD_W: Int = 32
    if not is_hmx:
        var f16_ptr = Cc_out.unsafe_bitcast[Scalar[dtype]]()
        for r in range(Int(thread_id), mc_curr, 4):
            var off = r * nc
            var vec = f16_ptr.unsafe_offset(off).unsafe_load[width=SIMD_W]()
            (f16_ptr.unsafe_offset(off)).unsafe_store[width=SIMD_W](
                epilogue[SIMD_W, dtype](row_start + r, col_start, vec)
            )
    sync_threads(thread_id)
