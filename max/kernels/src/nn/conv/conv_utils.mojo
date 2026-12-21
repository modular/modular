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

"""Utilities for direct convolution kernels on CPU.

Provides convolution shape description, L2 tiling heuristics, micro-kernel
shape selection, and work partitioning helpers used by the direct and
im2col convolution implementations.
"""

from std.math import align_down, ceildiv, sqrt
from std.sys._build import is_debug_build
from std.sys.info import CompilationTarget, simd_width_of, size_of

from layout import TileTensor, UNKNOWN_VALUE
from layout.coord import Coord, CoordLike, DynamicCoord, _Flattened, coord
from linalg.utils import partition_work


@inline(.always)
def _int_coord[
    rank: Int, dtype: DType = DType.int
](values: Coord) -> DynamicCoord[dtype, rank]:
    """Converts a flat `Coord` of any element types to runtime integers.

    Conv entry points accept stride, dilation, and padding as any flat `Coord`,
    so callers can pass tuples, static values, or values of another integer
    type. The backends take runtime `Scalar[dtype]` elements. Unlike
    `Coord.make_dynamic`, the result type is spelled with `rank`, so this also
    narrows a coordinate whose rank is a parameter, such as `conv_rank`, to
    the fixed-rank `Coord` a backend takes inside a `comptime if` on the rank.

    Parameters:
        rank: The number of elements in `values`.
        dtype: The integer type of the result elements.

    Args:
        values: The coordinate to convert.

    Returns:
        A `Coord` that holds each element of `values` as a `Scalar[dtype]`.
    """
    comptime assert values.rank == rank, "values must have `rank` elements"
    var result = DynamicCoord[dtype, rank]()
    comptime for i in range(rank):
        result.replace_dynamic[i](Scalar[dtype](Int(values[i])))
    return result


# ===----------------------------------------------------------------------=== #
# Epilogue Helper                                                              #
# ===----------------------------------------------------------------------=== #


comptime _conv_epilogue_fn_signature = def(Coord, Int) -> None

comptime ConvEpilogueFn = (
    ImplicitlyCopyable & RegisterPassable & _conv_epilogue_fn_signature
)
"""Fused epilogue applied over a whole `f_size`-long run at `coords`.

Distinct from `ConvSimdEpilogueFn`, which receives the value; this one receives
only the coordinate and the run length. Rank-N in the output's own space; the
`Coord` carries its rank, so there is no `rank` parameter.
"""


@fieldwise_init
struct NoConvEpilogue(
    ImplicitlyCopyable,
    RegisterPassable,
    def(Coord, Int) -> None,
):
    """Stands in for a `ConvEpilogueFn` argument on code paths that apply no
    epilogue."""

    @inline(.always)
    def __call__(self, coords: Coord, f_size: Int):
        """Does nothing.

        Args:
            coords: Output coordinates of the run, unused.
            f_size: Length of the run, unused.
        """
        pass


comptime _conv_simd_epilogue_fn_signature = def[
    dtype: DType, width: SIMDLength, alignment: Int = 1
](Coord, SIMD[dtype, width]) -> None

comptime ConvSimdEpilogueFn = (
    ImplicitlyCopyable & RegisterPassable & _conv_simd_epilogue_fn_signature
)
"""Fused elementwise store epilogue for convolution: `(coord, value) -> None`.

The coordinate is rank-N in the output's own space (NHWC / NDHWC), unlike
`linalg.utils.ElementwiseEpilogueFn`, which is always rank 2. The `Coord`
carries its own rank. The closure stores the value itself, so it must not
capture the output tensor passed alongside it; use `ConvSimdComputeFn` there.
"""


@inline(.always)
def _no_conv_simd_epilogue_body[
    dtype: DType, width: SIMDLength, alignment: Int = 1
](coords: Coord, val: SIMD[dtype, width]):
    pass


@inline(.always)
def _as_conv_simd_epilogue_fn[
    EpilogueFnType: ConvSimdEpilogueFn
](epilogue_fn: EpilogueFnType) -> EpilogueFnType:
    return epilogue_fn


comptime no_conv_simd_epilogue_fn = _as_conv_simd_epilogue_fn(
    _no_conv_simd_epilogue_body
)
"""Stands in for a `ConvSimdEpilogueFn` argument on code paths that store the
output directly."""


comptime _conv_simd_compute_fn_signature = def[
    dtype: DType, width: SIMDLength, alignment: Int = 1
](Coord, SIMD[dtype, width]) -> SIMD[dtype, width]

comptime ConvSimdComputeFn = (
    ImplicitlyCopyable & RegisterPassable & _conv_simd_compute_fn_signature
)
"""Fused convolution compute epilogue: `(coords, value) -> value`.

The coordinates are rank-N in the output's own space (NHWC or NDHWC). The
kernel stores the returned value into its output, so the closure never
captures the output and can travel next to it.
"""


@inline(.always)
def _identity_conv_simd_compute_body[
    dtype: DType, width: SIMDLength, alignment: Int = 1
](coords: Coord, val: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return val


@inline(.always)
def _as_conv_simd_compute_fn[
    ComputeFnType: ConvSimdComputeFn
](compute_fn: ComputeFnType) -> ComputeFnType:
    return compute_fn


comptime no_conv_simd_compute_fn = _as_conv_simd_compute_fn(
    _identity_conv_simd_compute_body
)
"""Stands in for a `ConvSimdComputeFn` argument on code paths that apply no
compute epilogue."""


# ===----------------------------------------------------------------------=== #
# Wrapper for  Convolution Shape                                               #
# ===----------------------------------------------------------------------=== #


struct ConvShape[rank: Int](ImplicitlyCopyable, RegisterPassable):
    """A shape struct describing the convolution dimensions.

    Parameters:
        rank: Spatial rank of the convolution (1, 2, or 3).
    """

    var n: Int  # Input batch size.

    var input_dims: DynamicCoord[.int64, Self.rank]  # Ex H and W for 2D
    var output_dims: DynamicCoord[
        DType.int64, Self.rank
    ]  # Ex HO and WO for 2D.
    var filter_dims: DynamicCoord[.int64, Self.rank]  # Ex R and S for 2D.

    var c: Int  # Input channel.
    var f: Int  # Output channel.

    var stride: DynamicCoord[.int64, Self.rank]

    var dilation: DynamicCoord[.int64, Self.rank]

    # TODO: change paddings to
    # pad_lower: DynamicCoord[DType.int64, rank]
    # pad_upper: DynamicCoord[DType.int64, rank]
    var pad_d: DynamicCoord[.int64, 2]
    var pad_h: DynamicCoord[.int64, 2]
    var pad_w: DynamicCoord[.int64, 2]

    var num_groups: Int

    @inline(.always)
    def __init__(
        out self,
        n: Int,
        input_dims: DynamicCoord[.int64, Self.rank],
        output_dims: DynamicCoord[.int64, Self.rank],
        filter_dims: DynamicCoord[.int64, Self.rank],
        c: Int,
        f: Int,
        stride: DynamicCoord[.int64, Self.rank],
        dilation: DynamicCoord[.int64, Self.rank],
        pad_d: DynamicCoord[.int64, 2],
        pad_h: DynamicCoord[.int64, 2],
        pad_w: DynamicCoord[.int64, 2],
        num_groups: Int,
    ):
        self.n = n
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.filter_dims = filter_dims
        self.c = c
        self.f = f
        self.stride = stride
        self.dilation = dilation
        self.pad_d = pad_d
        self.pad_h = pad_h
        self.pad_w = pad_w
        self.num_groups = num_groups

    @inline(.always)
    def d(self) -> Int:
        """Input depth."""

        comptime if Self.rank >= 3:
            return Int(self.input_dims[Self.rank - 3])
        else:
            return 1

    @inline(.always)
    def h(self) -> Int:
        """Input height."""

        comptime if Self.rank >= 2:
            return Int(self.input_dims[Self.rank - 2])
        else:
            return 1

    @inline(.always)
    def w(self) -> Int:
        """Input width."""
        return Int(self.input_dims[Self.rank - 1])

    @inline(.always)
    def do(self) -> Int:
        """Output depth."""

        comptime if Self.rank >= 3:
            return Int(self.output_dims[Self.rank - 3])
        else:
            return 1

    @inline(.always)
    def ho(self) -> Int:
        """Output height."""

        comptime if Self.rank >= 2:
            return Int(self.output_dims[Self.rank - 2])
        else:
            return 1

    @inline(.always)
    def wo(self) -> Int:
        """Output width."""
        return Int(self.output_dims[Self.rank - 1])

    @inline(.always)
    def q(self) -> Int:
        """Filter window depth."""

        comptime if Self.rank >= 3:
            return Int(self.filter_dims[Self.rank - 3])
        else:
            return 1

    @inline(.always)
    def r(self) -> Int:
        """Filter window height."""

        comptime if Self.rank >= 2:
            return Int(self.filter_dims[Self.rank - 2])
        else:
            return 1

    @inline(.always)
    def s(self) -> Int:
        """Filter window width."""
        return Int(self.filter_dims[Self.rank - 1])

    @inline(.always)
    def stride_at[axis: Int](self) -> Int:
        """Stride along `axis`.

        Parameters:
            axis: Spatial axis to read.
        """
        return Int(self.stride[axis])

    @inline(.always)
    def dilation_at[axis: Int](self) -> Int:
        """Dilation along `axis`.

        Parameters:
            axis: Spatial axis to read.
        """
        return Int(self.dilation[axis])

    @inline(.always)
    def pad_d_lower(self) -> Int:
        """Depth padding before the first input point."""
        return Int(self.pad_d[0])

    @inline(.always)
    def pad_h_lower(self) -> Int:
        """Height padding above the first input row."""
        return Int(self.pad_h[0])

    @inline(.always)
    def pad_w_lower(self) -> Int:
        """Width padding left of the first input column."""
        return Int(self.pad_w[0])

    @inline(.always)
    def filter_window_flat_size(self) -> Int:
        return Int(self.filter_dims.product())

    @inline(.always)
    def input_image_flat_size(self) -> Int:
        return Int(self.input_dims.product())

    @inline(.always)
    def output_image_flat_size(self) -> Int:
        return Int(self.output_dims.product())

    @inline(.always)
    def output_space_dims(self) -> DynamicCoord[.int64, Self.rank]:
        """Output spatial dimensions in the output's own (NHWC) space."""
        return self.output_dims

    @inline(.always)
    def output_flat_coord_to_input_offset(
        self, n: Int, output_flat_coord: Int
    ) -> Int:
        comptime assert (
            Self.rank == 1 or Self.rank == 2 or Self.rank == 3
        ), "Only support 1d, 2d, and 3d convolution."

        comptime match Self.rank:
            case 1:
                var w = (
                    output_flat_coord * self.stride_at[0]() - self.pad_w_lower()
                )

                return self.c * w

            case 2:
                # Unpack output coordinates
                var ho, wo = divmod(output_flat_coord, self.wo())

                # Input coordinates
                var h = ho * self.stride_at[0]() - self.pad_h_lower()
                var w = wo * self.stride_at[1]() - self.pad_w_lower()

                return self.c * (w + self.w() * (h + n * self.h()))

            case 3:
                # Unpack output coordinates
                var doho, wo = divmod(output_flat_coord, self.wo())
                var do, ho = divmod(doho, self.ho())

                # Input coordinates
                var d = do * self.stride_at[0]() - self.pad_d_lower()
                var h = ho * self.stride_at[1]() - self.pad_h_lower()
                var w = wo * self.stride_at[2]() - self.pad_w_lower()

                return self.c * (
                    w + self.w() * (h + self.h() * (d + self.d() * self.n))
                )

            case _:
                # Pass compile.
                return -1

    @inline(.always)
    def matmul_M(self) -> Int:
        return self.n * self.output_image_flat_size() * self.num_groups

    @inline(.always)
    def matmul_N(self) -> Int:
        return self.f // self.num_groups

    @inline(.always)
    def matmul_K(self) -> Int:
        return self.c * self.filter_window_flat_size() // self.num_groups

    @inline(.always)
    def padded(self) -> Bool:
        return (
            self.pad_w != coord[0, 0]
            or self.pad_h != coord[0, 0]
            or self.pad_d != coord[0, 0]
        )

    @inline(.always)
    def c_per_group(self) -> Int:
        """Returns the number of channels per group. Channel count must be divisible by group size.
        """
        return self.c // self.num_groups

    @inline(.always)
    def f_per_group(self) -> Int:
        """Returns the number of filters per group. Filter count must be divisible by group size.
        """
        return self.f // self.num_groups

    @inline(.always)
    def f_to_group(self, f_idx: Int) -> Int:
        """Given a global filter idx, returns the group idx of the group the filter belongs to.

        Args:
            f_idx: Global filter index across all groups.
        """
        return f_idx // self.f_per_group()

    @inline(.always)
    def c_to_group(self, c_idx: Int) -> Int:
        """Given a global channel idx, returns the group idx of the group the channel belongs to.

        Args:
            c_idx: Global channel index across all groups.
        """
        return c_idx // self.c_per_group()

    @inline(.always)
    def f_in_group(self, f_idx: Int) -> Int:
        """Given a global filter idx, returns the offset of the filter in its group.

        Args:
            f_idx: Global filter index across all groups.
        """
        return f_idx % self.f_per_group()

    @inline(.always)
    def c_in_group(self, c_idx: Int) -> Int:
        """Given a global channel idx, returns the offset of the channel in its group.

        Args:
            c_idx: Global channel index across all groups.
        """
        return c_idx % self.c_per_group()


@inline(.always)
def get_conv_shape[
    rank: Int,
    filter_packed: Bool,
](
    output: TileTensor,
    input: TileTensor[mut=False, ...],
    filter: TileTensor[mut=False, ...],
    stride: DynamicCoord[.int64, rank],
    dilation: DynamicCoord[.int64, rank],
    pad_d: DynamicCoord[.int64, 2],
    pad_h: DynamicCoord[.int64, 2],
    pad_w: DynamicCoord[.int64, 2],
    num_groups: Int,
) -> ConvShape[rank]:
    """Builds a `ConvShape` from the output, input, and filter tile tensors.

    Parameters:
        rank: Spatial rank of the convolution (1, 2, or 3).
        filter_packed: Whether the filter tensor stores spatial dimensions
            starting at index 1 (packed) rather than index 0.

    Args:
        output: Output tile tensor in NHWC layout.
        input: Input tile tensor in NHWC layout.
        filter: Filter tile tensor.
        stride: Per-dimension stride values.
        dilation: Per-dimension dilation values.
        pad_d: Depth padding as `(lower, upper)`.
        pad_h: Height padding as `(lower, upper)`.
        pad_w: Width padding as `(lower, upper)`.
        num_groups: Number of convolution groups.

    Returns:
        A populated `ConvShape` describing the convolution dimensions.
    """
    var output_dims = DynamicCoord[.int64, rank]()
    var input_dims = DynamicCoord[.int64, rank]()
    var filter_dims = DynamicCoord[.int64, rank]()

    comptime for i in range(rank):
        output_dims[i] = rebind[output_dims.Ts[i]](Int64(output.dim[i + 1]()))
        input_dims[i] = rebind[input_dims.Ts[i]](Int64(input.dim[i + 1]()))

        comptime if filter_packed:
            filter_dims[i] = rebind[filter_dims.Ts[i]](
                Int64(filter.dim[i + 1]())
            )
        else:
            filter_dims[i] = rebind[filter_dims.Ts[i]](Int64(filter.dim[i]()))

    return ConvShape[rank](
        n=Int(input.dim[0]()),
        input_dims=input_dims,
        output_dims=output_dims,
        filter_dims=filter_dims,
        c=Int(input.dim[rank + 1]()),
        f=Int(output.dim[rank + 1]()),
        stride=stride,
        dilation=dilation,
        pad_d=pad_d,
        pad_h=pad_h,
        pad_w=pad_w,
        num_groups=num_groups,
    )


@inline(.always)
def get_conv_tile_size[dtype: DType]() -> Int:
    """Returns the convolution L2 cache tile size in elements for the target.

    The rule-of-thumb is one half of the L2 cache size, rounded up to a
    multiple of nine to suit common 3x3 filter windows.

    Parameters:
        dtype: Element type of the convolution operands, used to convert the
            target L2 cache byte budget into an element count.
    """
    comptime KB = 1024

    # See MatmulUtils for context on tile size for debug built and macos.
    comptime if is_debug_build():
        return 4 * KB // size_of[dtype]()

    comptime if CompilationTarget.is_macos():
        return 64 * KB // size_of[dtype]()

    comptime if CompilationTarget.has_neon() or CompilationTarget.has_avx512f():
        #  Graviton 2 and Skylake server
        # have a 1 MiB L2 cache
        return 576 * KB // size_of[dtype]()

    # AMD Rome has a 512 KiB L2 cache.
    return 288 * KB // size_of[dtype]()


@inline(.always)
def get_conv_tile_shape[
    dtype: DType,
](c: Int, filter_window_size: Int, micro_kernel_width: Int,) -> Coord[Int, Int]:
    """Compute the (c, f) tile shape in L2.

    Assume NHWC layout, the tile shape is (R, S, c_tile, f_tile). R and S are
    by default fully covered. The heuristic tried to block in C as much as
    possible. If C is small, it would start to block F.

    Parameters:
        dtype: Element type of the convolution operands, used to derive the
            target SIMD width and L2 tile size.

    Args:
        c: Number of input channels, bounding the C tile size.
        filter_window_size: Flattened filter window size (the product of the
            spatial filter dimensions, for example `R * S` for 2D), divided
            into the L2 tile budget to size the C and F tiles.
        micro_kernel_width: Micro-kernel width in SIMD lanes; multiplied by
            the SIMD width to give the micro-kernel size in the F dimension,
            which sets the F tile granularity.
    """
    comptime simd_size = simd_width_of[dtype]()

    # Number of elements in tile.
    var tile_size = get_conv_tile_size[dtype]()
    # Number of elements in micro kernel's f dimension.
    var micro_kernel_f = micro_kernel_width * simd_size
    # Max C tile size, assuming R, S, and micro_kernel_f are covered.
    # Round up to multiple simd_size
    var CF_tile_size = tile_size // filter_window_size
    var max_c_tile_size = (
        max(CF_tile_size // micro_kernel_f // simd_size, 1) * simd_size
    )
    # C tile size is bounded by the input channels.
    var c_tile_size = min(max_c_tile_size, c)
    # F tile size is rounded up to multiple micro_kernel_f.
    var f_tile_size = (
        max(CF_tile_size // c_tile_size // micro_kernel_f, 1) * micro_kernel_f
    )

    return (c_tile_size, f_tile_size)


@inline(.always)
def extend_shape(
    in_shape: Coord, first: Int, last: Int
) -> DynamicCoord[.int64, in_shape.rank + 2]:
    """Extend input shape by inserting `first` and `last` at both ends.

    Args:
        in_shape: Input shape to extend.
        first: Value inserted at the front of the shape.
        last: Value inserted at the back of the shape.
    """
    comptime rank = in_shape.rank
    var out_shape = DynamicCoord[.int64, rank + 2]()
    out_shape.replace_dynamic[0](Int64(first))
    out_shape.replace_dynamic[rank + 1](Int64(last))

    comptime for i in range(rank):
        out_shape.replace_dynamic[i + 1](Int64(in_shape[i]))

    return out_shape


@inline(.always)
def append_shape(
    in_shape: Coord, last2nd: Int, last: Int
) -> DynamicCoord[.int64, in_shape.rank + 2]:
    """Append input shape by inserting `last2nd` and `last` at the end.

    Args:
        in_shape: Input shape to extend.
        last2nd: Value inserted at the second-to-last position.
        last: Value inserted at the last position.
    """
    comptime rank = in_shape.rank
    var out_shape = DynamicCoord[.int64, rank + 2]()
    out_shape.replace_dynamic[rank](Int64(last2nd))
    out_shape.replace_dynamic[rank + 1](Int64(last))

    comptime for i in range(rank):
        out_shape.replace_dynamic[i](Int64(in_shape[i]))

    return out_shape


@inline(.always)
def _empty_dynamic_coord[size: Int]() -> DynamicCoord[.int64, size]:
    """Returns a `Coord` of `size` runtime entries, all `UNKNOWN_VALUE`.

    Parameters:
        size: Number of entries.

    Returns:
        The coordinate with every leaf set to the unknown-dim sentinel.
    """
    var result = DynamicCoord[.int64, size]()
    comptime for i in range(size):
        result.replace_dynamic[i](Int64(UNKNOWN_VALUE))
    return result


@inline(.always)
def _pad_reorder_source[rank: Int, i: Int]() -> Int:
    """Returns the flat padding entry that moves to output position `i`.

    Graph-op padding is one `(before, after)` pair per spatial dimension. The
    attributes store per-dimension `(lower, upper)` pairs instead, which
    interleaves the two halves: position `i` takes `i % rank` from the first
    half and `i // rank` from the second.

    Parameters:
        rank: Spatial rank of the convolution (1, 2, or 3).
        i: Output position within the flattened padding.

    Returns:
        The source position of the entry that lands at `i`.
    """
    comptime if rank == 1:
        return i
    else:
        return (i % rank) * 2 + (i // rank)


@inline(.always)
def _runtime_coord[rank: Int, t: CoordLike]() -> DynamicCoord[.int64, rank]:
    """Returns `t`'s compile-time extents as a runtime `Coord`.

    A leaf whose type is statically known (a `ComptimeInt`) contributes its
    value; a runtime leaf (`Scalar`) contributes `UNKNOWN_VALUE`, so a caller
    never specializes on a value the kernel does not have at compile time.

    Parameters:
        rank: Number of entries in the resulting coordinate.
        t: The `CoordLike` type to flatten.

    Returns:
        The runtime coordinate with `UNKNOWN_VALUE` for runtime leaves.
    """
    comptime flat_types = _Flattened[*t.ParamListType]
    comptime assert flat_types.length == rank, "flat rank mismatch"

    var result = DynamicCoord[.int64, rank]()
    comptime for i in range(rank):
        comptime T = flat_types[i]
        comptime value = (
            Int64(T.static_value) if T.is_static_value else Int64(UNKNOWN_VALUE)
        )
        result.replace_dynamic[i](value)
    return result


@inline(.always)
def _runtime_padded_coord[
    rank: Int, t: CoordLike
]() -> DynamicCoord[.int64, rank * 2]:
    """Returns `t`'s extents in stored padding order as a runtime `Coord`.

    Parameters:
        rank: Spatial rank of the convolution (1, 2, or 3).
        t: The `CoordLike` type of the padding, in graph-op order.

    Returns:
        The runtime padding coordinate ordered as per-dimension
        `(lower, upper)` pairs.
    """
    comptime flat_types = _Flattened[*t.ParamListType]
    comptime assert flat_types.length == rank * 2, "flat rank mismatch"

    var result = DynamicCoord[.int64, rank * 2]()
    comptime for i in range(rank * 2):
        comptime src = _pad_reorder_source[rank, i]()
        comptime T = flat_types[src]
        comptime value = (
            Int64(T.static_value) if T.is_static_value else Int64(UNKNOWN_VALUE)
        )
        result.replace_dynamic[i](value)
    return result


struct ConvInfoStatic[rank: Int](Defaultable):
    """Holds statically known convolution attributes (padding, stride, dilation, groups).

    Stores the attributes as runtime coordinates, with `UNKNOWN_VALUE` for a
    dimension the kernel cannot know at compile time, and reports whether every
    field is known, enabling micro-kernel shape specialization.

    Parameters:
        rank: Spatial rank of the convolution (1, 2, or 3).
    """

    var pad: DynamicCoord[.int64, Self.rank * 2]
    var stride: DynamicCoord[.int64, Self.rank]
    var dilation: DynamicCoord[.int64, Self.rank]
    var num_groups: Int

    def __init__[
        pad_t: CoordLike, stride_t: CoordLike, dilation_t: CoordLike
    ](
        out self,
        pad: pad_t,
        stride: stride_t,
        dilation: dilation_t,
        num_groups: Int,
    ):
        """Builds the attributes from `Coord` padding, stride, and dilation.

        Static extents come from the coordinates' `ComptimeInt` leaves; a
        runtime (`Scalar`) leaf stays `UNKNOWN_VALUE`, so the attributes only
        claim an extent the kernel knows at compile time.

        Parameters:
            pad_t: The `CoordLike` type of the padding.
            stride_t: The `CoordLike` type of the stride.
            dilation_t: The `CoordLike` type of the dilation.

        Args:
            pad: Padding in graph-op order, reordered to per-dimension
                `(lower, upper)` pairs.
            stride: Stride along each spatial dimension.
            dilation: Dilation along each spatial dimension.
            num_groups: Number of convolution groups.
        """
        self.pad = _runtime_padded_coord[Self.rank, pad_t]()
        self.stride = _runtime_coord[Self.rank, stride_t]()
        self.dilation = _runtime_coord[Self.rank, dilation_t]()
        self.num_groups = num_groups

    @inline(.always)
    def __init__(out self):
        self.pad = _empty_dynamic_coord[Self.rank * 2]()
        self.stride = _empty_dynamic_coord[Self.rank]()
        self.dilation = _empty_dynamic_coord[Self.rank]()
        self.num_groups = UNKNOWN_VALUE

    @inline(.always)
    def __init__[
        pad_t: CoordLike, stride_t: CoordLike, dilation_t: CoordLike
    ](
        out self,
        pad: pad_t,
        stride: stride_t,
        dilation: dilation_t,
        input_c: Int,
        filter_c: Int,
    ):
        comptime assert (
            Self.rank == 3 or Self.rank == 2 or Self.rank == 1
        ), "Only support 1d/2d/3d/ conv attributes"

        var num_groups = UNKNOWN_VALUE
        if input_c != UNKNOWN_VALUE and filter_c != UNKNOWN_VALUE:
            num_groups = input_c // filter_c

        self.pad = _runtime_padded_coord[Self.rank, pad_t]()
        self.stride = _runtime_coord[Self.rank, stride_t]()
        self.dilation = _runtime_coord[Self.rank, dilation_t]()
        self.num_groups = num_groups

    @inline(.always)
    def all_known(self) -> Bool:
        comptime for i in range(Self.rank * 2):
            if Int(self.pad[i]) == UNKNOWN_VALUE:
                return False
        comptime for i in range(Self.rank):
            if Int(self.stride[i]) == UNKNOWN_VALUE:
                return False
            if Int(self.dilation[i]) == UNKNOWN_VALUE:
                return False
        return self.num_groups != UNKNOWN_VALUE

    @inline(.always)
    def pad_left(self) -> Int:
        # TODO: extend to 1d/3d.
        return Int(self.pad[1])

    @inline(.always)
    def pad_bottom(self) -> Int:
        # TODO: extend to 1d/3d.
        return Int(self.pad[0])

    @inline(.always)
    def strides(self) -> Coord[Int, Int]:
        return (Int(self.stride[0]), Int(self.stride[1]))

    @inline(.always)
    def dilations(self) -> Coord[Int, Int]:
        return (Int(self.dilation[0]), Int(self.dilation[1]))


def get_direct_conv_micro_kernel_height() -> Int:
    """Returns the micro-kernel height for direct convolution on the target CPU.
    """
    comptime if CompilationTarget.has_avx512f():
        return 6
    elif CompilationTarget.is_neoverse_n1():
        return 8
    elif CompilationTarget.has_neon():  # neon other than neoverse-N1
        return 6
    return 4


def get_direct_conv_micro_kernel_width() -> Int:
    """Returns the micro-kernel width for direct convolution on the target CPU.
    """
    comptime if CompilationTarget.has_avx512f():
        return 4
    elif CompilationTarget.is_neoverse_n1():
        return 2
    elif CompilationTarget.has_neon():  # neon other than neoverse-N1
        return 4
    return 3


def get_micro_kernel_shape[
    rank: Int, WO: Int, F: Int, conv_attr: ConvInfoStatic[rank], simd_size: Int
]() -> Coord[Int, Int]:
    """Selects the `(height, width)` micro-kernel tile shape for the target.

    When the output width, filter count, and convolution attributes are all
    statically known, the shape is tuned to minimize remainder work given the
    available SIMD register budget; otherwise a default per-target shape is
    returned.

    Parameters:
        rank: Spatial rank of the convolution.
        WO: Static output width, or `UNKNOWN_VALUE`.
        F: Static filter count, or `UNKNOWN_VALUE`.
        conv_attr: Static convolution attributes.
        simd_size: SIMD vector width for the target dtype.

    Args:

    Returns:
        A two-element `Coord` of `(micro_kernel_height, micro_kernel_width)`.
    """
    comptime optimize_static_shapes = WO != UNKNOWN_VALUE and F != UNKNOWN_VALUE and conv_attr.all_known()

    # Number of named simd registers for each architecture.
    # TODO: configure micro kernel shape are other architectures.
    comptime num_avx512_registers = 32
    comptime num_avx2_registers = 16

    comptime if optimize_static_shapes:
        # TODO: extend to 1d/3d.
        comptime has_padding = (
            Int(conv_attr.pad[0]) != 0
            or Int(conv_attr.pad[1]) != 0
            or Int(conv_attr.pad[2]) != 0
            or Int(conv_attr.pad[3]) != 0
        )

        comptime if CompilationTarget.has_avx512f():
            # The micro tile is m rows by n*simd_size columns.
            # The register usage in tiling for avx512/avx2:
            #   (1) load n registers in F dimension.
            #   (2) broadcast 1 element from each row into 1 register. The same
            #       is used for all rows. This doesn't serialize the accumulation
            #       because register renaming can resolve RAR dependence.
            #   (3) accumulate m * n registers.
            # There are in total m*n + n + 1 registers needed.
            # Iterating n from 2, we get possible (m, n) combinations including
            # (14, 2), (9, 3), (6, 4), and (5, 5).

            # Static shapes enable a better algorithm for padding, which can choose micro
            # kernel shape based on input and output sizes.
            if has_padding:
                # Traverse the possible combinations (14, 2), (9, 3), (6, 4), and (5, 5).
                for n in range(2, 6):
                    var m = (num_avx512_registers - 1) // n - 1
                    # Short circuit if the row fit in one micro kernel and F is divisible.
                    # E.x. for WO=7 and F=512, 7x2 can be a better micro kernel than 7x3
                    # for multi-threading due to partition granularity (kernel width) in F.
                    if F % (n * simd_size) == 0 and WO <= m:
                        return (WO, n)
            # Use 6x4 by default as it achieves the best performance for most shapes.
            return (6, 4)

        comptime if CompilationTarget.has_avx2():
            if has_padding:
                # Register usage formula is the same as avx512.
                # There are in total 16 named simd registers, the viable micro kernels
                # are (6, 2) and (4, 3).

                # The heuristic searches the micro kernel shape leading to the
                # least remainder. The following values will be overwritten since
                # the residual is at most 2 * WO * F.
                var min_num_residual = 3 * WO * F
                var micro_kernel_height = -1
                var micro_kernel_width = -1
                for n in range(2, 4):
                    var m = (num_avx2_registers - 1) // n - 1
                    var num_residual = WO * (F % (n * simd_size)) + (WO % m) * F
                    if num_residual < min_num_residual:
                        micro_kernel_height = m
                        micro_kernel_width = n
                        min_num_residual = num_residual
                return (micro_kernel_height, micro_kernel_width)
            return (4, 3)

        comptime if CompilationTarget.is_neoverse_n1():
            return (8, 2)
        elif CompilationTarget.has_neon():  # neon other than neoverse-N1
            return (6, 4)

        return (6, 2)

    else:  # Default options for dynamic shapes.
        comptime if CompilationTarget.has_avx512f():
            return (6, 4)
        elif CompilationTarget.is_neoverse_n1():
            return (8, 2)
        elif CompilationTarget.has_neon():  # neon other than neoverse-N1
            return (6, 4)
        # default, including AVX2
        else:
            return (4, 3)


# ===-----------------------------------------------------------------------===#
# Partition Heuristics
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ConvPartition(TrivialRegisterPassable):
    """Work range for a partition."""

    # Batch and group dims are merged into one.
    var ng_offset: Int
    var ng_size: Int

    # Output channel range.
    var f_offset: Int
    var f_size: Int

    # Input dim.
    # For point-wise conv, ho and wo dims are merged and partitioned.
    # For others, only ho is partitioned.
    var ho_or_howo_offset: Int
    var ho_or_howo_size: Int

    # Input Channel dim.
    var c_offset: Int
    var c_size: Int

    @inline(.always)
    def empty(self) -> Bool:
        # fmt: off
        return self.ng_size <= 0 or \
               self.f_size <= 0 or \
               self.ho_or_howo_size <= 0 or \
               self.c_size <= 0
        # fmt: on


@inline(.always)
def get_conv_num_tasks(num_threads: Int, conv_shape: ConvShape) -> Int:
    """Returns the number of tasks to partition the convolution into.

    Scales the matmul-equivalent complexity by a minimum task size and clamps
    the result to the available thread count.

    Args:
        num_threads: Number of worker threads available.
        conv_shape: Convolution shape describing the workload.

    Returns:
        The number of tasks, bounded by `num_threads`.
    """
    # Currently use matmul's min task size but the optimal value
    # for direct conv may be different.
    comptime min_task_size = 64 * 1024
    # fmt: off
    var complexity = conv_shape.matmul_M() * conv_shape.matmul_N() \
                   * conv_shape.matmul_K()
    # fmt: on
    # Ensure at most one task per thread.
    return min(ceildiv(complexity, min_task_size), num_threads)


def get_conv_num_partitions[
    micro_kernel_w: Int, micro_kernel_f: Int
](num_threads: Int, conv_shape: ConvShape) -> Coord[Int, Int, Int, Int]:
    """Partition the workload in (batch, C, F, HOWO) dimensions.
    HOWO is the combination of HO and WO dimensions.
    The actual number of tasks are the product of return num_partitions.

    Parameters:
        micro_kernel_w: Micro-kernel width in the spatial dimension, used as
            the partition granularity for row tasks.
        micro_kernel_f: Micro-kernel size in the filter dimension, used as the
            partition granularity for column tasks.

    Args:
        num_threads: Number of worker threads available.
        conv_shape: Convolution shape describing the workload.
    """

    var max_num_tasks = get_conv_num_tasks(num_threads, conv_shape)

    # Heuristic parameters for partitioning
    # AVX512, partitioning channel can be beneficial for some shapes.
    comptime min_rows_per_task_avx512 = align_down(196, micro_kernel_w)
    comptime min_c_per_task_avx512 = 64
    # Otherwise, discourage partitioning channel.
    comptime min_rows_per_task = min_rows_per_task_avx512 if CompilationTarget.has_avx512f() else align_down(
        64, micro_kernel_w
    )
    comptime min_c_per_task = min_c_per_task_avx512 if CompilationTarget.has_avx512f() else 1024

    var matmul_M = conv_shape.matmul_M()
    var matmul_N = conv_shape.matmul_N()

    # Accessing A is more expensive in im2col than accessing B.
    # Time a factor to M to var the heuristic bias on partitioning M.
    # TODO: make this bias factor part of function parameter/argument and
    # unifies interface with matmul partition, e.x. bias=1 for matmul.
    comptime bias = 0.25
    var matmul_M_biased = Int(max(Float64(matmul_M) * bias, 1))

    # The ideal partition in theory is to balance the cost of memory access in
    # M and N dimensions using square sub-matrix (after applying the bias).
    var ideal_num_col_tasks = sqrt(
        ceildiv(matmul_N * max_num_tasks, matmul_M_biased)
    )
    var num_row_tasks = max_num_tasks // ideal_num_col_tasks
    var num_col_tasks = ideal_num_col_tasks

    # There must at least have enough elements to support a micro kernel.
    # Do not partition F when num_groups > 1.
    var max_num_col_tasks = min(
        ceildiv(matmul_N, micro_kernel_f), max_num_tasks
    )
    if ideal_num_col_tasks > max_num_col_tasks:
        num_col_tasks = max_num_col_tasks
        num_row_tasks = max_num_tasks // num_col_tasks
    # In this branch, not all threads get used for ideal_num_col_tasks
    # Check for alternative factorizations use the most threads.
    elif max_num_tasks % ideal_num_col_tasks != 0:
        # Set 20% deviation.
        var eps = ceildiv(2 * ideal_num_col_tasks, 10)
        max_num_col_tasks = min(max_num_col_tasks, ideal_num_col_tasks + eps)
        var num_col_tasks_tmp = max(ideal_num_col_tasks - eps, 1)
        var num_threads_used = (
            max_num_tasks // ideal_num_col_tasks
        ) * ideal_num_col_tasks
        while num_col_tasks_tmp <= max_num_col_tasks:
            var num_row_tasks_tmp = max_num_tasks // num_col_tasks_tmp
            if num_row_tasks_tmp * num_col_tasks_tmp >= num_threads_used:
                num_col_tasks = num_col_tasks_tmp
                num_row_tasks = num_row_tasks_tmp
                num_threads_used = num_row_tasks_tmp * num_col_tasks_tmp
            num_col_tasks_tmp += 1

    var max_num_row_tasks = max(matmul_M // min_rows_per_task, 1)
    num_row_tasks = min(max_num_row_tasks, num_row_tasks)

    # Do not partition channels when num_groups > 1.
    var max_num_channel_tasks = (
        max(conv_shape.c // min_c_per_task, 1) if conv_shape.num_groups == 1
        and conv_shape.rank == 2 else 1
    )
    var num_channel_tasks = min(
        max_num_channel_tasks,
        max_num_tasks // (num_row_tasks * num_col_tasks),
    )

    var num_batch_group_tasks = min(
        conv_shape.n * conv_shape.num_groups, num_row_tasks
    )

    num_row_tasks = num_row_tasks // num_batch_group_tasks

    return (
        num_batch_group_tasks,
        num_channel_tasks,
        num_col_tasks,
        num_row_tasks,
    )


@inline(.always)
def get_partition(
    task_id: Int,
    num_partitions: Coord[Int, Int, Int, Int],
    conv_shape: ConvShape,
    micro_kernel_height: Int,
    micro_kernel_f_size: Int,
) -> ConvPartition:
    """Computes the `ConvPartition` work range for a given task id.

    Args:
        task_id: Linear task identifier.
        num_partitions: Per-dimension partition counts as
            `(batch_group, channel, filter, spatial)`.
        conv_shape: Convolution shape describing the workload.
        micro_kernel_height: Micro-kernel height, used as the spatial work unit
            when output loops are merged.
        micro_kernel_f_size: Micro-kernel size in the filter dimension.

    Returns:
        The `ConvPartition` describing the offset and size of this task's work
        across batch/group, channel, filter, and spatial dimensions.
    """
    var quotient, task_id_f = divmod(task_id, num_partitions[2])
    var quotient2, task_id_c = divmod(quotient, num_partitions[1])
    var task_id_ng, task_id_howo = divmod(quotient2, num_partitions[3])

    var ng_range = partition_work(
        task_id_ng, num_partitions[0], conv_shape.n * conv_shape.num_groups, 1
    )

    var c_range = partition_work(task_id_c, num_partitions[1], conv_shape.c, 1)

    var f_range = partition_work(
        task_id_f,
        num_partitions[2],
        conv_shape.f // conv_shape.num_groups,
        micro_kernel_f_size,
    )

    # Merge output space loops when there is no padding and 2D.
    # Otherwise the partition granularity is a row.
    # TODO: generalize to 1D and 3D.
    var merge_loop = not conv_shape.padded() and conv_shape.rank == 2
    var work_unit = micro_kernel_height if merge_loop else 1
    var work_load = (
        conv_shape.output_image_flat_size() if merge_loop else conv_shape.ho()
    )
    var howo_range = partition_work(
        task_id_howo, num_partitions[3], work_load, work_unit
    )

    return ConvPartition(
        ng_offset=ng_range[0],
        ng_size=ng_range[1],
        f_offset=f_range[0],
        f_size=f_range[1],
        ho_or_howo_offset=howo_range[0],
        ho_or_howo_size=howo_range[1],
        c_offset=c_range[0],
        c_size=c_range[1],
    )


# ===-----------------------------------------------------------------------===#
# Convolution Algorithms Selection
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ConvAlgorithm(TrivialRegisterPassable):
    """Tags the convolution algorithm selected for a given operation.

    `Default` indicates an unknown layout, `Im2Col` selects the im2col-based
    algorithm, and `Direct` selects the direct convolution algorithm.
    """

    var value: Int
    comptime Default = ConvAlgorithm(0)  # statically unknown layout.
    comptime Im2Col = ConvAlgorithm(1)  # channels first layout.
    comptime Direct = ConvAlgorithm(
        2
    )  # TF filter layout for channels last input.

    @inline(.nodebug)
    def __eq__(self, rhs: ConvAlgorithm) -> Bool:
        return self.value == rhs.value

    @inline(.nodebug)
    def __ne__(self, rhs: ConvAlgorithm) -> Bool:
        return self.value != rhs.value


# ===----------------------------------------------------------------------=== #
# align_down_residual
# ===----------------------------------------------------------------------=== #


@inline(.always)
def align_down_residual(value: Int, alignment: Int) -> Int:
    """Returns the remainder after aligning down value to alignment.

    Args:
        value: The value to align.
        alignment: Value to align to.

    Returns:
        The remainder after aligning down value to the closest multiple of
        alignment. In other words, value - align_down(value, alignment).
    """
    return value - align_down(value, alignment)


# ===----------------------------------------------------------------------=== #
# Conv2dProblemShape - Convolution problem geometry
# ===----------------------------------------------------------------------=== #


struct Conv2dProblemShape(Copyable, Movable):
    """Defines 2D convolution problem geometry.

    Layouts:
    - Activation: NHWC (batch, height, width, channels)
    - Filter: KRSC (output_channels, filter_h, filter_s, input_channels)
    - Output: NHWC (batch, out_height, out_width, output_channels)

    For Fprop with stride=1, no dilation, this maps to GEMM as:
    - M = N * H_out * W_out
    - N = K (output channels)
    - K = C * R * S (input channels * filter area)
    """

    # Input activation shape (NHWC)
    var batch: Int
    var in_height: Int
    var in_width: Int
    var in_channels: Int

    # Filter shape (KRSC) - K=out_channels, R=height, S=width, C=in_channels
    var out_channels: Int
    var filter_h: Int
    var filter_w: Int

    # Padding (symmetric for simplicity)
    var pad_h: Int
    var pad_w: Int

    # Stride (currently only stride=1 supported)
    var stride_h: Int
    var stride_w: Int

    # Dilation (currently only dilation=1 supported)
    var dilation_h: Int
    var dilation_w: Int

    # Groups (currently only groups=1 supported)
    var groups: Int

    @inline(.always)
    def __init__(
        out self,
        batch: Int,
        in_height: Int,
        in_width: Int,
        in_channels: Int,
        out_channels: Int,
        filter_h: Int,
        filter_w: Int,
        pad_h: Int = 0,
        pad_w: Int = 0,
        stride_h: Int = 1,
        stride_w: Int = 1,
        dilation_h: Int = 1,
        dilation_w: Int = 1,
        groups: Int = 1,
    ):
        self.batch = batch
        self.in_height = in_height
        self.in_width = in_width
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_h = filter_h
        self.filter_w = filter_w
        self.pad_h = pad_h
        self.pad_w = pad_w
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.dilation_h = dilation_h
        self.dilation_w = dilation_w
        self.groups = groups

    # ========== Derived Dimensions ==========

    @inline(.always)
    def out_height(self) -> Int:
        """Compute output height."""
        var effective_filter_h = (self.filter_h - 1) * self.dilation_h + 1
        return (
            self.in_height + 2 * self.pad_h - effective_filter_h
        ) // self.stride_h + 1

    @inline(.always)
    def out_width(self) -> Int:
        """Compute output width."""
        var effective_filter_w = (self.filter_w - 1) * self.dilation_w + 1
        return (
            self.in_width + 2 * self.pad_w - effective_filter_w
        ) // self.stride_w + 1

    # ========== GEMM Dimension Mapping ==========

    @inline(.always)
    def gemm_m(self) -> Int:
        """GEMM M dimension = batch * output_height * output_width."""
        return self.batch * self.out_height() * self.out_width()

    @inline(.always)
    def gemm_n(self) -> Int:
        """GEMM N dimension = output_channels."""
        return self.out_channels

    @inline(.always)
    def gemm_k(self) -> Int:
        """GEMM K dimension = input_channels * filter_height * filter_width."""
        return self.in_channels * self.filter_h * self.filter_w

    # ========== Tile Count Helpers ==========

    @inline(.always)
    def num_m_tiles(self, tile_m: Int) -> Int:
        """Number of tiles in M dimension.

        Args:
            tile_m: Size of one tile along the M dimension, in elements.
                The M dimension equals `batch * out_height * out_width`.
        """
        return ceildiv(self.gemm_m(), tile_m)

    @inline(.always)
    def num_n_tiles(self, tile_n: Int) -> Int:
        """Number of tiles in N dimension.

        Args:
            tile_n: Size of one tile along the N dimension, in elements.
                The N dimension equals `out_channels`.
        """
        return ceildiv(self.gemm_n(), tile_n)

    @inline(.always)
    def num_k_tiles(self, tile_k: Int) -> Int:
        """Number of tiles in K dimension.

        Args:
            tile_k: Size of one tile along the K dimension, in elements.
                The K dimension equals `in_channels * filter_h * filter_w`.
        """
        return ceildiv(self.gemm_k(), tile_k)
