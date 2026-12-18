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
"""Packing primitives for TileTensor Crouton conversion.

The low-level helpers implement the byte permutations used by HMX Crouton
operands and provide portable SIMD fallbacks for host tests. The row-group
helpers below expose the same operations with names used by the TileTensor
conversion routines.
"""

from std.memory import bitcast
from std.sys import simd_width_of, size_of
from std.sys.info import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic
from qaic_max.target import HVX_VECTOR_SIZE

from .crouton_layout import CROUTON_DEPTH


@always_inline
def _has_hvx_128b() -> Bool:
    """Returns whether the target has 128-byte HVX vectors.

    The `.128B` permute intrinsics need only the vector length, so this
    holds on every HVX generation the plugin targets, not only hexagonv68.
    The feature is queried only for Hexagon targets, where the name exists.
    """
    comptime if CompilationTarget._is_triple_arch["hexagon"]():
        return CompilationTarget._has_feature["hvx-length128b"]()
    return False


@always_inline
def vdealvdd[
    dtype: DType, width: SIMDLength
](
    v1: SIMD[dtype, width],
    v0: SIMD[dtype, width],
    r: Int32,
) -> SIMD[
    dtype, SIMDLength(width * 2)
]:
    """Deinterleaves two HVX vectors into a vector pair."""
    comptime assert (
        size_of[dtype]() * width == HVX_VECTOR_SIZE
    ), "vdeal operands must be exactly one 128 byte HVX vector"

    var res = llvm_intrinsic[
        "llvm.hexagon.V6.vdealvdd.128B",
        SIMD[DType.int32, SIMDLength(simd_width_of[DType.int32]() * 2)],
        has_side_effect=False,
    ](
        bitcast[DType.int32, SIMDLength(simd_width_of[DType.int32]())](v1),
        bitcast[DType.int32, SIMDLength(simd_width_of[DType.int32]())](v0),
        r,
    )

    return bitcast[dtype, SIMDLength(width * 2)](res)


@always_inline
def vshuffvdd[
    dtype: DType, width: SIMDLength
](
    v1: SIMD[dtype, width],
    v0: SIMD[dtype, width],
    r: Int32,
) -> SIMD[
    dtype, SIMDLength(width * 2)
]:
    """Interleaves two HVX vectors into a vector pair."""
    comptime assert (
        size_of[dtype]() * width == HVX_VECTOR_SIZE
    ), "vshuff operands must be exactly one 128 byte HVX vector"

    var res = llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[DType.int32, SIMDLength(simd_width_of[DType.int32]() * 2)],
        has_side_effect=False,
    ](
        bitcast[DType.int32, SIMDLength(simd_width_of[DType.int32]())](v1),
        bitcast[DType.int32, SIMDLength(simd_width_of[DType.int32]())](v0),
        r,
    )

    return bitcast[dtype, SIMDLength(width * 2)](res)


@always_inline
def crouton_pack[
    dtype: DType,
    width: SIMDLength,
    //,
](
    odd_row: SIMD[dtype, width],
    even_row: SIMD[dtype, width],
) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Packs two rows into crouton subtiles (2-byte spatial-major)."""
    comptime assert size_of[dtype]() == 2, (
        "crouton_pack is the 2-byte spatial-major case; 1-byte types put four"
        " rows in a subtile via crouton_pack4"
    )

    comptime if (_has_hvx_128b() and width == simd_width_of[dtype]()):
        var shuffled = vshuffvdd(odd_row, even_row, -Int32(size_of[dtype]()))
        var lo_tile = shuffled.slice[width, offset=0]()
        var hi_tile = shuffled.slice[width, offset=width]()
        return lo_tile, hi_tile

    var zipped = even_row.interleave(odd_row)
    return zipped.slice[width, offset=0](), zipped.slice[width, offset=width]()


@always_inline
def crouton_unpack[
    dtype: DType,
    width: SIMDLength,
    //,
](
    hi_tile: SIMD[dtype, width],
    lo_tile: SIMD[dtype, width],
) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Unpacks crouton subtiles into two rows (2-byte spatial-major)."""
    comptime assert size_of[dtype]() == 2, (
        "crouton_unpack is the 2-byte spatial-major case; 1-byte types use"
        " crouton_unpack4"
    )

    comptime if (_has_hvx_128b() and width == simd_width_of[dtype]()):
        var dealt = vdealvdd(hi_tile, lo_tile, -Int32(size_of[dtype]()))
        var even_row = dealt.slice[width, offset=0]()
        var odd_row = dealt.slice[width, offset=width]()
        return even_row, odd_row

    var joined = lo_tile.join(hi_tile)
    var parts = joined.deinterleave()
    return parts[0].slice[width, offset=0](), parts[1].slice[width, offset=0]()


@always_inline
def crouton_pack4[
    dtype: DType,
    width: SIMDLength,
    //,
](
    row0: SIMD[dtype, width],
    row1: SIMD[dtype, width],
    row2: SIMD[dtype, width],
    row3: SIMD[dtype, width],
) -> Tuple[
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
]:
    """Packs four rows into crouton subtiles (1-byte spatial-major).

    Produces `out[4*i + k] == row_k[i]`, returned as one width-element piece
    per destination column tile. The HVX path is taken on 128-byte HVX targets
    at full-vector width; host tests exercise the portable fallback.
    """
    comptime assert size_of[dtype]() == 1, (
        "crouton_pack4 is the 1-byte spatial-major case; 2-byte types put two"
        " rows in a subtile via crouton_pack"
    )

    comptime if (_has_hvx_128b() and width == simd_width_of[dtype]()):
        comptime BYTE_PERMUTE_CONTROL = -Int32(1)
        comptime BYTE_PAIR_PERMUTE_CONTROL = -Int32(2)
        var a = vshuffvdd(row1, row0, BYTE_PERMUTE_CONTROL)
        var b = vshuffvdd(row3, row2, BYTE_PERMUTE_CONTROL)
        var a_lo = a.slice[width, offset=0]()
        var a_hi = a.slice[width, offset=width]()
        var b_lo = b.slice[width, offset=0]()
        var b_hi = b.slice[width, offset=width]()
        var c = vshuffvdd(b_lo, a_lo, BYTE_PAIR_PERMUTE_CONTROL)
        var d = vshuffvdd(b_hi, a_hi, BYTE_PAIR_PERMUTE_CONTROL)
        return (
            c.slice[width, offset=0](),
            c.slice[width, offset=width](),
            d.slice[width, offset=0](),
            d.slice[width, offset=width](),
        )

    comptime off1 = Int(width)
    comptime off2 = Int(width) * 2
    comptime off3 = Int(width) * 3
    var p = row0.interleave(row1)
    var q = row2.interleave(row3)
    var zipped = bitcast[dtype, SIMDLength(Int(width) * 4)](
        bitcast[DType.uint16, width](p).interleave(
            bitcast[DType.uint16, width](q)
        )
    )
    return (
        zipped.slice[width, offset=0](),
        zipped.slice[width, offset=off1](),
        zipped.slice[width, offset=off2](),
        zipped.slice[width, offset=off3](),
    )


@always_inline
def crouton_unpack4[
    dtype: DType,
    width: SIMDLength,
    //,
](
    grp0: SIMD[dtype, width],
    grp1: SIMD[dtype, width],
    grp2: SIMD[dtype, width],
    grp3: SIMD[dtype, width],
) -> Tuple[
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
]:
    """Unpacks four crouton subtile groups into four rows (1-byte
    spatial-major).

    Exact inverse of `crouton_pack4`.
    """
    comptime assert size_of[dtype]() == 1, (
        "crouton_unpack4 is the 1-byte spatial-major case; 2-byte types use"
        " crouton_unpack"
    )

    comptime if (_has_hvx_128b() and width == simd_width_of[dtype]()):
        comptime BYTE_PERMUTE_CONTROL = -Int32(1)
        comptime BYTE_PAIR_PERMUTE_CONTROL = -Int32(2)
        var ab_lo = vdealvdd(grp1, grp0, BYTE_PAIR_PERMUTE_CONTROL)
        var ab_hi = vdealvdd(grp3, grp2, BYTE_PAIR_PERMUTE_CONTROL)
        var a_lo = ab_lo.slice[width, offset=0]()
        var b_lo = ab_lo.slice[width, offset=width]()
        var a_hi = ab_hi.slice[width, offset=0]()
        var b_hi = ab_hi.slice[width, offset=width]()
        var r01 = vdealvdd(a_hi, a_lo, BYTE_PERMUTE_CONTROL)
        var r23 = vdealvdd(b_hi, b_lo, BYTE_PERMUTE_CONTROL)
        return (
            r01.slice[width, offset=0](),
            r01.slice[width, offset=width](),
            r23.slice[width, offset=0](),
            r23.slice[width, offset=width](),
        )

    var joined = grp0.join(grp1).join(grp2.join(grp3))
    var halves = bitcast[DType.uint16, SIMDLength(Int(width) * 2)](
        joined
    ).deinterleave()
    var r01 = bitcast[dtype, SIMDLength(Int(width) * 2)](
        halves[0]
    ).deinterleave()
    var r23 = bitcast[dtype, SIMDLength(Int(width) * 2)](
        halves[1]
    ).deinterleave()
    return (
        r01[0].slice[width, offset=0](),
        r01[1].slice[width, offset=0](),
        r23[0].slice[width, offset=0](),
        r23[1].slice[width, offset=0](),
    )


@always_inline
def _segment[
    dtype: DType, width: SIMDLength, //, index: Int
](row: SIMD[dtype, width]) -> SIMD[dtype, CROUTON_DEPTH]:
    """Returns one 32-channel segment of a row vector."""
    return row.slice[CROUTON_DEPTH, offset=index * CROUTON_DEPTH]()


@always_inline
def crouton_transpose_segments[
    dtype: DType,
    width: SIMDLength,
    //,
](row0: SIMD[dtype, width], row1: SIMD[dtype, width]) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Swaps the 32-channel segments of two rows (2-byte channel-major).

    Returns `(row0.segment0 | row1.segment0, row0.segment1 | row1.segment1)`,
    one vector per channel-major Crouton. The transform is its own inverse,
    so it serves both packing and unpacking.
    """
    comptime assert size_of[dtype]() == 2, (
        "crouton_transpose_segments is the 2-byte channel-major case; 1-byte"
        " types use crouton_transpose_segments4"
    )
    comptime assert width == 2 * CROUTON_DEPTH, "rows must hold two segments"

    comptime if _has_hvx_128b() and width == simd_width_of[dtype]():
        comptime SEGMENT_PERMUTE_CONTROL = -Int32(CROUTON_DEPTH * 2)
        var swapped = vshuffvdd(row1, row0, SEGMENT_PERMUTE_CONTROL)
        return (
            swapped.slice[width, offset=0](),
            swapped.slice[width, offset=width](),
        )

    return (
        rebind[SIMD[dtype, width]](_segment[0](row0).join(_segment[0](row1))),
        rebind[SIMD[dtype, width]](_segment[1](row0).join(_segment[1](row1))),
    )


@always_inline
def crouton_transpose_segments4[
    dtype: DType,
    width: SIMDLength,
    //,
](
    row0: SIMD[dtype, width],
    row1: SIMD[dtype, width],
    row2: SIMD[dtype, width],
    row3: SIMD[dtype, width],
) -> Tuple[
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
    SIMD[dtype, width],
]:
    """Transposes the 32-channel segments of four rows (1-byte channel-major).

    Output `k` holds segment `k` of `row0` through `row3`, one vector per
    channel-major Crouton. The transform is its own inverse, so it serves
    both packing and unpacking.
    """
    comptime assert size_of[dtype]() == 1, (
        "crouton_transpose_segments4 is the 1-byte channel-major case; 2-byte"
        " types use crouton_transpose_segments"
    )
    comptime assert width == 4 * CROUTON_DEPTH, "rows must hold four segments"

    comptime if _has_hvx_128b() and width == simd_width_of[dtype]():
        # Exchanging 32-byte then 64-byte blocks transposes the 4x4 grid of
        # segments in four permutes.
        comptime SEGMENT_PERMUTE_CONTROL = -Int32(CROUTON_DEPTH)
        comptime SEGMENT_PAIR_PERMUTE_CONTROL = -Int32(CROUTON_DEPTH * 2)
        var a = vshuffvdd(row1, row0, SEGMENT_PERMUTE_CONTROL)
        var b = vshuffvdd(row3, row2, SEGMENT_PERMUTE_CONTROL)
        var c = vshuffvdd(
            b.slice[width, offset=0](),
            a.slice[width, offset=0](),
            SEGMENT_PAIR_PERMUTE_CONTROL,
        )
        var d = vshuffvdd(
            b.slice[width, offset=width](),
            a.slice[width, offset=width](),
            SEGMENT_PAIR_PERMUTE_CONTROL,
        )
        return (
            c.slice[width, offset=0](),
            c.slice[width, offset=width](),
            d.slice[width, offset=0](),
            d.slice[width, offset=width](),
        )

    return (
        rebind[SIMD[dtype, width]](
            _segment[0](row0)
            .join(_segment[0](row1))
            .join(_segment[0](row2).join(_segment[0](row3)))
        ),
        rebind[SIMD[dtype, width]](
            _segment[1](row0)
            .join(_segment[1](row1))
            .join(_segment[1](row2).join(_segment[1](row3)))
        ),
        rebind[SIMD[dtype, width]](
            _segment[2](row0)
            .join(_segment[2](row1))
            .join(_segment[2](row2).join(_segment[2](row3)))
        ),
        rebind[SIMD[dtype, width]](
            _segment[3](row0)
            .join(_segment[3](row1))
            .join(_segment[3](row2).join(_segment[3](row3)))
        ),
    )
