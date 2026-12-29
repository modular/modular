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
"""Block-wide bitonic sort top-k for the MLA/MSA indexer.

Replaces `topk_gpu`, which is pathological when `k ≈ N` (e.g. the
`k = N = 2048` DeepSeek-V3 / MiniMax-M3 indexer config). For `N > 2048` a
streaming variant folds `TILE`-wide tiles into a running top-`TILE`
champion, selecting `K ≤ TILE` out of arbitrarily large `N`.
"""

from std.sys import align_of, is_nvidia_gpu, size_of
from std.sys.info import _accelerator_arch
from std.sys._assembly import inlined_assembly

from std.bit import count_leading_zeros, log2_floor

from std.atomic import Atomic, Ordering
from max.gpu.sync import BLOCK_SCOPE
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.memory import external_memory
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import PDL, PDLLevel, pdl_launch_config
import max.gpu.primitives.block as block
import max.gpu.primitives.warp as warp
from max.gpu.host import DeviceContext, default_accelerator
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer, bitcast, unsafe_stack_allocation
from std.math import align_up, ceildiv, sqrt
from std.time import global_perf_counter_ns
from std.utils.numerics import min_or_neg_inf
from std.utils.static_tuple import StaticTuple
from structured_kernels.trace_buf import NullTrace, TraceBuf

# ===----------------------------------------------------------------------=== #
# Per-row live-column bounds and output sinks
# ===----------------------------------------------------------------------=== #


trait TopkSink(TrivialRegisterPassable):
    """Where a top-k kernel writes each selected column.

    The kernels hand every output slot to `store`, `-1` padding included, so a
    sink can derive more than one output from a selection in the same pass.
    """

    def store(self, idx: Int, col: Int32):
        """Writes output slot `idx` of the flat `[rows, K]` output.

        Args:
            idx: Flat output slot, `row * K + rank`.
            col: Selected column, or `-1` for a padding slot.
        """
        ...


struct PlainSink(TopkSink):
    """Writes the selected columns to one int32 buffer."""

    var out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin]
    """Flat `[rows, K]` output buffer."""

    @inline(.always)
    def __init__(out self, out_idxs: MutPointer[Int32, _]):
        """Wraps an output buffer.

        Args:
            out_idxs: Flat `[rows, K]` output buffer.
        """
        self.out_idxs = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    @inline(.always)
    def store(self, idx: Int, col: Int32):
        """Writes `col` to `out_idxs[idx]`.

        Args:
            idx: Flat output slot.
            col: Selected column, or `-1`.
        """
        self.out_idxs.unsafe_offset(idx)[] = col


trait RowBound(DevicePassable, TrivialRegisterPassable):
    """Per-row live-column count and output sink for the bounded top-k kernels.

    Every thread of a row's block calls `row` once, at kernel entry, with the
    block's row index; the block is converged there, so an implementation may
    use warp-collective operations. Per-row state the sink needs (a batch
    lookup, say) is resolved there once rather than per store.
    """

    comptime Sink: TopkSink
    """Sink type the kernels write the row's selections through."""

    def row(
        self, row: Int, out_idxs: MutPointer[Int32, _]
    ) -> Tuple[Int, Self.Sink]:
        """Returns the live leading column count of `row` and its sink.

        Args:
            row: Row index within the launch (the block index).
            out_idxs: The launch's flat `[rows, K]` output buffer.

        Returns:
            The live column count, which the kernels clamp to `[0, N]`, and
            the sink for the row's output slots.
        """
        ...


@__transparent_wrapper
struct RowBoundsPtr(RowBound):
    """Row bounds read from a `[rows]` int32 device buffer."""

    comptime device_type: AnyType = Self
    """Device-side type alias; the struct is trivially device-passable."""

    comptime Sink = PlainSink
    """Selections go to the output buffer unchanged."""

    var bounds: ImmPointer[Int32, ImmUnsafeUntrackedOrigin]
    """Device pointer to one int32 bound per row."""

    @inline(.always)
    def __init__(out self, bounds: ImmPointer[Int32, _]):
        """Wraps a device buffer of per-row bounds.

        Args:
            bounds: Device pointer to one int32 bound per row.
        """
        self.bounds = bounds.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()

    @inline(.always)
    def row(
        self, row: Int, out_idxs: MutPointer[Int32, _]
    ) -> Tuple[Int, PlainSink]:
        """Returns `bounds[row]` and a plain sink.

        Args:
            row: Row index within the launch.
            out_idxs: The launch's flat `[rows, K]` output buffer.

        Returns:
            The stored bound and a sink over `out_idxs`.
        """
        return (Int(self.bounds.unsafe_offset(row)[]), PlainSink(out_idxs))

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)


# ===----------------------------------------------------------------------=== #
# Compile-time constants
# ===----------------------------------------------------------------------=== #

# Locked together: _PTOPK_BLOCK * _PTOPK_ITEMS == _PTOPK_TOTAL,
# _PTOPK_LOG2 == log2(_PTOPK_TOTAL), and
# PERSISTENT_TOPK_MAX_N == _PTOPK_TOTAL. Changing the top-k capacity
# means changing all of them.
comptime PERSISTENT_TOPK_MAX_N: Int = 2048


def persistent_topk_is_single_block(N: Int) -> Bool:
    """Returns whether a top-k over `N` score columns selects with one block
    per row.

    `persistent_topk_block_split` and `filtered_topk_block_split` take their
    other selects only past this, and a row's selection among tied scores is
    the select's own. A captured device graph freezes the select, so a caller
    that keys its captures keys on this.

    Args:
        N: Score columns per row, the row stride.

    Returns:
        True when the single-block select holds every column.
    """
    return N <= PERSISTENT_TOPK_MAX_N


comptime _PTOPK_BLOCK: Int = 512
comptime _PTOPK_ITEMS: Int = 4
comptime _PTOPK_TOTAL: Int = _PTOPK_BLOCK * _PTOPK_ITEMS
comptime _PTOPK_LOG2: Int = 11
comptime _TILE: Int = _PTOPK_TOTAL

# Each thread owns the `_PTOPK_ITEMS` (=4) contiguous canonical elements
# `e0..e3 = tid*4 + {0,1,2,3}`, so those byte offsets are a multiple of 16.
# `_V4_ALIGN` (= 16 B) is the alignment of a width-4 f32/i32 SIMD; the `alignment`
# argument on the width-4 loads/stores below is REQUIRED — the default (element
# alignment) makes LLVM legalize the vector op back into 4 scalar accesses.
comptime _V4_ALIGN: Int = align_of[SIMD[.float32, _PTOPK_ITEMS]]()


@inline(.always)
def _elems_per_16b[dtype: DType]() -> Int:
    """Elements spanning 16 B -- the element multiple an offset must meet to
    carry a 16 B-aligned vector load. 4 at f32, 8 at bf16.

    The score reads test an ELEMENT offset, so the multiple they need is a
    function of the read width, not a constant. At f32 this is `_PTOPK_ITEMS`.
    """
    return 16 // size_of[dtype]()


@inline(.always)
def _widen_scores[
    in_dtype: DType, width: Int
](v: SIMD[in_dtype, width]) -> SIMD[.float32, width]:
    """Scores as f32, whatever width they were read at.

    A bf16 is the top 16 bits of the f32 holding the same value -- same 8-bit
    exponent field, same bias -- so widening is a shift, and it is exact for
    every pattern including subnormals. That exactness is what keeps the read
    width out of everything below: `_phi`, the packed key, the digit widths, the
    comparators and the champion buffers are all f32 and none of them knows this
    parameter exists.

    Spelled as a shift rather than a `cast`: `cast` would emit a
    `cvt.f32.bf16`, which raises an FTZ question the shift makes moot.
    """
    comptime assert in_dtype in (DType.float32, DType.bfloat16), (
        "scores are read as f32 or bf16; f16 would need a different widening --"
        " its exponent field is 5 bits against f32's 8, so the shift is wrong"
        " and silently produces garbage rather than failing"
    )
    comptime if in_dtype == .bfloat16:
        return bitcast[.float32, width](
            bitcast[.uint16, width](v).cast[.uint32]() << 16
        )
    return v.cast[.float32]()


@inline(.always)
def _widen_score[in_dtype: DType](v: Scalar[in_dtype]) -> Float32:
    """`_widen_scores` for a single score, which the refine loops read one at a
    time. Spelled separately because `Scalar` does not unify against the vector
    form's width parameter."""
    return _widen_scores[in_dtype, 1](SIMD[in_dtype, 1](v))[0]


@inline(.always)
def _load4_scores[
    in_dtype: DType, //
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    base: Int,
    index_base: Int,
    local0: Int,
    count: Int,
) -> Tuple[SIMD[.float32, _PTOPK_ITEMS], SIMD[.int32, _PTOPK_ITEMS]]:
    """Load the 4 contiguous scores a thread owns, plus their column indices.

    Reads `in_scores[base + index_base + local0 + j]` for `j` in `0..3`, storing
    the row-global column `index_base + local0 + j` as the index so a merged
    partial still carries row-global indices. Positions past `count` pad with
    (-inf, -1).

    Emits a single vector load on the fast path — taken when the 4 elements are
    fully in-bounds and the address carries the width's alignment. `base`,
    `index_base` and the tile offset folded into `local0` are uniform across a
    block and `tid*4` is a multiple of 4, so the alignment test is uniform: it
    only varies with `base` (the row/slice origin). Odd `N` (e.g. decode-long
    `N = 32769`) makes odd rows' bases unaligned and the boundary tile partially
    out of bounds; both fall to the scalar path, which an aligned load would
    fault on.

    The padding is deliberately f32 whatever the read width: it is what the
    comparator network below sees, and that network is f32.
    """
    comptime v4_align = align_of[SIMD[in_dtype, _PTOPK_ITEMS]]()
    var col0 = index_base + local0
    var off = base + col0
    if local0 + _PTOPK_ITEMS <= count and (off & (_PTOPK_ITEMS - 1)) == 0:
        var v = _widen_scores[in_dtype, _PTOPK_ITEMS](
            in_scores.unsafe_load[width=_PTOPK_ITEMS, alignment=v4_align](off)
        )
        var idx = SIMD[.int32, _PTOPK_ITEMS](Int32(col0)) + SIMD[
            DType.int32, _PTOPK_ITEMS
        ](0, 1, 2, 3)
        return (v, idx)

    var vv = SIMD[.float32, _PTOPK_ITEMS](min_or_neg_inf[.float32]())
    var ii = SIMD[.int32, _PTOPK_ITEMS](Int32(-1))
    comptime for j in range(_PTOPK_ITEMS):
        if local0 + j < count:
            vv[j] = _widen_score[in_dtype](in_scores.unsafe_offset(off + j)[])
            ii[j] = Int32(col0 + j)
    return (vv, ii)


@inline(.always)
def _halfclean4[
    cv_origin: MutOrigin,
    sv_origin: MutOrigin,
](
    champ_v: MutPointer[Float32, cv_origin, address_space=.shared],
    champ_i: MutPointer[Int32, cv_origin, address_space=.shared],
    scratch_v: MutPointer[Float32, sv_origin, address_space=.shared],
    scratch_i: MutPointer[Int32, sv_origin, address_space=.shared],
    tid: Int,
) -> Tuple[SIMD[.float32, _PTOPK_ITEMS], SIMD[.int32, _PTOPK_ITEMS]]:
    """Batcher half-cleaner: element-wise max of the champion and reversed tile.

    Reads the 4 canonical champion slots `champ[e0..e3]` and the mirrored
    partner run `scratch[_TILE-1-e0 .. _TILE-1-e3]`. That partner run is the
    contiguous descending block `scratch[_TILE-4-e0 .. _TILE-1-e0]`, so it loads
    as one 16B vector and reverses in registers (lane `p` = `scratch[_TILE-1-e_p]`).
    Bases are 16B-aligned (`_V4_ALIGN`-aligned allocations, `tid*4` a multiple of
    4), so both champion and scratch reads are single `LDS.128`s.
    """
    var e0 = tid * _PTOPK_ITEMS
    var cv = champ_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0)
    var ci = champ_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0)
    var rbase = _TILE - _PTOPK_ITEMS - e0
    var bv = scratch_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        rbase
    ).reversed()
    var bi = scratch_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        rbase
    ).reversed()
    var take = bv.gt(cv)  # element-wise mask; `>` is scalar-only on SIMD
    return (take.select(bv, cv), take.select(bi, ci))


@inline(.always)
def _ranks_below[
    tiebreak: Bool
](v0: Float32, i0: Int32, v1: Float32, i1: Int32,) -> Bool:
    """Whether `(v0, i0)` belongs after `(v1, i1)` in the sorted output.

    With `tiebreak` the order is the radix select's packed key,
    `(descending _phi(value), ascending index)`, a total order on a row
    (indices are distinct), so the network's output is a function of its input
    alone and matches the ranked select slot for slot. `_phi` tells `-0.0`
    from `0.0` where `==` does not, and the index compares unsigned so the
    `-1` of a padded column sorts after every live column it ties.
    Without it, equal values come out in an order that depends on the
    compare-exchange schedule.
    """
    comptime if tiebreak:
        var p0 = _phi(v0)
        var p1 = _phi(v1)
        return p0 < p1 or (p0 == p1 and UInt32(i0) > UInt32(i1))
    else:
        return v0 < v1


@inline(.always)
def _select_lane_after_xor[
    tiebreak: Bool = False
](
    v: Float32,
    i: Int32,
    pv: Float32,
    pi: Int32,
    want_d: Bool,
    is_lo: Bool,
) -> Tuple[Float32, Int32]:
    var do_swap: Bool
    if is_lo:
        do_swap = _ranks_below[tiebreak](v, i, pv, pi) == want_d
    else:
        do_swap = _ranks_below[tiebreak](pv, pi, v, i) == want_d
    if do_swap:
        return (pv, pi)
    return (v, i)


@inline(.always)
def _swap_pair_if[
    tiebreak: Bool = False
](
    v0: Float32,
    i0: Int32,
    v1: Float32,
    i1: Int32,
    want_d: Bool,
) -> Tuple[
    Float32,
    Int32,
    Float32,
    Int32,
]:
    if _ranks_below[tiebreak](v0, i0, v1, i1) == want_d:
        return (v1, i1, v0, i0)
    return (v0, i0, v1, i1)


# ===----------------------------------------------------------------------=== #
# Bitonic sort core (register + warp-shuffle + swizzled-SMEM)
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _bitonic_sort_desc[
    sv_origin: MutOrigin,
    si_origin: MutOrigin,
    tiebreak: Bool = False,
](
    mut v0: Float32,
    mut v1: Float32,
    mut v2: Float32,
    mut v3: Float32,
    mut i0: Int32,
    mut i1: Int32,
    mut i2: Int32,
    mut i3: Int32,
    smem_v: MutPointer[Float32, sv_origin, address_space=.shared],
    smem_i: MutPointer[Int32, si_origin, address_space=.shared],
    tid: Int,
):
    """Full descending bitonic sort of `_PTOPK_TOTAL` elements in place.

    Thread `t` owns canonical elements `e0=4t..e3=4t+3` in registers on
    entry and holds them sorted-descending on exit (position 0 = largest).
    `smem_v`/`smem_i` must be `_PTOPK_TOTAL`-wide; they are scratch
    (contents undefined on return).

    `tiebreak` breaks equal values by ascending index (see `_ranks_below`).
    """
    var e0 = tid * 4
    var e1 = tid * 4 + 1
    var e2 = tid * 4 + 2
    var e3 = tid * 4 + 3

    comptime for s in range(1, 8):  # stages 1..7
        comptime for h in reversed(range(1, s + 1)):  # h = s..1
            comptime stride = 1 << (h - 1)
            var want_d = ((e0 >> s) & 1) == 0

            comptime match stride:
                case 1:
                    var want_d0 = ((e0 >> s) & 1) == 0
                    var want_d2 = ((e2 >> s) & 1) == 0
                    v0, i0, v1, i1 = _swap_pair_if[tiebreak](
                        v0, i0, v1, i1, want_d0
                    )
                    v2, i2, v3, i3 = _swap_pair_if[tiebreak](
                        v2, i2, v3, i3, want_d2
                    )

                case 2:
                    v0, i0, v2, i2 = _swap_pair_if[tiebreak](
                        v0, i0, v2, i2, want_d
                    )
                    v1, i1, v3, i3 = _swap_pair_if[tiebreak](
                        v1, i1, v3, i3, want_d
                    )

                case _:
                    comptime ts = stride >> 2
                    var pv0 = warp.shuffle_xor(v0, UInt32(ts))
                    var pi0 = warp.shuffle_xor(i0, UInt32(ts))
                    var pv1 = warp.shuffle_xor(v1, UInt32(ts))
                    var pi1 = warp.shuffle_xor(i1, UInt32(ts))
                    var pv2 = warp.shuffle_xor(v2, UInt32(ts))
                    var pi2 = warp.shuffle_xor(i2, UInt32(ts))
                    var pv3 = warp.shuffle_xor(v3, UInt32(ts))
                    var pi3 = warp.shuffle_xor(i3, UInt32(ts))
                    var is_lo = (tid & ts) == 0
                    v0, i0 = _select_lane_after_xor[tiebreak](
                        v0, i0, pv0, pi0, want_d, is_lo
                    )
                    v1, i1 = _select_lane_after_xor[tiebreak](
                        v1, i1, pv1, pi1, want_d, is_lo
                    )
                    v2, i2 = _select_lane_after_xor[tiebreak](
                        v2, i2, pv2, pi2, want_d, is_lo
                    )
                    v3, i3 = _select_lane_after_xor[tiebreak](
                        v3, i3, pv3, pi3, want_d, is_lo
                    )

    # XOR bank-swizzle (bijection) to keep the SMEM stages bank-conflict-free.
    var sw0 = (e0 & ~31) | ((e0 ^ (e0 >> 5)) & 31)
    var sw1 = (e1 & ~31) | ((e1 ^ (e1 >> 5)) & 31)
    var sw2 = (e2 & ~31) | ((e2 ^ (e2 >> 5)) & 31)
    var sw3 = (e3 & ~31) | ((e3 ^ (e3 >> 5)) & 31)

    comptime for s in range(8, _PTOPK_LOG2 + 1):  # stages 8..11
        smem_v.unsafe_offset(sw0)[] = v0
        smem_i.unsafe_offset(sw0)[] = i0
        smem_v.unsafe_offset(sw1)[] = v1
        smem_i.unsafe_offset(sw1)[] = i1
        smem_v.unsafe_offset(sw2)[] = v2
        smem_i.unsafe_offset(sw2)[] = i2
        smem_v.unsafe_offset(sw3)[] = v3
        smem_i.unsafe_offset(sw3)[] = i3
        barrier()

        comptime for h in reversed(range(8, s + 1)):  # h = s..8
            comptime stride = 1 << (h - 1)  # S = 128, 256, 512, 1024
            var want_d = ((e0 >> s) & 1) == 0
            comptime for item in range(4):
                var ei = e0 + item
                var ej = ei ^ stride
                if (ei & stride) == 0:
                    var si = (ei & ~31) | ((ei ^ (ei >> 5)) & 31)
                    var sj = (ej & ~31) | ((ej ^ (ej >> 5)) & 31)
                    var vi = smem_v.unsafe_offset(si)[]
                    var vj = smem_v.unsafe_offset(sj)[]
                    var ii = smem_i.unsafe_offset(si)[]
                    var ij = smem_i.unsafe_offset(sj)[]
                    if _ranks_below[tiebreak](vi, ii, vj, ij) == want_d:
                        smem_v.unsafe_offset(si)[] = vj
                        smem_v.unsafe_offset(sj)[] = vi
                        smem_i.unsafe_offset(si)[] = ij
                        smem_i.unsafe_offset(sj)[] = ii
            barrier()

        v0 = smem_v.unsafe_offset(sw0)[]
        i0 = smem_i.unsafe_offset(sw0)[]
        v1 = smem_v.unsafe_offset(sw1)[]
        i1 = smem_i.unsafe_offset(sw1)[]
        v2 = smem_v.unsafe_offset(sw2)[]
        i2 = smem_i.unsafe_offset(sw2)[]
        v3 = smem_v.unsafe_offset(sw3)[]
        i3 = smem_i.unsafe_offset(sw3)[]

        comptime for h in reversed(range(3, 8)):  # h = 7..3
            comptime stride = 1 << (h - 1)
            comptime ts = stride >> 2  # thread-stride ∈ [1..16]
            var want_d = ((e0 >> s) & 1) == 0
            var pv0 = warp.shuffle_xor(v0, UInt32(ts))
            var pi0 = warp.shuffle_xor(i0, UInt32(ts))
            var pv1 = warp.shuffle_xor(v1, UInt32(ts))
            var pi1 = warp.shuffle_xor(i1, UInt32(ts))
            var pv2 = warp.shuffle_xor(v2, UInt32(ts))
            var pi2 = warp.shuffle_xor(i2, UInt32(ts))
            var pv3 = warp.shuffle_xor(v3, UInt32(ts))
            var pi3 = warp.shuffle_xor(i3, UInt32(ts))
            var is_lo = (tid & ts) == 0
            v0, i0 = _select_lane_after_xor[tiebreak](
                v0, i0, pv0, pi0, want_d, is_lo
            )
            v1, i1 = _select_lane_after_xor[tiebreak](
                v1, i1, pv1, pi1, want_d, is_lo
            )
            v2, i2 = _select_lane_after_xor[tiebreak](
                v2, i2, pv2, pi2, want_d, is_lo
            )
            v3, i3 = _select_lane_after_xor[tiebreak](
                v3, i3, pv3, pi3, want_d, is_lo
            )

        var want_d2 = ((e0 >> s) & 1) == 0
        v0, i0, v2, i2 = _swap_pair_if[tiebreak](v0, i0, v2, i2, want_d2)
        v1, i1, v3, i3 = _swap_pair_if[tiebreak](v1, i1, v3, i3, want_d2)

        var want_d1 = ((e0 >> s) & 1) == 0
        v0, i0, v1, i1 = _swap_pair_if[tiebreak](v0, i0, v1, i1, want_d1)
        v2, i2, v3, i3 = _swap_pair_if[tiebreak](v2, i2, v3, i3, want_d1)


# ===----------------------------------------------------------------------=== #
# The packed 64-bit ordering key
# ===----------------------------------------------------------------------=== #
#
# The radix select's ordering contract is the pair `(phi(score), ~column)`
# compared lexicographically. Packing it into one unsigned 64-bit word makes the
# whole order a single `<`, which is what both the select's threshold test and
# the final rank cost.


@inline(.always)
def _pack_key[
    phi_dtype: DType, //
](phi: Scalar[phi_dtype], rcol: UInt32) -> UInt64:
    """The select's key as one word: `phi` above, `~column` below.

    `phi` is a monotone image of the score (see `_phi`) and `~column` descends
    with the column, so a single descending sort on this word is descending
    score, ascending column -- the output contract. Neither field can carry into
    the other, so the packing is order-preserving rather than approximate.

    `phi` is LEFT-justified, not placed at bit 32, and that is what keeps a
    narrow payload from touching the rank: `_HSEL_COARSE_SHIFT` is `64 -
    _HSEL_BITS`, so `_hsel_coarse_bin` reads `phi`'s top 12 bits at either
    width, which is exactly round 0's digit under either schedule. A narrow
    `phi` leaves bits `[63 - phi_bits : 32]` permanently zero, and
    `_hsel_vary_positions` gathers only SET bits, so it skips them for free.
    """
    return (UInt64(phi) << UInt64(64 - _phi_bits[phi_dtype]())) | UInt64(rcol)


@inline(.always)
def _key_column(key: UInt64) -> Int32:
    """The column a packed key came from."""
    return Int32(~UInt32(key & UInt64(0xFFFFFFFF)))


@inline(.always)
def _bitonic_merge_desc[
    sv_origin: MutOrigin,
    si_origin: MutOrigin,
](
    mut v0: Float32,
    mut v1: Float32,
    mut v2: Float32,
    mut v3: Float32,
    mut i0: Int32,
    mut i1: Int32,
    mut i2: Int32,
    mut i3: Int32,
    smem_v: MutPointer[Float32, sv_origin, address_space=.shared],
    smem_i: MutPointer[Int32, si_origin, address_space=.shared],
    tid: Int,
):
    """Descending bitonic *merge* of a `_PTOPK_TOTAL`-element bitonic sequence.

    Precondition: the block-wide sequence held in registers (thread `t` owns
    canonical elements `e0=4t..e3=4t+3`) is already bitonic. On exit it is
    sorted descending in place. This is the final merge pass of
    `_bitonic_sort_desc` (stage `s = _PTOPK_LOG2`, where the direction is
    uniformly descending) factored out: a caller that has produced a bitonic
    sequence — e.g. a half-cleaner of two sorted runs — finishes in this one
    pass (strides 1024..1, ~5 block barriers) instead of a full sort
    (~14 barriers). `smem_v`/`smem_i` must be `_PTOPK_TOTAL`-wide scratch
    (contents undefined on return).
    """
    var e0 = tid * 4
    var e1 = tid * 4 + 1
    var e2 = tid * 4 + 2
    var e3 = tid * 4 + 3

    var sw0 = (e0 & ~31) | ((e0 ^ (e0 >> 5)) & 31)
    var sw1 = (e1 & ~31) | ((e1 ^ (e1 >> 5)) & 31)
    var sw2 = (e2 & ~31) | ((e2 ^ (e2 >> 5)) & 31)
    var sw3 = (e3 & ~31) | ((e3 ^ (e3 >> 5)) & 31)

    smem_v.unsafe_offset(sw0)[] = v0
    smem_i.unsafe_offset(sw0)[] = i0
    smem_v.unsafe_offset(sw1)[] = v1
    smem_i.unsafe_offset(sw1)[] = i1
    smem_v.unsafe_offset(sw2)[] = v2
    smem_i.unsafe_offset(sw2)[] = i2
    smem_v.unsafe_offset(sw3)[] = v3
    smem_i.unsafe_offset(sw3)[] = i3
    barrier()

    # Cross-warp substages (stride >= 128) go through swizzled SMEM; direction
    # is uniformly descending so the largest value moves to the lower index.
    comptime for h in reversed(range(8, _PTOPK_LOG2 + 1)):  # strides 1024..128
        comptime stride = 1 << (h - 1)
        comptime for item in range(4):
            var ei = e0 + item
            var ej = ei ^ stride
            if (ei & stride) == 0:
                var si = (ei & ~31) | ((ei ^ (ei >> 5)) & 31)
                var sj = (ej & ~31) | ((ej ^ (ej >> 5)) & 31)
                var vi = smem_v.unsafe_offset(si)[]
                var vj = smem_v.unsafe_offset(sj)[]
                if vi < vj:
                    smem_v.unsafe_offset(si)[] = vj
                    smem_v.unsafe_offset(sj)[] = vi
                    smem_i.unsafe_offset(si)[], smem_i.unsafe_offset(sj)[] = (
                        smem_i.unsafe_offset(sj)[],
                        smem_i.unsafe_offset(si)[],
                    )
        barrier()

    v0 = smem_v.unsafe_offset(sw0)[]
    i0 = smem_i.unsafe_offset(sw0)[]
    v1 = smem_v.unsafe_offset(sw1)[]
    i1 = smem_i.unsafe_offset(sw1)[]
    v2 = smem_v.unsafe_offset(sw2)[]
    i2 = smem_i.unsafe_offset(sw2)[]
    v3 = smem_v.unsafe_offset(sw3)[]
    i3 = smem_i.unsafe_offset(sw3)[]

    # Sub-warp substages (stride 64..4) via register shuffles, no barrier.
    comptime for h in reversed(range(3, 8)):
        comptime ts = (1 << (h - 1)) >> 2
        var pv0 = warp.shuffle_xor(v0, UInt32(ts))
        var pi0 = warp.shuffle_xor(i0, UInt32(ts))
        var pv1 = warp.shuffle_xor(v1, UInt32(ts))
        var pi1 = warp.shuffle_xor(i1, UInt32(ts))
        var pv2 = warp.shuffle_xor(v2, UInt32(ts))
        var pi2 = warp.shuffle_xor(i2, UInt32(ts))
        var pv3 = warp.shuffle_xor(v3, UInt32(ts))
        var pi3 = warp.shuffle_xor(i3, UInt32(ts))
        var is_lo = (tid & ts) == 0
        v0, i0 = _select_lane_after_xor(v0, i0, pv0, pi0, True, is_lo)
        v1, i1 = _select_lane_after_xor(v1, i1, pv1, pi1, True, is_lo)
        v2, i2 = _select_lane_after_xor(v2, i2, pv2, pi2, True, is_lo)
        v3, i3 = _select_lane_after_xor(v3, i3, pv3, pi3, True, is_lo)

    # Register substages (stride 2 then 1).
    if v0 < v2:
        v0, v2 = v2, v0
        i0, i2 = i2, i0
    if v1 < v3:
        v1, v3 = v3, v1
        i1, i3 = i3, i1
    if v0 < v1:
        v0, v1 = v1, v0
        i0, i1 = i1, i0
    if v2 < v3:
        v2, v3 = v3, v2
        i2, i3 = i3, i2


@inline(.always)
def _sort_columns_asc[
    sv_origin: MutOrigin,
    si_origin: MutOrigin,
](
    mut i0: Int32,
    mut i1: Int32,
    mut i2: Int32,
    mut i3: Int32,
    smem_v: MutPointer[Float32, sv_origin, address_space=.shared],
    smem_i: MutPointer[Int32, si_origin, address_space=.shared],
    tid: Int,
):
    """Sorts `_PTOPK_TOTAL` columns ascending, with the `-1` padding last.

    Thread `t` owns canonical elements `4t..4t+3` in registers on entry and
    holds them sorted on exit, like `_bitonic_sort_desc`, which this runs on
    one constant score: its tie-break then orders by index, compared unsigned,
    so a live column sorts before the `-1` of a padding slot.
    """
    var v0 = Float32(0)
    var v1 = Float32(0)
    var v2 = Float32(0)
    var v3 = Float32(0)
    _bitonic_sort_desc[tiebreak=True](
        v0, v1, v2, v3, i0, i1, i2, i3, smem_v, smem_i, tid
    )


# ===----------------------------------------------------------------------=== #
# GPU kernels
# ===----------------------------------------------------------------------=== #


@__name(t"persistent_topk_2048_{in_dtype}")
def _persistent_topk_2048_kernel[
    in_dtype: DType, tiebreak: Bool = False, by_column: Bool = False
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
):
    """Block-wide bitonic top-k for `N <= _PTOPK_TOTAL` (one block per row)."""
    with PDL():
        _persistent_topk_2048_impl[tiebreak=tiebreak, by_column=by_column](
            in_scores, PlainSink(out_idxs), N, K, Int(N)
        )


@__name(t"persistent_topk_2048_bounded_{in_dtype}")
def _persistent_topk_2048_bounded_kernel[
    in_dtype: DType,
    RB: RowBound,
    tiebreak: Bool = False,
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    row_bounds: RB,
):
    """`_persistent_topk_2048_kernel` with a per-row live-column bound.

    Row `r` reads only `in_scores[r * N .. r * N + row_bounds(r))`; columns
    past the bound load as `(-inf, -1)`, so they are never selected and pad
    the output with `-1`. Scan cost tracks each row's real length rather than
    the row stride `N`.
    """
    with PDL():
        var bound, sink = row_bounds.row(block_idx.x, out_idxs)
        _persistent_topk_2048_impl[tiebreak=tiebreak, by_column=by_column](
            in_scores, sink, N, K, min(Int(N), max(0, bound))
        )


@inline(.always)
def _persistent_topk_2048_impl[
    in_dtype: DType,
    S: TopkSink,
    //,
    tiebreak: Bool = False,
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    sink: S,
    N: Int32,
    K: Int32,
    count: Int,
):
    """The single-block select. With `by_column` the `K` selected columns are
    written in ascending column order instead of the ranked order, `-1` after
    the last live one."""
    var tid = thread_idx.x
    var token = block_idx.x

    @__address_space(.shared)
    var smem_v_storage = Array[Float32, _PTOPK_TOTAL](uninitialized=True)
    var smem_v = smem_v_storage.unsafe_ptr()
    @__address_space(.shared)
    var smem_i_storage = Array[Int32, _PTOPK_TOTAL](uninitialized=True)
    var smem_i = smem_i_storage.unsafe_ptr()

    var _N = Int(N)
    var _K = Int(K)
    var row = token * _N
    var e0 = tid * 4
    var e1 = tid * 4 + 1
    var e2 = tid * 4 + 2
    var e3 = tid * 4 + 3

    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var i0: Int32
    var i1: Int32
    var i2: Int32
    var i3: Int32

    var lv, li = _load4_scores(in_scores, row, 0, e0, count)
    v0 = lv[0]
    v1 = lv[1]
    v2 = lv[2]
    v3 = lv[3]
    i0 = li[0]
    i1 = li[1]
    i2 = li[2]
    i3 = li[3]

    _bitonic_sort_desc[tiebreak=tiebreak](
        v0, v1, v2, v3, i0, i1, i2, i3, smem_v, smem_i, tid
    )

    comptime if by_column:
        # The sort left the winners in slots `0..K`. Each takes the slot of
        # its rank among the winners' columns, which a flag per column and a
        # prefix sum give without a second sort; the slots past the last
        # winner are `-1`.
        barrier()
        smem_i.unsafe_offset(e0)[] = 0
        smem_i.unsafe_offset(e1)[] = 0
        smem_i.unsafe_offset(e2)[] = 0
        smem_i.unsafe_offset(e3)[] = 0
        barrier()
        if e0 < _K and i0 >= 0:
            smem_i.unsafe_offset(Int(i0))[] = 1
        if e1 < _K and i1 >= 0:
            smem_i.unsafe_offset(Int(i1))[] = 1
        if e2 < _K and i2 >= 0:
            smem_i.unsafe_offset(Int(i2))[] = 1
        if e3 < _K and i3 >= 0:
            smem_i.unsafe_offset(Int(i3))[] = 1
        barrier()
        var f0 = smem_i.unsafe_offset(e0)[] != 0
        var f1 = smem_i.unsafe_offset(e1)[] != 0
        var f2 = smem_i.unsafe_offset(e2)[] != 0
        var f3 = smem_i.unsafe_offset(e3)[] != 0
        var local = UInt32(Int(f0) + Int(f1) + Int(f2) + Int(f3))
        var inclusive = block.prefix_sum[block_size=_PTOPK_BLOCK](local)
        # Every thread has read its flags before it leaves the scan's
        # barriers, so the last one may reuse a flag cell for the total.
        if tid == _PTOPK_BLOCK - 1:
            smem_i[] = Int32(inclusive)
        barrier()
        var total = Int(smem_i[])
        var base = token * _K
        var slot = Int(inclusive - local)
        if f0:
            sink.store(base + slot, Int32(e0))
            slot += 1
        if f1:
            sink.store(base + slot, Int32(e1))
            slot += 1
        if f2:
            sink.store(base + slot, Int32(e2))
            slot += 1
        if f3:
            sink.store(base + slot, Int32(e3))
        if e0 >= total and e0 < _K:
            sink.store(base + e0, Int32(-1))
        if e1 >= total and e1 < _K:
            sink.store(base + e1, Int32(-1))
        if e2 >= total and e2 < _K:
            sink.store(base + e2, Int32(-1))
        if e3 >= total and e3 < _K:
            sink.store(base + e3, Int32(-1))
        return

    var base = token * _K
    if e0 < _K:
        sink.store(base + e0, i0)
    if e1 < _K:
        sink.store(base + e1, i1)
    if e2 < _K:
        sink.store(base + e2, i2)
    if e3 < _K:
        sink.store(base + e3, i3)


@__name(t"streaming_topk_{in_dtype}")
def _streaming_topk_kernel[
    in_dtype: DType
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
):
    """Streaming top-K for `N > _PTOPK_TOTAL`, `K <= _TILE` (one block per row).

    Folds each `_TILE`-wide tile of the row into a running sorted
    top-`_TILE` champion in SMEM (Batcher half-cleaner merge), then
    writes the top-`K` indices.
    """
    var tid = thread_idx.x
    var token = block_idx.x

    # 16B-aligned so the canonical `e0..e3` accesses below are single 128-bit
    # LDS/STS (the swizzled sort/merge accesses stay scalar).
    var champ_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var champ_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()

    var _N = Int(N)
    var _K = Int(K)
    var row = token * _N
    var e0 = tid * 4
    var e1 = tid * 4 + 1
    var e2 = tid * 4 + 2
    var e3 = tid * 4 + 3

    var neg_inf = min_or_neg_inf[.float32]()
    champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        e0, SIMD[.float32, _PTOPK_ITEMS](neg_inf)
    )
    champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        e0, SIMD[.int32, _PTOPK_ITEMS](Int32(-1))
    )
    barrier()

    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var i0: Int32
    var i1: Int32
    var i2: Int32
    var i3: Int32

    var num_tiles = ceildiv(_N, _TILE)

    with PDL():
        for t in range(num_tiles):
            var g = t * _TILE
            var lv, li = _load4_scores(in_scores, row, 0, g + e0, _N)
            v0 = lv[0]
            v1 = lv[1]
            v2 = lv[2]
            v3 = lv[3]
            i0 = li[0]
            i1 = li[1]
            i2 = li[2]
            i3 = li[3]

            _bitonic_sort_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            # Barrier before reusing `scratch` as the stash: the sort's
            # final swizzled reads alias the canonical write indices (WAR hazard).
            barrier()

            scratch_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            scratch_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

            # Each thread touches only its own champion slots e0..e3, so the
            # merge needs no barrier until the write-back below.
            var mv, mi = _halfclean4(
                champ_v, champ_i, scratch_v, scratch_i, tid
            )
            v0 = mv[0]
            v1 = mv[1]
            v2 = mv[2]
            v3 = mv[3]
            i0 = mi[0]
            i1 = mi[1]
            i2 = mi[2]
            i3 = mi[3]
            # Barrier: finish all champion/scratch reads before the re-sort
            # below overwrites them.
            barrier()

            # The half-cleaner above already made `v` a bitonic sequence (max of a
            # descending champion and a reversed-descending tile), so a bitonic
            # merge finishes it — no need to pay for a full sort.
            _bitonic_merge_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

        var base = token * _K
        var out_i = champ_i.unsafe_load[
            width=_PTOPK_ITEMS, alignment=_V4_ALIGN
        ](e0)
        if e0 < _K:
            out_idxs.unsafe_offset(base + e0)[] = out_i[0]
        if e1 < _K:
            out_idxs.unsafe_offset(base + e1)[] = out_i[1]
        if e2 < _K:
            out_idxs.unsafe_offset(base + e2)[] = out_i[2]
        if e3 < _K:
            out_idxs.unsafe_offset(base + e3)[] = out_i[3]


# Digit widths of the radix select, per round of a key half: 12 bits, then 10
# and 10. The two are set by opposing pressures.
#
# Round 0 histograms every column of the row, so its digit wants to be wide. 12
# bits fixes the histogram at 16 KB of SMEM, and it is also the rank's coarse
# bin (`_HSEL_COARSE_SHIFT`), so it does not move.
#
# Every later round histograms only the bracket's columns, but pays to zero and
# suffix-sum its bins whatever it counts. Narrowing rounds 1 and 2 to 10 bits
# quarters their bins at no cost in rounds: a 32-bit half still resolves in
# three. It does widen the bracket after round 1, so the "the bracket holds
# exactly what we need" early exit fires less often and more rows run a third
# round -- free where rows under-fill the GPU, a real cost at prefill row
# counts, which is why the tail width is a per-instantiation choice.
#
# A half's round count is `_hsel_half_rounds` of its SIGNIFICANT width, not of
# the register's 32: a bf16 score half is 16 bits and takes two rounds, the
# second only 16 bins wide. Those 16 bins cost nothing in atomic spread --
# round 0's 12 bits already resolve 12 of them, so each holds at most one
# distinct value.
comptime _HSEL_BITS: Int = 12
comptime _HSEL_TAIL_BITS: Int = 10

# Digit width of the final rank, narrower than the select's 12: the rank scans
# its bins for at most `_PTOPK_TOTAL` keys, so a bin per key is enough and the
# scan costs half as much.
comptime _HSEL_RANK_BITS: Int = 11
comptime _HSEL_RANK_BINS: Int = 1 << _HSEL_RANK_BITS
comptime _HSEL_BINS: Int = 1 << _HSEL_BITS

# Keys the select may park for the rank, against a `K` of at most
# `_PTOPK_TOTAL`. The slack above `K` is what lets a round stop early: the rank
# orders any set of distinct keys exactly, so the rounds only have to *bound* the
# candidate set, not narrow it until the bracket holds the K-th largest -- the
# top `K` of a superset of the top `K` is the top `K`. Overflowing the cap costs
# one more round rather than a dropped tie.
comptime _HSEL_SEL_CAP: Int = 2 * _PTOPK_TOTAL


@inline(.always)
def _hsel_sig_bits[in_dtype: DType]() -> Int:
    """Bits of a key half's 32-bit register that a score can actually occupy.

    A bf16 widens to f32 by a 16-bit shift (`_widen_scores`), so `_phi` of the
    result carries the score in bits `[31:16]` and writes the low 16 uniformly.
    The score half therefore has 16 significant bits, not 32, and the rounds
    below stop when it runs out rather than when the register does.

    Keyed on `bfloat16` exactly, never on the element size: f16 is the same
    width and a different widening -- 5 exponent bits against f32's 8 -- so the
    top-bits identity this rests on is false for it. `_widen_scores` rejects f16
    outright; a size test here would silently accept it.
    """
    return 16 if in_dtype == .bfloat16 else 32


@inline(.always)
def _hsel_phi_dtype[in_dtype: DType]() -> DType:
    """Width the in-register `phi` payload is carried at.

    32 at every score dtype, bf16 included, where `phi` would fit in 16. A
    16-bit value occupies a full 32-bit ALU lane on SM100, so it frees no issue
    slot, while isolating one costs a byte permute per column. What pays instead
    is narrowing the CARRY: `_score_bits` holds a scan group at the score's own
    width and leaves `phi` and the select at 32. The narrow payload stays
    reachable through an explicit `phi_dtype`.
    """
    return .uint32


@inline(.always)
def _score_bits[in_dtype: DType]() -> DType:
    """The unsigned integer type holding a score's raw bits.

    The scan group is carried in this type rather than in the score type or in
    `phi`: it is the only one that is both as narrow as the score -- so a bf16
    group in flight costs half the registers a widened one would -- and closed
    under the two load paths, so the transform to `phi` happens once, at the
    join, instead of once per path.

    It coincides with the NATIVE payload width by construction, `phi` being a
    bijection on exactly the score's bits, which is why `_hsel_phi_dtype` is
    written in terms of it.
    """
    return .uint16 if in_dtype == .bfloat16 else .uint32


@inline(.always)
def _phi_bits[phi_dtype: DType]() -> Int:
    """Bits of the register a `phi` payload occupies."""
    return 8 * size_of[phi_dtype]()


@inline(.always)
def _hsel_prefetch_scan_items[in_dtype: DType, phi_dtype: DType]() -> Int:
    """Columns a thread carries per scan step on the PREFETCH arm.

    What the prefetch buys is BYTES in flight, not columns: at f32 a group is
    two 16 B loads, and a bf16 group of the same column count is one, so reading
    bf16 at an unchanged column count halves the memory-level parallelism the
    prefetch exists to hold. Doubling the columns puts the bytes back, and does
    it at the register cost of the narrow payload rather than of a widened one.

    Only where that payload IS narrow. With a 32-bit payload on a bf16 score the
    group is the widened registers again, and 16 columns of those is exactly the
    occupancy cost `_HSEL_SCAN_ITEMS` is 8 to avoid.

    The non-prefetch arms keep the default: they hold no group across the loop,
    so a wider one buys them nothing and costs the same registers.

    No shipping arm reaches the wide group while `_hsel_phi_dtype` is 32 bits
    everywhere, but the coupling is kept so an explicit narrow payload gets the
    group width it is sized for.
    """
    comptime if in_dtype == .bfloat16 and size_of[phi_dtype]() == 2:
        return 2 * _HSEL_SCAN_ITEMS
    return _HSEL_SCAN_ITEMS


@inline(.always)
def _hsel_half_rounds[tail_bits: Int, sig_bits: Int = 32]() -> Int:
    """Rounds needed to resolve a key half's significant bits at these digit
    widths."""
    return 1 + ceildiv(max(0, sig_bits - _HSEL_BITS), tail_bits)


@inline(.always)
def _hsel_w_in[tail_bits: Int, r: Int, reg_bits: Int = 32]() -> Int:
    """Bits of the key half still unresolved when round `r` starts.

    `reg_bits` is the width of the register the half lives in, which is 32 for
    the column half always and for the score half at f32, and 16 for a bf16
    score half carrying a narrow `phi`.
    """
    return reg_bits - _HSEL_BITS * min(r, 1) - tail_bits * (r - min(r, 1))


@inline(.always)
def _hsel_w_out[
    tail_bits: Int, r: Int, sig_bits: Int = 32, reg_bits: Int = 32
]() -> Int:
    """Bits left unresolved after round `r` takes its digit.

    Floored at the payload's insignificant width: a round that would take a
    digit from below bit `reg_bits - sig_bits` reads bits `_phi` wrote
    uniformly, so it can only produce one digit and cannot split anything.
    Stopping there is what turns the last such round into a comptime elision
    rather than a full pass that resolves nothing.

    The floor is a DIFFERENCE, not a constant: a bf16 score half is 16
    significant bits of a 32-bit register (floor 16, the pad `_hsel_exact_key`
    fills) or 16 of a 16-bit one (floor 0, and the last round resolves the key
    outright).
    """
    return max(
        reg_bits - sig_bits,
        _hsel_w_in[tail_bits, r, reg_bits]()
        - (_HSEL_BITS if r == 0 else tail_bits),
    )


@inline(.always)
def _hsel_exact_key[
    phi_dtype: DType, //, pad_bits: Int
](lo: Scalar[phi_dtype]) -> Scalar[phi_dtype]:
    """The one representable key in a bracket `pad_bits` short of resolved.

    Where `sig_bits < 32` the score half's last round leaves `lo` a bracket
    floor rather than a key, and the callers that follow compare a key for
    EQUALITY -- the column half's `phi == t_phi`, the resident compaction's
    plateau test. `_phi` fills those low bits uniformly, 0 above a positive
    score and 1 above a negative, and round 0 already pinned the sign bit, so
    the bracket holds exactly one key and this recovers it.

    `phi`'s top bit is set when the score was POSITIVE -- `_phi` flips the sign
    bit of a positive and every bit of a negative.

    The pad is `reg_bits - sig_bits`, so it is zero wherever the payload is as
    wide as the score is significant and this folds to the identity: at f32
    always, and at bf16 once `phi` itself is 16 bits. It is live on every bf16
    arm this tree instantiates.
    """
    comptime if pad_bits == 0:
        return lo
    comptime sign = Scalar[phi_dtype](_phi_bits[phi_dtype]() - 1)
    comptime mask = Scalar[phi_dtype]((1 << pad_bits) - 1)
    return lo if (lo >> sign) != 0 else (lo | mask)


# Columns a thread loads per row-scan step, by default. The scan is
# latency-bound rather than issue-bound, so more loads in flight per thread pays
# -- up to the point where holding the group costs occupancy, which is why this
# is 8 and not 16 at a 32-bit payload.
#
# It is the group's BYTES that the prefetch buys, not its columns, so the arms
# that prefetch derive their own width from the payload
# (`_hsel_prefetch_scan_items`).
comptime _HSEL_SCAN_ITEMS: Int = 8

# Columns at or above the first round's bracket are parked here, so later rounds
# refine in SMEM instead of re-reading the row. A region per warp is the only
# granularity without a defect: one cursor for the block serializes every parked
# column on one SMEM address, one per thread leaves each thread a different
# count and runs later rounds at the widest lane's. Overflowing a region falls
# back to refining from the row, which is exact and only slower.
comptime _HSEL_WARPS: Int = _PTOPK_BLOCK // WARP_SIZE
comptime _HSEL_WARP_CAP: Int = 1024
comptime _HSEL_CAND_CAP: Int = _HSEL_WARP_CAP * (
    _PTOPK_BLOCK // DeviceContext[].default_device_info.warp_size
)
comptime _HSEL_SMEM_BYTES: Int = _HSEL_CAND_CAP * size_of[Int32]()

# Every row past the single-block tier goes to the select, including the rows
# just above it where the select is the slower of the two on a tie-dense
# distribution. The fold is not merely slower there, it is wrong: for `K` close
# to `N` it returns the right top-k set in the wrong order, which no gate caught
# because none had covered 2048 < N < 4096 at K = 2048.
comptime _HSEL_MIN_N: Int = PERSISTENT_TOPK_MAX_N + 1

# Geometry of the register-resident select: 1024 threads holding `_HSEL_RES_VECS`
# `float4` of the row each, so it serves rows up to `_HSEL_RES_MAX` columns.
# The width is a register budget, and a resident column costs more than the one
# register it occupies because the per-column test and atomic keep addresses live
# alongside the payload. Eight lands under the limit with no spill; sixteen
# spills, and fewer threads holding more columns loses to re-testing what round 1
# would have discarded.
comptime _HSEL_RES_BLOCK: Int = 1024
comptime _HSEL_RES_VECS: Int = 2
comptime _HSEL_RES_MAX: Int = _HSEL_RES_BLOCK * _HSEL_RES_VECS * _PTOPK_ITEMS
# A wider payload, for rows past what the narrow one holds. The streaming select
# re-reads such a row once per round, and a distribution whose threshold bin
# overflows `cand` makes that every round; holding the row instead costs only
# registers, and where the rows under-fill the GPU those are free.
comptime _HSEL_RES_VECS_WIDE: Int = 4
comptime _HSEL_RES_MAX_WIDE: Int = (
    _HSEL_RES_BLOCK * _HSEL_RES_VECS_WIDE * _PTOPK_ITEMS
)

# Trace slots per row: [0] block entry, [1 + 2r] end of round `r`'s pass,
# [2 + 2r] end of its split, [13] thread 0 done appending, [16] every warp done
# appending, [17] the sort's inputs in registers, [14] end of the sort, [15]
# block exit. Rounds a row never runs leave their slots at zero, so the round
# count is read off the trace rather than reported separately.
#
# `r` here is the DENSE round index across both halves, which need not have the
# same round count: a bf16 score half takes two rounds where the column half
# takes three. A decoder assuming a uniform stride misattributes the column half
# while still producing plausible numbers, so the round counts
# (`_hsel_half_rounds` of each half's significant width) belong in any header
# that indexes these slots.
#
# 13 and 16 straddle the append barrier on purpose: the gap between them is the
# slowest warp's overhang on a ragged candidate list, otherwise charged to the
# phase after it. 18..22 split the rank open: digit chosen, histogram built,
# suffix scan and cursor done, keys grouped, run scan done; [14] closes it.
#
# [23 + r] is not a timestamp but round `r`'s shape,
# `(bracket << 40) | (atOrAbove << 20) | need`, because a phase table says how long
# a round took and never why it ran: whether a later round is needed is a question
# about the bracket the previous one left, and `atOrAbove == need` is exactly the
# exact-fit exit. [29] closes the cheap tail's per-group scans, and [30] and [31]
# cut a split into its suffix scan, its walk to the bin, and whatever the contract
# then does with the bracket -- unrelated costs that one phase boundary cannot
# tell apart.
comptime HSEL_TRACE_EVENTS: Int = 32


@inline(.always)
def _phi(v: Float32) -> UInt32:
    """The monotone float-to-uint32 bijection: flip the sign bit of a positive,
    every bit of a negative. Comparing the results as unsigned orders the
    scores, so a radix digit of one is a range of scores.
    """
    return _phi_of[.float32, .uint32, 1](bitcast[.uint32, 1](v))[0]


@inline(.always)
def _score_pad[
    in_dtype: DType, width: Int
]() -> SIMD[_score_bits[in_dtype](), width]:
    """The raw bits standing in for a column past the row end: all ones.

    `_phi` reaches its minimum, 0, only from an all-ones pattern of its own
    width, and an all-ones score IS a NaN, so no score under contract shares
    that image -- which is what lets the select histogram padding as an ordinary
    candidate and never select it.

    Padding in the BITS domain, before the transform, is what keeps `_phi` a
    single evaluation per group: the two load paths join here and the caller
    converts once. Converting inside each path instead doubled the transform,
    and on the f32 arm that is pure loss.

    On the wide-payload bf16 arm alone the image is `0x0000FFFF` rather than 0,
    the widening having shifted the sentinel up. That is still strictly below
    every non-NaN score's image -- bf16 `-inf` widens to `0x007FFFFF` -- so the
    property the select relies on holds against any threshold a round sets.
    Select-all's threshold is 0, which the widened pad compares above, so a
    select-all row must classify by position rather than by `phi`.
    """
    return SIMD[_score_bits[in_dtype](), width](
        Scalar[_score_bits[in_dtype]()].max
    )


@inline(.always)
def _phi_of[
    bits_dtype: DType, //, in_dtype: DType, phi_dtype: DType, width: Int
](bits: SIMD[bits_dtype, width]) -> SIMD[phi_dtype, width]:
    """`_phi` of a score's raw bits, produced at the payload's width.

    Where `phi_dtype` is as wide as the score, the transform runs on the bits as
    read and the widening never happens: for every bf16 pattern `b`,
    `_phi16(b) == _phi(widen(b)) >> 16`, because widening is a 16-bit shift and
    `_phi` xors with `0x80000000` above a positive and `0xFFFFFFFF` above a
    negative -- whose top halves are `0x8000` and `0xFFFF`. Verified
    exhaustively over all 65536 patterns.

    That is a change of REPRESENTATION, not of order. Two `phi16` that compare
    equal came from the same bf16 pattern, hence the same sign, hence the low
    16 bits the wide form would have carried already agreed -- so no comparison
    anywhere below moves, and the selected set is unchanged.

    Taking BITS rather than a score keeps the f32 arm in the integer register
    class throughout: its `phi` is three instructions on the same values.
    """
    comptime assert (
        size_of[phi_dtype]() >= size_of[in_dtype]()
    ), "the phi payload cannot be narrower than the score it is a bijection of"
    # Inferred from the argument rather than computed in the signature: a
    # parameter expression in an argument type does not fold at parse time, so
    # spelling it there makes every call site rebind first.
    comptime assert bits_dtype == _score_bits[in_dtype](), (
        "`_phi_of` reads a score's raw bits, which is an unsigned integer of"
        " the score's own width"
    )
    comptime if size_of[phi_dtype]() == 2:
        var b16 = rebind[SIMD[.uint16, width]](bits)
        return rebind[SIMD[phi_dtype, width]](
            b16 ^ ((-(b16 >> 15)) | UInt16(0x8000))
        )
    comptime if size_of[in_dtype]() == 2:
        # The wide payload on a narrow score: `_widen_scores`' 16-bit shift,
        # spelled on the raw bits.
        var up = rebind[SIMD[.uint16, width]](bits).cast[.uint32]() << UInt32(
            16
        )
        return rebind[SIMD[phi_dtype, width]](
            up ^ ((-(up >> 31)) | UInt32(0x80000000))
        )
    var b32 = rebind[SIMD[.uint32, width]](bits)
    return rebind[SIMD[phi_dtype, width]](
        b32 ^ ((-(b32 >> 31)) | UInt32(0x80000000))
    )


@inline(.always)
def _load_scan_group[
    in_dtype: DType, //, scan_items: Int
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    off: Int,
    local0: Int,
    count: Int,
) -> SIMD[_score_bits[in_dtype](), scan_items]:
    """The contiguous scores a thread owns, read as 128-bit loads.

    The group is a COLUMN count, so its byte width follows the score dtype: 32 B
    at f32 and, at bf16, 16 B for `scan_items` 8 or 32 B for 16. Two 16 B loads
    are what the prefetch is buying, so the streaming arms pick `scan_items` to
    keep that constant rather than to keep the column count constant.

    Returned as raw BITS at the score's own width, not widened: the caller
    converts straight to `phi` at the payload's width, so a bf16 group in flight
    costs half the registers a widened one would and the prefetch carry halves
    with it. Widening here would put those registers back before anything could
    use them.

    Positions past `count` take `_score_pad`. Padding at the join rather than
    inside each branch keeps the conversion a single evaluation per group.

    The alignment test is stated in ELEMENTS spanning 16 B, not in
    `_PTOPK_ITEMS`: at bf16 a 4-element offset is only 8 B in and would
    under-align the 16 B load. `mla_index_fp8` rounds its score row stride up so
    the test passes on every row.

    `scan_items` must be a multiple of `_elems_per_16b[in_dtype]()` or the
    alignment test below fails for some threads and not others: at bf16 a
    12-wide group puts every odd thread's base 8 B into a 16 B line, so half the
    block would silently drop to the scalar path.
    """
    comptime step = _elems_per_16b[in_dtype]()
    comptime assert scan_items % step == 0, (
        "a scan group must be a whole number of 16 B loads, or its alignment"
        " test passes for some threads and fails for others"
    )
    comptime bits_dtype = _score_bits[in_dtype]()
    if local0 + scan_items <= count and (off & (step - 1)) == 0:
        return bitcast[bits_dtype, scan_items](
            in_scores.unsafe_load[width=scan_items, alignment=_V4_ALIGN](off)
        )

    var v = _score_pad[in_dtype, scan_items]()
    comptime for j in range(scan_items):
        if local0 + j < count:
            v[j] = bitcast[bits_dtype, 1](
                SIMD[in_dtype, 1](in_scores.unsafe_offset(off + j)[])
            )[0]
    return v


@inline(.always)
def _phi4[
    in_dtype: DType, //, phi_dtype: DType
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    off: Int,
    local0: Int,
    count: Int,
) -> SIMD[phi_dtype, _PTOPK_ITEMS]:
    """`_phi` of the four contiguous scores a resident group owns.

    Converting at the load is what keeps the resident payload at one register
    per column, and at bf16 at HALF of one: `phi` is all the select ever reads
    and is no wider than the score, so the score itself never has to be kept.

    Positions past `count` pad exactly as `_phi_scan_group` does -- see there
    for why a phi-domain pad is both safe to histogram and the only spelling
    that is correct at every payload width. A group entirely past the row end
    takes neither branch and touches no memory at all, which is what makes a
    payload wider than the row cost only its registers.
    """
    comptime v4_align = align_of[SIMD[in_dtype, _PTOPK_ITEMS]]()
    comptime bits_dtype = _score_bits[in_dtype]()
    var v = _score_pad[in_dtype, _PTOPK_ITEMS]()
    if local0 + _PTOPK_ITEMS <= count and (off & (_PTOPK_ITEMS - 1)) == 0:
        v = bitcast[bits_dtype, _PTOPK_ITEMS](
            in_scores.unsafe_load[width=_PTOPK_ITEMS, alignment=v4_align](off)
        )
    elif local0 < count:
        comptime for j in range(_PTOPK_ITEMS):
            if local0 + j < count:
                v[j] = bitcast[bits_dtype, 1](
                    SIMD[in_dtype, 1](in_scores.unsafe_offset(off + j)[])
                )[0]
    return _phi_of[in_dtype, phi_dtype, _PTOPK_ITEMS](v)


@inline(.always)
def _warp_sum_u32(val: UInt32) -> UInt32:
    """Warp-wide sum of `val`, broadcast to every lane.

    `redux` reduces a warp in a single instruction on recent NVIDIA parts, but the
    stdlib wires it only for float32 max/min, so the integer form is spelled out
    here the way it spells that one. The shuffle butterfly is the portable
    fallback and takes a step per halving to reach the same answer.
    """
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "redux.sync.add.u32 $0, $1, $2;",
            UInt32,
            constraints="=r,r,i",
            has_side_effect=True,
        ](val, Int32(-1))
    return warp.sum(val)


@inline(.always)
def _hsel_block_scan[
    block_size: Int, mut_origin: MutOrigin
](
    val: UInt32,
    wsum: MutPointer[UInt32, mut_origin, address_space=.shared],
) -> UInt32:
    """Block-wide inclusive prefix sum across `block_size` threads, one barrier.

    `block.prefix_sum` needs two: it stores each warp's total, waits, has warp 0
    scan those totals, and waits again so the rest can read the result. Having
    every warp reduce the totals itself instead removes the second wait, and a
    warp reduction is cheap enough that nothing replaces the barrier it drops.
    `wsum` must hold `block_size / WARP_SIZE` entries and its previous contents
    are not read.

    The caller must already be past any barrier that protects `wsum`'s prior use.
    """
    comptime n_warps = block_size // WARP_SIZE
    var lane = Int(lane_id())
    var wid = Int(warp_id())
    var inc = warp.prefix_sum(val)
    if lane == WARP_SIZE - 1:
        wsum.unsafe_offset(wid)[] = inc
    barrier()
    # Every warp sums the totals of the warps before it. A warp shares one `wid`,
    # so masking by it leaves each warp reducing exactly its own prefix.
    var mine = UInt32(0)
    if lane < n_warps:
        mine = wsum.unsafe_offset(lane)[]
    return inc + _warp_sum_u32(mine if lane < wid else UInt32(0))


@inline(.always)
def _hsel_split_scan[
    block_size: Int, one_barrier: Bool, mut_origin: MutOrigin
](
    val: UInt32,
    wsum: MutPointer[UInt32, mut_origin, address_space=.shared],
) -> UInt32:
    """The round split's block-wide inclusive prefix sum, whichever is faster here.

    Which one that is depends on the instantiation rather than on the shape, so the
    choice is a parameter: the one-barrier scan wins everywhere except the ordered
    per-bin digit, where it measured slower than the stdlib's. `wsum` is scratch for
    that scan alone, so a caller which does not select it may pass a single element.

    The value is returned rather than written into a variable the caller declares
    ahead of the branch, which keeps that declaration a live initialization.

    Neither arm leaves the block synchronized, so consecutive calls need a barrier
    between them for the scratch each one reuses. What both do guarantee is that
    every thread's input has been consumed before any thread returns, so a caller
    may overwrite the slots its own input came from without one.
    """
    comptime if one_barrier:
        return _hsel_block_scan[block_size](val, wsum)
    return block.prefix_sum[block_size=block_size](val)


@inline(.always)
def _hsel_contested[
    phi_dtype: DType, //, half: Int
](
    phi: Scalar[phi_dtype],
    rcol: UInt32,
    slo: Scalar[phi_dtype],
    shi: Scalar[phi_dtype],
    clo: UInt32,
    chi: UInt32,
    t_phi: Scalar[phi_dtype],
) -> Bool:
    """Whether a column's key is still in the bracket around the K-th largest.

    The key is `(phi, ~column)` compared lexicographically. While `half` 0 is
    resolving the score, the bracket only constrains `phi`; by `half` 1 the
    score is pinned to `t_phi` and the bracket constrains the column.

    The two halves get SEPARATE bracket pairs -- `slo`/`shi` in the phi domain,
    `clo`/`chi` in the column domain -- because a narrow payload leaves them
    different types. `half` is comptime, so the pair a round does not use folds
    away rather than costing a register.
    """
    comptime if half == 0:
        return phi >= slo and phi <= shi
    else:
        return phi == t_phi and rcol >= clo and rcol <= chi


@inline(.always)
def _hsel_digit[
    phi_dtype: DType, //, half: Int, w_out: Int, nbins: Int
](phi: Scalar[phi_dtype], rcol: UInt32) -> Int:
    """The radix digit this round splits on, from whichever key half it owns."""
    comptime if half == 0:
        return Int(
            (phi >> Scalar[phi_dtype](w_out)) & Scalar[phi_dtype](nbins - 1)
        )
    else:
        return Int((rcol >> UInt32(w_out)) & UInt32(nbins - 1))


@inline(.always)
def _hsel_selected[
    phi_dtype: DType, //
](
    phi: Scalar[phi_dtype],
    rcol: UInt32,
    t_phi: Scalar[phi_dtype],
    t_rcol: UInt32,
) -> Bool:
    """Whether a column is one of the K, given the threshold key."""
    return phi > t_phi or (phi == t_phi and rcol >= t_rcol)


trait _ResOut(TrivialRegisterPassable):
    """What the resident select's compaction writes for each selection.

    The default is the column, through the caller's sink. Two callers want
    something they would otherwise fetch per output with a global load right
    before the store: the row split's merge, whose columns are candidate
    positions standing for row columns (`tagged`: those are loaded next to
    the scores, so they are in registers by the write), and its slice, which
    writes each candidate's score (`direct`: the compaction still holds it,
    as `phi`, which is a bijection).
    """

    comptime tagged: Bool
    """Whether `load4` runs and the compaction emits its tags."""
    comptime direct: Bool
    """Whether the compaction writes through `put` instead of the sink."""

    def load4(
        self, off: Int, local0: Int, count: Int
    ) -> SIMD[.int32, _PTOPK_ITEMS]:
        """Returns the tags of the four columns at `off`, `-1` past `count`.

        Args:
            off: Flat offset of the group's first column.
            local0: The group's first column within the row.
            count: Live columns in the row.

        Returns:
            The four tags.
        """
        ...

    def put(self, idx: Int, col: Int32, phi: UInt32):
        """Writes output slot `idx` for row column `col` with key `phi`.

        Args:
            idx: Flat output slot.
            col: Column within the row.
            phi: The column's `_phi` key, 32 bits wide.
        """
        ...


@fieldwise_init
struct _ColumnOut(_ResOut):
    """Emits the column through the sink."""

    comptime tagged = False
    comptime direct = False

    @inline(.always)
    def load4(
        self, off: Int, local0: Int, count: Int
    ) -> SIMD[.int32, _PTOPK_ITEMS]:
        """Unused.

        Args:
            off: Unused.
            local0: Unused.
            count: Unused.

        Returns:
            Zeros.
        """
        return SIMD[.int32, _PTOPK_ITEMS](0)

    @inline(.always)
    def put(self, idx: Int, col: Int32, phi: UInt32):
        """Unused.

        Args:
            idx: Unused.
            col: Unused.
            phi: Unused.
        """
        pass


struct _TagOut(_ResOut):
    """Emits `tags[column]` through the sink, from a flat int32 buffer laid out
    as the scores."""

    comptime tagged = True
    comptime direct = False

    var tags: ImmPointer[Int32, ImmUnsafeUntrackedOrigin]
    """One int32 per score, at the score's offset."""

    @inline(.always)
    def __init__(out self, tags: ImmPointer[Int32, _]):
        """Wraps the tag buffer.

        Args:
            tags: One int32 per score, at the score's offset.
        """
        self.tags = tags.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()

    @inline(.always)
    def load4(
        self, off: Int, local0: Int, count: Int
    ) -> SIMD[.int32, _PTOPK_ITEMS]:
        """Loads four tags as `_phi4` loads four scores.

        Args:
            off: Flat offset of the group's first column.
            local0: The group's first column within the row.
            count: Live columns in the row.

        Returns:
            The four tags, `-1` past `count`.
        """
        var v = SIMD[.int32, _PTOPK_ITEMS](-1)
        if local0 + _PTOPK_ITEMS <= count and (off & (_PTOPK_ITEMS - 1)) == 0:
            v = self.tags.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                off
            )
        elif local0 < count:
            comptime for j in range(_PTOPK_ITEMS):
                if local0 + j < count:
                    v[j] = self.tags.unsafe_offset(off + j)[]
        return v

    @inline(.always)
    def put(self, idx: Int, col: Int32, phi: UInt32):
        """Unused.

        Args:
            idx: Unused.
            col: Unused.
            phi: Unused.
        """
        pass


struct _ScoredOut(_ResOut):
    """Writes each selection's row column and f32 score to candidate buffers,
    the score recovered from its key."""

    comptime tagged = False
    comptime direct = True

    var cols: MutPointer[Int32, MutUnsafeUntrackedOrigin]
    """Candidate columns."""
    var scores: MutPointer[Float32, MutUnsafeUntrackedOrigin]
    """Candidate scores, laid out as `cols`."""
    var col0: Int32
    """The first row column of the block's columns."""

    @inline(.always)
    def __init__(
        out self,
        cols: MutPointer[Int32, _],
        scores: MutPointer[Float32, _],
        col0: Int,
    ):
        """Wraps the candidate buffers.

        Args:
            cols: Candidate columns.
            scores: Candidate scores.
            col0: The first row column of the block's columns.
        """
        self.cols = cols.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.scores = scores.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.col0 = Int32(col0)

    @inline(.always)
    def load4(
        self, off: Int, local0: Int, count: Int
    ) -> SIMD[.int32, _PTOPK_ITEMS]:
        """Unused.

        Args:
            off: Unused.
            local0: Unused.
            count: Unused.

        Returns:
            Zeros.
        """
        return SIMD[.int32, _PTOPK_ITEMS](0)

    @inline(.always)
    def put(self, idx: Int, col: Int32, phi: UInt32):
        """Writes `col + col0` and the f32 score whose `_phi` is `phi`.

        Args:
            idx: Flat candidate slot.
            col: Column within the block's columns.
            phi: The column's key.
        """
        # `_phi` set the top bit of a positive score's bits and inverted a
        # negative's, so the top bit says which to undo.
        var b = (phi ^ UInt32(0x80000000)) if (phi >> 31) != 0 else ~phi
        self.cols.unsafe_offset(idx)[] = col + self.col0
        self.scores.unsafe_offset(idx)[] = bitcast[.float32, 1](b)[0]


@__name(t"histsel_topk_{in_dtype}")
def _histsel_topk_kernel[
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    prefetch: Bool = False,
    tail_bits: Int = _HSEL_BITS,
    rank_bits: Int = _HSEL_RANK_BITS - 1,
    rank_slots: Bool = False,
    sel_cap: Int = _PTOPK_TOTAL,
    ordered: Bool = True,
    deterministic: Bool = True,
    in_dtype: DType = .float32,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    scan_items: Int = _HSEL_SCAN_ITEMS,
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    trace_buf: TraceBufT,
):
    """`_histsel_topk_impl` over the full row width `N` — see there."""
    with PDL():
        _histsel_topk_impl[
            TraceBufT,
            enable_trace,
            prefetch,
            tail_bits,
            rank_bits,
            rank_slots,
            sel_cap,
            ordered,
            deterministic,
            sig_bits,
            phi_dtype,
            scan_items,
            by_column,
        ](in_scores, PlainSink(out_idxs), N, K, Int(N), trace_buf)


@__name(t"histsel_topk_bounded_{in_dtype}")
def _histsel_topk_bounded_kernel[
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    prefetch: Bool = False,
    tail_bits: Int = _HSEL_BITS,
    rank_bits: Int = _HSEL_RANK_BITS - 1,
    rank_slots: Bool = False,
    sel_cap: Int = _PTOPK_TOTAL,
    ordered: Bool = True,
    deterministic: Bool = True,
    in_dtype: DType = .float32,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    scan_items: Int = _HSEL_SCAN_ITEMS,
    by_column: Bool = False,
    RB: RowBound = RowBoundsPtr,
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    row_bounds: RB,
    trace_buf: TraceBufT,
):
    """`_histsel_topk_impl` with a per-row live-column bound.

    Row `r` scans only `[0, row_bounds(r))` of its `N`-wide stripe; columns
    past the bound are never selected and pad the output with `-1` (the same
    result as the unbounded kernel over a `-inf`-padded row), while the row
    traffic tracks the real length. A bound at or below `K` selects every
    live column, in descending order, and pads the rest of the output row
    with `-1`.
    """
    with PDL():
        var bound, sink = row_bounds.row(block_idx.x, out_idxs)
        _histsel_topk_impl[
            TraceBufT,
            enable_trace,
            prefetch,
            tail_bits,
            rank_bits,
            rank_slots,
            sel_cap,
            ordered,
            deterministic,
            sig_bits,
            phi_dtype,
            scan_items,
            by_column,
        ](in_scores, sink, N, K, min(Int(N), max(0, bound)), trace_buf)


@inline(.always)
def _histsel_topk_impl[
    in_dtype: DType,
    S: TopkSink,
    //,
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    prefetch: Bool = False,
    tail_bits: Int = _HSEL_BITS,
    rank_bits: Int = _HSEL_RANK_BITS - 1,
    rank_slots: Bool = False,
    sel_cap: Int = _PTOPK_TOTAL,
    ordered: Bool = True,
    deterministic: Bool = True,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    scan_items: Int = _HSEL_SCAN_ITEMS,
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    sink: S,
    N: Int32,
    K: Int32,
    count: Int,
    trace_buf: TraceBufT,
):
    """Top-K by radix select on `(score, column)`, one block per row.

    A round histograms one digit of the key over the columns whose higher digits
    bracket the K-th largest, then splits that histogram at the K-th element;
    the bin holding it becomes the next round's bracket. Three rounds resolve
    the score half of the key and three more the column half, so this terminates
    on any input -- a row of equal scores included, where the column half does
    the selecting. Splitting the key into two 32-bit halves rather than
    bracketing one 64-bit key keeps the row scan in 32-bit ALU ops.

    Only the first two rounds read the row. The second parks the bracket's
    columns in `cand` and appends the columns already above it, so every later
    round refines over `cand` in SMEM. That caps the row traffic at two passes
    no matter how many rounds the score distribution needs -- the difference
    between a distribution with few ties and one that is mostly plateaus.

    What the rounds produce is a threshold key with at most `sel_cap` columns at
    or above it -- exactly `K` when `sel_cap` is `_PTOPK_TOTAL`, and possibly a
    superset when the caller allows slack (see `_HSEL_SEL_CAP`). One pass appends
    those columns and one counting rank puts them in order and drops the slack.

    `by_column` replaces the rank by a sort of the selected columns, so the row
    is written in ascending column order, not ranked. It needs the exact-fit
    `sel_cap`: the sort holds the `K` columns the rounds landed on, not a
    superset to drop slack from.

    `prefetch` runs the row scan one group ahead. A thread consumes its group the
    instruction after it lands, so without it the scan holds one 128-bit load in
    flight per thread and settles at ~2.3 TB/s -- Little's law, not bandwidth,
    since B200 peaks near 8. Carrying the next group costs eight registers,
    which takes the kernel from 54 to 80 and with it from two resident blocks per
    SM to one. That is free when the rows do not fill the GPU, where every block
    is resident either way, and costs close to half the throughput when they do,
    so the caller picks by row count instead of this being unconditional.
    """
    comptime scan_step = _PTOPK_BLOCK * scan_items
    var tid = thread_idx.x
    var token = block_idx.x

    @__address_space(.shared)
    var hist_storage = Array[UInt32, _HSEL_BINS + 1](uninitialized=True)
    var hist = hist_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var sel_k = unsafe_stack_allocation[
        sel_cap,
        UInt64,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    # [0] split bin, [1] keys strictly above it, [2] keys at or above it,
    # [3] append cursor into `sel`, [4] collect cursor into `cand`.
    @__address_space(.shared)
    var ctl_storage = Array[UInt32, 8](uninitialized=True)
    var ctl = ctl_storage.unsafe_ptr()
    @__address_space(.shared)
    var wcur_storage = Array[UInt32, _HSEL_WARPS](uninitialized=True)
    var wcur = wcur_storage.unsafe_ptr()
    @__address_space(.shared)
    var wor_storage = Array[UInt64, 2 * _HSEL_WARPS + 2](uninitialized=True)
    var wor = wor_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var cand = external_memory[
        Int32,
        address_space=.shared,
        alignment=align_of[Int32](),
    ]()

    var _N = Int(N)
    var _K = Int(K)
    var row = token * _N
    # Fewer live columns than selections: every live column is in the top K,
    # so the threshold rounds have nothing to resolve (their counts could never
    # reach `need`). Skip them and have the append take every live column; the
    # rank orders those and the output tail past `count` is written `-1`.
    var select_all = count < _K

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 0,
                UInt64(global_perf_counter_ns()),
            )

    if tid == 0:
        ctl.unsafe_offset(3)[] = 0
        ctl.unsafe_offset(4)[] = 0
    if tid < _HSEL_WARPS:
        wcur.unsafe_offset(tid)[] = 0
    # Only a select-all row needs this: it skips every round below, and with them
    # the barriers that would otherwise order this store ahead of the claims.
    # `select_all` is block-uniform, so the barrier is not divergent.
    if select_all:
        barrier()

    # A column is one of the K when `phi > t_phi`, or `phi == t_phi` and its
    # `~column` is at least `t_rcol` -- descending score, ascending column.
    var t_phi = Scalar[phi_dtype](0)
    var t_rcol = UInt32(0)
    # `[slo, shi]` and `[clo, chi]` bracket the K-th largest value of the score
    # half and the column half respectively, and `need` is how many of the top K
    # the live bracket still has to supply. Every thread derives them from the
    # same broadcast counts, so they stay block-uniform without a reduction.
    #
    # Separate pairs rather than one reused across the halves: at a narrow
    # payload the two domains have different types, `half` is comptime so the
    # pair a round does not mention folds away, and neither bracket needs the
    # reset a shared one would take when the domain switches.
    var slo = Scalar[phi_dtype](0)
    var shi = Scalar[phi_dtype].max
    var clo = UInt32(0)
    var chi = UInt32.max
    var need = _K
    # Columns the append will park. Exactly `_K` unless a round hands over early.
    var m_sel = count if select_all else _K
    var found = select_all
    var parked = False
    var lane = Int(lane_id())
    var wbase = Int(warp_id()) * _HSEL_WARP_CAP
    var wcur_p = wcur.unsafe_offset(Int(warp_id()))
    var wn = 0

    # Per half: at bf16 the score half's 16 significant bits take two rounds
    # where the column half's 32 take three. `rr` stays DENSE across both, which
    # is what keeps the `rr`-keyed tests below and the trace slots contiguous.
    comptime val_rounds = _hsel_half_rounds[tail_bits, sig_bits]()
    comptime col_rounds = _hsel_half_rounds[tail_bits, 32]()
    # Round 1 is the fused park-and-append round: without it `cand` is never
    # written and every later round re-reads the row.
    comptime assert (
        val_rounds >= 2
    ), "the score half must keep round 1: it is the round that parks `cand`"
    comptime for half in range(2):
        # The column half is 32 bits of register whatever the payload is, so
        # both widths are per-half: `hreg` says where the digits are cut from and
        # `hsig` says where they stop being worth cutting.
        comptime hreg = _phi_bits[phi_dtype]() if half == 0 else 32
        comptime hsig = sig_bits if half == 0 else 32
        comptime hrounds = val_rounds if half == 0 else col_rounds
        comptime for r in range(hrounds):
            comptime rr = (0 if half == 0 else val_rounds) + r
            if not found:
                comptime w_in = _hsel_w_in[tail_bits, r, hreg]()
                comptime w_out = _hsel_w_out[tail_bits, r, hsig, hreg]()
                comptime nbins = 1 << (w_in - w_out)

                # The column half's first round is arithmetic, not a histogram:
                # every column is below `N`, so every `~column` shares its top
                # `32 - bits(N)` bits and the digit is the same for all of them --
                # there is nothing to count, and counting it anyway costs a
                # 4096-bin histogram, a block scan and four barriers. The test is
                # block-uniform, so the block skips together.
                var resolved = False
                comptime if half == 1 and r == 0:
                    resolved = _N <= (1 << w_out)
                if resolved:
                    clo = (UInt32.max >> UInt32(w_out)) << UInt32(w_out)
                    chi = clo + ((UInt32(1) << UInt32(w_out)) - 1)
                else:
                    var z = tid
                    while z < nbins:
                        hist.unsafe_offset(z)[] = 0
                        z += _PTOPK_BLOCK
                    barrier()

                    if parked:
                        # `cand` -> column -> score is two dependent loads whose
                        # result is consumed immediately, so a refine round would
                        # otherwise run at one outstanding load per lane. The next
                        # index is clamped rather than branched on: past the end it
                        # re-reads the last candidate, a valid address and an L1
                        # hit, for less than a divergent branch would cost.
                        var i = lane
                        var col = 0
                        var sc = Scalar[in_dtype](0)
                        if i < wn:
                            col = Int(cand.unsafe_offset(wbase + i)[])
                            sc = in_scores.unsafe_offset(row + col)[]
                        while i < wn:
                            var ni = i + WARP_SIZE
                            var ncol = Int(
                                cand.unsafe_offset(wbase + min(ni, wn - 1))[]
                            )
                            var nsc = in_scores.unsafe_offset(row + ncol)[]
                            var ph = _phi_of[in_dtype, phi_dtype, 1](
                                bitcast[_score_bits[in_dtype](), 1](
                                    SIMD[in_dtype, 1](sc)
                                )
                            )[0]
                            var rc = ~UInt32(col)
                            if _hsel_contested[half](
                                ph, rc, slo, shi, clo, chi, t_phi
                            ):
                                _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                                    ordering=.relaxed
                                ](
                                    hist.unsafe_offset(
                                        _hsel_digit[half, w_out, nbins](ph, rc)
                                    ),
                                    UInt32(1),
                                )
                            col = ncol
                            sc = nsc
                            i = ni
                    else:
                        var base = tid * scan_items
                        var cur = SIMD[_score_bits[in_dtype](), scan_items](0)
                        comptime if prefetch:
                            cur = _load_scan_group[scan_items](
                                in_scores, row + base, base, count
                            )
                        while base < count:
                            var nb = base + scan_step
                            var lv = cur
                            comptime if prefetch:
                                # Issue the next group before histogramming this
                                # one. A step past the row end reads nothing --
                                # `_load_scan_group` returns padding without
                                # touching memory -- so priming and over-running
                                # need no guard.
                                cur = _load_scan_group[scan_items](
                                    in_scores, row + nb, nb, count
                                )
                            else:
                                lv = _load_scan_group[scan_items](
                                    in_scores, row + base, base, count
                                )
                            var ph = _phi_of[in_dtype, phi_dtype, scan_items](
                                lv
                            )
                            comptime if rr == 1:
                                # Fused: columns already above the bracket are
                                # final, so append them now; the bracket's own
                                # columns get parked for the later rounds. Most
                                # groups hold neither, and one vector compare says
                                # so far cheaper than eight scalar branches.
                                comptime for j in range(scan_items):
                                    if ph[j] >= slo:
                                        var slot = Int(
                                            Atomic[
                                                UInt32, scope=BLOCK_SCOPE
                                            ].fetch_add[ordering=.relaxed](
                                                wcur_p, UInt32(1)
                                            )
                                        )
                                        # A warp that overruns its region turns
                                        # `parked` off for the whole block below,
                                        # so nothing reads `cand` afterwards and
                                        # the overflow can be dropped.
                                        if slot < _HSEL_WARP_CAP:
                                            cand.unsafe_offset(
                                                wbase + slot
                                            )[] = Int32(base + j)
                                        if ph[j] <= shi:
                                            _ = Atomic[
                                                UInt32, scope=BLOCK_SCOPE
                                            ].fetch_add[ordering=.relaxed](
                                                hist.unsafe_offset(
                                                    _hsel_digit[
                                                        half, w_out, nbins
                                                    ](ph[j], ~UInt32(base + j))
                                                ),
                                                UInt32(1),
                                            )
                            else:
                                comptime for j in range(scan_items):
                                    var rc = ~UInt32(base + j)
                                    if _hsel_contested[half](
                                        ph[j], rc, slo, shi, clo, chi, t_phi
                                    ):
                                        _ = Atomic[
                                            UInt32, scope=BLOCK_SCOPE
                                        ].fetch_add[ordering=.relaxed](
                                            hist.unsafe_offset(
                                                _hsel_digit[half, w_out, nbins](
                                                    ph[j], rc
                                                )
                                            ),
                                            UInt32(1),
                                        )
                            base = nb
                    barrier()

                    comptime if enable_trace:
                        if tid == 0:
                            trace_buf.store(
                                token * HSEL_TRACE_EVENTS + 1 + 2 * rr,
                                UInt64(global_perf_counter_ns()),
                            )

                    # Suffix-sum the bins: thread `t` owns the descending run ending
                    # at `nbins-1 - t*run`, so an ordinary prefix sum over threads
                    # is a suffix sum over bins and the split lands in exactly one
                    # thread's run. `nbins < _PTOPK_BLOCK` leaves the high threads
                    # empty, which the same test excludes.
                    comptime run = max(1, nbins // _PTOPK_BLOCK)
                    var top = nbins - 1 - tid * run
                    var local = UInt32(0)
                    if top >= 0:
                        comptime for j in range(run):
                            local += hist.unsafe_offset(top - j)[]
                    var inclusive = block.prefix_sum[block_size=_PTOPK_BLOCK](
                        local
                    )
                    var exclusive = inclusive - local
                    var uneed = UInt32(need)
                    if exclusive < uneed and uneed <= inclusive:
                        var acc = exclusive
                        var split = top
                        while True:
                            acc += hist.unsafe_offset(split)[]
                            if acc >= uneed:
                                break
                            split -= 1
                        ctl[] = UInt32(split)
                        ctl.unsafe_offset(1)[] = (
                            acc - hist.unsafe_offset(split)[]
                        )
                        ctl.unsafe_offset(2)[] = acc
                    barrier()

                    comptime if half == 0:
                        slo += Scalar[phi_dtype](Int(ctl[])) << Scalar[
                            phi_dtype
                        ](w_out)
                        shi = slo + (
                            (Scalar[phi_dtype](1) << Scalar[phi_dtype](w_out))
                            - 1
                        )
                    else:
                        clo += UInt32(Int(ctl[])) << UInt32(w_out)
                        chi = clo + ((UInt32(1) << UInt32(w_out)) - 1)
                    # Hand the rest to the rank once the columns at or above the
                    # bracket fit `sel_k`; that sum is exactly what the append's
                    # threshold test selects. Not from round 0, even when it would
                    # fit -- the append walks the list round 1 parks, so handing
                    # over before it exists costs a second pass over the row.
                    var msel = _K
                    var fits = Int(ctl.unsafe_offset(2)[]) == need
                    comptime if sel_cap > _PTOPK_TOTAL and rr >= 1:
                        msel = _K - need + Int(ctl.unsafe_offset(2)[])
                        fits = msel <= sel_cap
                    if fits:
                        comptime if half == 0:
                            t_phi = slo
                        else:
                            t_rcol = clo
                        m_sel = msel
                        found = True
                    else:
                        need -= Int(ctl.unsafe_offset(1)[])
                    comptime if rr == 1:
                        wn = Int(wcur.unsafe_offset(Int(warp_id()))[])
                        if wn > _HSEL_WARP_CAP:
                            _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                                ordering=.relaxed
                            ](ctl.unsafe_offset(4), UInt32(1))
                    # The next round's zeroing must not race the reads above.
                    barrier()
                    comptime if rr == 1:
                        parked = ctl.unsafe_offset(4)[] == 0

                    comptime if enable_trace:
                        if tid == 0:
                            trace_buf.store(
                                token * HSEL_TRACE_EVENTS + 2 + 2 * rr,
                                UInt64(global_perf_counter_ns()),
                            )

        comptime if half == 0:
            # Carry the resolved score into the column half. The bracket holds
            # exactly one key: `lo` where the rounds resolved every bit, and
            # `_hsel_exact_key`'s sign fill where a narrow payload left the last
            # `pad` uniform. The column half compares it for EQUALITY -- `lo`
            # alone matches nothing on a negative score.
            if not found:
                comptime pad = _hsel_w_out[
                    tail_bits, val_rounds - 1, sig_bits, _phi_bits[phi_dtype]()
                ]()
                t_phi = _hsel_exact_key[pad](slo)

    # Append the K. Parked columns already had everything above the round-1
    # bracket appended; without them the whole row is rescanned, so the cursor
    # has to go back to zero first.
    if parked:
        # One candidate's score ahead, as in the refine rounds above.
        var i = lane
        var col = 0
        var sc = Scalar[in_dtype](0)
        if i < wn:
            col = Int(cand.unsafe_offset(wbase + i)[])
            sc = in_scores.unsafe_offset(row + col)[]
        while i < wn:
            var ni = i + WARP_SIZE
            var ncol = Int(cand.unsafe_offset(wbase + min(ni, wn - 1))[])
            var nsc = in_scores.unsafe_offset(row + ncol)[]
            var ph = _phi_of[in_dtype, phi_dtype, 1](
                bitcast[_score_bits[in_dtype](), 1](SIMD[in_dtype, 1](sc))
            )[0]
            var rc = ~UInt32(col)
            if _hsel_selected(ph, rc, t_phi, t_rcol):
                var pos = Int(
                    Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                        ordering=.relaxed
                    ](ctl.unsafe_offset(3), UInt32(1))
                )
                if pos < sel_cap:
                    sel_k.unsafe_offset(pos)[] = _pack_key(ph, rc)
            col = ncol
            sc = nsc
            i = ni
    else:
        var base = tid * scan_items
        while base < count:
            var lv = _load_scan_group[scan_items](
                in_scores, row + base, base, count
            )
            var ph = _phi_of[in_dtype, phi_dtype, scan_items](lv)
            comptime for j in range(scan_items):
                var rc = ~UInt32(base + j)
                # Select-all (count < K): take every live column and none of the
                # partial group's padding, whose phi of 0 the threshold test
                # would otherwise admit against the all-zero threshold.
                var take: Bool
                if select_all:
                    take = base + j < count
                else:
                    take = _hsel_selected(ph[j], rc, t_phi, t_rcol)
                if take:
                    # Exactly `m_sel` columns clear the threshold; the bound only
                    # keeps a NaN score (out of contract) from writing past the
                    # buffer.
                    var pos = Int(
                        Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                            ordering=.relaxed
                        ](ctl.unsafe_offset(3), UInt32(1))
                    )
                    if pos < sel_cap:
                        sel_k.unsafe_offset(pos)[] = _pack_key(ph[j], rc)
            base += scan_step

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 13,
                UInt64(global_perf_counter_ns()),
            )

    # The append's atomics have to be visible to the rank's reads.
    barrier()

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 16,
                UInt64(global_perf_counter_ns()),
            )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 17,
                UInt64(global_perf_counter_ns()),
            )

    comptime if by_column:
        comptime assert (
            sel_cap == _PTOPK_TOTAL
        ), "the column sort holds exactly `K` columns"
        # The append's columns are the row's selection in arrival order, which
        # the sort turns into the one order that does not depend on it.
        # `cand` is dead here, and the sort's scratch takes its first 16 KB.
        var sort_v = cand.unsafe_bitcast[Float32]()
        var sort_i = cand.unsafe_offset(_PTOPK_TOTAL)
        var c0 = Int32(-1)
        var c1 = Int32(-1)
        var c2 = Int32(-1)
        var c3 = Int32(-1)
        if tid * 4 < m_sel:
            c0 = _key_column(sel_k.unsafe_offset(tid * 4)[])
        if tid * 4 + 1 < m_sel:
            c1 = _key_column(sel_k.unsafe_offset(tid * 4 + 1)[])
        if tid * 4 + 2 < m_sel:
            c2 = _key_column(sel_k.unsafe_offset(tid * 4 + 2)[])
        if tid * 4 + 3 < m_sel:
            c3 = _key_column(sel_k.unsafe_offset(tid * 4 + 3)[])
        _sort_columns_asc(c0, c1, c2, c3, sort_v, sort_i, tid)
        if tid * 4 < _K:
            sink.store(token * _K + tid * 4, c0)
        if tid * 4 + 1 < _K:
            sink.store(token * _K + tid * 4 + 1, c1)
        if tid * 4 + 2 < _K:
            sink.store(token * _K + tid * 4 + 2, c2)
        if tid * 4 + 3 < _K:
            sink.store(token * _K + tid * 4 + 3, c3)
        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 14,
                    UInt64(global_perf_counter_ns()),
                )
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 15,
                    UInt64(global_perf_counter_ns()),
                )
        return

    # The cheap contract is the append's own output read back out. `sel_cap` of
    # `_PTOPK_TOTAL` makes the rounds land on `K` exactly, so `sel_k` already
    # holds the `K` columns and the only thing the rank adds is their order.
    #
    # `deterministic` is what decides whether that is affordable here, and unlike
    # the resident kernel it is not a free choice: the append claims slots with an
    # atomic, so `sel_k`'s arrangement is arrival-ordered and varies between
    # launches. The rank is what erases that, which makes it the *determinism*
    # mechanism on this path and not only an ordering one. Placing deterministically
    # instead would need each thread's slot base up front, and the counts that give
    # it are only known after a pass -- a second pass over a row this long costs
    # more than the rank it would save. So the reproducible contract keeps the rank
    # and only `deterministic=False` skips it.
    comptime if (not ordered) and (not deterministic):
        # Select-all appends only `count` keys; the slots past it are stale.
        var q = tid
        while q < _K:
            sink.store(
                token * _K + q,
                _key_column(sel_k.unsafe_offset(q)[]) if q
                < m_sel else Int32(-1),
            )
            q += _PTOPK_BLOCK
        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 14,
                    UInt64(global_perf_counter_ns()),
                )
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 15,
                    UInt64(global_perf_counter_ns()),
                )
        return

    # `cand` is dead once the append is done, so the rank's per-bin cursor takes
    # its first 16 KB rather than costing the block more shared memory -- which
    # at the prefill row count is what decides whether two blocks fit an SM.
    _hsel_rank_write[
        TraceBufT,
        _PTOPK_BLOCK,
        enable_trace,
        rank_bits,
        rank_slots,
        sel_cap,
        False,
    ](
        sel_k,
        hist,
        cand.unsafe_bitcast[UInt32](),
        wor,
        hist,
        sel_k,
        sink,
        token * _K,
        m_sel,
        _K,
        0,
        tid,
        trace_buf,
        token,
    )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 14,
                UInt64(global_perf_counter_ns()),
            )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 15,
                UInt64(global_perf_counter_ns()),
            )


# ===----------------------------------------------------------------------=== #
# Ordering the selected K by counting rank
# ===----------------------------------------------------------------------=== #
#
# The select leaves exactly `K` packed keys unordered and the contract is to write
# them descending, which a counting rank does in one histogram pass instead of a
# bitonic network's fixed log-squared cost, because a key's output slot *is* the
# number of keys above it:
#
#     rank(k) = (keys in a strictly higher bin) + (keys in k's bin above k)
#
# the first term falling out of a suffix sum over the bins. Keys are distinct --
# columns are -- so rank is a bijection onto `[0, K)`.
#
# It turns on the digit, and the top bits of `phi` will not do: the selected keys
# are the *largest* K, so they share sign and exponent by construction and a
# 12-bit slice of an fp32 key carries 3 mantissa bits, collapsing K keys into a
# handful of bins. Take the most significant bits on which the keys actually
# *differ* instead. The keys agree on every bit outside `vary`, so gathering its
# top set bits in significance order is order-preserving while spending every bit
# on information -- and it degrades gracefully where a fixed digit does not, a row
# of one repeated score putting every key in its own bin on the column's bits.


@inline(.always)
def _hsel_vary_positions[rank_bits: Int](vary: UInt64) -> SIMD[.uint64, 2]:
    """The `rank_bits` most significant set bits of `vary`, as positions.

    Packed six bits each so the block shares them through a shared-memory
    broadcast: a position vector would be sixteen registers, and re-deriving it
    per thread was measured at 2.8 us of a 5.9 us rank. A position needs six
    bits, so ten fill a word and the eleventh starts a second one -- packing all
    eleven into one word truncates the last position, which the gate caught as
    seven wrong configurations while the timings looked fine.

    Positions past the last set bit stay at 0, which adds the same constant to
    every key's digit and so cannot change the order.
    """
    var packed = SIMD[.uint64, 2](0)
    var m = vary
    comptime for i in range(rank_bits):
        if m != 0:
            var b = 63 - Int(count_leading_zeros(m))
            packed[i // 10] |= UInt64(b) << UInt64(6 * (i % 10))
            m &= ~(UInt64(1) << UInt64(b))
    return packed


# Where the select's first digit sits in the packed key: `phi` is the high half
# and that round takes its top `_HSEL_BITS`, so two keys share a coarse bin exactly
# when they agree above this bit.
comptime _HSEL_COARSE_SHIFT: Int = 64 - _HSEL_BITS


@inline(.always)
def _hsel_coarse_bin(key: UInt64) -> Int:
    """The select's round-0 digit, recovered from the packed key."""
    return Int((key >> UInt64(_HSEL_COARSE_SHIFT)) & UInt64(_HSEL_BINS - 1))


@inline(.always)
def _hsel_bin_shifts(nocc: Int, nbins: Int, rank_bits: Int) -> Tuple[Int, Int]:
    """How `nocc` dense bin numbers fit into `nbins` rank bins.

    Returns `(left, right)`. `left` is how many bits the bin number leaves over
    for the key's own varying bits; `right` is how far to merge neighbouring bin
    numbers when there are already more of them than rank bins. At most one is
    nonzero and both preserve order.
    """
    var l = 0
    var r = 0
    if nocc <= nbins:
        while l < rank_bits and (nocc << (l + 1)) <= nbins:
            l += 1
    else:
        while ((nocc - 1) >> r) >= nbins:
            r += 1
    return (l, r)


@inline(.always)
def _hsel_rank_digit[
    rank_bits: Int
](key: UInt64, packed: SIMD[.uint64, 2]) -> Int:
    """Gather the key's varying bits, most significant first."""
    var d = UInt32(0)
    comptime for i in range(rank_bits):
        comptime w = i // 10
        comptime sh = 6 * (i % 10)
        d |= UInt32(
            (key >> ((packed[w] >> UInt64(sh)) & UInt64(63))) & UInt64(1)
        ) << UInt32(rank_bits - 1 - i)
    return Int(d)


@inline(.always)
def _hsel_digit_of[
    rank_bits: Int, bin_digit: Bool, d_origin: MutOrigin
](
    key: UInt64,
    packed: SIMD[.uint64, 2],
    dmap: MutPointer[UInt32, d_origin, address_space=.shared],
    left: Int,
    right: Int,
    use_bin: Bool,
) -> Int:
    """The rank's digit.

    Without `bin_digit`, the key's bits at the most significant varying positions.
    With it, the coarse bin's dense number carrying the high bits and however many
    varying positions that leaves room for in the low ones -- which is what lets
    the low bits come from *within-bin* variation without breaking order across
    bins.
    """
    var e = _hsel_rank_digit[rank_bits](key, packed)
    comptime if not bin_digit:
        return e
    if not use_bin:
        return e
    var d = (dmap.unsafe_offset(_hsel_coarse_bin(key))[] << UInt32(left)) | (
        UInt32(e) >> UInt32(rank_bits - left)
    )
    return Int(d >> UInt32(right))


@inline(.always)
def _hsel_rank_write[
    S: TopkSink,
    //,
    TraceBufT: TraceBuf,
    nthreads: Int,
    enable_trace: Bool,
    rank_bits: Int,
    rank_slots: Bool,
    slots: Int,
    bin_digit: Bool,
    sk_origin: MutOrigin,
    h_origin: MutOrigin,
    c_origin: MutOrigin,
    d_origin: MutOrigin,
](
    sel_k: MutPointer[UInt64, sk_origin, address_space=.shared],
    hist: MutPointer[UInt32, h_origin, address_space=.shared],
    cur: MutPointer[UInt32, c_origin, address_space=.shared],
    wor: MutPointer[UInt64, sk_origin, address_space=.shared],
    dmap: MutPointer[UInt32, d_origin, address_space=.shared],
    banchor: MutPointer[UInt64, d_origin, address_space=.shared],
    sink: S,
    out_base: Int,
    M: Int,
    K: Int,
    nocc: Int,
    tid: Int,
    trace_buf: TraceBufT,
    token: Int,
):
    """Write the largest `K` of the `M` keys in `sel_k` to `sink`, descending.

    `M` may exceed `K` when `slots` does: a rank is a bijection onto `[0, M)`, so
    the keys the caller wants are exactly the ranks below `K` and the rest are
    dropped by not being written. That is what lets the select hand over a
    superset. A caller with `slots == _PTOPK_TOTAL` must pass `M == K`, unless a
    per-row bound left fewer than `K` live columns: `M < K` writes all `M` keys
    descending and fills output slots `[M, K)` with `-1`.

    `hist` must hold `nbins + 1` counters and `cur` `nbins + _PTOPK_TOTAL`; both
    are scratch. `wor` needs two slots per warp plus two. `sel_k` is rewritten,
    and only its first `M` entries are ever read.

    `bin_digit` measures the keys' variation against a representative of their own
    coarse bin rather than one global key, and folds the bin's dense number
    (`dmap`, `nocc` of them) into the digit's high bits. That is what stops one
    outlying group of keys from claiming every varying position -- see
    `_hsel_digit_of`. Callers without it pass `dmap`/`banchor` unused and
    `nocc = 0`.
    """
    comptime nbins = 1 << rank_bits
    comptime items = slots // nthreads
    comptime nwarps = nthreads // WARP_SIZE
    comptime run = max(1, nbins // nthreads)
    comptime assert rank_bits <= _HSEL_RANK_BITS, "cur is sized for the widest"
    comptime assert items * nthreads == slots, "items must divide evenly"
    comptime assert run * nthreads >= nbins, "every rank bin needs an owner"

    var p0 = tid * items
    var mine = SIMD[.uint64, items](0)
    comptime for i in range(items):
        if p0 + i < M:
            mine[i] = sel_k.unsafe_offset(p0 + i)[]

    # Which bits the keys disagree on, measured against slot 0 -- always a real
    # key, since `M >= K >= 1` -- or, under `bin_digit`, against a representative
    # of each key's own coarse bin. The latter exists because a group differing
    # from every other group high up claims all of the digit's positions while
    # being constant inside its own bin, where the digit has to separate. Any key
    # in the bin serves as representative, so the store below races harmlessly:
    # the XOR depends on which positions are non-constant, not on which key won.
    # It needs no mask either, two keys in one bin agreeing above
    # `_HSEL_COARSE_SHIFT` by definition.
    comptime if bin_digit:
        comptime for i in range(items):
            if p0 + i < M:
                banchor.unsafe_offset(_hsel_coarse_bin(mine[i]))[] = mine[i]
        barrier()

    var anchor = sel_k[]
    var vary = UInt64(0)
    var vphi = UInt32(0)
    comptime for i in range(items):
        if p0 + i < M:
            vary |= mine[i] ^ anchor
            comptime if bin_digit:
                vphi |= UInt32(
                    (
                        mine[i]
                        ^ banchor.unsafe_offset(_hsel_coarse_bin(mine[i]))[]
                    )
                    >> UInt64(32)
                )
    # A step per lane-halving, so lane 0 below holds the whole warp's mask. A
    # narrower one leaves out positions the keys differ at, and the digit built
    # from it then stops preserving order.
    comptime for sp in range(log2_floor(WARP_SIZE)):
        vary |= warp.shuffle_xor(vary, UInt32(1 << sp))
        comptime if bin_digit:
            vphi |= warp.shuffle_xor(vphi, UInt32(1 << sp))
    if Int(lane_id()) == 0:
        wor.unsafe_offset(Int(warp_id()))[] = vary
        comptime if bin_digit:
            wor.unsafe_offset(nwarps + 2 + Int(warp_id()))[] = UInt64(vphi)
    barrier()
    # Which mask the digit's positions come from. The per-bin mask separates keys
    # inside a bin, but it only wins where the plain mask would have spent its
    # positions elsewhere, and the one bit that tells them apart is whether `phi`
    # varies within a bin: if it does, the plain mask's top positions are already
    # score bits that split the set and the per-bin machinery is overhead.
    var use_bin = False
    comptime if bin_digit:
        if tid == 0:
            # `nocc == 0` here means the bin numbering never ran (a
            # `select_all` row): `dmap` is uninitialized, so the per-bin
            # digit must stay off.
            var vp = UInt64(0)
            comptime for w in range(nwarps):
                vp |= wor.unsafe_offset(nwarps + 2 + w)[]
            cur[] = (
                UInt32(1) if nocc > 0
                and vp == 0
                and _hsel_bin_shifts(nocc, nbins, rank_bits)[0]
                > 0 else UInt32(0)
            )
        barrier()
        use_bin = cur[] == 1

    # Only now, and only if the digit will use it, is the per-bin mask worth its
    # own reduction and the bin numbering worth its scan.
    if use_bin:
        var vbin = UInt64(0)
        comptime for i in range(items):
            if p0 + i < M:
                vbin |= (
                    mine[i] ^ banchor.unsafe_offset(_hsel_coarse_bin(mine[i]))[]
                )
        comptime for sp in range(log2_floor(WARP_SIZE)):
            vbin |= warp.shuffle_xor(vbin, UInt32(1 << sp))
        if Int(lane_id()) == 0:
            wor.unsafe_offset(Int(warp_id()))[] = vbin
        # Turn round 0's occupancy flags into dense numbers in place.
        comptime brun = _HSEL_BINS // nthreads
        var b0 = tid * brun
        var flag = SIMD[.uint32, brun](0)
        var nloc = UInt32(0)
        comptime for j in range(brun):
            flag[j] = dmap.unsafe_offset(b0 + j)[]
            nloc += flag[j]
        var binc = block.prefix_sum[block_size=nthreads](nloc)
        var g = binc - nloc
        comptime for j in range(brun):
            dmap.unsafe_offset(b0 + j)[] = g
            g += flag[j]
    barrier()

    if tid == 0:
        var v = UInt64(0)
        comptime for w in range(nwarps):
            v |= wor.unsafe_offset(w)[]
        var pk = _hsel_vary_positions[rank_bits](v)
        wor.unsafe_offset(nwarps)[] = pk[0]
        wor.unsafe_offset(nwarps + 1)[] = pk[1]
    barrier()

    var packed = SIMD[.uint64, 2](
        wor.unsafe_offset(nwarps)[], wor.unsafe_offset(nwarps + 1)[]
    )
    var sh = (0, 0)
    comptime if bin_digit:
        sh = _hsel_bin_shifts(nocc, nbins, rank_bits)
    var dig = SIMD[.int32, items](0)
    comptime for i in range(items):
        dig[i] = Int32(
            _hsel_digit_of[rank_bits, bin_digit](
                mine[i], packed, dmap, sh[0], sh[1], use_bin
            )
        )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 18,
                UInt64(global_perf_counter_ns()),
            )

    var z = tid
    while z < nbins + 1:
        hist.unsafe_offset(z)[] = 0
        z += nthreads
    barrier()

    comptime for i in range(items):
        if p0 + i < M:
            _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[ordering=.relaxed](
                hist.unsafe_offset(Int(dig[i])), UInt32(1)
            )
    barrier()

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 19,
                UInt64(global_perf_counter_ns()),
            )

    # Suffix sum: thread `t` owns the descending run ending at
    # `_HSEL_BINS-1 - t*run`, so a prefix sum over threads is a suffix sum over
    # bins. Afterwards `hist[b]` counts the keys in bins at or above `b`, so bin
    # `b` owns output slots `[hist[b+1], hist[b])`.
    var top = nbins - 1 - tid * run
    var cnt = SIMD[.uint32, run](0)
    var local = UInt32(0)
    if top >= 0:
        comptime for j in range(run):
            cnt[j] = hist.unsafe_offset(top - j)[]
            local += cnt[j]
    var inclusive = block.prefix_sum[block_size=nthreads](local)
    # `acc` before the add is the count of keys in strictly higher bins, which is
    # both bin `b`'s first output slot and its cursor's initial value -- so the
    # cursor costs no second pass over the bins and no extra barrier.
    var acc = inclusive - local
    if top >= 0:
        comptime for j in range(run):
            cur.unsafe_offset(top - j)[] = acc
            acc += cnt[j]
            hist.unsafe_offset(top - j)[] = acc
    barrier()

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 20,
                UInt64(global_perf_counter_ns()),
            )

    comptime for i in range(items):
        if p0 + i < M:
            var p = Int(
                Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[ordering=.relaxed](
                    cur.unsafe_offset(Int(dig[i])), UInt32(1)
                )
            )
            sel_k.unsafe_offset(p)[] = mine[i]
    barrier()

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 21,
                UInt64(global_perf_counter_ns()),
            )

    # The array is now bin-ordered, each bin's run unordered inside, so a key's
    # rank is its run's start plus the members of the run above it.
    #
    # `rank_slots` picks which key a thread ranks, and it decides this phase
    # wherever runs are wide. Ranking the key in the thread's *slot* puts a warp's
    # lanes in one run, making `sel_k[j]` a broadcast read; ranking the key the
    # thread already holds saves recomputing the digit but turns that into 32
    # scattered reads. Neither dominates at every shape, so the caller chooses.
    #
    # A rank is a scattered address, so ranked columns land in shared memory and
    # leave in one coalesced sweep.
    #
    # Slots are taken strided rather than adjacent, because the phase costs the
    # *widest* run and adjacent slots share one. Striding spreads a thread's keys
    # across runs while keeping a warp's lanes together.
    var stage = cur.unsafe_offset(nbins)
    comptime for i in range(items):
        var key: UInt64
        var b: Int
        var live: Bool
        var slot = tid + i * nthreads
        comptime if rank_slots:
            # Inside the test, not before it: `items` is sized by the buffer's
            # capacity, so a caller with slack has tail iterations that own no key
            # and would otherwise pay for a slot read and an 11-position digit.
            live = slot < M
            key = 0
            b = 0
            if live:
                key = sel_k.unsafe_offset(slot)[]
                b = _hsel_digit_of[rank_bits, bin_digit](
                    key, packed, dmap, sh[0], sh[1], use_bin
                )
        else:
            live = p0 + i < M
            key = mine[i]
            b = Int(dig[i])
        if live:
            var lo_p = Int(hist.unsafe_offset(b + 1)[])
            var hi_p = Int(hist.unsafe_offset(b)[])
            var r = lo_p
            # A warp's lanes hold consecutive slots, so on a run wider than the
            # warp they share `j` and this read is one broadcast serving 32
            # compares -- which is why unrolling it to put four members in flight
            # measured *worse* everywhere: the loads were never the serial part.
            # The phase's cost is the run width, and only a finer digit moves it.
            for j in range(lo_p, hi_p):
                if sel_k.unsafe_offset(j)[] > key:
                    r += 1
            # Ranks at or past `K` belong to the keys the select handed over as
            # slack; leaving them unwritten is what discards them. A caller
            # without slack passes `M == K`, so the test is comptime-dead there
            # and the instantiation keeps its old register count.
            comptime if slots > _PTOPK_TOTAL:
                if r < K:
                    stage.unsafe_offset(r)[] = UInt32(Int(_key_column(key)))
            else:
                stage.unsafe_offset(r)[] = UInt32(Int(_key_column(key)))

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 22,
                UInt64(global_perf_counter_ns()),
            )
    barrier()

    var q = tid
    while q < K:
        # `M < K` only under a per-row bound with fewer live columns than
        # selections; ranks exist for the `M` live keys and the tail is `-1`.
        if q < M:
            sink.store(out_base + q, Int32(Int(stage.unsafe_offset(q)[])))
        else:
            sink.store(out_base + q, Int32(-1))
        q += nthreads


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(_HSEL_RES_BLOCK)
    ),
)
@__name(t"histsel_resident_topk_{in_dtype}")
def _histsel_resident_kernel[
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    sel_cap: Int = _HSEL_SEL_CAP,
    bin_digit: Bool = False,
    ordered: Bool = True,
    deterministic: Bool = True,
    res_vecs: Int = _HSEL_RES_VECS,
    in_dtype: DType = .float32,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    trace_buf: TraceBufT,
):
    """`_histsel_resident_impl` over the full row width `N` — see there."""
    with PDL():
        _histsel_resident_impl[
            TraceBufT,
            enable_trace,
            sel_cap,
            bin_digit,
            ordered,
            deterministic,
            res_vecs,
            sig_bits,
            phi_dtype,
            by_column=by_column,
        ](
            in_scores,
            PlainSink(out_idxs),
            N,
            K,
            Int(N),
            block_idx.x * Int(N),
            trace_buf,
            _ColumnOut(),
        )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(_HSEL_RES_BLOCK)
    ),
)
@__name(t"histsel_resident_topk_bounded_{in_dtype}")
def _histsel_resident_bounded_kernel[
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    sel_cap: Int = _HSEL_SEL_CAP,
    bin_digit: Bool = False,
    ordered: Bool = True,
    deterministic: Bool = True,
    res_vecs: Int = _HSEL_RES_VECS,
    in_dtype: DType = .float32,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    by_column: Bool = False,
    RB: RowBound = RowBoundsPtr,
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    row_bounds: RB,
    trace_buf: TraceBufT,
):
    """`_histsel_resident_impl` with a per-row live-column bound.

    Same contract as `_histsel_topk_bounded_kernel`: row `r` reads only
    `[0, row_bounds(r))` of its stripe, and a bound at or below `K` yields all
    live columns descending with a `-1` output tail.
    """
    with PDL():
        var bound, sink = row_bounds.row(block_idx.x, out_idxs)
        _histsel_resident_impl[
            TraceBufT,
            enable_trace,
            sel_cap,
            bin_digit,
            ordered,
            deterministic,
            res_vecs,
            sig_bits,
            phi_dtype,
            by_column=by_column,
        ](
            in_scores,
            sink,
            N,
            K,
            min(Int(N), max(0, bound)),
            block_idx.x * Int(N),
            trace_buf,
            _ColumnOut(),
        )


@inline(.always)
def _histsel_resident_impl[
    in_dtype: DType,
    S: TopkSink,
    Tg: _ResOut,
    //,
    TraceBufT: TraceBuf,
    enable_trace: Bool = False,
    sel_cap: Int = _HSEL_SEL_CAP,
    bin_digit: Bool = False,
    ordered: Bool = True,
    deterministic: Bool = True,
    res_vecs: Int = _HSEL_RES_VECS,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    range_digit: Bool = False,
    by_column: Bool = False,
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    sink: S,
    N: Int32,
    K: Int32,
    count: Int,
    row: Int,
    trace_buf: TraceBufT,
    tags: Tg,
):
    """`_histsel_topk_kernel` with the row held in registers, for short rows.

    Same select, same key, same sort, so the output is byte-identical; only
    where the scores live changes. A row is read once into at most `res_vecs`
    `float4` per thread, and every round then re-tests those registers.
    That removes both of the streaming path's costs at these lengths: the
    second row scan, and the parked candidate list every later round has to
    gather through (`cand` -> column -> score, dependent global loads per
    candidate). It is also why the candidate list is absent here -- with the row
    in registers there is nothing to park -- which is most of the block's shared
    memory saved. `res_vecs` is therefore a width the dispatch chooses per row
    length, not a constant: wider holds a longer row at the cost of registers,
    and registers are what decide how many blocks an SM keeps resident.

    `ordered` is the output contract. `True` emits the `K` columns ranked by
    descending score and ascending column; `False` emits the same `K` columns in
    ascending column order and skips the rank entirely, which is most of this
    kernel's work. The *set* is identical either way -- the tie-break lives inside
    the packed key the select already compares, so the rank only ever ordered a
    set the select had already fixed, and `deterministic` then decides whether
    even that set is promised. A caller can take the cheap contract when its
    consumer reads a slot's index rather than the slot's position: the sparse-MLA
    gather is one, since `SparseCausalLogical` decides causality by looking a
    slot's key position up instead of counting slots.

    `by_column` is the unordered deterministic contract's one slot order:
    ascending column, so a column's slot is its position among the selected
    columns. The compaction already has both counts that give it, the columns
    above the plateau and the plateau's, and the plateau's cut is the first
    `K - n_above` of them in column order, so each column's slot is the
    greater columns before it plus the plateau's kept before it. Without it
    the greater columns come first and the plateau after, each in column
    order. It writes through `sink`, so it needs `_ColumnOut`.

    `range_digit` replaces the fixed round-0 digit, the top 12 bits of the
    key, which puts a row whose scores share an exponent into a handful of bins
    and serializes the histogram's atomics on them. Round 0 instead splits the
    span of keys the block actually holds into 4096 bins, and each later round
    splits the bracket the last one left into 1024.

    `tags` decides what the unordered deterministic compaction writes per
    selection (see `_ResOut`); `_ColumnOut` is the column through `sink`.

    Trace slots are `_histsel_topk_kernel`'s, so one analyzer reads both; the
    range digit adds [20], the window chosen, and runs up to five rounds.
    """
    comptime items = res_vecs * _PTOPK_ITEMS
    comptime res_step = _HSEL_RES_BLOCK * _PTOPK_ITEMS
    var tid = thread_idx.x
    var token = block_idx.x

    @__address_space(.shared)
    var hist_storage = Array[UInt32, _HSEL_BINS + 1](uninitialized=True)
    var hist = hist_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    # Everything the rank needs is dead weight under the cheap contract, which
    # compacts straight from registers to the output and never packs a key.
    comptime selk_n = sel_cap if ordered else 1
    comptime cur_n = (_HSEL_RANK_BINS + _PTOPK_TOTAL) if ordered else 1
    comptime wor_n = (2 * (_HSEL_RES_BLOCK // WARP_SIZE) + 2) if ordered else 1
    var sel_k = unsafe_stack_allocation[
        selk_n,
        UInt64,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    # The leading slots are `_histsel_topk_kernel`'s: [0] split bin, [1] keys
    # strictly above it, [2] keys at or above it, [3] append cursor. [6] and [7]
    # are the plateau fold's reduction of the bracket's extremes.
    @__address_space(.shared)
    var ctl_storage = Array[UInt32, 8](uninitialized=True)
    var ctl = ctl_storage.unsafe_ptr()
    # The rank's per-bin cursor and its staged output. The streaming path folds
    # these into its dead candidate list; with no candidate list there is nothing
    # to fold into.
    @__address_space(.shared)
    var cur_storage = Array[UInt32, cur_n](uninitialized=True)
    var cur = cur_storage.unsafe_ptr()
    @__address_space(.shared)
    var wor_storage = Array[UInt64, wor_n](uninitialized=True)
    var wor = wor_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    # The one-barrier block scan is taken wherever it measured faster, which is
    # every instantiation except the ordered per-bin digit -- there it loses to the
    # stdlib's, so that one keeps the stdlib scan and needs no scratch at all.
    comptime one_barrier_scan = not (ordered and bin_digit)
    # Per-warp totals for that scan. One region per column group for the relaxed
    # tail, which scans every group under a single barrier; only that tail needs
    # more than one region.
    comptime wscan_warps = _HSEL_RES_BLOCK // WARP_SIZE
    comptime wscan_n = res_vecs * wscan_warps if (
        (not ordered) and deterministic
    ) else (wscan_warps if one_barrier_scan else 1)
    @__address_space(.shared)
    var wscan_storage = Array[UInt32, wscan_n](uninitialized=True)
    var wscan = wscan_storage.unsafe_ptr()
    # Round 0's occupied bins, numbered densely, and one representative key per
    # bin -- both only for the instantiation whose digit uses them.
    comptime nbin_aux = _HSEL_BINS if (bin_digit and ordered) else 1
    @__address_space(.shared)
    var dmap_storage = Array[UInt32, nbin_aux](uninitialized=True)
    var dmap = dmap_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    @__address_space(.shared)
    var banchor_storage = Array[UInt64, nbin_aux](uninitialized=True)
    var banchor = banchor_storage.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    # Each warp's largest and smallest key, for the range digit.
    comptime rmm_n = 2 * (_HSEL_RES_BLOCK // WARP_SIZE) if range_digit else 1
    @__address_space(.shared)
    var rmm_storage = Array[UInt32, rmm_n](uninitialized=True)
    var rmm = rmm_storage.unsafe_ptr()

    var _N = Int(N)
    var _K = Int(K)
    # As in `_histsel_topk_impl`: with fewer live columns than selections the
    # rounds have nothing to resolve, so the append takes every live column and
    # the rank writes a `-1` tail.
    var select_all = count < _K

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 0,
                UInt64(global_perf_counter_ns()),
            )

    # Every live column is in and the cheap contract owes no order, so column
    # `c` takes slot `c` -- where the deterministic append would put it. The
    # appends below cannot take this row: they classify by comparing against
    # `t_phi`, and select-all's zero threshold is the one a widened bf16 pad
    # (`0x0000FFFF`) compares strictly above.
    comptime if not ordered:
        if select_all:
            var q = tid
            while q < _K:
                sink.store(token * _K + q, Int32(q) if q < count else Int32(-1))
                q += _HSEL_RES_BLOCK
            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 15,
                        UInt64(global_perf_counter_ns()),
                    )
            return

    if tid == 0:
        ctl.unsafe_offset(3)[] = 0
    # Only a select-all row needs this: it skips every round below, and with them
    # the barriers that would otherwise order this store ahead of the claims.
    # `select_all` is block-uniform, so the barrier is not divergent.
    if select_all:
        barrier()

    # Thread `t` owns columns `4*t + v*res_step .. +3` for each `v`, so
    # a warp's 32 lanes read 32 adjacent `float4` -- one fully coalesced 512-byte
    # transaction per group -- and all `vecs` groups are in flight at once. The
    # streaming path reaches two outstanding loads per thread by carrying one
    # group ahead; here the whole row is the prefetch.
    var ph = SIMD[phi_dtype, items](0)
    comptime for v in range(res_vecs):
        var c0 = tid * _PTOPK_ITEMS + v * res_step
        var g = _phi4[phi_dtype](in_scores, row + c0, c0, count)
        comptime for j in range(_PTOPK_ITEMS):
            ph[v * _PTOPK_ITEMS + j] = g[j]
    # Issued behind the scores, so waiting on those does not wait on these.
    var tg = SIMD[.int32, items](0)
    comptime if Tg.tagged or Tg.direct:
        comptime assert (
            not ordered
        ) and deterministic, (
            "only the deterministic unordered compaction writes through `tags`"
        )
    comptime if by_column:
        comptime assert (
            (not ordered) and deterministic and not (Tg.tagged or Tg.direct)
        ), "the column order is the unordered deterministic compaction's"
    comptime if Tg.tagged:
        comptime for v in range(res_vecs):
            var c0 = tid * _PTOPK_ITEMS + v * res_step
            var t4 = tags.load4(row + c0, c0, count)
            comptime for j in range(_PTOPK_ITEMS):
                tg[v * _PTOPK_ITEMS + j] = t4[j]

    var t_phi = Scalar[phi_dtype](0)
    var t_rcol = UInt32(0)
    var slo = Scalar[phi_dtype](0)
    var shi = Scalar[phi_dtype].max
    var clo = UInt32(0)
    var chi = UInt32.max
    var need = _K
    var m_sel = count if select_all else _K
    var nocc = 0
    var found = select_all

    comptime val_rounds = _hsel_half_rounds[_HSEL_TAIL_BITS, sig_bits]()
    comptime col_rounds = _hsel_half_rounds[_HSEL_TAIL_BITS, 32]()
    # Under the cheap contract the plateau fold, which runs from the score
    # half's SECOND round on, is the only thing that resolves a tied bracket.
    comptime assert (
        val_rounds >= 2
    ), "the score half must keep a second round: it carries the plateau fold"
    # The column half resolves *which* members of the tied plateau at `t_phi` are
    # in, by narrowing `~column` until the bracket holds exactly `K`. The cheap
    # contract does not need it: the tie-break is already the lowest column, and
    # the compaction below walks columns in order, so it can take the plateau's
    # first `need` members by counting instead. That is what makes a tie-dense
    # row no more expensive here than a distinct one.
    comptime if range_digit:
        comptime assert (
            (not ordered)
            and sig_bits == 32
            and phi_dtype == .uint32
            and sel_cap == _PTOPK_TOTAL
        ), (
            "the range digit resolves an exact f32 threshold for the unordered"
            " compaction"
        )
        comptime n_warps = _HSEL_RES_BLOCK // WARP_SIZE
        comptime t_bins = 1 << _HSEL_TAIL_BITS
        var lane = lane_id()
        var wid = warp_id()

        # Pads, past the row end or a slice's `-1` slots, are `phi == 0`, below
        # every score, and must not stretch the range.
        var pmax = UInt32(0)
        var pmin = UInt32.max
        comptime for k in range(items):
            var p = ph[k].cast[.uint32]()
            if p != 0:
                pmax = p if p > pmax else pmax
                pmin = p if p < pmin else pmin
        var wmax = warp.max(pmax)
        var wmin = warp.min(pmin)
        if lane == 0:
            rmm.unsafe_offset(wid)[] = wmax
            rmm.unsafe_offset(n_warps + wid)[] = wmin
        var z = tid
        while z < _HSEL_BINS:
            hist.unsafe_offset(z)[] = 0
            z += _HSEL_RES_BLOCK
        barrier()

        var xmax = UInt32(0)
        var xmin = UInt32.max
        if lane < n_warps:
            xmax = rmm.unsafe_offset(lane)[]
            xmin = rmm.unsafe_offset(n_warps + lane)[]
        var hi = warp.max(xmax)
        var lo = warp.min(xmin)
        # The digit spans the narrowest window every warp reaches into: one
        # outlier moves one warp's extreme, not this. The window is only a
        # guess at where the K-th key lies -- bins 0 and the last take
        # everything outside it, and a later round splits whichever bin the
        # key is in -- so no data makes it wrong, only slower. A warp with no
        # live key reports `(0, MAX)` and bounds nothing.
        var ub = warp.min(xmax if xmax != 0 else UInt32.max)
        var lb = warp.max(xmin if xmin != UInt32.max else UInt32(0))
        if ub <= lb:
            lb = lo
            ub = hi
        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 20,
                    UInt64(global_perf_counter_ns()),
                )

        var nlo = lo
        var nhi = hi
        if lo == hi:
            found = True
        else:
            var s0 = max(0, 32 - Int(count_leading_zeros(ub - lb)) - _HSEL_BITS)
            comptime for k in range(items):
                var p = ph[k].cast[.uint32]()
                var live = p >= lo
                var d = UInt32(0)
                if p > lb:
                    var q = (p - lb) >> UInt32(s0)
                    d = q if q < UInt32(_HSEL_BINS - 1) else UInt32(
                        _HSEL_BINS - 1
                    )
                if live:
                    _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                        ordering=.relaxed
                    ](hist.unsafe_offset(Int(d)), UInt32(1))
            barrier()
            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 1,
                        UInt64(global_perf_counter_ns()),
                    )

            comptime run0 = _HSEL_BINS // _HSEL_RES_BLOCK
            var top0 = _HSEL_BINS - 1 - tid * run0
            var local0 = UInt32(0)
            comptime for j in range(run0):
                local0 += hist.unsafe_offset(top0 - j)[]
            var inc0 = _hsel_split_scan[_HSEL_RES_BLOCK, True](local0, wscan)
            var exc0 = inc0 - local0
            var uneed0 = UInt32(need)
            if exc0 < uneed0 and uneed0 <= inc0:
                var acc = exc0
                var split = top0
                while True:
                    acc += hist.unsafe_offset(split)[]
                    if acc >= uneed0:
                        break
                    split -= 1
                ctl[] = UInt32(split)
                ctl.unsafe_offset(1)[] = acc - hist.unsafe_offset(split)[]
                ctl.unsafe_offset(2)[] = acc
            barrier()

            var b0 = UInt64(ctl[])
            if b0 > 0:
                nlo = UInt32(UInt64(lb) + (b0 << UInt64(s0)))
            if b0 < UInt64(_HSEL_BINS - 1):
                var e = UInt64(lb) + ((b0 + 1) << UInt64(s0)) - 1
                if e < UInt64(hi):
                    nhi = UInt32(e)
            if Int(ctl.unsafe_offset(2)[]) == need:
                nhi = nlo
                found = True
            else:
                need -= Int(ctl.unsafe_offset(1)[])
            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 23,
                        (
                            UInt64(
                                Int(ctl.unsafe_offset(2)[])
                                - Int(ctl.unsafe_offset(1)[])
                            )
                            << UInt64(40)
                        )
                        | (UInt64(ctl.unsafe_offset(2)[]) << UInt64(20))
                        | UInt64(UInt32(need)),
                    )
            barrier()
            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 2,
                        UInt64(global_perf_counter_ns()),
                    )

        # Each later round splits the bracket the last one left into
        # `t_bins` equal bins. A bracket from inside the window is `s0` bits
        # wide and takes two; one clamped to the window's edge can be up to 32
        # bits wide and takes at most four.
        comptime for r in range(1, 5):
            if not found and nhi != nlo:
                var s = max(
                    0,
                    32 - Int(count_leading_zeros(nhi - nlo)) - _HSEL_TAIL_BITS,
                )
                var zz = tid
                while zz < t_bins:
                    hist.unsafe_offset(zz)[] = 0
                    zz += _HSEL_RES_BLOCK
                if tid == 0:
                    ctl.unsafe_offset(6)[] = UInt32(0)
                    ctl.unsafe_offset(7)[] = UInt32.max
                barrier()

                var qmax = UInt32(0)
                var qmin = UInt32.max
                comptime for k in range(items):
                    var p = ph[k].cast[.uint32]()
                    if p >= nlo and p <= nhi:
                        qmax = p if p > qmax else qmax
                        qmin = p if p < qmin else qmin
                        _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                            ordering=.relaxed
                        ](
                            hist.unsafe_offset(Int((p - nlo) >> UInt32(s))),
                            UInt32(1),
                        )
                var vmax = warp.max(qmax)
                var vmin = warp.min(qmin)
                if lane == 0:
                    Atomic[UInt32, scope=BLOCK_SCOPE].max[ordering=.relaxed](
                        ctl.unsafe_offset(6), vmax
                    )
                    Atomic[UInt32, scope=BLOCK_SCOPE].min[ordering=.relaxed](
                        ctl.unsafe_offset(7), vmin
                    )
                barrier()

                # A bracket holding one distinct key is answered: that key is
                # the K-th largest, whatever the counts.
                if ctl.unsafe_offset(6)[] == ctl.unsafe_offset(7)[]:
                    nlo = ctl.unsafe_offset(6)[]
                    nhi = nlo
                else:
                    comptime if enable_trace:
                        if tid == 0:
                            trace_buf.store(
                                token * HSEL_TRACE_EVENTS + 1 + 2 * r,
                                UInt64(global_perf_counter_ns()),
                            )
                    var topr = t_bins - 1 - tid
                    var localr = UInt32(0)
                    if topr >= 0:
                        localr = hist.unsafe_offset(topr)[]
                    var incr = _hsel_split_scan[_HSEL_RES_BLOCK, True](
                        localr, wscan
                    )
                    var excr = incr - localr
                    var uneedr = UInt32(need)
                    if excr < uneedr and uneedr <= incr:
                        var acc = excr
                        var split = topr
                        while True:
                            acc += hist.unsafe_offset(split)[]
                            if acc >= uneedr:
                                break
                            split -= 1
                        ctl[] = UInt32(split)
                        ctl.unsafe_offset(1)[] = (
                            acc - hist.unsafe_offset(split)[]
                        )
                        ctl.unsafe_offset(2)[] = acc
                    barrier()

                    var br = UInt64(ctl[])
                    var olo = UInt64(nlo)
                    nlo = UInt32(olo + (br << UInt64(s)))
                    var e = olo + ((br + 1) << UInt64(s)) - 1
                    if e < UInt64(nhi):
                        nhi = UInt32(e)
                    if Int(ctl.unsafe_offset(2)[]) == need:
                        nhi = nlo
                    else:
                        need -= Int(ctl.unsafe_offset(1)[])
                    comptime if enable_trace:
                        if tid == 0:
                            trace_buf.store(
                                token * HSEL_TRACE_EVENTS + 23 + r,
                                (
                                    UInt64(
                                        Int(ctl.unsafe_offset(2)[])
                                        - Int(ctl.unsafe_offset(1)[])
                                    )
                                    << UInt64(40)
                                )
                                | (UInt64(ctl.unsafe_offset(2)[]) << UInt64(20))
                                | UInt64(UInt32(need)),
                            )
                    barrier()
                comptime if enable_trace:
                    if tid == 0:
                        trace_buf.store(
                            token * HSEL_TRACE_EVENTS + 2 + 2 * r,
                            UInt64(global_perf_counter_ns()),
                        )
        # Every exit leaves `nlo` the K-th largest key: the plateau, an exact
        # fit (whose bracket floor is the K-th key's lower bound and every key
        # at or above it is in), or a bracket narrowed to one key.
        t_phi = nlo.cast[phi_dtype]()
        found = True

    comptime nhalves = 0 if range_digit else (2 if ordered else 1)
    comptime for half in range(nhalves):
        comptime hreg = _phi_bits[phi_dtype]() if half == 0 else 32
        comptime hsig = sig_bits if half == 0 else 32
        comptime hrounds = val_rounds if half == 0 else col_rounds
        comptime for r in range(hrounds):
            comptime rr = (0 if half == 0 else val_rounds) + r
            if not found:
                comptime w_in = _hsel_w_in[_HSEL_TAIL_BITS, r, hreg]()
                comptime w_out = _hsel_w_out[_HSEL_TAIL_BITS, r, hsig, hreg]()
                comptime nbins = 1 << (w_in - w_out)

                # The column half's first round is arithmetic, not a histogram:
                # every column is below `N`, so every `~column` shares its top
                # `32 - bits(N)` bits and the digit is the same for all of them --
                # there is nothing to count, and counting it anyway costs a
                # 4096-bin histogram, a block scan and four barriers. The test is
                # block-uniform, so the block skips together.
                var resolved = False
                comptime if half == 1 and r == 0:
                    resolved = _N <= (1 << w_out)
                if resolved:
                    clo = (UInt32.max >> UInt32(w_out)) << UInt32(w_out)
                    chi = clo + ((UInt32(1) << UInt32(w_out)) - 1)
                else:
                    var z = tid
                    while z < nbins:
                        hist.unsafe_offset(z)[] = 0
                        z += _HSEL_RES_BLOCK
                    # The cheap contract's single-valued question, asked of the
                    # bracket this round is about to split. It rides the histogram's
                    # own sweep, which already visits exactly the bracket's columns
                    # and already ends in a barrier -- so the answer rides along on
                    # registers the sweep has loaded anyway, where asking it
                    # separately cost a sweep of its own.
                    #
                    # Asking it here rather than of the previous round's leftovers
                    # is also what makes it unconditional: whether a bracket is a
                    # plateau is a property of the bracket, and no property of the
                    # row predicts it. A row of continuous scores still ends in a
                    # plateau wherever the float grid is coarser than the
                    # distribution it was sampled from, which at `K` close to `N`
                    # is exactly where the threshold lands.
                    comptime fold_bracket = (
                        not ordered
                    ) and half == 0 and r > 0
                    comptime if fold_bracket:
                        if tid == 0:
                            ctl.unsafe_offset(6)[] = UInt32(0)
                            ctl.unsafe_offset(7)[] = UInt32.max
                    barrier()

                    # Zero-extended to 32 bits and kept there: the block
                    # `Atomic.max`/`.min` below want a 32-bit slot, and
                    # zero-extension preserves the order a narrow `phi` compares
                    # in, so the fold's verdict is the same at either width.
                    var pmax = UInt32(0)
                    var pmin = UInt32.max
                    comptime for v in range(res_vecs):
                        var c0 = tid * _PTOPK_ITEMS + v * res_step
                        comptime for j in range(_PTOPK_ITEMS):
                            var p = ph[v * _PTOPK_ITEMS + j]
                            var rc = ~UInt32(c0 + j)
                            if _hsel_contested[half](
                                p, rc, slo, shi, clo, chi, t_phi
                            ):
                                comptime if fold_bracket:
                                    var pw = p.cast[.uint32]()
                                    if pw > pmax:
                                        pmax = pw
                                    if pw < pmin:
                                        pmin = pw
                                _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                                    ordering=.relaxed
                                ](
                                    hist.unsafe_offset(
                                        _hsel_digit[half, w_out, nbins](p, rc)
                                    ),
                                    UInt32(1),
                                )
                    comptime if fold_bracket:
                        # One atomic per warp, not per thread: a whole block on one
                        # shared address serializes into as many read-modify-writes.
                        var wmax = warp.max(pmax)
                        var wmin = warp.min(pmin)
                        if lane_id() == 0:
                            Atomic[UInt32, scope=BLOCK_SCOPE].max[
                                ordering=.relaxed
                            ](ctl.unsafe_offset(6), wmax)
                            Atomic[UInt32, scope=BLOCK_SCOPE].min[
                                ordering=.relaxed
                            ](ctl.unsafe_offset(7), wmin)
                    barrier()

                    var folded = False
                    comptime if fold_bracket:
                        if ctl.unsafe_offset(6)[] == ctl.unsafe_offset(7)[]:
                            t_phi = ctl.unsafe_offset(6)[].cast[phi_dtype]()
                            found = True
                            folded = True

                    # A plateau bracket has already answered the round, so the
                    # scan, the split and their barriers are skipped rather than
                    # run and discarded. Block-uniform: the verdict comes out of
                    # shared memory.
                    if not folded:
                        comptime if enable_trace:
                            if tid == 0:
                                trace_buf.store(
                                    token * HSEL_TRACE_EVENTS + 1 + 2 * rr,
                                    UInt64(global_perf_counter_ns()),
                                )

                        # Suffix sum and split, as in `_histsel_topk_kernel`. 1024
                        # threads halve the bins per thread, so the scan is half the
                        # work as well.
                        comptime run = max(1, nbins // _HSEL_RES_BLOCK)
                        var top = nbins - 1 - tid * run
                        var local = UInt32(0)
                        if top >= 0:
                            comptime for j in range(run):
                                local += hist.unsafe_offset(top - j)[]
                        var inclusive = _hsel_split_scan[
                            _HSEL_RES_BLOCK, one_barrier_scan
                        ](local, wscan)
                        var exclusive = inclusive - local
                        comptime if enable_trace:
                            comptime if rr == 0:
                                if tid == 0:
                                    trace_buf.store(
                                        token * HSEL_TRACE_EVENTS + 30,
                                        UInt64(global_perf_counter_ns()),
                                    )
                        var uneed = UInt32(need)
                        if exclusive < uneed and uneed <= inclusive:
                            var acc = exclusive
                            var split = top
                            while True:
                                acc += hist.unsafe_offset(split)[]
                                if acc >= uneed:
                                    break
                                split -= 1
                            ctl[] = UInt32(split)
                            ctl.unsafe_offset(1)[] = (
                                acc - hist.unsafe_offset(split)[]
                            )
                            ctl.unsafe_offset(2)[] = acc
                        barrier()

                        comptime if enable_trace:
                            comptime if rr == 0:
                                if tid == 0:
                                    trace_buf.store(
                                        token * HSEL_TRACE_EVENTS + 31,
                                        UInt64(global_perf_counter_ns()),
                                    )

                        comptime if half == 0:
                            slo += Scalar[phi_dtype](Int(ctl[])) << Scalar[
                                phi_dtype
                            ](w_out)
                            shi = slo + (
                                (
                                    Scalar[phi_dtype](1)
                                    << Scalar[phi_dtype](w_out)
                                )
                                - 1
                            )
                        else:
                            clo += UInt32(Int(ctl[])) << UInt32(w_out)
                            chi = clo + ((UInt32(1) << UInt32(w_out)) - 1)
                        # Hand over as soon as the columns at or above the bracket fit
                        # `sel_k`, and from round 0 unlike `_histsel_topk_kernel`: the
                        # append re-tests registers here, so there is no parked list to
                        # wait for.
                        #
                        # `hist` still holds this round's *raw* per-bin counts -- the
                        # split's scan reads them and writes nothing back, unlike the
                        # rank's -- so a bin is occupied exactly when its count is
                        # nonzero. The numbering has to be taken here because round 0
                        # is the only round whose histogram covers every column.
                        comptime if bin_digit and half == 0 and r == 0:
                            comptime orun = nbins // _HSEL_RES_BLOCK
                            var b0 = tid * orun
                            var occ = SIMD[.uint32, orun](0)
                            var nloc = UInt32(0)
                            comptime for j in range(orun):
                                if hist.unsafe_offset(b0 + j)[] > 0:
                                    occ[j] = 1
                                    nloc += 1
                            # Flags only: turning them into dense numbers is a block
                            # scan, and whether the digit will read them is not knowable
                            # until the keys are parked, so the rank does that itself.
                            comptime for j in range(orun):
                                dmap.unsafe_offset(b0 + j)[] = occ[j]
                            nocc = Int(
                                block.sum[
                                    block_size=_HSEL_RES_BLOCK, broadcast=True
                                ](nloc)
                            )

                        # A caller that gave no slack gets the old exact-fit test and
                        # the old code -- see the dispatch for when that is chosen.
                        var msel = _K
                        var fits = Int(ctl.unsafe_offset(2)[]) == need
                        comptime if sel_cap > _PTOPK_TOTAL:
                            msel = _K - need + Int(ctl.unsafe_offset(2)[])
                            fits = msel <= sel_cap
                        if fits:
                            comptime if half == 0:
                                t_phi = slo
                            else:
                                t_rcol = clo
                            m_sel = msel
                            found = True
                        else:
                            need -= Int(ctl.unsafe_offset(1)[])

                        comptime if enable_trace:
                            if tid == 0:
                                trace_buf.store(
                                    token * HSEL_TRACE_EVENTS + 23 + rr,
                                    (
                                        UInt64(
                                            Int(ctl.unsafe_offset(2)[])
                                            - Int(ctl.unsafe_offset(1)[])
                                        )
                                        << UInt64(40)
                                    )
                                    | (
                                        UInt64(ctl.unsafe_offset(2)[])
                                        << UInt64(20)
                                    )
                                    | UInt64(UInt32(need)),
                                )

                        # The next round's zeroing must not race the reads above.
                        barrier()
                    comptime if enable_trace:
                        if tid == 0:
                            trace_buf.store(
                                token * HSEL_TRACE_EVENTS + 2 + 2 * rr,
                                UInt64(global_perf_counter_ns()),
                            )

        comptime if half == 0:
            # `lo` is the bracket's key only where the rounds resolved every
            # bit of it; `_hsel_exact_key` fills the rest from the sign. Both
            # consumers compare for equality -- the column half's `phi == t_phi`
            # and the compaction's plateau test, whose `p > t_phi` would
            # otherwise count the whole plateau as greaters and claim more than
            # `K` output slots.
            if not found:
                comptime pad = _hsel_w_out[
                    _HSEL_TAIL_BITS,
                    val_rounds - 1,
                    sig_bits,
                    _phi_bits[phi_dtype](),
                ]()
                t_phi = _hsel_exact_key[pad](slo)

    comptime if not ordered:
        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 13,
                    UInt64(global_perf_counter_ns()),
                )

        # `t_phi` brackets the K-th largest score, so `phi > t_phi` is in and the
        # plateau at `phi == t_phi` contributes its lowest `K - count(>)` columns
        # -- the same tie-break the packed key gives the ordered path, reached by
        # counting instead of by the column half's rounds.
        #
        # Thread `tid` owns columns `_PTOPK_ITEMS*tid + v*res_step` upward, so
        # within a group the thread index already *is* the column order, and the
        # groups are in column order too: a key's rank among its class is its scan
        # prefix, plus every earlier group's total.
        #
        # Both class counts ride in one word, greaters high and equals low.
        # Neither total can exceed the row width, so at 16 bits apiece the low
        # field cannot carry into the high one.
        #
        # An atomic cursor is cheaper still, and `deterministic=False` is what
        # takes it: see below for what that costs and what it buys.
        comptime if not deterministic:
            # Warp-aggregated cursor claims and no block scan at all. What the
            # block scans buy is an ordering, and this contract reads none: every
            # column above the
            # plateau is selected whatever slot it lands in, and the plateau is
            # cut by arrival rather than by column, so which of its members
            # survive varies between identical runs.
            #
            # That is a real weakening -- a different set of keys is attended, not
            # merely a different arrangement -- and it is why the default is the
            # other way. It exists because it is the contract this kernel is
            # compared against: an implementation that ranks a wide tie plateau on
            # the score alone, and places the survivors by atomic, cannot promise
            # more than this, so matching it is what makes such a comparison
            # like-for-like.
            #
            # The cut needs the count above the plateau, which no thread knows
            # until every greater column has claimed, so the plateau is written
            # after the barrier rather than in the same sweep. One cursor serves
            # both: continuing it past `n_above` numbers the plateau's slots, and
            # a claim at or beyond `K` is simply dropped -- exactly `K - n_above`
            # survive, which is the cut.
            var obase = token * _K
            var emask = SIMD[.uint32, res_vecs](0)
            var ec_all = UInt32(0)
            comptime for v in range(res_vecs):
                var c0 = tid * _PTOPK_ITEMS + v * res_step
                var gmask = UInt32(0)
                var gc = UInt32(0)
                comptime for j in range(_PTOPK_ITEMS):
                    var p = ph[v * _PTOPK_ITEMS + j]
                    if p > t_phi:
                        gmask |= UInt32(1) << UInt32(j)
                        gc += 1
                    elif p == t_phi:
                        emask[v] |= UInt32(1) << UInt32(j)
                        ec_all += 1
                var pre = warp.prefix_sum[exclusive=True](gc)
                var wb = UInt32(0)
                if lane_id() == WARP_SIZE - 1:
                    wb = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                        ordering=.relaxed
                    ](ctl.unsafe_offset(3), pre + gc)
                var gp = Int(warp.shuffle_idx(wb, UInt32(WARP_SIZE - 1)) + pre)
                comptime for j in range(_PTOPK_ITEMS):
                    if (gmask >> UInt32(j)) & UInt32(1) != 0:
                        sink.store(obase + gp, Int32(c0 + j))
                        gp += 1

            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 29,
                        UInt64(global_perf_counter_ns()),
                    )
            barrier()
            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 14,
                        UInt64(global_perf_counter_ns()),
                    )

            var epre = warp.prefix_sum[exclusive=True](ec_all)
            var ewb = UInt32(0)
            if lane_id() == WARP_SIZE - 1:
                ewb = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                    ordering=.relaxed
                ](ctl.unsafe_offset(3), epre + ec_all)
            var ep = Int(warp.shuffle_idx(ewb, UInt32(WARP_SIZE - 1)) + epre)
            comptime for v in range(res_vecs):
                var c0 = tid * _PTOPK_ITEMS + v * res_step
                comptime for j in range(_PTOPK_ITEMS):
                    if (emask[v] >> UInt32(j)) & UInt32(1) != 0:
                        if ep < _K:
                            sink.store(obase + ep, Int32(c0 + j))
                        ep += 1

            comptime if enable_trace:
                if tid == 0:
                    trace_buf.store(
                        token * HSEL_TRACE_EVENTS + 15,
                        UInt64(global_perf_counter_ns()),
                    )
            return

        var gmask = SIMD[.uint32, res_vecs](0)
        var emask = SIMD[.uint32, res_vecs](0)
        var local = SIMD[.uint32, res_vecs](0)
        comptime for v in range(res_vecs):
            var gc = UInt32(0)
            var ec = UInt32(0)
            comptime for j in range(_PTOPK_ITEMS):
                var p = ph[v * _PTOPK_ITEMS + j]
                if p > t_phi:
                    gmask[v] |= UInt32(1) << UInt32(j)
                    gc += 1
                elif p == t_phi:
                    emask[v] |= UInt32(1) << UInt32(j)
                    ec += 1
            local[v] = (gc << UInt32(16)) | ec

        # One block scan for every group: each group's warp totals go to its
        # own region of `wscan`, and a single barrier publishes them all. A
        # scan per group paid a barrier per group, plus one more to publish
        # the group totals; here every warp reduces those totals itself.
        var lane = lane_id()
        var wid = warp_id()
        var inc = SIMD[.uint32, res_vecs](0)
        comptime for v in range(res_vecs):
            inc[v] = warp.prefix_sum(local[v])
            if lane == WARP_SIZE - 1:
                wscan.unsafe_offset(v * wscan_warps + wid)[] = inc[v]

        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 29,
                    UInt64(global_perf_counter_ns()),
                )
        barrier()

        # Every key above the plateau is in, so their count is where the plateau's
        # slots start. Reading it off the scans rather than accumulating it over
        # the rounds is what keeps an early exact fit correct: that exit leaves the
        # bracket possibly holding keys above `t_phi` which no round counted.
        #
        # Each group scanned only itself, so a group's slots start after every
        # earlier group's totals. Accumulating them is what keeps that right at any
        # payload width; getting it wrong overlays an earlier group's slots and
        # writes past the row.
        var pref = SIMD[.uint32, res_vecs](0)
        var g_before = SIMD[.uint32, res_vecs](0)
        var e_before = SIMD[.uint32, res_vecs](0)
        var g_acc = UInt32(0)
        var e_acc = UInt32(0)
        comptime for v in range(res_vecs):
            var mine = UInt32(0)
            if lane < wscan_warps:
                mine = wscan.unsafe_offset(v * wscan_warps + lane)[]
            pref[v] = (
                inc[v]
                - local[v]
                + _warp_sum_u32(mine if lane < wid else UInt32(0))
            )
            var tot = _warp_sum_u32(mine)
            g_before[v] = g_acc
            e_before[v] = e_acc
            g_acc += tot >> UInt32(16)
            e_acc += tot & UInt32(0xFFFF)
        var n_above = Int(g_acc)
        var need_eq = _K - n_above

        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 14,
                    UInt64(global_perf_counter_ns()),
                )

        # Straight to `sink`: a thread's own keys land on consecutive slots,
        # and staging them in shared memory to copy out by slot measured slower
        # than the scatter it avoids.
        var obase = token * _K
        comptime for v in range(res_vecs):
            var c0 = tid * _PTOPK_ITEMS + v * res_step
            var gp = Int(pref[v] >> UInt32(16)) + Int(g_before[v])
            var ep = Int(pref[v] & UInt32(0xFFFF)) + Int(e_before[v])
            comptime for j in range(_PTOPK_ITEMS):
                var out_c = Int32(c0 + j)
                comptime if Tg.tagged:
                    out_c = tg[v * _PTOPK_ITEMS + j]
                var key = ph[v * _PTOPK_ITEMS + j].cast[.uint32]()
                if (gmask[v] >> UInt32(j)) & UInt32(1) != 0:
                    comptime if by_column:
                        sink.store(obase + gp + min(ep, need_eq), out_c)
                    elif Tg.direct:
                        tags.put(obase + gp, out_c, key)
                    else:
                        sink.store(obase + gp, out_c)
                    gp += 1
                elif (emask[v] >> UInt32(j)) & UInt32(1) != 0:
                    if ep < need_eq:
                        comptime if by_column:
                            sink.store(obase + gp + ep, out_c)
                        elif Tg.direct:
                            tags.put(obase + n_above + ep, out_c, key)
                        else:
                            sink.store(obase + n_above + ep, out_c)
                    ep += 1

        comptime if enable_trace:
            if tid == 0:
                trace_buf.store(
                    token * HSEL_TRACE_EVENTS + 15,
                    UInt64(global_perf_counter_ns()),
                )
        return

    comptime for v in range(res_vecs):
        var c0 = tid * _PTOPK_ITEMS + v * res_step
        comptime for j in range(_PTOPK_ITEMS):
            var p = ph[v * _PTOPK_ITEMS + j]
            var rc = ~UInt32(c0 + j)
            # Select-all: as in `_histsel_topk_impl`'s append.
            var take: Bool
            if select_all:
                take = c0 + j < count
            else:
                take = _hsel_selected(p, rc, t_phi, t_rcol)
            if take:
                var pos = Int(
                    Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                        ordering=.relaxed
                    ](ctl.unsafe_offset(3), UInt32(1))
                )
                if pos < sel_cap:
                    sel_k.unsafe_offset(pos)[] = _pack_key(p, rc)

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 13,
                UInt64(global_perf_counter_ns()),
            )

    # The append's atomics have to be visible to the rank's reads.
    barrier()

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 16,
                UInt64(global_perf_counter_ns()),
            )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 17,
                UInt64(global_perf_counter_ns()),
            )

    _hsel_rank_write[
        TraceBufT,
        _HSEL_RES_BLOCK,
        enable_trace,
        _HSEL_RANK_BITS,
        True,
        sel_cap,
        bin_digit,
    ](
        sel_k,
        hist,
        cur,
        wor,
        dmap,
        banchor,
        sink,
        token * _K,
        m_sel,
        _K,
        nocc,
        tid,
        trace_buf,
        token,
    )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 14,
                UInt64(global_perf_counter_ns()),
            )

    comptime if enable_trace:
        if tid == 0:
            trace_buf.store(
                token * HSEL_TRACE_EVENTS + 15,
                UInt64(global_perf_counter_ns()),
            )


@__name(t"split_partial_topk_{in_dtype}")
def _split_partial_kernel[
    in_dtype: DType
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    part_v: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    part_i: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N_dev: Int32,
    slice_len_dev: Int32,
    S_dev: Int32,
):
    """Phase 1 of the split streaming top-k.

    Grid is `rows * S` blocks. Block `b` folds slice `s = b % S` of row
    `r = b // S` (columns `[s*slice_len, min((s+1)*slice_len, N))`) into a
    sorted top-`_TILE` partial written to `part_v`/`part_i` at
    `(r*S + s)*_TILE`. The fold is identical to `_streaming_topk_kernel` but
    restricted to the slice and emitting the full champion (values + indices)
    so phase 2 can merge partials by value.
    """
    var N = Int(N_dev)
    var slice_len = Int(slice_len_dev)
    var S = Int(S_dev)

    var tid = thread_idx.x
    var block = block_idx.x
    var row, slce = divmod(block, S)

    # 16B-aligned so the canonical `e0..e3` accesses below are single 128-bit
    # LDS/STS (the swizzled sort/merge accesses stay scalar).
    var champ_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var champ_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()

    var e0 = tid * 4

    var neg_inf = min_or_neg_inf[.float32]()
    champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        e0, SIMD[.float32, _PTOPK_ITEMS](neg_inf)
    )
    champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
        e0, SIMD[.int32, _PTOPK_ITEMS](Int32(-1))
    )
    barrier()

    var row_base = row * N
    var slice_base = slce * slice_len
    var slice_count = 0
    if slice_base < N:
        slice_count = min(slice_len, N - slice_base)

    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var i0: Int32
    var i1: Int32
    var i2: Int32
    var i3: Int32

    var num_tiles = ceildiv(slice_count, _TILE)

    with PDL():
        for t in range(num_tiles):
            var g = t * _TILE
            var lv, li = _load4_scores(
                in_scores, row_base, slice_base, g + e0, slice_count
            )
            v0 = lv[0]
            v1 = lv[1]
            v2 = lv[2]
            v3 = lv[3]
            i0 = li[0]
            i1 = li[1]
            i2 = li[2]
            i3 = li[3]

            _bitonic_sort_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            # Barrier before reusing `scratch` as the stash: the sort's final
            # swizzled reads alias the canonical write indices (WAR hazard).
            barrier()

            scratch_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            scratch_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

            var mv, mi = _halfclean4(
                champ_v, champ_i, scratch_v, scratch_i, tid
            )
            v0 = mv[0]
            v1 = mv[1]
            v2 = mv[2]
            v3 = mv[3]
            i0 = mi[0]
            i1 = mi[1]
            i2 = mi[2]
            i3 = mi[3]
            barrier()

            _bitonic_merge_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

        var out_base = (row * S + slce) * _TILE
        part_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            out_base + e0,
            champ_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0),
        )
        part_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            out_base + e0,
            champ_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0),
        )


@__name(t"reduce_partials_topk")
def _reduce_partials_kernel(
    in_v: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    in_i: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    out_v: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    out_i: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    count_in_dev: Int32,
    count_out_dev: Int32,
    g_dev: Int32,
):
    """Tree phase-2 round: merge groups of `g` partials in parallel.

    Grid is `rows * count_out` blocks. Block `b` merges the input partials
    `[grp*g, min(grp*g + g, count_in))` of row `r` -- where `r = b // count_out`,
    `grp = b % count_out` -- into a single sorted top-`_TILE` partial written to
    `out_v`/`out_i` at `(r*count_out + grp)*_TILE`. Each input partial is
    already sorted descending, so folding one in is a half-cleaner plus a single
    bitonic merge. Fanning the `S`-way reduction across `rows * count_out` blocks
    (vs one block per row) is what unblocks the low-row decode regime.
    """
    var count_in = Int(count_in_dev)
    var count_out = Int(count_out_dev)
    var g = Int(g_dev)

    var tid = thread_idx.x
    var block = block_idx.x
    var row, grp = divmod(block, count_out)

    # 16B-aligned so the canonical `e0..e3` accesses below are single 128-bit
    # LDS/STS (the swizzled sort/merge accesses stay scalar).
    var champ_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var champ_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()

    var e0 = tid * 4

    var first = grp * g
    var n_parts = min(g, count_in - first)

    # Seed the champion with the group's first partial.
    var base0 = (row * count_in + first) * _TILE
    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var i0: Int32
    var i1: Int32
    var i2: Int32
    var i3: Int32
    with PDL():
        champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            e0,
            in_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                base0 + e0
            ),
        )
        champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            e0,
            in_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                base0 + e0
            ),
        )
        barrier()

        for s in range(1, n_parts):
            var bs = (row * count_in + first + s) * _TILE
            scratch_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0,
                in_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                    bs + e0
                ),
            )
            scratch_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0,
                in_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                    bs + e0
                ),
            )
            barrier()

            var mv, mi = _halfclean4(
                champ_v, champ_i, scratch_v, scratch_i, tid
            )
            v0 = mv[0]
            v1 = mv[1]
            v2 = mv[2]
            v3 = mv[3]
            i0 = mi[0]
            i1 = mi[1]
            i2 = mi[2]
            i3 = mi[3]
            # Finish champion/scratch reads before the merge overwrites scratch.
            barrier()

            _bitonic_merge_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

        var out_base = (row * count_out + grp) * _TILE
        out_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            out_base + e0,
            champ_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0),
        )
        out_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            out_base + e0,
            champ_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](e0),
        )


@__name(t"merge_partials_topk")
def _merge_partials_kernel(
    part_v: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    part_i: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    count_dev: Int32,
    K_dev: Int32,
):
    """Final round of the split streaming top-k (one block per row).

    Merges the `count` sorted top-`_TILE` partials of row `block_idx.x` into the
    final top-`K`. Each partial is already sorted descending, so folding one in
    is a half-cleaner (element-wise max against the reversed champion) followed
    by a single bitonic merge — no per-partial full sort. `count` is either the
    phase-1 split factor `S` (no tree reduction) or the residual partial count
    after `_reduce_partials_kernel` rounds.
    """
    var count = Int(count_dev)
    var K = Int(K_dev)

    var tid = thread_idx.x
    var row = block_idx.x

    # 16B-aligned so the canonical `e0..e3` accesses below are single 128-bit
    # LDS/STS (the swizzled sort/merge accesses stay scalar).
    var champ_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var champ_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_v = unsafe_stack_allocation[
        _TILE,
        Float32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()
    var scratch_i = unsafe_stack_allocation[
        _TILE,
        Int32,
        alignment=_V4_ALIGN,
        address_space=.shared,
    ]()

    var e0 = tid * 4
    var e1 = tid * 4 + 1
    var e2 = tid * 4 + 2
    var e3 = tid * 4 + 3

    # Seed the champion with partial 0.
    var base0 = (row * count) * _TILE
    var v0: Float32
    var v1: Float32
    var v2: Float32
    var v3: Float32
    var i0: Int32
    var i1: Int32
    var i2: Int32
    var i3: Int32
    with PDL():
        champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            e0,
            part_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                base0 + e0
            ),
        )
        champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
            e0,
            part_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                base0 + e0
            ),
        )
        barrier()

        for s in range(1, count):
            var bs = (row * count + s) * _TILE
            scratch_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0,
                part_v.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                    bs + e0
                ),
            )
            scratch_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0,
                part_i.unsafe_load[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                    bs + e0
                ),
            )
            barrier()

            var mv, mi = _halfclean4(
                champ_v, champ_i, scratch_v, scratch_i, tid
            )
            v0 = mv[0]
            v1 = mv[1]
            v2 = mv[2]
            v3 = mv[3]
            i0 = mi[0]
            i1 = mi[1]
            i2 = mi[2]
            i3 = mi[3]
            # Finish champion/scratch reads before the merge overwrites scratch.
            barrier()

            _bitonic_merge_desc(
                v0, v1, v2, v3, i0, i1, i2, i3, scratch_v, scratch_i, tid
            )

            champ_v.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.float32, _PTOPK_ITEMS](v0, v1, v2, v3)
            )
            champ_i.unsafe_store[width=_PTOPK_ITEMS, alignment=_V4_ALIGN](
                e0, SIMD[.int32, _PTOPK_ITEMS](i0, i1, i2, i3)
            )
            barrier()

        var _K = Int(K)
        var base = row * _K
        var out_i = champ_i.unsafe_load[
            width=_PTOPK_ITEMS, alignment=_V4_ALIGN
        ](e0)
        if e0 < _K:
            out_idxs.unsafe_offset(base + e0)[] = out_i[0]
        if e1 < _K:
            out_idxs.unsafe_offset(base + e1)[] = out_i[1]
        if e2 < _K:
            out_idxs.unsafe_offset(base + e2)[] = out_i[2]
        if e3 < _K:
            out_idxs.unsafe_offset(base + e3)[] = out_i[3]


# ===----------------------------------------------------------------------=== #
# Row-split select (AMD): rows that under-fill the GPU
# ===----------------------------------------------------------------------=== #
#
# One block per row leaves a decode batch's handful of rows each scanned by one
# CU, at that CU's in-flight cap. The split cuts each row's live columns into
# slices, selects every slice's top `K` on its own block, and selects the row's
# top `K` from the concatenated candidates.
#
# The result is the single-block select's SET, ties included, with no column
# lookup in the merge: a slice emits its greaters and then its plateau, each in
# column order, so candidates with EQUAL scores sit in column order, and slices
# concatenate in column order. A candidate's position is therefore a valid
# tie-break for the merge's key, and the merge is the unmodified select over a
# contiguous score row.

# Rows past the widest resident payload, where the select would otherwise
# stream the whole row through one block.
comptime _HSPLIT_MIN_N: Int = _HSEL_RES_MAX_WIDE + 1

# Longest slice a resident block may take.
comptime _HSPLIT_SLICE_MAX: Int = _HSEL_RES_MAX_WIDE


@inline(.always)
def _hsplit_range_digit[in_dtype: DType]() -> Bool:
    """Whether the split's selects take the range digit: where every bit of the
    `phi` payload is significant, which is f32. A bf16 score fills only the top
    16, and its own rounds already resolve those in two."""
    return (
        _hsel_sig_bits[in_dtype]() == _phi_bits[_hsel_phi_dtype[in_dtype]()]()
    )


@inline(.always)
def _hsplit_slices(count: Int, slice_len: Int, max_slices: Int) -> Int:
    """Slices a row of `count` live columns is cut into.

    Both launches derive it from the row's own bound, so a row much shorter
    than the capture-frozen `N` merges only the candidates it has. `max_slices`
    always admits the resident floor: `_hsplit_plan` refuses any `N` whose
    floor exceeds the grid it sizes.
    """
    return max(
        1,
        min(
            max_slices,
            max(ceildiv(count, slice_len), ceildiv(count, _HSPLIT_SLICE_MAX)),
        ),
    )


@inline(.always)
def _hsplit_edge(count: Int, slices: Int, s: Int) -> Int:
    """First column of slice `s`, and `count` for `s == slices`.

    Every slice but the last is one length, rounded up to a 16 B column
    multiple so each slice's loads stay vector-aligned; the last takes what is
    left, possibly nothing. No slice is longer than `ceil(count / slices)`
    rounded up, so `_HSPLIT_SLICE_MAX` columns per slice is the exact floor.
    """
    var step = align_up(ceildiv(count, slices), _PTOPK_ITEMS)
    return min(count, s * step)


struct _SplitCandSink[in_dtype: DType](TopkSink):
    """Writes a slice's selections as row columns plus their scores."""

    var cols: MutPointer[Int32, MutUnsafeUntrackedOrigin]
    """Candidate columns, `[rows * slices, K]`."""
    var scores: MutPointer[Scalar[Self.in_dtype], MutUnsafeUntrackedOrigin]
    """Candidate scores, laid out as `cols`."""
    var src: ImmPointer[Scalar[Self.in_dtype], ImmUnsafeUntrackedOrigin]
    """The slice's first score."""
    var col0: Int32
    """The slice's first column."""

    @inline(.always)
    def __init__(
        out self,
        cols: MutPointer[Int32, _],
        scores: MutPointer[Scalar[Self.in_dtype], _],
        src: ImmPointer[Scalar[Self.in_dtype], _],
        col0: Int,
    ):
        """Wraps the candidate buffers for one slice.

        Args:
            cols: Candidate columns.
            scores: Candidate scores.
            src: The slice's first score.
            col0: The slice's first column.
        """
        self.cols = cols.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.scores = scores.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        self.src = src.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        self.col0 = Int32(col0)

    @inline(.always)
    def store(self, idx: Int, col: Int32):
        """Writes candidate `idx`; a `-1` slot takes the never-selected pad.

        Args:
            idx: Flat candidate slot.
            col: Slice-local column, or `-1`.
        """
        if col >= 0:
            self.cols.unsafe_offset(idx)[] = col + self.col0
            self.scores.unsafe_offset(idx)[] = self.src.unsafe_offset(
                Int(col)
            )[]
        else:
            self.cols.unsafe_offset(idx)[] = -1
            self.scores.unsafe_offset(idx)[] = bitcast[Self.in_dtype, 1](
                _score_pad[Self.in_dtype, 1]()
            )[0]


struct _SplitMergeSink[Inner: TopkSink](TopkSink):
    """Maps a merge's candidate positions back to row columns."""

    var cols: ImmPointer[Int32, ImmUnsafeUntrackedOrigin]
    """The row's candidate columns."""
    var inner: Self.Inner
    """The row's output sink."""

    @inline(.always)
    def __init__(out self, cols: ImmPointer[Int32, _], inner: Self.Inner):
        """Wraps a row's candidate columns and its output sink.

        Args:
            cols: The row's candidate columns.
            inner: The row's output sink.
        """
        self.cols = cols.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        self.inner = inner

    @inline(.always)
    def store(self, idx: Int, col: Int32):
        """Writes the column at candidate position `col` to slot `idx`.

        A merge holds at least `K` candidates, so it never pads and `col` is
        always a position.

        Args:
            idx: Flat output slot.
            col: Candidate position.
        """
        self.inner.store(idx, self.cols.unsafe_offset(Int(col))[])


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(_HSEL_RES_BLOCK)
    ),
)
@__name(t"histsel_split_slice_{in_dtype}")
def _hsplit_slice_kernel[
    in_dtype: DType, RB: RowBound
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    cand_cols: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    cand_scores: MutPointer[Scalar[in_dtype], MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    slices: Int32,
    slice_len: Int32,
    row_bounds: RB,
):
    """Phase 1: block `r * slices + s` selects slice `s` of row `r`."""
    with PDL():
        var r = block_idx.x // Int(slices)
        var s = block_idx.x % Int(slices)
        var bound, _ = row_bounds.row(r, out_idxs)
        var count = min(Int(N), max(0, bound))
        # A row with fewer live columns than `K` takes them all, which the
        # merge writes without reading a candidate.
        if count < Int(K):
            return
        var ns = _hsplit_slices(count, Int(slice_len), Int(slices))
        if s >= ns:
            return
        var c0 = _hsplit_edge(count, ns, s)
        var row = r * Int(N) + c0
        var csink = _SplitCandSink(
            cand_cols, cand_scores, in_scores.unsafe_offset(row), c0
        )
        var c1 = _hsplit_edge(count, ns, s + 1)
        comptime if in_dtype == .float32:
            # The scores go out from the select's own registers rather than
            # re-read from the row behind each column.
            _histsel_resident_impl[
                NullTrace,
                sel_cap=_PTOPK_TOTAL,
                ordered=False,
                deterministic=True,
                res_vecs=_HSEL_RES_VECS_WIDE,
                range_digit=_hsplit_range_digit[in_dtype](),
            ](
                in_scores,
                csink,
                N,
                K,
                c1 - c0,
                row,
                NullTrace(),
                _ScoredOut(
                    cand_cols,
                    cand_scores.unsafe_bitcast[Float32](),
                    c0,
                ),
            )
        else:
            _histsel_resident_impl[
                NullTrace,
                sel_cap=_PTOPK_TOTAL,
                ordered=False,
                deterministic=True,
                res_vecs=_HSEL_RES_VECS_WIDE,
                range_digit=_hsplit_range_digit[in_dtype](),
            ](
                in_scores,
                csink,
                N,
                K,
                c1 - c0,
                row,
                NullTrace(),
                _ColumnOut(),
            )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(_HSEL_RES_BLOCK)
    ),
)
@__name(t"histsel_split_merge_{in_dtype}")
def _hsplit_merge_kernel[
    in_dtype: DType, RB: RowBound, resident: Bool
](
    cand_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    cand_cols: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    slices: Int32,
    slice_len: Int32,
    row_bounds: RB,
):
    """Phase 2: block `r` selects row `r`'s top `K` from its candidates.

    `resident` holds the candidates in registers; the streaming select takes
    candidate rows too wide for that. Both keep the set exact: the resident
    select cuts the plateau by position, the streaming one by its column-half
    rounds, and position is column order on a plateau.
    """
    comptime nthreads = _HSEL_RES_BLOCK if resident else _PTOPK_BLOCK
    with PDL():
        var r = block_idx.x
        var _K = Int(K)
        var bound, sink = row_bounds.row(r, out_idxs)
        var count = min(Int(N), max(0, bound))
        if count < _K:
            var q = thread_idx.x
            while q < _K:
                sink.store(r * _K + q, Int32(q) if q < count else Int32(-1))
                q += nthreads
            return
        var stride = Int(slices) * _K
        var live = _hsplit_slices(count, Int(slice_len), Int(slices)) * _K
        comptime if resident:
            # Candidate columns ride in registers next to their scores, so
            # the write needs no `cand_cols[position]` load per output.
            _histsel_resident_impl[
                NullTrace,
                sel_cap=_PTOPK_TOTAL,
                ordered=False,
                deterministic=True,
                res_vecs=_HSEL_RES_VECS_WIDE,
                range_digit=_hsplit_range_digit[in_dtype](),
            ](
                cand_scores,
                sink,
                Int32(stride),
                K,
                live,
                r * stride,
                NullTrace(),
                _TagOut(cand_cols),
            )
        else:
            var msink = _SplitMergeSink(
                cand_cols.unsafe_offset(r * stride), sink
            )
            _histsel_topk_impl[
                NullTrace,
                prefetch=True,
                tail_bits=_HSEL_TAIL_BITS,
                ordered=False,
                deterministic=False,
            ](cand_scores, msink, Int32(stride), K, live, NullTrace())


def _hsplit_plan(rows: Int, N: Int, K: Int, cu_count: Int) -> Tuple[Int, Int]:
    """The split's `(slices, slice_len)` for a launch; `slices < 2` is none.

    Phase 1 reads about `N / slices` columns per block and the merge
    `slices * K`, so the critical path is shortest near `slices = sqrt(N / K)`.
    The grid is capped at one block per CU, and a shape whose slices cannot
    stay within the resident width under that cap is not split.
    """
    if rows <= 0 or N < _HSPLIT_MIN_N or K <= 0:
        return (0, 0)
    var slice_len = max(Int(sqrt(Float64(N) * Float64(K))), K)
    var floor = ceildiv(N, _HSPLIT_SLICE_MAX)
    var slices = min(cu_count // rows, max(ceildiv(N, slice_len), floor))
    if slices < floor:
        return (0, 0)
    return (slices, slice_len)


def _histsel_split_topk[
    in_dtype: DType, //, RB: RowBound
](
    ctx: DeviceContext,
    in_scores: ImmPointer[Scalar[in_dtype], _],
    out_idxs: MutPointer[Int32, _],
    cand_cols: MutPointer[Int32, _],
    cand_scores: MutPointer[Scalar[in_dtype], _],
    N: Int,
    K: Int,
    rows: Int,
    row_bounds: RB,
    slices: Int,
    slice_len: Int,
) raises:
    """Enqueues the two-launch row-split select.

    `cand_cols` and `cand_scores` hold `rows * slices * K` entries each.
    """
    var scores_k = in_scores.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_k = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var cols_k = cand_cols.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var cscores_k = cand_scores.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    ctx.enqueue_function[_hsplit_slice_kernel[in_dtype, RB]](
        scores_k,
        out_k,
        cols_k,
        cscores_k,
        Int32(N),
        Int32(K),
        Int32(slices),
        Int32(slice_len),
        row_bounds,
        execution_config=pdl_launch_config(
            grid_dim=rows * slices,
            block_dim=_HSEL_RES_BLOCK,
            pdl_level=PDLLevel.ON,
        ),
    )
    var c_scores = cand_scores.as_imm().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var c_cols = cand_cols.as_imm().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    if slices * K <= _HSEL_RES_MAX_WIDE:
        ctx.enqueue_function[_hsplit_merge_kernel[in_dtype, RB, True]](
            c_scores,
            c_cols,
            out_k,
            Int32(N),
            Int32(K),
            Int32(slices),
            Int32(slice_len),
            row_bounds,
            execution_config=pdl_launch_config(
                grid_dim=rows,
                block_dim=_HSEL_RES_BLOCK,
                pdl_level=PDLLevel.ON,
            ),
        )
        return
    ctx.enqueue_function[_hsplit_merge_kernel[in_dtype, RB, False]](
        c_scores,
        c_cols,
        out_k,
        Int32(N),
        Int32(K),
        Int32(slices),
        Int32(slice_len),
        row_bounds,
        execution_config=pdl_launch_config(
            grid_dim=rows,
            block_dim=_PTOPK_BLOCK,
            shared_mem_bytes=_HSEL_SMEM_BYTES,
            pdl_level=PDLLevel.ON,
        ),
    )


# ===----------------------------------------------------------------------=== #
# Host launcher
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _assert_scores_16b_aligned[
    in_dtype: DType, //
](in_scores: ImmPointer[Scalar[in_dtype], _], N: Int, total_seq_len: Int,):
    # `N == 0` is reachable -- a `kpool` batch of empty caches sizes the score
    # matrix at zero columns -- and a zero-byte allocation has no alignment.
    debug_assert(
        N == 0
        or total_seq_len == 0
        or in_scores.is_aligned_to[.of_bytes[16]()](),
        (
            "topk_bitonic reads scores as 16 B vectors from a row base; the"
            " buffer must be 16 B aligned. Device allocations are, an offset"
            " pointer may not be"
        ),
    )


def persistent_topk_block[
    in_dtype: DType,
    //,
    RB: RowBound = RowBoundsPtr,
    tiebreak: Bool = False,
    by_column: Bool = False,
](
    ctx: DeviceContext,
    in_scores: ImmPointer[Scalar[in_dtype], _],
    out_idxs: MutPointer[Int32, _],
    N: Int,
    K: Int,
    total_seq_len: Int,
    row_bounds: Optional[RB] = None,
) raises:
    """Launch block-wide bitonic top-k for `total_seq_len` score rows.

    For `N ≤ PERSISTENT_TOPK_MAX_N` (= 2048) a single block sorts the whole row.
    For `N > PERSISTENT_TOPK_MAX_N` a streaming variant folds `_TILE`-wide tiles
    into a running top-`_TILE` champion; this requires `K ≤ PERSISTENT_TOPK_MAX_N`
    (the champion width).  Call sites needing `K > PERSISTENT_TOPK_MAX_N` must
    use `topk_gpu`.

    Each row of `N` scores yields the `K` highest-scoring column indices
    (as int32) in descending score order in `out_idxs`.

    Scores are read as `in_dtype`, f32 or bf16, and widened exactly on the way
    in (see `_widen_scores`); everything below the load -- the keys, the digit
    widths, the comparators, the champion buffers -- is f32 either way. The read
    width is therefore a bandwidth decision, not a numerical one: whichever
    dtype filled the buffer decided the scores' precision, and this selects the
    K largest of exactly the values it is handed.

    `in_scores` must be at least 16 B aligned -- every device allocator satisfies
    this, but an offset pointer need not. The row stride `N` should be a multiple
    of `_elems_per_16b[in_dtype]()` (4 at f32, 8 at bf16) or rows whose base
    misses it fall to the scalar path; `mla_index_fp8` pads its score stride for
    exactly this reason. Unaligned strides stay correct, only slower.

    Parameters:
        in_dtype: Element type of the score buffer, f32 or bf16 (inferred).
        RB: Type of `row_bounds`; see `RowBound`.
        tiebreak: Whether the single-block sort orders tied scores by
            ascending column, which is the ranked select's slot order
            (defaults to `False`). Without it the sort network decides.
        by_column: Whether the `K` selected columns are written in ascending
            column order instead of descending score (defaults to `False`).
            Only the single-block sort takes it.

    Args:
        ctx: Device context.
        in_scores: Flat score buffer `[total_seq_len × N]` row-major.
        out_idxs: Output buffer `[total_seq_len × K]` row-major (int32).
        N: Score columns per token (the row stride).
        K: Top-k count per token, at most PERSISTENT_TOPK_MAX_N. It may
            exceed `N`; slots past a row's live columns are `-1`.
        total_seq_len: Number of rows (one block per row).
        row_bounds: Optional per-row live-column counts (`RowBoundsPtr` over
            a `[total_seq_len]` int32 buffer, or any `RowBound`). When set, row
            `r` reads only its first `row_bounds(r)` columns;
            columns past the bound are never selected, never read (they may be
            uninitialized), and pad the output with `-1`. Scan cost tracks the
            real row lengths. Only supported for `N ≤ PERSISTENT_TOPK_MAX_N`
            here; wider rows go through `persistent_topk_block_split`.
    """
    _assert_scores_16b_aligned(in_scores, N, total_seq_len)
    var scores_k = in_scores.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_k = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    if N <= PERSISTENT_TOPK_MAX_N:
        if case .some(row_bounds) = row_bounds:
            ctx.enqueue_function[
                _persistent_topk_2048_bounded_kernel[
                    in_dtype, RB, tiebreak=tiebreak, by_column=by_column
                ]
            ](
                scores_k,
                out_k,
                Int32(N),
                Int32(K),
                row_bounds,
                execution_config=pdl_launch_config(
                    grid_dim=total_seq_len,
                    block_dim=_PTOPK_BLOCK,
                    pdl_level=PDLLevel.ON,
                ),
            )
        else:
            ctx.enqueue_function[
                _persistent_topk_2048_kernel[
                    in_dtype, tiebreak=tiebreak, by_column=by_column
                ]
            ](
                scores_k,
                out_k,
                Int32(N),
                Int32(K),
                execution_config=pdl_launch_config(
                    grid_dim=total_seq_len,
                    block_dim=_PTOPK_BLOCK,
                    pdl_level=PDLLevel.ON,
                ),
            )
    else:
        if row_bounds:
            raise Error(
                String(
                    t"row_bounds is not supported on the streaming top-k path;"
                    t" use persistent_topk_block_split for N >"
                    t" {PERSISTENT_TOPK_MAX_N}"
                )
            )
        ctx.enqueue_function[_streaming_topk_kernel[in_dtype]](
            scores_k,
            out_k,
            Int32(N),
            Int32(K),
            execution_config=pdl_launch_config(
                grid_dim=total_seq_len,
                block_dim=_PTOPK_BLOCK,
                pdl_level=PDLLevel.ON,
            ),
        )


@inline(.always)
def _choose_split_factor(rows: Int, num_tiles: Int, sm_count: Int) -> Int:
    """Pick the N-split factor `S` for the streaming top-k.

    Returns 1 (no split) when the rows already fill the GPU (splitting would
    only add merge overhead without new parallelism) or there is a single tile
    to fold. Otherwise splits as finely as the block budget allows: each of the
    `rows*S` phase-1 blocks then folds ~one tile (the cheapest phase 1), and the
    tree phase-2 reduces the resulting `S` partials in parallel so a large `S`
    is affordable. `S` is capped so `rows*S` stays within ~a couple of waves
    (`2*sm_count`); beyond that phase-1 blocks just serialize on the SMs.
    """
    if num_tiles <= 1 or rows >= sm_count:
        return 1
    var S = min(num_tiles, max(2, ceildiv(2 * sm_count, rows)))
    if S < 2:
        return 1
    return S


def topk_det_cluster_route[
    in_dtype: DType, *, ordered: Bool, deterministic: Bool
](ctx: DeviceContext, N: Int, K: Int, total_seq_len: Int, bounded: Bool) -> Int:
    """The cluster size at which `persistent_topk_block_split` hands these
    rows to the deterministic cluster top-k, or 0 where it keeps its other
    kernels.

    The dispatch decides by calling this, so a test that asserts on it
    asserts on the route itself. The cluster kernel takes the rows the ranked
    streaming select would otherwise take under `ordered=False,
    deterministic=True`: bounded bf16 rows past the widest resident row, and
    only where every row gets a cluster of at least two CTAs in one wave
    (`topk_cluster_det_cluster_size`), which also keeps the rows below the
    SM count. At one CTA a long row is slower than the ranked select.

    Every row the route takes is written in ascending column order, which
    skips the ranking the ranked select's slot order needs. That is the one
    slot order of this contract on every route, so the rows that keep the
    other kernels get it too. `ordered=True` never takes the route, so its
    slots stay ranked.

    Parameters:
        in_dtype: Element type of the score buffer.
        ordered: The launch's `ordered` contract.
        deterministic: The launch's `deterministic` contract.

    Args:
        ctx: Device context.
        N: Score columns per row (the row stride).
        K: Top-k count per row.
        total_seq_len: Number of rows.
        bounded: Whether the launch passes per-row bounds.

    Returns:
        The cluster size, or 0.
    """
    comptime if (
        ctx.target._is_sm_9x_or_newer()
        and not ctx.target._is_sm_120x_or_newer()
    ):
        comptime if (
            (not ordered) and deterministic and in_dtype == DType.bfloat16
        ):
            from nn.attention.gpu.nvidia.topk_cluster_det import (
                topk_cluster_det_cluster_size,
            )

            var cs = topk_cluster_det_cluster_size[ctx.default_device_info](
                total_seq_len
            )
            if (
                bounded
                and N > _HSEL_RES_MAX_WIDE
                and N % _elems_per_16b[in_dtype]() == 0
                and K <= PERSISTENT_TOPK_MAX_N
                and cs >= 2
            ):
                return cs
    return 0


# ===----------------------------------------------------------------------=== #
# Apple GPUs
# ===----------------------------------------------------------------------=== #

# Metal gives a threadgroup 32 KB of static threadgroup memory and no dynamic
# allocation, so none of the selects above fit: the candidate list alone is
# 128 KB. This select spends 19 KB -- the 2048-key sort buffer, a digit
# histogram, and the scan scratch -- and re-reads the row once per digit
# instead of parking candidates.
comptime _APPLE_TOPK_BLOCK: Int = 512
comptime _APPLE_TOPK_DIGIT_BITS: Int = 8
comptime _APPLE_TOPK_BINS: Int = 1 << _APPLE_TOPK_DIGIT_BITS


@inline(.always)
def _apple_topk_impl[
    in_dtype: DType, S: TopkSink, //, by_column: Bool = False
](
    in_scores: ImmPointer[Scalar[in_dtype], _],
    sink: S,
    N: Int,
    K: Int,
    count: Int,
):
    """Top-K of the first `count` columns of the row, one block per row.

    Writes the ranked contract: descending `_phi`, ties by ascending column,
    `-1` past the live columns. Four 8-bit radix rounds find the K-th largest
    `_phi`; a pass then gathers the columns above it and the first columns
    equal to it, and a bitonic sort in threadgroup memory ranks them. With
    `by_column` the same columns are written in ascending column order: the
    sort key is the column itself.
    """
    comptime block = _APPLE_TOPK_BLOCK
    var tid = thread_idx.x
    var row = block_idx.x * N

    var keys = unsafe_stack_allocation[
        _PTOPK_TOTAL, UInt64, address_space=.shared
    ]()
    var hist = unsafe_stack_allocation[
        _APPLE_TOPK_BINS, UInt32, address_space=.shared
    ]()
    var flags = unsafe_stack_allocation[block, UInt32, address_space=.shared]()
    # [0] the threshold's digits so far, [1] columns still to place at it,
    # [2] append cursor for columns above it, [3] columns at it seen so far.
    var ctl = unsafe_stack_allocation[4, UInt32, address_space=.shared]()

    var k_eff = min(K, count)
    if tid == 0:
        ctl[] = 0
        ctl.unsafe_offset(1)[] = UInt32(k_eff)
        ctl.unsafe_offset(2)[] = 0
        ctl.unsafe_offset(3)[] = 0
    # Keys are stored complemented so an ascending sort ranks descending, and
    # an unfilled slot stays the maximum, which sorts last.
    for i in range(tid, _PTOPK_TOTAL, block):
        keys.unsafe_offset(i)[] = UInt64.max
    barrier()

    if k_eff > 0:
        for round in range(32 // _APPLE_TOPK_DIGIT_BITS):
            var shift = UInt64(32 - _APPLE_TOPK_DIGIT_BITS * (round + 1))
            var prefix = UInt64(ctl[])
            for b in range(tid, _APPLE_TOPK_BINS, block):
                hist.unsafe_offset(b)[] = 0
            barrier()
            for c in range(tid, count, block):
                var phi = UInt64(
                    _phi(
                        _widen_score[in_dtype](
                            in_scores.unsafe_offset(row + c)[]
                        )
                    )
                )
                if (phi >> (shift + UInt64(_APPLE_TOPK_DIGIT_BITS))) == prefix:
                    _ = Atomic[UInt32].fetch_add[ordering=.relaxed](
                        hist.unsafe_offset(
                            Int((phi >> shift) & UInt64(_APPLE_TOPK_BINS - 1))
                        ),
                        UInt32(1),
                    )
            barrier()
            if tid == 0:
                var remaining = ctl.unsafe_offset(1)[]
                var digit = _APPLE_TOPK_BINS - 1
                while hist.unsafe_offset(digit)[] < remaining:
                    remaining -= hist.unsafe_offset(digit)[]
                    digit -= 1
                ctl[] = (ctl[] << UInt32(_APPLE_TOPK_DIGIT_BITS)) | UInt32(
                    digit
                )
                ctl.unsafe_offset(1)[] = remaining
            barrier()

        var threshold = ctl[]
        var at_threshold = Int(ctl.unsafe_offset(1)[])
        var above = k_eff - at_threshold
        for base in range(0, count, block):
            var c = base + tid
            var phi = UInt32(0)
            var live = c < count
            if live:
                phi = _phi(
                    _widen_score[in_dtype](in_scores.unsafe_offset(row + c)[])
                )
            var is_above = live and phi > threshold
            var is_at = live and phi == threshold
            var key = ~(
                (UInt64(phi) << 32) | UInt64(UInt32(0xFFFFFFFF) - UInt32(c))
            )
            comptime if by_column:
                key = UInt64(c)
            if is_above:
                var pos = Atomic[UInt32].fetch_add[ordering=.relaxed](
                    ctl.unsafe_offset(2), UInt32(1)
                )
                keys.unsafe_offset(Int(pos))[] = key
            # Inclusive scan of the at-threshold flags: the first
            # `at_threshold` of them in column order are kept.
            flags.unsafe_offset(tid)[] = UInt32(1) if is_at else UInt32(0)
            var offset = 1
            while offset < block:
                barrier()
                var left = UInt32(0)
                if tid >= offset:
                    left = flags.unsafe_offset(tid - offset)[]
                barrier()
                flags.unsafe_offset(tid)[] += left
                offset <<= 1
            barrier()
            if is_at:
                var rank = (
                    Int(ctl.unsafe_offset(3)[] + flags.unsafe_offset(tid)[]) - 1
                )
                if rank < at_threshold:
                    keys.unsafe_offset(above + rank)[] = key
            barrier()
            if tid == 0:
                ctl.unsafe_offset(3)[] += flags.unsafe_offset(block - 1)[]
            barrier()

    var stage = 2
    while stage <= _PTOPK_TOTAL:
        var span = stage >> 1
        while span > 0:
            barrier()
            for p in range(tid, _PTOPK_TOTAL // 2, block):
                var i = ((p & ~(span - 1)) << 1) | (p & (span - 1))
                var j = i + span
                var ascending = (i & stage) == 0
                if (
                    keys.unsafe_offset(i)[] > keys.unsafe_offset(j)[]
                ) == ascending:
                    var t = keys.unsafe_offset(i)[]
                    keys.unsafe_offset(i)[] = keys.unsafe_offset(j)[]
                    keys.unsafe_offset(j)[] = t
            span >>= 1
        stage <<= 1
    barrier()

    for s in range(tid, K, block):
        var key = ~keys.unsafe_offset(s)[]
        var col = Int32(-1)
        if keys.unsafe_offset(s)[] != UInt64.max:
            comptime if by_column:
                col = Int32(keys.unsafe_offset(s)[])
            else:
                col = Int32(UInt32(0xFFFFFFFF) - UInt32(key & 0xFFFFFFFF))
        sink.store(block_idx.x * K + s, col)


def _apple_topk_kernel[
    in_dtype: DType, by_column: Bool = False
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
):
    """`_apple_topk_impl` over the full row width `N`."""
    _apple_topk_impl[by_column](
        in_scores, PlainSink(out_idxs), Int(N), Int(K), Int(N)
    )


def _apple_topk_bounded_kernel[
    in_dtype: DType, RB: RowBound, by_column: Bool = False
](
    in_scores: ImmPointer[Scalar[in_dtype], ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    row_bounds: RB,
):
    """`_apple_topk_impl` over the first `row_bounds(row)` columns."""
    var bound, sink = row_bounds.row(block_idx.x, out_idxs)
    _apple_topk_impl[by_column](
        in_scores, sink, Int(N), Int(K), min(Int(N), max(0, bound))
    )


def _apple_topk_launch[
    in_dtype: DType, //, RB: RowBound, by_column: Bool = False
](
    ctx: DeviceContext,
    in_scores: ImmPointer[Scalar[in_dtype], _],
    out_idxs: MutPointer[Int32, _],
    N: Int,
    K: Int,
    total_seq_len: Int,
    row_bounds: Optional[RB],
) raises:
    var scores_k = in_scores.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_k = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    if total_seq_len == 0:
        return
    if K > _PTOPK_TOTAL:
        raise Error(
            String(t"Apple top-k supports K <= {_PTOPK_TOTAL}, got K = {K}")
        )
    if case .some(rb) = row_bounds:
        ctx.enqueue_function[
            _apple_topk_bounded_kernel[in_dtype, RB, by_column]
        ](
            scores_k,
            out_k,
            Int32(N),
            Int32(K),
            rb,
            grid_dim=total_seq_len,
            block_dim=_APPLE_TOPK_BLOCK,
        )
    else:
        ctx.enqueue_function[_apple_topk_kernel[in_dtype, by_column]](
            scores_k,
            out_k,
            Int32(N),
            Int32(K),
            grid_dim=total_seq_len,
            block_dim=_APPLE_TOPK_BLOCK,
        )


def _persistent_topk_block_split[
    in_dtype: DType,
    //,
    ordered: Bool = False,
    deterministic: Bool = True,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    scan_items: Int = _hsel_prefetch_scan_items[in_dtype, phi_dtype](),
    RB: RowBound = RowBoundsPtr,
](
    ctx: DeviceContext,
    in_scores: ImmPointer[Scalar[in_dtype], _],
    out_idxs: MutPointer[Int32, _],
    N: Int,
    K: Int,
    total_seq_len: Int,
    row_bounds: Optional[RB] = None,
) raises:
    """Launch bitonic top-k, splitting the N dimension when rows under-fill GPU.

    Same contract and output as `persistent_topk_block`. When the row count is
    small relative to the SM count and `N` spans many tiles (the long-context
    decode regime — a handful of blocks would otherwise each fold the whole row
    serially), the streaming fold is split across `rows * S` blocks (phase 1),
    each producing a sorted top-`_TILE` partial, then merged per row (phase 2).
    All other shapes fall back to `persistent_topk_block` unchanged.

    On SM90+ targets (SM12x excluded), up to as many rows as clusters of two
    keep resident in one wave (`_ctopk_max_rows`) instead take the
    cluster-cooperative kernel
    (`nn/attention/gpu/nvidia/topk_cluster.mojo`), which spreads each row over
    a thread-block cluster — and only under the
    `ordered=False, deterministic=False` contract, which is all that kernel
    promises. Under `ordered=False, deterministic=True`, bounded bf16 rows
    past the widest resident row, few enough that each gets a cluster of at
    least two CTAs, take `nn/attention/gpu/nvidia/topk_cluster_det.mojo`
    instead (`topk_det_cluster_route`). It selects the same `K` columns as the
    ranked select it replaces, including ties, but writes them in ascending
    column order, which is the slot order of every route under that
    contract: the single-block sort, the register-resident select and the
    streaming select write it too, by a second sort, by position or by a sort
    of the selected columns, in place of their rank. Every other contract
    keeps the kernels this docstring otherwise describes, in their own slot
    order.

    On AMD gfx950, bounded rows of the same contract that under-fill the GPU and are
    wider than the resident select take the row-split select
    (`_histsel_split_topk`): two launches, each row cut into slices selected on
    their own blocks, then merged. It returns the same set as the single-block
    select, ties included, in a different (deterministic) slot order.

    The score-dtype and pointer-alignment contract is `persistent_topk_block`'s,
    unchanged.

    Parameters:
        in_dtype: Element type of the score buffer, f32 or bf16 (inferred).
        ordered: Whether slot `q` must hold the `q`-th largest score. `True` is the
            strong contract: descending score, ties by ascending column.
            `False` promises the `K` columns in an unspecified order, and leaves
            whether that order and set repeat from run to run to
            `deterministic`, which then fixes the order to ascending column.
            Only shapes that have a cheaper path take one; the rest stay
            ordered, which satisfies the weaker promise too.
        deterministic: Whether one input must always give one output: the same
            `K` columns in the same slots on every run (defaults to `True`).
            With `True` the set is the ordered contract's, and under
            `ordered=False` every route writes it in ascending column order,
            so the output depends on each row's live scores alone and not on
            `N` or the batch size. That matters under graph capture, where
            `N` is the capture-time bound and picks a different route than
            the real length picks in an eager step. With `ordered=True` the
            slots are the ranked order, which is as route-independent. `False`
            drops the
            guarantee: slots are filled in the order threads arrive, and when
            more columns tie at the threshold than there are slots left, which
            of them survive is decided by the order the block's warps reach a
            cursor. In exchange the tail needs no ranking pass and few rows may
            take the cluster-cooperative kernel. Under `ordered=True` it only
            makes the single-block sort break ties by ascending column; the
            other ordered routes are deterministic by construction.
        sig_bits: How many of a key half's register a score can occupy, which is
            what sets the radix select's round count. Defaults to
            `_hsel_sig_bits[in_dtype]()` -- 16 at bf16 and 32 at f32 -- so a
            caller never needs to pass it. Forcing 32 at bf16 asks for the f32
            round schedule on a bf16 buffer, which is a slower way to the same
            answer and exists so the two schedules can be compared inside one
            process. It reaches the schedule only, never the choice of kernel,
            and is irrelevant below `PERSISTENT_TOPK_MAX_N`, where no radix
            select runs.
        phi_dtype: The width the in-register `phi` payload is carried at, which
            is what sets how many columns a scan group or a resident row costs.
            Defaults to `_hsel_phi_dtype[in_dtype]()`, which is `uint32` at
            every score dtype, so a caller never needs to pass it. Forcing
            `uint16` at bf16 gives the narrow payload; it must be at least as
            wide as the score and at least `sig_bits` wide. Like `sig_bits` it
            reaches the kernels only, never the dispatch, so both arms run the
            same instantiation family on the same grid.
        scan_items: Columns a thread carries per scan step on the arms that
            prefetch. Defaults to `_hsel_prefetch_scan_items[in_dtype,
            phi_dtype]()` -- 16 where the payload is narrow enough to hold them,
            8 otherwise, which at the default `phi_dtype` is always 8. Must be a
            multiple of `_elems_per_16b[in_dtype]()`, or a thread's group base
            lands mid-vector for some threads and not others. The arms that do
            not prefetch always take the default width; they hold no group
            across the loop, so a wider one would cost registers for nothing.
        RB: Type of `row_bounds`; see `RowBound`.

    Args:
        ctx: Device context.
        in_scores: Flat score buffer `[total_seq_len × N]` row-major.
        out_idxs: Output buffer `[total_seq_len × K]` row-major (int32).
        N: Score columns per token (the row stride).
        K: Top-k count per token, at most PERSISTENT_TOPK_MAX_N. It may
            exceed `N`; slots past a row's live columns are `-1`.
        total_seq_len: Number of rows.
        row_bounds: Optional per-row live-column counts; see
            `persistent_topk_block`. Row `r` scans only `[0, row_bounds(r))`
            of its `N`-wide stripe, so under capture-frozen metadata (where `N`
            is a worst-case bound) the scan cost tracks each row's real length.
            Supported on every path this launcher selects for `N > 2048` (the
            histogram-select family) and on the 2048 single-block path.
    """
    _assert_scores_16b_aligned(in_scores, N, total_seq_len)
    var scores_k = in_scores.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_k = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    # The reproducible contract without a rank writes one slot order on every
    # route: ascending column.
    comptime by_column = (not ordered) and deterministic
    if persistent_topk_is_single_block(N):
        persistent_topk_block[
            RB=RB, tiebreak=deterministic, by_column=by_column
        ](ctx, in_scores, out_idxs, N, K, total_seq_len, row_bounds)
        return

    # Cluster-cooperative tier: rows that under-fill the GPU, where one CTA
    # per row leaves SMs idle for the whole scan. The kernel matches only the
    # `ordered=False, deterministic=False` contract (its threshold plateau is
    # cut first-come), so callers holding a stronger promise keep the selects
    # below unchanged. Everything the gate reads -- `N`, `rows`, `K`, the
    # compile target -- is host-known, so a captured device graph replays the
    # same route.
    comptime if (
        ctx.target._is_sm_9x_or_newer()
        and not ctx.target._is_sm_120x_or_newer()
    ):
        comptime if (not ordered) and (not deterministic):
            from nn.attention.gpu.nvidia.topk_cluster import (
                _choose_topk_cluster_size,
                _ctopk_max_rows,
                topk_cluster_split,
            )

            var sm_count = ctx.device().multiprocessor_count()
            if (
                total_seq_len > 0
                and total_seq_len <= _ctopk_max_rows[ctx.default_device_info]()
                and total_seq_len < sm_count
                and K <= PERSISTENT_TOPK_MAX_N
            ):
                topk_cluster_split[RB=RB](
                    ctx,
                    in_scores,
                    out_idxs,
                    N,
                    K,
                    total_seq_len,
                    row_bounds,
                    _choose_topk_cluster_size[ctx.default_device_info](
                        total_seq_len, N
                    ),
                )
                return
        # The reproducible contract's cluster kernel selects the ranked
        # streaming select's set for the rows `topk_det_cluster_route`
        # names. Without `ordered`, only the set and its reproducibility are
        # promised, so it writes the set in column order, which needs no sort.
        comptime if (
            (not ordered) and deterministic and in_dtype == DType.bfloat16
        ):
            from nn.attention.gpu.nvidia.topk_cluster_det import (
                topk_cluster_det,
            )

            if case .some(rb) = row_bounds:
                var cs = topk_det_cluster_route[
                    in_dtype, ordered=ordered, deterministic=deterministic
                ](ctx, N, K, total_seq_len, True)
                if cs > 0:
                    topk_cluster_det(
                        ctx,
                        in_scores.unsafe_bitcast[BFloat16](),
                        out_idxs,
                        N,
                        K,
                        total_seq_len,
                        rb,
                        cs,
                        by_column=True,
                    )
                    return

    if N >= _HSEL_MIN_N:
        # Both selects below want the same question answered: do the rows fill
        # the GPU?
        var cu_count = ctx.device().multiprocessor_count()
        var hsel_fills_gpu = total_seq_len >= cu_count

        # Short enough to hold in registers: read the row once and let every later
        # round re-test registers instead of gathering a parked candidate's score.
        # Rows must also under-fill the GPU, because this block's register count
        # leaves one block per SM where the streaming path's fits two -- and the
        # wider the payload the more that is true, which is why the width below is
        # chosen by `N` rather than fixed at the widest that fits.
        @inline(.always)
        def launch_resident[res_vecs: Int]() raises {imm}:
            comptime if not ordered:
                # With no rank to feed there is no reason to hand over a superset
                # and no reason for the per-bin digit -- both exist only to make
                # ranking cheap. `sel_cap` of `_PTOPK_TOTAL` is what asks the
                # rounds to land exactly on `K` instead. Under `deterministic`
                # the compaction places the columns by position, so the output
                # is the same on every launch, in ascending column order.
                if case .some(row_bounds) = row_bounds:
                    ctx.enqueue_function[
                        _histsel_resident_bounded_kernel[
                            NullTrace,
                            RB=RB,
                            sel_cap=_PTOPK_TOTAL,
                            ordered=False,
                            deterministic=deterministic,
                            res_vecs=res_vecs,
                            in_dtype=in_dtype,
                            sig_bits=sig_bits,
                            phi_dtype=phi_dtype,
                            by_column=by_column,
                        ]
                    ](
                        scores_k,
                        out_k,
                        Int32(N),
                        Int32(K),
                        row_bounds,
                        NullTrace(),
                        execution_config=pdl_launch_config(
                            grid_dim=total_seq_len,
                            block_dim=_HSEL_RES_BLOCK,
                            pdl_level=PDLLevel.ON,
                        ),
                    )
                    return
                ctx.enqueue_function[
                    _histsel_resident_kernel[
                        NullTrace,
                        sel_cap=_PTOPK_TOTAL,
                        ordered=False,
                        deterministic=deterministic,
                        res_vecs=res_vecs,
                        in_dtype=in_dtype,
                        sig_bits=sig_bits,
                        phi_dtype=phi_dtype,
                        by_column=by_column,
                    ]
                ](
                    scores_k,
                    out_k,
                    Int32(N),
                    Int32(K),
                    NullTrace(),
                    execution_config=pdl_launch_config(
                        grid_dim=total_seq_len,
                        block_dim=_HSEL_RES_BLOCK,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return

            # Whether the rounds may hand a superset to the rank has to be a
            # property of the instantiation, because the slack costs something
            # even when it is never taken: the rank's slot loop is sized by the
            # capacity, so a wider `sel_k` walks every thread over twice the slots
            # to find the same live keys. It pays where the rank's runs are narrow,
            # and they are widest as `K` approaches `N` -- such a row selects every
            # score level including the masked tail, whose `phi` takes the digit's
            # top varying positions and leaves it unable to split within a level.
            if N >= K + K // 2:
                if case .some(row_bounds) = row_bounds:
                    ctx.enqueue_function[
                        _histsel_resident_bounded_kernel[
                            NullTrace,
                            RB=RB,
                            res_vecs=res_vecs,
                            in_dtype=in_dtype,
                            sig_bits=sig_bits,
                            phi_dtype=phi_dtype,
                        ]
                    ](
                        scores_k,
                        out_k,
                        Int32(N),
                        Int32(K),
                        row_bounds,
                        NullTrace(),
                        execution_config=pdl_launch_config(
                            grid_dim=total_seq_len,
                            block_dim=_HSEL_RES_BLOCK,
                            pdl_level=PDLLevel.ON,
                        ),
                    )
                    return
                ctx.enqueue_function[
                    _histsel_resident_kernel[
                        NullTrace,
                        res_vecs=res_vecs,
                        in_dtype=in_dtype,
                        sig_bits=sig_bits,
                        phi_dtype=phi_dtype,
                    ]
                ](
                    scores_k,
                    out_k,
                    Int32(N),
                    Int32(K),
                    NullTrace(),
                    execution_config=pdl_launch_config(
                        grid_dim=total_seq_len,
                        block_dim=_HSEL_RES_BLOCK,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return
            # Below the crossover the rank's runs would go wide, so this
            # instantiation takes the per-bin digit -- and only this one, since it
            # costs a scan and shared memory the shapes above do not need. With the
            # runs narrow again the hand-over is affordable here too.
            if case .some(row_bounds) = row_bounds:
                ctx.enqueue_function[
                    _histsel_resident_bounded_kernel[
                        NullTrace,
                        RB=RB,
                        bin_digit=True,
                        res_vecs=res_vecs,
                        in_dtype=in_dtype,
                        sig_bits=sig_bits,
                        phi_dtype=phi_dtype,
                    ]
                ](
                    scores_k,
                    out_k,
                    Int32(N),
                    Int32(K),
                    row_bounds,
                    NullTrace(),
                    execution_config=pdl_launch_config(
                        grid_dim=total_seq_len,
                        block_dim=_HSEL_RES_BLOCK,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return
            ctx.enqueue_function[
                _histsel_resident_kernel[
                    NullTrace,
                    bin_digit=True,
                    res_vecs=res_vecs,
                    in_dtype=in_dtype,
                    sig_bits=sig_bits,
                    phi_dtype=phi_dtype,
                ]
            ](
                scores_k,
                out_k,
                Int32(N),
                Int32(K),
                NullTrace(),
                execution_config=pdl_launch_config(
                    grid_dim=total_seq_len,
                    block_dim=_HSEL_RES_BLOCK,
                    pdl_level=PDLLevel.ON,
                ),
            )

        if not hsel_fills_gpu:
            if N <= _HSEL_RES_MAX:
                launch_resident[_HSEL_RES_VECS]()
                return
            # The wider payload serves the rank-free contracts only. Holding the
            # row saves the streaming select a re-read per round, which is what
            # pays for the registers; with a rank to run as well it measured
            # slower than streaming, so the ordered contract keeps streaming here
            # and is unchanged by this.
            comptime if not ordered:
                if N <= _HSEL_RES_MAX_WIDE:
                    launch_resident[_HSEL_RES_VECS_WIDE]()
                    return

        # Rows below the SM count leave every block resident whatever its
        # register count, so the scan can buy memory parallelism with registers
        # (see `prefetch`). Above it, occupancy is what throughput is made of.
        #
        # The rank-free contract takes the exact-fit `sel_cap` either way: the
        # slack exists to let a round stop early and hand the rank a superset, and
        # there is no rank here to drop the slack again.
        #
        # `scan_items` goes to the rank-free arms only: the ranked arms below
        # already sit above the two-blocks-per-SM register ceiling, so a wider
        # group buys them no parallelism and only raises pressure.
        if not hsel_fills_gpu:
            comptime if not ordered:
                # AMD has no clusters to spread a row over, so the row-split
                # select spreads it over blocks instead (see
                # `_histsel_split_topk`). Its set is the select's below, so
                # only the slot order of this contract changes, and its slots
                # are the merge's, not the column order, so the reproducible
                # contract keeps the single-launch select. gfx950 only:
                # it is the one AMD part the split was measured on. The
                # accelerator string, as the indexer's AMD scorer reads it:
                # host-side target predicates see the host triple. The split's
                # kernels run the dtype's default schedule, so a caller that
                # forces one keeps the single-launch select.
                comptime if (
                    (not deterministic)
                    and default_accelerator().is_amd_gpu()
                    and "gfx950" in _accelerator_arch()
                    and sig_bits == _hsel_sig_bits[in_dtype]()
                    and phi_dtype == _hsel_phi_dtype[in_dtype]()
                    and scan_items
                    == _hsel_prefetch_scan_items[in_dtype, phi_dtype]()
                ):
                    if case .some(row_bounds) = row_bounds:
                        var slices, slice_len = _hsplit_plan(
                            total_seq_len, N, K, cu_count
                        )
                        if slices >= 2:
                            var n_cand = total_seq_len * slices * K
                            var cols = ctx.enqueue_create_buffer[.int32](n_cand)
                            var scores = ctx.enqueue_create_buffer[in_dtype](
                                n_cand
                            )
                            _histsel_split_topk(
                                ctx,
                                in_scores,
                                out_idxs,
                                cols.unsafe_ptr(),
                                scores.unsafe_ptr(),
                                N,
                                K,
                                total_seq_len,
                                row_bounds,
                                slices,
                                slice_len,
                            )
                            _ = cols
                            _ = scores
                            return
                if case .some(row_bounds) = row_bounds:
                    ctx.enqueue_function[
                        _histsel_topk_bounded_kernel[
                            NullTrace,
                            RB=RB,
                            prefetch=True,
                            scan_items=scan_items,
                            tail_bits=_HSEL_TAIL_BITS,
                            ordered=False,
                            deterministic=deterministic,
                            by_column=by_column,
                            in_dtype=in_dtype,
                            sig_bits=sig_bits,
                            phi_dtype=phi_dtype,
                        ]
                    ](
                        scores_k,
                        out_k,
                        Int32(N),
                        Int32(K),
                        row_bounds,
                        NullTrace(),
                        execution_config=pdl_launch_config(
                            grid_dim=total_seq_len,
                            block_dim=_PTOPK_BLOCK,
                            shared_mem_bytes=_HSEL_SMEM_BYTES,
                            pdl_level=PDLLevel.ON,
                        ),
                    )
                    return
                ctx.enqueue_function[
                    _histsel_topk_kernel[
                        NullTrace,
                        prefetch=True,
                        scan_items=scan_items,
                        tail_bits=_HSEL_TAIL_BITS,
                        ordered=False,
                        deterministic=deterministic,
                        by_column=by_column,
                        in_dtype=in_dtype,
                        sig_bits=sig_bits,
                        phi_dtype=phi_dtype,
                    ]
                ](
                    scores_k,
                    out_k,
                    Int32(N),
                    Int32(K),
                    NullTrace(),
                    execution_config=pdl_launch_config(
                        grid_dim=total_seq_len,
                        block_dim=_PTOPK_BLOCK,
                        shared_mem_bytes=_HSEL_SMEM_BYTES,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return
            if case .some(row_bounds) = row_bounds:
                ctx.enqueue_function[
                    _histsel_topk_bounded_kernel[
                        NullTrace,
                        RB=RB,
                        prefetch=True,
                        tail_bits=_HSEL_TAIL_BITS,
                        rank_bits=_HSEL_RANK_BITS,
                        rank_slots=True,
                        sel_cap=_HSEL_SEL_CAP,
                        in_dtype=in_dtype,
                        sig_bits=sig_bits,
                        phi_dtype=phi_dtype,
                    ]
                ](
                    scores_k,
                    out_k,
                    Int32(N),
                    Int32(K),
                    row_bounds,
                    NullTrace(),
                    execution_config=pdl_launch_config(
                        grid_dim=total_seq_len,
                        block_dim=_PTOPK_BLOCK,
                        shared_mem_bytes=_HSEL_SMEM_BYTES,
                        pdl_level=PDLLevel.ON,
                    ),
                )
                return
            ctx.enqueue_function[
                _histsel_topk_kernel[
                    NullTrace,
                    prefetch=True,
                    tail_bits=_HSEL_TAIL_BITS,
                    rank_bits=_HSEL_RANK_BITS,
                    rank_slots=True,
                    sel_cap=_HSEL_SEL_CAP,
                    in_dtype=in_dtype,
                    sig_bits=sig_bits,
                    phi_dtype=phi_dtype,
                ]
            ](
                scores_k,
                out_k,
                Int32(N),
                Int32(K),
                NullTrace(),
                execution_config=pdl_launch_config(
                    grid_dim=total_seq_len,
                    block_dim=_PTOPK_BLOCK,
                    shared_mem_bytes=_HSEL_SMEM_BYTES,
                    pdl_level=PDLLevel.ON,
                ),
            )
            return

        if case .some(row_bounds) = row_bounds:
            ctx.enqueue_function[
                _histsel_topk_bounded_kernel[
                    NullTrace,
                    RB=RB,
                    ordered=ordered,
                    deterministic=deterministic,
                    by_column=by_column,
                    in_dtype=in_dtype,
                    sig_bits=sig_bits,
                    phi_dtype=phi_dtype,
                ]
            ](
                scores_k,
                out_k,
                Int32(N),
                Int32(K),
                row_bounds,
                NullTrace(),
                execution_config=pdl_launch_config(
                    grid_dim=total_seq_len,
                    block_dim=_PTOPK_BLOCK,
                    shared_mem_bytes=_HSEL_SMEM_BYTES,
                    pdl_level=PDLLevel.ON,
                ),
            )
            return
        ctx.enqueue_function[
            _histsel_topk_kernel[
                NullTrace,
                ordered=ordered,
                deterministic=deterministic,
                by_column=by_column,
                in_dtype=in_dtype,
                sig_bits=sig_bits,
                phi_dtype=phi_dtype,
            ]
        ](
            scores_k,
            out_k,
            Int32(N),
            Int32(K),
            NullTrace(),
            execution_config=pdl_launch_config(
                grid_dim=total_seq_len,
                block_dim=_PTOPK_BLOCK,
                shared_mem_bytes=_HSEL_SMEM_BYTES,
                pdl_level=PDLLevel.ON,
            ),
        )
        return

    if row_bounds:
        # Unreachable today: every N > PERSISTENT_TOPK_MAX_N takes the
        # histogram-select paths above (_HSEL_MIN_N adjoins the 2048 cutoff).
        raise Error(
            "row_bounds is not supported on the streaming split top-k path"
        )

    var _N = Int(N)
    var num_tiles = ceildiv(_N, _TILE)
    var sm_count = ctx.device().multiprocessor_count()
    var S = _choose_split_factor(total_seq_len, num_tiles, sm_count)
    if S <= 1:
        persistent_topk_block(ctx, in_scores, out_idxs, N, K, total_seq_len)
        return

    var slice_len = ceildiv(N, S)
    var part_count = total_seq_len * S * _TILE

    # Phase 1: fan the streaming fold across `rows * S` blocks into buffer A.
    var buf_a_v = ctx.enqueue_create_buffer[.float32](part_count)
    var buf_a_i = ctx.enqueue_create_buffer[.int32](part_count)
    var a_v = buf_a_v.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var a_i = buf_a_i.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    ctx.enqueue_function[_split_partial_kernel[in_dtype]](
        scores_k,
        a_v,
        a_i,
        Int32(N),
        Int32(slice_len),
        Int32(S),
        execution_config=pdl_launch_config(
            grid_dim=total_seq_len * S,
            block_dim=_PTOPK_BLOCK,
            pdl_level=PDLLevel.ON,
        ),
    )

    # Phase 2: reduce the `S` partials per row toward `_MERGE_FANIN` via parallel
    # group merges (each round fanned across `rows * count_out` blocks),
    # ping-ponging A<->B, then a single per-row final merge to top-K. A serial
    # per-row merge would leave only `rows` blocks busy (8 SMs of 148 in the
    # long-context decode case), so the reduction is what fills the GPU.
    # Fan-in 3 is a deliberate latency trade: long-context decode -18.7% for
    # +1.5% on the MTP-decode shape (whose S = 5 then takes one reduce round),
    # accepted by the GLM serving owner; fan-in 5 keeps S = 5 reduce-free if
    # that trade is ever reversed.
    comptime _MERGE_FANIN = 3
    var count = S
    var src_v = a_v
    var src_i = a_i
    var do_reduce = S > _MERGE_FANIN
    var buf_b_v = ctx.enqueue_create_buffer[.float32](
        part_count if do_reduce else 1
    )
    var buf_b_i = ctx.enqueue_create_buffer[.int32](
        part_count if do_reduce else 1
    )
    var dst_v = buf_b_v.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var dst_i = buf_b_i.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    while count > _MERGE_FANIN:
        var count_out = ceildiv(count, _MERGE_FANIN)
        ctx.enqueue_function[_reduce_partials_kernel](
            src_v.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            src_i.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            dst_v,
            dst_i,
            Int32(count),
            Int32(count_out),
            Int32(_MERGE_FANIN),
            execution_config=pdl_launch_config(
                grid_dim=total_seq_len * count_out,
                block_dim=_PTOPK_BLOCK,
                pdl_level=PDLLevel.ON,
            ),
        )
        var tv = src_v
        src_v = dst_v
        dst_v = tv
        var ti = src_i
        src_i = dst_i
        dst_i = ti
        count = count_out

    ctx.enqueue_function[_merge_partials_kernel](
        src_v.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        src_i.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        out_k,
        Int32(count),
        Int32(K),
        execution_config=pdl_launch_config(
            grid_dim=total_seq_len,
            block_dim=_PTOPK_BLOCK,
            pdl_level=PDLLevel.ON,
        ),
    )

    _ = buf_a_v
    _ = buf_a_i
    _ = buf_b_v
    _ = buf_b_i


def persistent_topk_block_split[
    in_dtype: DType,
    //,
    ordered: Bool = False,
    deterministic: Bool = True,
    sig_bits: Int = _hsel_sig_bits[in_dtype](),
    phi_dtype: DType = _hsel_phi_dtype[in_dtype](),
    scan_items: Int = _hsel_prefetch_scan_items[in_dtype, phi_dtype](),
    RB: RowBound = RowBoundsPtr,
](
    ctx: DeviceContext,
    in_scores: ImmPointer[Scalar[in_dtype], _],
    out_idxs: MutPointer[Int32, _],
    N: Int,
    K: Int,
    total_seq_len: Int,
    row_bounds: Optional[RB] = None,
) raises:
    """Launches bitonic top-k, splitting the N dimension when rows under-fill
    the GPU.

    Takes the arguments and promises the output of `_persistent_topk_block_split`,
    which documents the parameters. Apple GPUs run `_apple_topk_impl` for every
    contract, which writes the ranked order, or ascending column order under
    `ordered=False, deterministic=True`, so `ordered` and `deterministic` hold
    there by construction; every other target runs the selects above.
    """
    comptime if ctx.target.is_apple_gpu():
        _apple_topk_launch[by_column=(not ordered) and deterministic](
            ctx, in_scores, out_idxs, N, K, total_seq_len, row_bounds
        )
    else:
        _persistent_topk_block_split[
            ordered=ordered,
            deterministic=deterministic,
            sig_bits=sig_bits,
            phi_dtype=phi_dtype,
            scan_items=scan_items,
            RB=RB,
        ](ctx, in_scores, out_idxs, N, K, total_seq_len, row_bounds)
