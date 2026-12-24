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
"""Defines TileOps: tile-level operations built from `layout.atoms`.

A TileOp moves or computes a whole tile by iteratively issuing atoms. It
plans the move as a map from hardware bits to the tile's logical bits, each
hardware bit selecting one logical bit.

Hardware bits are a thread's register bits, split into:

- value bits (within one access)
- issue bits (which atom iteration)
- lane bits
- warp bits

Logical bits are the tile's coordinate bits, mode 0's lowest. For example, a
load of a 16x16 square can be represented by 4+4 logical bits. The memory
tile's placement, a `BitLayout`, maps them to element offsets.

The atom's operand maps are integer layouts over value, lane and warp
modes. The plan takes their bit form, whose bits this module calls index
bits: each mode of power-of-two extent and stride becomes index bits, value
bits from `INDEX_VALUE` starting with the innermost (last) value mode, lane
bits from `INDEX_LANE` and warp bits from `INDEX_WARP`, each reaching its
stride's address bits. The bit form XORs where the layout adds, so it is
the same map only when no two index bits reach the same address bit. A map
with any other mode, or with modes that overlap, has no plan. Converted from the
operand's address encoding to the engine's element offsets, the maps fix
where some hardware bits go, and the plan fills in the rest:

- Value bits, and the lane and warp bits the atom fixes, as `tcgen05.ld`
  does, select the logical bit at the offset the atom ties them to.
- Each other lane or warp bit of the `threads` that issue together selects
  the unused logical bit with the smallest offset that stays clear of the
  address bits the atom reserves, so adjacent threads move adjacent memory.
- Issue (iteration) bits take the logical bits left over, in ascending
  order, and the TileOp issues the atom once for each value of them.

The logical bits that value and issue bits select index each thread's
register tile, whose placement must put each value bit on the register the
atom's register map names. Each issue starts at the memory that its issue
bits and this thread's lane and warp bits select. Lanes the instruction adds
itself, as `tcgen05.ld` does, are left out of that start, and the atom adds
the value offsets.

Data atoms and TileOps never issue sync; sync atoms are issued by a
building block, or by Moka on its behalf. `tiled_load` and `tiled_store`
issue their atoms and return. The caller issues the wait of a route of the
atom's async engine when it needs the registers or the memory, through
`layout.atoms.wait_issues[A.AsyncEngine]()` or the route's sync atom,
`A.AsyncEngine.Count.Wait()()`. Other work can run while the issues are in
flight, and several TileOps can share one wait.

You can import these APIs from the `layout.tileops` package:

```mojo
from layout.tileops import (
    can_tiled_load,
    can_tiled_store,
    copy,
    copy_sealed,
    tiled_load,
    tiled_store,
)
```
"""

from layout import ImmTileTensor, MutTileTensor, TileTensor
from layout.atoms import (
    INDEX_LANE,
    INDEX_MODES,
    INDEX_VALUE,
    INDEX_WARP,
    MODE_LANE,
    MODE_WARP,
    TMEM_COLUMN,
    TMEM_LANE,
    VALUE_MODES,
    AddressEncoding,
    AsyncEngine,
    HasCount,
    LoadAtom,
    OperandMap,
    SealsOnLastIssue,
    StoreAtom,
    Synchronous,
    TransferAtom,
    same_engine,
)
from layout.bit_layout import BitLayout, bit, bits, is_bit_linear, placement
from layout.tensor_engine import TensorEngine
from layout.coord import (
    UNKNOWN_VALUE,
    ComptimeInt,
    Coord,
    CoordLike,
    DynamicCoord,
)
from layout.layout import Layout, TensorLayout
from layout.tmem_engine import TMEM_NUM_LANES, TMemEngine

from std.bit import count_trailing_zeros, pop_count
from std.sys import size_of

comptime _NO_MATCH = ~UInt64(0)

comptime _MAX_THREAD_BITS = 16
"""The most thread index bits a TileOp splits a tile over."""

comptime _WARP_LANE_BITS = 5
"""The lane bits of a thread's index. Only the TMEM atoms fix lanes, and a
`tcgen05` warp has 32 lanes; `INDEX_WARP` leaves room for 64."""


def _log2(n: Int) -> Int:
    return Int(count_trailing_zeros(UInt64(n)))


def _logical_bits[L: TensorLayout]() -> Int:
    return _log2(L.static_product)


@fieldwise_init
struct _Plan(TrivialRegisterPassable):
    """How a TileOp issues an atom over a memory tile and a register tile."""

    var ok: Bool
    var free_mem: UInt64
    """The memory tile's logical bits that no index bit covers. The TileOp
    issues the atom once for each value of these bits."""
    var free_reg: UInt64
    """The register tile's bits that match `free_mem`, in the same order."""
    var thread_play: SIMD[DType.int64, _MAX_THREAD_BITS]
    """For each bit of a thread's index, the memory logical bit it selects,
    or -1."""
    var base_threads: UInt64
    """The thread index bits each thread adds to its issues' memory base:
    all of them but the lanes the instruction adds itself."""
    var values: Int
    """The elements one issue moves per thread."""
    var value_stride: Int
    """The memory offset between adjacent values of one issue."""
    var value_offsets: UInt64
    """The memory offset bits that the values of one issue cover. The atom
    adds these offsets to the issue's base, so the base must keep them
    clear."""


def _no_plan() -> _Plan:
    return {False, 0, 0, SIMD[DType.int64, _MAX_THREAD_BITS](-1), 0, 0, 0, 0}


def _offset_map[
    E: TensorEngine
](encoding: AddressEncoding, eb: Int) -> BitLayout:
    """Returns the map from an address encoding's bits to engine `E`'s
    element offset bits, or the empty map when they do not fit."""
    var m = BitLayout()
    if encoding == AddressEncoding.BYTES:
        var shift = _log2(eb)
        for a in range(shift, 64):
            m = m.put(a, bit(a - shift))
    elif encoding == AddressEncoding.TMEM and same_engine[E, TMemEngine]():
        for i in range(_log2(TMEM_NUM_LANES)):
            m = m.put(TMEM_LANE + i, bit(i))
        for c in range(TMEM_LANE - TMEM_COLUMN):
            m = m.put(TMEM_COLUMN + c, bit(_log2(TMEM_NUM_LANES) + c))
    return m


def _index_bits(map: OperandMap) -> Optional[BitLayout]:
    """Returns the bit form of `map`'s index layout, or None when it is not
    the same map: a mode's extent or stride is not a power of two, a mode
    overflows its bits, or two index bits reach the same address bit, where
    the layout's sum would carry. Value modes list the outermost first, so
    the walk takes them from the last. A stride of 0 gives bits that reach
    no address bit."""
    var m = BitLayout()
    var reached: UInt64 = 0
    var d = INDEX_VALUE
    comptime for k in range(INDEX_MODES):
        comptime i = VALUE_MODES - 1 - k if k < VALUE_MODES else k
        comptime if i == MODE_LANE:
            d = INDEX_LANE
        elif i == MODE_WARP:
            d = INDEX_WARP
        comptime end = (
            INDEX_LANE if i
            < MODE_LANE else INDEX_WARP if i
            == MODE_LANE else 64
        )
        var e = map.extent(i)
        var s = map.stride(i)
        if e < 1 or e & (e - 1) != 0 or s < 0 or s & (s - 1) != 0:
            return None
        var n = _log2(e)
        if d + n > end:
            return None
        for b in range(n):
            var reach = UInt64(s) << UInt64(b)
            if reach & reached != 0:
                return None
            reached |= reach
            m = m.put(d + b, reach)
        d += n
    return m


def _elements[
    E: TensorEngine
](encoding: AddressEncoding, eb: Int, stride: Int) -> Optional[Int]:
    """Returns the element offset in engine `E` of a stride in `encoding`'s
    address units, or None when it names no whole element."""
    if stride == 0:
        return 0
    if encoding == AddressEncoding.BYTES:
        if stride > 0 and stride % eb == 0:
            return stride // eb
        return None
    if stride < 0 or stride & (stride - 1) != 0:
        return None
    var image = _image(_offset_map[E](encoding, eb), UInt64(stride))
    if image == _NO_MATCH:
        return None
    return Int(image)


def _image(m: BitLayout, x: UInt64) -> UInt64:
    """Returns `m(x)`, or all ones when `x` has bits outside `m`."""
    if x & ~m.dom != 0:
        return _NO_MATCH
    return m(x)


def _rank_in(mask: UInt64, b: Int) -> Int:
    """Returns how many set bits of `mask` are below bit `b`."""
    return Int(pop_count(mask & bits(0, b)))


def _plan[
    MemMap: OperandMap,
    RegMap: OperandMap,
    LM: TensorLayout,
    LR: TensorLayout,
    EM: TensorEngine,
    AE: TensorEngine,
    eb: Int,
    threads: Int,
]() -> _Plan:
    # The atom checks the memory's engine only when it is issued, so refuse
    # another engine here, where `can_tiled_*` can still answer no.
    comptime if not same_engine[EM, AE]():
        return _no_plan()
    elif is_bit_linear[LM]() and is_bit_linear[LR]():
        return _linear_plan[MemMap, RegMap, LM, LR, EM, eb, threads]()
    else:
        return _no_plan()


def _linear_plan[
    MemMap: OperandMap,
    RegMap: OperandMap,
    LM: TensorLayout,
    LR: TensorLayout,
    EM: TensorEngine,
    eb: Int,
    threads: Int,
]() -> _Plan:
    if RegMap.encoding != AddressEncoding.REGISTERS:
        return _no_plan()
    guard case .some(mem_fixed) = _index_bits(MemMap) else:
        return _no_plan()
    guard case .some(reg_fixed) = _index_bits(RegMap) else:
        return _no_plan()
    var conv = _offset_map[EM](MemMap.encoding, eb)
    if conv.dom == 0:
        return _no_plan()
    var mem = placement[LM]()
    var regs = placement[LR]()
    var n = _log2(LM.static_product)
    var thread_index = bits(INDEX_LANE, 64 - INDEX_LANE)
    # Register-only index bits, other than the lanes that pick the thread,
    # would need a register the memory side cannot name.
    if (reg_fixed.dom & ~thread_index) & ~mem_fixed.dom != 0:
        return _no_plan()
    var plays = SIMD[DType.int64, 64](-1)
    var played: UInt64 = 0
    var index = mem_fixed.dom
    while index != 0:
        var d = Int(count_trailing_zeros(index))
        index &= index - 1
        var want = _image(conv, mem_fixed.img[d])
        if want == _NO_MATCH:
            return _no_plan()
        var found = -1
        for b in range(n):
            if played & bit(b) == 0 and mem.img[b] == want:
                found = b
                break
        if found < 0:
            return _no_plan()
        plays[d] = Int64(found)
        played |= bit(found)
    var nt = _log2(threads)
    if threads != 1 << nt or nt > _MAX_THREAD_BITS:
        return _no_plan()
    var avoid = _image(conv, MemMap.avoid & conv.dom)
    var thread_play = SIMD[DType.int64, _MAX_THREAD_BITS](-1)
    var lanes_added: UInt64 = 0
    for d in range(INDEX_LANE, 64):
        if plays[d] < 0:
            continue
        if d < INDEX_WARP and d - INDEX_LANE >= _WARP_LANE_BITS:
            return _no_plan()
        var t = (
            d - INDEX_LANE if d
            < INDEX_WARP else _WARP_LANE_BITS + d - INDEX_WARP
        )
        if t >= nt or thread_play[t] >= 0:
            return _no_plan()
        thread_play[t] = plays[d]
        if d < INDEX_WARP:
            lanes_added |= bit(t)
    for t in range(nt):
        if thread_play[t] >= 0:
            continue
        var best = -1
        for b in range(n):
            if played & bit(b) != 0 or mem.img[b] & avoid != 0:
                continue
            if best < 0 or mem.img[b] < mem.img[best]:
                best = b
        if best < 0:
            return _no_plan()
        thread_play[t] = Int64(best)
        played |= bit(best)
    var by_thread: UInt64 = 0
    for t in range(nt):
        by_thread |= bit(Int(thread_play[t]))
    var own = bits(0, n) & ~by_thread
    if Int(pop_count(own)) != _log2(LR.static_product):
        return _no_plan()
    var values = 1
    var value_stride = 0
    var value_offsets: UInt64 = 0
    for d in range(INDEX_LANE):
        if plays[d] < 0:
            continue
        var b = Int(plays[d])
        var r = _rank_in(own, b)
        if regs.img[r] != reg_fixed.img[d]:
            return _no_plan()
        values *= 2
        value_offsets |= mem.img[b]
        var step = Int(mem.img[b])
        if d == 0:
            value_stride = step
        elif step != value_stride << d:
            return _no_plan()
    var free_mem = own & ~played
    var free_reg: UInt64 = 0
    var rest = free_mem
    while rest != 0:
        var b = Int(count_trailing_zeros(rest))
        rest &= rest - 1
        if mem.img[b] & avoid != 0:
            return _no_plan()
        var r = _rank_in(own, b)
        if regs.img[r] & RegMap.avoid != 0:
            return _no_plan()
        free_reg |= bit(r)
    return {
        True,
        free_mem,
        free_reg,
        thread_play,
        bits(0, nt) & ~lanes_added,
        values,
        value_stride,
        value_offsets,
    }


def can_tiled_load[
    A: LoadAtom,
    LR: TensorLayout,
    LM: TensorLayout,
    EM: TensorEngine,
    *,
    threads: Int = 1,
]() -> Bool:
    """Returns whether `tiled_load` can move a memory tile of layout `LM` in
    engine `EM` into register tiles of layout `LR` with atom `A`.

    Parameters:
        A: The load atom.
        LR: Each thread's register tile layout.
        LM: The memory tile's layout.
        EM: The memory tile's engine.
        threads: The threads that issue together.

    Returns:
        True when `EM` is the engine family of `A`'s memory, both layouts
        are F2-linear, every index bit `A` fixes is played by a logical bit,
        `threads` covers the lanes and warps `A` fixes, and the register
        tile holds exactly the elements left to each thread.
    """
    comptime plan = _plan[
        A.mem_map,
        A.reg_map,
        LM,
        LR,
        EM,
        A.Engine,
        size_of[A.dtype](),
        threads,
    ]()
    return plan.ok


def can_tiled_store[
    A: StoreAtom,
    LM: TensorLayout,
    EM: TensorEngine,
    LR: TensorLayout,
    *,
    threads: Int = 1,
]() -> Bool:
    """Returns whether `tiled_store` can move register tiles of layout `LR`
    into a memory tile of layout `LM` in engine `EM` with atom `A`.

    Parameters:
        A: The store atom.
        LM: The memory tile's layout.
        EM: The memory tile's engine.
        LR: Each thread's register tile layout.
        threads: The threads that issue together.

    Returns:
        True when `EM` is the engine family of `A`'s memory, both layouts
        are F2-linear, every index bit `A` fixes is played by a logical bit,
        `threads` covers the lanes and warps `A` fixes, and the register
        tile holds exactly the elements left to each thread.
    """
    comptime plan = _plan[
        A.mem_map,
        A.reg_map,
        LM,
        LR,
        EM,
        A.Engine,
        size_of[A.dtype](),
        threads,
    ]()
    return plan.ok


@always_inline
def _deposit(j: Int, free: UInt64) -> UInt64:
    """Spreads the bits of `j` over the set bits of `free`, low bit first."""
    var x: UInt64 = 0
    var rest = free
    var k = 0
    while rest != 0:
        var b = count_trailing_zeros(rest)
        rest &= rest - 1
        if (j >> k) & 1 != 0:
            x |= UInt64(1) << b
        k += 1
    return x


@always_inline
def _thread_bits(plan: _Plan, thread: Int) -> UInt64:
    """Returns the memory logical bits this thread's index adds to its
    issues' base."""
    var x: UInt64 = 0
    comptime for t in range(_MAX_THREAD_BITS):
        if (
            plan.thread_play[t] >= 0
            and (plan.base_threads >> UInt64(t)) & 1 != 0
            and (thread >> t) & 1 != 0
        ):
            x |= bit(Int(plan.thread_play[t]))
    return x


def _mode_shift[L: TensorLayout](i: Int) -> Int:
    """Returns the lowest logical bit of mode `i`."""
    var shift = 0
    comptime for m in range(L.rank):
        if m < i:
            shift += _log2(L.static_shape[m])
    return shift


@always_inline
def _coord[L: TensorLayout, i: Int](x: UInt64) -> Int:
    """Returns mode `i`'s coordinate of logical point `x`."""
    comptime shift = _mode_shift[L](i)
    return Int((x >> UInt64(shift)) & UInt64(L.static_shape[i] - 1))


@always_inline
def _offset_of(t: TileTensor, x: UInt64) -> UInt64:
    """Returns the offset of `t`'s logical point `x`, from its own layout, so
    that a swizzled view's XOR base is applied."""
    comptime L = t.LayoutType
    var c = DynamicCoord[.int64, L.rank]()
    comptime for i in range(L.rank):
        c[i] = rebind[type_of(c[i])](Scalar[.int64](_coord[L, i](x)))
    return UInt64(Int(t.layout[linear_idx_type=t.linear_idx_type](c)))


def _base_clear(plan: _Plan, t: TileTensor) -> Bool:
    """Returns whether `t`'s XOR base keeps the bits that the values of one
    issue cover clear. The plan checks the layout's bit images, which
    exclude that runtime base."""
    return _offset_of(t, 0) & plan.value_offsets == 0


@always_inline
def _at[
    L: TensorLayout
](t: TileTensor, offset: UInt64, layout: L) -> t.OffsetViewType[
    TypeList.Of[Scalar[t.linear_idx_type]](), L
]:
    """Returns the view of `t` from `offset` elements, with layout `L`."""
    return {t._offset_storage(Scalar[t.linear_idx_type](offset)), layout}


def _check_engine[E: AsyncEngine]():
    # A Synchronous engine needs no wait. Among engines that do, only a
    # count route lets the caller wait once for every issue without a seal
    # the TileOp would have to place.
    comptime assert E == Synchronous or conforms_to(E, HasCount), (
        "per-thread TileOps take an atom whose async engine is Synchronous"
        " or has a count route"
    )


comptime _IssueLayout[values: Int, stride: Int] = Layout[
    Coord[ComptimeInt[1], ComptimeInt[values]].Ts,
    Coord[ComptimeInt[1], ComptimeInt[stride]].Ts,
]
"""One issue's view of an operand: `values` elements `stride` apart."""


@always_inline
def tiled_load[
    A: LoadAtom,
    T: DType,
    LR: TensorLayout,
    ER: TensorEngine,
    LM: TensorLayout,
    EM: TensorEngine,
    *,
    threads: Int = 1,
](
    atom: A,
    dst: MutTileTensor[T, LR, Engine=ER, ...],
    src: ImmTileTensor[T, LM, Engine=EM, ...],
    thread: Int = 0,
):
    """Loads a memory tile into the issuing threads' register tiles with
    `atom`.

    Parameters:
        A: The load atom.
        T: The element type.
        LR: Each thread's register tile layout.
        ER: The register tile's engine.
        LM: The memory tile's layout.
        EM: The memory tile's engine.
        threads: The threads that issue together.

    Args:
        atom: The atom to issue.
        dst: This thread's registers.
        src: The memory tile the issuing threads load together.
        thread: This thread's index among the `threads`, in
            `[0, threads)`. When `A` fixes lanes or warps, its lane bits are
            the lane id and the bits above them the warp id modulo
            `threads / 32`.

    Constraints:
        `can_tiled_load[A, LR, LM, EM, threads=threads]()`, and `A`'s async
        engine is `Synchronous` or has a count route. `tiled_load` does not
        wait: for a count route, the caller issues its wait, with
        `layout.atoms.wait_issues[A.AsyncEngine]()` or
        `A.AsyncEngine.Count.Wait()()`, before it reads the registers.
    """
    comptime assert T == A.dtype, "tiled_load: operand dtype"
    _check_engine[A.AsyncEngine]()
    comptime plan = _plan[
        A.mem_map,
        A.reg_map,
        LM,
        LR,
        EM,
        A.Engine,
        size_of[A.dtype](),
        threads,
    ]()
    comptime assert plan.ok, "tiled_load: the atom does not fit the tiles"
    comptime IssueM = _IssueLayout[plan.values, plan.value_stride]
    comptime IssueR = _IssueLayout[plan.values, 1]
    debug_assert(0 <= thread < threads, "tiled_load: thread out of range")
    debug_assert(
        _base_clear(plan, src), "tiled_load: the XOR base splits one access"
    )
    var w = _thread_bits(plan, thread)
    comptime for j in range(1 << Int(pop_count(plan.free_mem))):
        atom(
            _at(dst, _offset_of(dst, _deposit(j, plan.free_reg)), IssueR()),
            _at(src, _offset_of(src, _deposit(j, plan.free_mem) | w), IssueM()),
        )


@always_inline
def tiled_store[
    A: StoreAtom,
    T: DType,
    LM: TensorLayout,
    EM: TensorEngine,
    LR: TensorLayout,
    ER: TensorEngine,
    *,
    threads: Int = 1,
](
    atom: A,
    dst: MutTileTensor[T, LM, Engine=EM, ...],
    src: ImmTileTensor[T, LR, Engine=ER, ...],
    thread: Int = 0,
):
    """Stores the issuing threads' register tiles into a memory tile with
    `atom`.

    Parameters:
        A: The store atom.
        T: The element type.
        LM: The memory tile's layout.
        EM: The memory tile's engine.
        LR: Each thread's register tile layout.
        ER: The register tile's engine.
        threads: The threads that issue together.

    Args:
        atom: The atom to issue.
        dst: The memory tile the issuing threads store together.
        src: This thread's registers.
        thread: This thread's index among the `threads`, in
            `[0, threads)`. When `A` fixes lanes or warps, its lane bits are
            the lane id and the bits above them the warp id modulo
            `threads / 32`.

    Constraints:
        `can_tiled_store[A, LM, EM, LR, threads=threads]()`, and `A`'s async
        engine is `Synchronous` or has a count route. `tiled_store` does not
        wait: for a count route, the caller issues its wait, with
        `layout.atoms.wait_issues[A.AsyncEngine]()` or
        `A.AsyncEngine.Count.Wait()()`, before it reuses the registers.
    """
    comptime assert T == A.dtype, "tiled_store: operand dtype"
    _check_engine[A.AsyncEngine]()
    comptime plan = _plan[
        A.mem_map,
        A.reg_map,
        LM,
        LR,
        EM,
        A.Engine,
        size_of[A.dtype](),
        threads,
    ]()
    comptime assert plan.ok, "tiled_store: the atom does not fit the tiles"
    comptime IssueM = _IssueLayout[plan.values, plan.value_stride]
    comptime IssueR = _IssueLayout[plan.values, 1]
    debug_assert(0 <= thread < threads, "tiled_store: thread out of range")
    debug_assert(
        _base_clear(plan, dst), "tiled_store: the XOR base splits one access"
    )
    var w = _thread_bits(plan, thread)
    comptime for j in range(1 << Int(pop_count(plan.free_mem))):
        atom(
            _at(dst, _offset_of(dst, _deposit(j, plan.free_mem) | w), IssueM()),
            _at(src, _offset_of(src, _deposit(j, plan.free_reg)), IssueR()),
        )


def _piece_extent[A: TransferAtom, rank: Int](i: Int) -> Int:
    """Returns the extent of a piece of `A` along mode `i` of a rank-`rank`
    tile: the atom's modes tile the tile's last modes, and each leading
    mode takes pieces of extent 1."""
    comptime lead = rank - A.shape.length
    var e = 1
    comptime for j in range(A.shape.length):
        if lead + j == i:
            e = A.shape[j]
    return e


def _piece_index[A: TransferAtom, LD: TensorLayout](p: Int, i: Int) -> Int:
    """Returns mode `i`'s coordinate, in pieces, of piece `p`, with pieces
    in row-major order."""
    var q = p
    var c = 0
    comptime for k in range(LD.rank):
        comptime m = LD.rank - 1 - k
        comptime grid = LD.static_shape[m] // _piece_extent[A, LD.rank](m)
        var r: Int
        q, r = divmod(q, grid)
        if m == i:
            c = r
    return c


comptime _PieceExtent[
    A: TransferAtom, rank: Int, i: Int
]: CoordLike = ComptimeInt[_piece_extent[A, rank](i)]

comptime _PieceAt[
    A: TransferAtom, LD: TensorLayout, p: Int, i: Int
]: CoordLike = ComptimeInt[_piece_index[A, LD](p, i)]

comptime _PieceShape[A: TransferAtom, rank: Int] = Coord[
    *TypeList.Tabulate[rank, _PieceExtent[A, rank, i=_]]()
]
"""The shape of one piece of `A` in a rank-`rank` tile."""

comptime _PieceCoord[A: TransferAtom, LD: TensorLayout, p: Int] = Coord[
    *TypeList.Tabulate[LD.rank, _PieceAt[A, LD, p, i=_]]()
]
"""The coordinates, in pieces, of piece `p` of a tile of layout `LD`."""


def _map_fits[
    A: TransferAtom, E: TensorEngine
](map: OperandMap, strides: Array[Int, A.shape.length]) -> Bool:
    """Returns whether a piece of `A` whose modes step `strides` elements in
    engine `E` sits where `map` names.

    The atom's mode `j` is the map's value mode `j`. A value mode is either
    free, at extent 1, or fixed whole: the same extent as the atom's mode
    and, converted to elements, the same stride. A map that fixes part of a
    mode is refused, since nothing would place the rest of one issue. A
    piece belongs to one thread, so the map must leave lanes and warps
    free."""
    comptime k = A.shape.length
    comptime assert (
        k <= VALUE_MODES
    ), "copy: an atom has more modes than an operand map's value modes"
    if map.extent(MODE_LANE) != 1 or map.extent(MODE_WARP) != 1:
        return False
    comptime eb = size_of[A.dtype]()
    comptime for j in range(VALUE_MODES):
        comptime if j < k:
            var e = map.extent(j)
            if e != 1:
                if e != A.shape[j]:
                    return False
                guard case .some(want) = _elements[E](
                    map.encoding, eb, map.stride(j)
                ) else:
                    return False
                if want != strides[j]:
                    return False
        else:
            if map.extent(j) != 1:
                return False
    return True


def _steps_aligned[
    rank: Int, //, A: TransferAtom, LD: TensorLayout
](map: OperandMap, strides: Array[Int, rank]) -> Bool:
    """Returns whether the step from one piece of `A` to the next, along
    each mode of a tile of `LD`'s shape whose modes step `strides` elements,
    keeps the alignment `map` requires.

    `_map_fits` checks one piece; this checks where the other pieces start
    relative to the first. A mode that holds one piece takes no step. A map
    in any other encoding than bytes fails, so that a new atom gets a check
    rather than none."""
    comptime assert rank == LD.rank, "a stride for each mode"
    if map.encoding != AddressEncoding.BYTES:
        return False
    comptime eb = size_of[A.dtype]()
    comptime for m in range(LD.rank):
        comptime e = _piece_extent[A, LD.rank](m)
        if LD.static_shape[m] > e and strides[m] * e * eb % map.align != 0:
            return False
    return True


def _pieces_disjoint[
    rank: Int, //, A: TransferAtom, LD: TensorLayout
](strides: Array[Int, rank]) -> Bool:
    """Returns whether no two pieces of `A`, in a tile of `LD`'s shape whose
    modes step `strides` elements, share an element.

    Alignment alone admits overlap: 8 KiB bulk copies 16 bytes apart are
    each aligned. Taking the modes that step from the shortest step up, each
    step must clear every element the pieces before it span."""
    comptime assert rank == LD.rank, "a stride for each mode"
    comptime k = A.shape.length
    var span = 1
    comptime for j in range(k):
        span += (A.shape[j] - 1) * abs(strides[rank - k + j])
    var done = 0
    while True:
        var next = -1
        comptime for m in range(LD.rank):
            if (
                LD.static_shape[m] > _piece_extent[A, LD.rank](m)
                and done & (1 << m) == 0
                and (next < 0 or abs(strides[m]) < abs(strides[next]))
            ):
                next = m
        if next < 0:
            return True
        done |= 1 << next
        var e = 1
        var n = 1
        comptime for m in range(LD.rank):
            if m == next:
                e = _piece_extent[A, LD.rank](m)
                n = LD.static_shape[m] // e
        var step = abs(strides[next]) * e
        if step < span:
            return False
        span += (n - 1) * step


@always_inline
def _first_aligned[A: TransferAtom, map: OperandMap](t: TileTensor) -> Bool:
    """Returns whether `t`'s first piece, at its pointer plus its layout's
    base offset, has the alignment `map` requires. With `_steps_aligned`,
    every piece then does."""
    comptime if map.encoding == AddressEncoding.BYTES:
        var at = (
            Int(t.unsafe_ptr()) + Int(_offset_of(t, 0)) * size_of[A.dtype]()
        )
        return at % map.align == 0
    else:
        return True


def _all_static_strides[L: TensorLayout]() -> Array[Int, L.rank]:
    """Returns the static strides of every mode of `L`."""
    var strides = Array[Int, L.rank](fill=0)
    comptime for m in range(L.rank):
        strides[m] = L.static_stride[m]
    return strides^


def _static_strides[
    A: TransferAtom, L: TensorLayout
]() -> Array[Int, A.shape.length]:
    """Returns the static strides of the last modes of `L` that `A`'s modes
    tile."""
    comptime k = A.shape.length
    var strides = Array[Int, k](fill=0)
    comptime for j in range(k):
        strides[j] = L.static_stride[L.rank - k + j]
    return strides^


def _strides_known[A: TransferAtom, L: TensorLayout]() -> Bool:
    """Returns whether the strides of the modes of `L` that `A` tiles are
    known at compile time."""
    comptime k = A.shape.length
    comptime if k < 1 or k > L.rank or L.rank != L.flat_rank:
        return False
    else:
        comptime for j in range(k):
            if L.static_stride[L.rank - k + j] == UNKNOWN_VALUE:
                return False
        return True


def _pieces_fit[A: TransferAtom, LD: TensorLayout, ED: TensorEngine]() -> Bool:
    """Returns whether a destination tile of layout `LD` in engine `ED`
    splits into whole pieces of `A`, each laid out where `A.dst_map` writes
    and starting at the alignment it requires, relative to the first, with
    no two pieces overlapping.

    The atom's modes tile the destination's last modes, mode for mode."""
    comptime k = A.shape.length
    comptime if (
        k < 1 or k > LD.rank or LD.rank != LD.flat_rank or not LD.all_dims_known
    ):
        return False
    else:
        comptime for j in range(k):
            if LD.static_shape[LD.rank - k + j] % A.shape[j] != 0:
                return False
        var strides = _all_static_strides[LD]()
        return (
            _map_fits[A, ED](A.dst_map, _static_strides[A, LD]())
            and _steps_aligned[A, LD](A.dst_map, strides)
            and _pieces_disjoint[A, LD](strides)
        )


def _source_fits[
    A: TransferAtom,
    LS: TensorLayout,
    ES: TensorEngine,
    LD: TensorLayout = LS,
]() -> Bool:
    """Returns whether each piece of a source of layout `LS` in engine `ES`,
    split as a destination of layout `LD` is, sits where `A.src_map` reads
    and starts at the alignment it requires, relative to the first. A
    source with runtime strides passes here, and `copy` checks it at run
    time."""
    comptime k = A.shape.length
    comptime if k < 1 or k > LS.rank or LS.rank != LS.flat_rank:
        return False
    elif not LS.stride_known:
        return True
    else:
        return _map_fits[A, ES](
            A.src_map, _static_strides[A, LS]()
        ) and _steps_aligned[A, LD](A.src_map, _all_static_strides[LS]())


def _piece_count[A: TransferAtom, LD: TensorLayout]() -> Int:
    """Returns how many pieces of `A` a destination of layout `LD` holds."""
    var n = 1
    comptime for m in range(LD.rank):
        n *= LD.static_shape[m] // _piece_extent[A, LD.rank](m)
    return n


@always_inline
def _issue_pieces[
    count: Int,
    A: TransferAtom,
    T: DType,
    LD: TensorLayout,
    ED: TensorEngine,
    LS: TensorLayout,
    ES: TensorEngine,
](
    atom: A,
    dst: MutTileTensor[T, LD, Engine=ED, ...],
    src: ImmTileTensor[T, LS, Engine=ES, ...],
):
    """Issues `atom` on the first `count` pieces, in row-major order."""
    comptime assert (
        LD.is_affine and LS.is_affine
    ), "copy: source and destination layouts must be affine"
    comptime assert LS.rank == LD.rank, "copy: source and destination ranks"
    comptime for m in range(LD.rank):
        comptime if LS.static_shape[m] == UNKNOWN_VALUE:
            debug_assert(
                Int(src.layout.shape_coord()[m]) == LD.static_shape[m],
                "copy: the source's shape differs from the destination's",
            )
        else:
            comptime assert (
                LS.static_shape[m] == LD.static_shape[m]
            ), "copy: the source's shape differs from the destination's"
    comptime assert _pieces_fit[A, LD, ED](), (
        "copy: the destination does not split into whole pieces of the"
        " atom, laid out as the atom writes"
    )
    comptime assert _source_fits[
        A, LS, ES, LD
    ](), "copy: the source's pieces are not laid out as the atom reads"
    comptime if not LS.stride_known:
        comptime k = A.shape.length
        var strides = Array[Int, LS.rank](fill=0)
        var piece = Array[Int, k](fill=0)
        comptime for m in range(LS.rank):
            strides[m] = Int(src.layout.stride_coord()[m])
        comptime for j in range(k):
            piece[j] = strides[LS.rank - k + j]
        debug_assert(
            _map_fits[A, ES](A.src_map, piece)
            and _steps_aligned[A, LD](A.src_map, strides),
            "copy: the source's pieces are not laid out as the atom reads",
        )
    debug_assert(
        _first_aligned[A, A.dst_map](dst) and _first_aligned[A, A.src_map](src),
        "copy: an operand's first piece is not aligned as the atom needs",
    )
    # Each piece is one instruction issue, so the issues unroll as a kernel
    # written by hand would, each at a static offset.
    comptime for p in range(count):
        atom(
            dst.tile(_PieceShape[A, LD.rank](), _PieceCoord[A, LD, p]()),
            src.tile(_PieceShape[A, LD.rank](), _PieceCoord[A, LD, p]()),
        )


@always_inline
def copy[
    A: TransferAtom,
    T: DType,
    LD: TensorLayout,
    ED: TensorEngine,
    LS: TensorLayout,
    ES: TensorEngine,
](
    atom: A,
    dst: MutTileTensor[T, LD, Engine=ED, ...],
    src: ImmTileTensor[T, LS, Engine=ES, ...],
):
    """Copies a memory tile into another with `atom`, one issue a piece.

    The destination, typically an on-chip slot, splits into pieces of
    `atom`'s shape: an atom of rank `k` tiles the destination's last `k`
    modes, and each leading mode takes pieces of extent 1. Each piece must
    sit where the atom's destination map writes, and each issue copies one
    piece, in row-major order, from the same coordinates of `src`. Each
    piece of `src` must sit where the atom's source map reads. Every piece
    of either operand must start at an address with the alignment its map
    requires, such as the width of one vector access or 16 bytes for a bulk
    copy; a `debug_assert` checks the first piece's address. The source's
    shape and strides may be runtime values, which a `debug_assert` checks.
    Nothing waits: the caller completes the copy through a route of
    `A.AsyncEngine`, such as the barrier the atom was built with. On an
    engine whose only route is `Handled`, a later `copy_sealed` with
    `ordered=True` covers this copy's pieces.

    Parameters:
        A: The transfer atom.
        T: The element type.
        LD: The destination's layout.
        ED: The destination's engine.
        LS: The source's layout.
        ES: The source's engine.

    Args:
        atom: The atom to issue.
        dst: The tile to write, with static shape and strides.
        src: The tile to read, with `dst`'s shape.
    """
    _issue_pieces[_piece_count[A, LD]()](atom, dst, src)


@always_inline
def copy_sealed[
    A: SealsOnLastIssue,
    T: DType,
    LD: TensorLayout,
    ED: TensorEngine,
    LS: TensorLayout,
    ES: TensorEngine,
    //,
    ordered: Bool = True,
](
    atom: A,
    dst: MutTileTensor[T, LD, Engine=ED, ...],
    src: ImmTileTensor[T, LS, Engine=ES, ...],
) -> A.Sealing[ordered].Token:
    """Copies a memory tile as `copy` does, issuing the last piece with
    `atom`'s sealing variant.

    A seal covers this thread's batch on the engine, not one copy, so the
    caller picks its form. An ordered seal covers every earlier issue,
    including those of earlier `copy` calls. An unordered seal skips that
    stall but covers its own piece alone, so it takes a copy of one piece
    with no earlier issue the caller waits on through this token.

    Parameters:
        A: The transfer atom.
        T: The element type.
        LD: The destination's layout.
        ED: The destination's engine.
        LS: The source's layout.
        ES: The source's engine.
        ordered: Whether the token also covers this thread's earlier issues
            on the engine.

    Args:
        atom: The atom to issue.
        dst: The tile to write, with static shape and strides.
        src: The tile to read, with `dst`'s shape.

    Returns:
        The token that covers the copy, for `A.AsyncEngine`'s handle route
        to wait on.

    Constraints:
        `ordered`, or `dst` holds one piece of `atom`.
    """
    comptime pieces = _piece_count[A, LD]()
    comptime assert (
        ordered or pieces == 1
    ), "copy_sealed: an unordered seal covers one piece, and this copy has more"
    _issue_pieces[pieces - 1](atom, dst, src)
    var last = atom.sealing[ordered=ordered]()
    comptime at = pieces - 1
    return last(
        dst.tile(_PieceShape[A, LD.rank](), _PieceCoord[A, LD, at]()),
        src.tile(_PieceShape[A, LD.rank](), _PieceCoord[A, LD, at]()),
    )
