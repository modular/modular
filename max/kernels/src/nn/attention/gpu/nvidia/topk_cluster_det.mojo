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
"""Deterministic cluster-cooperative top-k over bf16 scores.

The `ordered=False, deterministic=True` contract of
`persistent_topk_block_split`, for rows that under-fill the GPU. It selects the
same `K` largest `(score, column)` keys as the ranked streaming select. By
default it writes them as that select does, slot for slot: descending score and
ascending column within a score, then `-1` past a row's live columns. With
`by_column` it writes them in ascending column order, then the same `-1` tail;
the dispatch uses that form. The ranked select spends one SM on a row, and
its counting rank, which is what makes its output reproducible, degrades on
the bf16 score plateaus an indexer row is made of. This kernel spreads a row
over a cluster of `CS` CTAs and orders the selection with a comparison sort,
whose cost does not depend on the scores.

Per row, every rank owns a contiguous, 16 B-aligned slice of `[0, count)`:

1. Each rank histograms the top 12 bits of its scores' `phi16` (the
   order-preserving bf16 bijection `_phi_of` defines). Every rank reads the
   peers' histograms over DSMEM, first as per-warp group totals and then the
   split group's bins, and finds the same split bin.
2. A 4-bit round over the split bin's columns resolves the exact threshold
   key `t`, the `K`-th largest `phi16`. Each rank publishes its 16 fine bins
   and its count above the split bin, which is also what tells every rank how
   many columns each rank holds above and at `t`.
3. Every column above `t` is selected, and of the columns at `t` the
   lowest-numbered ones that complete `K`, which the ranks below take first.
   A block scan places each selected column at its position `g` in column
   order. Nothing is placed by arrival, so the set and `g` are functions of
   the input alone.
4. The key `(phi16 << 16) | (0xFFFF - g)` orders a selection exactly as the
   ranked select does, since ascending `g` is ascending column. Rank `r`
   receives the keys of positions `[r L, (r + 1) L)`, `L = 2048 / CS`, and
   sorts them; then every rank reads the other sorted chunks and places each
   of its keys at its own index plus the count of larger keys in every other
   chunk, and writes it there.

A row with at most `K` live columns selects all of them, already in column
order, so it starts at step 4. With `by_column`, the position `g` from step 3
is the output slot: each thread writes its selected columns there and the row
is done, so step 4's sort, chunk exchange and placement do not run.

Steps 2 and 3 would read every score twice more. Instead, once step 1 has
found the split bin, one pass keeps each thread's columns at or above it, in
column order, in dynamic shared memory, and steps 2 and 3 run over that list.
The candidates are the `K` selected columns and the rest of the split bin, so
a thread holds a few; a row whose split bin is too wide (a plateau), and a
thread that holds more than its slots, read the scores as before. The list
holds what the scores give in the same order, so the output does not change.

Every count is a histogram sum or a scan, and every slot is written by
exactly one thread at a position those counts determine, so one input always
gives one output, whatever order the CTAs and warps run in.

Every DSMEM producer and consumer are separated by a full `cluster_sync()`,
whose arrive releases and whose wait acquires at cluster scope: the
semantics `_ctopk_cluster_sync_cta_release` in `topk_cluster.mojo` documents
from the PTX ISA. compute-sanitizer's racecheck still reports "potential RAW"
hazards on one rank's stores into a peer's `pairs` and the peer's reads after
that barrier; it reports the same class on the shipped non-deterministic
cluster kernel at 16 ranks (a 128k-key row), and nothing at one rank, so
these are read as the tool not modelling cluster barriers.
"""

from std.atomic import Atomic, Ordering
from std.bit import log2_floor
from std.math import ceildiv
from std.memory import bitcast, unsafe_stack_allocation
from std.utils.static_tuple import StaticTuple

from max.gpu.sync import BLOCK_SCOPE

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.host import DeviceContext, Dim, FuncAttribute
from max.gpu.host.info import GPUInfo, _max_resident_clusters
from max.gpu.memory import external_memory
from max.gpu.sync import barrier, syncwarp
import max.gpu.primitives.block as block
import max.gpu.primitives.warp as warp
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_attributes,
)
from max.gpu.primitives.cluster import (
    block_rank_in_cluster,
    cluster_arrive,
    cluster_sync,
    cluster_wait,
    load_cluster_smem,
    store_cluster_smem,
)

from nn.topk_bitonic import (
    PERSISTENT_TOPK_MAX_N,
    RowBound,
    TopkSink,
    _assert_scores_16b_aligned,
    _phi_of,
    _warp_sum_u32,
)

comptime _DTOPK_BLOCK: Int = 512
comptime _DTOPK_KEYS: Int = PERSISTENT_TOPK_MAX_N
comptime _DTOPK_COARSE_BITS: Int = 12
comptime _DTOPK_BINS: Int = 1 << _DTOPK_COARSE_BITS
comptime _DTOPK_FINE_BITS: Int = 16 - _DTOPK_COARSE_BITS
comptime _DTOPK_FINE: Int = 1 << _DTOPK_FINE_BITS
# Round 0's bins a thread owns, and a group: the bins of one warp.
comptime _DTOPK_RUN: Int = _DTOPK_BINS // _DTOPK_BLOCK
comptime _DTOPK_GROUP: Int = _DTOPK_RUN * WARP_SIZE
comptime _DTOPK_GROUPS: Int = _DTOPK_BINS // _DTOPK_GROUP
# What a rank publishes after the fine round: its count above the split bin,
# then the split bin's 16 fine counts. The buffer has one word past them,
# which takes the counts of columns in neither, so counting needs no branch.
comptime _DTOPK_PUB: Int = 1 + _DTOPK_FINE
comptime _DTOPK_MAX_CS: Int = 16
# bf16 columns in a 16 B load.
comptime _DTOPK_VEC: Int = 8
# The key's low half carries `0xFFFF - g`, so `g` must fit below it.
comptime _DTOPK_G_MASK: UInt32 = 0xFFFF

comptime _DTOPK_CLUSTER_SIZES: List[Int] = [16, 8, 4, 2]

# Candidate list entry: `(raw bf16 bits << 16) | (column - the thread's first
# column)`, so a thread's slice may hold up to 64k columns.
comptime _DTOPK_ENTRY_IDX_BITS: Int = 16


@inline(.always)
def _dtopk_list_slots[CS: Int]() -> Int:
    """Candidate entries a thread holds. A row's candidates are its `K` top
    keys and the rest of the split bin, so a thread holds `K / (512 CS)` of
    them on average and the slots follow that, with room for the spread."""
    comptime if CS >= 8:
        return 8
    comptime if CS >= 2:
        return 16
    return 24


@inline(.always)
def _dtopk_list_bytes[CS: Int]() -> Int:
    """Dynamic shared memory the candidate list takes: one spare row takes
    the entries of a thread that holds more than its slots."""
    return (_dtopk_list_slots[CS]() + 1) * _DTOPK_BLOCK * 4


comptime _Group = SIMD[.uint32, _DTOPK_VEC]


@inline(.always)
def _dtopk_cached[CS: Int]() -> Int:
    """Groups a thread keeps in registers across the passes. At eight ranks
    or more a thread holds at most a few groups, and every copy of a pass body
    the kernel unrolls is code each CTA fetches cold, so two is faster than
    four. At four ranks or fewer the re-reads cost more than the code."""
    comptime if CS >= 8:
        return 2
    return 4


@inline(.always)
def _dtopk_sort_items[L: Int]() -> Int:
    """Keys a sorting thread holds for a chunk of `L`: one while the chunk
    fits the block, so the steps run over as many threads as there are keys.
    """
    return max(1, L // _DTOPK_BLOCK)


comptime _Raw = SIMD[.uint32, _DTOPK_VEC // 2]


@inline(.always)
def _dtopk_load_raw(row: ImmPointer[BFloat16, _], col: Int) -> _Raw:
    """Columns `[col, col + 8)` as read, one 16 B load; see `_dtopk_load`."""
    return bitcast[.uint32, _DTOPK_VEC // 2](
        row.unsafe_load[width=_DTOPK_VEC, alignment=16](col)
    )


@inline(.always)
def _dtopk_load(row: ImmPointer[BFloat16, _], col: Int) -> _Group:
    """`phi16` of columns `[col, col + 8)`, one 16 B load.

    `col` is a multiple of 8 below the row's live bound, and the row stride
    is a multiple of 8 at least that bound, so the group lies inside the row.
    """
    return _phi_of[.bfloat16, .uint16, _DTOPK_VEC](
        bitcast[.uint16, _DTOPK_VEC](
            row.unsafe_load[width=_DTOPK_VEC, alignment=16](col)
        )
    ).cast[.uint32]()


@inline(.always)
def _dtopk_cas[T: Int, a: Int, b: Int](mut v: SIMD[.uint32, T], desc: Bool):
    """Orders lanes `a < b` of `v`: the larger first when `desc`."""
    var hi = max(v[a], v[b])
    var lo = min(v[a], v[b])
    v[a] = hi if desc else lo
    v[b] = lo if desc else hi


@inline(.always)
def _dtopk_sort_desc[
    L: Int, b_origin: MutOrigin
](
    keys_in: SIMD[.uint32, _dtopk_sort_items[L]()],
    buf: Pointer[UInt32, b_origin, address_space=.shared],
) -> SIMD[.uint32, _dtopk_sort_items[L]()]:
    """Bitonic sort of `L` keys, descending.

    Thread `t < L / T` holds positions `[T t, T t + T)` and gets them back
    sorted; the rest of the block only joins the barriers, which every thread
    must call. Partners inside a thread compare in registers, inside a warp
    through shuffles, and across warps through `buf`, which needs `2 * L`
    words: alternating halves lets one barrier per cross-warp step stand in
    for two.

    A block whose merge direction is ascending is sorted as the complement of
    its keys descending, so every step of a level spanning threads applies
    one rule: the lower position keeps the larger key.
    """
    comptime T = _dtopk_sort_items[L]()
    comptime assert L % T == 0 and L // T <= _DTOPK_BLOCK
    var tid = thread_idx.x
    var active = tid < L // T
    # Shuffles need whole warps: a chunk shorter than a warp still runs one.
    var wactive = tid < max(L // T, WARP_SIZE)
    var i0 = T * tid
    var v = keys_in
    var flip = 0
    comptime for ls in range(1, log2_floor(L) + 1):
        comptime s = 1 << ls
        comptime if s < T:
            # Directions are per position inside the thread, known at compile
            # time since `i0` is a multiple of `T`.
            if active:
                comptime for step in range(ls):
                    comptime d = 1 << (ls - 1 - step)
                    comptime for a in range(T):
                        comptime if (a & d) == 0:
                            _dtopk_cas[T, a, a + d](v, (a & s) == 0)
        else:
            var mask = SIMD[.uint32, T](UInt32.max if (i0 & s) != 0 else 0)
            v ^= mask
            comptime for step in range(ls):
                comptime d = 1 << (ls - 1 - step)
                comptime if d < T:
                    if active:
                        comptime for a in range(T):
                            comptime if (a & d) == 0:
                                _dtopk_cas[T, a, a + d](v, True)
                else:
                    var p = v
                    comptime if d < T * WARP_SIZE:
                        if wactive:
                            comptime for a in range(T):
                                p[a] = warp.shuffle_xor(v[a], UInt32(d // T))
                    else:
                        var half = buf.unsafe_offset(flip * L)
                        if active:
                            half.unsafe_store[width=T](i0, v)
                        barrier()
                        if active:
                            p = half.unsafe_load[width=T](i0 ^ d)
                        flip ^= 1
                    if active:
                        v = max(v, p) if (i0 & d) == 0 else min(v, p)
            v ^= mask
    return v


@inline(.always)
def _dtopk_place[
    S: TopkSink,
    //,
    CS: Int,
    POISON: Int,
    x_origin: MutOrigin,
    c_origin: MutOrigin,
    a_origin: MutOrigin,
    p_origin: MutOrigin,
](
    keys: SIMD[.uint32, _dtopk_sort_items[_DTOPK_KEYS // CS]()],
    xbuf: Pointer[UInt32, x_origin, address_space=.shared],
    chunk: Pointer[UInt32, c_origin, address_space=.shared],
    allk: Pointer[UInt32, a_origin, address_space=.shared],
    pairs: Pointer[UInt32, p_origin, address_space=.shared],
    sink: S,
    out_base: Int,
    rank: Int,
    M: Int,
    K: Int,
    cols_are_g: Bool,
):
    """Sorts this rank's chunk of keys and writes each to its output slot.

    `keys` are thread `t`'s positions `[T t, T t + T)` of the chunk, `0`
    where a position holds no key: a real key's low half is at least
    `0xFFFF - 2047`, so `0` sorts below every one. A key's column is `g`
    itself when `cols_are_g`, else `pairs[2 (g - rank L) + 1]`. Every rank
    must call this, cluster-uniformly; it ends with this rank's part of the
    cluster's last barrier.
    """
    comptime L = _DTOPK_KEYS // CS
    comptime T = _dtopk_sort_items[L]()
    var tid = thread_idx.x
    var sorted = _dtopk_sort_desc[L](keys, xbuf)
    if tid < L // T:
        chunk.unsafe_store[width=T](T * tid, sorted)
    comptime if CS > 1:
        cluster_sync()
        # Every rank gathers every sorted chunk, then lets the cluster go:
        # nothing reads a peer's shared memory after this. The arrive has to
        # release those reads -- a peer's matching wait is what keeps its
        # shared memory alive until they land, so the relaxed form would let it
        # leave first.
        comptime per = _DTOPK_KEYS // _DTOPK_BLOCK
        var w = per * tid
        allk.unsafe_store[width=per, alignment=16](
            w,
            load_cluster_smem[.uint32, per](
                chunk.unsafe_offset(w % L), UInt32(w // L)
            ),
        )
        cluster_arrive()
        barrier()
    else:
        barrier()

    # A key's slot is its index in its own chunk plus the keys above it in
    # every other chunk, found by binary search. `tpk` threads share a key,
    # each searching every `tpk`-th chunk.
    comptime tpk = max(1, _DTOPK_BLOCK // L)
    comptime kpt = max(1, L // _DTOPK_BLOCK)
    var sub = tid % tpk
    comptime for kk in range(kpt):
        var li = tid // tpk + kk * (_DTOPK_BLOCK // tpk)
        var key = chunk.unsafe_offset(li)[]
        var above = UInt32(0)
        comptime if CS > 1:
            comptime for c0 in range(0, CS, tpk):
                var c = c0 + sub
                if c < CS and c != rank:
                    var arr = allk.unsafe_offset(c * L)
                    var pos = 0
                    comptime for st in range(log2_floor(L) + 1):
                        comptime step = L >> st
                        if (
                            pos + step <= L
                            and arr.unsafe_offset(pos + step - 1)[] > key
                        ):
                            pos += step
                    above += UInt32(pos)
            comptime for o in range(log2_floor(tpk)):
                above += warp.shuffle_xor(above, UInt32(1 << o))
        if sub == 0 and key != 0:
            var g = Int(_DTOPK_G_MASK - (key & _DTOPK_G_MASK))
            # The mask is the identity on a real key, which is in this
            # chunk; it keeps the load in bounds where the compiler hoists
            # it above the test, as it does in the one-rank instantiation.
            var col = Int32(g) if cols_are_g else Int32(
                Int(pairs.unsafe_offset(2 * ((g - rank * L) & (L - 1)) + 1)[])
            )
            comptime if POISON == 1:
                col += 1
            sink.store(out_base + li + Int(above), col)
    # Slots past the selection.
    var q = rank * L + tid
    while q < (rank + 1) * L:
        if q >= M and q < K:
            sink.store(out_base + q, Int32(-1))
        q += _DTOPK_BLOCK
    comptime if CS > 1:
        cluster_wait()


@inline(.always)
def _dtopk_live(lo: Int, hi: Int, gi: Int) -> Int:
    """Live columns of a thread's group `gi`, for its range `[lo, hi)`."""
    return min(_DTOPK_VEC, max(0, hi - lo - gi * _DTOPK_VEC))


@inline(.always)
def _dtopk_hist_group[
    h_origin: MutOrigin
](
    phi: _Group,
    live: Int,
    hist: Pointer[UInt32, h_origin, address_space=.shared],
):
    """Counts a group into round 0's bins; dead columns go to the spare bin."""
    comptime for j in range(_DTOPK_VEC):
        var b = Int(phi[j] >> UInt32(_DTOPK_FINE_BITS))
        _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[ordering=.relaxed](
            hist.unsafe_offset(b if j < live else _DTOPK_BINS),
            UInt32(1),
        )


@inline(.always)
def _dtopk_fine_group[
    u_origin: MutOrigin
](
    phi: _Group,
    live: Int,
    split: UInt32,
    mut n_above: UInt32,
    pub: Pointer[UInt32, u_origin, address_space=.shared],
):
    """Counts a group's columns above the split bin, and its columns in the
    split bin into their fine bins; the rest go to the spare word."""
    comptime for j in range(_DTOPK_VEC):
        var cb = phi[j] >> UInt32(_DTOPK_FINE_BITS)
        var ok = j < live
        n_above += UInt32(1) if ok and cb > split else UInt32(0)
        var w = 1 + Int(phi[j] & UInt32(_DTOPK_FINE - 1))
        _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[ordering=.relaxed](
            pub.unsafe_offset(w if ok and cb == split else _DTOPK_PUB),
            UInt32(1),
        )


@inline(.always)
def _dtopk_count_group(
    phi: _Group, live: Int, t: UInt32, mut n_gt: UInt32, mut n_eq: UInt32
):
    """Counts a group's columns above and at the threshold."""
    comptime for j in range(_DTOPK_VEC):
        var ok = j < live
        n_gt += UInt32(1) if ok and phi[j] > t else UInt32(0)
        n_eq += UInt32(1) if ok and phi[j] == t else UInt32(0)


@inline(.always)
def _dtopk_emit_group[
    CS: Int, p_origin: MutOrigin
](
    phi: _Group,
    live: Int,
    col0: Int,
    t: UInt32,
    take: UInt32,
    mut eq_i: UInt32,
    mut g: UInt32,
    pairs: Pointer[UInt32, p_origin, address_space=.shared],
):
    """Delivers a group's selected `(key, column)` pairs to the ranks that
    own their positions, in column order."""
    comptime L = _DTOPK_KEYS // CS
    comptime for j in range(_DTOPK_VEC):
        if j < live:
            var phi_j = phi[j]
            var sel = phi_j > t
            if phi_j == t:
                sel = eq_i < take
                eq_i += 1
            if sel:
                var pair = SIMD[.uint32, 2](
                    (phi_j << 16) | (_DTOPK_G_MASK - g), UInt32(col0 + j)
                )
                var slot = 2 * (Int(g) % L)
                comptime if CS > 1:
                    store_cluster_smem[.uint32, 2](
                        pairs.unsafe_offset(slot), UInt32(Int(g) // L), pair
                    )
                else:
                    pairs.unsafe_store[width=2, alignment=8](slot, pair)
                g += 1


@inline(.always)
def _dtopk_phi16(b: UInt32) -> UInt32:
    """`phi16` of a raw bf16 pattern held in the low half of `b`."""
    return (b ^ ((UInt32(0) - (b >> 15)) | UInt32(0x8000))) & UInt32(0xFFFF)


@inline(.always)
def _dtopk_collect[
    CS: Int, GUARD: Bool, l_origin: MutOrigin
](
    raw: _Raw,
    live: Int,
    gi: Int,
    lo: UInt32,
    width: UInt32,
    mut nc: UInt32,
    cands: Pointer[UInt32, l_origin, address_space=.shared],
):
    """Appends a group's columns that reach the split bin to this thread's
    list, in column order, as `(raw bits << 16) | index in the thread`.

    The test is on the raw bits `b`: `phi16(b) >= thr` is one unsigned range
    test `b - lo < width`, so a column that is not a candidate costs no
    `phi16`. An entry past the last slot goes to the spare row and `nc` keeps
    counting. `GUARD` checks the group's live columns; only a thread's last
    group can be short.
    """
    comptime SLOTS = UInt32(_dtopk_list_slots[CS]())
    var b = bitcast[.uint16, _DTOPK_VEC](raw).cast[.uint32]()
    comptime for j in range(_DTOPK_VEC):
        comptime if GUARD:
            if j >= live:
                continue
        if b[j] - lo < width:
            cands.unsafe_offset(
                Int(min(nc, SLOTS)) * _DTOPK_BLOCK + thread_idx.x
            )[] = (b[j] << 16) | UInt32(gi * _DTOPK_VEC + j)
            nc += 1


@inline(.always)
def _dtopk_emit_one[
    CS: Int, p_origin: MutOrigin
](
    phi_j: UInt32,
    col: Int,
    t: UInt32,
    take: UInt32,
    mut eq_i: UInt32,
    mut g: UInt32,
    pairs: Pointer[UInt32, p_origin, address_space=.shared],
):
    """`_dtopk_emit_group` for one column."""
    comptime L = _DTOPK_KEYS // CS
    var sel = phi_j > t
    if phi_j == t:
        sel = eq_i < take
        eq_i += 1
    if sel:
        var pair = SIMD[.uint32, 2](
            (phi_j << 16) | (_DTOPK_G_MASK - g), UInt32(col)
        )
        var slot = 2 * (Int(g) % L)
        comptime if CS > 1:
            store_cluster_smem[.uint32, 2](
                pairs.unsafe_offset(slot), UInt32(Int(g) // L), pair
            )
        else:
            pairs.unsafe_store[width=2, alignment=8](slot, pair)
        g += 1


@inline(.always)
def _dtopk_store_by_column[
    S: TopkSink, //, POISON: Int
](
    phi_j: UInt32,
    col: Int,
    t: UInt32,
    take: UInt32,
    mut eq_i: UInt32,
    mut g: UInt32,
    sink: S,
    out_base: Int,
):
    """Writes one column to its slot if it is selected. In column order the
    slot is `g`, the column's position among the row's selected columns, so
    nothing crosses the cluster."""
    var sel = phi_j > t
    if phi_j == t:
        sel = eq_i < take
        eq_i += 1
    if sel:
        sink.store(out_base + Int(g), Int32(col + (1 if POISON == 1 else 0)))
        g += 1


@inline(.always)
def _topk_cluster_det_impl[
    S: TopkSink,
    c_origin: MutOrigin,
    //,
    CS: Int,
    COMPACT: Bool,
    POISON: Int = 0,
    BY_COLUMN: Bool = False,
](
    in_scores: ImmPointer[BFloat16, _],
    sink: S,
    N: Int,
    K: Int,
    count: Int,
    row_idx: Int,
    rank: Int,
    cands: Pointer[UInt32, c_origin, address_space=.shared],
):
    """The kernel body: one row per cluster; see the module docstring.

    `count` is the row's live column count, already clamped to `[0, N]`;
    `rank` is this CTA's rank in the row's cluster. `cands` is the candidate
    list's shared memory, `_dtopk_list_bytes[CS]()` bytes, which a launch
    without `COMPACT` never reads. `POISON` plants one fault, for tests that
    hold their oracle to catching it: 1 writes every column one too high.
    `BY_COLUMN` writes the selection in ascending column order: the slot of
    a selected column is its position `g`, so the sort and the chunk
    exchange that rank the slots by score are skipped.
    """
    comptime L = _DTOPK_KEYS // CS
    comptime T = _dtopk_sort_items[L]()
    var tid = thread_idx.x
    var row = in_scores.unsafe_offset(row_idx * N)
    var out_base = row_idx * K

    # One spare bin past the histogram takes the dead columns' counts.
    var hist = unsafe_stack_allocation[
        _DTOPK_BINS + 4, UInt32, alignment=16, address_space=.shared
    ]()
    # `(key, column)` of each position of this rank's chunk, written by the
    # rank that selected it.
    var pairs = unsafe_stack_allocation[
        2 * L, UInt32, alignment=16, address_space=.shared
    ]()
    var chunk = unsafe_stack_allocation[
        L, UInt32, alignment=16, address_space=.shared
    ]()
    # Once the threshold is known nothing reads the histogram again, so the
    # sort's exchange buffer and the gathered chunks take it over.
    comptime assert 2 * L + (_DTOPK_KEYS if CS > 1 else 0) <= _DTOPK_BINS
    var xbuf = hist
    var allk = hist.unsafe_offset(_DTOPK_BINS - _DTOPK_KEYS)
    @__address_space(.shared)
    var wsum_storage = Array[UInt32, _DTOPK_GROUPS](uninitialized=True)
    var wsum = wsum_storage.unsafe_ptr()
    @__address_space(.shared)
    var pub_storage = Array[UInt32, _DTOPK_PUB + 1](uninitialized=True)
    var pub = pub_storage.unsafe_ptr()
    @__address_space(.shared)
    var peers_storage = Array[UInt32, _DTOPK_PUB * _DTOPK_MAX_CS](
        uninitialized=True
    )
    var peers = peers_storage.unsafe_ptr()
    # [0] split group, [1] count above it, [2] split bin, then fine bin, [3]
    # count above the split bin, [4] threshold `phi16`, [5] where this rank's
    # positions start, [6] how many of its threshold columns it takes, [7]
    # count above the threshold, [8] columns in the split bin.
    @__address_space(.shared)
    var ctl_storage = Array[UInt32, 9](uninitialized=True)
    var ctl = ctl_storage.unsafe_ptr()

    var a = SIMD[.uint32, T](0)
    var select_all = count <= K
    comptime if BY_COLUMN:
        if select_all:
            # Slot `q` holds column `q`; each rank fills its own `L` slots,
            # so the ranks never meet.
            var q = rank * L + tid
            while q < (rank + 1) * L:
                if q < K:
                    var c = q + (1 if POISON == 1 else 0)
                    sink.store(out_base + q, Int32(c) if q < count else -1)
                q += _DTOPK_BLOCK
            return
    if select_all:
        # Every live column fits: the selection is the whole row in column
        # order, so `g` is the column and rank `r` loads its own chunk. The
        # launcher guarantees `N >= _DTOPK_KEYS`, so every position is inside
        # the row and the load need not wait for the bound; positions past
        # it are dropped.
        #
        # TODO(DISTINF-832): the keys are built without branches because
        # with the general path's equivalent load under a per-key branch,
        # the one-rank instantiation writes wrong slots (2045 of 2048 at a
        # 4000-key row, every run). Ruled out: both branch-free forms are
        # correct; a `barrier()` after the guarded load is correct too;
        # racecheck is clean at one rank; the PTX of both forms issues the
        # loads after the same `bar.sync`, predicated or `selp`'d, and so
        # does the SASS. What differs is the SASS's reconvergence: the
        # branchy form opens one `BSSY B0` in the prologue and closes it
        # only after the guarded loads, so the selection's barriers and
        # loads all run inside one open scope, which the branch-free form
        # does not have. That points at ptxas, not a missing fence; the
        # dispatch never runs one rank, and the tests cover every size.
        var active = tid < L // T
        var g0 = rank * L + T * (tid % (L // T))
        var phi = _phi_of[.bfloat16, .uint16, T](
            bitcast[.uint16, T](row.unsafe_load[width=T](g0))
        ).cast[.uint32]()
        comptime for j in range(T):
            var key = (phi[j] << 16) | (_DTOPK_G_MASK - UInt32(g0 + j))
            a[j] = key if active and g0 + j < count else UInt32(0)
    else:
        # This rank's slice, in 16 B units balanced over the ranks, and this
        # thread's contiguous share of it: column order is (thread, column).
        var units = ceildiv(count, _DTOPK_VEC)
        var base_units = units // CS
        var extra = units - base_units * CS
        var lo = (rank * base_units + min(rank, extra)) * _DTOPK_VEC
        var hi = min(
            lo + (base_units + (1 if rank < extra else 0)) * _DTOPK_VEC,
            count,
        )
        var per_thread = ceildiv(
            ceildiv(max(hi - lo, 0), _DTOPK_VEC), _DTOPK_BLOCK
        )
        var my_lo = min(lo + tid * per_thread * _DTOPK_VEC, hi)
        var my_hi = min(my_lo + per_thread * _DTOPK_VEC, hi)
        var ng = ceildiv(my_hi - my_lo, _DTOPK_VEC)
        # A thread's first groups stay in registers for every pass; only a
        # thread with more re-reads the rest, from L1 after the first pass.
        comptime CACHED = _dtopk_cached[CS]()
        var cached = Array[_Group, CACHED](fill=_Group(0))
        comptime for gi in range(CACHED):
            if gi < ng:
                cached[gi] = _dtopk_load(row, my_lo + gi * _DTOPK_VEC)

        comptime run = _DTOPK_RUN
        hist.unsafe_store[width=run, alignment=16](
            run * tid, SIMD[.uint32, run](0)
        )
        # The spare words too: nothing reads them, but a count that is never
        # zeroed is one refactor away from being read.
        if tid == 0:
            hist.unsafe_offset(_DTOPK_BINS)[] = 0
        if tid <= _DTOPK_PUB:
            pub.unsafe_offset(tid)[] = 0
        barrier()

        comptime for gi in range(CACHED):
            if gi < ng:
                _dtopk_hist_group(
                    cached[gi], _dtopk_live(my_lo, my_hi, gi), hist
                )
        for gi in range(CACHED, ng):
            _dtopk_hist_group(
                _dtopk_load(row, my_lo + gi * _DTOPK_VEC),
                _dtopk_live(my_lo, my_hi, gi),
                hist,
            )
        barrier()

        # Warp `w`'s threads own the bins of group `w`.
        var mine = hist.unsafe_load[width=run, alignment=16](run * tid)
        var wtot = _warp_sum_u32(mine.reduce_add())
        if lane_id() == 0:
            wsum.unsafe_offset(Int(warp_id()))[] = wtot
        comptime if CS > 1:
            cluster_sync()
        else:
            barrier()

        var need = UInt32(K)
        # Lane `l` of warp 0 takes group `_DTOPK_GROUPS - 1 - l`, so a prefix
        # over lanes is a suffix over groups.
        comptime assert _DTOPK_GROUPS <= WARP_SIZE
        if warp_id() == 0:
            var grp = _DTOPK_GROUPS - 1 - Int(lane_id())
            var gv = UInt32(0)
            if grp >= 0:
                comptime if CS > 1:
                    comptime for p in range(CS):
                        gv += load_cluster_smem[.uint32, 1](
                            wsum.unsafe_offset(grp), UInt32(p)
                        )[0]
                else:
                    gv = wsum.unsafe_offset(grp)[]
            var gincl = warp.prefix_sum(gv)
            var gexcl = gincl - gv
            if grp >= 0 and gexcl < need and need <= gincl:
                ctl[] = UInt32(grp)
                ctl.unsafe_offset(1)[] = gexcl
        barrier()
        var split_group = Int(ctl[])
        var above_group = ctl.unsafe_offset(1)[]

        # The split group's bins, the top one first.
        var bv = UInt32(0)
        var bin = split_group * _DTOPK_GROUP + _DTOPK_GROUP - 1 - tid
        if tid < _DTOPK_GROUP:
            comptime if CS > 1:
                comptime for p in range(CS):
                    bv += load_cluster_smem[.uint32, 1](
                        hist.unsafe_offset(bin), UInt32(p)
                    )[0]
            else:
                bv = hist.unsafe_offset(bin)[]
        var bincl = block.prefix_sum[block_size=_DTOPK_BLOCK](bv)
        var bexcl = bincl - bv
        var need_g = need - above_group
        if tid < _DTOPK_GROUP and bexcl < need_g and need_g <= bincl:
            ctl.unsafe_offset(2)[] = UInt32(bin)
            ctl.unsafe_offset(3)[] = above_group + bexcl
            ctl.unsafe_offset(8)[] = bv
        barrier()
        var split = ctl.unsafe_offset(2)[]
        var above_split = ctl.unsafe_offset(3)[]

        # One pass over the scores keeps the columns at or above the split
        # bin, and the three passes below read that list. Every rank sums the
        # same histograms, so all of them agree on whether the row has few
        # enough candidates for the list: a plateau puts the whole row in the
        # split bin, and such a row keeps the passes over the scores. A thread
        # with more candidates than slots does the same for its own slice.
        comptime SLOTS = _dtopk_list_slots[CS]()
        var nc = UInt32(0)
        var list_ok = False
        comptime if COMPACT:
            if above_split + ctl.unsafe_offset(8)[] <= UInt32(
                _DTOPK_BLOCK * CS * SLOTS // 4
            ):
                var thr = split << UInt32(_DTOPK_FINE_BITS)
                var lo = thr - UInt32(0x8000) if thr >= UInt32(
                    0x8000
                ) else UInt32(0)
                var width = (
                    UInt32(0x8000) - lo if thr
                    >= UInt32(0x8000) else UInt32(0x10000) - thr
                )
                for gi in range(ng - 1):
                    _dtopk_collect[CS, False](
                        _dtopk_load_raw(row, my_lo + gi * _DTOPK_VEC),
                        _DTOPK_VEC,
                        gi,
                        lo,
                        width,
                        nc,
                        cands,
                    )
                if ng > 0:
                    _dtopk_collect[CS, True](
                        _dtopk_load_raw(row, my_lo + (ng - 1) * _DTOPK_VEC),
                        _dtopk_live(my_lo, my_hi, ng - 1),
                        ng - 1,
                        lo,
                        width,
                        nc,
                        cands,
                    )
                list_ok = nc <= UInt32(SLOTS)

        var n_above = UInt32(0)
        if list_ok:
            for s in range(Int(nc)):
                var e = cands.unsafe_offset(s * _DTOPK_BLOCK + tid)[]
                var phi_e = _dtopk_phi16(e >> UInt32(_DTOPK_ENTRY_IDX_BITS))
                var cb = phi_e >> UInt32(_DTOPK_FINE_BITS)
                n_above += UInt32(1) if cb > split else UInt32(0)
                var w = 1 + Int(phi_e & UInt32(_DTOPK_FINE - 1))
                _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[
                    ordering=.relaxed
                ](
                    pub.unsafe_offset(w if cb == split else _DTOPK_PUB),
                    UInt32(1),
                )
        else:
            comptime for gi in range(CACHED):
                if gi < ng:
                    _dtopk_fine_group(
                        cached[gi],
                        _dtopk_live(my_lo, my_hi, gi),
                        split,
                        n_above,
                        pub,
                    )
            for gi in range(CACHED, ng):
                _dtopk_fine_group(
                    _dtopk_load(row, my_lo + gi * _DTOPK_VEC),
                    _dtopk_live(my_lo, my_hi, gi),
                    split,
                    n_above,
                    pub,
                )
        n_above = _warp_sum_u32(n_above)
        if lane_id() == 0:
            _ = Atomic[UInt32, scope=BLOCK_SCOPE].fetch_add[ordering=.relaxed](
                pub, n_above
            )
        comptime if CS > 1:
            cluster_sync()
            if tid < _DTOPK_PUB * CS:
                peers.unsafe_offset(tid)[] = load_cluster_smem[.uint32, 1](
                    pub.unsafe_offset(tid % _DTOPK_PUB),
                    UInt32(tid // _DTOPK_PUB),
                )[0]
            comptime if BY_COLUMN:
                # In column order these are the last reads of a peer's
                # shared memory. The arrive releases them; each peer's wait
                # before it exits keeps its shared memory alive until they
                # land.
                cluster_arrive()
        else:
            barrier()
            if tid < _DTOPK_PUB:
                peers.unsafe_offset(tid)[] = pub.unsafe_offset(tid)[]
        barrier()

        # The threshold, and which ranks take how many columns at it. Every
        # rank reads the same published counts, so every rank agrees.
        comptime assert _DTOPK_FINE <= WARP_SIZE and CS <= WARP_SIZE
        if warp_id() == 0:
            var lane = Int(lane_id())
            # Lane `l` takes fine bin `15 - l`: a prefix over lanes is a
            # suffix over the split bin's values.
            var fb = _DTOPK_FINE - 1 - lane
            var h = UInt32(0)
            if fb >= 0:
                comptime for p in range(CS):
                    h += peers.unsafe_offset(p * _DTOPK_PUB + 1 + fb)[]
            var hincl = above_split + warp.prefix_sum(h)
            if fb >= 0 and hincl - h < need and need <= hincl:
                ctl.unsafe_offset(2)[] = UInt32(fb)
                ctl.unsafe_offset(7)[] = hincl - h
            syncwarp()
            var f = Int(ctl.unsafe_offset(2)[])
            var need_eq = need - ctl.unsafe_offset(7)[]
            # Lane `p` takes rank `p`: its columns above the threshold and
            # at it. The ranks below take their threshold columns first.
            var gt_p = UInt32(0)
            var eq_p = UInt32(0)
            if lane < CS:
                gt_p = peers.unsafe_offset(lane * _DTOPK_PUB)[]
                comptime for f2 in range(_DTOPK_FINE):
                    gt_p += peers.unsafe_offset(
                        lane * _DTOPK_PUB + 1 + f2
                    )[] if f2 > f else UInt32(0)
                eq_p = peers.unsafe_offset(lane * _DTOPK_PUB + 1 + f)[]
            var eq_before = warp.prefix_sum(eq_p) - eq_p
            var take_p = min(eq_p, need_eq - min(eq_before, need_eq))
            var sel_p = gt_p + take_p
            var g_before = warp.prefix_sum(sel_p) - sel_p
            if lane == rank:
                ctl.unsafe_offset(5)[] = g_before
                ctl.unsafe_offset(6)[] = take_p
            if lane == 0:
                ctl.unsafe_offset(4)[] = (
                    split << UInt32(_DTOPK_FINE_BITS)
                ) | UInt32(f)
        barrier()
        var t = ctl.unsafe_offset(4)[]
        var g_base = ctl.unsafe_offset(5)[]
        var take = ctl.unsafe_offset(6)[]

        # This thread's columns above and at the threshold, packed so one
        # scan places both.
        var n_gt = UInt32(0)
        var n_eq = UInt32(0)
        if list_ok:
            for s in range(Int(nc)):
                var phi_e = _dtopk_phi16(
                    cands.unsafe_offset(s * _DTOPK_BLOCK + tid)[]
                    >> UInt32(_DTOPK_ENTRY_IDX_BITS)
                )
                n_gt += UInt32(1) if phi_e > t else UInt32(0)
                n_eq += UInt32(1) if phi_e == t else UInt32(0)
        else:
            comptime for gi in range(CACHED):
                if gi < ng:
                    _dtopk_count_group(
                        cached[gi],
                        _dtopk_live(my_lo, my_hi, gi),
                        t,
                        n_gt,
                        n_eq,
                    )
            for gi in range(CACHED, ng):
                _dtopk_count_group(
                    _dtopk_load(row, my_lo + gi * _DTOPK_VEC),
                    _dtopk_live(my_lo, my_hi, gi),
                    t,
                    n_gt,
                    n_eq,
                )
        var packed = UInt64(n_gt) | (UInt64(n_eq) << 32)
        var pexcl = block.prefix_sum[block_size=_DTOPK_BLOCK, exclusive=True](
            packed
        )

        var eq_i = UInt32(pexcl >> 32)
        var g = g_base + UInt32(pexcl & 0xFFFFFFFF) + min(eq_i, take)
        comptime if BY_COLUMN:
            if list_ok:
                for s in range(Int(nc)):
                    var e = cands.unsafe_offset(s * _DTOPK_BLOCK + tid)[]
                    _dtopk_store_by_column[POISON](
                        _dtopk_phi16(e >> UInt32(_DTOPK_ENTRY_IDX_BITS)),
                        my_lo
                        + Int(e & UInt32((1 << _DTOPK_ENTRY_IDX_BITS) - 1)),
                        t,
                        take,
                        eq_i,
                        g,
                        sink,
                        out_base,
                    )
            else:
                comptime for gi in range(CACHED):
                    if gi < ng:
                        var phi = cached[gi]
                        var live = _dtopk_live(my_lo, my_hi, gi)
                        comptime for j in range(_DTOPK_VEC):
                            if j < live:
                                _dtopk_store_by_column[POISON](
                                    phi[j],
                                    my_lo + gi * _DTOPK_VEC + j,
                                    t,
                                    take,
                                    eq_i,
                                    g,
                                    sink,
                                    out_base,
                                )
                for gi in range(CACHED, ng):
                    var phi = _dtopk_load(row, my_lo + gi * _DTOPK_VEC)
                    var live = _dtopk_live(my_lo, my_hi, gi)
                    comptime for j in range(_DTOPK_VEC):
                        if j < live:
                            _dtopk_store_by_column[POISON](
                                phi[j],
                                my_lo + gi * _DTOPK_VEC + j,
                                t,
                                take,
                                eq_i,
                                g,
                                sink,
                                out_base,
                            )
            comptime if CS > 1:
                cluster_wait()
            return
        if list_ok:
            for s in range(Int(nc)):
                var e = cands.unsafe_offset(s * _DTOPK_BLOCK + tid)[]
                _dtopk_emit_one[CS](
                    _dtopk_phi16(e >> UInt32(_DTOPK_ENTRY_IDX_BITS)),
                    my_lo + Int(e & UInt32((1 << _DTOPK_ENTRY_IDX_BITS) - 1)),
                    t,
                    take,
                    eq_i,
                    g,
                    pairs,
                )
        else:
            comptime for gi in range(CACHED):
                if gi < ng:
                    _dtopk_emit_group[CS](
                        cached[gi],
                        _dtopk_live(my_lo, my_hi, gi),
                        my_lo + gi * _DTOPK_VEC,
                        t,
                        take,
                        eq_i,
                        g,
                        pairs,
                    )
            for gi in range(CACHED, ng):
                _dtopk_emit_group[CS](
                    _dtopk_load(row, my_lo + gi * _DTOPK_VEC),
                    _dtopk_live(my_lo, my_hi, gi),
                    my_lo + (gi) * _DTOPK_VEC,
                    t,
                    take,
                    eq_i,
                    g,
                    pairs,
                )

        # Every rank's pairs are in place once every rank has written them.
        comptime if CS > 1:
            cluster_sync()
        else:
            barrier()
        # Without branches; see the select-all load above.
        comptime for j in range(T):
            var pos = T * tid + j
            var kv = pairs.unsafe_offset(2 * (pos & (L - 1)))[]
            a[j] = kv if (pos < L and rank * L + pos < K) else UInt32(0)

    _dtopk_place[CS, POISON](
        a,
        xbuf,
        chunk,
        allk,
        pairs,
        sink,
        out_base,
        rank,
        count if select_all else K,
        K,
        select_all,
    )


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_DTOPK_BLOCK)),
)
@__llvm_metadata(`nvvm.minctasm`=SIMDLength(1))
@__name(t"topk_cluster_det_bounded_cs{CS}{'_col' if BY_COLUMN else ''}")
def _topk_cluster_det_bounded_kernel[
    CS: Int, RB: RowBound, COMPACT: Bool, BY_COLUMN: Bool = False
](
    in_scores: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    out_idxs: MutPointer[Int32, MutUnsafeUntrackedOrigin],
    N: Int32,
    K: Int32,
    row_bounds: RB,
):
    """`_topk_cluster_det_impl` with a per-row live-column bound."""
    with PDL():
        var bound, sink = row_bounds.row(block_idx.x, out_idxs)
        var rank = 0
        comptime if CS > 1:
            rank = Int(block_rank_in_cluster())
        _topk_cluster_det_impl[CS, COMPACT, BY_COLUMN=BY_COLUMN](
            in_scores,
            sink,
            Int(N),
            Int(K),
            min(Int(N), max(0, bound)),
            Int(block_idx.x),
            rank,
            external_memory[UInt32, address_space=.shared, alignment=16](),
        )


def topk_cluster_det_cluster_size[gpu: GPUInfo](rows: Int) -> Int:
    """The widest cluster that keeps every row resident in one wave, or 1.

    A rank holds an SM, so `rows` clusters of `CS` must fit the per-GPC
    packing of `_max_resident_clusters`. A GPU with no GPC layout gets 1.
    """
    comptime for cs in _DTOPK_CLUSTER_SIZES:
        comptime resident = _max_resident_clusters[gpu](cs)
        comptime if resident:
            if rows <= resident.value():
                return cs
    return 1


def topk_cluster_det[
    RB: RowBound
](
    ctx: DeviceContext,
    in_scores: ImmPointer[BFloat16, _],
    out_idxs: MutPointer[Int32, _],
    N: Int,
    K: Int,
    total_seq_len: Int,
    row_bounds: RB,
    cluster_size: Int,
    compact: Bool = True,
    by_column: Bool = False,
) raises:
    """Launches the deterministic cluster top-k, one row per `cluster_size`
    CTAs.

    Writes what `persistent_topk_block_split[ordered=False,
    deterministic=True]` writes for these rows, slot for slot, or with
    `by_column` the same set in ascending column order.

    Args:
        ctx: Device context.
        in_scores: Flat bf16 score buffer `[total_seq_len x N]`, 16 B aligned
            with `N` a multiple of 8 and at least `PERSISTENT_TOPK_MAX_N`.
        out_idxs: Output buffer `[total_seq_len x K]` (int32).
        N: Score columns per row (the row stride).
        K: Top-k count per row, at most `PERSISTENT_TOPK_MAX_N`.
        total_seq_len: Number of rows.
        row_bounds: Per-row live-column counts and output sinks.
        cluster_size: CTAs per row: 1, 2, 4, 8 or 16.
        compact: Whether a row with few candidates after round 0 compacts
            them; the output does not depend on it.
        by_column: Whether to write the selection in ascending column order
            instead of the ranked select's slot order. The set is the same
            and as reproducible; the sort and the second exchange are skipped.

    Raises:
        If `K` exceeds the selection width, the row stride is not a whole
        number of 16 B units of at least `PERSISTENT_TOPK_MAX_N` columns, or
        `cluster_size` is unsupported.
    """
    comptime assert (
        ctx.target._is_sm_9x_or_newer()
        and not ctx.target._is_sm_120x_or_newer()
    ), "topk_cluster_det needs thread-block clusters on NVIDIA SM90+"
    if total_seq_len <= 0 or K <= 0:
        return
    if K > PERSISTENT_TOPK_MAX_N:
        raise Error("topk_cluster_det selects at most ", PERSISTENT_TOPK_MAX_N)
    if N % 8 != 0 or N < PERSISTENT_TOPK_MAX_N:
        raise Error(
            (
                "topk_cluster_det needs a row stride of whole 16 B units and at"
                " least "
            ),
            PERSISTENT_TOPK_MAX_N,
            " columns",
        )
    _assert_scores_16b_aligned(in_scores, N, total_seq_len)
    var scores_k = in_scores.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_k = out_idxs.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # A thread's slice must fit the entry's column offset.
    var use_compact = compact and N <= _DTOPK_BLOCK * (
        (1 << _DTOPK_ENTRY_IDX_BITS) - 1
    )

    @inline(.always)
    def launch[CS: Int, COMPACT: Bool, BY_COLUMN: Bool]() raises {imm}:
        var cluster = Optional[Dim]()
        comptime if CS > 1:
            cluster = Optional[Dim](Dim(1, CS, 1))
        comptime smem = _dtopk_list_bytes[CS]() if COMPACT else 0
        ctx.enqueue_function[
            _topk_cluster_det_bounded_kernel[CS, RB, COMPACT, BY_COLUMN]
        ](
            scores_k,
            out_k,
            Int32(N),
            Int32(K),
            row_bounds,
            grid_dim=(total_seq_len, CS, 1),
            block_dim=_DTOPK_BLOCK,
            cluster_dim=cluster,
            shared_mem_bytes=smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
                UInt32(smem)
            ),
            attributes=pdl_launch_attributes(PDLLevel.ON),
        )

    @inline(.always)
    def launch_order[CS: Int, BY_COLUMN: Bool]() raises {imm}:
        if use_compact:
            launch[CS, True, BY_COLUMN]()
        else:
            launch[CS, False, BY_COLUMN]()

    @inline(.always)
    def launch_cs[CS: Int]() raises {imm}:
        if by_column:
            launch_order[CS, True]()
        else:
            launch_order[CS, False]()

    if cluster_size == 16:
        launch_cs[16]()
    elif cluster_size == 8:
        launch_cs[8]()
    elif cluster_size == 4:
        launch_cs[4]()
    elif cluster_size == 2:
        launch_cs[2]()
    elif cluster_size == 1:
        launch_cs[1]()
    else:
        raise Error(
            "topk_cluster_det: cluster_size must be 1, 2, 4, 8 or 16, got ",
            cluster_size,
        )
