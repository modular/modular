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
"""Several fp16 decode GEMVs of one inner size in one pass.

Target: AI100 (aic100); compiles for AI200 (aic200). Cores and HVX threads
come from the target.

`gemv.gemv_impl` streams one weight matrix: each HVX thread primes a tile,
runs its tiles through a two-slot ring, and the stage ends at a barrier, so
every GEMV pays a pipeline fill, an input staging, a store drain and the wait
for its slowest thread (the DDR does not serve the threads evenly, so the
slowest ends well after the median). The KDA layer runs six GEMVs on one
input and two more on two inputs back to back.

`glm53_multi_gemv` runs `NSEG` GEMVs `c[s][N_s] = a[s][K] @ b[s][N_s, K]^T`
as one stream of tiles per thread: a thread's tiles of every segment, in
segment order, go through one ring, so the next segment's first tile streams in
behind the current one's last and a thread that finishes its share early
starts the next segment's without a barrier. Every segment's rows are dealt
to cores and threads as `gemv_impl` deals them, and a row's dot product is
`gemv_impl`'s (the same fp32 accumulation over K in the same order), so each
output is bit-identical to the separate GEMV's.

The caller puts a barrier after the call when a later stage reads the outputs
on another core.
"""

from std.atomic import Atomic
from std.math import align_up, ceildiv
from std.utils import StaticTuple

from qaic_max.qshim import INVALID_UDMA_HANDLE, qshim_get_base_vtcm_addr
from qaic_max.sync import _relax, _syncht, sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic100,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..softmax.reduce import reduce_add
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    fmac_sf_hf,
    read_cycle_counter,
)
from qaic_max.dma import DMAOps
from .common import NUM_COMPUTE_THREADS
from .layer_common import F16Ptr
from .layer_trace import _STATE_OFFSET

comptime _LANES: Int = 64
"""fp16 lanes of one HVX vector; `K` must be a multiple."""

comptime _CHIP_INFLIGHT_BYTES: Int = 2 * 1024 * 1024
"""Weight bytes in flight across the chip at one tile per compute thread: the
DDR latency-bandwidth product the aic100 tuning (16 cores x 4 threads x 32 KiB)
settled on, held for aic200 as an untuned guess."""

comptime _TILE_BYTES: Int = _CHIP_INFLIGHT_BYTES // (
    DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS
)
"""Bytes of one tile transfer, when a tile is not `unroll` rows already."""


@always_inline
def _segment_of[
    NSEG: Int
](tiles_through: StaticTuple[Int, NSEG], g: Int) -> Tuple[Int, Int]:
    """`(segment, tile within it)` of a thread's tile `g`, given the running
    tile counts."""
    var seg = 0
    var before = 0
    comptime for s in range(NSEG - 1):
        if g >= tiles_through[s]:
            seg = s + 1
            before = tiles_through[s]
    return (seg, g - before)


@always_inline
def _pick_int[NSEG: Int](t: StaticTuple[Int, NSEG], seg: Int) -> Int:
    var out = t[0]
    comptime for s in range(1, NSEG):
        if seg == s:
            out = t[s]
    return out


@always_inline
def _pick_ptr[NSEG: Int](t: StaticTuple[F16Ptr, NSEG], seg: Int) -> F16Ptr:
    var out = t[0]
    comptime for s in range(1, NSEG):
        if seg == s:
            out = t[s]
    return out


@inline(.never)
def glm53_multi_gemv[
    num_cores: Int, NSEG: Int, same_a: Bool, unroll: Int = 8
](
    c: StaticTuple[F16Ptr, NSEG],
    a: StaticTuple[F16Ptr, NSEG],
    b: StaticTuple[F16Ptr, NSEG],
    rows: StaticTuple[Int, NSEG],
    K: Int,
):
    """`c[s] = a[s] @ b[s]^T` for every segment `s`, `b[s]` `[rows[s], K]`.

    With `same_a` every segment reads `a[0]`. HVX threads only; all of them
    must call it, as the input is staged behind a barrier."""
    var nsp_id = Int(npu_core_idx())
    var cores = min(Int(num_cores), Int(npu_num_cores()))
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return

    # A tile is one transfer: `unroll` rows, or when those are a few KiB (a
    # small K) enough of them to make a transfer of `_TILE_BYTES`, so a
    # thread's rows of a short-K segment arrive in one round trip rather than
    # one per `unroll` rows.
    var tile_rows = unroll * max(1, _TILE_BYTES // (unroll * K * 2))
    var aligned_tile_bytes = align_up(tile_rows * K * 2, HVX_VECTOR_SIZE)
    var a_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    var tile_ring = vtcm.alloc(NUM_COMPUTE_THREADS * 2 * aligned_tile_bytes)
    comptime a_slots = 1 if same_a else NSEG
    var a_buf = vtcm.alloc(a_slots * a_bytes)
    var my_ring = tile_ring.unsafe_offset(thread_id * 2 * aligned_tile_bytes)

    # This thread's rows of each segment, dealt as `gemv_impl` deals them, and
    # the running count of its tiles.
    var first = StaticTuple[Int, NSEG]()
    var last = StaticTuple[Int, NSEG]()
    var tiles_through = StaticTuple[Int, NSEG]()
    var total_tiles = 0
    comptime for s in range(NSEG):
        var per_nsp = ceildiv(rows[s], cores)
        var nsp_start = nsp_id * per_nsp
        var nsp_end = min(nsp_start + per_nsp, rows[s])
        var per_thread = ceildiv(
            max(nsp_end - nsp_start, 0), NUM_COMPUTE_THREADS
        )
        var t_start = nsp_start + thread_id * per_thread
        var t_end = max(min(t_start + per_thread, nsp_end), t_start)
        first[s] = t_start
        last[s] = t_end
        total_tiles += ceildiv(t_end - t_start, tile_rows)
        tiles_through[s] = total_tiles

    # The first tile streams in while the input is staged.
    var handle: UInt32 = 0
    if total_tiles > 0:
        var at = _segment_of(tiles_through, 0)
        var j = _pick_int(first, at[0]) + at[1] * tile_rows
        handle = DMAOps.submit_linear(
            UInt32(thread_id),
            _pick_ptr(b, at[0]).unsafe_offset(j * K).unsafe_bitcast[UInt8](),
            UInt32(min(tile_rows, _pick_int(last, at[0]) - j) * K * 2),
            my_ring,
            True,
            0,
        )
    if thread_id == 0:
        comptime for s in range(a_slots):
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    UInt32(0),
                    a[s].unsafe_bitcast[UInt8](),
                    UInt32(K * 2),
                    a_buf.unsafe_offset(s * a_bytes),
                    True,
                    0,
                )
            )
    sync_hvx_threads(UInt32(thread_id))

    var k_vecs = K // _LANES
    for g in range(total_tiles):
        var next_handle: UInt32 = 0
        if g + 1 < total_tiles:
            var nat = _segment_of(tiles_through, g + 1)
            var nj = _pick_int(first, nat[0]) + nat[1] * tile_rows
            next_handle = DMAOps.submit_linear(
                UInt32(thread_id),
                _pick_ptr(b, nat[0])
                .unsafe_offset(nj * K)
                .unsafe_bitcast[UInt8](),
                UInt32(min(tile_rows, _pick_int(last, nat[0]) - nj) * K * 2),
                my_ring.unsafe_offset(((g + 1) & 1) * aligned_tile_bytes),
                True,
                0,
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        var at = _segment_of(tiles_through, g)
        var seg = at[0]
        var j0 = _pick_int(first, seg) + at[1] * tile_rows
        var rows_this = min(tile_rows, _pick_int(last, seg) - j0)
        var out = _pick_ptr(c, seg)
        var a_vtcm = a_buf.unsafe_offset(
            0 if same_a else seg * a_bytes
        ).unsafe_bitcast[Float16]()
        var b_tile = my_ring.unsafe_offset(
            (g & 1) * aligned_tile_bytes
        ).unsafe_bitcast[Float16]()

        var u = 0
        while u + unroll <= rows_this:
            var acc: StaticTuple[SIMD[.float32, _LANES], unroll] = {
                fill = SIMD[.float32, _LANES](0)
            }
            for k_vec in range(k_vecs):
                var k_off = k_vec * _LANES
                var av = a_vtcm.unsafe_load[width=_LANES](k_off)
                comptime for uu in range(unroll):
                    var bv = b_tile.unsafe_load[width=_LANES](
                        (u + uu) * K + k_off
                    )
                    acc[uu] = fmac_sf_hf[DType.float16, _LANES](acc[uu], av, bv)
            var vals = SIMD[DType.float16, unroll](0)
            comptime for uu in range(unroll):
                vals[uu] = reduce_add(acc[uu])[0].cast[DType.float16]()
            out.unsafe_store[width=unroll](j0 + u, vals)
            u += unroll
        while u < rows_this:
            var acc = SIMD[.float32, _LANES](0)
            for k_vec in range(k_vecs):
                var k_off = k_vec * _LANES
                var av = a_vtcm.unsafe_load[width=_LANES](k_off)
                var bv = b_tile.unsafe_load[width=_LANES](u * K + k_off)
                acc = fmac_sf_hf[DType.float16, _LANES](acc, av, bv)
            out.unsafe_offset(j0 + u)[] = reduce_add(acc)[0].cast[
                DType.float16
            ]()
            u += 1


# ===----------------------------------------------------------------------=== #
# Resident stream: T4 pulls a GEMV's weights into VTCM while the HVX threads
# are elsewhere; the compute threads read them as they land.
# ===----------------------------------------------------------------------=== #

comptime _ARENA_OFF: Int = 3 * 1024 * 1024
"""Where the resident weights start, from the VTCM base: above everything the
layer's stages touch (2.3 MiB at most on core 0 on aic100)."""
comptime _ARENA_END: Int = DRAGONFLY_VTCM_BYTES - _STATE_OFFSET
"""Where the arena ends: the stamp state (`GLM53_STATE_OFFSET` under the top)."""
comptime _LAST_GROUP_BYTES: Int = 2 * 1024 * 1024
comptime _GROUP_BYTES: Int = (
    _LAST_GROUP_BYTES if is_aic100() else _ARENA_END
    - _ARENA_OFF
    - _LAST_GROUP_BYTES
)
"""The slice of a group of GEMVs (`G`). aic100 has two of 2 MiB. aic200 deals
each of its few cores more rows, so group 0 takes all but the last 2 MiB,
which group 1 (`o_proj`) has."""
comptime _MAX_GROUPS: Int = 2
comptime _MAX_STREAM_TILES: Int = 64
"""Tiles of one thread's rows the stream table holds."""
comptime _GROUP_CONTROL_BYTES: Int = align_up(
    NUM_COMPUTE_THREADS * HVX_VECTOR_SIZE
    + NUM_COMPUTE_THREADS * _MAX_STREAM_TILES * 4
    + HVX_VECTOR_SIZE,
    1024,
)
"""The control words of a group: `landed[t]` (one 128-byte line a compute
thread), the stream's descriptor table (a word a tile) and its handles (one
line)."""
comptime _CONTROL_BYTES: Int = align_up(
    4 * HVX_VECTOR_SIZE + _MAX_GROUPS * _GROUP_CONTROL_BYTES, 4096
)
comptime _CONTROL_OFF: Int = _ARENA_OFF - _CONTROL_BYTES
"""Control words below the arena: a flag line each for `kc_go`, `kc_done` and
`landed` (`layer_flag_*`), then each group's."""
comptime _FLAG_GO: Int = _CONTROL_OFF
comptime _FLAG_DONE: Int = _CONTROL_OFF + HVX_VECTOR_SIZE
comptime _FLAG_LANDED: Int = _CONTROL_OFF + 2 * HVX_VECTOR_SIZE
comptime _GROUP_CONTROL: Int = _CONTROL_OFF + 4 * HVX_VECTOR_SIZE


@always_inline
def _counter_off[G: Int](t: Int) -> Int:
    return _GROUP_CONTROL + G * _GROUP_CONTROL_BYTES + t * HVX_VECTOR_SIZE


@always_inline
def _seq_off[G: Int]() -> Int:
    return (
        _GROUP_CONTROL
        + G * _GROUP_CONTROL_BYTES
        + NUM_COMPUTE_THREADS * HVX_VECTOR_SIZE
    )


@always_inline
def _handle_off[G: Int]() -> Int:
    return _seq_off[G]() + NUM_COMPUTE_THREADS * _MAX_STREAM_TILES * 4


@always_inline
def _vtcm_word(off: Int) -> Pointer[Int32, MutUnsafeUntrackedOrigin]:
    return Pointer[Int32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr()) + off
    )


@fieldwise_init
struct _Plan[NSEG: Int](Copyable, Movable):
    """One thread's rows of a stream of `NSEG` GEMVs, dealt over the worker
    cores as `glm53_multi_gemv` deals them (core 0 takes none), and where they
    sit in its region of the arena."""

    var first: StaticTuple[Int, Self.NSEG]
    var last: StaticTuple[Int, Self.NSEG]
    var through: StaticTuple[Int, Self.NSEG]
    var rows_before: StaticTuple[Int, Self.NSEG]
    var total_tiles: Int


@always_inline
def _plan[
    NSEG: Int
](
    rows: StaticTuple[Int, NSEG],
    cores: Int,
    wcore: Int,
    thread_id: Int,
    tile_rows: Int,
) -> _Plan[NSEG]:
    var first = StaticTuple[Int, NSEG]()
    var last = StaticTuple[Int, NSEG]()
    var through = StaticTuple[Int, NSEG]()
    var before = StaticTuple[Int, NSEG]()
    var total = 0
    var rows_so_far = 0
    comptime for s in range(NSEG):
        var per_nsp = ceildiv(rows[s], cores)
        var nsp_start = wcore * per_nsp
        var nsp_end = min(nsp_start + per_nsp, rows[s])
        var per_thread = ceildiv(
            max(nsp_end - nsp_start, 0), NUM_COMPUTE_THREADS
        )
        var t_start = nsp_start + thread_id * per_thread
        var t_end = max(min(t_start + per_thread, nsp_end), t_start)
        first[s] = t_start
        last[s] = t_end
        before[s] = rows_so_far
        rows_so_far += t_end - t_start
        total += ceildiv(t_end - t_start, tile_rows)
        through[s] = total
    return _Plan[NSEG](first, last, through, before, total)


@always_inline
def _region_bytes[
    NSEG: Int
](rows: StaticTuple[Int, NSEG], cores: Int, K: Int) -> Int:
    """The arena bytes of one thread's rows, the most any thread has."""
    var r = 0
    comptime for s in range(NSEG):
        r += ceildiv(ceildiv(rows[s], cores), NUM_COMPUTE_THREADS)
    return align_up(r * K * 2, HVX_VECTOR_SIZE)


@always_inline
def _submit_tile[
    G: Int, NSEG: Int
](
    i: Int,
    seq: Pointer[Int32, MutUnsafeUntrackedOrigin],
    b: StaticTuple[F16Ptr, NSEG],
    rows: StaticTuple[Int, NSEG],
    cores: Int,
    wcore: Int,
    tile_rows: Int,
    region: Int,
    K: Int,
    me: Int,
) -> UInt32:
    """The transfer of descriptor `i` of the stream's sequence."""
    var tg = Int(seq.unsafe_offset(i)[])
    var t = tg // _MAX_STREAM_TILES
    var g = tg % _MAX_STREAM_TILES
    var plan = _plan(rows, cores, wcore, t, tile_rows)
    var at = _segment_of(plan.through, g)
    var seg = at[0]
    var j = _pick_int(plan.first, seg) + at[1] * tile_rows
    var nrows = min(tile_rows, _pick_int(plan.last, seg) - j)
    var row_in_region = _pick_int(plan.rows_before, seg) + at[1] * tile_rows
    return DMAOps.submit_linear(
        UInt32(me),
        _pick_ptr(b, seg).unsafe_offset(j * K).unsafe_bitcast[UInt8](),
        UInt32(nrows * K * 2),
        Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=Int(qshim_get_base_vtcm_addr())
            + _ARENA_OFF
            + G * _GROUP_BYTES
            + t * region
            + row_in_region * K * 2
        ),
        True,
        0,
    )


def glm53_resident_fits[
    NSEG: Int, G: Int, unroll: Int = 8
](
    rows: StaticTuple[Int, NSEG], cores: Int, K: Int, alone: Bool = False
) -> Bool:
    """Whether the stream of group `G` (`glm53_resident_stream` with `cores`
    cores) fits its slice of the arena and its descriptor table. With `alone`
    no later group is resident in the launch, so the slice is all of the arena
    from its start."""
    var tile_rows = unroll * max(1, _TILE_BYTES // (unroll * K * 2))
    var slice_bytes = _ARENA_END - _ARENA_OFF - G * _GROUP_BYTES
    if not alone:
        slice_bytes = min(_GROUP_BYTES, slice_bytes)
    if NUM_COMPUTE_THREADS * _region_bytes(rows, cores, K) > slice_bytes:
        return False
    for wcore in range(cores):
        for t in range(NUM_COMPUTE_THREADS):
            if (
                _plan(rows, cores, wcore, t, tile_rows).total_tiles
                > _MAX_STREAM_TILES
            ):
                return False
    return True


def glm53_resident_copy_fits(nbytes: Int) -> Bool:
    """Whether `glm53_resident_copy` of `nbytes` fits the arena."""
    return nbytes <= _ARENA_END - _ARENA_OFF


@inline(.never)
def glm53_resident_stream[
    num_cores: Int,
    NSEG: Int,
    W: Int,
    G: Int,
    unroll: Int = 8,
](
    b: StaticTuple[F16Ptr, NSEG],
    rows: StaticTuple[Int, NSEG],
    K: Int,
    first_core: Int,
    core_stride: Int,
    n_cores: Int,
    start_after_cycles: Int,
):
    """The DMA thread's stream of the weights of `NSEG` GEMVs (`b[s]`
    `[rows[s], K]`) into this core's slice of the resident arena, at most `W`
    tiles in flight, in the order the compute threads read them (tile `g` of
    thread 0 to 3, then `g + 1`). After a tile's transfer is waited (and a
    `syncht`) it bumps that thread's `landed` word. The arena is written once,
    so a consumer needs no back-pressure.

    The rows go to `n_cores` cores, `first_core`, `first_core + core_stride`,
    ... (core 0 runs the mapping alone and its own small transfers must not
    queue behind the stream, so it is never one); any other core zeroes the
    words and returns. The arena slice and the words are group `G`'s. No vector
    values in this body (the thread has no HVX context)."""
    comptime assert G < _MAX_GROUPS, "glm53_resident_stream: group out of range"
    comptime assert (
        W * 4 <= HVX_VECTOR_SIZE
    ), "glm53_resident_stream: the handle table holds one line"
    var nsp_id = Int(npu_core_idx())
    comptime for t in range(NUM_COMPUTE_THREADS):
        Atomic[Int32].store(_vtcm_word(_counter_off[G](t)), 0)
    _syncht()
    var rel = nsp_id - first_core
    if rel < 0 or rel % core_stride != 0 or rel // core_stride >= n_cores:
        return
    var cores = n_cores
    var wcore = rel // core_stride
    var tile_rows = unroll * max(1, _TILE_BYTES // (unroll * K * 2))
    var region = _region_bytes(rows, cores, K)
    var me = Int(npu_thread_idx())

    var t0 = read_cycle_counter()
    while read_cycle_counter() - t0 < UInt64(start_after_cycles):
        pass

    # The submission order, one entry (thread, tile) a descriptor.
    var seq = _vtcm_word(_seq_off[G]())
    var handles = _vtcm_word(_handle_off[G]())
    var n = 0
    var longest = 0
    comptime for t in range(NUM_COMPUTE_THREADS):
        longest = max(
            longest, _plan(rows, cores, wcore, t, tile_rows).total_tiles
        )
    for g in range(longest):
        comptime for t in range(NUM_COMPUTE_THREADS):
            if g < _plan(rows, cores, wcore, t, tile_rows).total_tiles:
                seq.unsafe_offset(n)[] = Int32(t * _MAX_STREAM_TILES + g)
                n += 1

    for i in range(min(W, n)):
        handles.unsafe_offset(i)[] = Int32(
            _submit_tile[G](
                i, seq, b, rows, cores, wcore, tile_rows, region, K, me
            )
        )
    for i in range(n):
        _ = DMAOps.wait(UInt32(handles.unsafe_offset(i % W)[]))
        _syncht()
        var t = Int(seq.unsafe_offset(i)[]) // _MAX_STREAM_TILES
        var word = _vtcm_word(_counter_off[G](t))
        Atomic[Int32].store(word, Atomic[Int32].load(word) + 1)
        if i + W < n:
            handles.unsafe_offset(i % W)[] = Int32(
                _submit_tile[G](
                    i + W, seq, b, rows, cores, wcore, tile_rows, region, K, me
                )
            )


@inline(.never)
def glm53_multi_gemv_resident[
    num_cores: Int, NSEG: Int, same_a: Bool, G: Int, unroll: Int = 8
](
    c: StaticTuple[F16Ptr, NSEG],
    a: StaticTuple[F16Ptr, NSEG],
    rows: StaticTuple[Int, NSEG],
    K: Int,
    first_core: Int,
    core_stride: Int,
    n_cores: Int,
):
    """`glm53_multi_gemv` over cores 1 and up, reading the weights
    `glm53_resident_stream` has put in the arena: before it reads a tile it
    waits for its thread's `landed` word. Each row's dot product is
    `glm53_multi_gemv`'s (the same fp32 accumulation over K in the same order),
    so every output is bit-identical. HVX threads only; a worker core's must
    all call it (the input is staged behind a barrier). A core outside the range
    has no rows and returns."""
    var nsp_id = Int(npu_core_idx())
    var thread_id = Int(npu_thread_idx())
    var rel = nsp_id - first_core
    if (
        thread_id >= NUM_COMPUTE_THREADS
        or rel < 0
        or rel % core_stride != 0
        or rel // core_stride >= n_cores
    ):
        return
    var cores = n_cores
    var wcore = rel // core_stride
    var tile_rows = unroll * max(1, _TILE_BYTES // (unroll * K * 2))
    var a_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var vtcm = VTCMAllocator()
    comptime a_slots = 1 if same_a else NSEG
    var a_buf = vtcm.alloc(a_slots * a_bytes)
    var plan = _plan(rows, cores, wcore, thread_id, tile_rows)
    var region = _region_bytes(rows, cores, K)
    var my_arena = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=Int(qshim_get_base_vtcm_addr())
        + _ARENA_OFF
        + G * _GROUP_BYTES
        + thread_id * region
    )
    var landed = _vtcm_word(_counter_off[G](thread_id))

    if thread_id == 0:
        comptime for s in range(a_slots):
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    UInt32(0),
                    a[s].unsafe_bitcast[UInt8](),
                    UInt32(K * 2),
                    a_buf.unsafe_offset(s * a_bytes),
                    True,
                    0,
                )
            )
    sync_hvx_threads(UInt32(thread_id))

    var k_vecs = K // _LANES
    for g in range(plan.total_tiles):
        while Atomic[Int32].load(landed) < Int32(g + 1):
            _relax[False]()
        var at = _segment_of(plan.through, g)
        var seg = at[0]
        var j0 = _pick_int(plan.first, seg) + at[1] * tile_rows
        var rows_this = min(tile_rows, _pick_int(plan.last, seg) - j0)
        var out = _pick_ptr(c, seg)
        var a_vtcm = a_buf.unsafe_offset(
            0 if same_a else seg * a_bytes
        ).unsafe_bitcast[Float16]()
        var b_tile = my_arena.unsafe_offset(
            (_pick_int(plan.rows_before, seg) + at[1] * tile_rows) * K * 2
        ).unsafe_bitcast[Float16]()

        var u = 0
        while u + unroll <= rows_this:
            var acc: StaticTuple[SIMD[.float32, _LANES], unroll] = {
                fill = SIMD[.float32, _LANES](0)
            }
            for k_vec in range(k_vecs):
                var k_off = k_vec * _LANES
                var av = a_vtcm.unsafe_load[width=_LANES](k_off)
                comptime for uu in range(unroll):
                    var bv = b_tile.unsafe_load[width=_LANES](
                        (u + uu) * K + k_off
                    )
                    acc[uu] = fmac_sf_hf[DType.float16, _LANES](acc[uu], av, bv)
            var vals = SIMD[DType.float16, unroll](0)
            comptime for uu in range(unroll):
                vals[uu] = reduce_add(acc[uu])[0].cast[DType.float16]()
            out.unsafe_store[width=unroll](j0 + u, vals)
            u += unroll
        while u < rows_this:
            var acc = SIMD[.float32, _LANES](0)
            for k_vec in range(k_vecs):
                var k_off = k_vec * _LANES
                var av = a_vtcm.unsafe_load[width=_LANES](k_off)
                var bv = b_tile.unsafe_load[width=_LANES](u * K + k_off)
                acc = fmac_sf_hf[DType.float16, _LANES](acc, av, bv)
            out.unsafe_offset(j0 + u)[] = reduce_add(acc)[0].cast[
                DType.float16
            ]()
            u += 1


@always_inline
def layer_flag_clear():
    """Both control flags to zero, from one thread early in the launch."""
    Atomic[Int32].store(_vtcm_word(_FLAG_GO), 0)
    Atomic[Int32].store(_vtcm_word(_FLAG_DONE), 0)
    Atomic[Int32].store(_vtcm_word(_FLAG_LANDED), 0)


@always_inline
def layer_flag_set(done: Bool):
    """`kc_go` (compute threads to the DMA thread: the stage's inputs are in
    DDR) or `kc_done` (DMA thread to the compute threads: its transfers of the
    stage are waited)."""
    _syncht()
    Atomic[Int32].store(_vtcm_word(_FLAG_DONE if done else _FLAG_GO), 1)


@always_inline
def layer_flag_wait(done: Bool):
    var word = _vtcm_word(_FLAG_DONE if done else _FLAG_GO)
    while Atomic[Int32].load(word) == 0:
        _relax[False]()


@always_inline
def resident_router_w() -> F16Ptr:
    """Where `glm53_resident_copy` leaves a worker core's router rows (and
    core 0's `fn`): the start of the arena, which the projections' weights
    have left by then."""
    return F16Ptr(
        unsafe_from_address=Int(qshim_get_base_vtcm_addr()) + _ARENA_OFF
    )


@always_inline
def resident_wait_landed():
    """Waits for this core's `glm53_resident_copy`."""
    var word = _vtcm_word(_FLAG_LANDED)
    while Atomic[Int32].load(word) == 0:
        _relax[False]()


@always_inline
def _copy_piece(src: F16Ptr, nbytes: Int, dst: Int, i: Int, me: Int) -> UInt32:
    return DMAOps.submit_linear(
        UInt32(me),
        src.unsafe_offset(i * (_TILE_BYTES // 2)).unsafe_bitcast[UInt8](),
        UInt32(min(_TILE_BYTES, nbytes - i * _TILE_BYTES)),
        Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=dst + i * _TILE_BYTES
        ),
        True,
        0,
    )


@inline(.never)
def glm53_resident_copy[
    W: Int = 2
](src: F16Ptr, nbytes: Int, start_after_cycles: Int):
    """The DMA thread copies `nbytes` from `src` to `resident_router_w()` in
    pieces of `_TILE_BYTES`, at most `W` (1 or 2) in flight, then sets the
    `landed` flag (`resident_wait_landed`), after waiting `start_after_cycles`
    ticks so the stream starts when the compute threads are past a window of
    small transfers. No vector values in this body (the thread has no HVX
    context)."""
    comptime assert W == 1 or W == 2, "glm53_resident_copy: W is 1 or 2"
    var t0 = read_cycle_counter()
    while read_cycle_counter() - t0 < UInt64(start_after_cycles):
        pass
    var dst = Int(qshim_get_base_vtcm_addr()) + _ARENA_OFF
    var me = Int(npu_thread_idx())
    var pieces = ceildiv(nbytes, _TILE_BYTES)
    var h0 = INVALID_UDMA_HANDLE
    var h1 = INVALID_UDMA_HANDLE

    h0 = _copy_piece(src, nbytes, dst, 0, me)
    comptime if W > 1:
        if pieces > 1:
            h1 = _copy_piece(src, nbytes, dst, 1, me)
    var i = 0
    while i < pieces:
        _ = DMAOps.wait(h0)
        if i + W < pieces:
            h0 = _copy_piece(src, nbytes, dst, i + W, me)
        comptime if W > 1:
            if i + 1 < pieces:
                _ = DMAOps.wait(h1)
                if i + 1 + W < pieces:
                    h1 = _copy_piece(src, nbytes, dst, i + 1 + W, me)
        i += W
    _syncht()
    Atomic[Int32].store(_vtcm_word(_FLAG_LANDED), 1)
