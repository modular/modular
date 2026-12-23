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
"""The MSA sparse indexer on dragonfly.

The three entry points stand behind the parent's
(`sparse_indexer_prefill`, `sparse_indexer_prefill_score` and
`sparse_indexer_prefill_topk`):

- `msa_indexer_prefill_dragonfly`: each row's top-k blocks. A top-k of at most
  `REG_TOPK` is fused into the scorer: written straight to `out_idxs` on
  one key chunk (`MODE_DIRECT`), else as per-chunk candidates in the score
  rows (`MODE_PARTIAL`) that the scorer's lanes merge after a cross-core
  barrier, in the same launch. A wider one scores every block
  (`MODE_SCORE`), then a select launch picks.
- `msa_indexer_prefill_score_dragonfly`: every block's score into `score`.
- `msa_indexer_prefill_topk_dragonfly`: the top-k of `score` into `out_idxs`.

Decode steps (one query a request) take the same entries: the dispatch
splits each request's keys into chunks, so a short step still gives every
core work, and merges the chunks' candidates in the scorer's launch.

A scorer unit takes `N` folded query rows; the entries pick `N` per call
from the step's shape (`msa_pick_n`) unless given one.

Each core runs its tickets (query tile, request, key chunk) round robin.
Its vector threads (the lanes) convert Q and K to fp16 croutons and
reduce the products; its matrix thread issues the K DMAs and multiplies.
They meet on four rings of VTCM slots, each with a produced and a consumed
counter per slot:

```text
ring   slots  producer  consumer  payload
wq     2      lanes     matrix    a unit's Q as weights [D, N]
k      3      lanes     matrix    one K block as LHS croutons [BS, D]
s      2      matrix    lanes     one block's products [BS, N]
kraw   2      matrix    lanes     a group of `msa_kl` raw K blocks (DMA)
```

The matrix thread issues group `p + 1`'s DMAs before multiplying group `p`
and waits them after, so they land while the matrix unit runs.

The index-K cache comes as a `KSource`. Every contract the kernels assume
is checked on the host before anything launches, and each refusal raises.
Tensors are device buffers; `input_row_offsets` and `prefix_lens` are int32
and `score` is float32 `[H, total_q, max_num_blocks]`, `out_idxs` int32
`[H, total_q, topk]`, as the parent's."""

from std.atomic import Atomic
from std.collections.string.string_span import _get_kgen_string
from std.math import ceildiv
from std.sys import size_of
from std.utils import StaticTuple

from max.gpu.host import DeviceContext, Dim
from qaic_max.hmx import HMX_ALIGNMENT, hmx_matmul_bias_init_16b
from qaic_max.qshim import (
    LOG_MASK_FATAL,
    qshim_get_base_vtcm_addr,
    qshim_log,
    qshim_sync_nsps,
    qshim_udma_wait,
)
from qaic_max.sync import (
    _relax,
    _syncht,
    qaic_sync_threads,
    sync_threads,
)
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
    NPU_ALL_THREADS,
    NPU_NUM_CORES,
    nsp_mask,
)

from ..utils import DRAGONFLY_VTCM_BYTES, HVX_BESIDE_HMX
from qaic_max.dma import DMAOps
from .msa_indexer_ops import (
    KDT_BF16,
    KDT_E4M3,
    KDT_F16,
    KDT_NVFP4,
    MODE_DIRECT,
    MODE_PARTIAL,
    MODE_SCORE,
    REG_TOPK,
    SCR,
    SEL_MERGE,
    SEL_TOPK,
    UPtr,
    emit,
    finish,
    hmx_mm,
    k_cvt,
    msa_esz,
    msa_k_scaled,
    msa_kblk_bytes,
    msa_kl,
    msa_kraw_bytes,
    msa_q_dt,
    msa_sel_bytes,
    msa_slice,
    msa_state_bytes,
    q_cvt,
    row_max,
    sel_row_blocks,
    select_row,
    unit_vecs,
)

comptime MSA_SEL_MAXC = 4096
"""Candidates a select row holds: the blocks of a score row, or the
`num_chunks * topk` candidates of a merge."""
comptime MSA_N_AUTO = 0
"""`N` that picks the unit width per call (`msa_pick_n`)."""

comptime _UNITS_PER_CORE = 3
"""Tickets the chunk counts aim at per core, so the round robin balances."""
comptime _COARSE_MIN = 4
"""A fused chunk holds at least this many times topk blocks (the parent's
coarse floor), so its partial top-k is a real reduction."""
comptime _BLOCKS_PER_CHUNK = 8
"""Score mode's chunk depth: a unit converts its queries once per chunk."""
comptime _I32_MAX = Int(Int32.max)

comptime _LANES = HVX_BESIDE_HMX
"""Vector threads of a core that run the lanes' program, threads 0 to
`_LANES - 1`: as many as may run beside the active HMX thread (4 on AI100,
7 on AI200)."""
comptime _NK = 3
"""Converted K block slots."""
comptime _NR = 2
"""Raw K group slots: groups in flight."""
comptime _VTCM_CAP = DRAGONFLY_VTCM_BYTES - (256 << 10)
"""VTCM the kernels may take: the core's, less what they leave the
runtime."""
comptime _SPIN_CAP = 1 << 24
"""Polls before a ring wait gives up and aborts the kernel, so a broken
handoff fails instead of timing the whole device out."""

# ===----------------------------------------------------------------------=== #
# Synchronization
# ===----------------------------------------------------------------------=== #

comptime _LINE = 128
"""Bytes of a sync line: one counter a line."""
comptime _RW_LINE = 0
comptime _RK_LINE = _RW_LINE + 2 * 2
comptime _RS_LINE = _RK_LINE + 2 * _NK
comptime _RR_LINE = _RS_LINE + 2 * 2
comptime _RING_LINES = _RR_LINE + 2 * _NR
comptime _BAR_LINE = _RING_LINES
"""The lanes' barrier around the cross-core one (`MODE_PARTIAL`)."""
comptime _SYNC_LINES = _BAR_LINE + 1


@inline(.always)
def _sync_lines() -> Int:
    """`_SYNC_LINES` lines of one kernel global, allocated in the entry
    function so every thread of the core sees one object."""
    comptime Line = SIMD[DType.uint32, _LINE // 4]
    var lines: Pointer[Line, MutUnsafeUntrackedOrigin] = {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["msa_indexer_sync"](),
            count=_SYNC_LINES.__mlir_index__(),
            _type=Pointer[
                Line, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=_LINE.__mlir_index__(),
        ]()
    }
    return Int(lines)


@inline(.always)
def _ctr(addr: Int) -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    return Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=addr)


@inline(.always)
def _spin(addr: Int, target: Int):
    var polls = 0
    while Int(Atomic[UInt32].load[ordering=.acquire](_ctr(addr))) < target:
        polls += 1
        if polls >= _SPIN_CAP:
            comptime msg: StaticString = "msa_indexer: a ring wait gave up"
            qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
        _relax[long_pause=True]()


struct _Ring[depth: Int, producers: Int, consumers: Int](
    TrivialRegisterPassable
):
    """One side's view of a ring of `depth` slots: its consumed counters
    (one line a slot), then its produced counters, and the trip this
    thread is on. Every thread of a side waits, then counts its own
    release, so a slot is filled once all `producers` released it and
    free once all `consumers` did."""

    var base: Int
    var cur: Int

    @inline(.always)
    def __init__(out self, sync: Int, line: Int):
        self.base = sync + line * _LINE
        self.cur = 0

    @inline(.always)
    def slot(self) -> Int:
        return self.cur % Self.depth

    @inline(.always)
    def wait_free(self):
        """Producer: the consumers have freed the slot's last fill."""
        var gen = self.cur // Self.depth
        if gen > 0:
            _spin(self.base + self.slot() * _LINE, Self.consumers * gen)

    @inline(.always)
    def wait_filled(self):
        """Consumer: the producers have filled the slot."""
        _spin(
            self.base + (Self.depth + self.slot()) * _LINE,
            Self.producers * (self.cur // Self.depth + 1),
        )

    @inline(.always)
    def publish(mut self):
        """Producer: the slot is filled."""
        _syncht()
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            _ctr(self.base + (Self.depth + self.slot()) * _LINE), 1
        )
        self.cur += 1

    @inline(.always)
    def free(mut self):
        """Consumer: the slot is free."""
        _syncht()
        _ = Atomic[UInt32].fetch_add[ordering=.release](
            _ctr(self.base + self.slot() * _LINE), 1
        )
        self.cur += 1


# ===----------------------------------------------------------------------=== #
# Kernels
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Tensors(TrivialRegisterPassable):
    """The kernels' device tensors' addresses. Each reaches the kernel as a
    pointer capture of its own; this is built inside the kernel."""

    var q: Int
    var k: Int
    var ks: Int
    var k_rows: Int
    var ks_rows: Int
    var iro: Int
    var prefix: Int
    var score: Int
    var dst: Int


@fieldwise_init
struct _Args(TrivialRegisterPassable):
    var batch: Int
    var total_q: Int
    var max_num_blocks: Int
    var topk: Int
    var init_blocks: Int
    var local_blocks: Int
    var scale: Float32
    """`sm_scale`, times 2^8 for e4m3 K."""
    var num_chunks: Int
    var q_tiles: Int
    var max_pages: Int
    """Pages per request in the page table; 0 for a flat ragged cache."""
    var page_stride: Int
    var page_offset: Int
    var scale_page_stride: Int
    var scale_page_offset: Int


def _al(x: Int) -> Int:
    return (x + 2047) // 2048 * 2048


struct _Vtcm[KDT: Int, D: Int, BS: Int, N: Int]:
    """The scorer's VTCM: the HMX bias table, each ring's slots, the lanes'
    states, the matrix thread's DMA staging, then the lanes' merge rows."""

    comptime WQ = HMX_ALIGNMENT
    """The matrix thread fills the bias table at offset 0 while the lanes
    write the first Wq slot, so Wq starts past it."""
    comptime WQ_SLOT = Self.D * Self.N * 2
    comptime K = _al(Self.WQ + 2 * Self.WQ_SLOT)
    comptime K_SLOT = Self.BS * Self.D * 2
    comptime S = _al(Self.K + _NK * Self.K_SLOT)
    comptime S_SLOT = Self.BS * Self.N * 2
    comptime RAW = _al(Self.S + 2 * Self.S_SLOT)
    comptime RAW_SLOT = msa_kraw_bytes(Self.KDT, Self.D, Self.BS)
    comptime ST = _al(Self.RAW + _NR * Self.RAW_SLOT)
    comptime ST_SLOT = msa_state_bytes(Self.N)
    comptime CAND = _al(Self.ST + _LANES * Self.ST_SLOT)
    comptime CAND_SLOT = msa_sel_bytes(MSA_SEL_MAXC)
    comptime BYTES = Self.CAND + _LANES * Self.CAND_SLOT


@inline(.always)
def _p(addr: Int) -> UPtr:
    return UPtr(unsafe_from_address=addr)


@inline(.always)
def _units(tickets: Int, core: Int, ncores: Int) -> Int:
    """Tickets `it * ncores + core` below `tickets`."""
    return max(0, ceildiv(tickets - core, ncores))


@inline(.always)
def _copy_in(tid: Int, dst: UPtr, src: UPtr, n: Int, mut h: UInt32) -> Bool:
    """`dst[:n] <- src[:n]`: a DMA, whose handle goes to `h` (`True`), or
    under 64 bytes (`n` a multiple of 8) scalar copies."""
    if n >= 64:
        h = DMAOps.submit_linear_copy(UInt32(tid), src, n, dst, UInt32(0))
        return True
    var d = dst.unsafe_bitcast[UInt64]()
    var s = src.unsafe_bitcast[UInt64]()
    for w in range(n // 8):
        d.unsafe_offset(w)[] = s.unsafe_offset(w)[]
    return False


@inline(.always)
def _k_issue[
    KDT: Int, D: Int, BS: Int, KL: Int
](
    t: _Tensors,
    a: _Args,
    tid: Int,
    b: Int,
    row0: Int,
    blk0: Int,
    ce: Int,
    kend: Int,
    dst: UPtr,
    mut hs: StaticTuple[UInt32, 2 * KL],
) -> Int:
    """The DMAs of blocks `blk0 ..` (at most `KL`, none at or past `ce`)
    of request `b` into a raw slot, each of its valid rows; block `i` lands
    at `i * msa_kblk_bytes`, NVFP4 scale rows after all `KL` blocks. A flat
    cache's block starts at row `row0 + blk * BS`; a paged one's at its
    page. Their handles go to `hs`, and the count is returned."""
    comptime FP4 = KDT == KDT_NVFP4
    comptime RB = D // 2 if FP4 else D * msa_esz(KDT)
    comptime SB = D // 16
    comptime KB = msa_kblk_bytes(KDT, D, BS)
    var tab = _p(t.k_rows).unsafe_bitcast[Int32]()
    var mp = a.max_pages
    var nh = 0
    for i in range(min(KL, ce - blk0)):
        var blk = blk0 + i
        var valid = min(BS, kend - blk * BS)
        var src: UPtr
        var ssrc = _p(t.ks)
        if mp > 0:
            src = _p(t.k).unsafe_offset(
                Int(tab.unsafe_offset(b * mp + blk)[]) * a.page_stride
                + a.page_offset
            )
            comptime if FP4:
                var stab = _p(t.ks_rows).unsafe_bitcast[Int32]()
                ssrc = _p(t.ks).unsafe_offset(
                    Int(stab.unsafe_offset(b * mp + blk)[])
                    * a.scale_page_stride
                    + a.scale_page_offset
                )
        else:
            var row = row0 + blk * BS
            src = _p(t.k).unsafe_offset(row * RB)
            comptime if FP4:
                ssrc = _p(t.ks).unsafe_offset(row * SB)
        var h = UInt32(0)
        if _copy_in(tid, dst.unsafe_offset(i * KB), src, valid * RB, h):
            hs[nh] = h
            nh += 1
        comptime if FP4:
            if _copy_in(
                tid,
                dst.unsafe_offset(KL * KB + i * BS * SB),
                ssrc,
                valid * SB,
                h,
            ):
                hs[nh] = h
                nh += 1
    return nh


@inline(.always)
def _wait_all[n: Int](hs: StaticTuple[UInt32, n], nh: Int):
    for i in range(nh):
        _ = qshim_udma_wait(hs[i])


@inline(.never)
def _scorer_matrix[
    KDT: Int, H: Int, D: Int, BS: Int, N: Int
](
    t: _Tensors,
    a: _Args,
    vtcm: Int,
    sync: Int,
    tid: Int,
    core: Int,
    ncores: Int,
):
    """The matrix thread: per unit, its K groups by DMA, each block's
    products. Every inner loop has a fixed count: a group past the unit's
    chunk is padding, whose slots pass through without work."""
    comptime V = _Vtcm[KDT, D, BS, N]
    comptime KL = msa_kl(KDT, D, BS)
    _ = hmx_matmul_bias_init_16b()
    var rw = _Ring[2, _LANES, 1](sync, _RW_LINE)
    var rk = _Ring[_NK, _LANES, 1](sync, _RK_LINE)
    var rs = _Ring[2, 1, _LANES](sync, _RS_LINE)
    var rr = _Ring[_NR, 1, _LANES](sync, _RR_LINE)
    var iro = _p(t.iro).unsafe_bitcast[Int32]()
    var pre = _p(t.prefix).unsafe_bitcast[Int32]()
    var tab = _p(t.k_rows).unsafe_bitcast[Int32]()
    var hs = StaticTuple[UInt32, 2 * KL](fill=0)
    var units = _units(a.q_tiles * a.batch * a.num_chunks, core, ncores)
    for it in range(units):
        var u = msa_slice[H, N, BS](
            it * ncores + core, iro, pre, a.batch, a.num_chunks
        )
        var T = u[8]
        if u[0] == 0 or T == 0:
            continue
        var b = u[1]
        var cs = u[6]
        var ce = u[7]
        var kend = u[9]
        # A flat cache's request starts at one row: read once a unit.
        var row0 = Int(tab.unsafe_offset(b)[]) if a.max_pages == 0 else 0
        rr.wait_free()
        var nh = _k_issue[KDT, D, BS, KL](
            t,
            a,
            tid,
            b,
            row0,
            cs,
            ce,
            kend,
            UPtr(unsafe_from_address=vtcm + V.RAW + rr.slot() * V.RAW_SLOT),
            hs,
        )
        _wait_all(hs, nh)
        rr.publish()
        rw.wait_filled()
        var wq = UPtr(unsafe_from_address=vtcm + V.WQ + rw.slot() * V.WQ_SLOT)
        for p in range(ceildiv(T, KL)):
            rr.wait_free()
            nh = _k_issue[KDT, D, BS, KL](
                t,
                a,
                tid,
                b,
                row0,
                cs + (p + 1) * KL,
                ce,
                kend,
                UPtr(unsafe_from_address=vtcm + V.RAW + rr.slot() * V.RAW_SLOT),
                hs,
            )
            for c in range(KL):
                rk.wait_filled()
                rs.wait_free()
                if cs + p * KL + c < ce:
                    hmx_mm(
                        UPtr(
                            unsafe_from_address=vtcm
                            + V.S
                            + rs.slot() * V.S_SLOT
                        ),
                        UPtr(
                            unsafe_from_address=vtcm
                            + V.K
                            + rk.slot() * V.K_SLOT
                        ),
                        wq,
                        BS,
                        D,
                        N,
                    )
                rs.publish()
                rk.free()
            _wait_all(hs, nh)
            rr.publish()
        rw.free()


@inline(.never)
def _scorer_lanes[
    KDT: Int, H: Int, D: Int, BS: Int, N: Int, MODE: Int
](
    t: _Tensors,
    a: _Args,
    vtcm: Int,
    sync: Int,
    lane: Int,
    core: Int,
    ncores: Int,
):
    """A lane: per unit, its share of Wq and of each group's K blocks, then
    its column groups' maxes and scores; then (`MODE_PARTIAL`), once every
    core's candidates are written, its share of the merge."""
    comptime V = _Vtcm[KDT, D, BS, N]
    comptime KL = msa_kl(KDT, D, BS)
    comptime KB = msa_kblk_bytes(KDT, D, BS)
    comptime SB = D // 16
    comptime QESZ = msa_esz(msa_q_dt(KDT))
    var rw = _Ring[2, _LANES, 1](sync, _RW_LINE)
    var rk = _Ring[_NK, _LANES, 1](sync, _RK_LINE)
    var rs = _Ring[2, 1, _LANES](sync, _RS_LINE)
    var rr = _Ring[_NR, 1, _LANES](sync, _RR_LINE)
    var st = UPtr(unsafe_from_address=vtcm + V.ST + lane * V.ST_SLOT)
    var hd = st.unsafe_bitcast[Int32]()
    var iro = _p(t.iro).unsafe_bitcast[Int32]()
    var pre = _p(t.prefix).unsafe_bitcast[Int32]()
    var score = _p(t.score).unsafe_bitcast[Float32]()
    var dst = _p(t.dst).unsafe_bitcast[Int32]()
    var units = _units(a.q_tiles * a.batch * a.num_chunks, core, ncores)
    for it in range(units):
        var u = msa_slice[H, N, BS](
            it * ncores + core, iro, pre, a.batch, a.num_chunks
        )
        if u[0] == 0:
            continue
        comptime for w in range(11):
            hd.unsafe_offset(w)[] = Int32(u[w])
        unit_vecs[H, N, BS, MODE](st, lane, _LANES, a.local_blocks)
        var T = u[8]
        var cs = u[6]
        var ce = u[7]
        var kend = u[9]
        if T > 0:
            rw.wait_free()
            q_cvt[msa_q_dt(KDT), H, D, N](
                UPtr(unsafe_from_address=vtcm + V.WQ + rw.slot() * V.WQ_SLOT),
                _p(t.q).unsafe_offset((u[2] + u[3]) * H * D * QESZ),
                u[4] * H,
                lane,
                _LANES,
            )
            rw.publish()
            # A group's blocks are converted, its raw slot handed back,
            # then its maxes taken.
            for g in range(ceildiv(T, KL)):
                var blk0 = cs + g * KL
                rr.wait_filled()
                var raw = vtcm + V.RAW + rr.slot() * V.RAW_SLOT
                for i in range(KL):
                    var blk = blk0 + i
                    rk.wait_free()
                    if blk < ce:
                        k_cvt[KDT, D, BS](
                            UPtr(
                                unsafe_from_address=vtcm
                                + V.K
                                + rk.slot() * V.K_SLOT
                            ),
                            UPtr(unsafe_from_address=raw + i * KB),
                            UPtr(
                                unsafe_from_address=raw + KL * KB + i * BS * SB
                            ),
                            st.unsafe_offset(SCR),
                            kend - blk * BS,
                            lane,
                            _LANES,
                        )
                    rk.publish()
                rr.free()
                for i in range(KL):
                    var blk = blk0 + i
                    rs.wait_filled()
                    if blk < ce:
                        row_max[N, BS](
                            st,
                            UPtr(
                                unsafe_from_address=vtcm
                                + V.S
                                + rs.slot() * V.S_SLOT
                            ),
                            blk,
                            lane,
                            _LANES,
                        )
                    rs.free()
                    if blk < ce:
                        emit[H, N, MODE](
                            st,
                            score,
                            blk,
                            a.scale,
                            a.init_blocks,
                            a.topk,
                            a.total_q,
                            a.max_num_blocks,
                            lane,
                            _LANES,
                        )
            # The matrix thread loads one group past the last.
            rr.wait_filled()
            rr.free()
        comptime if MODE != MODE_SCORE:
            finish[H, N, MODE](
                st,
                score,
                dst,
                a.scale,
                a.topk,
                a.total_q,
                a.max_num_blocks,
                a.num_chunks,
                lane,
                _LANES,
            )
    comptime if MODE == MODE_PARTIAL:
        # Every core's candidates must be in the score rows before any
        # lane merges: a local barrier, one lane a core on the cross-core
        # barrier, and a local barrier again.
        var bar = Pointer[Int32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=sync + _BAR_LINE * _LINE
        )
        _syncht()
        qaic_sync_threads[long_pause=True](bar, Int32(_LANES))
        if lane == 0:
            _ = qshim_sync_nsps(UInt32(nsp_mask(ncores)))
        qaic_sync_threads[long_pause=True](bar, Int32(_LANES))
        # Tickets of `_LANES` rows round robin over the cores, a row a lane.
        var rows = a.total_q * H
        var cand = UPtr(unsafe_from_address=vtcm + V.CAND + lane * V.CAND_SLOT)
        var n = a.num_chunks * a.topk
        for mt in range(_units(ceildiv(rows, _LANES), core, ncores)):
            var row = (mt * ncores + core) * _LANES + lane
            if row < rows:
                _ = select_row[SEL_MERGE, MSA_SEL_MAXC](
                    cand,
                    score.unsafe_bitcast[Int32]().unsafe_offset(
                        row * a.max_num_blocks
                    ),
                    dst.unsafe_offset(row * a.topk),
                    n,
                    a.topk,
                )


@inline(.never)
def _scorer_kernel[
    KDT: Int, H: Int, D: Int, BS: Int, N: Int, MODE: Int
](t: _Tensors, a: _Args, ncores: Int):
    """The scorer's device body. Ring counters persist across launches, so
    thread 0 zeroes them before the core's threads meet; the barriers reset
    themselves. `@inline(.never)` makes this the one function that owns
    the sync global."""
    comptime assert (
        _Vtcm[KDT, D, BS, N].BYTES <= _VTCM_CAP
    ), "the scorer's VTCM fits"
    var sync = _sync_lines()
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if core >= ncores:
        return
    if tid == 0:
        for i in range(_RING_LINES):
            Atomic[UInt32].store(_ctr(sync + i * _LINE), 0)
        _syncht()
    sync_threads(UInt32(tid))
    var vtcm = Int(qshim_get_base_vtcm_addr())
    if tid == Int(hmx_thread_id()):
        _scorer_matrix[KDT, H, D, BS, N](t, a, vtcm, sync, tid, core, ncores)
    elif tid < _LANES:
        _scorer_lanes[KDT, H, D, BS, N, MODE](
            t, a, vtcm, sync, tid, core, ncores
        )


@inline(.never)
def _select_kernel[
    BS: Int
](
    iro: UPtr,
    pre: UPtr,
    score: UPtr,
    dst: UPtr,
    batch: Int,
    total_q: Int,
    max_num_blocks: Int,
    topk: Int,
    rows: Int,
    ncores: Int,
):
    """Each score row's top-k of its blocks' scores: tickets of `_LANES` rows
    round robin over the cores, a row a lane."""
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if core >= ncores or tid >= _LANES or tid == Int(hmx_thread_id()):
        return
    var cand = Int(qshim_get_base_vtcm_addr()) + tid * msa_sel_bytes(
        MSA_SEL_MAXC
    )
    var iro32 = iro.unsafe_bitcast[Int32]()
    var pre32 = pre.unsafe_bitcast[Int32]()
    var sc = score.unsafe_bitcast[Int32]()
    var out = dst.unsafe_bitcast[Int32]()
    for it in range(_units(ceildiv(rows, _LANES), core, ncores)):
        var row = (it * ncores + core) * _LANES + tid
        if row >= rows:
            continue
        var n = sel_row_blocks[BS](iro32, pre32, batch, row % total_q)
        _ = select_row[SEL_TOPK, MSA_SEL_MAXC](
            UPtr(unsafe_from_address=cand),
            sc.unsafe_offset(row * max_num_blocks),
            out.unsafe_offset(row * topk),
            n,
            topk,
        )


# ===----------------------------------------------------------------------=== #
# The index-K cache and the dispatch
# ===----------------------------------------------------------------------=== #


comptime VPtr = Pointer[UInt8, MutUnsafeUntrackedOrigin]


def _vptr(p: UPtr) -> VPtr:
    return p.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def _uptr(p: VPtr) -> UPtr:
    return p.as_unsafe_any_origin()


@fieldwise_init
struct KSource[dtype: DType](ImplicitlyCopyable):
    """An index-K cache: bf16, fp16 or e4m3 rows of `idx_head_dim`
    elements, or packed NVFP4 (`DType.uint8`, two elements a byte, element 0
    in the low nibble) with one e4m3 scale byte per 16 elements.

    Flat (`max_pages == 0`): `rows` is int32 `[batch + 1]`, each request's
    first row in the pool (its prefix, then its extend), and the scales of
    row `r` are at `scales + r * idx_head_dim / 16`. Paged: `rows` is the
    int32 page table `[batch, max_pages]`, one page per block, block `blk`
    of request `b` at `pool + table[b, blk] * page_stride + page_offset`
    (the K/V and layer factors folded in); NVFP4 scales sit under
    `scale_rows`, `scale_page_stride` and `scale_page_offset` the same way.
    `pool_bytes` and `scale_bytes` are the pools' spans; an NVFP4 cache
    needs its scales (`with_scales`).

    The pool is 128-byte aligned (NVFP4: 4-byte, its scales 8-byte), as
    are index-Q's base and each row. The host checks the strides and
    offsets; it cannot check a base, since the launch rewrites the pointers
    to device addresses.

    Paged, a request's blocks are within `max_pages`; the host cannot check
    that either, since it does not read `prefix_lens`."""

    var pool: VPtr
    var pool_bytes: Int
    var rows: VPtr
    var max_pages: Int
    var page_stride: Int
    var page_offset: Int
    var scales: VPtr
    var scale_bytes: Int
    var scale_rows: VPtr
    var scale_page_stride: Int
    var scale_page_offset: Int

    @staticmethod
    def flat(pool: UPtr, pool_bytes: Int, row_offsets: UPtr) -> Self:
        return Self.paged(pool, pool_bytes, row_offsets, 0, 0, 0)

    @staticmethod
    def paged(
        pool: UPtr,
        pool_bytes: Int,
        page_table: UPtr,
        max_pages: Int,
        page_stride: Int,
        page_offset: Int,
    ) -> Self:
        return Self(
            _vptr(pool),
            pool_bytes,
            _vptr(page_table),
            max_pages,
            page_stride,
            page_offset,
            _vptr(pool),
            0,
            _vptr(page_table),
            0,
            0,
        )

    def with_scales(
        self,
        scales: UPtr,
        scale_bytes: Int,
        scale_table: UPtr,
        scale_page_stride: Int = 0,
        scale_page_offset: Int = 0,
    ) -> Self:
        """This cache with NVFP4 scales: under their own page table when
        paged; a flat cache's `scale_table` is its row table."""
        var s = self
        s.scales = _vptr(scales)
        s.scale_bytes = scale_bytes
        s.scale_rows = _vptr(scale_table)
        s.scale_page_stride = scale_page_stride
        s.scale_page_offset = scale_page_offset
        return s


@fieldwise_init
struct MsaDispatch(ImplicitlyCopyable, Writable):
    """The mode the fused entry runs, its key chunk count, and its unit
    width."""

    var mode: Int
    var num_chunks: Int
    var n: Int


def msa_ns(kv_dtype: DType) -> List[Int]:
    """The unit widths `MSA_N_AUTO` picks from for an index-K cache of
    `kv_dtype`, ascending. Each is compiled into every entry that picks,
    so a width earns its place by what the rule gains with it. 1024 pays
    across the board only for NVFP4, whose conversion a wider unit
    amortizes further, and for fp16, which has no conversion, it halves the
    key traffic of a long prefill."""
    if kv_dtype == DType.uint8 or kv_dtype == DType.float16:
        return [128, 512, 1024]
    return [128, 512]


comptime _MERGE_ROW_SHARE = 10
"""`msa_pick_n` refuses a bf16 or e4m3 wider unit that adds a merge holding
more candidates a row than `1 / _MERGE_ROW_SHARE` of the row's blocks. The
fused chunk floor (`_COARSE_MIN`) keeps every merge within a quarter of the
row, so a share of 4 or less never refuses."""


def msa_fused_num_chunks(
    q_tiles: Int, batch: Int, max_num_blocks: Int, topk: Int, cores: Int
) -> Int:
    """The fused path's key chunks, as `_prefill_fused_num_chunks`: the
    fewest that give every core `_UNITS_PER_CORE` tickets, each chunk at
    least `_COARSE_MIN * topk` blocks and the merge's candidates within its
    caps (`msa_merge_cap`)."""
    var want = ceildiv(_UNITS_PER_CORE * cores, max(1, q_tiles * batch))
    var hi = max(
        1,
        min(
            max_num_blocks // (_COARSE_MIN * topk),
            msa_merge_cap(max_num_blocks, topk),
        ),
    )
    return max(1, min(want, hi))


def msa_merge_cap(max_num_blocks: Int, topk: Int) -> Int:
    """The most chunks a merge takes: `num_chunks * topk` candidates fit a
    select row (`MSA_SEL_MAXC`), and their scores and indices fit the score
    row they are written to (`2 * num_chunks * topk <= max_num_blocks`)."""
    return min(MSA_SEL_MAXC // topk, max_num_blocks // (2 * topk))


def msa_score_num_chunks(
    q_tiles: Int,
    batch: Int,
    rows_per_tile: Int,
    block_size: Int,
    max_num_blocks: Int,
    cores: Int,
) -> Int:
    """Score mode's key chunks, as `_prefill_split_k_num_chunks`: enough
    tickets for every core, or enough to cut the deepest tile's own blocks
    into `_BLOCKS_PER_CHUNK`, at most `max_num_blocks / _BLOCKS_PER_CHUNK`
    (any count is correct; a chunk past a unit's blocks is a guard)."""
    var grid = (_UNITS_PER_CORE * cores) // max(1, q_tiles * batch)
    var depth = ceildiv(
        ceildiv(q_tiles * rows_per_tile, block_size), _BLOCKS_PER_CHUNK
    )
    var hi = max(1, max_num_blocks // _BLOCKS_PER_CHUNK)
    return max(1, min(max(grid, depth), hi))


def msa_prefill_dispatch[
    num_index_heads: Int,
    block_size: Int,
    N: Int = MSA_N_AUTO,
    kv_dtype: DType = DType.bfloat16,
    NS: List[Int] = msa_ns(kv_dtype),
](
    batch: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    num_chunks_override: Int = 0,
    cores: Int = NPU_NUM_CORES,
) -> MsaDispatch:
    """The fused entry's plan, as the parent dispatches: a top-k of at most
    `REG_TOPK` on one chunk is `MODE_DIRECT`, on more `MODE_PARTIAL` then
    the merge; a wider one `MODE_SCORE` then the select. An override wins,
    clamped to the merge's caps as the parent clamps it. The unit width is
    `N`, or under `MSA_N_AUTO` the one `msa_pick_n` picks from `NS` for an
    index-K cache of `kv_dtype`."""
    var n = N
    comptime if N == MSA_N_AUTO:
        n = msa_pick_n[num_index_heads, block_size, kv_dtype, NS](
            batch, max_seqlen_q, max_num_blocks, topk, cores
        )
    return _dispatch_at(
        n // num_index_heads,
        block_size,
        batch,
        max_seqlen_q,
        max_num_blocks,
        topk,
        num_chunks_override,
        cores,
        n,
    )


def _dispatch_at(
    nq: Int,
    block_size: Int,
    batch: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    num_chunks_override: Int,
    cores: Int,
    n: Int,
) -> MsaDispatch:
    """`msa_prefill_dispatch` at `nq` query positions a unit (`n // H`)."""
    var q_tiles = ceildiv(max_seqlen_q, nq)
    if topk <= REG_TOPK:
        var nch = msa_fused_num_chunks(
            q_tiles, batch, max_num_blocks, topk, cores
        )
        if num_chunks_override > 0:
            nch = num_chunks_override
        nch = max(1, min(msa_merge_cap(max_num_blocks, topk), nch))
        return MsaDispatch(MODE_DIRECT if nch == 1 else MODE_PARTIAL, nch, n)
    var nch = msa_score_num_chunks(
        q_tiles, batch, nq, block_size, max_num_blocks, cores
    )
    if num_chunks_override > 0:
        nch = num_chunks_override
    return MsaDispatch(MODE_SCORE, nch, n)


def msa_pick_n[
    num_index_heads: Int,
    block_size: Int,
    kv_dtype: DType = DType.bfloat16,
    NS: List[Int] = msa_ns(kv_dtype),
](
    batch: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    cores: Int = NPU_NUM_CORES,
) -> Int:
    """Returns the unit width `MSA_N_AUTO` runs.

    Walking `NS` upward from its narrowest, it takes the widest width
    whose every step up is earned. A wider
    unit converts each key block once for more query rows, so it pays
    unless:

    - The longest request does not fill one of its query tiles
      (`max_seqlen_q < N / H`): the extra rows are empty, yet still
      multiplied and reduced.
    - It leaves cores idle. Its tickets (query tiles, requests and key
      chunks, as the dispatch counts them) must give every core one; under
      NVFP4, whose conversion bounds the scorer, the width it gains need
      only outweigh the cores it idles (busy cores times width grows).
    - Under a fused top-k (`topk` at most `REG_TOPK`) and bf16 or e4m3,
      it adds a merge where the narrower unit had none, holding more
      candidates (`num_chunks * topk` a row) than `1 / _MERGE_ROW_SHARE`
      of the row's blocks. The dispatch splits keys to fill the cores a
      wide unit's few query tiles leave idle, and on shallow rows that
      merge pass costs more than the conversions the width saves. A unit
      that already merges pays only for the extra candidates, which the
      width outweighs. NVFP4 has no such test: its conversion costs more
      a block.

    `topk` 0 is the score entry, which scores every block and never
    merges. The rule sees only the host's view of a step (the longest
    request, the deepest row), so a ragged batch whose time is in short
    requests over long caches can get a width too wide."""
    comptime assert len(NS) > 0, "MSA_N_AUTO picks from at least one width"
    comptime H = num_index_heads
    comptime FP4 = kv_dtype == DType.uint8
    # The score entry dispatches as a top-k past `REG_TOPK` does.
    var k = topk if topk > 0 else REG_TOPK + 1
    comptime first = NS[0]
    var pick = first
    var d = _dispatch_at(
        first // H,
        block_size,
        batch,
        max_seqlen_q,
        max_num_blocks,
        k,
        0,
        cores,
        first,
    )
    var busy = min(
        ceildiv(max_seqlen_q, first // H) * batch * d.num_chunks, cores
    )
    var cand = d.num_chunks * k if d.mode == MODE_PARTIAL else 0
    comptime for i in range(1, len(NS)):
        comptime n = NS[i]
        comptime assert n > NS[i - 1], "MSA_N_AUTO's widths ascend"
        if max_seqlen_q < n // H:
            return pick
        d = _dispatch_at(
            n // H,
            block_size,
            batch,
            max_seqlen_q,
            max_num_blocks,
            k,
            0,
            cores,
            n,
        )
        var tickets = ceildiv(max_seqlen_q, n // H) * batch * d.num_chunks
        var b = min(tickets, cores)
        comptime if FP4:
            if b * n <= busy * pick:
                return pick
        else:
            if tickets < cores:
                return pick
        var c = d.num_chunks * k if d.mode == MODE_PARTIAL else 0
        comptime if not FP4:
            if cand == 0 and c * _MERGE_ROW_SHARE > max_num_blocks:
                return pick
        pick = n
        busy = b
        cand = c
    return pick


# ===----------------------------------------------------------------------=== #
# Host checks
# ===----------------------------------------------------------------------=== #


def _kdt[dtype: DType, kv_dtype: DType]() -> Int:
    if kv_dtype == DType.uint8:
        return KDT_NVFP4
    if dtype == DType.float16:
        return KDT_F16
    return KDT_BF16 if dtype == DType.bfloat16 else KDT_E4M3


def _check_types[
    dtype: DType,
    kv_dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
    block_size: Int,
    N: Int,
]():
    comptime assert kv_dtype == dtype or (
        kv_dtype == DType.uint8 and dtype == DType.float8_e4m3fn
    ), (
        "the dragonfly MSA indexer requires the index-K cache dtype to match"
        " index-Q, or packed NVFP4 (uint8) under e4m3 index-Q"
    )
    comptime assert (
        dtype == DType.bfloat16
        or dtype == DType.float16
        or dtype == DType.float8_e4m3fn
    ), "the dragonfly MSA indexer supports bf16, fp16 or e4m3 index-Q/K"
    comptime assert idx_head_dim * size_of[dtype]() >= 128, (
        "the dragonfly MSA indexer converts whole vectors: an index row must"
        " be at least 128 bytes"
    )
    comptime assert (
        idx_head_dim == 64 or idx_head_dim == 128
    ), "the dragonfly MSA indexer supports idx_head_dim 64 or 128"
    comptime assert (
        kv_dtype != DType.uint8 or idx_head_dim == 128
    ), "an NVFP4 index-K row pair is one vector: idx_head_dim must be 128"
    comptime assert (
        block_size == 64 or block_size == 128
    ), "the dragonfly MSA indexer supports block_size 64 or 128"
    comptime assert (
        num_index_heads == 1 or num_index_heads == 2 or num_index_heads == 4
    ), "the dragonfly MSA indexer supports 1, 2 or 4 index heads"
    comptime assert (
        N % 32 == 0 and N % num_index_heads == 0
    ), "a unit's N folded rows are whole vectors of whole positions"
    comptime KL = msa_kl(_kdt[dtype, kv_dtype](), idx_head_dim, block_size)
    comptime assert KL <= _NK + 2, "a group converts before its maxes"
    comptime assert 2 * KL <= 16, "a group's DMA handles fit"


def _err(msg: String) raises:
    raise Error("MSA indexer prefill (dragonfly): ", msg)


def _span(what: String, n: Int) raises:
    """Device offsets are 32-bit: a tensor spans less than 2^31 bytes."""
    if n > _I32_MAX:
        _err(
            String(
                what,
                " spans ",
                String(n),
                " bytes, past the device's 32-bit offsets",
            )
        )


def _check_common(
    batch: Int,
    total_q: Int,
    max_num_blocks: Int,
    block_size: Int,
    cores: Int,
) raises:
    if cores < 1 or cores > NPU_NUM_CORES:
        _err(
            String(
                "num_cores (",
                String(cores),
                ") must be in [1, ",
                String(NPU_NUM_CORES),
                "]",
            )
        )
    if batch < 0 or total_q < 0:
        _err("batch and total_q must be non-negative")
    if max_num_blocks < 1:
        _err("max_num_blocks must be at least 1")
    # The scorer keeps key positions in 32 bits; `max_num_blocks` bounds
    # every request's blocks.
    if max_num_blocks * block_size > _I32_MAX - block_size:
        raise Error(
            "MSA indexer prefill: max_num_blocks * block_size (",
            max_num_blocks * block_size,
            ") exceeds the scorer's 32-bit key positions",
        )


def _check_tickets(
    max_seqlen_q: Int,
    batch: Int,
    rows_per_tile: Int,
    num_chunks: Int,
    cores: Int,
) raises:
    """The scorer numbers its tickets (query tile, request, key chunk) in
    32-bit Ints, a core's last one up to `cores` past the count."""
    var n = ceildiv(max_seqlen_q, rows_per_tile) * batch * num_chunks
    if n > _I32_MAX - cores:
        _err(
            String(
                "q_tiles * batch * num_chunks (",
                String(n),
                ") exceeds the scorer's 32-bit tickets",
            )
        )


def _check_k(topk: Int) raises:
    if topk < 1:
        _err(String("topk (", topk, ") must be at least 1"))


def _check_topk(
    num_index_heads: Int,
    total_q: Int,
    max_num_blocks: Int,
    topk: Int,
    select: Bool,
) raises:
    """`out_idxs` and `score` as a selection or merge reads them; `select`
    also needs a score row to fit a select row."""
    _check_k(topk)
    _span("out_idxs", num_index_heads * total_q * topk * 4)
    _span("score", num_index_heads * total_q * max_num_blocks * 4)
    if select and ceildiv(max_num_blocks, 32) * 32 > MSA_SEL_MAXC:
        _err(
            String(
                "max_num_blocks (",
                String(max_num_blocks),
                ") exceeds the select kernel's row of ",
                String(MSA_SEL_MAXC),
                " candidates",
            )
        )


def _check_scorer[
    kv_dtype: DType,
    dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
](
    k: KSource[kv_dtype],
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
) raises:
    """What the scorer assumes of its launch beyond `_check_common`."""
    comptime FP4 = kv_dtype == DType.uint8
    if max_seqlen_q < 0:
        _err("max_seqlen_q must be non-negative")
    if init_blocks < 0 or local_blocks < 0:
        _err("init_blocks and local_blocks must be non-negative")
    # The fused top-k ranks the unscaled block maxima (fp16 values) and
    # scales the winners: a scale in this range keeps distinct maxima
    # distinct, below the forced scores, and times 2^8 (e4m3 K) finite.
    if not (
        sm_scale >= Float32(2.0**-100) and sm_scale <= Float32(2.0**64)
    ):
        _err(
            String(
                "sm_scale (", String(sm_scale), ") must be in [2^-100, 2^64]"
            )
        )
    _span(
        "index-Q",
        total_q * num_index_heads * idx_head_dim * size_of[dtype](),
    )
    _span("score", num_index_heads * total_q * max_num_blocks * 4)
    _span("the index-K pool", k.pool_bytes)
    comptime if FP4:
        if k.scale_bytes <= 0:
            _err(
                "an NVFP4 index-K cache needs its scales (KSource.with_scales)"
            )
        _span("the NVFP4 scale pool", k.scale_bytes)
    if k.max_pages < 0:
        _err("max_pages must be non-negative (0 for a flat cache)")
    if k.max_pages > 0:
        _span("the page table", batch * k.max_pages * 4)
        # Rows are DMA'd as whole vectors (NVFP4: word and unaligned vector
        # loads of the packed bytes, 8-byte loads of the scales).
        comptime ALIGN = 4 if FP4 else 128
        if (
            k.page_stride < 0
            or k.page_offset < 0
            or k.page_stride % ALIGN != 0
            or k.page_offset % ALIGN != 0
        ):
            _err(
                String(
                    "page_stride (",
                    String(k.page_stride),
                    ") and page_offset (",
                    String(k.page_offset),
                    ") must be non-negative multiples of ",
                    String(ALIGN),
                    " bytes",
                )
            )
        comptime if FP4:
            if (
                k.scale_page_stride < 0
                or k.scale_page_offset < 0
                or k.scale_page_stride % 8 != 0
                or k.scale_page_offset % 8 != 0
            ):
                _err(
                    String(
                        "scale_page_stride (",
                        String(k.scale_page_stride),
                        ") and scale_page_offset (",
                        String(k.scale_page_offset),
                        ") must be non-negative multiples of 8 bytes",
                    )
                )


# ===----------------------------------------------------------------------=== #
# Launches
# ===----------------------------------------------------------------------=== #


def _scorer_launch[
    kv_dtype: DType, //, KDT: Int, H: Int, D: Int, BS: Int, N: Int, MODE: Int
](
    ctx: DeviceContext,
    cores: Int,
    q: UPtr,
    k: KSource[kv_dtype],
    iro: UPtr,
    prefix: UPtr,
    score: UPtr,
    dst: UPtr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
    num_chunks: Int,
) raises:
    """One scorer launch. The tensors travel as pointer captures, which the
    launch rewrites to device addresses, so each is a capture of its own
    and none is cast to `Int` on the host."""
    var kp = _uptr(k.pool)
    var ks = _uptr(k.scales)
    var krows = _uptr(k.rows)
    var ksrows = _uptr(k.scale_rows)
    # e4m3 K enters the product scaled by 2^-8; the scale undoes it.
    var scale = sm_scale * Float32(256.0 if msa_k_scaled(KDT) else 1.0)
    # Device Ints are 32-bit; any count past a row's blocks forces them
    # all, as `max_num_blocks` does.
    var init = min(init_blocks, max_num_blocks)
    var local_ = min(local_blocks, max_num_blocks)
    var q_tiles = ceildiv(max_seqlen_q, N // H)
    var max_pages = k.max_pages
    var page_stride = k.page_stride
    var page_offset = k.page_offset
    var scale_page_stride = k.scale_page_stride
    var scale_page_offset = k.scale_page_offset

    @__allow_legacy_any_origin_fields
    def kernel() {
        var q,
        var kp,
        var ks,
        var krows,
        var ksrows,
        var iro,
        var prefix,
        var score,
        var dst,
        var batch,
        var total_q,
        var max_num_blocks,
        var topk,
        var init,
        var local_,
        var scale,
        var num_chunks,
        var q_tiles,
        var max_pages,
        var page_stride,
        var page_offset,
        var scale_page_stride,
        var scale_page_offset,
        var cores,
    }:
        _scorer_kernel[KDT, H, D, BS, N, MODE](
            _Tensors(
                Int(q),
                Int(kp),
                Int(ks),
                Int(krows),
                Int(ksrows),
                Int(iro),
                Int(prefix),
                Int(score),
                Int(dst),
            ),
            _Args(
                batch,
                total_q,
                max_num_blocks,
                topk,
                init,
                local_,
                scale,
                num_chunks,
                q_tiles,
                max_pages,
                page_stride,
                page_offset,
                scale_page_stride,
                scale_page_offset,
            ),
            cores,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func, kernel, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
    )


def _select_launch[
    BS: Int
](
    ctx: DeviceContext,
    cores: Int,
    iro: UPtr,
    prefix: UPtr,
    score: UPtr,
    dst: UPtr,
    batch: Int,
    total_q: Int,
    max_num_blocks: Int,
    topk: Int,
    rows: Int,
) raises:
    """One select launch: each of `rows` score rows' top-k."""

    @__allow_legacy_any_origin_fields
    def kernel() {
        var iro,
        var prefix,
        var score,
        var dst,
        var batch,
        var total_q,
        var max_num_blocks,
        var topk,
        var rows,
        var cores,
    }:
        _select_kernel[BS](
            iro,
            prefix,
            score,
            dst,
            batch,
            total_q,
            max_num_blocks,
            topk,
            rows,
            cores,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func, kernel, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
    )


# ===----------------------------------------------------------------------=== #
# Entry points
# ===----------------------------------------------------------------------=== #


def msa_indexer_prefill_dragonfly[
    kv_dtype: DType,
    //,
    dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
    block_size: Int,
    N: Int = MSA_N_AUTO,
    NS: List[Int] = msa_ns(kv_dtype),
](
    ctx: DeviceContext,
    q: UPtr,
    k: KSource[kv_dtype],
    input_row_offsets: UPtr,
    prefix_lens: UPtr,
    score: UPtr,
    out_idxs: UPtr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
    num_chunks_override: Int = 0,
    cores: Int = NPU_NUM_CORES,
) raises:
    """Computes the MSA top-k block indices of a prefill or decode step, as
    `sparse_indexer_prefill`.

    Parameters:
        kv_dtype: The index-K cache's dtype (inferred from `k`).
        dtype: Index-Q's dtype: bf16, fp16, or e4m3 (under e4m3 or NVFP4
            K).
        num_index_heads: Index heads: 1, 2 or 4.
        idx_head_dim: Index head dim: 64 or 128 (128 for e4m3 and NVFP4).
        block_size: Keys per block: 64 or 128.
        N: Folded query rows (`position * H + head`) per unit;
            `MSA_N_AUTO` picks one of `NS` per call (`msa_pick_n`).
        NS: The widths `MSA_N_AUTO` picks from (`msa_ns`); each is
            compiled.

    Args:
        ctx: The dragonfly device context.
        q: `[total_q, num_index_heads, idx_head_dim]`, ragged, 128-byte
            aligned.
        k: The index-K cache.
        input_row_offsets: Ragged query offsets, int32 `[batch + 1]`.
        prefix_lens: Cached keys before each request's queries, int32
            `[batch]`.
        score: Scratch, a float32 `[num_index_heads, total_q,
            max_num_blocks]`; written and read by the launches.
        out_idxs: An int32 `[num_index_heads, total_q, topk]`, -1-padded.
        batch: Requests.
        total_q: Ragged query positions (`input_row_offsets[batch]`).
        max_seqlen_q: The longest request's query positions.
        max_num_blocks: `score`'s row stride, at least every row's blocks.
        topk: Blocks to select.
        init_blocks: Leading blocks always kept (score 1e30).
        local_blocks: Trailing blocks always kept (score 1e29).
        sm_scale: The QK scale.
        num_chunks_override: Forces the key chunk count (0: the
            heuristic); for tests, clamped to the merge's caps as the
            parent clamps it.
        cores: Cores the launches run on.

    Raises:
        When the shapes break a contract of the kernels.
    """
    comptime if N != MSA_N_AUTO:
        _prefill_n[dtype, num_index_heads, idx_head_dim, block_size, N](
            ctx,
            q,
            k,
            input_row_offsets,
            prefix_lens,
            score,
            out_idxs,
            batch,
            total_q,
            max_seqlen_q,
            max_num_blocks,
            topk,
            init_blocks,
            local_blocks,
            sm_scale,
            num_chunks_override,
            cores,
        )
        return
    var n = msa_pick_n[num_index_heads, block_size, kv_dtype, NS](
        batch, max_seqlen_q, max_num_blocks, topk, cores
    )
    comptime for c in NS:
        if n == c:
            _prefill_n[dtype, num_index_heads, idx_head_dim, block_size, c](
                ctx,
                q,
                k,
                input_row_offsets,
                prefix_lens,
                score,
                out_idxs,
                batch,
                total_q,
                max_seqlen_q,
                max_num_blocks,
                topk,
                init_blocks,
                local_blocks,
                sm_scale,
                num_chunks_override,
                cores,
            )
            return


def _prefill_n[
    kv_dtype: DType,
    //,
    dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
    block_size: Int,
    N: Int,
](
    ctx: DeviceContext,
    q: UPtr,
    k: KSource[kv_dtype],
    input_row_offsets: UPtr,
    prefix_lens: UPtr,
    score: UPtr,
    out_idxs: UPtr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
    num_chunks_override: Int,
    cores: Int,
) raises:
    """`msa_indexer_prefill_dragonfly` at a fixed unit width `N`."""
    _check_types[
        dtype, kv_dtype, num_index_heads, idx_head_dim, block_size, N
    ]()
    _check_common(batch, total_q, max_num_blocks, block_size, cores)
    _check_k(topk)
    _check_scorer[kv_dtype, dtype, num_index_heads, idx_head_dim](
        k,
        batch,
        total_q,
        max_seqlen_q,
        max_num_blocks,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    var d = msa_prefill_dispatch[num_index_heads, block_size, N](
        batch, max_seqlen_q, max_num_blocks, topk, num_chunks_override, cores
    )
    _check_topk(
        num_index_heads,
        total_q,
        max_num_blocks,
        topk,
        d.mode == MODE_SCORE,
    )
    _check_tickets(
        max_seqlen_q, batch, N // num_index_heads, d.num_chunks, cores
    )
    if total_q == 0 or batch == 0:
        return
    comptime KDT = _kdt[dtype, kv_dtype]()
    comptime H = num_index_heads
    comptime D = idx_head_dim
    comptime BS = block_size
    if d.mode == MODE_DIRECT:
        _scorer_launch[KDT, H, D, BS, N, MODE_DIRECT](
            ctx,
            cores,
            q,
            k,
            input_row_offsets,
            prefix_lens,
            score,
            out_idxs,
            batch,
            total_q,
            max_seqlen_q,
            max_num_blocks,
            topk,
            init_blocks,
            local_blocks,
            sm_scale,
            1,
        )
        return
    if d.mode == MODE_PARTIAL:
        _scorer_launch[KDT, H, D, BS, N, MODE_PARTIAL](
            ctx,
            cores,
            q,
            k,
            input_row_offsets,
            prefix_lens,
            score,
            out_idxs,
            batch,
            total_q,
            max_seqlen_q,
            max_num_blocks,
            topk,
            init_blocks,
            local_blocks,
            sm_scale,
            d.num_chunks,
        )
        return
    _scorer_launch[KDT, H, D, BS, N, MODE_SCORE](
        ctx,
        cores,
        q,
        k,
        input_row_offsets,
        prefix_lens,
        score,
        score,
        batch,
        total_q,
        max_seqlen_q,
        max_num_blocks,
        0,
        init_blocks,
        local_blocks,
        sm_scale,
        d.num_chunks,
    )
    _select_launch[BS](
        ctx,
        cores,
        input_row_offsets,
        prefix_lens,
        score,
        out_idxs,
        batch,
        total_q,
        max_num_blocks,
        topk,
        H * total_q,
    )


def msa_indexer_prefill_score_dragonfly[
    kv_dtype: DType,
    //,
    dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
    block_size: Int,
    N: Int = MSA_N_AUTO,
    NS: List[Int] = msa_ns(kv_dtype),
](
    ctx: DeviceContext,
    q: UPtr,
    k: KSource[kv_dtype],
    input_row_offsets: UPtr,
    prefix_lens: UPtr,
    score: UPtr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
    num_chunks_override: Int = 0,
    cores: Int = NPU_NUM_CORES,
) raises:
    """Writes every block's score into `score`, as
    `sparse_indexer_prefill_score`: `score[h, t, blk]` for the blocks
    below `ceil(num_keys(t) / block_size)`, nothing past them. See
    `msa_indexer_prefill_dragonfly` for the arguments.

    Parameters:
        kv_dtype: The index-K cache's dtype (inferred from `k`).
        dtype: Index-Q's dtype.
        num_index_heads: Index heads.
        idx_head_dim: Index head dim.
        block_size: Keys per block.
        N: Folded query rows per unit; `MSA_N_AUTO` picks one of `NS` per
            call (`msa_pick_n`).
        NS: The widths `MSA_N_AUTO` picks from (`msa_ns`); each is
            compiled.

    Args:
        ctx: The dragonfly device context.
        q: Index-Q.
        k: The index-K cache.
        input_row_offsets: Ragged query offsets.
        prefix_lens: Cached keys before each request's queries.
        score: A float32 `[num_index_heads, total_q, max_num_blocks]`.
        batch: Requests.
        total_q: Ragged query positions.
        max_seqlen_q: The longest request's query positions.
        max_num_blocks: `score`'s row stride.
        init_blocks: Leading blocks forced to 1e30.
        local_blocks: Trailing blocks forced to 1e29.
        sm_scale: The QK scale.
        num_chunks_override: Forces the key chunk count (0: the
            heuristic).
        cores: Cores the launch runs on.

    Raises:
        When the shapes break a contract of the kernel.
    """
    comptime if N != MSA_N_AUTO:
        _prefill_score_n[dtype, num_index_heads, idx_head_dim, block_size, N](
            ctx,
            q,
            k,
            input_row_offsets,
            prefix_lens,
            score,
            batch,
            total_q,
            max_seqlen_q,
            max_num_blocks,
            init_blocks,
            local_blocks,
            sm_scale,
            num_chunks_override,
            cores,
        )
        return
    var n = msa_pick_n[num_index_heads, block_size, kv_dtype, NS](
        batch, max_seqlen_q, max_num_blocks, 0, cores
    )
    comptime for c in NS:
        if n == c:
            _prefill_score_n[
                dtype, num_index_heads, idx_head_dim, block_size, c
            ](
                ctx,
                q,
                k,
                input_row_offsets,
                prefix_lens,
                score,
                batch,
                total_q,
                max_seqlen_q,
                max_num_blocks,
                init_blocks,
                local_blocks,
                sm_scale,
                num_chunks_override,
                cores,
            )
            return


def _prefill_score_n[
    kv_dtype: DType,
    //,
    dtype: DType,
    num_index_heads: Int,
    idx_head_dim: Int,
    block_size: Int,
    N: Int,
](
    ctx: DeviceContext,
    q: UPtr,
    k: KSource[kv_dtype],
    input_row_offsets: UPtr,
    prefix_lens: UPtr,
    score: UPtr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    init_blocks: Int,
    local_blocks: Int,
    sm_scale: Float32,
    num_chunks_override: Int,
    cores: Int,
) raises:
    """`msa_indexer_prefill_score_dragonfly` at a fixed unit width `N`."""
    _check_types[
        dtype, kv_dtype, num_index_heads, idx_head_dim, block_size, N
    ]()
    _check_common(batch, total_q, max_num_blocks, block_size, cores)
    _check_scorer[kv_dtype, dtype, num_index_heads, idx_head_dim](
        k,
        batch,
        total_q,
        max_seqlen_q,
        max_num_blocks,
        init_blocks,
        local_blocks,
        sm_scale,
    )
    comptime NQ = N // num_index_heads
    var nch = msa_score_num_chunks(
        ceildiv(max_seqlen_q, NQ),
        batch,
        NQ,
        block_size,
        max_num_blocks,
        cores,
    )
    if num_chunks_override > 0:
        nch = num_chunks_override
    _check_tickets(max_seqlen_q, batch, NQ, nch, cores)
    if total_q == 0 or batch == 0:
        return
    _scorer_launch[
        _kdt[dtype, kv_dtype](),
        num_index_heads,
        idx_head_dim,
        block_size,
        N,
        MODE_SCORE,
    ](
        ctx,
        cores,
        q,
        k,
        input_row_offsets,
        prefix_lens,
        score,
        score,
        batch,
        total_q,
        max_seqlen_q,
        max_num_blocks,
        0,
        init_blocks,
        local_blocks,
        sm_scale,
        nch,
    )


def msa_indexer_prefill_topk_dragonfly[
    num_index_heads: Int, block_size: Int
](
    ctx: DeviceContext,
    input_row_offsets: UPtr,
    prefix_lens: UPtr,
    score: UPtr,
    out_idxs: UPtr,
    batch: Int,
    total_q: Int,
    max_num_blocks: Int,
    topk: Int,
    cores: Int = NPU_NUM_CORES,
) raises:
    """Selects each row's top-`topk` blocks of `score` into `out_idxs`, as
    `sparse_indexer_prefill_topk`: descending, ties to the smaller block,
    NaN and -inf never selected, then -1. Taken blocks are not written
    back into `score`.

    Parameters:
        num_index_heads: Index heads.
        block_size: Keys per block.

    Args:
        ctx: The dragonfly device context.
        input_row_offsets: Ragged query offsets, int32 `[batch + 1]`.
        prefix_lens: Cached keys before each request's queries, int32
            `[batch]`.
        score: A float32 `[num_index_heads, total_q, max_num_blocks]`.
        out_idxs: An int32 `[num_index_heads, total_q, topk]`.
        batch: Requests.
        total_q: Ragged query positions.
        max_num_blocks: `score`'s row stride.
        topk: Blocks to select.
        cores: Cores the launch runs on.

    Raises:
        When the shapes break a contract of the kernel.
    """
    _check_common(batch, total_q, max_num_blocks, block_size, cores)
    _check_topk(num_index_heads, total_q, max_num_blocks, topk, True)
    if total_q == 0 or batch == 0:
        return
    _select_launch[block_size](
        ctx,
        cores,
        input_row_offsets,
        prefix_lens,
        score,
        out_idxs,
        batch,
        total_q,
        max_num_blocks,
        topk,
        num_index_heads * total_q,
    )
