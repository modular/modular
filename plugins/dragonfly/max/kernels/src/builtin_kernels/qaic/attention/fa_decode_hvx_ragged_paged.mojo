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
"""Paged-KV FlashAttention DECODE kernel (q_len=1 per batch).

Same algorithm as `fa_decode_hvx`:
  - Tiled kv loop with 4-stage K/V prefetch ring.
  - Online softmax across tiles.
  - HVX GEMV (NHVX threads split key-range per tile); HMX bypassed
    because q_len=1 wastes 31/32 of the cube's M-axis.
  - GQA-aware: K/V loaded once per (b, kv_h, kvi) tile by each core,
    reused across all group_count heads on the core.
  - Vector `exp_approx` (fp32 cubic poly, far fewer cycles than
    `std.math.exp`; lossless vs it on gemma-4-31B) at width=32 in softmax.

Three things differ from fa_decode_hvx:
  1. The DMA source address comes from `_kv_dma_src_wide[paged=True]`, which
     walks the per-batch page table to map a logical kv-tile start to a
     (block_id, row_in_page) pair in the rank-6 paged-block buffer.
  2. Outer batch loop over `b`.
  3. Metadata (q_offsets, cache_lengths, kv_lookup_table) DMA'd to
     VTCM once at kernel start.

Constraints:
  - q_len_b must equal 1 for every batch (host-side dispatch contract).
  - BN_DEC_PAGED <= page_size so each tile fits in one page.

Two entry points share every helper here: `fa_decode_hvx_ragged_paged` below for
an fp16 KV cache and `fa_decode_hvx_ragged_paged_fp8` for a byte-wide one, the
latter in `fa_decode_hvx_ragged_paged_quantised`, which imports them back. They
differ only in the comptime arguments they pass -- `kv_dtype`, `pv_fmac`,
`use_out_scale` -- so the two cache layouts cannot drift apart in the helpers.
"""
from qaic_max.hmx import HMX_ALIGNMENT
from qaic_max.mapping import DeferredBuffer
from qaic_max.qshim import (
    hexagon_dm_wait,
    LOG_MASK_FATAL,
    qshim_log,
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_udma_wait,
    qshim_wait_on_multicast,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads as target_num_hvx_threads,
)
from ..tile.batch_crouton import (
    BATCH_CROUTON_ROWS,
    batch_crouton_load_row,
    batch_crouton_store_row,
)

from std.bit import log2_floor
from std.math import ceildiv, iota as std_iota
from std.memory import bitcast
from std.sys import masked_load, masked_store, size_of

from ..softmax.exp import exp_approx
from ..softmax.reduce import reduce_add, reduce_max, reduce_sum_f32x4
from ..utils import fmac_sf_hf, read_cycle_counter, splat_word_hf
from qaic_max.dma import DMAOps, DMAPointer

from ..kv_cache.deferred import (
    KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    KV_PAGE_MAP_DEFAULT_SLOTS,
    DMAKVMap,
    KVCacheArg,
    KVPageMap,
    check_page_map_in_flight,
    NoPageMap,
    PageMap,
)
from ._mha_per_tile import (
    PagedTileMeta,
    SPARSE_MAX_QUERY_ROWS,
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _kv_dma_src,
    _kv_dma_src_wide,
    _kv_tile_start,
    _sparse_ids_in_sequence,
    _launch_fatal,
    _sparse_live_block_count,
    _sparse_meta_stride,
    _sparse_submit_row_lists,
    _submit_kv_tile_sparse,
    fa_paged_table_fits,
)
from .online_softmax import head_sink, sink_denominator_term
from ..pipeline import sync_threads_in_mask_all_nsps
from qaic_max.sync import sync_threads


# Timestamp layout when instrumented=True: 8 slots per core in `ts_buf` for
# batch-level events:
#   slot 0: kernel entry (after core/thread setup)
#   slot 1: after metadata DMA (q_offsets, cache_lengths, lut) barrier
#   slot 2..5: end of batch 0..3 (after that batch's per-NSP barrier)
#   slot 6: kernel exit
#   slot 7: sentinel — host pre-init lets us detect missing writes from
#           cores that took an early-return path.
# Only T0 of each NSP writes (one writer per core is enough since within-NSP
# threads are barrier-synced at every slot). Buffer size = 16 * 8 * 8 = 1 KiB.
comptime TS_SLOTS_PER_CORE: Int = 8

# Per-tile timestamps in `tile_ts_buf` (single-batch profile).
# `TILE_TS_STAMPS` slots per kvi iteration, stamped from T0 (HVX) of each NSP:
#   slot kvi*S + 0: top of kvi loop body (before DMA wait barrier)
#   slot kvi*S + 1: just after the within-NSP barrier (DMA wait observed
#                   from HVX's side — equals barrier wait time for HVX)
#   slot kvi*S + 2: after the gi==0 head's QK score (`_dec_mma_qk`)
#   slot kvi*S + 3: after the gi==0 head's softmax + PV (`_dec_mma_pv`)
# Per-tile diffs: (s1-s0) = HVX DMA-wait, (s2-s1) = QK score for one head,
# (s3-s2) = softmax+PV for one head. (s0 of tile k+1 - s0 of tile k) = full
# per-tile duration; the remainder is the other heads plus the post-tile
# barrier and next-tile DMA submit.
# Buffer size = num_cores * MAX_PROFILED_TILES * TILE_TS_STAMPS * 8 bytes.
comptime MAX_PROFILED_TILES: Int = 32
comptime TILE_TS_STAMPS: Int = 4
comptime TILE_TS_SLOTS_PER_CORE: Int = MAX_PROFILED_TILES * TILE_TS_STAMPS
comptime _TS_SENTINEL: UInt64 = 0xFEEDFACE


comptime BN_DEC_PAGED: Int = 128

# Keys per HVX thread that `_dec_qk_packed` is written for (eight groups of
# four). `PACKED_KEYS_DEC * size_of[Float32]()` is exactly one HVX vector, which
# is what makes that helper's score store alignment thread-count-independent.
comptime PACKED_KEYS_DEC: Int = 32
comptime P_STAGES_DEC_PAGED: Int = 4

# Multicast syncpoints the target exposes (MCSP_0 .. MCSP_15). The pairwise
# kv split needs two per pair (the partial broadcast plus its ack), so it can
# only engage while `2 * n_heads` fits here.
comptime _DEC_MC_SYNCPOINTS: Int = 16

# Tiles a sequence must have before the pairwise kv split pays for itself.
# The split adds a fixed per-(batch, head) cost -- one merge, one NoC round
# trip and two extra intra-core barriers -- while the saving is proportional to
# the tile count, so there is a crossover. Measured on the TP=4 shard shapes
# (`bench_fa_decode_ab_sweep`, paired reps against a null control): the split
# wins at 8 tiles and more, and at 4 tiles or fewer it LOSES (worst at batch 8,
# where the fixed cost is paid once per batch). 8 is the first tile count at
# which every measured (shape, batch) arm is at or better than the unsplit
# path.
comptime _DEC_PAIR_MIN_TILES: Int = 8

# Tiles a sequence must have before the ACROSS-HEADS kv slice engages. The
# floor is `num_cores`, so that every core gets at least one whole tile; below
# it the launch falls back to the historical one-core-per-head partition for
# that batch. At `num_cores` tiles the DDR saving is already ~10x the NoC
# exchange (see the arithmetic in the item-5 notes).
comptime _DEC_SLICE_MIN_TILES_MULT: Int = 1

# Core -> (pair, role) map for the pairwise kv split, and the ONLY place that
# map is expressed. Two maps are meaningful:
#   BLOCK      (default) `pair = core % num_pairs`, `role = core / num_pairs`
#   NEIGHBOUR            `pair = core / 2`, `role = core % 2`
# BLOCK is the default for a measured reason: it leaves role 0 on exactly the
# cores that own those heads today (`core == head` for `core < num_pairs`) and
# recruits only the cores that are idle today, whereas NEIGHBOUR renumbers
# every head onto a strided core set -- and a strided active set HANGS the
# prologue Q DMA on this part (see the probe table in the item-5 notes; both
# {0,2,4,6} and {1,3,5,7} hang while {0,1,2,3} does not).
# The NoC adjacency map itself is undetermined -- single-source multicast runs
# at the same rate irrespective of destination -- so a measured map
# substitutes in these three helpers and the kernel body
# never re-derives the arithmetic. Pair choice is not bandwidth-critical here:
# the exchange is one ~2-4 KiB transfer per (batch, head), against 128 KiB of
# K plus 128 KiB of V per tile.


@inline(.always)
def _dec_pair_id[num_pairs: Int](core_id: Int) -> Int:
    """Pair index of `core_id`; also the head index that pair owns."""
    return core_id % num_pairs


@inline(.always)
def _dec_pair_role[num_pairs: Int](core_id: Int) -> Int:
    """Role of `core_id` in its pair.

    0 takes the low kv tiles and broadcasts its partial; 1 takes the high kv
    tiles (so it always owns the ragged last tile), receives the peer's
    partial, combines and stores.

    Under the BLOCK map that makes every broadcast run from a low core to a
    high core, which is the direction `test_multicast_parallel_groups`
    exercises; core 15 is never a source and core 0 is never a destination.
    """
    return core_id // num_pairs


@inline(.always)
def _dec_pair_partner[num_pairs: Int](core_id: Int) -> Int:
    """The other core of `core_id`'s pair."""
    return core_id + num_pairs if core_id < num_pairs else core_id - num_pairs


# Native all-HVX + HMX mask retained for bring-up/reference comparisons.
comptime FA_DECODE_NUM_HVX_NATIVE: Int = Int(target_num_hvx_threads())
comptime FA_DECODE_THREAD_MASK_NATIVE: UInt32 = UInt32(
    ((1 << FA_DECODE_NUM_HVX_NATIVE) - 1) | (1 << hmx_thread_id())
)
comptime FA_DECODE_NUM_HVX: Int = FA_DECODE_NUM_HVX_NATIVE
comptime FA_DECODE_LOAD_THREAD_ID: Int = Int(hmx_thread_id())
comptime FA_DECODE_THREAD_MASK: UInt32 = UInt32(
    ((1 << FA_DECODE_NUM_HVX_NATIVE) - 1) | (1 << FA_DECODE_LOAD_THREAD_ID)
)
# TEMPORARY native-team bring-up trace. Each checkpoint is emitted only by the
# load thread after an existing collective boundary, so a print proves every
# member of the selected HVX team reached that boundary. `qshim_log(FATAL)`
# aborts the command buffer; select exactly one stage per run.
#   1 metadata DMA + first team barrier completed
#   2 Q/K/V prologue DMA submit + team barrier completed
#   3 per-thread running-state init + team barrier completed
#   4 current-tile K/V DMA wait + team barrier completed
#   5 QK + softmax + PV + team barrier completed
#   6 epilogue output stores + final team barrier completed
#   20 selected load thread entered the kernel role
#   21 prologue Q DMA wait returned
#   22 prologue K/V prefetch submissions returned
#   23 prologue Q DMA submission returned
#   31 entered current-tile K DMA wait
#   32 current-tile K DMA wait returned
#   33 current-tile V DMA wait returned
# 0 disables fatal tracing.
comptime _DEC_NATIVE_TRACE_STAGE: Int = 0


@inline(.always)
def _dec_native_trace[stage: Int, msg: StaticString]():
    comptime if _DEC_NATIVE_TRACE_STAGE == stage:
        qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())


# Multicast-KV LOAD-DEDUP ring depth (GLOBAL fp16 decode only; see
# `_fa_decode_mc`). One combined [K|V] slot per stage; the group leader DMAs a
# tile from DDR once and multicasts it to the sharing peers, who receive into
# the same-offset slot instead of re-reading DDR. Doubles as (a) the leader's
# DDR prefetch depth, (b) the peers' multicast receive-ring depth, and (c) the
# cross-core group-barrier period, so a deeper ring amortizes both the periodic
# barrier and the NoC-broadcast tail over more tiles. Must be <= 16 (one
# `MCSP_*` syncpoint per slot, one group). 8 combined slots at D=512 fp16 are
# 8 * 2 * 128 * 512 * 2 B = 2 MiB of VTCM, well under the 8 MiB (v68) budget.
comptime MC_STAGES_DEC_PAGED: Int = 8


@inline(.always)
def _dec_meta_dma[
    # Sparse walk (see `_kv_tile_start`): the three transfers are issued
    # together and waited once instead of one after another.
    sparse: Bool = False,
](
    thread_id: UInt32,
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    qoffs_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    clens_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    lut_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_pages_per_seq: Int,
):
    """T4-side metadata DMA: q_offsets, cache_lengths, kv_lookup_table -> VTCM.

    NFC extraction of the metadata-DMA region; byte-for-byte the previously
    inlined body. DMA-only role -- caller gates the call with `if is_dma:` and
    the caller's post-DMA team barrier is unchanged.
    """
    var hq = DMAOps.submit_2d_unsafe(
        thread_id,
        q_offsets.unsafe_bitcast[UInt8](),
        qoffs_raw,
        UInt32(1),
        UInt32((batch_size + 1) * 4),
        UInt32((batch_size + 1) * 4),
        UInt32((batch_size + 1) * 4),
        True,
        0,
    )
    comptime if not sparse:
        _ = qshim_udma_wait(hq)
    var hcl = DMAOps.submit_2d_unsafe(
        thread_id,
        cache_lengths.unsafe_bitcast[UInt8](),
        clens_raw,
        UInt32(1),
        UInt32(batch_size * 4),
        UInt32(batch_size * 4),
        UInt32(batch_size * 4),
        True,
        0,
    )
    comptime if not sparse:
        _ = qshim_udma_wait(hcl)
    # The region form splits the copy when the row width overflows a native
    # 2-D descriptor's 16-bit width field.
    var hlut = DMAOps.submit_2d_region(
        thread_id,
        kv_lookup_table.unsafe_bitcast[UInt8](),
        lut_raw,
        UInt32(batch_size),
        UInt32(max_pages_per_seq * 4),
        UInt32(max_pages_per_seq * 4),
        UInt32(max_pages_per_seq * 4),
        True,
        False,
        0,
    )
    comptime if sparse:
        _ = qshim_udma_wait(hq)
        _ = qshim_udma_wait(hcl)
    _ = qshim_udma_wait(hlut)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_crouton_q[
    dtype: DType, //, D: Int, NHVX: Int
](
    q: ImmPointer[Scalar[dtype], _],
    staged: MutPointer[UInt8, _],
    row: Int,
    first: Int,
    count: Int,
    cols: Int,
    tid: Int,
):
    """Stages heads `first` to `first + count` of `row` from the batch grid
    `q`, `cols` columns wide."""
    for item in range(tid, count * (D // 64), NHVX):
        var gi = item // (D // 64)
        var col = (item % (D // 64)) * 64
        staged.unsafe_bitcast[Scalar[dtype]]().unsafe_store[width=64](
            gi * D + col,
            batch_crouton_load_row(q, row, (first + gi) * D + col, cols),
        )


@inline(.always)
def _dec_prologue_dma[
    dtype: DType,
    //,
    PRIME: Int,
    D: Int,
    DT: Int,
    DT_KV: Int,
    q_row_stride_elems: Int,
    kv_row_stride_elems: Int,
    BN: Int,
    # True = one cache row per token serves as both K and V (MLA absorbed
    # decode): the V descriptor is not issued and the caller aliases the V ring
    # onto the K ring.
    kv_shared: Bool = False,
    # Entries per row list when walking a request's union of selected blocks
    # (see `_kv_tile_start`); 0 = dense. Sparse tiles are fetched as one copy
    # whose single handle is stored in `K_handles`.
    selected_block_count: Int = 0,
    crouton_io: Bool = False,
    # Deferred-KV mode: `paged_meta`'s map supplies each block's mapped VA
    # and the meta's base offsets carry the in-block offset the bases hold
    # in pointer mode (`MapT` = `NoPageMap`).
    MapT: PageMap = NoPageMap,
](
    thread_id: UInt32,
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    v_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    Q_v_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm_addr: Array[Int, P_STAGES_DEC_PAGED],
    V_rm_addr: Array[Int, P_STAGES_DEC_PAGED],
    mut K_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    mut V_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    paged_meta: PagedTileMeta[MapT],
    group_count: Int,
    group_first: Int,
    q_seq_start: Int,
    kv_len_b: Int,
    tile_base: Int,
    tile_count: Int,
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Load-thread Q DMA plus K/V prefetch-ring priming.

    Primes the first `min(tile_count, PRIME)` tiles of this core's tile range
    into ring slots 0..PRIME-1. `PRIME` is `P_STAGES - 1`; the remaining slot
    is filled by the tile loop's first `_dec_prefetch_next`.
    `tile_base` is the range's first tile index (0, and
    `tile_count == num_kv_tiles_b`, unless a kv split or the sliding-window
    tile bound is engaged).

    `DT_KV` is the KV cache's element size in bytes, which is NOT `DT` on the
    quantised path: Q stays fp16 while the cache is bytes. The K/V bases are
    byte-typed and `_kv_dma_src_wide` returns their full source addresses, so
    base and offset agree in unit by construction; `DT` still sizes the Q
    descriptor.
    DMA-only role -- caller gates the call with `if is_dma:` and the caller's
    post-prime team barrier is unchanged.
    """
    comptime if not crouton_io:
        for gi in range(group_count):
            var h = group_first + gi
            var hq2 = DMAOps.submit_linear(
                thread_id,
                q.unsafe_offset(q_seq_start * q_row_stride_elems)
                .unsafe_offset(h * D)
                .unsafe_bitcast[UInt8](),
                UInt32(D * DT),
                Q_v_base.unsafe_offset(gi * D * DT),
                True,
                0,
            )
            _dec_native_trace[
                23, msg="[TRACE] DECODE NATIVE Q DMA SUBMIT RETURNED\n"
            ]()
            _ = qshim_udma_wait(hq2)
    _dec_native_trace[21, msg="[TRACE] DECODE NATIVE Q DMA WAIT RETURNED\n"]()
    var n_prefetch = tile_count
    if n_prefetch > PRIME:
        n_prefetch = PRIME
    for pi in range(n_prefetch):
        var pi_start = _kv_tile_start[selected_block_count, BN](
            tile_base + pi, sparse
        )
        var pi_rows = BN
        if pi_start + pi_rows > kv_len_b:
            pi_rows = kv_len_b - pi_start
        if pi_rows <= 0:
            continue
        var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=K_rm_addr[pi]
        )
        var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=V_rm_addr[pi]
        )
        var k_src = _kv_dma_src_wide[paged=True, elem_bytes=DT_KV](
            k_layer_base,
            paged_meta.k_base_off_bytes,
            pi_start,
            kv_row_stride_elems,
            paged_meta,
        )
        var v_src = _kv_dma_src_wide[paged=True, elem_bytes=DT_KV](
            v_layer_base,
            paged_meta.v_base_off_bytes,
            pi_start,
            kv_row_stride_elems,
            paged_meta,
        )
        comptime if selected_block_count > 0:
            K_handles[pi] = _submit_kv_tile_sparse[
                D * DT_KV,
                D * DT_KV,
                kv_row_stride_elems * DT_KV,
                D * DT_KV,
                D * DT_KV,
                kv_row_stride_elems * DT_KV,
                kv_shared,
            ](
                thread_id,
                k_src,
                k_dst,
                v_src,
                v_dst,
                pi_rows,
            )
            continue
        K_handles[pi] = DMAOps.submit_2d_unsafe(
            thread_id,
            k_src,
            k_dst,
            UInt32(pi_rows),
            UInt32(D * DT_KV),
            UInt32(D * DT_KV),
            UInt32(kv_row_stride_elems * DT_KV),
            True,
            0,
        )
        comptime if not kv_shared:
            V_handles[pi] = DMAOps.submit_2d_unsafe(
                thread_id,
                v_src,
                v_dst,
                UInt32(pi_rows),
                UInt32(D * DT_KV),
                UInt32(D * DT_KV),
                UInt32(kv_row_stride_elems * DT_KV),
                True,
                0,
            )
    _dec_native_trace[
        22, msg="[TRACE] DECODE NATIVE K/V PREFETCH SUBMITS RETURNED\n"
    ]()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_init_state[
    D: Int,
    D_VEC: Int,
    NHVX: Int,
](
    group_count: Int,
    tidx: Int,
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """HVX-side init of per-head running state (m=-inf, l=0, PV=0).

    NFC extraction; byte-for-byte the previously inlined body. HVX-only role --
    caller gates the call with `if is_hvx and tidx < NHVX:`.

    `hexagon_hvx` to prevent HVX instructions from getting hoisted.
    """
    for gi in range(group_count):
        pm_p.unsafe_offset(gi * NHVX + tidx)[] = Float32(-1.0e30)
        pl_p.unsafe_offset(gi * NHVX + tidx)[] = Float32(0)
        for vi in range(D_VEC):
            pv_p.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                (gi * NHVX + tidx) * D + vi * 64,
                SIMD[.float32, 64](0),
            )


@inline(.always)
def _dec_load[
    # See `_dec_prologue_dma`: no V descriptor was issued.
    kv_shared: Bool = False,
    # See `_dec_prologue_dma`: the tile's one handle is `K_handles[stage]`.
    selected_block_count: Int = 0,
](
    thread_id: UInt32,
    K_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    V_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    stage: Int,
    kv_rows: Int,
):
    """Load-thread DMA wait for the current K/V tile in ring slot `stage`.

    NFC extraction of the per-tile DMA-wait; byte-for-byte the previously
    inlined body. DMA-only role -- caller gates the call with `if is_dma:`. The
    caller's DMA-completion team barrier (fired right after this returns) and
    the P_STAGES=4 prefetch ring are unchanged; the matching next-tile DMA
    submit lives in `_dec_prefetch_next`, which the caller runs
    immediately after this barrier.
    """
    if kv_rows > 0:
        comptime if selected_block_count > 0:
            _ = qshim_udma_wait(K_handles[stage])
            return
        _dec_native_trace[
            31, msg="[TRACE] DECODE NATIVE ENTERING K DMA WAIT\n"
        ]()
        _ = qshim_udma_wait(K_handles[stage])
        _dec_native_trace[
            32, msg="[TRACE] DECODE NATIVE K DMA WAIT RETURNED\n"
        ]()
        comptime if not kv_shared:
            _ = qshim_udma_wait(V_handles[stage])
            _dec_native_trace[
                33, msg="[TRACE] DECODE NATIVE V DMA WAIT RETURNED\n"
            ]()


@inline(.always)
def _dec_prefetch_next[
    DIST: Int,
    D: Int,
    DT_KV: Int,
    kv_row_stride_elems: Int,
    BN: Int,
    # True = one cache row per token serves as both K and V (MLA absorbed
    # decode): the V descriptor is not issued and the caller aliases the V ring
    # onto the K ring.
    kv_shared: Bool = False,
    # See `_dec_prologue_dma`.
    selected_block_count: Int = 0,
    # See `_dec_prologue_dma`.
    MapT: PageMap = NoPageMap,
](
    thread_id: UInt32,
    k_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    v_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm_addr: Array[Int, P_STAGES_DEC_PAGED],
    V_rm_addr: Array[Int, P_STAGES_DEC_PAGED],
    mut K_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    mut V_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    paged_meta: PagedTileMeta[MapT],
    kvi: Int,
    kv_len_b: Int,
    tile_base: Int,
    tile_count: Int,
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """T4-side next-tile K/V DMA submission (paged offsets).

    Destination is ring slot `next_kvi % P_STAGES`. At `DIST == P_STAGES - 1`
    that is the slot tile `kvi - 1` finished with, released by tile
    `kvi - 1`'s post-compute barrier -- which precedes this tile's
    DMA-completion barrier, so the caller submits right AFTER that barrier
    and the per-descriptor cost overlaps HVX compute instead of sitting in
    the window where the whole team is blocked. DMA-only role -- caller
    gates the call with `if is_dma:`.

    `kvi` counts from this core's tile range, not from tile 0: absolute tile is
    `tile_base + kvi` and the range ends at `tile_count` tiles. Both are 0 /
    `num_kv_tiles_b` unless a kv split or the sliding-window tile bound is
    engaged.
    """
    var next_kvi = kvi + DIST
    if next_kvi < tile_count:
        var slot = next_kvi % P_STAGES_DEC_PAGED
        var next_start = _kv_tile_start[selected_block_count, BN](
            tile_base + next_kvi, sparse
        )
        var next_rows = BN
        if next_start + next_rows > kv_len_b:
            next_rows = kv_len_b - next_start
        if next_rows > 0:
            var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_addr[slot]
            )
            var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_addr[slot]
            )
            var k_src = _kv_dma_src_wide[paged=True, elem_bytes=DT_KV](
                k_layer_base,
                paged_meta.k_base_off_bytes,
                next_start,
                kv_row_stride_elems,
                paged_meta,
            )
            var v_src = _kv_dma_src_wide[paged=True, elem_bytes=DT_KV](
                v_layer_base,
                paged_meta.v_base_off_bytes,
                next_start,
                kv_row_stride_elems,
                paged_meta,
            )
            comptime if selected_block_count > 0:
                K_handles[slot] = _submit_kv_tile_sparse[
                    D * DT_KV,
                    D * DT_KV,
                    kv_row_stride_elems * DT_KV,
                    D * DT_KV,
                    D * DT_KV,
                    kv_row_stride_elems * DT_KV,
                    kv_shared,
                ](
                    thread_id,
                    k_src,
                    k_dst,
                    v_src,
                    v_dst,
                    next_rows,
                )
                return
            K_handles[slot] = DMAOps.submit_2d_unsafe(
                thread_id,
                k_src,
                k_dst,
                UInt32(next_rows),
                UInt32(D * DT_KV),
                UInt32(D * DT_KV),
                UInt32(kv_row_stride_elems * DT_KV),
                True,
                0,
            )
            comptime if not kv_shared:
                V_handles[slot] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    v_src,
                    v_dst,
                    UInt32(next_rows),
                    UInt32(D * DT_KV),
                    UInt32(D * DT_KV),
                    UInt32(kv_row_stride_elems * DT_KV),
                    True,
                    0,
                )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_qk_packed[
    dtype: DType,
    //,
    D: Int,
    D_VEC: Int,
    local_window: Int,
](
    kp_tile: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qpg: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    sp: Pointer[Float32, MutUnsafeAnyOrigin],
    key_begin: Int,
    sf32: Float32,
    mask_skip_below: Int,
) -> Float32:
    """Packed 4-way QK reduce for one HVX thread's 32-key slice of a full
    128-key decode tile.

    Processes the slice as eight groups of four keys: each group runs one packed
    4-way reduce (`reduce_sum_f32x4`), landing its four scores in a shared
    register, and the whole slice is scaled, masked, stored, and max-reduced as
    one width-32 vector. This replaces the per-key path's 32 horizontal reduces
    + 32 scalar VTCM stores + 32 serialized scalar-max compares. The MAC count
    is unchanged; the reduction reassociates, so results are not bit-identical
    to the per-key path (validated to the fp32 reference within the FA
    tolerance).

    Behind a `hexagon_hvx` boundary on purpose: this body is only reached on full
    tiles (`kv_rows == BN`), but its caller `_dec_mma_qk` is `@inline(.always)` and
    is itself folded into the decode kernel's per-(batch, head, tile) loop nest.
    Inlining the packed block there bloats that frame and spills into the
    manually-bumped VTCM region, which hangs the decode kernel even on the
    short-context tiles that never take this path (see plugin `CLAUDE.md`:
    `@inline(.never)` is load-bearing for fused kernels). A separate frame, entered
    only when the full-tile guard holds, keeps the always-inlined body lean.

    Args:
        kp_tile: This tile's row-major K (BN x D fp16) in VTCM.
        qpg: This head's Q row (D fp16) in VTCM.
        sp: Score buffer; this thread writes lanes `[key_begin, key_begin + 32)`.
        key_begin: First key index of this thread's slice (a multiple of 32).
        sf32: The `1/sqrt(head_dim)` attention scale.
        mask_skip_below: Sliding-window boundary; keys below it are masked
            (0 when `local_window == 0`).

    Returns:
        The max score over this thread's slice (folds into the running row max).
    """
    comptime NEG_INF = Float32(-1.0e30)
    # int32 lane ids for building placement / mask predicates. int32 (native
    # HVX) not `pred`'s DType.int (64-bit), whose emulated vector ops do not
    # lower cleanly on this target.
    comptime LANE32 = std_iota[.int32, 32]()

    var scores = SIMD[.float32, 32](0)
    # Runtime loop (not comptime-unrolled): the per-group body already unrolls
    # the 4 keys x D_VEC MACs, so unrolling the 8 groups too explodes compile
    # time on the HVX backend for no runtime benefit.
    for g in range(8):
        var group_key_begin = key_begin + g * 4
        var whole_masked = False
        comptime if local_window > 0:
            # All four keys in this group fall below the window.
            whole_masked = group_key_begin + 4 <= mask_skip_below
        if whole_masked:
            scores = LANE32.lt(SIMD[.int32, 32](g * 4)).select(
                scores, SIMD[.float32, 32](NEG_INF)
            )
        else:
            # Four separate SSA accumulators for this group's four QK dots --
            # deliberately NOT an `Array`. The per-key path (`_dec_mma_qk`
            # below) accumulates into a single scalar-typed SIMD `acc` that
            # stays in HVX registers and never touches the VTCM stack. Holding
            # the four accumulators in an `Array[SIMD[f32, 64], 4]` instead
            # makes the backend materialize an addressable stack object, and the
            # read-modify-write of it inside this runtime `for g` loop generates
            # VTCM stack traffic that scales with D_VEC; at D=512 (D_VEC=8, every
            # group active) that is enough to break the fused TP=4 decode. Named
            # SSA vars keep the four accumulators in registers, matching the
            # proven per-key accumulator. Dot order over vi is unchanged, so
            # results are bit-identical to the prior packed layout.
            var a0 = SIMD[.float32, 64](0)
            var a1 = SIMD[.float32, 64](0)
            var a2 = SIMD[.float32, 64](0)
            var a3 = SIMD[.float32, 64](0)
            # Dim-chunk (vi) outer, key inner: stream Q one 64-lane chunk at a
            # time so only a single Q vector register is live at once.
            comptime for vi in range(D_VEC):
                var qv = qpg.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    vi * 64
                )
                a0 = fmac_sf_hf[width=64](
                    a0,
                    qv,
                    kp_tile.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                        group_key_begin * D + vi * 64
                    ),
                )
                a1 = fmac_sf_hf[width=64](
                    a1,
                    qv,
                    kp_tile.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                        (group_key_begin + 1) * D + vi * 64
                    ),
                )
                a2 = fmac_sf_hf[width=64](
                    a2,
                    qv,
                    kp_tile.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                        (group_key_begin + 2) * D + vi * 64
                    ),
                )
                a3 = fmac_sf_hf[width=64](
                    a3,
                    qv,
                    kp_tile.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                        (group_key_begin + 3) * D + vi * 64
                    ),
                )
            # Splice the group's four scores into lanes [4g, 4g+3].
            var g32 = reduce_sum_f32x4(a0, a1, a2, a3)
            scores = LANE32.lt(SIMD[.int32, 32](g * 4)).select(scores, g32)
    scores = scores * SIMD[.float32, 32](sf32)
    comptime if local_window > 0:
        # Mask the boundary keys below the window inside a straddling group
        # (whole-masked groups were already handled above).
        var mask_lanes = mask_skip_below - key_begin
        if mask_lanes < 0:
            mask_lanes = 0
        if mask_lanes > 32:
            mask_lanes = 32
        scores = LANE32.lt(SIMD[.int32, 32](mask_lanes)).select(
            SIMD[.float32, 32](NEG_INF), scores
        )
    # `key_begin == tidx * PACKED_KEYS_DEC` (the caller's comptime gate), and
    # `sp` is fp32 off a 2048 B allocator base, so the byte offset is
    # `size_of[Float32]() * PACKED_KEYS_DEC * tidx` -- one full HVX vector per
    # thread, for ANY thread count. Asserted rather than assumed: an unaligned
    # HVX `vmem` does not fault, it silently writes the wrong lanes.
    comptime assert (
        PACKED_KEYS_DEC * size_of[Float32]() == HVX_VECTOR_SIZE
    ), "packed score store: PACKED_KEYS_DEC fp32 lanes must be one HVX vector"
    sp.unsafe_store[width=32, alignment=HVX_VECTOR_SIZE](key_begin, scores)
    return reduce_max(scores)[0]


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_mma_qk[
    dtype: DType,
    //,
    D: Int,
    D_VEC: Int,
    NHVX: Int,
    local_window: Int,
    packed_qk: Bool = True,
](
    kp_tile: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qpg: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    sp: Pointer[Float32, MutUnsafeAnyOrigin],
    kv_rows: Int,
    kv_len_b: Int,
    kv_tile_start: Int,
    tidx: Int,
    sf32: Float32,
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    gi: Int,
    mut m_old: Float32,
    mut m_new: Float32,
):
    """HVX-side QK GEMV for this thread's key-slice: writes S into `sp`, tracks
    the running row max.

    With `packed_qk` (default), a full tile (`kv_rows == BN`) is handed to the
    `hexagon_hvx` `_dec_qk_packed` helper, which reduces the thread's 32-key slice
    as eight packed groups of four (one `reduce_sum_f32x4` each) instead of 32
    per-key horizontal reduces. The helper has its own frame so its register /
    VTCM footprint does not bloat this `@inline(.always)` body (which is folded
    into the decode kernel's loop nest). Results are not bit-identical to the
    per-key path (the reduction reassociates; validated to the fp32 reference
    within the FA tolerance).

    `packed_qk=False` (and every tail tile where `kv_rows < BN`) runs the
    reference per-key path below. HVX-only role -- caller gates the call with
    `if is_hvx and tidx < NHVX:`.
    """
    var keys_per_thread = ceildiv(kv_rows, NHVX)
    var key_begin = tidx * keys_per_thread
    var key_end = key_begin + keys_per_thread
    if key_end > kv_rows:
        key_end = kv_rows
    m_old = pm_p.unsafe_offset(gi * NHVX + tidx)[]
    m_new = m_old
    var mask_skip_below: Int = 0
    comptime if local_window > 0:
        mask_skip_below = kv_len_b - local_window - kv_tile_start
        if mask_skip_below < 0:
            mask_skip_below = 0
        if mask_skip_below > kv_rows:
            mask_skip_below = kv_rows

    # `_dec_qk_packed` implements exactly `PACKED_KEYS` keys per thread (eight
    # groups of four), so it is only valid where a full tile splits into that
    # many keys per HVX thread. `ceildiv(BN, NHVX)` is comptime, so making that
    # the gate also makes `key_begin == tidx * PACKED_KEYS` a comptime fact --
    # which is what lets the helper's fp32 score store promise a full HVX-vector
    # alignment for ANY thread count (see `_dec_qk_packed`). At NHVX=4 the gate
    # holds (32 keys); at NHVX=7 (19) and NHVX=8 (16) it does not, and the
    # reference per-key path below runs instead -- correct, just without the
    # packed speedup. Generalizing `_dec_qk_packed` to a 16- or 19-key slice is
    # the way to get it back, and doing so must snap the score store to the
    # `W_EXP` window (as `_dec_softmax` does) or the assert there will fail the
    # build. The packed reduce lives behind a `hexagon_hvx` boundary (see
    # `_dec_qk_packed`) so it does not bloat this inlined body and spill into
    # VTCM.
    comptime if packed_qk and ceildiv(BN_DEC_PAGED, NHVX) == PACKED_KEYS_DEC:
        if kv_rows == BN_DEC_PAGED and (key_end - key_begin) == PACKED_KEYS_DEC:
            var slice_max = _dec_qk_packed[
                D=D, D_VEC=D_VEC, local_window=local_window
            ](kp_tile, qpg, sp, key_begin, sf32, mask_skip_below)
            if slice_max > m_new:
                m_new = slice_max
            return

    # Reference per-key path: tail tiles (kv_rows < BN) and the packed_qk=False
    # baseline. Byte-for-byte the original body. q_regs is loaded here (not
    # above) so the packed path never pays for it.
    comptime NEG_INF = Float32(-1.0e30)
    var q_regs = Array[SIMD[dtype, 64], D_VEC](fill=SIMD[dtype, 64](0))
    for vi in range(D_VEC):
        q_regs[vi] = qpg.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
            vi * 64
        )
    for key in range(key_begin, key_end):
        comptime if local_window > 0:
            if key < mask_skip_below:
                sp.unsafe_offset(key)[] = NEG_INF
                continue
        var acc = SIMD[.float32, 64](0)
        comptime for vi in range(D_VEC):
            var kvec = kp_tile.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                key * D + vi * 64
            )
            acc = fmac_sf_hf[width=64](acc, q_regs[vi], kvec)
        var s_key = reduce_add(acc)[0] * sf32
        sp.unsafe_offset(key)[] = s_key
        if s_key > m_new:
            m_new = s_key


@inline(.always)
def _dec_correction[
    D: Int,
    D_VEC: Int,
    NHVX: Int,
    lazy_rescale_threshold: Float32,
    # A/B arms for the quantised twin's `po_seed_variant`. `seed_po` False
    # hands the scalar factor to `_dec_mma_pv` instead of seeding here;
    # `seed_unroll` makes the seeding loops comptime. The defaults are the
    # fp16 path's body.
    seed_po: Bool = True,
    seed_unroll: Bool = False,
](
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    gi: Int,
    tidx: Int,
    m_old: Float32,
    mut m_new: Float32,
    mut l_new: Float32,
    mut po: Array[SIMD[.float32, 64], D_VEC],
) -> Float32:
    """HVX-side lazy-rescale correction: seeds `po` from the running PV
    accumulator (rescaled if the max moved past the lazy gate) and `l_new`
    from the running denominator.

    NFC extraction; byte-for-byte the previously inlined body. HVX-only role --
    caller gates the call with `if is_hvx and tidx < NHVX:`.

    Returns the rescale factor so a `seed_po=False` arm can apply it in
    `_dec_mma_pv`; the returned value is dead on the default arm.
    """
    var correction = Float32(1)
    comptime if lazy_rescale_threshold > 0.0:
        if m_new - m_old > lazy_rescale_threshold:
            correction = exp_approx(Float32(m_old - m_new))[0]
        else:
            m_new = m_old
    else:
        if m_new > m_old:
            correction = exp_approx(Float32(m_old - m_new))[0]
    l_new = pl_p.unsafe_offset(gi * NHVX + tidx)[] * correction
    comptime if seed_po:
        if correction == Float32(1):
            comptime if seed_unroll:
                comptime for vi in range(D_VEC):
                    po[vi] = pv_p.unsafe_load[
                        width=64, alignment=HVX_VECTOR_SIZE
                    ]((gi * NHVX + tidx) * D + vi * 64)
            else:
                for vi in range(D_VEC):
                    po[vi] = pv_p.unsafe_load[
                        width=64, alignment=HVX_VECTOR_SIZE
                    ]((gi * NHVX + tidx) * D + vi * 64)
        else:
            var c_vec = SIMD[.float32, 64](correction)
            comptime if seed_unroll:
                comptime for vi in range(D_VEC):
                    po[vi] = (
                        pv_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                            (gi * NHVX + tidx) * D + vi * 64
                        )
                        * c_vec
                    )
            else:
                for vi in range(D_VEC):
                    po[vi] = (
                        pv_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                            (gi * NHVX + tidx) * D + vi * 64
                        )
                        * c_vec
                    )
    return correction


@inline(.always)
def _dec_softmax[
    # THE PV LANE-ORDER SWITCH, one of three sites that must agree (the others
    # are `_dec_mma_pv` and `_dec_epilogue`). True packs each probability as
    # the duplicated fp16 word `fmac_sf_hf` consumes and anchors the exp
    # windows to the score buffer's grid; False leaves fp32 probabilities in
    # place for the plain `scalar * vector` accumulate. All three or none.
    pv_fmac: Bool = True,
](
    sp: Pointer[Float32, MutUnsafeAnyOrigin],
    key_begin: Int,
    key_end: Int,
    m_new: Float32,
    mut l_new: Float32,
):
    """HVX-side softmax exp over this thread's key-slice (vector width=32),
    denominator accumulation into `l_new`, and in-place repack of each
    probability into the duplicated-fp16 word `_dec_mma_pv` splats.

    `sp[key]` is overwritten with the 32-bit pattern `[p_hf, p_hf]` (read as
    int32, not fp32) so the PV GEMV can broadcast it with `splat_word_hf` and
    feed `fmac_sf_hf` directly -- one `V6_vmpy_sf_hf_acc` per (key, dim-chunk)
    instead of widening V to fp32 and doing a separate multiply-add. The buffer
    is reused in place: an fp32 score and a packed fp16 pair are both 4 bytes,
    so no extra VTCM is carved and each thread still writes only its own
    `[key_begin, key_end)` lanes.

    `l_new` accumulates the fp16-rounded probabilities, matching what the PV
    GEMV actually multiplies, so numerator and denominator stay consistent.

    Requires `sp` to be at least W_EXP-float aligned (it is: the callers pass
    the HMX_ALIGNMENT-aligned score buffer), because the exp windows are
    anchored to the buffer's W_EXP grid rather than to `key_begin`.

    HVX-only role -- caller gates the call with `if is_hvx and tidx < NHVX:`.

    With `pv_fmac` False none of that applies: the probabilities stay fp32 in
    place, the windows are slice-relative and a short slice falls to a scalar
    tail. That arm exists so the quantised instantiations stay bit-identical to
    the body they shipped with -- porting them to the packed form is a
    measurable change, not an NFC one.

    Target family: dragonfly (Hexagon v68 HVX, 128B mode).
    """
    comptime if not pv_fmac:
        comptime W_EXP_S = 32
        var vec_key_end = (
            key_begin + ((key_end - key_begin) // W_EXP_S) * W_EXP_S
        )
        var m_new_v = SIMD[.float32, W_EXP_S](m_new)
        var l_vec = SIMD[.float32, W_EXP_S](0)
        var k = key_begin
        while k < vec_key_end:
            var s_vec = sp.unsafe_load[width=W_EXP_S](k)
            var p_vec = exp_approx(s_vec - m_new_v)
            sp.unsafe_store[width=W_EXP_S](k, p_vec)
            l_vec += p_vec
            k += W_EXP_S
        l_new += l_vec.reduce_add()
        while k < key_end:
            var p = exp_approx(Float32(sp.unsafe_offset(k)[] - m_new))[0]
            sp.unsafe_offset(k)[] = p
            l_new += p
            k += 1
        return
    comptime W_EXP = 32
    comptime VEC_BYTES = W_EXP * size_of[Float32]()
    # int32 lane ids for the window predicate. int32 (native HVX) not `pred`'s
    # DType.int, whose 64-bit vector compare is emulated -- same reason
    # `_dec_qk_packed` builds its lane ids this way.
    comptime LANE32 = std_iota[.int32, W_EXP]()
    var spw = sp.unsafe_bitcast[Scalar[.int32]]()
    var m_new_v32 = SIMD[.float32, W_EXP](m_new)
    var l_vec = SIMD[.float32, W_EXP](0)
    # Walk W_EXP-aligned windows of `sp`, not slice-relative ones, and predicate
    # the lanes this thread owns. `sp` is HMX_ALIGNMENT-aligned and `key_end <=
    # BN`, so every window is a VEC_BYTES-aligned access inside the buffer, and
    # `masked_store` may not write a masked-off lane, so a neighbouring HVX
    # thread's lanes are never touched. Holding the fp32->fp16 convert at vector
    # width is the point: a scalar convert is a `__truncsfhf2` plus an
    # `__extendhfsf2` libcall on this target, and a slice shorter than W_EXP is
    # not the rare case -- it is every tile once NHVX passes BN / W_EXP, where
    # FA_DECODE_NUM_HVX = 7 gives ceildiv(128, 7) = 19, and it is every
    # sequence's last, short tile even at NHVX = 4.
    var w = (key_begin // W_EXP) * W_EXP
    while w < key_end:
        var lo = key_begin - w
        if lo < 0:
            lo = 0
        var hi = key_end - w
        if hi > W_EXP:
            hi = W_EXP
        if lo == 0 and hi == W_EXP:
            var s_vec = sp.unsafe_load[width=W_EXP, alignment=VEC_BYTES](w)
            var p_hf = exp_approx(s_vec - m_new_v32).cast[.float16]()
            l_vec += p_hf.cast[.float32]()
            # Word i of the interleave is [p_hf[i], p_hf[i]], read as one lane.
            spw.unsafe_store[width=W_EXP, alignment=VEC_BYTES](
                w, bitcast[.int32, W_EXP](p_hf.interleave(p_hf))
            )
        else:
            var keep = LANE32.ge(SIMD[.int32, W_EXP](lo)) & LANE32.lt(
                SIMD[.int32, W_EXP](hi)
            )
            var s_vec = masked_load[
                dtype=.float32, size=W_EXP, alignment=VEC_BYTES
            ](
                addr=sp.unsafe_offset(w),
                mask=keep,
                passthrough=SIMD[.float32, W_EXP](0),
            )
            # A masked-off lane must not reach `l_new`: it holds the passthrough
            # zero, and exp(0 - m_new) is not zero.
            var p_hf = keep.select(
                exp_approx(s_vec - m_new_v32).cast[.float16](),
                SIMD[.float16, W_EXP](0),
            )
            l_vec += p_hf.cast[.float32]()
            masked_store[size=W_EXP, alignment=VEC_BYTES](
                value=bitcast[.int32, W_EXP](p_hf.interleave(p_hf)),
                addr=spw.unsafe_offset(w),
                mask=keep,
            )
        w += W_EXP
    l_new += l_vec.reduce_add()


@inline(.always)
def _dec_mma_pv[
    dtype: DType,
    //,
    D: Int,
    D_VEC: Int,
    NHVX: Int,
    # See `_dec_softmax`: True consumes the packed-fp16 P with one
    # `fmac_sf_hf` and leaves `po` in the MAC's even/odd lane order; False is
    # the nine-op fp32 widen that leaves it in natural channel order.
    pv_fmac: Bool = True,
    # `po_seed_variant == 3`: seed the accumulator here instead of receiving it
    # pre-seeded, so its live range starts after `_dec_softmax`.
    seed_po: Bool = False,
](
    vp_tile: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    sp: Pointer[Float32, MutUnsafeAnyOrigin],
    key_begin: Int,
    key_end: Int,
    mut po: Array[SIMD[.float32, 64], D_VEC],
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    gi: Int,
    tidx: Int,
    m_new: Float32,
    l_new: Float32,
    correction: Float32 = Float32(1),
):
    """HVX-side PV GEMV over this thread's key-slice, then commit the running
    (m, l, PV) state back to VTCM.

    One `fmac_sf_hf` (`V6_vmpy_sf_hf_acc`) per (key, dim-chunk): P arrives from
    `_dec_softmax` already packed as the duplicated-fp16 word `splat_word_hf`
    broadcasts, and V is consumed as fp16 in place. Widening V to fp32 first --
    what `po[vi] += SIMD[.float32, 64](sp[key]) * vvec.cast[.float32]()` lowers
    to -- costs nine HVX ops per (key, dim-chunk) on this target: a widening
    `vmpy(V.hf, 1.0.hf)` pair, two `qf32 -> sf` converts, a `vshuff` to undo
    the widening op's even/odd lane split, two `vmpy.sf` and two `vadd.sf`.

    The accumulator therefore stays in the MAC's native even/odd lane order
    (`po` lane `(c >> 1) + 32 * (c & 1)` holds output channel `c`). Every other
    operation on it is order-agnostic -- `_dec_init_state` zeroes it,
    `_dec_correction` scales it by a scalar, `_dec_epilogue` reduces across
    threads lane-wise -- so the permutation is undone exactly once, in
    `_dec_epilogue`, just before the DDR store.

    HVX-only role -- caller gates the call with `if is_hvx and tidx < NHVX:`.

    Target family: dragonfly (Hexagon v68 HVX, 128B mode).
    """
    comptime assert (
        dtype == .float16
    ), "decode PV GEMV feeds V straight into the `.hf` MAC"
    comptime if seed_po:
        # Every index comptime and `* c_vec` unconditional: multiplying by
        # exactly 1.0 is exact, so a `correction == 1` fast path would save
        # instructions, not bits, and branching here emits two unrolled copies
        # of the loop.
        var c_vec = SIMD[.float32, 64](correction)
        comptime for vi in range(D_VEC):
            po[vi] = (
                pv_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    (gi * NHVX + tidx) * D + vi * 64
                )
                * c_vec
            )
    comptime if pv_fmac:
        var spw = sp.unsafe_bitcast[Scalar[.int32]]()
        for key in range(key_begin, key_end):
            var p_hf = splat_word_hf(spw.unsafe_offset(key)[])
            comptime for vi in range(D_VEC):
                po[vi] = fmac_sf_hf[width=64](
                    po[vi],
                    p_hf,
                    bitcast[.float16, 64](
                        vp_tile.unsafe_load[
                            width=64, alignment=HVX_VECTOR_SIZE
                        ](key * D + vi * 64)
                    ),
                )
    else:
        for key in range(key_begin, key_end):
            var pv_scalar = SIMD[.float32, 64](sp.unsafe_offset(key)[])
            comptime for vi in range(D_VEC):
                var vvec = vp_tile.unsafe_load[
                    width=64, alignment=HVX_VECTOR_SIZE
                ](key * D + vi * 64).cast[DType.float32]()
                po[vi] += pv_scalar * vvec
    pm_p.unsafe_offset(gi * NHVX + tidx)[] = m_new
    pl_p.unsafe_offset(gi * NHVX + tidx)[] = l_new
    comptime for vi in range(D_VEC):
        pv_p.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            (gi * NHVX + tidx) * D + vi * 64, po[vi]
        )


@inline(.always)
def _dec_partial_weights[
    NPART: Int,
    MS_STRIDE: Int,
](
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    part_first: Int,
    mut M: Float32,
    mut L: Float32,
    mut w_arr: Array[Float32, NPART],
):
    """Rebases NPART online-softmax partials onto their common max.

    Returns the common max `M`, the rescaled denominator `L`, and the per
    partial rescale weights `w_arr[t] = exp(m_t - M)` that the matching PV
    reduce applies. `part_first + t` indexes partial `t`; consecutive m / l
    entries sit `MS_STRIDE` fp32 elements apart.

    This is the whole of the decode path's partial-combination arithmetic, in
    one place: both the intra-core NHVX-way reduce and the inter-core 2-way
    reduce call it, so a partial from either level is formed identically.

    A partial that saw no keys carries `m = -1.0e30`, and `exp_approx`
    saturates to exactly 0.0 below about -88, so such a partial contributes
    exactly nothing whenever any sibling saw a real score.
    """
    M = pm_p.unsafe_offset(part_first * MS_STRIDE)[]
    for t in range(1, NPART):
        var v_ = pm_p.unsafe_offset((part_first + t) * MS_STRIDE)[]
        if v_ > M:
            M = v_
    for t in range(NPART):
        w_arr[t] = exp_approx(
            Float32(pm_p.unsafe_offset((part_first + t) * MS_STRIDE)[] - M)
        )[0]
    L = Float32(0)
    for t in range(NPART):
        L += pl_p.unsafe_offset((part_first + t) * MS_STRIDE)[] * w_arr[t]


@inline(.always)
def _dec_accum_chunk[
    NPART: Int,
    PART_STRIDE: Int,
](
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    part_first: Int,
    vi: Int,
    w_arr: Array[Float32, NPART],
) -> SIMD[.float32, 64]:
    """One 64-lane dim-chunk of the rescaled PV reduce over NPART partials.

    Lane-wise, so it runs directly on the even/odd lane order
    `_dec_mma_pv`'s `V6_vmpy_sf_hf_acc` accumulates in. Consecutive partials
    sit `PART_STRIDE` fp32 elements apart.
    """
    var acc = SIMD[.float32, 64](0)
    for t in range(NPART):
        acc += pv_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
            (part_first + t) * PART_STRIDE + vi * 64
        ) * SIMD[DType.float32, 64](w_arr[t])
    return acc


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_epilogue[
    dtype: DType,
    //,
    D: Int,
    D_VEC: Int,
    NHVX: Int,
    NPART: Int = NHVX,
    PART_STRIDE: Int = D,
    MS_STRIDE: Int = 1,
    # See `_dec_softmax`: with `pv_fmac` False `po` is already in natural
    # channel order and MUST NOT be un-permuted here.
    pv_fmac: Bool = True,
    # Emit the `out_scale` multiply at all. It has to be comptime: `out_scale`
    # is a RUNTIME operand, so `* 1.0` on the paths that do not need it does
    # not reliably fold away -- measured as +10 packets on one instantiation
    # of this kernel.
    use_out_scale: Bool = False,
    has_sink: Bool = False,
    crouton_io: Bool = False,
](
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    out_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gi: Int,
    tidx: Int,
    # Folds a quantised V dequant scale that is constant across keys and
    # channels into the final normalization; 1.0 (a no-op) everywhere else.
    out_scale: Float32 = 1.0,
    # This head's attention-sink logit, read only when `has_sink`.
    sink: Float32 = 0.0,
    # With `crouton_io`, the output row and the width of the batch grid
    # `out_head_ddr` points into.
    crouton_row: Int = 0,
    crouton_cols: Int = 0,
):
    """HVX-side reduce over NPART partial (m, l, PV) states for one head, then
    normalize and write the output row to DDR.

    The permutation `_dec_mma_pv` accumulates in is undone here, once per
    (head, dim-chunk), by re-interleaving the two halves just before the store
    -- the same fix-up the compiler used to emit per (key, dim-chunk) inside
    the GEMV.

    NPART defaults to NHVX, i.e. reduce this core's per-thread partials laid
    out at `gi * NHVX + t`. The pairwise kv split calls it a second time with
    `NPART = 2` over the two per-CORE partials in the exchange buffer, whose
    slot stride is `PART_STRIDE` and whose m / l entries are `MS_STRIDE` apart.
    `NHVX` always stays the thread count: it is what distributes the dim-chunks
    over threads, and each chunk must be computed and stored exactly once.

    HVX-only role -- caller gates the call with `if is_hvx and tidx < NHVX:`.

    Target family: dragonfly (Hexagon v68 HVX, 128B mode).
    """
    var M = Float32(0)
    var L = Float32(0)
    var w_arr = Array[Float32, NPART](fill=Float32(0))
    _dec_partial_weights[NPART=NPART, MS_STRIDE=MS_STRIDE](
        pm_p, pl_p, gi * NPART, M, L, w_arr
    )
    comptime if has_sink:
        L += sink_denominator_term(sink, M)
    var inv_L = Float32(1) / L if L > 0 else Float32(0)
    comptime if use_out_scale:
        inv_L = inv_L * out_scale
    var inv_L_vec = SIMD[.float32, 64](inv_L)
    for vi in range(tidx, D_VEC, NHVX):
        var acc = (
            _dec_accum_chunk[NPART=NPART, PART_STRIDE=PART_STRIDE](
                pv_p, gi * NPART, vi, w_arr
            )
            * inv_L_vec
        )
        comptime if pv_fmac:
            # Undo the MAC lane split: lane `(c >> 1) + 32 * (c & 1)` holds
            # output channel `c`, so interleaving the halves restores channel
            # order.
            var chans = acc.slice[32, offset=0]().interleave(
                acc.slice[32, offset=32]()
            )
            comptime if crouton_io:
                batch_crouton_store_row(
                    out_head_ddr,
                    crouton_row,
                    vi * 64,
                    crouton_cols,
                    chans.cast[dtype](),
                )
            else:
                out_head_ddr.unsafe_store[width=64](
                    vi * 64, chans.cast[dtype]()
                )
        else:
            comptime if crouton_io:
                batch_crouton_store_row(
                    out_head_ddr,
                    crouton_row,
                    vi * 64,
                    crouton_cols,
                    acc.cast[dtype](),
                )
            else:
                out_head_ddr.unsafe_store[width=64](vi * 64, acc.cast[dtype]())


@inline(.always)
def _dec_store_reduced[
    dtype: DType,
    //,
    D: Int,
    D_VEC: Int,
    NHVX: Int,
    NPART: Int,
    PART_STRIDE: Int,
    MS_STRIDE: Int,
    pv_fmac: Bool = True,
    use_out_scale: Bool = False,
    has_sink: Bool = False,
    crouton_io: Bool = False,
](
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    out_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gi: Int,
    tidx: Int,
    out_scale: Float32 = 1.0,
    sink: Float32 = 0.0,
    crouton_row: Int = 0,
    crouton_cols: Int = 0,
):
    """`_dec_epilogue` behind a frame boundary, for the split paths.

    One helper covers all three final reduces: `NPART = NHVX` over this core's
    per-thread states (the unsplit fallback), `NPART = 2` over a pair's two
    per-core partials, and `NPART = 1` over an already fully reduced partial
    (the across-heads tree root, where the only work left is normalize,
    un-permute and store).
    """
    _dec_epilogue[
        D=D,
        D_VEC=D_VEC,
        NHVX=NHVX,
        NPART=NPART,
        PART_STRIDE=PART_STRIDE,
        MS_STRIDE=MS_STRIDE,
        pv_fmac=pv_fmac,
        use_out_scale=use_out_scale,
        has_sink=has_sink,
        crouton_io=crouton_io,
    ](
        pm_p,
        pl_p,
        pv_p,
        out_head_ddr,
        gi,
        tidx,
        out_scale,
        sink,
        crouton_row,
        crouton_cols,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _dec_merge_to_partial[
    D: Int,
    D_VEC: Int,
    NHVX: Int,
](
    pm_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pl_p: Pointer[Float32, MutUnsafeAnyOrigin],
    pv_p: Pointer[Float32, MutUnsafeAnyOrigin],
    xo: Pointer[Float32, MutUnsafeAnyOrigin],
    xm: Pointer[Float32, MutUnsafeAnyOrigin],
    xl: Pointer[Float32, MutUnsafeAnyOrigin],
    gi: Int,
    tidx: Int,
):
    """Reduces this core's NHVX per-thread states for one head into ONE fp32
    online-softmax partial, written as `O` at `xo` and the scalars at
    `xm` / `xl`.

    `_dec_epilogue` stopping one step early: no normalization and no lane
    un-permutation, so the result is still a partial and can be reduced again
    against a peer core's partial (by `_dec_epilogue` with `NPART = 2`, which
    normalizes and un-permutes then).

    Callers keep the three inside one padded slot (`[O: D fp32][m][l]`) so the
    scalars ride along in the same broadcast as `O`.

    HVX-only role -- caller gates the call with `if is_hvx and tidx < NHVX:`.
    INLINING: `hexagon_hvx`. Its body is a full D-length vector loop, it sits
    under a runtime predicate (`split_active` / `slice_active`), and the
    across-heads path calls it once per head -- so a boundary both prevents the
    reordering that deadlocks on HVX unit reservation and stops eight copies of
    the loop landing in the kernel nest. It runs once per (batch, head), never
    per tile, so the boundary cost does not sit on any hot path.

    Target family: dragonfly (Hexagon v68 HVX, 128B mode).
    """
    var M = Float32(0)
    var L = Float32(0)
    var w_arr = Array[Float32, NHVX](fill=Float32(0))
    _dec_partial_weights[NPART=NHVX, MS_STRIDE=1](
        pm_p, pl_p, gi * NHVX, M, L, w_arr
    )
    if tidx == 0:
        xm[] = M
        xl[] = L
    for vi in range(tidx, D_VEC, NHVX):
        xo.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            vi * 64,
            _dec_accum_chunk[NPART=NHVX, PART_STRIDE=D](
                pv_p, gi * NHVX, vi, w_arr
            ),
        )


@inline(.always)
def _dec_mc_submit_kv[
    D: Int,
    DT: Int,
    kv_row_stride_elems: Int,
    BN: Int,
](
    thread_id: UInt32,
    k_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    v_layer_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    slot_addr: Int,
    slot: Int,
    mut K_handles: Array[UInt32, MC_STAGES_DEC_PAGED],
    mut V_handles: Array[UInt32, MC_STAGES_DEC_PAGED],
    paged_meta: PagedTileMeta,
    kvi: Int,
    kv_len_b: Int,
):
    """Leader-side DDR DMA of one paged K/V tile into a combined `[K | V]` ring
    slot (K at `slot_addr`, V at `slot_addr + BN*D*DT`).

    The combined slot lets the whole tile broadcast to the sharing peers in a
    single `qshim_multicast_xfer`. Byte-for-byte the same 2D paged DMA the
    per-core path submits in `_dec_prologue_dma` / `_dec_prefetch_next`; only
    the destination (one contiguous slot instead of two separate rings) differs.
    DMA-only role -- caller gates with `if is_dma and is_leader:`.
    """
    var tile_start = kvi * BN
    var rows = BN
    if tile_start + rows > kv_len_b:
        rows = kv_len_b - tile_start
    if rows <= 0:
        return
    var k_src = _kv_dma_src[paged=True, elem_bytes=DT](
        k_layer_base,
        0,
        tile_start,
        kv_row_stride_elems,
        paged_meta,
    )
    var v_src = _kv_dma_src[paged=True, elem_bytes=DT](
        v_layer_base,
        0,
        tile_start,
        kv_row_stride_elems,
        paged_meta,
    )
    var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot_addr
    )
    var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot_addr + BN * D * DT
    )
    K_handles[slot] = DMAOps.submit_2d_unsafe(
        thread_id,
        k_src,
        k_dst,
        UInt32(rows),
        UInt32(D * DT),
        UInt32(D * DT),
        UInt32(kv_row_stride_elems * DT),
        True,
        0,
    )
    V_handles[slot] = DMAOps.submit_2d_unsafe(
        thread_id,
        v_src,
        v_dst,
        UInt32(rows),
        UInt32(D * DT),
        UInt32(D * DT),
        UInt32(kv_row_stride_elems * DT),
        True,
        0,
    )


@inline(.always)
def _fa_decode_mc[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int,
    max_lut_pages_per_seq: Int,
    num_hvx_threads: Int,
    load_thread_id: Int,
    packed_qk: Bool,
    lazy_rescale_threshold: Float32,
    _is_cache_length_accurate: Bool,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    core_id: Int,
    thread_id: UInt32,
    is_dma: Bool,
    h_start: Int,
    h_end: Int,
):
    """Multicast-KV LOAD-DEDUP decode body (GLOBAL fp16, `n_kv_heads == 1`).

    All active cores {0 .. n_heads-1} own one head each and share one kv_head,
    so they DMA byte-identical K/V. Deep fp16 GLOBAL decode is DDR-contention-
    bound; this removes the R-way redundant DDR read by having the group LEADER
    (lowest core, never core 15) DMA each tile from DDR ONCE and multicast it
    over the NoC to the R-1 peers, who receive into the same-offset VTCM slot
    instead of re-reading DDR.

    Off-critical-path structure (the whole point -- a naive per-tile rendezvous
    goes net-negative):
      * The broadcast is async and issued right after the leader's (now
        uncontended) DDR wait, so its NoC transfer overlaps the leader's own
        HVX compute of the same tile; the peer's `wait_on_multicast` REPLACES
        its DDR wait rather than adding a serial step.
      * Tiles run in windows of `RING`; the leader keeps a `RING`-deep DDR
        prefetch and each slot doubles as the peers' receive slot, so the leader
        can run ahead by up to a window while peers drain.
      * A periodic cross-core group barrier at each window boundary drains every
        peer's receive (the NoC has finished reading the leader's slots), which
        is what makes reusing the `RING` ring slots and the `RING` multicast
        syncpoints safe. A deeper ring amortizes this barrier + the NoC tail
        over more tiles.

    Reuses the per-core path's HVX compute helpers verbatim (`_dec_init_state`,
    `_dec_mma_qk`, `_dec_correction`, `_dec_softmax`, `_dec_mma_pv`,
    `_dec_epilogue`); only DDR/broadcast/ring/barrier management is new. Output
    is therefore bit-identical to the per-core path (multicast is a pure
    VTCM->VTCM copy of the same bytes).
    """
    comptime D = head_dim
    comptime D_VEC = D // 64
    comptime DT = size_of[Scalar[dtype]]()
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime group_size = H // Hkv
    comptime NHVX = num_hvx_threads
    comptime THREAD_MASK = UInt32(((1 << NHVX) - 1) | (1 << load_thread_id))
    comptime BN = BN_DEC_PAGED
    comptime RING = MC_STAGES_DEC_PAGED
    comptime MAX_HEADS_PER_GROUP = group_size
    comptime local_window = 0

    comptime q_row_stride_elems = H * D
    comptime o_row_stride_elems = H * D
    comptime kv_row_stride_elems = Hkv * D

    comptime Q_OFFSETS_BYTES = (max_batch + 1) * 4
    comptime CACHE_LEN_BYTES = max_batch * 4
    comptime LUT_BYTES = max_batch * max_lut_pages_per_seq * 4
    comptime KV_SLOT_BYTES = 2 * BN * D * DT
    comptime PTR_BYTES = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()

    var is_hvx = not is_dma
    var tidx = Int(thread_id)

    # ---- VTCM allocation (combined [K|V] ring + multicast offset table). ----
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # Multicast dst offsets are measured from the device's VTCM base.
    var vtcm_origin = Int(vtcm.base)
    var qoffs_raw = vtcm.alloc[alignment=8](Q_OFFSETS_BYTES)
    var clens_raw = vtcm.alloc[alignment=8](CACHE_LEN_BYTES)
    var lut_raw = vtcm.alloc[alignment=8](LUT_BYTES)
    var Q_v_base = vtcm.alloc(MAX_HEADS_PER_GROUP * D * DT)
    var KV_rm_addr = Array[Int, RING](fill=Int(0))
    for _s in range(RING):
        KV_rm_addr[_s] = Int(vtcm.alloc(KV_SLOT_BYTES))
    var S_v = vtcm.alloc(BN * 4)
    var PM_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PL_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PV_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * D * 4)
    var mc_off_raw = vtcm.alloc[alignment=8](num_cores * PTR_BYTES)
    var dstoff_raw = vtcm.alloc[alignment=8](4)

    var q_offs = qoffs_raw.unsafe_bitcast[UInt32]()
    var c_lens = clens_raw.unsafe_bitcast[UInt32]()
    var lut_vtcm = lut_raw.unsafe_bitcast[UInt32]()
    var Qp_base = Q_v_base.unsafe_bitcast[Scalar[dtype]]()
    # P5 contract gate: every `alignment=HVX_VECTOR_SIZE` load/store below
    # promises the compiler a 128 B-aligned address, and an unaligned HVX `vmem`
    # does not fault -- it silently reads the wrong data. The bases come from
    # an `HMX_ALIGNMENT` (2048) allocation and every offset is a multiple of
    # `D * size_of[dtype]()` or `W_EXP * 4`, both multiples of 128, so this
    # holds by construction. Checked once per launch, not in the loops.
    debug_assert(
        Int(Q_v_base) % HVX_VECTOR_SIZE == 0
        and Int(S_v) % HVX_VECTOR_SIZE == 0
        and Int(PV_v) % HVX_VECTOR_SIZE == 0,
        "decode VTCM bases must be HVX_VECTOR_SIZE-aligned",
    )
    for _s in range(RING):
        debug_assert(
            KV_rm_addr[_s] % HVX_VECTOR_SIZE == 0,
            "decode K/V ring slots must be HVX_VECTOR_SIZE-aligned",
        )
    var sp = S_v.unsafe_bitcast[Float32]()
    var pm_p = PM_v.unsafe_bitcast[Float32]()
    var pl_p = PL_v.unsafe_bitcast[Float32]()
    var pv_p = PV_v.unsafe_bitcast[Float32]()
    var mc_offsets = mc_off_raw.unsafe_bitcast[
        Pointer[UInt32, MutUnsafeAnyOrigin]
    ]()
    var dstoff_p = dstoff_raw.unsafe_bitcast[UInt32]()
    var sf32 = Float32(scale)

    # ---- Metadata DMA (q_offsets, cache_lengths, kv_lookup_table). ----
    if is_dma:
        _dec_meta_dma(
            thread_id,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            qoffs_raw,
            clens_raw,
            lut_raw,
            batch_size,
            max_pages_per_seq,
        )
    sync_threads[Int(THREAD_MASK)](thread_id)

    # ---- Multicast group topology (RUNTIME-derived from the head->kv_head
    # map; not a hardcoded {0,4}/{0,8}). Each active core owns head == core_id;
    # its kv_head is core_id // group_size (0 for every active core here), so
    # all active cores form ONE sharing group. leader = lowest core in the
    # group -> never core 15 as a multicast source, never core 0 as a receiver.
    # group_mask (all group cores) drives the periodic cross-core barrier;
    # peer_mask (group minus leader) is the multicast destination set. ----
    var my_kv_hg = h_start // group_size
    var group_lo = my_kv_hg * group_size
    var group_hi = (my_kv_hg + 1) * group_size
    if group_hi > n_heads:
        group_hi = n_heads
    var leader_core = group_lo
    var is_leader = core_id == leader_core
    var group_mask: UInt32 = 0
    var peer_mask: UInt32 = 0
    for c in range(group_lo, group_hi):
        group_mask |= UInt32(1) << UInt32(c)
        if c != leader_core:
            peer_mask |= UInt32(1) << UInt32(c)

    # Build the leader's multicast dst-offset table once: every peer receives at
    # the SAME VTCM offset as the source slot (identical per-core VTCM layout),
    # so all peer entries point at one shared offset scalar we rewrite per tile.
    if is_dma and is_leader:
        for c in range(num_cores):
            if (c != leader_core) and (
                ((peer_mask >> UInt32(c)) & UInt32(1)) == UInt32(1)
            ):
                mc_offsets.unsafe_offset(c)[] = dstoff_p
            else:
                mc_offsets.unsafe_offset(c)[] = Pointer[
                    UInt32, MutUnsafeAnyOrigin
                ].unsafe_dangling()

    # Paged-block stride bookkeeping (rank-6
    # [num_blocks, 2, num_layers, page_size, Hkv, D]).
    comptime layer_stride_elems = page_size * Hkv * D
    var dim1_stride_elems = num_layers * layer_stride_elems
    var block_stride_elems = 2 * dim1_stride_elems

    for b in range(batch_size):
        var q_seq_start = Int(q_offs.unsafe_offset(b)[])
        var q_len_b = Int(q_offs.unsafe_offset(b + 1)[]) - q_seq_start
        if q_len_b != 1:
            continue
        var cache_len_b = Int(c_lens.unsafe_offset(b)[])
        var kv_len_b = cache_len_b
        comptime if not _is_cache_length_accurate:
            kv_len_b += q_len_b
        var num_kv_tiles_b = ceildiv(kv_len_b, BN)
        var num_windows = ceildiv(num_kv_tiles_b, RING)

        var hg = h_start
        while hg < h_end:
            var kv_h_g = hg // group_size
            var group_first = hg
            while hg < h_end and (hg // group_size) == kv_h_g:
                hg += 1
            var group_count = hg - group_first

            var k_layer_base = kv_blocks.unsafe_offset(
                Int(layer_idx) * layer_stride_elems
            ).unsafe_offset(kv_h_g * D)
            var v_layer_base = (
                kv_blocks.unsafe_offset(dim1_stride_elems)
                .unsafe_offset(Int(layer_idx) * layer_stride_elems)
                .unsafe_offset(kv_h_g * D)
            )
            var paged_meta = PagedTileMeta(
                lut_vtcm,
                max_pages_per_seq,
                page_size,
                block_stride_elems,
                kv_row_stride_elems,
                b,
            )

            var K_handles = Array[UInt32, RING](fill=UInt32(0))
            var V_handles = Array[UInt32, RING](fill=UInt32(0))

            # ---- Prologue: every core DMAs its own head's Q; the leader
            # submits the first window's K/V (the shared dedup source). ----
            if is_dma:
                for gi in range(group_count):
                    var h = group_first + gi
                    var hq2 = DMAOps.submit_linear(
                        thread_id,
                        (
                            q.unsafe_offset(
                                q_seq_start * q_row_stride_elems
                            ).unsafe_offset(h * D)
                        ).unsafe_bitcast[UInt8](),
                        UInt32(D * DT),
                        Q_v_base.unsafe_offset(gi * D * DT),
                        True,
                        0,
                    )
                    _ = qshim_udma_wait(hq2)
                if is_leader:
                    var w0_tiles = num_kv_tiles_b
                    if w0_tiles > RING:
                        w0_tiles = RING
                    for wi in range(w0_tiles):
                        _dec_mc_submit_kv[
                            D=D,
                            DT=DT,
                            kv_row_stride_elems=kv_row_stride_elems,
                            BN=BN,
                        ](
                            thread_id,
                            k_layer_base.unsafe_bitcast[UInt8](),
                            v_layer_base.unsafe_bitcast[UInt8](),
                            KV_rm_addr[wi],
                            wi,
                            K_handles,
                            V_handles,
                            paged_meta,
                            wi,
                            kv_len_b,
                        )
            sync_threads[Int(THREAD_MASK)](thread_id)

            # ---- Init per-head running state (m=-inf, l=0, PV=0). ----
            if is_hvx and tidx < NHVX:
                _dec_init_state[D=D, D_VEC=D_VEC, NHVX=NHVX](
                    group_count, tidx, pm_p, pl_p, pv_p
                )
            sync_threads[Int(THREAD_MASK)](thread_id)

            # ---- Windowed tile loop. ----
            for w in range(num_windows):
                var win_base = w * RING
                var win_tiles = num_kv_tiles_b - win_base
                if win_tiles > RING:
                    win_tiles = RING

                for wi in range(win_tiles):
                    var kvi = win_base + wi
                    var kv_tile_start = kvi * BN
                    var kv_rows = BN
                    if kv_tile_start + kv_rows > kv_len_b:
                        kv_rows = kv_len_b - kv_tile_start
                    var slot_addr = KV_rm_addr[wi]

                    # KV availability. Leader: wait its (uncontended) DDR load,
                    # then fire the async broadcast (syncpoint = slot index) so
                    # the NoC transfer overlaps its own compute below. Peer:
                    # wait on the same syncpoint -- this REPLACES the DDR wait.
                    if is_dma:
                        if is_leader:
                            if kv_rows > 0:
                                _ = qshim_udma_wait(K_handles[wi])
                                _ = qshim_udma_wait(V_handles[wi])
                            # peer_mask == 0 (a lone-leader group) would hang
                            # qshim_multicast_xfer -- skip it; there are no peers
                            # waiting either.
                            if peer_mask != UInt32(0):
                                dstoff_p[] = UInt32(slot_addr - vtcm_origin)
                                var src_p = Pointer[UInt8, MutUnsafeAnyOrigin](
                                    unsafe_from_address=slot_addr
                                )
                                _ = qshim_multicast_xfer(
                                    thread_id,
                                    src_p,
                                    mc_offsets,
                                    peer_mask,
                                    UInt32(wi),
                                    UInt32(KV_SLOT_BYTES),
                                )
                        else:
                            _ = qshim_wait_on_multicast(UInt32(wi))
                    sync_threads[Int(THREAD_MASK)](thread_id)

                    var kp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=slot_addr
                    ).unsafe_bitcast[Scalar[dtype]]()
                    var vp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=slot_addr + BN * D * DT
                    ).unsafe_bitcast[Scalar[dtype]]()

                    for gi in range(group_count):
                        var qpg = Qp_base.unsafe_offset(gi * D)
                        var m_new: Float32 = Float32(0)
                        var m_old: Float32 = Float32(0)
                        if is_hvx and tidx < NHVX:
                            _dec_mma_qk[
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                local_window=local_window,
                                packed_qk=packed_qk,
                            ](
                                kp_tile,
                                qpg,
                                sp,
                                kv_rows,
                                kv_len_b,
                                kv_tile_start,
                                tidx,
                                sf32,
                                pm_p,
                                gi,
                                m_old,
                                m_new,
                            )

                        if is_hvx and tidx < NHVX:
                            # `hexagon_hvx` to avoid HVX instructions getting moved to other threads.
                            @__llvm_metadata(`llvm.hexagon_hvx`)
                            @__allow_legacy_any_origin_fields
                            def _wrap() {mut m_new, imm}:
                                var keys_per_thread = ceildiv(kv_rows, NHVX)
                                var key_begin = tidx * keys_per_thread
                                var key_end = key_begin + keys_per_thread
                                if key_end > kv_rows:
                                    key_end = kv_rows
                                var l_new: Float32 = Float32(0)
                                var po = Array[SIMD[.float32, 64], D_VEC](
                                    fill=SIMD[.float32, 64](0)
                                )
                                # Lazy rescale: see fa_decode_hvx.mojo for the rationale.
                                # Same gate, same over-scale cancellation.
                                _ = _dec_correction[
                                    D=D,
                                    D_VEC=D_VEC,
                                    NHVX=NHVX,
                                    lazy_rescale_threshold=lazy_rescale_threshold,
                                ](pv_p, pl_p, gi, tidx, m_old, m_new, l_new, po)
                                _dec_softmax(
                                    sp, key_begin, key_end, m_new, l_new
                                )
                                _dec_mma_pv[D=D, D_VEC=D_VEC, NHVX=NHVX](
                                    vp_tile,
                                    sp,
                                    key_begin,
                                    key_end,
                                    po,
                                    pm_p,
                                    pl_p,
                                    pv_p,
                                    gi,
                                    tidx,
                                    m_new,
                                    l_new,
                                )

                            _wrap()
                    sync_threads[Int(THREAD_MASK)](thread_id)

                # ---- Window boundary: cross-core group barrier drains every
                # peer's receive (NoC done reading the leader's slots), so the
                # RING slots and the RING syncpoints are safe to reuse. Only
                # then does the leader prefetch the NEXT window into the same
                # slots (source-overwrite-safe). ----
                sync_threads_in_mask_all_nsps[THREAD_MASK](
                    thread_id, group_mask
                )
                if is_dma and is_leader:
                    var next_base = (w + 1) * RING
                    if next_base < num_kv_tiles_b:
                        var next_tiles = num_kv_tiles_b - next_base
                        if next_tiles > RING:
                            next_tiles = RING
                        for wi in range(next_tiles):
                            _dec_mc_submit_kv[
                                D=D,
                                DT=DT,
                                kv_row_stride_elems=kv_row_stride_elems,
                                BN=BN,
                            ](
                                thread_id,
                                k_layer_base.unsafe_bitcast[UInt8](),
                                v_layer_base.unsafe_bitcast[UInt8](),
                                KV_rm_addr[wi],
                                wi,
                                K_handles,
                                V_handles,
                                paged_meta,
                                next_base + wi,
                                kv_len_b,
                            )

            # ---- Final reduce + write output for each head in group. ----
            var out_row_ddr = output.unsafe_offset(
                q_seq_start * o_row_stride_elems
            )
            for gi in range(group_count):
                var h = group_first + gi
                var out_head_ddr = out_row_ddr.unsafe_offset(h * D)
                if is_hvx and tidx < NHVX:
                    _dec_epilogue[D=D, D_VEC=D_VEC, NHVX=NHVX](
                        pm_p, pl_p, pv_p, out_head_ddr, gi, tidx
                    )
            sync_threads[Int(THREAD_MASK)](thread_id)


@inline(.always)
def fa_decode_hvx_ragged_paged[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    local_window: Int = 0,
    # Defaults select the shared production decode configuration: seven active
    # HVX threads plus the HMX load thread on aic200, four plus HMX on aic100.
    num_hvx_threads: Int = 4,
    load_thread_id: Int = Int(hmx_thread_id()),
    # QK GEMV path selector. True (default) = packed 4-way reduce
    # (`_dec_mma_qk` fast path); False = reference per-key reduce. Kept as a
    # comptime flag so the reference path stays available as an A/B baseline
    # and a fallback.
    packed_qk: Bool = True,
    instrumented: Bool = False,
    lazy_rescale_threshold: Float32 = 5.5,
    # See `flash_attention_ragged_paged` for the convention. Same semantics
    # on the decode kernel because q_len==1 dispatch can hit it at first
    # iter (cache_lengths==0) or steady-state (cache_lengths already set
    # by the cache manager).
    _is_cache_length_accurate: Bool = False,
    # Multicast-KV LOAD-DEDUP (GLOBAL fp16 decode only). Default OFF ->
    # production is byte-identical to the historical per-core path. When ON it
    # only ENGAGES for the per-device TP=4 GLOBAL shape (`local_window == 0`,
    # `n_kv_heads == 1`, `n_heads <= num_cores` -- one head per active core, all
    # sharing one kv_head); every other shape ignores the flag and takes the
    # unchanged path. See `_fa_decode_mc`.
    multicast_kv: Bool = False,
    # Pairwise kv split: put TWO cores on every head and give each half of the
    # tile range, instead of one core per head with the rest of the device
    # idle. Only ENGAGES while `2 * n_heads <= num_cores` (and the pair count
    # fits the multicast syncpoints), which is the per-device TP=4 shard on a
    # 16-core part; at TP=1 (`n_heads == 32`) and on a 4-core part the gate is
    # false and the instantiation is byte-for-byte the single-core-per-head
    # kernel. Kept as a flag so a bench can hold both arms in one binary.
    # TODO(dpanickal): off because, served at TP=4, the first decode step whose
    # sliding-layer cache reaches `_DEC_PAIR_MIN_TILES` tiles never completes.
    # Turn it back on once that hang is root-caused.
    pairwise_kv_split: Bool = False,
    # LAZY ack drain for the pairwise exchange. The broadcast itself is always
    # async (a DMA submit that returns immediately); this decides where the
    # SENDER's completion wait sits. True (default) defers it to the top of the
    # sender's next tile loop, so the whole prologue DMA plus everything after
    # the previous combine covers the NoC round trip. False keeps the wait
    # immediately after the issue -- the blocking form, kept so a bench can
    # measure what the overlap is worth.
    pair_async_ack: Bool = True,
    # ACROSS-HEADS kv slice. The lever pairwise is NOT: every core takes a
    # DISTINCT slice of the tile range and computes partials for ALL heads
    # against it, then the per-head partials are reduced over the cores by a
    # binary tree. Aggregate DDR falls by the head count (at the TP=4 GLOBAL
    # shard, `Hkv == 1` means all 8 heads share one kv-head, so today's 8
    # active cores read the SAME bytes eight times over); per-core compute
    # halves as well, since `n_heads * T / num_cores == T / 2` at
    # `2 * n_heads == num_cores`. Requires `n_kv_heads == 1`: a core computing
    # every head must hold the kv of every head's kv-head, and with more than
    # one kv-head that multiplies the per-core DMA instead of dividing the
    # aggregate. Takes precedence over `pairwise_kv_split` where both apply.
    kv_slice_across_heads: Bool = True,
    # UNIT SLOTS (any `n_kv_heads`): `hvx_unit_cores` cores share one (token,
    # KV head) unit, which holds the unit's `group_size` heads against one K/V
    # stream (the K/V of a unit is read once, split by tile across those
    # cores and reduced by a tree over them); the other
    # `num_cores / hvx_unit_cores` slots work on other units at the same
    # time. A draft token is a unit of its own (own list, own position).
    # 0 = off: the slice and chunked distributions above. Power of two.
    hvx_unit_cores: Int = 0,
    # Bound the walked tile range by the sliding window instead of starting at
    # tile 0. Only has an effect where `local_window > 0`; GLOBAL folds to the
    # historical range at compile time. Kept as a flag so a bench can hold
    # both arms in one binary.
    sliding_window_tile_bound: Bool = True,
    # PV-accumulator seeding, mirroring the quantised twin's parameter of the
    # same name (see it for the four arms). 3 seeds the accumulator inside
    # `_dec_mma_pv` so its live range starts after `_dec_softmax` and it stays
    # in HVX registers instead of becoming an addressable `D_VEC`-vector VTCM
    # stack object that PV read-modify-writes per key.
    #
    # These arms were measured on THIS kernel once before as losses and
    # dropped. That measurement predates the across-heads kv slice, which cut
    # the per-core DDR read by the core count and left this kernel
    # compute-bound, so the spill it had been hiding under the transfer is now
    # on the critical path. Re-measured in that regime, paired in ONE binary
    # against an identical-binary null, arm 3 is faster on almost every GLOBAL
    # and SLIDING cell, and the gain grows with KV depth on GLOBAL.
    #
    # That the win is the REGIME and not the arithmetic is measured, not
    # argued: with `kv_slice_across_heads` False the same arm gains little,
    # and loses at the deepest cell, because there the tile is still
    # DDR-bound.
    #
    # Bit-identical, not merely close: 84 of 84 numeric-gate rows read
    # `max_abs_err` exactly 0.0 against the variant-0 output with a nonzero
    # `ref_max` printed alongside, so an all-zero output cannot pass vacuously.
    po_seed_variant: Int = 3,
    # Rank-6 cache dim-1 extent. 2 = a K slot and a V slot per token (MHA /
    # GQA). 1 = one latent row per token that is BOTH K and V (MLA absorbed
    # decode, `[num_blocks, 1, num_layers, page_size, 1, 576]`): the row is
    # DMA'd once and read as both operands, so the V descriptor and the V ring
    # disappear. 2 is byte-identical to the unparameterised kernel.
    kv_pair_dim: Int = 2,
    # Leading columns of each head's PV row that are written out; the rest are
    # computed and dropped. `head_dim` for MHA / GQA. MLA absorbed decode keeps
    # the 512 latent columns and drops the 64 rope columns, so the output is
    # `[total_q, H, out_dim]` and the up-projection runs on it downstream.
    out_dim: Int = head_dim,
    # Adds each head's `sinks` logit to its softmax denominator.
    has_sink: Bool = False,
    # Sparse attention: entries in each query row's list of selected 128-key
    # blocks (`selected_blocks`). The walk covers only those blocks, streamed
    # through the same ring and masked at their true positions. 0 = dense,
    # compiled byte-for-byte as before.
    selected_block_count: Int = 0,
    crouton_io: Bool = False,
    # Deferred-KV mode: the cache arrives unmapped as a `DeferredBuffer` (fp16
    # only) and the load thread maps, on demand, the runs of consecutive
    # blocks its K/V DMAs read, through a `KVPageMap` of `kv_map_slots` slots
    # whose runs stay within `kv_map_max_run_bytes`. `kv_blocks` is then
    # dangling and the K/V bases' in-block offsets ride in the paged meta as
    # Ints. False compiles none of the deferred path.
    deferred_kv: Bool = False,
    # DMA-KV mode (see `KVCacheArg`): the load thread DMAs each K/V tile from
    # its block's 64-bit address through a `DMAKVMap`. Exclusive with
    # `deferred_kv`; the same cache-layout limits apply.
    dma_kv: Bool = False,
    kv_map_slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    kv_map_max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv, dma_kv],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    # Per-head sink logits `[n_heads]`, read only when `has_sink`.
    sinks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # `[n_kv_heads, batch_size, selected_block_count]` logical block ids per KV
    # head and request, as the indexer emits them: any order, -1 padded. Read
    # only when `selected_block_count > 0`.
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # Query rows in the launch (`q_offsets[batch_size]`); 0 = `batch_size`. The
    # lists are `[n_kv_heads, total_rows, selected_block_count]`, fetched
    # before the offsets arrive, so the count is needed up front. A launch may
    # omit `selected_blocks` and this only for a dense instantiation: device
    # kernels get no parameter defaults.
    total_rows: Int = 0,
):
    """Paged-KV FA decode (q_len=1 per batch, GQA-aware, on HVX)."""

    # Deferred and DMA-KV mode share one property: no NSP pointer reaches the
    # pool, so each K/V tile's source comes from the page map.
    comptime no_pool_ptr = deferred_kv or dma_kv
    comptime assert not (
        deferred_kv and dma_kv
    ), "fa_decode_hvx_ragged_paged: deferred_kv and dma_kv are exclusive"

    # The pool as a plain pointer: real in pointer mode, dangling and never
    # read in deferred and DMA-KV mode, for the paths (multicast, the sparse
    # walks) those modes exclude and that need a pointer.
    var kv_pool: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
    comptime if no_pool_ptr:
        kv_pool = Pointer[Scalar[dtype], MutUnsafeAnyOrigin].unsafe_dangling()
    else:
        kv_pool = kv_blocks
    comptime assert not (selected_block_count > 0 and multicast_kv), (
        "fa_decode_hvx_ragged_paged: sparse attention is not wired into the"
        " multicast-KV path"
    )
    comptime if no_pool_ptr:
        comptime assert (
            dtype == DType.float16
        ), "fa_decode_hvx_ragged_paged: deferred and DMA KV need an fp16 cache"
        comptime assert (
            not multicast_kv
            and not pairwise_kv_split
            and hvx_unit_cores == 0
            and selected_block_count == 0
            and kv_pair_dim == 2
            and not instrumented
        ), (
            "fa_decode_hvx_ragged_paged: deferred and DMA KV support the plain"
            " two-slot fp16 cache only (no multicast, pairwise split, unit"
            " cores, selected blocks, shared latent rows or instrumentation)"
        )
        comptime assert not has_sink, (
            "fa_decode_hvx_ragged_paged: attention sinks are not wired"
            " into the deferred entry"
        )
    comptime D = head_dim
    comptime D_VEC = D // 64
    comptime assert (
        D_VEC * 64 == D
    ), "fa_decode_hvx_ragged_paged: head_dim must be a multiple of 64"
    comptime assert (
        kv_pair_dim == 1 or kv_pair_dim == 2
    ), "fa_decode_hvx_ragged_paged: kv_pair_dim must be 1 (shared row) or 2"
    comptime KV_SHARED = kv_pair_dim == 1
    comptime assert not (has_sink and multicast_kv), (
        "fa_decode_hvx_ragged_paged: attention sinks are not wired into the"
        " multicast-KV path"
    )
    comptime OUT_VEC = out_dim // 64
    comptime assert OUT_VEC * 64 == out_dim and out_dim <= D, (
        "fa_decode_hvx_ragged_paged: out_dim must be a multiple of 64 and at"
        " most head_dim"
    )
    comptime DT = size_of[Scalar[dtype]]()
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime group_size = H // Hkv
    comptime NHVX = num_hvx_threads
    comptime THREAD_MASK = UInt32(((1 << NHVX) - 1) | (1 << load_thread_id))
    comptime BN = BN_DEC_PAGED
    comptime P_STAGES = P_STAGES_DEC_PAGED

    # The prologue primes P_STAGES - 1 tiles and the tile loop prefetches
    # P_STAGES - 1 tiles ahead of the tile it waits, so at most P_STAGES - 1
    # tiles' K/V DMAs are ever in flight. The page map needs more slots than
    # that, or an evicted run could still have a DMA reading it.
    comptime if deferred_kv:
        comptime assert kv_map_slots > P_STAGES - 1, (
            "fa_decode_hvx_ragged_paged: the deferred-KV page map needs more"
            " slots than the K/V ring keeps DMAs in flight"
        )
        check_page_map_in_flight[kv_map_slots, kv_map_max_run_bytes]()

    comptime assert (
        BN <= page_size
    ), "BN_DEC_PAGED must be <= page_size so each tile fits in one page"
    comptime assert (
        page_size % BN == 0
    ), "page_size must be a multiple of BN so tiles never straddle pages"
    comptime assert NHVX > 0, "decode requires at least one HVX thread"
    comptime assert (
        NHVX <= FA_DECODE_NUM_HVX_NATIVE
    ), "decode HVX team exceeds the target's native HVX thread count"
    comptime assert (
        load_thread_id >= NHVX
    ), "decode load thread must be outside the HVX compute team"
    # Alignment contract for every `alignment=HVX_VECTOR_SIZE` vector access in
    # the decode helpers. They index `key * D + vi * 64` (K/V/Q, `dtype`),
    # `(gi * NHVX + tidx) * D + vi * 64` (fp32 running state) or a `W_EXP`-snapped
    # window of the fp32 score buffer, always off a 2048 B base. `vi * 64`
    # and `W_EXP * size_of[Float32]()` are whole HVX vectors by construction, so
    # each promise reduces to the element stride `D * size_of[<elem>]()` being a
    # multiple of one -- comptime, and with NO dependence on NHVX or on any
    # runtime key index. `DT` is the smallest element size on those paths (the
    # fp32 state is 2x wider), so this single condition covers all of them. A
    # future head_dim / dtype that breaks it must fail the build here rather
    # than silently mis-address on hardware we cannot test.
    comptime assert (D * DT) % HVX_VECTOR_SIZE == 0, (
        "decode alignment contract: head_dim * size_of[dtype]() must be a"
        " multiple of HVX_VECTOR_SIZE"
    )
    comptime MAX_HEADS_PER_GROUP = group_size

    # HSD-ragged Q/O row strides; paged-block kv row stride is per-Hkv*D.
    comptime q_row_stride_elems = H * D
    comptime o_row_stride_elems = H * out_dim
    comptime kv_row_stride_elems = Hkv * D

    comptime Q_OFFSETS_BYTES = (max_batch + 1) * 4
    comptime CACHE_LEN_BYTES = max_batch * 4
    comptime LUT_BYTES = max_batch * max_lut_pages_per_seq * 4

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    # The load role is selected at compile time. Generic callers default to the
    # historical HMX thread; MXFP6 production uses that same HMX thread (T8 on
    # aic200) as the load role. `is_hvx` is the selected low-thread compute team;
    # the HVX GEMV
    # is further clamped to `tidx < NHVX` below.
    var is_dma = thread_id == UInt32(load_thread_id)
    var is_hvx = thread_id < UInt32(NHVX)
    var tidx = Int(thread_id)

    # Any thread with no role here leaves before the first barrier. A
    # composition launching `NPU_ALL_THREADS` includes non-role threads. A
    # non-member reaching a pop_count(THREAD_MASK)-release barrier desynchronizes
    # the epochs for everyone. It returns instead and rejoins at the caller's next
    # `global_barrier`, which is the same rendezvous the gemv and rope stages use.
    if not is_hvx and not is_dma:
        return
    if is_dma:
        _dec_native_trace[
            20, msg="[TRACE] DECODE NATIVE LOAD THREAD ENTERED KERNEL\n"
        ]()

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 0
            )[] = read_cycle_counter()

    # A sparse launch that cannot run aborts: an unwritten output would pass
    # for a result. A device-kernel launch does not deliver parameter defaults,
    # so `selected_blocks` and `total_rows` may be omitted from a launch only
    # when `selected_block_count == 0`; they are read under that comptime gate
    # alone.
    comptime if selected_block_count > 0:
        if (
            batch_size > max_batch
            or batch_size <= 0
            or max_pages_per_seq > max_lut_pages_per_seq
        ):
            _launch_fatal[
                "sparse decode: batch size or page table beyond the kernel"
                " limits\n"
            ]()
            return
        if total_rows > SPARSE_MAX_QUERY_ROWS:
            _launch_fatal[
                "sparse decode: query rows beyond SPARSE_MAX_QUERY_ROWS\n"
            ]()
            return
    if batch_size <= 0:
        return
    # A launch past these caps aborts: an unwritten output would pass for a
    # result.
    if not fa_paged_table_fits(
        batch_size, max_pages_per_seq, max_batch, max_lut_pages_per_seq
    ):
        _launch_fatal[
            "fa decode: batch size or page table beyond the kernel limits\n"
        ]()
        return

    # ---- Multicast-KV LOAD-DEDUP gate (GLOBAL fp16 decode only). ----
    # Comptime-gated: engages only for the per-device TP=4 GLOBAL shape where
    # `n_kv_heads == 1` and each active core owns exactly one head, so all
    # active cores {0 .. n_heads-1} share one kv_head and DMA byte-identical
    # K/V. `local_window == 0` excludes SLIDING. Every other instantiation
    # skips this entirely and runs the unchanged per-core path below, so the
    # OFF path (and all of production) is byte-for-byte the historical kernel.
    # It owns the whole body when on, so it takes precedence over pairing.
    comptime engage_mc = (
        multicast_kv
        and (local_window == 0)
        and (n_kv_heads == 1)
        and (n_heads <= num_cores)
    )

    # ---- Head distribution. ----
    # PAIRWISE kv split: two cores per head. The chunked distribution
    # below hands `n_heads // num_cores` heads to each core and returns the
    # leftover cores at the `h_start >= n_heads` gate -- at the per-device TP=4
    # shard (`n_heads == 8` on a 16-core part) that is one head on each of
    # cores 0..7 and EIGHT idle cores. Pairing keeps core `h` on head `h` and
    # adds core `h + n_heads` to it, splitting the tile range between them, so
    # every core has work and each walks half the tiles.
    # ACROSS-HEADS gate. A binary tree over `num_cores` cores needs
    # `log2(num_cores)` rounds and `num_cores - 1` edges, one syncpoint each,
    # so the core count must be a power of two no larger than
    # `_DEC_MC_SYNCPOINTS + 1`. `n_kv_heads == 1` is the condition that makes
    # the redundancy real (every head reads the same kv-head); with more
    # kv-heads a core owning all heads would need several tile streams.
    comptime _DEC_TREE_ROUNDS = (
        4 if num_cores
        == 16 else 3 if num_cores
        == 8 else 2 if num_cores
        == 4 else 1 if num_cores
        == 2 else 0
    )
    comptime engage_unit = (
        hvx_unit_cores > 0
        and not engage_mc
        and hvx_unit_cores.is_power_of_two()
        and hvx_unit_cores <= num_cores
        and (num_cores - 1 <= _DEC_MC_SYNCPOINTS)
    )
    # Cores that share one slice-tree and its tree depth: every core in the
    # across-heads slice, `hvx_unit_cores` of them in a unit slot.
    comptime SLICE_CORES = hvx_unit_cores if engage_unit else num_cores
    comptime UNIT_SLOTS = num_cores // SLICE_CORES
    comptime SLICE_ROUNDS = (
        Int(log2_floor(hvx_unit_cores)) if engage_unit else _DEC_TREE_ROUNDS
    )
    comptime engage_slice = engage_unit or (
        kv_slice_across_heads
        and not engage_mc
        and (n_kv_heads == 1)
        and (n_heads <= num_cores)
        and (_DEC_TREE_ROUNDS > 0)
        and ((1 << _DEC_TREE_ROUNDS) == num_cores)
        and (num_cores - 1 <= _DEC_MC_SYNCPOINTS)
    )
    comptime assert hvx_unit_cores == 0 or engage_unit, (
        "hvx_unit_cores must be a power of two no larger than num_cores and"
        " the across-heads tree must fit the syncpoints"
    )
    comptime engage_pair = (
        pairwise_kv_split
        and not engage_mc
        and not engage_slice
        and (2 * n_heads <= num_cores)
        and (2 * n_heads <= _DEC_MC_SYNCPOINTS)
    )
    comptime SLICE_MIN_TILES = num_cores * _DEC_SLICE_MIN_TILES_MULT
    var h_start: Int
    var h_end: Int
    var pair_role = 0
    comptime if engage_slice:
        # Every core stays: the head range and the tile slice are decided per
        # BATCH below, because whether the slice is worth taking depends on
        # that batch's kv length. `h_start` / `h_end` are placeholders.
        h_start = 0
        h_end = n_heads
    elif engage_pair:
        if core_id >= 2 * n_heads:
            return
        pair_role = _dec_pair_role[num_pairs=n_heads](core_id)
        h_start = _dec_pair_id[num_pairs=n_heads](core_id)
        h_end = h_start + 1
    else:
        # Chunked head distribution (matches committed fa_decode_hvx).
        var heads_per_core, heads_remainder = divmod(n_heads, num_cores)
        h_start = core_id * heads_per_core + (
            core_id if core_id < heads_remainder else heads_remainder
        )
        h_end = h_start + heads_per_core
        if core_id < heads_remainder:
            h_end += 1
        if h_start >= n_heads:
            return

    comptime if engage_mc:
        _fa_decode_mc[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            max_batch=max_batch,
            max_lut_pages_per_seq=max_lut_pages_per_seq,
            num_hvx_threads=NHVX,
            load_thread_id=load_thread_id,
            packed_qk=packed_qk,
            lazy_rescale_threshold=lazy_rescale_threshold,
            _is_cache_length_accurate=_is_cache_length_accurate,
        ](
            q,
            kv_pool,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            scale,
            core_id,
            thread_id,
            is_dma,
            h_start,
            h_end,
        )
        return

    # ---- VTCM allocation. ----
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # Multicast dst offsets are measured from the device's VTCM base.
    var vtcm_origin = Int(vtcm.base)
    var qoffs_raw = vtcm.alloc[alignment=8](Q_OFFSETS_BYTES)
    var clens_raw = vtcm.alloc[alignment=8](CACHE_LEN_BYTES)
    var lut_raw = vtcm.alloc[alignment=8](LUT_BYTES)
    var sparse_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime SPARSE_STRIDE = _sparse_meta_stride[selected_block_count]()
    comptime if selected_block_count > 0:
        sparse_raw = vtcm.alloc[alignment=8](
            SPARSE_MAX_QUERY_ROWS * n_kv_heads * SPARSE_STRIDE * 4
        )
    var Q_v_base = vtcm.alloc(MAX_HEADS_PER_GROUP * D * DT)
    var K_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    var V_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    for _s in range(P_STAGES):
        K_rm_addr[_s] = Int(vtcm.alloc(BN * D * DT))
    comptime if KV_SHARED:
        V_rm_addr = K_rm_addr.copy()
    else:
        for _s in range(P_STAGES):
            V_rm_addr[_s] = Int(vtcm.alloc(BN * D * DT))
    var S_v = vtcm.alloc(BN * 4)
    var PM_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PL_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PV_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * D * 4)
    # Pairwise-split exchange region. Two `[O: D fp32][m][l]` slots, each
    # padded to HMX_ALIGNMENT so both are 2048 B-aligned like every other DMA
    # buffer here and so a slot broadcast never touches the other slot. Slot
    # `role` is where core `role` of the pair writes its own merged partial:
    # the layouts are identical on both cores, so role 0's slot-0 source
    # address IS role 1's slot-0 destination -- the same same-offset-receive
    # trick `_fa_decode_mc` uses. Plus the per-NSP multicast dst-offset table,
    # the one offset scalar it points at, and an ack payload.
    comptime XCH_SLOT_BYTES = (
        (D * 4 + 8 + HMX_ALIGNMENT - 1) // HMX_ALIGNMENT
    ) * HMX_ALIGNMENT
    comptime XCH_SLOT_F32 = XCH_SLOT_BYTES // 4
    comptime PTR_BYTES = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()
    var xch_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var mc_off_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var dstoff_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var ack_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    # `[OWN: n_slots][PEER: n_slots]`, identical on every core, so one
    # broadcast of the whole OWN block lands in the peer's PEER block and the
    # two partials for a given head sit a COMPTIME `n_slots * XCH_SLOT_F32`
    # apart -- which is exactly the `PART_STRIDE` / `MS_STRIDE` view
    # `_dec_epilogue` already takes. Pairwise needs one slot per role;
    # across-heads needs one per head.
    comptime XCH_SLOTS = (
        group_size if engage_unit else n_heads
    ) if engage_slice else 1
    comptime XCH_HALF_BYTES = XCH_SLOTS * XCH_SLOT_BYTES
    comptime XCH_HALF_F32 = XCH_SLOTS * XCH_SLOT_F32
    comptime if engage_pair or engage_slice:
        xch_raw = vtcm.alloc(2 * XCH_HALF_BYTES)
        ack_raw = vtcm.alloc(HVX_VECTOR_SIZE)
        mc_off_raw = vtcm.alloc[alignment=8](num_cores * PTR_BYTES)
        dstoff_raw = vtcm.alloc[alignment=8](4)

    var q_offs = qoffs_raw.unsafe_bitcast[UInt32]()
    var c_lens = clens_raw.unsafe_bitcast[UInt32]()
    var lut_vtcm = lut_raw.unsafe_bitcast[UInt32]()
    var Qp_base = Q_v_base.unsafe_bitcast[Scalar[dtype]]()
    # P5 contract gate: every `alignment=HVX_VECTOR_SIZE` load/store below
    # promises the compiler a 128 B-aligned address, and an unaligned HVX `vmem`
    # does not fault -- it silently reads the wrong data. The bases come from
    # an `HMX_ALIGNMENT` (2048) allocation and every offset is a multiple of
    # `D * size_of[dtype]()` or `W_EXP * 4`, both multiples of 128, so this
    # holds by construction. Checked once per launch, not in the loops.
    debug_assert(
        Int(Q_v_base) % HVX_VECTOR_SIZE == 0
        and Int(S_v) % HVX_VECTOR_SIZE == 0
        and Int(PV_v) % HVX_VECTOR_SIZE == 0,
        "decode VTCM bases must be HVX_VECTOR_SIZE-aligned",
    )
    for _s in range(P_STAGES):
        debug_assert(
            K_rm_addr[_s] % HVX_VECTOR_SIZE == 0
            and V_rm_addr[_s] % HVX_VECTOR_SIZE == 0,
            "decode K/V ring slots must be HVX_VECTOR_SIZE-aligned",
        )
    var sp = S_v.unsafe_bitcast[Float32]()
    var pm_p = PM_v.unsafe_bitcast[Float32]()
    var pl_p = PL_v.unsafe_bitcast[Float32]()
    var pv_p = PV_v.unsafe_bitcast[Float32]()
    var sf32 = Float32(scale)

    # ---- Pairwise-split topology and exchange wiring. ----
    # Two syncpoints per pair, both driven from the load thread so no HVX
    # thread ever blocks on a cross-core event (that is the shape behind the
    # recorded HVX-unit reservation deadlock): `pair_id` carries role 0's
    # partial to role 1, and `n_heads + pair_id` carries role 1's ack back.
    # The ack is what makes reuse safe -- role 0 cannot re-issue on its
    # syncpoint until role 1's wait on the previous exchange has completed,
    # and role 1 cannot re-ack until role 0 has consumed the previous ack --
    # and it doubles as role 0's sender-side completion: the wait it answers
    # only returns once the NoC has finished reading role 0's slot.
    var xch_f32 = xch_raw.unsafe_bitcast[Float32]()
    var mc_offsets = mc_off_raw.unsafe_bitcast[
        Pointer[UInt32, MutUnsafeAnyOrigin]
    ]()
    var dstoff_p = dstoff_raw.unsafe_bitcast[UInt32]()
    var pair_peer_mask: UInt32 = 0
    var pair_sp_data: UInt32 = 0
    var pair_sp_ack: UInt32 = 0
    # Role 0 only, load thread only: an ack this core has NOT yet waited for.
    # It has to be drained before role 0's HVX threads overwrite the slot the
    # NoC is reading, and before the syncpoint is reused -- see the drain in
    # the tile loop.
    var ack_pending = False
    comptime if engage_slice:
        comptime assert (D * 4) % HVX_VECTOR_SIZE == 0, (
            "across-heads exchange: head_dim * size_of[Float32]() must be a"
            " multiple of HVX_VECTOR_SIZE"
        )
        # One offset scalar for the whole launch: every tree edge broadcasts
        # the sender's OWN block into the receiver's PEER block, and the two
        # blocks sit at the same offsets on every core.
        if is_dma:
            dstoff_p[] = UInt32(Int(xch_raw) + XCH_HALF_BYTES - vtcm_origin)
        debug_assert(
            Int(xch_f32) % HVX_VECTOR_SIZE == 0,
            "across-heads exchange base must be HVX_VECTOR_SIZE-aligned",
        )
    elif engage_pair:
        comptime assert (D * 4) % HVX_VECTOR_SIZE == 0, (
            "pairwise exchange: head_dim * size_of[Float32]() must be a"
            " multiple of HVX_VECTOR_SIZE"
        )
        comptime assert (
            XCH_SLOT_BYTES % HVX_VECTOR_SIZE == 0
        ), "pairwise exchange slot stride must be HVX_VECTOR_SIZE-aligned"
        var partner = _dec_pair_partner[num_pairs=n_heads](core_id)
        pair_peer_mask = UInt32(1) << UInt32(partner)
        pair_sp_data = UInt32(h_start)
        pair_sp_ack = UInt32(n_heads + h_start)
        debug_assert(
            Int(xch_f32) % HVX_VECTOR_SIZE == 0,
            "pairwise exchange base must be HVX_VECTOR_SIZE-aligned",
        )
        # Only the partner entry is ever read (it is the whole dst mask), and
        # the offset it points at is fixed for the launch: role 0 always sends
        # its slot, role 1 always sends the ack.
        if is_dma:
            for c in range(num_cores):
                mc_offsets.unsafe_offset(c)[] = Pointer[
                    UInt32, MutUnsafeAnyOrigin
                ].unsafe_dangling()
            mc_offsets.unsafe_offset(partner)[] = dstoff_p
            dstoff_p[] = UInt32(
                Int(xch_raw) - vtcm_origin
            ) if pair_role == 0 else UInt32(Int(ack_raw) - vtcm_origin)

    # ---- Metadata DMA (q_offsets, cache_lengths, kv_lookup_table). ----
    if is_dma:
        _dec_meta_dma[sparse=selected_block_count > 0](
            thread_id,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            qoffs_raw,
            clens_raw,
            lut_raw,
            batch_size,
            max_pages_per_seq,
        )
    # Sparse: an HVX thread, idle until the barrier, fetches every row list
    # while the load thread runs the transfers above, so the lists add no wait.
    # The lists are walked in the order the indexer gives them: no sort.
    comptime if selected_block_count > 0:
        if is_hvx and tidx == 0:
            _ = qshim_udma_wait(
                _sparse_submit_row_lists[selected_block_count](
                    thread_id,
                    selected_blocks,
                    sparse_raw.unsafe_bitcast[UInt32](),
                    0,
                    n_kv_heads * (total_rows if total_rows > 0 else batch_size),
                )
            )
    sync_threads[Int(THREAD_MASK)](thread_id)
    if is_dma:
        _dec_native_trace[
            1, msg="[TRACE] DECODE NATIVE METADATA BARRIER PASSED\n"
        ]()
    # The lists were fetched for `total_rows` rows before the offsets arrived.
    comptime if selected_block_count > 0:
        if Int(q_offs.unsafe_offset(batch_size)[]) != (
            total_rows if total_rows > 0 else batch_size
        ):
            _launch_fatal[
                "sparse decode: total_rows differs from q_offsets[batch_size]\n"
            ]()
            return

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 1
            )[] = read_cycle_counter()

    # Paged-block stride bookkeeping (rank-6
    # [num_blocks, kv_pair_dim, num_layers, page_size, Hkv, D]).
    comptime layer_stride_elems = page_size * Hkv * D
    var dim1_stride_elems = num_layers * layer_stride_elems
    var block_stride_elems = kv_pair_dim * dim1_stride_elems

    # The load thread's page map (deferred-KV or DMA-KV mode).
    # Every thread builds one -- the init maps nothing -- but only the load
    # thread's is ever read, because it is the only thread that forms KV DDR
    # addresses; `release` below likewise runs on the load thread only, after
    # its last K/V DMA has completed. Pointer mode holds a zero-size
    # `NoPageMap`, so none of this exists there.
    comptime MapT = DMAKVMap[dtype] if dma_kv else (
        KVPageMap[
            dtype, kv_map_slots, kv_map_max_run_bytes
        ] if deferred_kv else NoPageMap
    )
    var kv_page_map: MapT
    comptime if dma_kv:
        kv_page_map = DMAKVMap[dtype](kv_blocks, block_stride_elems)
    elif deferred_kv:
        kv_page_map = KVPageMap[dtype, kv_map_slots, kv_map_max_run_bytes](
            kv_blocks, block_stride_elems
        )
    else:
        kv_page_map = NoPageMap()
    var kv_page_map_ptr: Pointer[MapT, MutUnsafeAnyOrigin]
    comptime if no_pool_ptr:
        # `MapT` refines to the map inside this branch; rebind names the
        # pointer in the declared type.
        kv_page_map_ptr = rebind[Pointer[MapT, MutUnsafeAnyOrigin]](
            Pointer(to=kv_page_map).as_unsafe_any_origin()
        )
    else:
        kv_page_map_ptr = Pointer[MapT, MutUnsafeAnyOrigin].unsafe_dangling()

    # ---- Outer batch loop. Within each batch, walk this core's head
    # range grouping consecutive same-kv_h heads (same pattern as
    # fa_decode_hvx). ----
    # Unit slots: one unit per (token, KV head), `UNIT_SLOTS` at a time, every
    # core running the same number of rounds (a slot with no unit left in the
    # last round walks no tiles and skips its store). Without unit slots a
    # sparse launch walks one query row at a time, so draft tokens are rows of
    # their own there too; dense decode takes one row per request.
    # Dense decode keeps its own text: none of this is evaluated for it.
    comptime row_walk = engage_unit or selected_block_count > 0 or crouton_io
    var unit_rows = 0
    var unit_key_group = core_id
    var unit_slot = 0
    var num_items = batch_size
    comptime if row_walk:
        unit_rows = Int(q_offs.unsafe_offset(batch_size)[])
    comptime if engage_unit:
        unit_key_group = core_id & (SLICE_CORES - 1)
        unit_slot = core_id >> SLICE_ROUNDS
        num_items = ceildiv(unit_rows * Hkv, UNIT_SLOTS)
    elif selected_block_count > 0 or crouton_io:
        num_items = unit_rows
    for hvx_item in range(num_items):
        var b = hvx_item
        var unit_live = True
        var unit_t = 0
        var unit_kv = 0
        comptime if engage_unit:
            var unit = hvx_item * UNIT_SLOTS + unit_slot
            unit_live = unit < unit_rows * Hkv
            if not unit_live:
                unit = 0
            var row = unit // Hkv
            unit_kv = unit - row * Hkv
            b = 0
            while Int(q_offs.unsafe_offset(b + 1)[]) <= row:
                b += 1
            unit_t = row - Int(q_offs.unsafe_offset(b)[])
        elif selected_block_count > 0 or crouton_io:
            b = 0
            while Int(q_offs.unsafe_offset(b + 1)[]) <= hvx_item:
                b += 1
            unit_t = hvx_item - Int(q_offs.unsafe_offset(b)[])
        var q_seq_start = Int(q_offs.unsafe_offset(b)[])
        var q_len_b = Int(q_offs.unsafe_offset(b + 1)[]) - q_seq_start
        comptime if row_walk:
            q_seq_start += unit_t
        comptime if not row_walk:
            if q_len_b != 1:
                continue
        var cache_len_b = Int(c_lens.unsafe_offset(b)[])
        # See top-of-fn comment on _is_cache_length_accurate.
        var kv_len_b = cache_len_b
        comptime if row_walk:
            # Token `t` of the request sits at `cache_len + t` and sees the
            # keys up to it.
            comptime if _is_cache_length_accurate:
                kv_len_b += unit_t - (q_len_b - 1)
            else:
                kv_len_b += unit_t + 1
        else:
            comptime if not _is_cache_length_accurate:
                kv_len_b += q_len_b
        var num_kv_tiles_b = ceildiv(kv_len_b, BN)
        var sparse_b = Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling()
        comptime if selected_block_count > 0:
            sparse_b = sparse_raw.unsafe_bitcast[UInt32]().unsafe_offset(
                (
                    (unit_kv if engage_unit else h_start // group_size)
                    * unit_rows
                    + q_seq_start
                )
                * SPARSE_STRIDE
            )
            num_kv_tiles_b = _sparse_live_block_count[selected_block_count](
                sparse_b, ceildiv(kv_len_b, BN)
            )

        # Sliding window: first tile holding a key inside the window. Below it
        # `_dec_mma_qk` masks every key to `-1.0e30`, and the first live tile's
        # `m` jump then clears the lazy gate, so its correction is
        # `exp_approx(-1.0e30 - m_new)` -- which `exp_approx_fp32` clamps to
        # exponent -127 and returns as EXACTLY 0.0, zeroing whatever those
        # tiles accumulated into `l` and `PV`. So they are not merely masked,
        # they are multiplied out, and bounding the walk here is bit-exact
        # while also removing their DMA: at kv=32768 with a 1024-key window
        # that is 248 of 256 tiles streamed from DDR and discarded.
        var first_tile = 0
        comptime if (
            sliding_window_tile_bound
            and local_window > 0
            and selected_block_count == 0
        ):
            var first_live_key = kv_len_b - local_window
            if first_live_key > 0:
                # Tile `t` is entirely masked iff its last key is below the
                # window: `(t + 1) * BN <= first_live_key`.
                first_tile = first_live_key // BN
        var live_tiles = num_kv_tiles_b - first_tile

        # This core's slice of the live tile range. Split by TILE, not by key:
        # no tile is shared, so the page walk, the prefetch ring and the tail
        # path are untouched, and the ragged last tile always lands on role 1
        # -- one core still drives it, exactly as before. `live_tiles == 1`
        # gives role 0 zero tiles; its state then stays at what
        # `_dec_init_state` wrote, which is the identity partial the merge
        # already knows how to absorb.
        var tile_base = first_tile
        var tile_count = live_tiles
        # Runtime, because `kv_len_b` is: a mixed batch can be worth splitting
        # for one sequence and not the next. Both cores of a pair derive it
        # from the same `live_tiles`, so they always agree.
        var split_active = live_tiles >= _DEC_PAIR_MIN_TILES
        var slice_active = live_tiles >= SLICE_MIN_TILES
        comptime if engage_unit:
            slice_active = True
        var hb_start = h_start
        var hb_end = h_end
        comptime if engage_unit:
            hb_start = unit_kv * group_size
            hb_end = hb_start + group_size
        comptime if engage_slice:
            if slice_active:
                # Distinct, tile-aligned slice per core. `ceildiv` puts the
                # remainder on the low cores and leaves the ragged LAST tile
                # with whichever single core owns it, so the tail path is
                # still driven by exactly one core.
                var slice_tiles = ceildiv(live_tiles, SLICE_CORES)
                tile_base = first_tile + unit_key_group * slice_tiles
                tile_count = num_kv_tiles_b - tile_base
                if tile_count > slice_tiles:
                    tile_count = slice_tiles
                if tile_count < 0:
                    tile_count = 0
                comptime if engage_unit:
                    if not unit_live:
                        tile_count = 0
            else:
                # Too short to be worth a 16-way reduce: fall back to the
                # historical partition for this batch -- core `h` owns head
                # `h` and walks the live range, the rest stand down.
                if core_id < n_heads:
                    hb_start = core_id
                    hb_end = core_id + 1
                else:
                    hb_start = 0
                    hb_end = 0
        elif engage_pair:
            if split_active:
                var tiles_lo = live_tiles // 2
                if pair_role == 0:
                    tile_count = tiles_lo
                else:
                    tile_base = first_tile + tiles_lo
                    tile_count = live_tiles - tiles_lo
            elif pair_role == 1:
                # Unsplit: role 0 walks the live range on its own, exactly as
                # the unpaired kernel does, and role 1 stands down.
                tile_count = 0

        var hg = hb_start
        while hg < hb_end:
            var kv_h_g = hg // group_size
            var group_first = hg
            while hg < hb_end and (hg // group_size) == kv_h_g:
                hg += 1
            var group_count = hg - group_first
            # Sparse: this group's KV head has its own list, and so its own
            # tile count unless a cross-core split fixed the walk above.
            comptime if selected_block_count > 0:
                sparse_b = sparse_raw.unsafe_bitcast[UInt32]().unsafe_offset(
                    (kv_h_g * unit_rows + q_seq_start) * SPARSE_STRIDE
                )
                if not _sparse_ids_in_sequence[selected_block_count](
                    sparse_b,
                    ceildiv(
                        cache_len_b
                        + (0 if _is_cache_length_accurate else q_len_b),
                        BN,
                    ),
                ):
                    _launch_fatal[
                        "sparse decode: a selected block id is past the"
                        " sequence (HVX fp16)\n"
                    ]()
                    return
                comptime if not engage_slice and not engage_pair:
                    tile_count = _sparse_live_block_count[selected_block_count](
                        sparse_b, ceildiv(kv_len_b, BN)
                    )

            var k_layer_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            var v_layer_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            # The K/V bases' in-block byte offsets (layer + kv head), which
            # pointer mode bakes into the bases and deferred mode rides in
            # the paged meta instead.
            var k_base_off_bytes = 0
            var v_base_off_bytes = 0
            comptime if no_pool_ptr:
                # The load thread's page map forms each block's address, so
                # the bases stay dangling and the meta's offsets
                # carry the in-block offset (layer + kv head).
                k_layer_base = Pointer[
                    Scalar[dtype], MutUnsafeAnyOrigin
                ].unsafe_dangling()
                v_layer_base = Pointer[
                    Scalar[dtype], MutUnsafeAnyOrigin
                ].unsafe_dangling()
                k_base_off_bytes = (
                    Int(layer_idx) * layer_stride_elems + kv_h_g * D
                ) * DT
                v_base_off_bytes = (
                    (kv_pair_dim - 1) * dim1_stride_elems
                    + Int(layer_idx) * layer_stride_elems
                    + kv_h_g * D
                ) * DT
            else:
                k_layer_base = kv_pool.unsafe_offset(
                    Int(layer_idx) * layer_stride_elems
                ).unsafe_offset(kv_h_g * D)
                v_layer_base = (
                    kv_pool.unsafe_offset((kv_pair_dim - 1) * dim1_stride_elems)
                    .unsafe_offset(Int(layer_idx) * layer_stride_elems)
                    .unsafe_offset(kv_h_g * D)
                )
            var paged_meta = PagedTileMeta[MapT](
                lut_vtcm,
                max_pages_per_seq,
                page_size,
                block_stride_elems,
                kv_row_stride_elems,
                b,
                kv_page_map_ptr,
                ceildiv(kv_len_b, page_size),
                k_base_off_bytes,
                v_base_off_bytes,
            )

            # ---- DMA Q for all heads in the group + init K/V prefetch
            # ring (page-walked). ----
            var K_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            var V_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            comptime if crouton_io:
                if is_hvx and tidx < NHVX:
                    _dec_crouton_q[D=D, NHVX=NHVX](
                        q,
                        Q_v_base,
                        q_seq_start,
                        group_first,
                        group_count,
                        n_heads * D,
                        tidx,
                    )
            if is_dma:
                _dec_prologue_dma[
                    crouton_io=crouton_io,
                    PRIME=P_STAGES - 1,
                    D=D,
                    DT=DT,
                    DT_KV=DT,
                    q_row_stride_elems=q_row_stride_elems,
                    kv_row_stride_elems=kv_row_stride_elems,
                    BN=BN,
                    kv_shared=KV_SHARED,
                    selected_block_count=selected_block_count,
                    MapT=MapT,
                ](
                    thread_id,
                    q,
                    k_layer_base.unsafe_bitcast[UInt8](),
                    v_layer_base.unsafe_bitcast[UInt8](),
                    Q_v_base,
                    K_rm_addr,
                    V_rm_addr,
                    K_handles,
                    V_handles,
                    paged_meta,
                    group_count,
                    group_first,
                    q_seq_start,
                    kv_len_b,
                    tile_base,
                    tile_count,
                    sparse_b,
                )
            sync_threads[Int(THREAD_MASK)](thread_id)
            if is_dma:
                _dec_native_trace[
                    2, msg="[TRACE] DECODE NATIVE PROLOGUE BARRIER PASSED\n"
                ]()

            # ---- Init per-head running state (m=-inf, l=0, PV=0). ----
            if is_hvx and tidx < NHVX:
                _dec_init_state[D=D, D_VEC=D_VEC, NHVX=NHVX](
                    group_count, tidx, pm_p, pl_p, pv_p
                )

            sync_threads[Int(THREAD_MASK)](thread_id)
            if is_dma:
                _dec_native_trace[
                    3, msg="[TRACE] DECODE NATIVE STATE INIT BARRIER PASSED\n"
                ]()

            # ---- Tile loop. K/V loaded ONCE per (b, kv_h, tile); used
            # by all group_count heads on this core. `j` counts this core's
            # tile range so the ring slot and the prefetch distance stay
            # relative to it; the absolute tile is `tile_base + j`. ----
            for j in range(tile_count):
                var kvi = tile_base + j
                var kv_tile_start = _kv_tile_start[selected_block_count, BN](
                    kvi, sparse_b
                )
                var kv_rows = BN
                if kv_tile_start + kv_rows > kv_len_b:
                    kv_rows = kv_len_b - kv_tile_start
                    # An unselected slot has no rows at all.
                    comptime if selected_block_count > 0:
                        if kv_rows < 0:
                            kv_rows = 0
                var stage = j % P_STAGES

                comptime if instrumented:
                    if tidx == 0 and b == 0 and j < MAX_PROFILED_TILES:
                        tile_ts_buf.unsafe_offset(
                            core_id * TILE_TS_SLOTS_PER_CORE
                            + j * TILE_TS_STAMPS
                            + 0
                        )[] = read_cycle_counter()

                # Drain the previous exchange's ack HERE, on the load thread,
                # at the top of this core's tile range. This is the LATEST
                # point still ordered before the merge that overwrites the
                # broadcast slot (the tile-loop barriers below provide that
                # ordering), so it needs no barrier of its own, and by the time
                # control reaches it the ack has had the previous combine, the
                # batch bookkeeping and this iteration's prologue DMA to land
                # -- i.e. the NoC round trip is covered by real work instead of
                # stalling the sender right after the issue.
                comptime if engage_pair and pair_async_ack:
                    if is_dma and j == 0 and ack_pending:
                        _ = qshim_wait_on_multicast(pair_sp_ack)
                        ack_pending = False

                if is_dma:
                    _dec_load[
                        kv_shared=KV_SHARED,
                        selected_block_count=selected_block_count,
                    ](thread_id, K_handles, V_handles, stage, kv_rows)
                sync_threads[Int(THREAD_MASK)](thread_id)
                if is_dma:
                    _dec_native_trace[
                        4,
                        msg="[TRACE] DECODE NATIVE TILE LOAD BARRIER PASSED\n",
                    ]()

                # Submit tile `j + P_STAGES - 1`'s K/V DMA here, immediately
                # after the DMA barrier, so the per-descriptor cost overlaps
                # the HVX compute below rather than the window where the whole
                # team waits on the load thread. The destination slot is the
                # one tile `j - 1` finished with, released by its post-compute
                # barrier -- see `_dec_prefetch_next`.
                if is_dma:
                    _dec_prefetch_next[
                        DIST=P_STAGES - 1,
                        D=D,
                        DT_KV=DT,
                        kv_row_stride_elems=kv_row_stride_elems,
                        BN=BN,
                        kv_shared=KV_SHARED,
                        selected_block_count=selected_block_count,
                        MapT=MapT,
                    ](
                        thread_id,
                        k_layer_base.unsafe_bitcast[UInt8](),
                        v_layer_base.unsafe_bitcast[UInt8](),
                        K_rm_addr,
                        V_rm_addr,
                        K_handles,
                        V_handles,
                        paged_meta,
                        j,
                        kv_len_b,
                        tile_base,
                        tile_count,
                        sparse_b,
                    )

                comptime if instrumented:
                    if tidx == 0 and b == 0 and j < MAX_PROFILED_TILES:
                        tile_ts_buf.unsafe_offset(
                            core_id * TILE_TS_SLOTS_PER_CORE
                            + j * TILE_TS_STAMPS
                            + 1
                        )[] = read_cycle_counter()

                var kp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[stage]
                ).unsafe_bitcast[Scalar[dtype]]()
                var vp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[stage]
                ).unsafe_bitcast[Scalar[dtype]]()

                for gi in range(group_count):
                    var qpg = Qp_base.unsafe_offset(gi * D)

                    var m_new: Float32 = Float32(0)
                    var m_old: Float32 = Float32(0)
                    if is_hvx and tidx < NHVX:
                        _dec_mma_qk[
                            D=D,
                            D_VEC=D_VEC,
                            NHVX=NHVX,
                            local_window=local_window,
                            packed_qk=packed_qk,
                        ](
                            kp_tile,
                            qpg,
                            sp,
                            kv_rows,
                            kv_len_b,
                            kv_tile_start,
                            tidx,
                            sf32,
                            pm_p,
                            gi,
                            m_old,
                            m_new,
                        )

                    comptime if instrumented:
                        if (
                            tidx == 0
                            and b == 0
                            and gi == 0
                            and j < MAX_PROFILED_TILES
                        ):
                            tile_ts_buf.unsafe_offset(
                                core_id * TILE_TS_SLOTS_PER_CORE
                                + j * TILE_TS_STAMPS
                                + 2
                            )[] = read_cycle_counter()

                    if is_hvx and tidx < NHVX:
                        # `hexagon_hvx` to avoid HVX instructions getting moved to other threads.
                        @__llvm_metadata(`llvm.hexagon_hvx`)
                        @__allow_legacy_any_origin_fields
                        def _wrap() {mut m_new, imm}:
                            var keys_per_thread = ceildiv(kv_rows, NHVX)
                            var key_begin = tidx * keys_per_thread
                            var key_end = key_begin + keys_per_thread
                            if key_end > kv_rows:
                                key_end = kv_rows
                            var l_new: Float32 = Float32(0)
                            var po: Array[SIMD[.float32, 64], D_VEC]
                            comptime if po_seed_variant >= 2:
                                po = Array[SIMD[.float32, 64], D_VEC](
                                    uninitialized=True
                                )
                            else:
                                po = Array[SIMD[.float32, 64], D_VEC](
                                    fill=SIMD[.float32, 64](0)
                                )
                            # Lazy rescale: see fa_decode_hvx.mojo for the rationale.
                            # Same gate, same over-scale cancellation.
                            var correction = _dec_correction[
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                lazy_rescale_threshold=lazy_rescale_threshold,
                                seed_po=po_seed_variant != 3,
                                seed_unroll=po_seed_variant == 1,
                            ](pv_p, pl_p, gi, tidx, m_old, m_new, l_new, po)
                            _dec_softmax(sp, key_begin, key_end, m_new, l_new)
                            _dec_mma_pv[
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                seed_po=po_seed_variant == 3,
                            ](
                                vp_tile,
                                sp,
                                key_begin,
                                key_end,
                                po,
                                pm_p,
                                pl_p,
                                pv_p,
                                gi,
                                tidx,
                                m_new,
                                l_new,
                                correction,
                            )

                        _wrap()

                    comptime if instrumented:
                        if (
                            tidx == 0
                            and b == 0
                            and gi == 0
                            and j < MAX_PROFILED_TILES
                        ):
                            tile_ts_buf.unsafe_offset(
                                core_id * TILE_TS_SLOTS_PER_CORE
                                + j * TILE_TS_STAMPS
                                + 3
                            )[] = read_cycle_counter()

                sync_threads[Int(THREAD_MASK)](thread_id)
                if is_dma:
                    _dec_native_trace[
                        5, msg="[TRACE] DECODE NATIVE COMPUTE BARRIER PASSED\n"
                    ]()

            # ---- Final reduce + write output for each head in group. ----
            var out_row_ddr = output.unsafe_offset(
                (0 if crouton_io else q_seq_start * o_row_stride_elems)
            )
            for gi in range(group_count):
                var h = group_first + gi
                var out_head_ddr = out_row_ddr.unsafe_offset(
                    h * out_dim * (BATCH_CROUTON_ROWS if crouton_io else 1)
                )
                comptime if engage_slice:
                    if not slice_active:
                        # Fallback partition for this batch: this core owns one
                        # head and walked the whole range, so this is the
                        # unpaired epilogue.
                        if is_hvx and tidx < NHVX:
                            _dec_store_reduced[
                                crouton_io=crouton_io,
                                D=D,
                                D_VEC=OUT_VEC,
                                NHVX=NHVX,
                                NPART=NHVX,
                                PART_STRIDE=D,
                                MS_STRIDE=1,
                                has_sink=has_sink,
                            ](
                                pm_p,
                                pl_p,
                                pv_p,
                                out_head_ddr,
                                gi,
                                tidx,
                                sink=head_sink[has_sink](sinks, h),
                                crouton_row=q_seq_start,
                                crouton_cols=n_heads * out_dim,
                            )
                    elif gi == group_count - 1:
                        # ---- N-way reduce over the cores, once per batch. ----
                        # Every core holds a partial for EVERY head (it swept a
                        # distinct kv slice), so the reduce runs after the last
                        # head's state is committed and moves all heads at once.
                        # Binary tree, `_DEC_TREE_ROUNDS` rounds: at round `r`
                        # the core whose bit `r` is clear sends its whole OWN
                        # block to the core whose bit `r` is set, which merges
                        # it in. Senders always have the LOWER index, which is
                        # the broadcast direction `test_multicast_parallel_groups`
                        # exercises. Root is core `num_cores - 1`.
                        # One syncpoint per EDGE (`num_cores - 1` of them, 15 at
                        # 16 cores) so no syncpoint is ever reused and no two
                        # live transfers ever share one.
                        if is_hvx and tidx < NHVX:
                            for hh in range(group_count):
                                var own = xch_f32.unsafe_offset(
                                    hh * XCH_SLOT_F32
                                )
                                _dec_merge_to_partial[
                                    D=D, D_VEC=D_VEC, NHVX=NHVX
                                ](
                                    pm_p,
                                    pl_p,
                                    pv_p,
                                    own,
                                    own.unsafe_offset(D),
                                    own.unsafe_offset(D).unsafe_offset(1),
                                    hh,
                                    tidx,
                                )
                        sync_threads[Int(THREAD_MASK)](thread_id)

                        for r in range(SLICE_ROUNDS):
                            var bit = 1 << r
                            var lowmask = bit - 1
                            var in_tree = (unit_key_group & lowmask) == lowmask
                            var is_recv = (
                                in_tree and (unit_key_group & bit) != 0
                            )
                            var sp = UInt32(
                                SLICE_CORES
                                - (SLICE_CORES >> r)
                                + (unit_key_group >> (r + 1))
                            )
                            comptime if UNIT_SLOTS > 1:
                                sp = UInt32(
                                    UNIT_SLOTS
                                    * (SLICE_CORES - (SLICE_CORES >> r))
                                    + unit_slot * (SLICE_CORES >> (r + 1))
                                    + (unit_key_group >> (r + 1))
                                )
                            if is_dma:
                                if in_tree and not is_recv:
                                    var dest = core_id | bit
                                    mc_offsets.unsafe_offset(dest)[] = dstoff_p
                                    _ = qshim_multicast_xfer(
                                        thread_id,
                                        xch_raw,
                                        mc_offsets,
                                        UInt32(1) << UInt32(dest),
                                        sp,
                                        UInt32(XCH_HALF_BYTES),
                                    )
                                elif is_recv:
                                    _ = qshim_wait_on_multicast(sp)
                            sync_threads[Int(THREAD_MASK)](thread_id)
                            if is_recv and is_hvx and tidx < NHVX:
                                # One tree step, written DIRECTLY here rather
                                # than behind a helper: direct inline is the
                                # measurably faster form on this kernel, and
                                # nothing here forces a boundary -- the body is
                                # the same shared `_dec_partial_weights` /
                                # `_dec_accum_chunk` pair the epilogue uses.
                                # Partial 0 is this core's own `(O, m, l)`,
                                # partial 1 the peer's at `+ XCH_HALF_F32`, and
                                # the rescaled sum lands back on partial 0 --
                                # still a partial, so the next round can reduce
                                # it again. Each thread reads and writes only
                                # its own dim-chunks, so in place is race-free.
                                @__llvm_metadata(`llvm.hexagon_hvx`)
                                @__allow_legacy_any_origin_fields
                                def _wrap_tree() {imm}:
                                    for hh in range(group_count):
                                        var own = xch_f32.unsafe_offset(
                                            hh * XCH_SLOT_F32
                                        )
                                        var Mt = Float32(0)
                                        var Lt = Float32(0)
                                        var wt = Array[Float32, 2](
                                            fill=Float32(0)
                                        )
                                        _dec_partial_weights[
                                            NPART=2, MS_STRIDE=XCH_HALF_F32
                                        ](
                                            own.unsafe_offset(D),
                                            own.unsafe_offset(D).unsafe_offset(
                                                1
                                            ),
                                            0,
                                            Mt,
                                            Lt,
                                            wt,
                                        )
                                        for vi in range(tidx, D_VEC, NHVX):
                                            own.unsafe_store[
                                                width=64,
                                                alignment=HVX_VECTOR_SIZE,
                                            ](
                                                vi * 64,
                                                _dec_accum_chunk[
                                                    NPART=2,
                                                    PART_STRIDE=XCH_HALF_F32,
                                                ](own, 0, vi, wt),
                                            )

                                _wrap_tree()
                            sync_threads[Int(THREAD_MASK)](thread_id)
                            if is_recv and is_hvx and tidx == 0:
                                # `m` / `l` are still the SOURCES every thread
                                # read to build its weights, so they can only
                                # be committed once all of them are past the
                                # barrier above. Scalar only, no vector work.
                                for hh in range(group_count):
                                    var own = xch_f32.unsafe_offset(
                                        hh * XCH_SLOT_F32
                                    )
                                    var Mc = Float32(0)
                                    var Lc = Float32(0)
                                    var wc = Array[Float32, 2](fill=Float32(0))
                                    _dec_partial_weights[
                                        NPART=2, MS_STRIDE=XCH_HALF_F32
                                    ](
                                        own.unsafe_offset(D),
                                        own.unsafe_offset(D).unsafe_offset(1),
                                        0,
                                        Mc,
                                        Lc,
                                        wc,
                                    )
                                    own.unsafe_offset(D)[] = Mc
                                    own.unsafe_offset(D + 1)[] = Lc
                            # Cross-core boundary between rounds. Every core
                            # takes part, including the ones that already left
                            # the tree, so the PEER block is provably free
                            # before the next round writes it -- which is what
                            # lets one PEER block serve every round. Driven
                            # from the load thread, so no HVX thread ever
                            # blocks on a cross-core event.
                            sync_threads[Int(THREAD_MASK)](thread_id)
                            if is_dma:
                                _ = qshim_sync_nsps(
                                    UInt32((1 << num_cores) - 1)
                                )
                            sync_threads[Int(THREAD_MASK)](thread_id)

                        if (
                            unit_key_group == SLICE_CORES - 1
                            and unit_live
                            and is_hvx
                            and tidx < NHVX
                        ):
                            for hh in range(group_count):
                                var own = xch_f32.unsafe_offset(
                                    hh * XCH_SLOT_F32
                                )
                                _dec_store_reduced[
                                    crouton_io=crouton_io,
                                    D=D,
                                    D_VEC=OUT_VEC,
                                    NHVX=NHVX,
                                    NPART=1,
                                    PART_STRIDE=XCH_HALF_F32,
                                    MS_STRIDE=XCH_HALF_F32,
                                    has_sink=has_sink,
                                ](
                                    own.unsafe_offset(D),
                                    own.unsafe_offset(D).unsafe_offset(1),
                                    own,
                                    out_row_ddr.unsafe_offset(
                                        (group_first + hh)
                                        * out_dim
                                        * (
                                            BATCH_CROUTON_ROWS if crouton_io else 1
                                        )
                                    ),
                                    0,
                                    tidx,
                                    sink=head_sink[has_sink](
                                        sinks, group_first + hh
                                    ),
                                    crouton_row=q_seq_start,
                                    crouton_cols=n_heads * out_dim,
                                )
                elif engage_pair:
                    if not split_active:
                        # Too few tiles to pay for an exchange: role 0 already
                        # walked the whole range, so this is the unpaired
                        # epilogue verbatim and role 1 has nothing to add.
                        if pair_role == 0 and is_hvx and tidx < NHVX:
                            _dec_store_reduced[
                                crouton_io=crouton_io,
                                D=D,
                                D_VEC=OUT_VEC,
                                NHVX=NHVX,
                                NPART=NHVX,
                                PART_STRIDE=D,
                                MS_STRIDE=1,
                                has_sink=has_sink,
                            ](
                                pm_p,
                                pl_p,
                                pv_p,
                                out_head_ddr,
                                gi,
                                tidx,
                                sink=head_sink[has_sink](sinks, h),
                                crouton_row=q_seq_start,
                                crouton_cols=n_heads * out_dim,
                            )
                    else:
                        # Each core reduces its NHVX thread states into one
                        # fp32 partial in its own exchange slot, role 0
                        # broadcasts its slot, then role 1 reduces the two
                        # per-core partials with the SAME helper (NPART=2) and
                        # writes the row. Both cores keep only their own
                        # slot's max, so this reassociates the sum relative to
                        # the single NHVX-way pass: the output moves at the
                        # fp32 rounding level, it is NOT bit-identical.
                        if is_hvx and tidx < NHVX:
                            var own = xch_f32.unsafe_offset(
                                pair_role * XCH_SLOT_F32
                            )
                            _dec_merge_to_partial[D=D, D_VEC=D_VEC, NHVX=NHVX](
                                pm_p,
                                pl_p,
                                pv_p,
                                own,
                                own.unsafe_offset(D),
                                own.unsafe_offset(D).unsafe_offset(1),
                                gi,
                                tidx,
                            )
                        sync_threads[Int(THREAD_MASK)](thread_id)
                        if is_dma:
                            if pair_role == 0:
                                # Issue as soon as the partial is published and
                                # keep going: the submit returns immediately
                                # and the completion wait is drained lazily at
                                # the top of the next tile loop (or right here
                                # when `pair_async_ack` is off).
                                _ = qshim_multicast_xfer(
                                    thread_id,
                                    xch_raw,
                                    mc_offsets,
                                    pair_peer_mask,
                                    pair_sp_data,
                                    UInt32(XCH_SLOT_BYTES),
                                )
                                comptime if pair_async_ack:
                                    ack_pending = True
                                else:
                                    _ = qshim_wait_on_multicast(pair_sp_ack)
                            else:
                                # Waited as late as role 1 can: its own merge
                                # is already done and the combine is the very
                                # next thing it does. The ack goes out first so
                                # the peer's drain finds it already complete.
                                _ = qshim_wait_on_multicast(pair_sp_data)
                                _ = qshim_multicast_xfer(
                                    thread_id,
                                    ack_raw,
                                    mc_offsets,
                                    pair_peer_mask,
                                    pair_sp_ack,
                                    UInt32(HVX_VECTOR_SIZE),
                                )
                        sync_threads[Int(THREAD_MASK)](thread_id)
                        if pair_role == 1 and is_hvx and tidx < NHVX:
                            _dec_store_reduced[
                                crouton_io=crouton_io,
                                D=D,
                                D_VEC=OUT_VEC,
                                NHVX=NHVX,
                                NPART=2,
                                PART_STRIDE=XCH_SLOT_F32,
                                MS_STRIDE=XCH_SLOT_F32,
                                has_sink=has_sink,
                            ](
                                xch_f32.unsafe_offset(D),
                                xch_f32.unsafe_offset(D).unsafe_offset(1),
                                xch_f32,
                                out_head_ddr,
                                0,
                                tidx,
                                sink=head_sink[has_sink](sinks, h),
                                crouton_row=q_seq_start,
                                crouton_cols=n_heads * out_dim,
                            )
                        elif pair_role == 1 and is_dma:
                            # The ack above is a user DMA. One that stalls on
                            # a TLB miss only finishes once its issuing thread
                            # executes DMWait or DMPoll, and this thread has no
                            # other DMA call before it parks in the next
                            # barrier. Without this, a cross-NSP barrier
                            # announced by another thread leaves the ack
                            # stalled: role 0 never leaves its final drain and
                            # the barrier never completes. The multicast is the
                            # only DMA in flight on this thread here, and the
                            # wait runs under the combine the HVX threads do.
                            _ = hexagon_dm_wait()
                else:
                    if is_hvx and tidx < NHVX:
                        _dec_epilogue[
                            crouton_io=crouton_io,
                            D=D,
                            D_VEC=OUT_VEC,
                            NHVX=NHVX,
                            has_sink=has_sink,
                        ](
                            pm_p,
                            pl_p,
                            pv_p,
                            out_head_ddr,
                            gi,
                            tidx,
                            sink=head_sink[has_sink](sinks, h),
                            crouton_row=q_seq_start,
                            crouton_cols=n_heads * out_dim,
                        )
            sync_threads[Int(THREAD_MASK)](thread_id)
            if is_dma:
                _dec_native_trace[
                    6, msg="[TRACE] DECODE NATIVE EPILOGUE BARRIER PASSED\n"
                ]()

        comptime if instrumented:
            if tidx == 0 and b < 4:
                ts_buf.unsafe_offset(
                    core_id * TS_SLOTS_PER_CORE + 2 + b
                )[] = read_cycle_counter()

    # Never leave the launch with an ack outstanding: the syncpoint would stay
    # armed into the next launch.
    comptime if engage_pair and pair_async_ack:
        if is_dma and ack_pending:
            _ = qshim_wait_on_multicast(pair_sp_ack)
            ack_pending = False

    # Deferred-KV mode: the load thread has waited its ring empty at the last
    # tile of the last group, so every K/V DMA reading the cache has
    # completed and the mapped runs can go.
    comptime if deferred_kv:
        if is_dma:
            kv_page_map.release()

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 6
            )[] = read_cycle_counter()


@inline(.always)
def fa_decode_hvx_ragged_paged_deferred[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    local_window: Int = 0,
    num_hvx_threads: Int = 4,
    load_thread_id: Int = Int(hmx_thread_id()),
    packed_qk: Bool = True,
    instrumented: Bool = False,
    lazy_rescale_threshold: Float32 = 5.5,
    _is_cache_length_accurate: Bool = False,
    kv_slice_across_heads: Bool = True,
    sliding_window_tile_bound: Bool = True,
    po_seed_variant: Int = 3,
    out_dim: Int = head_dim,
    # See `fa_decode_hvx_ragged_paged`.
    kv_map_slots: Int = KV_PAGE_MAP_DEFAULT_SLOTS,
    kv_map_max_run_bytes: Int = KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    # The batch Crouton composition stages Q from and stores the attention
    # output to the batch Crouton grid; see `crouton_io` there.
    crouton_io: Bool = False,
    # DMA-KV mode instead of deferred-KV mode.
    dma_kv: Bool = False,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, not dma_kv, dma_kv],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    sinks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Paged-KV FA decode over a `DeferredBuffer` or `DMAPointer` cache.

    Thin entry over `fa_decode_hvx_ragged_paged[deferred_kv=True]`, or with
    `dma_kv` over its DMA-KV mode: the load thread maps, on demand, the runs
    of consecutive blocks its K/V DMAs read, or DMAs from each block's 64-bit
    address, so what one launch can map does not bound the pool. fp16
    caches and the plain two-slot layout only; the body rejects the rest.
    """
    fa_decode_hvx_ragged_paged[
        dtype=dtype,
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        max_batch=max_batch,
        max_lut_pages_per_seq=max_lut_pages_per_seq,
        local_window=local_window,
        num_hvx_threads=num_hvx_threads,
        load_thread_id=load_thread_id,
        packed_qk=packed_qk,
        instrumented=instrumented,
        lazy_rescale_threshold=lazy_rescale_threshold,
        _is_cache_length_accurate=_is_cache_length_accurate,
        kv_slice_across_heads=kv_slice_across_heads,
        sliding_window_tile_bound=sliding_window_tile_bound,
        po_seed_variant=po_seed_variant,
        out_dim=out_dim,
        deferred_kv=not dma_kv,
        dma_kv=dma_kv,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
        crouton_io=crouton_io,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        sinks=sinks,
        tile_ts_buf=tile_ts_buf,
    )
