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

"""Shared per-(head, q-tile) FlashAttention body for QA100.

Both `flash_attention` (dense) and `flash_attention_ragged` (ragged) call into
`_fa_per_tile_body` after they've resolved a work tuple to head-offset DDR
bases + per-sequence lengths. Everything below the work distribution is
identical between the two kernels.
"""
from qaic_max.hmx import (
    HMXMatmulDims,
    QAicHMXDims,
    hmx_crouton_matmul_16b,
)
from ..tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from qaic_max.qshim import (
    LOG_MASK_FATAL,
    AicJitPtr,
    qshim_log,
    qshim_udma_wait,
    to_aic_jit_ptr,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    num_hvx_threads as target_num_hvx_threads,
)
from std.math import ceildiv
from std.sys import size_of
from std.utils.numerics import min_or_neg_inf

from ._kv_crouton import (
    _cm_f16_to_crouton,
    _q_rm_to_crouton,
    _rm_f16_to_crouton,
)
from .online_softmax import (
    FA_O_ACC_DTYPE,
    FA_STATE_DTYPE,
    FAOnlineSoftmax,
    _crouton_pair_offset,
    _o_acc_add_pv,
    _o_acc_one,
    _o_acc_row_offset,
    _o_acc_scale_rows,
    store_crouton_row_vec,
)
from ..softmax.only_softmax import OnlineState
from qaic_max.sync import sync_threads
from ..utils import read_cycle_counter, DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps, DMAPointer
from ..kv_cache.deferred import (
    NoPageMap,
    PageMap,
)

# HMX crouton geometry shared by both dense and ragged kernels.
comptime BM: Int = 32
comptime BN: Int = 64
# K/V ring physical VTCM slot count (K_rm / K_cr / V_rm / V_cr each get
# KV_RING_STAGES parallel slots) and K/V DMA prefetch offset (T4 submits
# iter K's next-DMA for iter K + KV_PREFETCH_STAGES).
#
# DECOUPLED so the next-tile DMA can be hoisted into the HVX convert
# window: iter K reads slot K % KV_RING_STAGES, submits DMA into slot
# (K + KV_PREFETCH_STAGES) % KV_RING_STAGES. With RING > PREFETCH the two
# slots differ, so T4's next-DMA and HVX's convert operate on independent
# VTCM regions concurrently.
comptime KV_RING_STAGES: Int = 4
comptime KV_PREFETCH_STAGES: Int = 2
# S/P ring depth (deferred-PV pipeline). Deeper rings let HMX keep
# submitting QK^T -> PV -> QK^T... back-to-back without stalling on
# the HVX-side softmax commit.
comptime SP_STAGES: Int = 4
# PV_cr ring depth. So HMX PV[k+1] can launch without waiting for the
# HVX deferred-Phase-C of iter k to finish consuming PV_cr[k].
comptime PV_STAGES: Int = 4
# O_acc ring depth. Lets the deferred-C of consecutive iters keep their
# own slot so the HVX-side accumulate can run independently of the
# previous slot's full commit.
comptime O_STAGES: Int = 4
# Grid size used by both dense and ragged dispatchers (one block per NSP).
comptime FA_NUM_CORES: Int = DRAGONFLY_NUM_CORES
# Row/pair splits below hand each HVX thread its own slice, so the split count
# tracks the HVX thread count. The per-tile body takes it as `num_hvx`.
#
# FA_NUM_HVX is the default, and it stays 4 even on archs with more HVX
# threads: the decode kernel carries an unidentified 4-thread assumption
# beyond the `NHVX` indexing and the `_dec_qk_packed` 32-key gate, and the
# ragged and fused-layer callers have not been validated wider. Consequence:
# on such archs `FA_THREAD_MASK` is a strict SUBSET of the launchable threads,
# so FA must never be composed inside a launch that takes more than that mask
# unless the extra threads are parked before the first barrier (which the
# decode kernel now does).
comptime FA_NUM_HVX: Int = 4
# Dense prefill (`flash_attention_dispatch`) splits over every HVX thread: its
# per-tile softmax and O accumulate are HVX-bound.
comptime FA_PREFILL_NUM_HVX: Int = Int(target_num_hvx_threads())
# HVX threads that call the crouton converters.
# TODO(dragonfly): the Mojo converters have no caller limit; lift this cap once a
# v81 device can run the kernels.
comptime FA_NUM_CROUTON_HVX: Int = 4
# Crouton-convert shard count is the arch's native HVX unit count. Each
# `hmx_*_to_crouton_16b` call services exactly shard `thread_id`, so when the
# arch has more units than FA_NUM_CROUTON_HVX the upper shards would never be
# written. Each converting thread therefore issues the convert
# FA_CONVERT_REPLICATION times, as ids t, t + FA_NUM_CROUTON_HVX, ...
comptime FA_CONVERT_SHARDS: Int = Int(target_num_hvx_threads())
comptime FA_CONVERT_REPLICATION: Int = (
    FA_CONVERT_SHARDS // FA_NUM_CROUTON_HVX
) if FA_CONVERT_SHARDS > FA_NUM_CROUTON_HVX else 1


def fa_thread_mask[num_hvx: Int = FA_NUM_HVX]() -> UInt32:
    """Returns the FA launched-thread set: `num_hvx` HVX threads and HMX.

    FA launches and barriers over exactly this set, so idle NSP threads (extra
    HVX and the DMA thread) never join the counting barrier.
    """
    return UInt32(((1 << num_hvx) - 1) | (1 << hmx_thread_id()))


comptime FA_THREAD_MASK: UInt32 = fa_thread_mask()


@inline(.always)
def _fa_bar[num_hvx: Int = FA_NUM_HVX](thread_id: UInt32):
    sync_threads[Int(fa_thread_mask[num_hvx]())](thread_id)


# Per-Q-tile context for multi-Q FA pipelining.
#
# Multi-Q processes N_Q Q tiles in parallel within a single NSP, all sharing
# the same kv_h's K and V. K/V state stays on the body's argument list (one
# ring each). Q-side state — DDR head pointers, VTCM Q_rm/Q_cr, the S/P ring,
# PV_cr base, O_acc base, O_rm, running-state, corr — is per-Q. Bundling it
# into a struct keeps the body signature manageable; the body takes an
# `Array[FAPerQContext, N_Q]`.
struct FAPerQContext[dtype: DType](Copyable, Movable):
    @__allow_legacy_any_origin_fields
    var q_head_ddr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var out_head_ddr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]
    # VTCM addresses are stored as Int because Array cannot fill with
    # raw Pointer; we bitcast at use sites the same way the body does
    # for the K/V rings today.
    var Q_rm: Int
    var Q_cr: Int
    var S_addr: Array[Int, SP_STAGES]
    var P_addr: Array[Int, SP_STAGES]
    var PV_cr: Int
    var O_acc_cr: Int
    var O_rm: Int

    @__allow_legacy_any_origin_fields
    var rs: Pointer[OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var corr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin]
    # Which Q-tile this represents inside the (kv_h, group_idx) work group.
    # Drives causal masking and the Q DDR offset.
    var t: Int
    # This head's attention-sink logit; read only by a body built with
    # `has_sink`.
    var sink: Float32

    @inline(.always)
    def __init__(out self):
        self.q_head_ddr = Pointer[
            Scalar[Self.dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling()
        self.out_head_ddr = Pointer[
            Scalar[Self.dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling()
        self.Q_rm = 0
        self.Q_cr = 0
        self.S_addr = Array[Int, SP_STAGES](fill=Int(0))
        self.P_addr = Array[Int, SP_STAGES](fill=Int(0))
        self.PV_cr = 0
        self.O_acc_cr = 0
        self.O_rm = 0
        self.rs = Pointer[
            OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin
        ].unsafe_dangling()
        self.corr = Pointer[
            Scalar[Self.dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling()
        self.t = 0
        self.sink = 0.0

    @inline(.always)
    def __init__(
        out self,
        q_head_ddr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        out_head_ddr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        Q_rm: Int,
        Q_cr: Int,
        S_addr: Array[Int, SP_STAGES],
        P_addr: Array[Int, SP_STAGES],
        PV_cr: Int,
        O_acc_cr: Int,
        O_rm: Int,
        rs: Pointer[OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin],
        corr: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        t: Int,
        sink: Float32 = 0.0,
    ):
        self.q_head_ddr = q_head_ddr
        self.out_head_ddr = out_head_ddr
        self.Q_rm = Q_rm
        self.Q_cr = Q_cr
        self.S_addr = S_addr.copy()
        self.P_addr = P_addr.copy()
        self.PV_cr = PV_cr
        self.O_acc_cr = O_acc_cr
        self.O_rm = O_rm
        self.rs = rs
        self.corr = corr
        self.t = t
        self.sink = sink


@inline(.always)
def _make_q1_ctx[
    dtype: DType,
    //,
](
    q_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    Q_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    Q_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    S_addr: Array[Int, SP_STAGES],
    P_addr: Array[Int, SP_STAGES],
    PV_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    O_acc_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    O_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    rs: Pointer[OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin],
    corr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    t: Int,
    sink: Float32 = 0.0,
) -> Array[FAPerQContext[dtype], 1]:
    """Wraps single-Q per-Q state in a 1-element Array for the body.

    Single-Q call sites pass loose pointers; the body expects an
    `Array[FAPerQContext, N_Q]`. This helper hides the wrapping so
    the 4 entry-point call sites stay readable.
    """
    var ctx = FAPerQContext[dtype](
        q_head_ddr,
        out_head_ddr,
        Int(Q_rm),
        Int(Q_cr),
        S_addr,
        P_addr,
        Int(PV_cr),
        Int(O_acc_cr),
        Int(O_rm),
        rs,
        corr,
        t,
        sink,
    )
    return Array[FAPerQContext[dtype], 1](fill=ctx)


# Per-(batch, layer, kv_head) metadata for paged-block K/V DMA.
# kv_blocks layout (rank-6, monorepo canonical):
#   [num_blocks, 2 (or 1 MLA), num_layers, page_size, n_kv_heads, head_size]
# Caller bakes layer_idx and kv_head into the k/v_head_ddr base pointer; this
# struct supplies the per-tile (block_id, row_in_page) walk via lookup_table.
# Used only when `paged=True` is passed to _fa_per_tile_body; defaults to a
# zeroed instance under flat-cache callers.
#
# In deferred-KV mode (`MapT` = a `KVPageMap`) the load thread's map supplies
# each block's mapped VA, and the K/V bases' in-block byte offsets (layer +
# kv head) ride in the struct as plain Ints: the bases themselves stay
# dangling, so no pointer ever carries a bare offset. Pointer mode takes
# `MapT` = `NoPageMap` and leaves both offsets at 0, because its bases are
# real pointers that already hold the in-block offset.
struct PagedTileMeta[MapT: PageMap = NoPageMap](Copyable, Movable):
    @__allow_legacy_any_origin_fields
    var lookup_table_vtcm: Pointer[UInt32, MutUnsafeAnyOrigin]
    var max_pages_per_seq: Int
    var page_size: Int
    var block_stride_elems: Int
    var row_stride_elems: Int
    var current_b: Int

    # Sparse (top-k) gather only: the sequence's compacted logical key rows in
    # VTCM; key slot `i` of the tile walk is logical row `sparse_rows[i]`.
    # Dangling on the dense walk.
    var sparse_rows: ImmPointer[Int32, ImmUnsafeUntrackedOrigin]

    # Deferred-KV mode only (see above). Dangling / 0 in pointer mode.
    @__allow_legacy_any_origin_fields
    var kv_map: Pointer[Self.MapT, MutUnsafeAnyOrigin]
    var live_pages: Int

    # Deferred-KV mode only: the K and V bases' in-block byte offsets.
    var k_base_off_bytes: Int
    var v_base_off_bytes: Int

    @inline(.always)
    def __init__(out self):
        self.lookup_table_vtcm = Pointer[
            UInt32, MutUnsafeAnyOrigin
        ].unsafe_dangling()
        self.max_pages_per_seq = 0
        self.page_size = 1
        self.block_stride_elems = 0
        self.row_stride_elems = 0
        self.current_b = 0
        self.sparse_rows = .unsafe_dangling()
        self.kv_map = Pointer[Self.MapT, MutUnsafeAnyOrigin].unsafe_dangling()
        self.live_pages = 0
        self.k_base_off_bytes = 0
        self.v_base_off_bytes = 0

    @inline(.always)
    def __init__(
        out self,
        lookup_table_vtcm: Pointer[UInt32, MutUnsafeAnyOrigin],
        max_pages_per_seq: Int,
        page_size: Int,
        block_stride_elems: Int,
        row_stride_elems: Int,
        current_b: Int,
        kv_map: Pointer[Self.MapT, MutUnsafeAnyOrigin] = Pointer[
            Self.MapT, MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        live_pages: Int = 0,
        k_base_off_bytes: Int = 0,
        v_base_off_bytes: Int = 0,
    ):
        self.lookup_table_vtcm = lookup_table_vtcm
        self.max_pages_per_seq = max_pages_per_seq
        self.page_size = page_size
        self.block_stride_elems = block_stride_elems
        self.row_stride_elems = row_stride_elems
        self.current_b = current_b
        self.sparse_rows = .unsafe_dangling()
        self.kv_map = kv_map
        self.live_pages = live_pages
        self.k_base_off_bytes = k_base_off_bytes
        self.v_base_off_bytes = v_base_off_bytes


@inline(.always)
def _kv_dma_src[
    paged: Bool,
    elem_bytes: Int,
    MapT: PageMap = NoPageMap,
](
    kv_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    base_off_bytes: Int,
    pi_start: Int,
    kv_row_stride_elems: Int,
    paged_meta: PagedTileMeta[MapT],
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """The DMA source of KV row `pi_start` from a byte-typed K or V base.

    Flat (paged=False): the base offset by the row's bytes, and
    `base_off_bytes` is 0. Paged, pointer mode (`MapT` = `NoPageMap`): the
    base offset by the block's and the in-page row's bytes, and
    `base_off_bytes` is 0, because the base already holds the in-block
    offset. Paged, deferred mode: the base is unused and the row's address
    is the block's mapped VA plus `base_off_bytes` and the in-page row's
    bytes, so no pointer ever carries a bare offset.

    Every stride in `PagedTileMeta` counts ELEMENTS, so the conversion to
    bytes is applied here, once, rather than at each call site.
    `elem_bytes` is the KV cache's element size (1 for int8/fp8, 2 for fp16)
    and is comptime, so the multiply folds.
    """
    comptime if paged:
        var page_idx, row_in_page = divmod(pi_start, paged_meta.page_size)
        var block_id = Int(
            paged_meta.lookup_table_vtcm.unsafe_offset(
                paged_meta.current_b * paged_meta.max_pages_per_seq + page_idx
            )[]
        )
        comptime if MapT != NoPageMap:
            var va = paged_meta.kv_map[].address(
                block_id,
                paged_meta.lookup_table_vtcm.unsafe_offset(
                    paged_meta.current_b * paged_meta.max_pages_per_seq
                ),
                page_idx,
                paged_meta.live_pages,
            )
            return Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=va
                + base_off_bytes
                + row_in_page * paged_meta.row_stride_elems * elem_bytes
            )
        else:
            return kv_base.unsafe_offset(
                (
                    block_id * paged_meta.block_stride_elems
                    + row_in_page * paged_meta.row_stride_elems
                )
                * elem_bytes
            )
    else:
        return kv_base.unsafe_offset(
            pi_start * kv_row_stride_elems * elem_bytes
        )


@inline(.always)
def _kv_dma_src_wide[
    paged: Bool,
    elem_bytes: Int,
    MapT: PageMap = NoPageMap,
](
    kv_base: Pointer[UInt8, MutUnsafeAnyOrigin],
    base_off_bytes: Int,
    pi_start: Int,
    kv_row_stride_elems: Int,
    paged_meta: PagedTileMeta[MapT],
) -> DMAPointer[UInt8]:
    """`_kv_dma_src` as a DMA address, which also reaches a wide page map.

    A wide map (`MapT.wide`, the DMA-KV pool) names a block by its 64-bit
    address, which no NSP pointer holds: the row's address is the block's
    plus `base_off_bytes` and the in-page row's bytes, all summed in 64 bits.
    Every other mode forms the NSP address `_kv_dma_src` does and widens it,
    so a body that submits through this helper runs unchanged in pointer and
    mapped-deferred mode.
    """
    comptime if paged and MapT.wide:
        var page_idx, row_in_page = divmod(pi_start, paged_meta.page_size)
        var lut_row = paged_meta.lookup_table_vtcm.unsafe_offset(
            paged_meta.current_b * paged_meta.max_pages_per_seq
        )
        var block_id = Int(lut_row.unsafe_offset(page_idx)[])
        var block = paged_meta.kv_map[].dma_address(
            block_id, lut_row, page_idx, paged_meta.live_pages
        )
        return DMAPointer[UInt8](
            jit_ptr=block
            + AicJitPtr(
                base_off_bytes
                + row_in_page * paged_meta.row_stride_elems * elem_bytes
            )
        )
    else:
        return DMAPointer[UInt8](
            jit_ptr=to_aic_jit_ptr(
                _kv_dma_src[paged, elem_bytes, MapT](
                    kv_base,
                    base_off_bytes,
                    pi_start,
                    kv_row_stride_elems,
                    paged_meta,
                )
            )
        )


# Sparse (block-selected) decode, as the MiniMax M3 indexer feeds it. A query
# row's list holds `selected_block_count` logical block ids (`SPARSE_BLOCK_TOKENS`
# keys each) in score order, padded with -1 (the UInt32 0xFFFFFFFF); the lists
# are int32 `[num_kv_heads, rows, k]`. The K/V walk of one (row, KV head) visits
# the listed slots in list order, one block per slot, through the ordinary
# ring: no sort and no union across rows. Nothing in the walk depends on the
# order: a block is addressed by its id, masked by its real key positions, and
# the online softmax does not depend on it. An unselected (-1) slot is an
# empty tile, wherever it sits (msa_1q masks it the same way).
#
# The lists are copied into VTCM as one record per (KV head, row):
# `_sparse_meta_stride` words each, an even number so every record is 8-byte
# aligned for DMA.

# Keys per selectable block: the page size of the indexer's block table.
comptime SPARSE_BLOCK_TOKENS: Int = 128

# Query rows (one record per KV head and row) the sparse decode kernels keep in
# VTCM: room for 32 requests of 5 draft tokens plus margin. A launch with more
# rows aborts (`_launch_fatal`) instead of dropping work.
comptime SPARSE_MAX_QUERY_ROWS: Int = 256


@inline(.always)
def _launch_fatal[message: StaticString]():
    """Aborts the launch with `message`.

    A device kernel cannot raise, and a silent early return leaves the output
    unwritten, so a launch the body cannot run -- an unsupported sparse walk,
    or a batch or page table past the VTCM caps -- ends the command buffer
    with a FATAL log the host reports as a failed launch.
    """
    qshim_log(LOG_MASK_FATAL, message.unsafe_ptr())


# Host-side comptime caps on the paged bodies' VTCM scratch: the q_offsets and
# cache_lengths copies hold max_batch entries and the lookup-table copy holds
# the product, 32 x 1024 x 4 bytes = 128 KiB.
comptime _FA_PAGED_MAX_BATCH: Int = 32
comptime _FA_PAGED_MAX_LUT_PAGES_PER_SEQ: Int = 1024

# The caps of the paged bodies that the DMA-KV (AI200) ops launch on their
# own, outside a fused launch: 128 rows, and 2056 pages per row, which hold a
# 262144-token request at page size 128 plus up to 1024 positions of
# speculative-decode slack (a 3-token draft needs 10). The table copy is then
# 128 x 2056 x 4 bytes, about 1 MiB of the 16 MiB VTCM. The fused bodies keep
# their own caps (`_FA_PAGED_DEC_*`), and the other modes the shared caps.
comptime _FA_PAGED_DMA_MAX_BATCH: Int = 128
comptime _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ: Int = 2056
comptime fa_paged_max_batch[dma_kv: Bool]: Int = (
    _FA_PAGED_DMA_MAX_BATCH if dma_kv else _FA_PAGED_MAX_BATCH
)
comptime fa_paged_max_lut_pages_per_seq[dma_kv: Bool]: Int = (
    _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ if dma_kv else _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
)


@inline(.always)
def fa_paged_table_fits(
    batch_size: Int,
    max_pages_per_seq: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
) -> Bool:
    """Returns whether a paged body's VTCM copies hold a launch.

    The batch must stay under the batch cap and the batch x table width
    product under the lookup-table copy's total. A width of 0 checks the
    batch cap alone, for a walk that reads no page table.
    """
    return (
        batch_size <= max_batch
        and batch_size * max_pages_per_seq <= max_batch * max_lut_pages_per_seq
    )


@inline(.always)
def check_fa_paged_table(
    op: StaticString,
    batch_size: Int,
    max_pages_per_seq: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
) raises:
    """Raises unless the paged bodies can run `op`'s launch.

    Covers both caps `fa_paged_table_fits` checks: the batch alone, and the
    batch x table width product against the VTCM table copy's total. Every
    host dispatcher of a paged attention op calls this, with the caps of the
    bodies it compiles, so an oversized launch fails before it reaches a
    device body.
    """
    if batch_size > max_batch:
        raise Error(op, ": batch ", batch_size, " exceeds ", max_batch)
    if batch_size * max_pages_per_seq > max_batch * max_lut_pages_per_seq:
        raise Error(
            op,
            ": batch ",
            batch_size,
            " x ",
            max_pages_per_seq,
            " pages per sequence exceeds ",
            max_batch * max_lut_pages_per_seq,
        )


# Start position given to the tile of an unselected (-1) list slot: beyond any
# sequence, and small enough that `start + rows` cannot overflow an `Int`.
comptime UNSELECTED_TILE_START: Int = 1 << 30


@inline(.always)
def _sparse_meta_stride[selected_block_count: Int]() -> Int:
    """UInt32 words one (KV head, row) record occupies."""
    return (selected_block_count + 1) // 2 * 2


@inline(.always)
def _sparse_block_id(
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin], slot: Int
) -> Int:
    """Logical block id in slot `slot` of a record (-1 if unselected)."""
    return Int(sparse.unsafe_offset(slot)[])


@inline(.always)
def _sparse_ids_in_sequence[
    selected_block_count: Int
](sparse: Pointer[UInt32, MutUnsafeAnyOrigin], sequence_blocks: Int) -> Bool:
    """Whether every slot of a record is -1 or names a block of the sequence.

    `sequence_blocks` is the request's whole length in blocks. A block past it
    has no page, so an indexer that names one is wrong and the launch aborts
    (`_launch_fatal`). Ids are compared unsigned, as in
    `_sparse_live_block_count`. A block that is inside the request but past a
    draft token's own position is not an error: it is masked by key position.
    Duplicate ids are not checked: msa_1q defines only -1 (its indexer emits
    distinct ids), so a repeated block is attended once per slot here, and the
    kernels do not define more than that.
    """
    var blocks = UInt32(sequence_blocks)
    for slot in range(selected_block_count):
        var block_id = sparse.unsafe_offset(slot)[]
        if block_id != 0xFFFFFFFF and block_id >= blocks:
            return False
    return True


@inline(.always)
def _sparse_submit_row_lists[
    selected_block_count: Int
](
    thread_id: UInt32,
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    sparse_vtcm: Pointer[UInt32, MutUnsafeAnyOrigin],
    first_list: Int,
    list_count: Int,
) -> UInt32:
    """Starts the DMA of lists `[first_list, first_list + list_count)` of the
    `[num_kv_heads * rows, selected_block_count]` flattened input, one list per
    (KV head, row), straight into their records.

    Returns:
        The handle to wait on for the whole transfer.
    """
    comptime stride = _sparse_meta_stride[selected_block_count]()
    comptime assert stride * 4 <= 65535, "a record must fit one 2-D DMA stride"
    return DMAOps.submit_2d_unsafe(
        thread_id,
        selected_blocks.unsafe_bitcast[UInt8]().unsafe_offset(
            first_list * (selected_block_count * 4)
        ),
        sparse_vtcm.unsafe_offset(first_list * stride).unsafe_bitcast[UInt8](),
        UInt32(list_count),
        UInt32(selected_block_count * 4),
        UInt32(stride * 4),
        UInt32(selected_block_count * 4),
        True,
        0,
    )


@inline(.always)
def _sparse_live_block_count[
    selected_block_count: Int
](sparse: Pointer[UInt32, MutUnsafeAnyOrigin], live_blocks: Int) -> Int:
    """Number of slots to walk in a record: up to and including the last
    selected one.

    The indexer pads the tail with -1, so the count is found by scanning from
    the end, one read for a full list. A -1 (or an id past this row's own
    position, which `_sparse_ids_in_sequence` allows inside the request) before
    that last selected slot is walked as an empty tile (see `_kv_tile_start`).
    Ids are compared unsigned: `Int` is 32 bits here, so -1 is 0xFFFFFFFF.
    """
    var live = UInt32(live_blocks)
    var count = selected_block_count
    while count > 0 and sparse.unsafe_offset(count - 1)[] >= live:
        count -= 1
    return count


@inline(.always)
def _submit_kv_tile_sparse[
    k_row_bytes: Int,
    k_dst_stride_bytes: Int,
    k_src_stride_bytes: Int,
    v_row_bytes: Int,
    v_dst_stride_bytes: Int,
    v_src_stride_bytes: Int,
    kv_shared: Bool,
](
    thread_id: UInt32,
    k_src: DMAPointer[UInt8, _],
    k_dst: MutPointer[UInt8, _],
    v_src: DMAPointer[UInt8, _],
    v_dst: MutPointer[UInt8, _],
    rows: Int,
) -> UInt32:
    """Submits one sparse tile's K and V as the two regions of one copy.

    K is the non-final region and V the final one, so V carries the only
    handle and its ordering point; waiting on the returned handle covers both.
    With a shared K/V row (`kv_shared`) K is the whole copy and keeps the
    handle.

    Returns:
        The handle to wait on for the whole tile.
    """
    var k_handle = DMAOps.submit_2d_region(
        thread_id,
        k_src,
        k_dst,
        UInt32(rows),
        UInt32(k_row_bytes),
        UInt32(k_dst_stride_bytes),
        UInt32(k_src_stride_bytes),
        kv_shared,
        not kv_shared,
        0,
    )
    comptime if kv_shared:
        return k_handle
    else:
        return DMAOps.submit_2d_region(
            thread_id,
            v_src,
            v_dst,
            UInt32(rows),
            UInt32(v_row_bytes),
            UInt32(v_dst_stride_bytes),
            UInt32(v_src_stride_bytes),
            True,
            True,
            0,
        )


@inline(.always)
def _kv_tile_start[
    selected_block_count: Int, tile_tokens: Int, block_tokens: Int = 128
](tile_index: Int, sparse: Pointer[UInt32, MutUnsafeAnyOrigin]) -> Int:
    """Sequence position of the first key of KV tile `tile_index`.

    Dense (`selected_block_count == 0`): the tiles cover the sequence in
    order, so the position is `tile_index * tile_tokens`.

    Sparse: tile `tile_index` is tile `tile_index % tiles_per_block` of the
    block in list slot `tile_index // tiles_per_block` and keeps the position
    that block has in the sequence, so everything keyed on a position (the
    page-table walk, the ragged-tail row count, the masks) needs no other
    change. The row's newest block, the ragged one, can sit in any slot.

    Parameters:
        selected_block_count: Entries in each row list; 0 = dense.
        tile_tokens: Keys per KV tile.
        block_tokens: Keys per block; a multiple of `tile_tokens`.

    Args:
        tile_index: Position of the tile in this walk.
        sparse: The row's record; read only when sparse.

    Returns:
        The sequence position of the tile's first key.
    """
    comptime if selected_block_count == 0:
        return tile_index * tile_tokens
    else:
        comptime assert (
            block_tokens % tile_tokens == 0
        ), "blocks must be a whole number of KV tiles"
        comptime tiles_per_block = block_tokens // tile_tokens
        var slot, tile_in_block = divmod(tile_index, tiles_per_block)
        var block_id = _sparse_block_id(sparse, slot)
        # An unselected (-1) slot starts past every sequence, so the tile has
        # no rows: no DMA, and its columns are all masked.
        if block_id < 0:
            return UNSELECTED_TILE_START
        return block_id * block_tokens + tile_in_block * tile_tokens


def _fa_bulk_load_and_convert_kv[
    dtype: DType,
    //,
    head_dim: Int,
    kv_row_stride_elems: Int,
    paged: Bool = False,
    _BN: Int = BN,
    num_hvx: Int = FA_NUM_HVX,
](
    k_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_len: Int,
    K_rm_addr: Array[Int, KV_RING_STAGES],
    V_rm_addr: Array[Int, KV_RING_STAGES],
    K_cr_bulk_addr: Int,
    V_cr_bulk_addr: Int,
    k_wt: QAicHMXDims,
    v_wt: QAicHMXDims,
    thread_id: UInt32,
    is_dma: Bool,
    paged_meta: PagedTileMeta = PagedTileMeta(),
):
    """Phase 1 of bulk-K residency: stream K[kv_h] and V[kv_h] through the
    4-stage rm ring, HMX-converting each BN-tile into the bulk K_cr / V_cr
    crouton arrays at `kvi * BN * D * DT_BYTES` offsets.

    After this returns the bulk arrays hold the full `[num_kv_tiles, BN, D]`
    crouton tensors for kv_h. The per-tile body reads from these (via
    `kv_pre_converted=True`) instead of doing its own per-kvi DMA + convert.

    The smoke test `test_fa_smoke_bulk_crouton.mojo` validates that the bulk
    K_cr layout is HMX-matmul-readable.

    Partial-tile note: when kv_len is not a BN multiple, the trailing rows
    of K_rm (and the corresponding K_cr crouton positions) hold garbage from
    a previous DMA / undefined VTCM. The FA body's mask + softmax path is
    the safety net — out-of-range KV columns get -inf in S, then P=0 after
    softmax, so garbage values never contribute to PV. Adding a zero-pad
    branch inside this loop empirically hangs the kernel even when
    runtime-skipped; see `feedback-fa-bulk-helper-zero-pad.md`.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime KV_CR_TILE_BYTES = _BN * D * DT_BYTES

    var num_kv_tiles = ceildiv(kv_len, _BN)
    var K_handles = Array[UInt32, KV_RING_STAGES](fill=UInt32(0))
    var V_handles = Array[UInt32, KV_RING_STAGES](fill=UInt32(0))

    # Initial prefetch: fill up to KV_PREFETCH_STAGES slots from kvi=0..min(P,N).
    if is_dma:
        var n_prefetch = num_kv_tiles
        if n_prefetch > KV_PREFETCH_STAGES:
            n_prefetch = KV_PREFETCH_STAGES
        for pi in range(n_prefetch):
            var pi_start = pi * _BN
            var pi_rows = _BN
            if pi_start + pi_rows > kv_len:
                pi_rows = kv_len - pi_start
            if pi_rows <= 0:
                continue
            var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_addr[pi]
            )
            var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_addr[pi]
            )
            var k_src = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                k_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.k_base_off_bytes,
                pi_start,
                kv_row_stride_elems,
                paged_meta,
            )
            var v_src = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                v_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.v_base_off_bytes,
                pi_start,
                kv_row_stride_elems,
                paged_meta,
            )
            K_handles[pi] = DMAOps.submit_2d_unsafe(
                thread_id,
                k_src,
                k_dst,
                UInt32(pi_rows),
                UInt32(D * DT_BYTES),
                UInt32(D * DT_BYTES),
                UInt32(kv_row_stride_elems * DT_BYTES),
                True,
                0,
            )
            V_handles[pi] = DMAOps.submit_2d_unsafe(
                thread_id,
                v_src,
                v_dst,
                UInt32(pi_rows),
                UInt32(D * DT_BYTES),
                UInt32(D * DT_BYTES),
                UInt32(kv_row_stride_elems * DT_BYTES),
                True,
                0,
            )

    for kvi in range(num_kv_tiles):
        var kv_tile_start = kvi * _BN
        var kv_rows = _BN
        if kv_tile_start + kv_rows > kv_len:
            kv_rows = kv_len - kv_tile_start
        var stage = kvi % KV_RING_STAGES

        var K_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=K_rm_addr[stage]
        )
        var V_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=V_rm_addr[stage]
        )
        var K_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=K_cr_bulk_addr + kvi * KV_CR_TILE_BYTES
        )
        var V_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=V_cr_bulk_addr + kvi * KV_CR_TILE_BYTES
        )

        if is_dma and kv_rows > 0:
            _ = qshim_udma_wait(K_handles[stage])
            _ = qshim_udma_wait(V_handles[stage])
        _fa_bar[num_hvx](thread_id)

        comptime if D >= 96 and D % 32 == 0:
            if thread_id < UInt32(num_hvx):
                _cm_f16_to_crouton[D, _BN, num_hvx](
                    K_cr, K_rm, kv_rows, thread_id
                )
                _rm_f16_to_crouton[D, _BN, num_hvx](
                    V_cr, V_rm, kv_rows, thread_id
                )
        else:
            if thread_id < UInt32(FA_NUM_CROUTON_HVX):
                comptime for rep in range(FA_CONVERT_REPLICATION):
                    var eff_tid = Int32(
                        Int(thread_id) + rep * FA_NUM_CROUTON_HVX
                    )
                    _ = hmx_cm_matmul_rhs_to_crouton_16b(
                        K_cr,
                        K_rm,
                        Pointer(to=k_wt).unsafe_bitcast[UInt8](),
                        eff_tid,
                    )
                    _ = hmx_rm_matmul_rhs_to_crouton_16b(
                        V_cr,
                        V_rm,
                        Pointer(to=v_wt).unsafe_bitcast[UInt8](),
                        eff_tid,
                    )
        _fa_bar[num_hvx](thread_id)

        # Look-ahead prefetch for the next ring rotation. With decoupled
        # KV_RING_STAGES > KV_PREFETCH_STAGES, iter K's next-DMA target
        # slot (next_stage) differs from iter K's own stage — so this
        # DMA writes into a slot HVX is NOT currently reading.
        if is_dma:
            var next_kvi = kvi + KV_PREFETCH_STAGES
            if next_kvi < num_kv_tiles:
                var next_stage = next_kvi % KV_RING_STAGES
                var next_start = next_kvi * _BN
                var next_rows = _BN
                if next_start + next_rows > kv_len:
                    next_rows = kv_len - next_start
                if next_rows > 0:
                    var k_dst_n = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=K_rm_addr[next_stage]
                    )
                    var v_dst_n = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=V_rm_addr[next_stage]
                    )
                    var k_src_n = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                        k_head_ddr.unsafe_bitcast[UInt8](),
                        paged_meta.k_base_off_bytes,
                        next_start,
                        kv_row_stride_elems,
                        paged_meta,
                    )
                    var v_src_n = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                        v_head_ddr.unsafe_bitcast[UInt8](),
                        paged_meta.v_base_off_bytes,
                        next_start,
                        kv_row_stride_elems,
                        paged_meta,
                    )
                    K_handles[next_stage] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        k_src_n,
                        k_dst_n,
                        UInt32(next_rows),
                        UInt32(D * DT_BYTES),
                        UInt32(D * DT_BYTES),
                        UInt32(kv_row_stride_elems * DT_BYTES),
                        True,
                        0,
                    )
                    V_handles[next_stage] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        v_src_n,
                        v_dst_n,
                        UInt32(next_rows),
                        UInt32(D * DT_BYTES),
                        UInt32(D * DT_BYTES),
                        UInt32(kv_row_stride_elems * DT_BYTES),
                        True,
                        0,
                    )

    # NB: no trailing barrier at function exit. The last kvi iteration ends
    # with `sync_threads` after the convert; that's enough to
    # converge all threads. Adding a follow-up DMA-side barrier
    # here hangs the kernel (bisected empirically) — the DMA-side barrier
    # appears to wait on state the HMX-side barrier already cleared, with
    # no further DMA in flight to release it.


@inline(.always)
def _mma_qk[
    dtype: DType,
    //,
    N_Q: Int,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    sp_stage: Int,
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    qk_dims: HMXMatmulDims,
):
    """HMX Q·K^T dispatch (T4 / HMX thread).

    Callers guard on `is_hmx`.
    """
    comptime for q in range(N_Q):
        var Q_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].Q_cr
        )
        var S_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].S_addr[sp_stage]
        )
        _ = hmx_crouton_matmul_16b(
            S_curr_q,
            Q_cr_q,
            K_cr,
            Pointer(to=qk_dims),
            clear_acc=True,
            write_dst=True,
        )


@inline(.always)
def _mma_pv[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    p_sp_stage: Int,
    pv_write_slot: Int,
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    pv_dims: HMXMatmulDims,
):
    """HMX P·V dispatch (T4 / HMX thread).

    Shared by the main-loop (kvi>0) and epilogue call sites. Callers guard on
    `is_hmx` and own the surrounding sync + instrumentation stamps.
    `p_sp_stage` selects the P_addr ring slot to read, `pv_write_slot` the
    PV_cr ring slot to write.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    comptime for q in range(N_Q):
        var P_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].P_addr[p_sp_stage]
        )
        var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].PV_cr
        )
        _ = hmx_crouton_matmul_16b(
            PV_cr_q.unsafe_offset(pv_write_slot * PV_SLOT_BYTES),
            P_q,
            V_cr,
            Pointer(to=pv_dims),
            clear_acc=True,
            write_dst=True,
        )


@inline(.always)
def _softmax[
    dtype: DType,
    //,
    N_Q: Int,
    _BN: Int,
    local_window: Int,
    lazy_rescale_threshold: Float32,
    causal: Bool,
    instrumented: Bool,
    interleaved_softmax: Bool,
    num_hvx: Int = FA_NUM_HVX,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    sm: FAOnlineSoftmax[
        dtype,
        BM,
        _BN,
        num_hvx,
        local_window,
        lazy_rescale_threshold,
        causal,
    ],
    sp_stage: Int,
    thread_id: UInt32,
    scale: Scalar[dtype],
    kv_len: Int,
    kv_tile_start: Int,
    kvi: Int,
    q_global_base_arr: Array[Int, N_Q],
    q_rows_arr: Array[Int, N_Q],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """HVX online-softmax (T0-T3 / HVX threads).

    Callers guard on `is_hvx`.
    """
    comptime for q in range(N_Q):
        var S_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].S_addr[sp_stage]
        )
        var P_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].P_addr[sp_stage]
        )
        var rs_q = q_ctx[q].rs
        var corr_q = q_ctx[q].corr
        var q_global_base_q = q_global_base_arr[q]
        var q_rows_q = q_rows_arr[q]
        var s_p = S_curr_q.unsafe_bitcast[Scalar[dtype]]()
        var p_p = P_curr_q.unsafe_bitcast[Scalar[dtype]]()
        # Slot 7 (mask_d) collapses to ~zero: the mask is fused into
        # update_and_write_p's per-row loop, so its work bills to slot
        # 3->6 (update_d). Retained for readback continuity with the
        # profile bench output.
        comptime if instrumented and q == 0:
            if thread_id == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 7)[] = read_cycle_counter()
        sm.update_and_write_p[
            instrumented=instrumented,
            interleaved=interleaved_softmax,
        ](
            s_p,
            p_p,
            rs_q,
            corr_q,
            thread_id,
            scale,
            kv_len,
            kv_tile_start,
            q_global_base_q,
            q_rows_q,
            tile_ts_buf,
            kvi,
        )

    # Non-syncing intermediate stamp: HVX-T0's local timestamp of
    # when softmax is done, BEFORE the barrier. Diff with slot 4
    # tells us how long HVX-T0 waited at the post-softmax barrier
    # (i.e., how much longer HMX P_prev·V_prev took to finish).
    comptime if instrumented:
        if thread_id == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 6)[] = read_cycle_counter()


@inline(.always)
def _load[
    dtype: DType,
    //,
    head_dim: Int,
    kv_row_stride_elems: Int,
    _BN: Int,
    paged: Bool,
    instrumented: Bool,
    num_hvx: Int = FA_NUM_HVX,
](
    K_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm_addr: Array[Int, KV_RING_STAGES],
    V_rm_addr: Array[Int, KV_RING_STAGES],
    mut K_handles: Array[UInt32, KV_RING_STAGES],
    mut V_handles: Array[UInt32, KV_RING_STAGES],
    k_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    stage: Int,
    kvi: Int,
    kv_rows: Int,
    kv_len: Int,
    num_kv_tiles: Int,
    thread_id: UInt32,
    is_dma: Bool,
    is_hvx: Bool,
    k_wt: QAicHMXDims,
    v_wt: QAicHMXDims,
    paged_meta: PagedTileMeta,
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    """K/V tile load: DMA wait (T4) + row-major -> crouton convert (HVX).

    Used by the `not kv_pre_converted` tile path. Callers compute the
    K_rm/V_rm/K_cr/V_cr ring pointers for `stage` and pass them in.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = num_hvx
    comptime d_col_vecs = D // hvx_w
    if is_dma:
        if kv_rows > 0:
            _ = qshim_udma_wait(K_handles[stage])
            _ = qshim_udma_wait(V_handles[stage])
    _fa_bar[num_hvx](thread_id)

    comptime if instrumented:
        if thread_id == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 1)[] = read_cycle_counter()

    if is_hvx and kv_rows < _BN:

        @__llvm_metadata(`llvm.hexagon_hvx`)
        @__allow_legacy_any_origin_fields
        def _zp_kv() {imm}:
            var rpt = _BN // num_hvx_threads
            var r0 = Int(thread_id) * rpt
            var r1 = r0 + rpt
            var zero_vec = SIMD[dtype, hvx_w](0)
            var k_rm_p = K_rm.unsafe_bitcast[Scalar[dtype]]()
            var v_rm_p = V_rm.unsafe_bitcast[Scalar[dtype]]()
            for r in range(r0, r1):
                if r >= kv_rows:
                    comptime for cv in range(d_col_vecs):
                        k_rm_p.unsafe_store[width=hvx_w](
                            r * D + cv * hvx_w, zero_vec
                        )
                        v_rm_p.unsafe_store[width=hvx_w](
                            r * D + cv * hvx_w, zero_vec
                        )

        _zp_kv()
    _fa_bar[num_hvx](thread_id)

    comptime if D >= 96 and D % 32 == 0:
        if thread_id < UInt32(num_hvx):
            _cm_f16_to_crouton[D, _BN, num_hvx](K_cr, K_rm, kv_rows, thread_id)
            _rm_f16_to_crouton[D, _BN, num_hvx](V_cr, V_rm, kv_rows, thread_id)
    else:
        if thread_id < UInt32(FA_NUM_CROUTON_HVX):
            comptime for rep in range(FA_CONVERT_REPLICATION):
                var eff_tid = Int32(Int(thread_id) + rep * FA_NUM_CROUTON_HVX)
                _ = hmx_cm_matmul_rhs_to_crouton_16b(
                    K_cr,
                    K_rm,
                    Pointer(to=k_wt).unsafe_bitcast[UInt8](),
                    eff_tid,
                )
                _ = hmx_rm_matmul_rhs_to_crouton_16b(
                    V_cr,
                    V_rm,
                    Pointer(to=v_wt).unsafe_bitcast[UInt8](),
                    eff_tid,
                )

    _fa_bar[num_hvx](thread_id)

    comptime if instrumented:
        if thread_id == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 2)[] = read_cycle_counter()

    if is_dma:
        var next_kvi = kvi + KV_PREFETCH_STAGES
        if next_kvi < num_kv_tiles:
            # Decoupled ring: next-DMA target is next_kvi's
            # slot, NOT iter K's own stage. With
            # KV_RING_STAGES=4 and KV_PREFETCH_STAGES=2,
            # next_stage = (K+2) % 4 which differs from
            # stage = K % 4 -- the DMA lands in a slot HVX
            # has released and iter K+PREFETCH has not yet
            # touched.
            var next_stage = next_kvi % KV_RING_STAGES
            var next_start = next_kvi * _BN
            var next_rows = _BN
            if next_start + next_rows > kv_len:
                next_rows = kv_len - next_start
            if next_rows > 0:
                var k_dst_n = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[next_stage]
                )
                var v_dst_n = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[next_stage]
                )
                var k_src_n = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                    k_head_ddr.unsafe_bitcast[UInt8](),
                    paged_meta.k_base_off_bytes,
                    next_start,
                    kv_row_stride_elems,
                    paged_meta,
                )
                var v_src_n = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                    v_head_ddr.unsafe_bitcast[UInt8](),
                    paged_meta.v_base_off_bytes,
                    next_start,
                    kv_row_stride_elems,
                    paged_meta,
                )
                K_handles[next_stage] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    k_src_n,
                    k_dst_n,
                    UInt32(next_rows),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(kv_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )
                V_handles[next_stage] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    v_src_n,
                    v_dst_n,
                    UInt32(next_rows),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(kv_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )


@inline(.always)
def _epilogue[
    dtype: DType,
    //,
    head_dim: Int,
    o_row_stride_elems: Int,
    _BN: Int,
    N_Q: Int,
    kv_pre_converted: Bool,
    num_hvx: Int = FA_NUM_HVX,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    q_tile_start_arr: Array[Int, N_Q],
    q_rows_arr: Array[Int, N_Q],
    num_kv_tiles: Int,
    V_cr_addr: Array[Int, KV_RING_STAGES],
    V_cr_bulk_addr: Int,
    thread_id: UInt32,
    is_hmx: Bool,
    is_hvx: Bool,
    is_dma: Bool,
    pv_dims: HMXMatmulDims,
):
    """Post-main-loop epilogue: last-kvi P.V + deferred rescale, final add,
    normalize, and DMA write-out of O.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = num_hvx
    comptime rows_per_hvx = BM // num_hvx_threads
    comptime d_col_vecs = D // hvx_w
    comptime KV_CR_TILE_BYTES = _BN * D * DT_BYTES
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    comptime ACC = FA_O_ACC_DTYPE
    if num_kv_tiles > 0:
        var last_kvi = num_kv_tiles - 1
        var last_sp_stage = last_kvi % SP_STAGES
        var V_cr_last: Pointer[UInt8, MutUnsafeAnyOrigin]
        comptime if kv_pre_converted:
            V_cr_last = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_bulk_addr + last_kvi * KV_CR_TILE_BYTES
            )
        else:
            var last_kv_stage = last_kvi % KV_RING_STAGES
            V_cr_last = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_addr[last_kv_stage]
            )

        # Last kvi's deferred rescale lands here (the in-loop site only
        # catches up to kvi-1). Must run before the HMX P·V below since
        # that writes a fresh slot. Skip on num_kv_tiles=1 (nothing to fold).
        if num_kv_tiles >= 2:

            @__llvm_metadata(`llvm.hexagon_hvx`)
            def _hvx_fold_pv() {ref q_ctx, imm}:
                comptime for q in range(N_Q):
                    var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=q_ctx[q].O_acc_cr
                    )
                    var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=q_ctx[q].PV_cr
                    )
                    var corr_q = q_ctx[q].corr
                    comptime pairs_per_thread = rows_per_hvx // 2
                    var p0 = Int(thread_id) * pairs_per_thread
                    var p1 = p0 + pairs_per_thread
                    var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
                    # PV[last-1] sits at slot (num_kv_tiles - 2) % PV_STAGES.
                    var ep_pv_slot = (num_kv_tiles - 2) % PV_STAGES
                    var pv_p = (
                        PV_cr_q.unsafe_offset(ep_pv_slot * PV_SLOT_BYTES)
                    ).unsafe_bitcast[Scalar[dtype]]()
                    var one = _o_acc_one[dtype]()
                    for sp in range(p0, p1):
                        var c_ev = SIMD[ACC, hvx_w](
                            corr_q.unsafe_offset(2 * sp)[].cast[ACC]()
                        )
                        var c_od = SIMD[ACC, hvx_w](
                            corr_q.unsafe_offset(2 * sp + 1)[].cast[ACC]()
                        )
                        comptime for cv in range(d_col_vecs):
                            var pair_off = _crouton_pair_offset[D](2 * sp, cv)
                            var sum_pair = _o_acc_add_pv(
                                o_acc_p.unsafe_load[
                                    width=64, alignment=HVX_VECTOR_SIZE
                                ](pair_off),
                                pv_p.unsafe_load[width=64](pair_off),
                                one,
                            )
                            o_acc_p.unsafe_store[
                                width=64, alignment=HVX_VECTOR_SIZE
                            ](
                                pair_off,
                                _o_acc_scale_rows(sum_pair, c_ev, c_od),
                            )

            if is_hvx:
                _hvx_fold_pv()
            _fa_bar[num_hvx](thread_id)

        if is_hmx:
            # Epilogue HMX-PV writes PV[last_kvi] into the (last_kvi)-th slot
            # of the PV_cr ring, reading P_addr[last_kvi % SP_STAGES].
            _mma_pv[head_dim, N_Q](
                q_ctx,
                last_sp_stage,
                last_kvi % PV_STAGES,
                V_cr_last,
                pv_dims,
            )
        _fa_bar[num_hvx](thread_id)

        @__llvm_metadata(`llvm.hexagon_hvx`)
        def _hvx_final_add() {ref q_ctx, imm}:
            # Pair-batched final add (no per-row correction needed for the
            # last kvi). One width=64 RMW per (pair, col_vec) instead of
            # two single-row RMW round-trips through load/store_crouton_row_vec.
            comptime for q in range(N_Q):
                var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].O_acc_cr
                )
                var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].PV_cr
                )
                comptime pairs_per_thread = rows_per_hvx // 2
                var p0 = Int(thread_id) * pairs_per_thread
                var p1 = p0 + pairs_per_thread
                var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
                # PV[last_kvi] was just written by the epilogue HMX-PV above.
                var ep_pv_read_slot = last_kvi % PV_STAGES
                var pv_p = (
                    PV_cr_q.unsafe_offset(ep_pv_read_slot * PV_SLOT_BYTES)
                ).unsafe_bitcast[Scalar[dtype]]()
                var one = _o_acc_one[dtype]()
                for sp in range(p0, p1):
                    comptime for cv in range(d_col_vecs):
                        var pair_off = _crouton_pair_offset[D](2 * sp, cv)
                        o_acc_p.unsafe_store[
                            width=64, alignment=HVX_VECTOR_SIZE
                        ](
                            pair_off,
                            _o_acc_add_pv(
                                o_acc_p.unsafe_load[
                                    width=64, alignment=HVX_VECTOR_SIZE
                                ](pair_off),
                                pv_p.unsafe_load[width=64](pair_off),
                                one,
                            ),
                        )

        if is_hvx:
            _hvx_final_add()
        _fa_bar[num_hvx](thread_id)

    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_normalize() {ref q_ctx, imm}:
        comptime for q in range(N_Q):
            var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].O_acc_cr
            )
            var O_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].O_rm
            )
            var rs_q = q_ctx[q].rs
            var rpt = rows_per_hvx
            var r0 = Int(thread_id) * rpt
            var r1 = r0 + rpt
            var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
            var o_rm_p = O_rm_q.unsafe_bitcast[Scalar[dtype]]()
            for r in range(r0, r1):
                var s_sum = rs_q.unsafe_offset(r)[].sum[0]
                var inv = Scalar[FA_STATE_DTYPE](1) / s_sum
                var inv_vec = SIMD[ACC, hvx_w](inv.cast[ACC]())
                comptime for cv in range(d_col_vecs):
                    var vv = o_acc_p.unsafe_load[
                        width=hvx_w, alignment=HVX_VECTOR_SIZE
                    ](_o_acc_row_offset[D](r, cv))
                    var out = vv * inv_vec
                    o_rm_p.unsafe_store[width=hvx_w](
                        r * D + cv * hvx_w, out.cast[dtype]()
                    )

    if is_hvx:
        _hvx_normalize()
    _fa_bar[num_hvx](thread_id)

    if is_dma:
        comptime for q in range(N_Q):
            var qs = q_tile_start_arr[q]
            var qr = q_rows_arr[q]
            if qr > 0:
                var O_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].O_rm
                )
                var ho = DMAOps.submit_2d_unsafe(
                    thread_id,
                    O_rm_q,
                    (
                        q_ctx[q].out_head_ddr.unsafe_offset(
                            qs * o_row_stride_elems
                        )
                    ).unsafe_bitcast[UInt8](),
                    UInt32(qr),
                    UInt32(D * DT_BYTES),
                    UInt32(o_row_stride_elems * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    True,
                    0,
                )
                _ = qshim_udma_wait(ho)
    _fa_bar[num_hvx](thread_id)


def _fa_per_tile_body[
    dtype: DType,
    //,
    head_dim: Int,
    q_row_stride_elems: Int,
    kv_row_stride_elems: Int,
    o_row_stride_elems: Int,
    local_window: Int = 0,
    causal: Bool = True,
    paged: Bool = False,
    kv_pre_converted: Bool = False,
    instrumented: Bool = False,
    interleaved_softmax: Bool = False,
    lazy_rescale_threshold: Float32 = 0.0,
    N_Q: Int = 1,
    _BN: Int = BN,
    num_hvx: Int = FA_NUM_HVX,
](
    # Per-Q state bundled into FAPerQContext slots, one per Q-tile. N_Q=1 is
    # the single-Q path; N_Q>1 processes N_Q Q-tiles sharing the same K/V,
    # each per-Q op wrapped in `comptime for q in range(N_Q)`.
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    k_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
    K_rm_addr: Array[Int, KV_RING_STAGES],
    K_cr_addr: Array[Int, KV_RING_STAGES],
    V_rm_addr: Array[Int, KV_RING_STAGES],
    V_cr_addr: Array[Int, KV_RING_STAGES],
    q_flat: QAicHMXDims,
    qk_dims: HMXMatmulDims,
    pv_dims: HMXMatmulDims,
    thread_id: UInt32,
    is_hmx: Bool,
    is_dma: Bool,
    is_hvx: Bool,
    scale: Scalar[dtype],
    paged_meta: PagedTileMeta = PagedTileMeta(),
    K_cr_bulk_addr: Int = 0,
    V_cr_bulk_addr: Int = 0,
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    # Per-Q state lives in q_ctx[q]. The body wraps each per-Q operation
    # in `comptime for q in range(N_Q):` so it processes N_Q Q-tiles
    # sharing the same K/V per kvi. At N_Q=1 (default) every loop unrolls
    # to a single instance.

    # kv_pre_converted=True: caller has already populated K_cr_bulk_addr /
    # V_cr_bulk_addr via _fa_bulk_load_and_convert_kv. The body skips its
    # tile-path K/V DMA + zero-pad + crouton convert + next-tile-submit and
    # reads K_cr / V_cr from the bulk arrays at `kvi * _BN * D * DT_BYTES`
    # offsets. Default False preserves the existing tile path.
    comptime D = head_dim
    comptime State = OnlineState[FA_STATE_DTYPE, 1]
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = num_hvx
    comptime assert (
        BM % (2 * num_hvx) == 0 and _BN % num_hvx == 0
    ), "every HVX thread needs whole row pairs of Q and whole K/V rows"
    comptime rows_per_hvx = BM // num_hvx_threads
    comptime num_col_vecs = _BN // hvx_w
    comptime d_col_vecs = D // hvx_w
    comptime mask_val = min_or_neg_inf[dtype]()
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    # PV_cr ring slot size (BM x D crouton). Caller allocates the buffer at
    # PV_STAGES * PV_SLOT_BYTES; the body indexes per-iter slots in-line.
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    comptime ACC = FA_O_ACC_DTYPE
    comptime softmax_lazy_rescale_threshold = (
        lazy_rescale_threshold if causal else 0.0
    )

    # Per-Q tile coords / row counts. q_rows_arr[q] and q_global_base_arr[q]
    # vary across the Q-tiles when N_Q>1; with N_Q=1 these are single-element
    # arrays equivalent to today's scalars.
    var q_tile_start_arr = Array[Int, N_Q](fill=Int(0))
    var q_rows_arr = Array[Int, N_Q](fill=Int(0))
    var q_global_base_arr = Array[Int, N_Q](fill=Int(0))
    comptime for q in range(N_Q):
        var t_q = q_ctx[q].t
        var qs = t_q * BM
        var qr = BM
        if qs + qr > q_len:
            qr = q_len - qs
        q_tile_start_arr[q] = qs
        q_rows_arr[q] = qr
        q_global_base_arr[q] = current_t + qs

    # Shared KV-tile loop count: take max across q of each q's required
    # num_kv_tiles. Q-tiles with smaller t finish their useful work earlier
    # but the loop still has to run for the largest q. Their softmax mask
    # forces P = 0 for kv tiles beyond their causal range so they don't
    # contribute to O_acc.
    var num_kv_tiles = 0
    comptime if not causal:
        num_kv_tiles = ceildiv(kv_len, _BN)
    else:
        comptime for q in range(N_Q):
            var max_q_global_in_tile_q = (
                q_global_base_arr[q] + q_rows_arr[q] - 1
            )
            var max_kv_global_q = max_q_global_in_tile_q
            if kv_len - 1 < max_kv_global_q:
                max_kv_global_q = kv_len - 1
            var last_kv_tile_inclusive_q = max_kv_global_q // _BN
            var nkv_q = last_kv_tile_inclusive_q + 1
            if nkv_q > num_kv_tiles:
                num_kv_tiles = nkv_q
    if num_kv_tiles > ceildiv(kv_len, _BN):
        num_kv_tiles = ceildiv(kv_len, _BN)

    if is_dma:
        comptime for q in range(N_Q):
            var qs = q_tile_start_arr[q]
            var qr = q_rows_arr[q]
            if qr > 0:
                var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].Q_rm
                )
                var hq = DMAOps.submit_2d_unsafe(
                    thread_id,
                    (
                        q_ctx[q].q_head_ddr.unsafe_offset(
                            qs * q_row_stride_elems
                        )
                    ).unsafe_bitcast[UInt8](),
                    Q_rm_q,
                    UInt32(qr),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(q_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )
                _ = qshim_udma_wait(hq)
    _fa_bar[num_hvx](thread_id)

    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_zp_q() {ref q_ctx, var thread_id, ref q_rows_arr}:
        comptime for q in range(N_Q):
            var qr = q_rows_arr[q]
            if qr < BM:
                var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].Q_rm
                )
                var rpt = rows_per_hvx
                var r0 = Int(thread_id) * rpt
                var r1 = r0 + rpt
                var zero_vec = SIMD[dtype, hvx_w](0)
                var q_rm_p = Q_rm_q.unsafe_bitcast[Scalar[dtype]]()
                for r in range(r0, r1):
                    if r >= qr:
                        comptime for cv in range(d_col_vecs):
                            q_rm_p.unsafe_store[width=hvx_w](
                                r * D + cv * hvx_w, zero_vec
                            )

    if is_hvx:
        _hvx_zp_q()
    _fa_bar[num_hvx](thread_id)

    comptime if D == 96 or D == 128:
        if thread_id < UInt32(num_hvx):
            comptime for q in range(N_Q):
                var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].Q_rm
                )
                var Q_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].Q_cr
                )
                _q_rm_to_crouton[dtype, D, BM, num_hvx](
                    Q_cr_q, Q_rm_q, q_rows_arr[q], thread_id
                )
    else:
        if thread_id < UInt32(FA_NUM_CROUTON_HVX):
            comptime for rep in range(FA_CONVERT_REPLICATION):
                var eff_tid = Int32(Int(thread_id) + rep * FA_NUM_CROUTON_HVX)
                comptime for q in range(N_Q):
                    var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=q_ctx[q].Q_rm
                    )
                    var Q_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=q_ctx[q].Q_cr
                    )
                    _ = hmx_rm_matmul_lhs_to_crouton_16b(
                        Q_cr_q,
                        Q_rm_q,
                        Pointer(to=qk_dims.lhs_crouton).unsafe_bitcast[UInt8](),
                        Pointer(to=q_flat).unsafe_bitcast[UInt8](),
                        eff_tid,
                    )
    _fa_bar[num_hvx](thread_id)

    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_init_acc() {ref q_ctx, var thread_id}:
        comptime for q in range(N_Q):
            var rs_q = q_ctx[q].rs
            var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].O_acc_cr
            )
            var rpt = rows_per_hvx
            var r0 = Int(thread_id) * rpt
            var r1 = r0 + rpt
            for r in range(r0, r1):
                rs_q.unsafe_offset(r)[] = State()
            var zero_vec = SIMD[ACC, hvx_w](0)
            var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
            for r in range(r0, r1):
                comptime for cv in range(d_col_vecs):
                    store_crouton_row_vec[ACC, BM, D](o_acc_p, r, cv, zero_vec)

    if is_hvx:
        _hvx_init_acc()
    _fa_bar[num_hvx](thread_id)

    var sm = FAOnlineSoftmax[
        dtype,
        BM,
        _BN,
        num_hvx,
        local_window,
        softmax_lazy_rescale_threshold,
        causal,
    ]()

    var K_handles = Array[UInt32, KV_RING_STAGES](fill=UInt32(0))
    var V_handles = Array[UInt32, KV_RING_STAGES](fill=UInt32(0))
    comptime if not kv_pre_converted:
        if is_dma:
            var n_prefetch = num_kv_tiles
            if n_prefetch > KV_PREFETCH_STAGES:
                n_prefetch = KV_PREFETCH_STAGES
            for pi in range(n_prefetch):
                var pi_start = pi * _BN
                var pi_rows = _BN
                if pi_start + pi_rows > kv_len:
                    pi_rows = kv_len - pi_start
                if pi_rows <= 0:
                    continue
                var k_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[pi]
                )
                var v_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[pi]
                )
                var k_src = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                    k_head_ddr.unsafe_bitcast[UInt8](),
                    paged_meta.k_base_off_bytes,
                    pi_start,
                    kv_row_stride_elems,
                    paged_meta,
                )
                var v_src = _kv_dma_src[paged, elem_bytes=DT_BYTES](
                    v_head_ddr.unsafe_bitcast[UInt8](),
                    paged_meta.v_base_off_bytes,
                    pi_start,
                    kv_row_stride_elems,
                    paged_meta,
                )
                K_handles[pi] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    k_src,
                    k_dst_b,
                    UInt32(pi_rows),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(kv_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )
                V_handles[pi] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    v_src,
                    v_dst_b,
                    UInt32(pi_rows),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(kv_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )

    comptime KV_CR_TILE_BYTES = _BN * D * DT_BYTES
    # tile_ts_buf layout per kvi (8 slots reserved, stamped by T0 only):
    #   0: top of kvi body
    #   1: after DMA wait sync          (tile path only; sentinel in bulk)
    #   2: after K/V crouton convert    (tile path only; sentinel in bulk)
    #   3: after Q·K^T sync
    #   4: after softmax + P_prev·V_prev sync
    #   5: end of kvi body
    #   6: HVX-T0 local stamp just after softmax done (no sync) —
    #      diff vs slot 4 = pv_wait

    for kvi in range(num_kv_tiles):
        var kv_tile_start = kvi * _BN
        var kv_rows = _BN
        if kv_tile_start + kv_rows > kv_len:
            kv_rows = kv_len - kv_tile_start

        comptime if instrumented:
            if thread_id == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 0)[] = read_cycle_counter()

        var stage = kvi % KV_RING_STAGES
        var K_cr: Pointer[UInt8, MutUnsafeAnyOrigin]
        var V_cr: Pointer[UInt8, MutUnsafeAnyOrigin]
        comptime if kv_pre_converted:
            K_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_cr_bulk_addr + kvi * KV_CR_TILE_BYTES
            )
            V_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_bulk_addr + kvi * KV_CR_TILE_BYTES
            )
        else:
            var K_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_addr[stage]
            )
            var V_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_addr[stage]
            )
            K_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_cr_addr[stage]
            )
            V_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_addr[stage]
            )

            _load[
                head_dim,
                kv_row_stride_elems,
                _BN,
                paged,
                instrumented,
                num_hvx=num_hvx,
            ](
                K_rm,
                V_rm,
                K_cr,
                V_cr,
                K_rm_addr,
                V_rm_addr,
                K_handles,
                V_handles,
                k_head_ddr,
                v_head_ddr,
                stage,
                kvi,
                kv_rows,
                kv_len,
                num_kv_tiles,
                thread_id,
                is_dma,
                is_hvx,
                qk_dims.weight,
                pv_dims.weight,
                paged_meta,
                tile_ts_buf,
            )

        var sp_stage = kvi % SP_STAGES

        # Deferred Phase-C: O_acc = (O_acc + PV[kvi-2]) * corr[kvi-1].
        # Run here so it overlaps HMX Q·K^T (HVX would otherwise be idle).
        # PV_cr and corr still hold the prior kvi's values until overwritten
        # below.
        # Skip on kvi=1 (kvi=0 has no P_prev·V_prev, so PV_cr is undefined).
        @__llvm_metadata(`llvm.hexagon_hvx`)
        def _hvx_phase_c() {ref q_ctx, var thread_id, var kvi}:
            # Two rows per iter via raw width=64 on the crouton spatial-pair;
            # each half of the fp32 accumulator pair is one row (see
            # `FA_O_ACC_DTYPE`), scaled by its own corr.
            comptime for q in range(N_Q):
                var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].O_acc_cr
                )
                var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].PV_cr
                )
                var corr_q = q_ctx[q].corr
                comptime pairs_per_thread = rows_per_hvx // 2
                var p0 = Int(thread_id) * pairs_per_thread
                var p1 = p0 + pairs_per_thread
                var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
                # PV[kvi-2] was written by HMX-PV at iter kvi-1 into slot
                # (kvi-2) % PV_STAGES.
                var pv_read_slot = (kvi - 2) % PV_STAGES
                var pv_p = (
                    PV_cr_q.unsafe_offset(pv_read_slot * PV_SLOT_BYTES)
                ).unsafe_bitcast[Scalar[dtype]]()
                var one = _o_acc_one[dtype]()
                for sp in range(p0, p1):
                    var c_ev = SIMD[ACC, hvx_w](
                        corr_q.unsafe_offset(2 * sp)[].cast[ACC]()
                    )
                    var c_od = SIMD[ACC, hvx_w](
                        corr_q.unsafe_offset(2 * sp + 1)[].cast[ACC]()
                    )
                    comptime for cv in range(d_col_vecs):
                        var pair_off = _crouton_pair_offset[D](2 * sp, cv)
                        var sum_pair = _o_acc_add_pv(
                            o_acc_p.unsafe_load[
                                width=64, alignment=HVX_VECTOR_SIZE
                            ](pair_off),
                            pv_p.unsafe_load[width=64](pair_off),
                            one,
                        )
                        o_acc_p.unsafe_store[
                            width=64, alignment=HVX_VECTOR_SIZE
                        ](pair_off, _o_acc_scale_rows(sum_pair, c_ev, c_od))

        if is_hvx and kvi > 1:
            _hvx_phase_c()
        if is_hmx:
            _mma_qk[N_Q](
                q_ctx,
                sp_stage,
                K_cr,
                qk_dims,
            )
        _fa_bar[num_hvx](thread_id)

        comptime if instrumented:
            if thread_id == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 3)[] = read_cycle_counter()

        var prev_sp_stage_var = (kvi - 1) % SP_STAGES
        var V_cr_prev: Pointer[UInt8, MutUnsafeAnyOrigin]
        comptime if kv_pre_converted:
            V_cr_prev = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_bulk_addr
                + (kvi - 1) * KV_CR_TILE_BYTES
            )
        else:
            var prev_kv_stage_var = (kvi - 1) % KV_RING_STAGES
            V_cr_prev = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_addr[prev_kv_stage_var]
            )

        if is_hmx and kvi > 0:
            # T4-side stamps around the HMX PV call. Slot 8 = before PV,
            # slot 9 = after PV (issue done). Diff measures the raw HMX
            # dispatch duration on T4's PCYCLE; sync at slot 4 vs slot 9
            # also exposes any HMX trailing-latency between issue-done and
            # cross-thread sync visible.
            comptime if instrumented:
                tile_ts_buf.unsafe_offset(kvi * 16 + 8)[] = read_cycle_counter()
            # HMX-PV at iter kvi computes PV[kvi-1] into the (kvi-1)-th slot
            # of the PV_cr ring, reading P_addr[(kvi-1) % SP_STAGES].
            _mma_pv[head_dim, N_Q](
                q_ctx,
                prev_sp_stage_var,
                (kvi - 1) % PV_STAGES,
                V_cr_prev,
                pv_dims,
            )
            comptime if instrumented:
                tile_ts_buf.unsafe_offset(kvi * 16 + 9)[] = read_cycle_counter()

        @__llvm_metadata(`llvm.hexagon_hvx`)
        @__allow_legacy_any_origin_fields
        def _hvx_softmax() {
            ref q_ctx,
            ref sm,
            var sp_stage,
            var thread_id,
            var scale,
            var kv_len,
            var kv_tile_start,
            var kvi,
            ref q_global_base_arr,
            ref q_rows_arr,
            var tile_ts_buf,
        }:
            _softmax[
                N_Q,
                _BN,
                local_window,
                softmax_lazy_rescale_threshold,
                causal,
                instrumented,
                interleaved_softmax,
                num_hvx=num_hvx,
            ](
                q_ctx,
                sm,
                sp_stage,
                thread_id,
                scale,
                kv_len,
                kv_tile_start,
                kvi,
                q_global_base_arr,
                q_rows_arr,
                tile_ts_buf,
            )

        if is_hvx:
            _hvx_softmax()
        _fa_bar[num_hvx](thread_id)

        comptime if instrumented:
            if thread_id == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 4)[] = read_cycle_counter()

        # Phase C (O_acc update) is deferred to the top of the next kvi
        # iteration, where it overlaps HMX Q·K^T (HVX would otherwise be
        # idle); the final deferred update runs in the epilogue below.
        # The slot-5 stamp marks "end of kvi body" (identical to slot 4
        # since Phase C is deferred out of the body).
        comptime if instrumented:
            if thread_id == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 5)[] = read_cycle_counter()

    _epilogue[
        head_dim,
        o_row_stride_elems,
        _BN,
        N_Q,
        kv_pre_converted,
        num_hvx=num_hvx,
    ](
        q_ctx,
        q_tile_start_arr,
        q_rows_arr,
        num_kv_tiles,
        V_cr_addr,
        V_cr_bulk_addr,
        thread_id,
        is_hmx,
        is_hvx,
        is_dma,
        pv_dims,
    )
