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
from std.math import ceildiv, iota
from std.memory import bitcast
from std.sys import masked_store
from std.sys.intrinsics import llvm_intrinsic
from qaic_max.target import HVX_VECTOR_SIZE, num_hvx_threads
from qaic_max.dma import DMAOps, DMAPointer, UINT16_MAX_U32
from qaic_max.qshim import (
    QShim2DUdmaDescAttrs,
    qshim_2d_udma_submit,
    qshim_udma_wait,
)
from qaic_max.hmx import (
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
    HMXMatmulDims,
    hmx_crouton_matmul_16b,
    hmx_matmul_bias_init_16b,
)
from ..tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_matmul_crouton_to_rm_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from ..tile.batch_crouton import BATCH_CROUTON_ROWS
from .matmul_smem_alloc import (
    MatmulGenericVtcm,
    _A_CHUNK_ROWS,
)
from qaic_max.sync import sync_threads
from ..mxfp4 import (
    MXFP4_NUM_BYTES_PER_CHUNK,
    MXFP4_NUM_ELEMENTS_PER_CHUNK,
    decompress_mxfp4_chunk_to_fp16_kernel,
    get_compressed_k_d32_size as get_compressed_mxfp4_k_d32_size,
)
from ..mxfp6 import (
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
    MXFP6_NUM_BYTES_PER_CHUNK,
    decompress_mxfp6_chunk_to_fp16_kernel,
    get_compressed_k_d32_size,
    get_compressed_tensor_size,
)
from ..mxfp8 import (
    MXFP8_NUM_BYTES_PER_CHUNK,
    decompress_mxfp8_chunk_to_fp16_kernel,
    get_compressed_k_d32_size as get_compressed_mxfp8_k_d32_size,
)

# HVX thread count; strided HVX work below is split this many ways.
comptime NUM_HVX: Int = num_hvx_threads()
# At most 4 HVX threads call the crouton converters; the shard id they
# partition by still runs over all `NUM_HVX` shards. Where the arch has more
# HVX threads than that cap (dragonfly 8-HVX target), the first
# `NUM_CROUTON_HVX` threads each replay the call `CONVERT_REPLICATION`
# times with shard ids t, t + NUM_CROUTON_HVX, ... — the same pattern
# `_mha_per_tile.mojo` uses (`FA_NUM_CROUTON_HVX` /
# `FA_CONVERT_REPLICATION`). On the 4-HVX arch this is the identity
# (cap == NUM_HVX, replication == 1).
# TODO(dragonfly): the Mojo converters have no caller limit; lift this cap once a
# v81 device can run the kernels.
comptime NUM_CROUTON_HVX: Int = min(NUM_HVX, 4)
comptime CONVERT_REPLICATION: Int = NUM_HVX // NUM_CROUTON_HVX


@inline(.always)
def _dma_b[
    b_transposed: Bool,
    b_packed: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp6_fixed_grid: Bool = False,
    b_mxfp4: Bool = False,
    b_mxfp8: Bool = False,
    b_packed_2d_dma: Bool = False,
](
    is_hmx: Bool,
    thread_id: UInt32,
    B_dev: DMAPointer[UInt8, _],
    pc: Int,
    jc: Int,
    kc: Int,
    nc: Int,
    K_real: Int,
    N_real: Int,
    dst: MutPointer[UInt8, _],
    num_n_tiles: Int = 0,
) -> UInt32:
    """Async DMA of B tile (k-tile pc, n-tile jc) from DDR → dst.

    b_packed=False, b_mxfp6=False: 2D strided read of the raw B tile (row-major
    K×N, or N×K when b_transposed) — the caller later croutonizes dst.
    b_packed=True: B_dev is a tile-major crouton grid (fixed KC×NC tiles ordered
    (p, j)); linear-copy the (pc, jc) crouton tile straight into dst, ready for
    HMX. `num_n_tiles` is the total N-tile count (grid stride). With
    `b_packed_2d_dma`, the tile is read as equal rows that fit one native 2-D
    descriptor, not as one row that `submit_2d` splits into a linear
    descriptor per 64 KiB.
    b_mxfp6=True, b_mxfp6_fixed_grid=False (per-tile mini-tensor scheme,
    `test_matmul_mxfp6.mojo`'s own fixture format): B_dev is a tile-major grid
    of the SAME (p, j) tiles, each one independently MXFP6-compressed (per
    `qaic.mxfp6`, treating the tile's own KC×NC crouton bytes as a
    self-contained "D32 weights" mini-tensor with N=nc, K=kc — valid because
    every MX scale block is local to one 32×32 crouton micro-tile, and kc/nc
    are always HMX-tile (32) multiples, so a block never straddles a tile
    boundary). Linear-copy the (pc, jc) compressed tile into dst; the caller
    decompresses it with `_decompress_mxfp6_b_tile_generic` before feeding
    HMX. Non-DMA threads return 0.
    b_mxfp6=True, b_mxfp6_fixed_grid=True (real Gemma4-31B checkpoint grid,
    `matmul.mxfp6`'s only producer — see below): B_dev is instead the
    FIXED, M-independent (row-tile, K-chunk) grid
    `convert_fp16_to_crouton_to_mxfp6.py`'s `pack_caller_packed_crouton`
    writes (checkpoint layout v5, verbatim from bvonhofe/mxfp6) — keyed on
    the tensor's REAL (N_real, K_real), never on this matmul's own
    (kc, nc) tile choice (`get_matmul_params_generic`, a function of runtime
    M). This branch maps the (pc, jc) TILE INDICES onto that fixed grid's
    real (row-tile, chunk) coordinates before addressing `B_dev`, landing a
    buffer BYTE-IDENTICAL in shape to the per-tile scheme's own DMA output
    for the same (kc, nc) (see the branch below for the derivation) — so
    `_decompress_mxfp6_b_tile_generic` (unchanged) decodes it exactly the
    same way. A caller whose own `K_real` is not an exact multiple of `kc`
    (a ragged last k-tile) gets its real, in-bounds chunk count only — the
    destination's own trailing pad chunks stay un-DMA'd for the caller to
    zero.
    b_mxfp4=True (requires b_mxfp6_fixed_grid=True): the same fixed
    (row-tile, K-chunk) grid at MXFP4's width — `qaic.mxfp4`'s layout
    contract (the MiniMax-M3.1-Flash experts' format). Both formats share
    the 4096-element / 128-scale chunk geometry, so the addressing below is
    identical and only the chunk byte stride differs (2176 vs 3200).
    b_mxfp8=True (requires b_mxfp6_fixed_grid=True): the same fixed grid at
    MXFP8's width — `qaic.mxfp8`'s layout contract (the M3.1 linears'
    format), 4224 bytes per chunk over the same geometry. Only one of
    b_mxfp4/b_mxfp8 may be set (with b_mxfp6, they name three different
    on-disk formats over one addressing scheme).
    """
    if not is_hmx:
        return 0
    comptime if b_mxfp6 or b_mxfp4 or b_mxfp8:
        comptime assert not (
            b_mxfp8 and (b_mxfp6 or b_mxfp4)
        ), "b_mxfp8 names a different on-disk format than b_mxfp6/b_mxfp4"
        comptime if b_mxfp6_fixed_grid:
            # One 32-row TILE's compressed bytes span its FULL K_real
            # extent, chunked every `CHUNK_K` (128) K-elements. This
            # (pc, jc) macro-tile's `[pc*kc, pc*kc+kc)` K-window is,
            # for every row-tile it spans, a whole number of CONTIGUOUS
            # chunks (`chunks_per_window`) at a fixed byte offset within
            # that tile's own compressed stream (chunks within one tile
            # are stored back-to-back); the `nc // 32` row-tiles this
            # macro-tile's NC columns span are then strided by the tile's
            # full `tile_k_bytes` (its whole-K compressed size) — one 2D
            # DMA covers the entire (row-tile × chunk-window) block.
            #
            # The resulting `dst` layout — `nc // 32` contiguous
            # `chunks_per_window * CHUNK_BYTES`-byte groups — is
            # BYTE-IDENTICAL to what the per-tile scheme's own DMA
            # produces for this (kc, nc) whenever `kc` is chunk-aligned
            # (`get_compressed_k_d32_size(nc, kc)` reduces to exactly
            # `ceildiv(kc, 128) * CHUNK_BYTES` in that case), so
            # `_decompress_mxfp6_b_tile_generic` needs no changes at all.
            #
            # SCOPE: `pc * kc` must be chunk(128)-aligned — true for every
            # real Gemma4-31B (KC, pc) this effort has measured (KC is
            # always a multiple of 128 for every dense-matmul shape
            # `get_matmul_params_generic` resolves at the small-M shapes
            # this op reaches), mirroring the equivalent scope note on the
            # validated reference this was ported from
            # (`_upcast_mxfp6_crouton_to_fp16`,
            # tanvir/matmul_mxfp6_enable's matmul_universal_impl_mxfp6.mojo)
            # — not structurally guaranteed by `get_matmul_params_generic`
            # alone.
            comptime CHUNK_K: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK // 32
            comptime CHUNK_BYTES: Int = (
                MXFP4_NUM_BYTES_PER_CHUNK if b_mxfp4 else MXFP8_NUM_BYTES_PER_CHUNK if b_mxfp8 else MXFP6_NUM_BYTES_PER_CHUNK
            )
            var k_start = pc * kc
            # `assert_mode="safe"` (rather than the default "none", which is
            # only compiled in under an explicit `-D ASSERT=all` build): this
            # precondition must fail loudly in a normal build too, not just a
            # debug one — a violation silently corrupts the matmul's output
            # (reads the wrong byte range for this K-tile) instead of
            # crashing. `get_matmul_params_generic[mxfp6_fixed_grid=True]`
            # now guarantees this holds for every caller that sets
            # `b_mxfp6_fixed_grid=True`; this assert is the safety net for
            # any future caller that doesn't route KC selection through it.
            debug_assert[assert_mode="safe"](
                k_start % CHUNK_K == 0,
                (
                    "b_mxfp6_fixed_grid: k-tile start (pc*kc) must be"
                    " chunk(128)-aligned"
                ),
            )
            var chunks_per_window = ceildiv(kc, CHUNK_K)
            var chunk_lo = k_start // CHUNK_K
            var chunks_per_tile = ceildiv(K_real, CHUNK_K)
            var tile_k_bytes = chunks_per_tile * CHUNK_BYTES
            var row_tile_lo = (jc * nc) // 32
            var num_row_tiles = nc // 32
            var real_row_tiles = ceildiv(N_real, 32) - row_tile_lo
            if num_row_tiles > real_row_tiles:
                num_row_tiles = real_row_tiles
            var window_bytes = UInt32(chunks_per_window * CHUNK_BYTES)
            # Real-K clamp: a caller with a ragged (non-`K_real`-divisor)
            # `KC1` issues its LAST k-tile with `kc` still
            # the nominal, wider width -- `chunks_per_window` chunks past
            # `chunk_lo` can then run past `chunks_per_tile`, off this
            # row-tile's own compressed stream and into the next one's (or,
            # for the tensor's last row-tile, past its whole allocation).
            # Every caller reaching this branch before this fix always had
            # `chunk_lo + chunks_per_window <= chunks_per_tile` exactly (no
            # caller's own `K_real` had a `KC1` that didn't divide it), so
            # this clamp is a byte-identical no-op there -- `chunks_real ==
            # chunks_per_window` whenever the window already fit. Only the
            # DESTINATION stride stays at the nominal `window_bytes` (dst's
            # per-row-tile slot is sized for the nominal `kc`, unaffected);
            # the caller must zero the un-DMA'd `[chunks_real,
            # chunks_per_window)` trailing chunks before decode
            # (`_ffn_zero_fill_mxfp6_ktail`, ffn_vector.mojo) -- an all-zero
            # MXFP6 chunk decodes to exactly 0.0 (mxfp6.mojo's
            # `e2m3_to_fp16`), so the pad's dot-product contribution is 0.
            var chunks_real = chunks_per_tile - chunk_lo
            if chunks_real > chunks_per_window:
                chunks_real = chunks_per_window
            if chunks_real < 0:
                chunks_real = 0
            var read_bytes = UInt32(chunks_real * CHUNK_BYTES)
            var src_off = row_tile_lo * tile_k_bytes + chunk_lo * CHUNK_BYTES
            return DMAOps.submit_2d(
                thread_id,
                B_dev.unsafe_offset(src_off),
                dst,
                UInt32(num_row_tiles),
                read_bytes,
                window_bytes,
                UInt32(tile_k_bytes),
                0,
            )
        # The per-tile mini-tensor scheme below is MXFP6's test fixture format
        # only; neither MXFP4 nor MXFP8 has a producer for it. Guarded on the
        # flags this branch is reachable under, because the fixed-grid branch
        # above returns at runtime but its sibling still compiles when the
        # flags are set.
        comptime assert not (b_mxfp4 or b_mxfp8) or b_mxfp6_fixed_grid, (
            "b_mxfp4/b_mxfp8 read the fixed MXFP grid only"
            " (b_mxfp6_fixed_grid = True); the per-tile mini-tensor scheme is"
            " MXFP6's"
        )
        var tile_bytes = UInt32(get_compressed_tensor_size(1, nc, kc))
        var off = (pc * num_n_tiles + jc) * Int(tile_bytes)
        return DMAOps.submit_2d(
            thread_id,
            B_dev.unsafe_offset(off),
            dst,
            UInt32(1),
            tile_bytes,
            tile_bytes,
            tile_bytes,
            0,
        )
    elif b_packed:
        var tile_bytes = kc * nc * 2
        var off = (pc * num_n_tiles + jc) * tile_bytes
        var rows = 1
        var row_bytes = tile_bytes
        comptime if b_packed_2d_dma:
            # The tile is contiguous but wider than a descriptor's 16-bit width
            # field. Read as equal rows, it takes one native 2-D descriptor; as
            # one row, `submit_2d` splits it into a linear descriptor per
            # 64 KiB, and each submit holds up the HMX thread.
            while (
                row_bytes > Int(UINT16_MAX_U32)
                and row_bytes % (2 * HVX_VECTOR_SIZE) == 0
            ):
                row_bytes //= 2
                rows *= 2
        return DMAOps.submit_2d(
            thread_id,
            B_dev.unsafe_offset(off),
            dst,
            UInt32(rows),
            UInt32(row_bytes),
            UInt32(row_bytes),
            UInt32(row_bytes),
            0,
        )
    elif b_transposed:
        # B[N_real, K_real] row-major: tile starts at row jc*nc, col pc*kc.
        var jc_elt = jc * nc
        var height = nc
        if jc_elt + height > N_real:
            height = N_real - jc_elt
        # Real-K clamp: the last K-tile straddles the real/padded K boundary
        # when K_real % HMX_M != 0. B's rows are only K_real wide, so an
        # unclamped read of width `kc` would spill past this row's K_real
        # columns into the next row (row stride is K_real, not kc) — or, for
        # the tensor's trailing row, past its allocation entirely. Clamp the
        # width to the valid remainder; `_croutonize_b_tile_generic` zeroes
        # dst's [kc_valid, kc) pad lanes before the crouton shuffle.
        var kc_valid = kc
        if pc * kc + kc > K_real:
            kc_valid = K_real - pc * kc
        if kc_valid < 0:
            kc_valid = 0
        # src_stride is a raw K_real*2 that can overflow the 16-bit field.
        return DMAOps.submit_2d(
            thread_id,
            B_dev.unsafe_offset((jc_elt * K_real + pc * kc) * 2),
            dst,
            UInt32(height),
            UInt32(kc_valid * 2),
            UInt32(kc * 2),
            UInt32(K_real * 2),
            0,
        )
    else:
        # B[K_real, N_real] row-major: tile starts at row pc*kc, col jc*nc.
        # Read only the tile's real columns and real rows: a full-width read
        # of the trailing n-tile spills each row into the next K-row, and a
        # full-height read of the trailing k-tile runs past the end of B.
        # Land each row at stride `nc_lane`, the real width rounded up to
        # HMX_N, which is the caller's nc_curr: the row-major crouton
        # conversion (`hmx_rm_matmul_rhs_to_crouton_16b`) reads its source at
        # row stride y_dim = nc_curr, so a lane packed tight at a real width
        # that is not a multiple of 32 shifts every row after the first. The
        # lane's pad columns keep stale VTCM and feed only output columns
        # `_store_tile` discards; `_croutonize_b_tile_generic` zeroes its pad
        # rows, which feed the K reduction.
        # src_stride is a raw N_real*2 that can overflow the 16-bit field.
        comptime HMX_N: Int = 32
        var col_start = jc * nc
        var nc_real = min(nc, N_real - col_start)
        var nc_lane = ceildiv(nc_real, HMX_N) * HMX_N
        var kc_valid = max(min(kc, K_real - pc * kc), 0)
        return DMAOps.submit_2d(
            thread_id,
            B_dev.unsafe_offset((pc * kc * N_real + col_start) * 2),
            dst,
            UInt32(kc_valid),
            UInt32(nc_real * 2),
            UInt32(nc_lane * 2),
            UInt32(N_real * 2),
            0,
        )


@inline(.always)
def _prepack_raw_in[
    b_transposed: Bool,
](
    is_hmx: Bool,
    thread_id: UInt32,
    B_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    tile_id: Int,
    num_n_tiles: Int,
    kc: Int,
    nc: Int,
    K_real: Int,
    N_real: Int,
    lane: Pointer[UInt8, MutUnsafeAnyOrigin],
) -> UInt32:
    """Submits (no wait) the raw-B DMA for prepack tile `tile_id` into `lane`.

    Dragonfly QAIC — the raw-in half of `_prepack_b_into_scratch`'s per-tile work,
    factored out so the pipeline can prefetch tile t+1's raw-in into the pong
    lane while HVX croutonizes tile t out of the ping lane. Returns the DMA
    handle on the HMX/DMA thread (caller waits it), 0 otherwise. The read is
    the fresh path's `_dma_b`, so the lane has the layout
    `_croutonize_b_tile_generic` expects and no read runs past B_dev.
    """
    var p, j = divmod(tile_id, num_n_tiles)
    return _dma_b[b_transposed](
        is_hmx, thread_id, B_dev, p, j, kc, nc, K_real, N_real, lane
    )


@inline(.always)
def _prepack_b_into_scratch[
    b_transposed: Bool,
](
    is_hmx: Bool,
    thread_id: UInt32,
    B_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    b_scratch: Pointer[UInt8, MutUnsafeAnyOrigin],
    Bc_raw0_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    Bc_raw1_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    Bc_crouton_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    num_k_tiles: Int,
    num_n_tiles: Int,
    kc: Int,
    nc: Int,
    K_real: Int,
    N_real: Int,
    nsp_id: Int,
    num_cores: Int,
):
    """In-kernel B pre-pack (both B layouts), depth-2 raw-in pipelined.

    Round-robin croutonizes B_dev into `b_scratch`, a tile-major KC×NC crouton
    grid (tiles ordered (p, j), stride num_n_tiles) — the exact layout the
    b_packed=True `_dma_b` consumer reads. Each NSP owns the disjoint tiles
    nsp_id, nsp_id+num_cores, ... (no write-write hazard), so all active NSPs
    share the one-time conversion instead of every NSP redundantly
    re-croutonizing the whole B. Used by `MATMUL_GENERIC_KIND`'s
    `b_auto_prepack` path.

    Pipelining: the per-tile work is DMA-in → HVX croutonize → DMA-out. The
    raw-in for tile t+1 is submitted into the pong raw lane immediately after the
    ping lane (tile t) becomes visible, so it runs concurrently with tile t's HVX
    croutonize (the dominant cost) — the DMA-issuing thread no longer stalls at
    the raw-in phase boundary. Raw staging alternates `Bc_raw0_stage` /
    `Bc_raw1_stage` (a depth-2 ping-pong; a lane is reused two tiles later, after
    its croutonize + a full barrier, so no in-flight DMA aliases a live read).
    The single `Bc_crouton_stage` keeps the crouton DMA-out synchronous (a second
    crouton buffer would be needed to also hide it; the M-partition VTCM layout
    has no spare KC×NC slot). Per-tile barrier sequence is identical to the old
    synchronous version, so the round-robin stays team-barrier-balanced.

    `N_real` and `K_real` (not the padded dims) bound the tail tiles so no
    read runs past B_dev; ceildiv(N_real, nc) == num_n_tiles since nc % 32 ==
    0, so the grid still matches the consumer's num_n_tiles. Uses only
    intra-NSP thread syncs; the caller issues the single cross-NSP barrier
    afterward.
    """
    comptime HMX_N_T: Int = 32
    var bc_bytes = kc * nc * 2
    var total_tiles = num_k_tiles * num_n_tiles

    # Prologue: submit this NSP's first tile's raw-in into the ping lane.
    var h_in: UInt32 = 0
    if nsp_id < total_tiles:
        h_in = _prepack_raw_in[b_transposed](
            is_hmx,
            thread_id,
            B_dev,
            nsp_id,
            num_n_tiles,
            kc,
            nc,
            K_real,
            N_real,
            Bc_raw0_stage,
        )

    var use_ping = True
    var tile_id = nsp_id
    while tile_id < total_tiles:
        var cur_lane = Bc_raw0_stage if use_ping else Bc_raw1_stage
        var nxt_lane = Bc_raw1_stage if use_ping else Bc_raw0_stage
        var next_tile = tile_id + num_cores

        var p, j = divmod(tile_id, num_n_tiles)
        var jc = j * nc
        var nc_curr_real = nc
        if jc + nc > N_real:
            nc_curr_real = N_real - jc
        var dst_addr = b_scratch.unsafe_offset(tile_id * bc_bytes)

        # Wait this tile's raw-in; make cur_lane visible to the HVX threads.
        if is_hmx:
            _ = qshim_udma_wait(h_in)
        sync_threads(thread_id)

        # Prefetch tile t+1's raw-in into the pong lane. Runs concurrently with
        # this tile's zero-fill + HVX croutonize below (never DMA ‖ matmul — this
        # backend has no HMX matmul). nxt_lane last held tile t-1's raw, already
        # croutonized and fenced by a full barrier, so this cannot alias a live
        # read.
        var h_next: UInt32 = 0
        if next_tile < total_tiles:
            h_next = _prepack_raw_in[b_transposed](
                is_hmx,
                thread_id,
                B_dev,
                next_tile,
                num_n_tiles,
                kc,
                nc,
                K_real,
                N_real,
                nxt_lane,
            )

        # The consumer reads every tile at the HMX_N-padded width (its
        # nc_curr), so the last n-tile is croutonized at that width too.
        var nc_curr_padded = ceildiv(nc_curr_real, HMX_N_T) * HMX_N_T
        comptime if b_transposed:
            # Zero-fill rows [nc_curr_real, nc_curr_padded) (partial last tile
            # only), single HVX thread 0 via scalar stores.
            if not is_hmx:
                if thread_id == UInt32(0) and nc_curr_padded > nc_curr_real:
                    var pad_ptr = cur_lane.unsafe_bitcast[Float16]()
                    for r in range(nc_curr_real, nc_curr_padded):
                        var row_base = r * kc
                        for c in range(kc):
                            pad_ptr.unsafe_offset(row_base + c)[] = Float16(0)
            sync_threads(thread_id)

        # HVX shuffle → Bc_crouton_stage, zeroing a partial last k-tile's
        # K-pad first.
        var bc_wt_tile = QAicHMXDims(
            n_dim=Int32(1),
            x_dim=Int32(kc),
            y_dim=Int32(nc_curr_padded),
            d_dim=Int32(0),
            elem_size=Int32(0),
        )
        _croutonize_b_tile_generic[b_transposed](
            is_hmx,
            thread_id,
            cur_lane,
            Bc_crouton_stage,
            bc_wt_tile,
            min(kc, K_real - p * kc),
            nc_curr_padded,
        )
        sync_threads(thread_id)

        # Linear DMA crouton (kc × nc_curr_padded) → b_scratch slot.
        if is_hmx:
            var h = DMAOps.submit_linear(
                thread_id,
                Bc_crouton_stage,
                UInt32(kc * nc_curr_padded * 2),
                dst_addr,
                True,
                0,
            )
            _ = DMAOps.wait(h)
        sync_threads(thread_id)

        h_in = h_next
        use_ping = not use_ping
        tile_id = next_tile


@always_inline
def _vshuff_pair(
    vu: SIMD[.int32, 32], vv: SIMD[.int32, 32], rt: Int32
) -> SIMD[.int32, 64]:
    """`vshuff(Vu, Vv, Rt)`: interleave two HVX vectors into a vector pair."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@always_inline
def _vror(vu: SIMD[.int32, 32], rt: Int32) -> SIMD[.int32, 32]:
    """`vror(Vu, Rt)`: rotate the vector so byte `Rt` moves to lane 0."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vror.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu, rt)


# The HVX packers below read full 128-byte rows, so they need a tile width
# that keeps every row vector-aligned; other widths use the
# `hmx_*_to_crouton_16b` converters.
comptime _PACK_KC_MULTIPLE: Int = HVX_VECTOR_SIZE // 2


@__llvm_metadata(`llvm.hexagon_hvx`)
def _rm_lhs_f16_to_crouton(
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    kc: Int,
    n_chunks: Int,
    worker: Int,
):
    """Row-major `[n_chunks * 32, kc]` fp16 A tile to its LHS crouton, the
    layout `hmx_rm_matmul_lhs_to_crouton_16b` writes chunk by chunk.

    Each 32-row chunk holds `kc / 32` croutons of 1024 elements; row pair `p`
    of a crouton is the 64-element interleave of its even and odd rows at
    `p * 64`. A pack is a pure permutation, so the output is byte-identical
    to the converter's (`test_matmul_crouton_bytecmp`). `worker` in
    `[0, NUM_CROUTON_HVX)` owns every that-many-th row pair.
    """
    comptime PAIRS = _A_CHUNK_ROWS // 2
    comptime CROUTON = _A_CHUNK_ROWS * _A_CHUNK_ROWS
    comptime W = HVX_VECTOR_SIZE // 2
    var a = src.unsafe_bitcast[Float16]()
    var c = dst.unsafe_bitcast[Float16]()
    for u in range(worker, n_chunks * PAIRS, NUM_CROUTON_HVX):
        var chunk, p = divmod(u, PAIRS)
        var row = (chunk * _A_CHUNK_ROWS + 2 * p) * kc
        var out = chunk * _A_CHUNK_ROWS * kc + p * W
        for s in range(kc // W):
            var even = a.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](
                row + s * W
            )
            var odd = a.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](
                row + kc + s * W
            )
            var pair = _vshuff_pair(
                bitcast[.int32, 32](odd), bitcast[.int32, 32](even), Int32(-2)
            )
            c.unsafe_store[width=W, alignment=HVX_VECTOR_SIZE](
                out + 2 * s * CROUTON,
                bitcast[.float16, W](pair.slice[32, offset=0]()),
            )
            c.unsafe_store[width=W, alignment=HVX_VECTOR_SIZE](
                out + (2 * s + 1) * CROUTON,
                bitcast[.float16, W](pair.slice[32, offset=32]()),
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _cm_rhs_f16_to_crouton(
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    kc: Int,
    nc: Int,
    worker: Int,
):
    """`[nc, kc]` fp16 B tile (row = output channel) to its RHS crouton, the
    layout `hmx_cm_matmul_rhs_to_crouton_16b` writes.

    The runtime-shape form of the attention `_cm_f16_to_crouton`: each of the
    four workers transposes its 8 rows of every 32-row group with the vendor's
    `vshuff` butterfly, then writes its lane window of the shared output
    vectors with a masked store (no read-modify-write, so the workers never
    race). Byte-identical to the converter's (`test_matmul_crouton_bytecmp`).
    """
    comptime WORKERS = 4
    comptime ROWS = _A_CHUNK_ROWS // WORKERS
    comptime W = HVX_VECTOR_SIZE // 2
    comptime LANES = iota[.int32, W]()
    comptime assert NUM_CROUTON_HVX == WORKERS
    var b = src.unsafe_bitcast[Float16]()
    var c = dst.unsafe_bitcast[Float16]()
    var n = worker * ROWS
    var window = LANES.ge(SIMD[.int32, W](2 * ROWS * worker)) & LANES.lt(
        SIMD[.int32, W](2 * ROWS * (worker + 1))
    )
    for n32 in range(0, nc, _A_CHUNK_ROWS):
        var out_n = n32 * kc
        for k64 in range(0, kc, W):
            var v = Array[SIMD[.int32, 32], ROWS](uninitialized=True)
            comptime for r in range(ROWS):
                v[r] = bitcast[.int32, 32](
                    b.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](
                        (n32 + n + r) * kc + k64
                    )
                )
            comptime for pshift in range(1, 4):
                comptime p = 1 << pshift
                comptime for bi in range(0, ROWS, p):
                    comptime for bj in range(p // 2):
                        var res = _vshuff_pair(
                            v[bi + bj + p // 2], v[bi + bj], Int32(p * 2)
                        )
                        v[bi + bj] = res.slice[32, offset=0]()
                        v[bi + bj + p // 2] = res.slice[32, offset=32]()
            comptime for k in range(0, W, 2 * ROWS):
                var at = out_n + (k64 + k) * _A_CHUNK_ROWS
                comptime for r in range(ROWS):
                    masked_store[size=W, alignment=HVX_VECTOR_SIZE](
                        value=bitcast[.float16, W](
                            _vror(v[r], Int32((k - n * 2) * 2))
                        ),
                        addr=c.unsafe_offset(at + r * W),
                        mask=window,
                    )


@inline(.always)
def _croutonize_a_tile_generic(
    thread_id: UInt32,
    Ac_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    Ac_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    ac_chunk_cr: QAicHMXDims,
    ac_chunk_flat: QAicHMXDims,
    kc: Int,
    n_chunks: Int,
):
    """Croutonizes one full MC×KC A tile, _A_CHUNK_ROWS rows per HVX call.

    Dragonfly QAIC — HVX-only, NO inter-chunk barrier: the converting HVX
    threads march through all chunks (disjoint reads of `Ac_raw`, disjoint
    writes of `Ac_crouton`), and the caller places the single barrier
    afterward. The barrier-free body lets the HMX/DMA thread run the current
    k-tile's matmul CONCURRENTLY with this next-k-tile croutonize. A `kc`
    that keeps the rows vector-aligned uses our own HVX pack, which does the
    same permutation without the converter's per-store address arithmetic.
    """
    if thread_id >= UInt32(NUM_CROUTON_HVX):
        return
    if kc % _PACK_KC_MULTIPLE == 0:
        _rm_lhs_f16_to_crouton(Ac_crouton, Ac_raw, kc, n_chunks, Int(thread_id))
        return
    var chunk_bytes = _A_CHUNK_ROWS * kc * 2
    for ac in range(n_chunks):
        var off = chunk_bytes * ac
        comptime for rep in range(CONVERT_REPLICATION):
            var eff_tid = Int32(Int(thread_id) + rep * NUM_CROUTON_HVX)
            _ = hmx_rm_matmul_lhs_to_crouton_16b(
                (Ac_crouton.unsafe_offset(off)),
                (Ac_raw.unsafe_offset(off)),
                Pointer(to=ac_chunk_cr).unsafe_bitcast[UInt8](),
                Pointer(to=ac_chunk_flat).unsafe_bitcast[UInt8](),
                eff_tid,
            )


@inline(.always)
def _croutonize_b_tile_generic[
    b_transposed: Bool
](
    is_hmx: Bool,
    thread_id: UInt32,
    Bc_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    Bc_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    bc_wt_tile: QAicHMXDims,
    kc_valid: Int,
    nc_curr: Int,
):
    """Croutonizes one KC×NC_curr B tile in a single HVX call.

    Dragonfly QAIC — HVX-only. Picks the cm (b_transposed, B is [N, K]) or rm
    (B is [K, N]) shuffle. The caller barriers afterward. Tail N-tiles read
    stale lanes [nc_real, nc_curr) (rows of an [N, K] tile, columns of a
    [K, N] one); their garbage output columns are discarded at `_store_tile`
    (nc_real bound) — no zero-pad needed.

    K-pad correctness (see `_dma_b`'s matching clamps): when kc_valid <
    bc_wt_tile.x_dim (the last K-tile straddles the real/padded K boundary),
    `_dma_b` read only kc_valid of the tile's K extent — the leading lanes
    of each [N, K] row, or the leading rows of a [K, N] tile — leaving the
    rest of Bc_raw holding stale VTCM from a prior tile. Zero it here (HVX
    thread 0, scalar writes, then a barrier) before the shuffle, so the HMX
    dot product's K-pad contribution is exactly 0 — K is the reduction dim,
    unlike the N-tail above, whose garbage columns are simply discarded at
    the store. Guarded on kc_valid < kc, so K % HMX_M == 0 stays
    byte-identical (no extra barrier). Mirrors the historical
    matmul_device_n_partition B-crouton pad fix (#91878).
    """
    var kc = Int(bc_wt_tile.x_dim)
    if kc_valid < kc:
        if not is_hmx and thread_id == UInt32(0):
            var pad_ptr = Bc_raw.unsafe_bitcast[Float16]()
            comptime if b_transposed:
                for n in range(nc_curr):
                    var rb = n * kc
                    for c in range(kc_valid, kc):
                        pad_ptr.unsafe_offset(rb + c)[] = Float16(0)
            else:
                # [K, N] lane at row stride nc_curr: the pad rows are one
                # contiguous span.
                for i in range(kc_valid * nc_curr, kc * nc_curr):
                    pad_ptr.unsafe_offset(i)[] = Float16(0)
        sync_threads(thread_id)
    comptime if b_transposed:
        var nc = Int(bc_wt_tile.y_dim)
        if thread_id < UInt32(NUM_CROUTON_HVX) and (
            kc % _PACK_KC_MULTIPLE == 0 and nc % _A_CHUNK_ROWS == 0
        ):
            _cm_rhs_f16_to_crouton(Bc_crouton, Bc_raw, kc, nc, Int(thread_id))
            return
    if thread_id < UInt32(NUM_CROUTON_HVX):
        comptime for rep in range(CONVERT_REPLICATION):
            var eff_tid = Int32(Int(thread_id) + rep * NUM_CROUTON_HVX)
            comptime if b_transposed:
                _ = hmx_cm_matmul_rhs_to_crouton_16b(
                    Bc_crouton,
                    Bc_raw,
                    Pointer(to=bc_wt_tile).unsafe_bitcast[UInt8](),
                    eff_tid,
                )
            else:
                _ = hmx_rm_matmul_rhs_to_crouton_16b(
                    Bc_crouton,
                    Bc_raw,
                    Pointer(to=bc_wt_tile).unsafe_bitcast[UInt8](),
                    eff_tid,
                )


@inline(.always)
def _decompress_mx_chunk[
    b_mxfp4: Bool,
    b_mxfp8: Bool = False,
    partial_chunk: Bool = False,
    num_elems: Int = 0,
](dst: MutPointer[Float16, _], src: ImmPointer[UInt8, _],):
    """One chunk decode, MXFP4 / MXFP8 / MXFP6 by `b_mxfp4`/`b_mxfp8` — all
    three codecs share the chunk signature (same 4096-element geometry; the
    caller owns the chunk byte stride). `num_elems` is read only under
    `partial_chunk`, where all three codecs ignore its default the same way."""
    comptime if b_mxfp8:
        decompress_mxfp8_chunk_to_fp16_kernel[partial_chunk, num_elems](
            dst.as_unsafe_any_origin(),
            src.unsafe_mut_cast[True]().as_unsafe_any_origin(),
        )
    comptime if not b_mxfp8:
        comptime if b_mxfp4:
            decompress_mxfp4_chunk_to_fp16_kernel[partial_chunk, num_elems](
                dst.as_unsafe_any_origin(),
                src.unsafe_mut_cast[True]().as_unsafe_any_origin(),
            )
        else:
            decompress_mxfp6_chunk_to_fp16_kernel[partial_chunk, num_elems](
                dst, src
            )


@inline(.never)
def _decompress_mxfp6_b_tile_generic[
    b_mxfp4: Bool = False, b_mxfp8: Bool = False
](
    thread_id: UInt32,
    Bc_compressed: ImmPointer[UInt8, _],
    Bc_crouton: MutPointer[UInt8, _],
    kc: Int,
    nc: Int,
):
    """Expands one MXFP6-compressed KC×NC crouton tile to fp16 in Bc_crouton.

    Dragonfly — HVX-only (mirrors `_croutonize_b_tile_generic`'s call shape:
    the caller barriers afterward). `Bc_compressed` holds the tile `_dma_b`'s
    b_mxfp6 branch just DMA'd in; per `qaic.mxfp6`'s "D32 weights" convention
    it is `nc/32` independent fibers (one per 32-row crouton micro-tile-row),
    each `get_compressed_k_d32_size(nc, kc)` bytes, decompressed chunk-by-chunk
    into the matching `kc*32`-element span of `Bc_crouton`.

    `b_mxfp4=True` decodes the MXFP4 fixed grid (`qaic.mxfp4`, the M3.1
    experts' format) instead: the same 4096-element chunk geometry at a
    2176-byte chunk stride, so only the fiber size, the chunk byte offsets,
    and the codec differ. `b_mxfp8=True` is the same at MXFP8's width
    (`qaic.mxfp8`, the M3.1 linears' format, 4224-byte chunks). The MXFP6
    name is retained because that format's path is this function's original
    and still-primary caller (`ffn_mega.mojo` among others).

    KC/NC are runtime tile dims chosen by `get_matmul_params_generic`, so this
    cannot call the comptime-parameterized
    `decompress_tensor_mxfp6_to_fp16_multi_thread_kernel` (its N/K params must
    be compile-time constants) — this is that function's per-tile, runtime-dim
    equivalent: (fiber, full chunk) pairs are dealt round-robin across the
    HVX threads, and each fiber's <=1 partial chunk goes to thread
    `fiber % NUM_HVX`. A fiber's partial-chunk remainder is always exactly one
    of {0, 1024, 2048, 3072} elements, because `kc` is always a multiple of HMX_K=32 (so `kc*32 mod
    4096` is `(kc mod 128) * 32`, and `kc mod 128` ∈ {0, 32, 64, 96}) — the
    three explicit branches below cover every reachable case. The remainder
    set is width-independent (all three formats pack 4096 elements per chunk),
    so the same branches serve `b_mxfp4=True`/`b_mxfp8=True`.

    `@inline(.never)` is load-bearing: this calls a chunk-decompress helper
    (itself expanding several HVX vector loads/shuffles) inside a RUNTIME
    loop over a runtime-sized fiber/chunk count, unlike the simpler single
    external-call body of `_croutonize_b_tile_generic` it otherwise mirrors —
    inlining that much unrolled HVX code into the caller's runtime tile-sweep
    loop hangs the device at execution time (a known class of issue on this
    target; see plugins/dragonfly/CLAUDE.md's fused-kernel `@inline(.never)`
    note).
    """
    if thread_id >= UInt32(NUM_HVX):
        return
    var k_d32 = kc * 32
    # MXFP8 needs no arm here: all three formats' chunks hold the same
    # 4096 elements (only the byte width differs), so the mxfp6 value is
    # the mxfp8 one.
    comptime ELEMS_PER_CHUNK: Int = (
        MXFP4_NUM_ELEMENTS_PER_CHUNK if b_mxfp4 else MXFP6_NUM_ELEMENTS_PER_CHUNK
    )
    comptime CHUNK_BYTES: Int = (
        MXFP4_NUM_BYTES_PER_CHUNK if b_mxfp4 else MXFP8_NUM_BYTES_PER_CHUNK if b_mxfp8 else MXFP6_NUM_BYTES_PER_CHUNK
    )
    var fiber_bytes: Int
    comptime if b_mxfp8:
        fiber_bytes = get_compressed_mxfp8_k_d32_size(nc, kc)
    else:
        comptime if b_mxfp4:
            fiber_bytes = get_compressed_mxfp4_k_d32_size(nc, kc)
        else:
            fiber_bytes = get_compressed_k_d32_size(nc, kc)
    var num_full_chunks, remainder = divmod(k_d32, ELEMS_PER_CHUNK)

    var num_fibers = nc // 32
    # Full chunks go round-robin over (fiber, chunk), so a tile of one-chunk
    # fibers (K = 128) still spreads over every thread.
    for i in range(Int(thread_id), num_fibers * num_full_chunks, NUM_HVX):
        var fiber, c = divmod(i, num_full_chunks)
        var src = Bc_compressed.unsafe_offset(fiber * fiber_bytes)
        var dst = Bc_crouton.unsafe_bitcast[Float16]().unsafe_offset(
            fiber * k_d32
        )
        _decompress_mx_chunk[b_mxfp4, b_mxfp8, False, ELEMS_PER_CHUNK](
            dst.unsafe_offset(c * ELEMS_PER_CHUNK),
            src.unsafe_offset(c * CHUNK_BYTES),
        )
    for fiber in range(num_fibers):
        var src = Bc_compressed.unsafe_offset(fiber * fiber_bytes)
        var dst = Bc_crouton.unsafe_bitcast[Float16]().unsafe_offset(
            fiber * k_d32
        )
        if remainder != 0 and fiber % NUM_HVX == Int(thread_id):
            var psrc = src.unsafe_offset(num_full_chunks * CHUNK_BYTES)
            var pdst = dst.unsafe_offset(num_full_chunks * ELEMS_PER_CHUNK)
            if remainder == 1024:
                _decompress_mx_chunk[b_mxfp4, b_mxfp8, True, 1024](pdst, psrc)
            elif remainder == 2048:
                _decompress_mx_chunk[b_mxfp4, b_mxfp8, True, 2048](pdst, psrc)
            else:
                debug_assert(
                    remainder == 3072,
                    (
                        "partial-chunk remainder must be a multiple of"
                        " 512 HMX_K-derived value in {1024, 2048, 3072}"
                    ),
                )
                _decompress_mx_chunk[b_mxfp4, b_mxfp8, True, 3072](pdst, psrc)


@inline(.always)
def _dma_a_tile_generic[
    a_crouton: Bool = False
](
    thread_id: UInt32,
    A_dev: ImmPointer[UInt8, _],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    p: Int,
    mc_rows: Int,
    KC: Int,
    K_real: Int,
) -> UInt32:
    """Async DMA A[row_base : +mc_rows, p*KC : +KC] → dst (row stride KC).

    Dragonfly QAIC — `DMAOps.submit_2d` (src stride K_real*2 can exceed the 16-bit
    field for large K). Caller (HMX/DMA thread) waits the returned handle.

    Real-K clamp: the last K-tile straddles the real/padded K boundary when
    K_real % HMX_M != 0 (K_pad > K_real). A's rows in DDR are only K_real
    wide, so an unclamped read would spill past this row's K_real columns
    into the next row (row stride is K_real, not KC) instead of leaving the
    pad lanes for the caller's zero-fill to see. Clamp the width to the
    valid remainder; the caller zero-fills dst's [kc_valid, KC) tail.
    """
    comptime if a_crouton:
        # Each 32-row tile of the batch grid holds this k-slice as one run,
        # and the LHS takes the m-tile's runs in order. As in a split linear
        # copy, only the last run takes the handle, and with more than one
        # run it is an ordering point, so its handle covers them all.
        var first_tile = row_base // BATCH_CROUTON_ROWS
        var tiles = mc_rows // BATCH_CROUTON_ROWS
        var run_bytes = KC * BATCH_CROUTON_ROWS * 2
        var handle: UInt32 = 0
        for t in range(tiles):
            var last = t == tiles - 1
            handle = DMAOps.submit_linear(
                thread_id,
                A_dev.unsafe_offset(
                    ((first_tile + t) * K_real + p * KC)
                    * BATCH_CROUTON_ROWS
                    * 2
                ),
                UInt32(run_bytes),
                dst.unsafe_offset(t * run_bytes),
                last,
                UInt32(1) if last and tiles > 1 else UInt32(0),
            )
        return handle
    var kc_valid = K_real - p * KC
    if kc_valid > KC:
        kc_valid = KC
    if kc_valid < 0:
        kc_valid = 0
    return DMAOps.submit_2d(
        thread_id,
        A_dev.unsafe_offset((row_base * K_real + p * KC) * 2),
        dst,
        UInt32(mc_rows),
        UInt32(kc_valid * 2),
        UInt32(KC * 2),
        UInt32(K_real * 2),
        0,
    )


@inline(.always)
def _raw_lane(
    p0: Pointer[UInt8, MutUnsafeAnyOrigin],
    p1: Pointer[UInt8, MutUnsafeAnyOrigin],
    p2: Pointer[UInt8, MutUnsafeAnyOrigin],
    p3: Pointer[UInt8, MutUnsafeAnyOrigin],
    lane: Int,
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """Selects one of the depth-4 raw ring lanes (lane in [0, 4)).

    Dragonfly QAIC — the generic k-loop stages each k-tile in its own raw VTCM slot
    within a batch (lane = local_k % 4), so a prefetch DMA never lands on a slot
    a concurrent croutonize reads.
    """
    if lane == 0:
        return p0
    if lane == 1:
        return p1
    if lane == 2:
        return p2
    return p3


# The generic k-loop's B staging lanes (`MatmulGenericVtcm.Bc_raw0..3`).
comptime _B_RING_DEPTH: Int = 4


@always_inline
def _dma_b_ring_tile[
    b_transposed: Bool,
    b_packed: Bool,
    b_mxfp6: Bool,
    b_mxfp6_fixed_grid: Bool,
    b_mxfp4: Bool,
    b_mxfp8: Bool,
    b_packed_2d_dma: Bool = False,
](
    is_hmx: Bool,
    thread_id: UInt32,
    B_dev: DMAPointer[UInt8, _],
    b_scratch: DMAPointer[UInt8, _],
    vtcm: MatmulGenericVtcm,
    seq: Int,
    count: Int,
    n_start: Int,
    KC: Int,
    NC: Int,
    K_real: Int,
    N_real: Int,
    num_n_tiles: Int,
    k_rot: Int,
    num_k_tiles: Int,
) -> UInt32:
    """Submits tile `seq` of `run_matmul_generic_batch`'s (k, tile) B sequence
    into ring lane `seq % _B_RING_DEPTH`, from its source: the pre-packed grid
    (`b_packed`), the fixed MX grid, or raw `B_dev`. The sequence visits the
    k-slices from `k_rot` on, wrapping."""
    var k, gi = divmod(seq, count)
    k += k_rot
    if k >= num_k_tiles:
        k -= num_k_tiles
    var n_idx = n_start + gi
    var dst = _raw_lane(
        vtcm.Bc_raw0,
        vtcm.Bc_raw1,
        vtcm.Bc_raw2,
        vtcm.Bc_raw3,
        seq % _B_RING_DEPTH,
    )
    comptime if b_packed:
        return _dma_b[b_transposed, True, b_packed_2d_dma=b_packed_2d_dma](
            is_hmx,
            thread_id,
            b_scratch,
            k,
            n_idx,
            KC,
            NC,
            K_real,
            N_real,
            dst,
            num_n_tiles,
        )
    elif b_mxfp6 or b_mxfp4 or b_mxfp8:
        # Third arg is the format's own flag (not a hardcoded "compressed"
        # True): `_dma_b` asserts the three format flags name one on-disk
        # format.
        return _dma_b[
            b_transposed,
            False,
            b_mxfp6,
            b_mxfp6_fixed_grid,
            b_mxfp4,
            b_mxfp8,
        ](
            is_hmx,
            thread_id,
            b_scratch,
            k,
            n_idx,
            KC,
            NC,
            K_real,
            N_real,
            dst,
            num_n_tiles,
        )
    else:
        return _dma_b[b_transposed, False](
            is_hmx,
            thread_id,
            B_dev,
            k,
            n_idx,
            KC,
            NC,
            K_real,
            N_real,
            dst,
            0,
        )


@inline(.always)
def run_matmul_generic_batch[
    dtype: DType,
    b_transposed: Bool,
    b_packed: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp6_fixed_grid: Bool = False,
    b_mxfp4: Bool = False,
    b_mxfp8: Bool = False,
    a_crouton: Bool = False,
    b_packed_2d_dma: Bool = False,
](
    vtcm: MatmulGenericVtcm,
    A_dev: ImmPointer[UInt8, _],
    B_dev: DMAPointer[UInt8, _],
    m_idx: Int,
    n_start: Int,
    count: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    num_k_tiles: Int,
    M_real: Int,
    K_real: Int,
    N_real: Int,
    M_pad: Int,
    N_pad: Int,
    thread_id: UInt32,
    is_hmx: Bool,
    b_scratch: DMAPointer[UInt8, _],
    num_n_tiles: Int,
    k_rot: Int = 0,
    nk_slots: Int = 1,
):
    """Fresh-croutonize k-loop over a BATCH of `count` same-m-row output tiles.

    Dragonfly QAIC (AIC100 / hexagonv68). No prologue / multicast / shared operand:
    this NSP owns these tiles alone (see the MATMUL_GENERIC_KIND branch). The
    batch is `count` consecutive n-tiles starting at n-tile `n_start`, all
    sharing m-tile `m_idx` (the caller forms batches within one m-row), all with
    real columns (nc_real > 0).

    Loop order is (k-outer, tile-inner) — the whole point of this backend. For
    each k-slice:

      1. DMA + HVX-croutonize A[m_idx, k] ONCE into vtcm.Ac_crouton. Because
         every tile in the batch shares this m-row, the single A crouton feeds
         all `count` matmuls of this k-slice — eliminating the per-tile A
         re-croutonization that dominated the old one-tile-at-a-time loop when
         many n-tiles land on one NSP.
      2. Sweep the batch's tiles. B is streamed through a DEPTH-4 raw ring in
         (k, tile) order with a 1-ahead prefetch: tile `j` of the sequence
         reads lane `j % 4` and the prefetch of tile `j + 1` targets the next
         lane, whose previous tile was consumed three tiles earlier, so a
         prefetch DMA never lands on a lane a concurrent croutonize (or, for
         `b_packed`, matmul) reads. Each tile's plain HMX matmul lands in the
         shared Cc_crouton; an HVX SIMD fold accumulates it into that tile's
         OWN persistent crouton-domain running sum `vtcm.cc_out(i)` — a COPY on
         k == 0 (the first write to each slot), an ADD otherwise.

    The next k-slice's A is DMA'd into `Ac_raw` during this k-slice's sweep,
    once its croutonize has consumed it. Accumulation is plain fp16 across k
    (no PRS), matching the other backends' crouton-domain K-accumulate.

    Leaves each batch tile i's crouton-domain result in vtcm.cc_out(i); the
    caller finalizes (crouton -> row-major) and stores each via
    `finalize_generic_tile` + `_store_tile`.

    Pre-packed B (`b_packed=True`): the caller (MATMUL_GENERIC_KIND branch) has
    already croutonized B ONCE into the shared tile-major `b_scratch` grid via
    `_prepack_b_into_scratch` + a cross-NSP barrier, so B croutons are NOT
    re-produced per (m-row, NSP). The tile sweep keeps the identical depth-4 raw
    ring control flow, changing only
    two per-tile steps: (a) the raw DMA reads the already-crouton (k, n) tile
    straight from `b_scratch` via `_dma_b[..., b_packed=True]` (tile-major offset,
    grid stride `num_n_tiles`) instead of a raw strided read of B_dev; (b) the
    HVX raw→crouton shuffle is replaced by a flat VTCM→VTCM HVX copy from the ring
    lane into `vtcm.Bc_crouton`, since the lane already holds crouton data — the
    matmul RHS operand is still the validated `Bc_crouton` address (never a raw
    lane). `b_packed=False` (production / default) runs the original raw-DMA +
    HVX-croutonize path verbatim, bit-for-bit unchanged.

    MXFP6-compressed B (`b_mxfp6=True`, mutually exclusive with `b_packed`):
    B_dev is the SAME tile-major grid, but each (k, n) tile is independently
    MXFP6-compressed (see `_dma_b`'s b_mxfp6 branch and `qaic.mxfp6`). The raw
    DMA reads the (smaller) compressed tile into a ring lane exactly like
    `b_packed`, but the ring lane is NOT crouton — a HVX decompress step
    (`_decompress_mxfp6_b_tile_generic`) expands it into `vtcm.Bc_crouton`
    (same destination the fresh raw-croutonize path writes), and the matmul's
    RHS operand stays `vtcm.Bc_crouton` (unlike `b_packed`, which feeds the
    ring lane straight to HMX).

    MXFP4-compressed B (`b_mxfp4=True`, mutually exclusive with `b_packed`
    and `b_mxfp6`): the same fixed-grid read and HVX decompress at MXFP4's
    width — `qaic.mxfp4`'s 2176-byte chunks over the same 4096-element chunk
    geometry (requires `b_mxfp6_fixed_grid=True`; see `_dma_b`'s b_mxfp4
    docs).

    MXFP8-compressed B (`b_mxfp8=True`, mutually exclusive with the other
    compressed-B flags): the same fixed-grid read and HVX decompress at
    MXFP8's width — `qaic.mxfp8`'s 4224-byte chunks over the same
    4096-element chunk geometry (requires `b_mxfp6_fixed_grid=True`; see
    `_dma_b`'s b_mxfp8 docs).

    Pre-croutonized A (`a_crouton=True`): `A_dev` is a batch grid of
    `M_pad / BATCH_CROUTON_ROWS` tiles (`tile/batch_crouton.mojo`), with
    `K_real % 32 == 0`; m-tile `m_idx` is its `MC / BATCH_CROUTON_ROWS` tiles
    from `m_idx * MC`.
    The HVX croutonize step is skipped; `Ac_crouton` and `Ac_raw` ping-pong
    as HMX LHS buffers by `ks % 2`.

    K-slice rotation (`nk_slots == num_k_tiles > 1`): the k-slices are
    loaded and multiplied from `k_rot` on, wrapping, so that cores with
    different `k_rot` read different K column ranges of A and B at the same
    time. All cores reading one column range at once load the same DDR
    channels, which caps the strided tile loads at a fraction of the DDR
    rate. Each k-slice's product lands in its own accumulator,
    `vtcm.cc_out(gi * nk_slots + k)`, and after the last slice they are
    summed in k order into `vtcm.cc_out(gi * nk_slots)` by the same fp16
    adds as the in-order fold, so every output bit is the same.
    """
    comptime if a_crouton:
        debug_assert(
            M_real == M_pad and M_pad % BATCH_CROUTON_ROWS == 0,
            "packed A requires whole batch tiles",
        )
        debug_assert(
            K_real % 32 == 0 and num_k_tiles * KC == K_real,
            "packed A requires whole K tiles",
        )
    comptime SIMD_W: Int = 64
    comptime RING_DEPTH: Int = _B_RING_DEPTH
    comptime b_mx = b_mxfp6 or b_mxfp4 or b_mxfp8

    var row_base = m_idx * MC
    var mc_curr = M_pad - row_base
    if mc_curr > MC:
        mc_curr = MC
    # Real A rows to DMA (tail M loads fewer; stale rows discarded at store).
    var mc_rows = M_real - row_base
    if mc_rows > mc_curr:
        mc_rows = mc_curr
    if mc_rows < 0:
        mc_rows = 0
    var n_chunks = mc_curr // _A_CHUNK_ROWS

    # B tiles stream through the depth-4 raw ring in (k, tile) order: tile `j`
    # of the batch's sequence uses lane `j % RING_DEPTH`, and tile `j + 1` is
    # submitted into the next lane before tile `j` is croutonized, so a
    # prefetch never lands on a lane a croutonize or matmul still reads. The
    # next k-slice's A is submitted into `Ac_raw` once this k-slice's A
    # croutonize has consumed it, so it streams while the HMX works.
    var total_tiles = num_k_tiles * count
    var h_a: UInt32 = 0
    var h_b0: UInt32 = 0
    if is_hmx:
        var first_a = vtcm.Ac_raw
        comptime if a_crouton:
            first_a = vtcm.Ac_crouton
        h_a = _dma_a_tile_generic[a_crouton](
            thread_id,
            A_dev,
            first_a,
            row_base,
            k_rot,
            mc_rows,
            KC,
            K_real,
        )
        h_b0 = _dma_b_ring_tile[
            b_transposed,
            b_packed,
            b_mxfp6,
            b_mxfp6_fixed_grid,
            b_mxfp4,
            b_mxfp8,
            b_packed_2d_dma,
        ](
            is_hmx,
            thread_id,
            B_dev,
            b_scratch,
            vtcm,
            0,
            count,
            n_start,
            KC,
            NC,
            K_real,
            N_real,
            num_n_tiles,
            k_rot,
            num_k_tiles,
        )
    var rotated = nk_slots > 1
    for ks in range(num_k_tiles):
        var k = ks + k_rot
        if k >= num_k_tiles:
            k -= num_k_tiles
        # Real-K remainder for this K-tile, shared by A's zero-fill below and
        # B's (in the tile sweep). Only the last K-tile can have kc_valid <
        # KC (K_pad - K_real < KC by construction — get_matmul_params_generic
        # picks KC to divide K_pad evenly).
        var kc_valid = K_real - k * KC
        if kc_valid > KC:
            kc_valid = KC
        if kc_valid < 0:
            kc_valid = 0
        # Keep this parity aligned with the first-slice DMA and next_a, so
        # prefetch cannot overwrite the LHS that HMX is reading.
        var a_for_hmx = vtcm.Ac_crouton
        comptime if a_crouton:
            if ks % 2 == 1:
                a_for_hmx = vtcm.Ac_raw

        # ---- A for this k-slice: wait its DMA, croutonize ONCE (shared by all
        #      `count` tiles of this batch). ----
        if is_hmx:
            _ = qshim_udma_wait(h_a)
        # Make the DMA-loaded A source visible to the worker threads.
        sync_threads(thread_id)

        # K-pad correctness: on the last K-tile, when K_real % HMX_M != 0
        # (K_pad > K_real), the DMA above clamped its width to kc_valid, so
        # [kc_valid, KC) of each real row still holds stale VTCM. The
        # croutonize below reads the full KC lanes and would feed that
        # garbage into the HMX dot product as A[i,k]*B[k,j] for k in
        # [kc_valid, KC), corrupting every output element — K is the
        # reduction dim, unlike M/N whose pad rows/cols are simply discarded
        # at `_store_tile`. Zero those lanes so their products vanish
        # (0*B=0). Guarded on kc_valid < KC, so the common K%32==0 fast path
        # pays no extra barrier. Mirrors the historical batch_matmul /
        # matmul_device_n_partition A-pad fix (#91735/#91878).
        comptime if not a_crouton:
            if kc_valid < KC:
                if not is_hmx and thread_id == UInt32(0):
                    var a_pad_ptr = vtcm.Ac_raw.unsafe_bitcast[Scalar[dtype]]()
                    for r in range(mc_rows):
                        var rb = r * KC
                        for c in range(kc_valid, KC):
                            a_pad_ptr.unsafe_offset(rb + c)[] = Scalar[dtype](0)
                sync_threads(thread_id)

            _croutonize_a_tile_generic(
                thread_id,
                vtcm.Ac_raw,
                vtcm.Ac_crouton,
                vtcm.ac_chunk_cr,
                vtcm.ac_chunk_flat,
                KC,
                n_chunks,
            )
        # The batch's first B tile must have landed before its croutonize.
        if is_hmx and ks == 0:
            _ = qshim_udma_wait(h_b0)
        # Make Ac_crouton visible to the HMX matmul thread.
        sync_threads(thread_id)

        # ---- Tile sweep over the depth-4 B ring. ----
        for gi in range(count):
            var j = ks * count + gi
            var n_idx = n_start + gi
            var cur_lane = j % RING_DEPTH
            var has_nxt = j + 1 < total_tiles
            var is_first_k = ks == 0

            # Per-tile geometry (nc_curr varies at the trailing n-tile).
            var col_start = n_idx * NC
            var nc_curr = N_pad - col_start
            if nc_curr > NC:
                nc_curr = NC
            var tile_dims = HMXMatmulDims(mc_curr, nc_curr, KC)
            var total_chunks = (mc_curr * nc_curr) // SIMD_W

            # 1. Submit the next tile's B (the next k-slice's first tile after
            #    this k-slice's last) before croutonizing this one, so the DMA
            #    overlaps the HVX conversion and the matmul; it is awaited
            #    after this tile's matmul. b_packed reads the already-crouton
            #    tile from the pre-packed b_scratch grid; the raw path reads a
            #    raw strided tile from B_dev.
            var h_b_nxt: UInt32 = 0
            if is_hmx:
                if has_nxt:
                    h_b_nxt = _dma_b_ring_tile[
                        b_transposed,
                        b_packed,
                        b_mxfp6,
                        b_mxfp6_fixed_grid,
                        b_mxfp4,
                        b_mxfp8,
                        b_packed_2d_dma,
                    ](
                        is_hmx,
                        thread_id,
                        B_dev,
                        b_scratch,
                        vtcm,
                        j + 1,
                        count,
                        n_start,
                        KC,
                        NC,
                        K_real,
                        N_real,
                        num_n_tiles,
                        k_rot,
                        num_k_tiles,
                    )
                if ks + 1 < num_k_tiles and gi == max(count - 2, 0):
                    var k_next = k + 1
                    if k_next == num_k_tiles:
                        k_next = 0
                    var next_a = vtcm.Ac_raw
                    comptime if a_crouton:
                        if ks % 2 == 1:
                            next_a = vtcm.Ac_crouton
                    h_a = _dma_a_tile_generic[a_crouton](
                        thread_id,
                        A_dev,
                        next_a,
                        row_base,
                        k_next,
                        mc_rows,
                        KC,
                        K_real,
                    )

            # 2. Produce tile gi's B crouton (HVX) from its own ring lane.
            #    Raw path: the usual HVX crouton shuffle into Bc_crouton.
            #    b_mxfp6: the lane holds a compressed tile — HVX-decompress
            #    it into Bc_crouton (see `_decompress_mxfp6_b_tile_generic`).
            #    b_packed: the lane already holds crouton data (DMA'd from the
            #    pre-packed grid), so there is NO conversion here — the ring
            #    lane IS fed straight to the matmul below. A flat VTCM→VTCM
            #    copy into Bc_crouton was measured
            #    to cost about as much as the croutonize it replaced,
            #    negating the whole win; feeding the lane direct
            #    recovers it. The lane is a valid HMX crouton operand (non-zero
            #    VTCM offset), and step 1's prefetch targets a DIFFERENT lane
            #    awaited before this matmul, so the lane is stable here.
            var cur_lane_ptr = _raw_lane(
                vtcm.Bc_raw0,
                vtcm.Bc_raw1,
                vtcm.Bc_raw2,
                vtcm.Bc_raw3,
                cur_lane,
            )
            comptime if b_mx:
                # nc_curr (this n-tile's real, boundary-clamped column
                # count), NOT the tile's nominal NC: `_dma_b`'s
                # b_mxfp6_fixed_grid branch DMAs only `ceildiv(N_real, 32)
                # - row_tile_lo` real fibers into `cur_lane_ptr` (clamped
                # the same way `_croutonize_b_tile_generic`'s sibling call
                # below is clamped via nc_curr) whenever N isn't an exact
                # multiple of NC. Passing the unclamped NC here made this
                # decode `nc // 32` fibers -- more than were actually
                # DMA'd whenever nc_curr < NC -- reading stale/
                # uninitialized VTCM as the phantom fiber's E8M0 scale
                # bytes, tripping `decompress_mxfp6_chunk_to_fp16_kernel`'s
                # folded-range debug_assert ("MXFP6 block scale outside
                # the range the folded grid factor covers").
                _decompress_mxfp6_b_tile_generic[b_mxfp4, b_mxfp8](
                    thread_id,
                    cur_lane_ptr,
                    vtcm.Bc_crouton,
                    KC,
                    nc_curr,
                )
            elif not b_packed:
                _croutonize_b_tile_generic[b_transposed](
                    is_hmx,
                    thread_id,
                    cur_lane_ptr,
                    vtcm.Bc_crouton,
                    tile_dims.weight,
                    kc_valid,
                    nc_curr,
                )
            sync_threads(thread_id)

            # 3. HMX matmul of the shared A crouton against this tile's B
            #    crouton -> Cc_crouton (shared landing pad). b_packed reads the
            #    packed crouton straight from the ring lane; otherwise from the
            #    freshly-shuffled Bc_crouton.
            var b_for_hmx = vtcm.Bc_crouton
            comptime if b_packed:
                b_for_hmx = cur_lane_ptr
            var c_dst = vtcm.Cc_crouton
            if rotated:
                c_dst = vtcm.cc_out(gi * nk_slots + k)
            if is_hmx:
                _ = hmx_matmul_bias_init_16b()
                _ = hmx_crouton_matmul_16b(
                    c_dst,
                    a_for_hmx,
                    b_for_hmx,
                    Pointer(to=tile_dims),
                    clear_acc=True,
                    write_dst=True,
                )
                # Await the 1-ahead prefetch AFTER the matmul: the prefetch DMA
                # streams concurrently with this tile's matmul (into a DISJOINT
                # ring lane the matmul never reads), hiding its latency. DMA ||
                # matmul is safe here -- a pure data dependency, not a global
                # engine interlock -- and is bit-identical to waiting before it.
                if has_nxt:
                    _ = qshim_udma_wait(h_b_nxt)
            sync_threads(thread_id)
            if rotated:
                continue

            # 4. Fold this k-tile into tile gi's crouton-domain running sum
            #    vtcm.cc_out(gi) (FP16, 64 elems / vector). COPY on the first
            #    k-slice (first write to this slot), ADD otherwise. The step-3
            #    barrier fences the HMX matmul's Cc_crouton output.
            if thread_id < UInt32(NUM_HVX):
                var crouton_ptr = vtcm.Cc_crouton.unsafe_bitcast[Float16]()
                var out_ptr = vtcm.cc_out(gi).unsafe_bitcast[Float16]()
                if is_first_k:
                    for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
                        var off = chunk * SIMD_W
                        (out_ptr.unsafe_offset(off)).unsafe_store(
                            crouton_ptr.unsafe_offset(off).unsafe_load[
                                width=SIMD_W
                            ]()
                        )
                else:
                    for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
                        var off = chunk * SIMD_W
                        (out_ptr.unsafe_offset(off)).unsafe_store(
                            out_ptr.unsafe_offset(off).unsafe_load[
                                width=SIMD_W
                            ]()
                            + crouton_ptr.unsafe_offset(off).unsafe_load[
                                width=SIMD_W
                            ]()
                        )
            sync_threads(thread_id)

    # Rotated k-slices: sum each tile's per-slice products in k order. Every
    # pass gives a thread the same chunks, so the passes need no barrier.
    if rotated:
        if thread_id < UInt32(NUM_HVX):
            for gi in range(count):
                var col_start = (n_start + gi) * NC
                var nc_curr = min(N_pad - col_start, NC)
                var total_chunks = (mc_curr * nc_curr) // SIMD_W
                var out_ptr = vtcm.cc_out(gi * nk_slots).unsafe_bitcast[
                    Float16
                ]()
                for k in range(1, num_k_tiles):
                    var part = vtcm.cc_out(gi * nk_slots + k).unsafe_bitcast[
                        Float16
                    ]()
                    for chunk in range(Int(thread_id), total_chunks, NUM_HVX):
                        var off = chunk * SIMD_W
                        (out_ptr.unsafe_offset(off)).unsafe_store(
                            out_ptr.unsafe_offset(off).unsafe_load[
                                width=SIMD_W
                            ]()
                            + part.unsafe_offset(off).unsafe_load[
                                width=SIMD_W
                            ]()
                        )
        sync_threads(thread_id)


@inline(.always)
def finalize_generic_tile(
    vtcm: MatmulGenericVtcm,
    slot: Int,
    mc_curr: Int,
    nc_curr: Int,
    thread_id: UInt32,
):
    """Unpacks batch tile `slot`'s crouton accumulator to row-major Cc_crouton.

    Dragonfly QAIC — reads vtcm.cc_out(slot) (crouton domain) and writes the
    row-major result into the shared vtcm.Cc_crouton, which `_store_tile` then
    reads and stores to user C. Sequential per tile (each `_store_tile` ends in
    a sync before the next tile's finalize reuses Cc_crouton).
    """
    var cc_flat_tile = hmx_flat_dims_yd(mc_curr, nc_curr)
    var cc_cr_tile = hmx_crouton_dims_from_flat(cc_flat_tile)
    if thread_id < UInt32(NUM_CROUTON_HVX):
        comptime for rep in range(CONVERT_REPLICATION):
            var eff_tid = Int32(Int(thread_id) + rep * NUM_CROUTON_HVX)
            _ = hmx_matmul_crouton_to_rm_16b(
                vtcm.Cc_crouton,
                vtcm.cc_out(slot),
                Pointer(to=cc_flat_tile).unsafe_bitcast[UInt8](),
                Pointer(to=cc_cr_tile).unsafe_bitcast[UInt8](),
                eff_tid,
            )
    sync_threads(thread_id)
