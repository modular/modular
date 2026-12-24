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
"""DragonflyMatmulUniversal: HMX matmul controller (generic per-NSP tile backend).

Every NSP owns a disjoint block of output tiles — no prologue, no multicast, no
shared operand, no cross-NSP sync. Each NSP runs a (k-outer, tile-inner) BATCHED
k-loop over a group of tiles that share its current m-row, croutonizing A once
per k-slice and reusing it across the whole batch (croutonizing B fresh per
tile, or reading a pre-packed / auto-prepacked crouton grid). M/N tails are
handled by per-tile bounds clamping in the k-loop.
"""

from extensibility import Storable
from layout.coord import Coord
from std.math import ceildiv
from ..pipeline import sync_threads_nsp_group
from qaic_max.sync import sync_threads
from .matmul_smem_alloc import (
    MatmulGenericVtcm,
    generic_batch_size,
)
from .matmul_universal_impl import (
    NUM_HVX,
    _prepack_b_into_scratch,
    run_matmul_generic_batch,
    finalize_generic_tile,
)

# The sole matmul backend. Retained as a named constant (rather than inlined)
# because callers thread it through `matmul_universal_combined_kernel`'s
# `kernel_kind` parameter for specialization identity / API stability.
comptime MATMUL_GENERIC_KIND: Int = 3


@inline(.never)
def _store_tile[
    dtype: DType,
    store_w: Int,
](
    Cc_out: Pointer[UInt8, MutUnsafeAnyOrigin],
    C_dev: Some[Storable],
    row_base: Int,
    col_start: Int,
    mc_write: Int,
    nc_real: Int,
    nc_curr: Int,
    thread_id: UInt32,
):
    """Writes each vector of the finished tile in Cc_out (VTCM) to `C_dev`.

    HVX threads split rows round-robin and pass the nc_real real columns of
    each row to `C_dev.store`, in store_w chunks then scalars, so it never
    sees a padded row or column. A row is walked on its own because the tail
    N-tile need not be a multiple of store_w wide, so a flat chunk could
    cross into the next row. The HMX thread has no HVX context, so it stores
    nothing. Final sync is Invariant 7 (always executed): the next tile
    reuses Cc_out after it.
    """
    comptime assert (
        type_of(C_dev).dtype == dtype
    ), "C_dev must have the matmul dtype"
    if thread_id < UInt32(NUM_HVX):
        var tile = Cc_out.unsafe_bitcast[Scalar[dtype]]()
        var nc_wide = nc_real - nc_real % store_w
        for r in range(Int(thread_id), mc_write, NUM_HVX):
            var row_ptr = tile.unsafe_offset(r * nc_curr)
            for c in range(0, nc_wide, store_w):
                C_dev.store[store_w](
                    Coord(row_base + r, col_start + c),
                    rebind[SIMD[type_of(C_dev).dtype, store_w]](
                        row_ptr.unsafe_offset(c).unsafe_load[width=store_w]()
                    ),
                )
            for c in range(nc_wide, nc_real):
                C_dev.store[1](
                    Coord(row_base + r, col_start + c),
                    rebind[Scalar[type_of(C_dev).dtype]](
                        row_ptr.unsafe_offset(c).unsafe_load[width=1]()
                    ),
                )
    sync_threads(thread_id)  # Invariant 7


struct DragonflyMatmulUniversal[
    dtype: DType,
    b_transposed: Bool,
    b_packed: Bool = False,
    b_auto_prepack: Bool = False,
    b_mxfp6: Bool = False,
    b_mxfp6_fixed_grid: Bool = False,
    b_mxfp4: Bool = False,
    b_mxfp8: Bool = False,
    b_packed_2d_dma: Bool = False,
]:
    """Generic per-NSP tile matmul controller.

    Every NSP owns a disjoint block of output tiles: no prologue, no multicast,
    no shared operand, no cross-NSP sync (an NSP with no tiles simply exits, so
    partial NSP participation cannot hang). Each NSP runs a (k-outer,
    tile-inner) BATCHED k-loop over a group of tiles sharing its current m-row,
    croutonizing A once per k-slice and reusing it across the batch. B is
    croutonized fresh per tile (all flags False), read from a caller-packed
    crouton grid (`b_packed`), croutonized once into a shared grid by an
    in-kernel cross-NSP prepack (`b_auto_prepack`), or read from a caller-
    supplied MXFP6-compressed tile-major grid and HVX-decompressed per tile
    (`b_mxfp6` — mutually exclusive with the other two; see
    `run_matmul_generic_batch`'s b_mxfp6 docs; `b_mxfp6_fixed_grid` selects
    which fixed on-disk MXFP grid a compressed-B flag reads — see `_dma_b`'s
    docs — and is meaningless when both are False). `b_mxfp4` is `b_mxfp6`'s
    MXFP4 counterpart (`qaic.mxfp4`'s fixed grid, the M3.1 experts' format;
    also requires `b_mxfp6_fixed_grid=True`, whose CHUNK_K-alignment
    constraint the two formats share), and `b_mxfp8` the MXFP8 one
    (`qaic.mxfp8`'s fixed grid, the M3.1 linears' format). With `b_packed`,
    `b_packed_2d_dma` reads each B tile with one native 2-D DMA descriptor
    (see `_dma_b`). M/N tails are handled by per-tile bounds clamping.

    The controller writes no output itself. HVX threads hand each finished
    output vector to `C_dev`, as `C_dev.store[w](Coord(row, col), vals)` for
    the `w` columns from `col` of output row `row`. `C_dev` must have the
    matmul's `dtype`. The calls cover the `[M_real, N_real]` output exactly
    once and never a padded row or column.
    """

    @staticmethod
    def run(
        A_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
        B_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
        b_scratch: Pointer[UInt8, MutUnsafeAnyOrigin],
        M_real: Int,
        K_real: Int,
        N_real: Int,
        M_pad: Int,
        K_pad: Int,
        N_pad: Int,
        MC: Int,
        KC: Int,
        NC: Int,
        num_cores: Int,
        NC_per_nsp: Int,
        nsp_id: Int,
        thread_id: UInt32,
        is_hmx: Bool,
        C_dev: Some[Storable],
    ):
        # Each NSP owns a disjoint block of output tiles. No prologue /
        # multicast / shared operand: every NSP independently runs a (k-outer,
        # tile-inner) BATCHED k-loop over a group of tiles that share its
        # current m-row, croutonizing A once per k-slice and reusing it across
        # the whole batch (croutonizing B fresh per tile). There is NO cross-NSP
        # sync in this backend, so an NSP with no tiles simply exits — partial
        # NSP participation cannot hang.
        var num_m_tiles = ceildiv(M_pad, MC)
        var num_n_tiles = ceildiv(N_pad, NC)
        var num_k_tiles = ceildiv(K_pad, KC)

        # Largest tile-batch whose per-tile C accumulators fit VTCM alongside
        # A (2 bufs) + B (depth-4 ring, 5 bufs) + shared landing pad. A batch
        # never spans more than one m-row, so cap at num_n_tiles (avoids
        # allocating more accumulator slots than any m-row can use).
        var slots = generic_batch_size(MC, KC, NC)
        var batch_cap = min(slots, num_n_tiles)
        if batch_cap < 1:
            batch_cap = 1
        var total_output_tiles = num_m_tiles * num_n_tiles
        var tiles_per_nsp = ceildiv(total_output_tiles, num_cores)

        # With several cores and k-slices, each core starts at its own
        # k-slice (see `run_matmul_generic_batch`), which needs one
        # accumulator per k-slice. Taken when that still batches every tile
        # the plain fold would.
        var nk_slots = 1
        var k_rot = 0
        if (
            num_cores > 1
            and num_k_tiles > 1
            and slots // num_k_tiles >= min(batch_cap, tiles_per_nsp)
        ):
            nk_slots = num_k_tiles
            k_rot = nsp_id % num_k_tiles
            batch_cap = min(slots // num_k_tiles, num_n_tiles)
        var vtcm = MatmulGenericVtcm(MC, KC, NC, batch_cap * nk_slots)

        # B source for the tile sweep. Two orthogonal, mutually-exclusive
        # "already-crouton" modes feed run_matmul_generic_batch[..., True]
        # (its `b_scratch` slot is read as a tile-major crouton grid); the
        # default fresh mode feeds run_matmul_generic_batch[..., False] (raw
        # B_dev, croutonized per tile):
        #
        #   Self.b_packed=True (caller-packed): B_dev is ALREADY in the
        #     tile-major crouton layout (produced host-side by the caller,
        #     e.g. grouped matmul's b_form="packed"). Read it DIRECTLY — no
        #     in-kernel prepack, no barrier.
        #
        #   Self.b_auto_prepack=True (in-kernel prepack of raw B): B croutons
        #     depend only on (k, n), not m, so an NSP owning tiles from >1
        #     m-row would otherwise re-croutonize the same (k, n) B tiles once
        #     per owned m-row. Instead every NSP croutonizes a disjoint
        #     round-robin slice of B ONCE into the shared tile-major
        #     `b_scratch` grid, a single cross-NSP barrier fences the writes,
        #     and the tile sweep reads the pre-packed grid. The HOST
        #     (adapter.mojo) enables this comptime flag only when num_m_tiles
        #     is large enough to amortize the one-time prepack, and only then
        #     allocates a real `b_scratch`; so here the prepack runs
        #     UNCONDITIONALLY (the sweep always consumes the packed grid — a
        #     num_m_tiles guard would leave num_m_tiles==1 reading an
        #     uninitialized grid). This block and MatmulGenericVtcm above run
        #     for EVERY NSP — including ones owning zero output tiles — so
        #     every NSP reaches the barrier (else it deadlocks).
        #
        # All flags False (production / default) leaves B_dev and the
        # original per-tile-croutonize path untouched. The three flags are
        # mutually exclusive (each names a different B-tile source format).
        comptime assert (
            Self.b_packed or not Self.b_packed_2d_dma
        ), "b_packed_2d_dma reads the caller-packed grid (b_packed = True)"
        comptime assert not (Self.b_packed and Self.b_auto_prepack), (
            "b_packed (caller already packed B) and b_auto_prepack"
            " (in-kernel prepack of raw B) are mutually exclusive"
        )
        comptime assert not (Self.b_packed and Self.b_mxfp6), (
            "b_packed (caller already packed B) and b_mxfp6 (caller supplied"
            " MXFP6-compressed B) are mutually exclusive"
        )
        comptime assert not (Self.b_auto_prepack and Self.b_mxfp6), (
            "b_auto_prepack (in-kernel prepack of raw B) and b_mxfp6 (caller"
            " supplied MXFP6-compressed B) are mutually exclusive"
        )
        comptime assert not (
            Self.b_mxfp4
            and (Self.b_packed or Self.b_auto_prepack or Self.b_mxfp6)
        ), (
            "b_mxfp4 (caller-supplied MXFP4-compressed fixed grid) is"
            " mutually exclusive with b_packed, b_auto_prepack, and b_mxfp6"
        )
        comptime assert not (
            Self.b_mxfp8
            and (
                Self.b_packed
                or Self.b_auto_prepack
                or Self.b_mxfp6
                or Self.b_mxfp4
            )
        ), (
            "b_mxfp8 (caller-supplied MXFP8-compressed fixed grid) is"
            " mutually exclusive with b_packed, b_auto_prepack, b_mxfp6, and"
            " b_mxfp4"
        )
        comptime assert not (
            Self.b_mxfp6_fixed_grid
            and not (Self.b_mxfp6 or Self.b_mxfp4 or Self.b_mxfp8)
        ), (
            "b_mxfp6_fixed_grid selects which fixed on-disk MXFP grid"
            " b_mxfp6/b_mxfp4/b_mxfp8 reads and requires one of them"
        )
        var b_read_ptr = B_dev
        comptime if Self.b_auto_prepack:
            _prepack_b_into_scratch[Self.b_transposed](
                is_hmx,
                thread_id,
                B_dev,
                b_scratch,
                vtcm.Bc_raw0,
                vtcm.Bc_raw1,
                vtcm.Bc_crouton,
                num_k_tiles,
                num_n_tiles,
                KC,
                NC,
                K_real,
                N_real,
                nsp_id,
                num_cores,
            )
            var nsp_mask = (UInt32(1) << UInt32(num_cores)) - 1
            if num_cores > 1:
                sync_threads_nsp_group(thread_id, nsp_mask)
            else:
                sync_threads(thread_id)
            b_read_ptr = b_scratch
        # Self.b_packed=True or Self.b_mxfp6=True: b_read_ptr stays B_dev (the
        # caller's already-packed crouton grid, or MXFP6-compressed tile-major
        # grid), fed into the matching consumer's b_scratch slot below.

        # ceildiv (not floor) + bounds-check: floor drops the trailing
        # total % num_cores tiles; contiguous per-NSP blocks with a
        # bounds-check cover every tile exactly once (all 5 threads of an NSP
        # take the same branch, so team barriers stay balanced).
        var block_start = nsp_id * tiles_per_nsp
        var block_end = block_start + tiles_per_nsp
        if block_end > total_output_tiles:
            block_end = total_output_tiles

        # Walk this NSP's contiguous tile block, forming batches of
        # consecutive tiles that share an m-row and have real columns.
        var t = block_start
        while t < block_end:
            var m_idx, n_start = divmod(t, num_n_tiles)

            # Grow the batch: consecutive tiles, same m_idx, nc_real > 0, up
            # to batch_cap. (m_idx / n / nc_real are deterministic from tile
            # coords + N_real, so all 5 NSP threads compute the same `cnt` and
            # stay barrier-balanced.)
            var cnt = 0
            var tt = t
            while tt < block_end and cnt < batch_cap:
                var mi = tt // num_n_tiles
                if mi != m_idx:
                    break
                var ni = tt % num_n_tiles
                var col = ni * NC
                if N_real - col <= 0:
                    # N-padding tile: real cols in an m-row are a prefix, so
                    # this ends the batch (any real prefix is processed).
                    break
                cnt += 1
                tt += 1

            if cnt == 0:
                # Leading tile is entirely N-padding (or m changed with no
                # real cols): skip it (produces no output) and advance.
                t += 1
                continue

            # Packed consumer (b_packed=True | b_auto_prepack=True): the
            # k-loop reads already-crouton (k, n) tiles from its `b_scratch`
            # slot, so pass `b_read_ptr` there (the caller's packed B_dev for
            # b_packed, or the prepacked grid for b_auto_prepack). The MXFP6 /
            # MXFP4 / MXFP8 consumers (b_mxfp6 | b_mxfp4 | b_mxfp8) read
            # compressed (k, n) tiles
            # from the same slot and HVX-decompress them per tile. The raw
            # consumer (all flags False) reads raw tiles from `B_dev` (3rd arg)
            # and ignores the `b_scratch` slot. Each branch is comptime so only
            # ONE specialization compiles per kernel.
            comptime packed_read = Self.b_packed or Self.b_auto_prepack
            comptime mx_read = Self.b_mxfp6 or Self.b_mxfp4 or Self.b_mxfp8
            comptime if packed_read:
                run_matmul_generic_batch[
                    Self.dtype,
                    Self.b_transposed,
                    True,
                    b_packed_2d_dma=Self.b_packed_2d_dma,
                ](
                    vtcm,
                    A_dev,
                    B_dev,
                    m_idx,
                    n_start,
                    cnt,
                    MC,
                    KC,
                    NC,
                    num_k_tiles,
                    M_real,
                    K_real,
                    N_real,
                    M_pad,
                    N_pad,
                    thread_id,
                    is_hmx,
                    b_read_ptr,
                    num_n_tiles,
                    k_rot,
                    nk_slots,
                )
            elif mx_read:
                run_matmul_generic_batch[
                    Self.dtype,
                    Self.b_transposed,
                    False,
                    Self.b_mxfp6,
                    Self.b_mxfp6_fixed_grid,
                    Self.b_mxfp4,
                    Self.b_mxfp8,
                ](
                    vtcm,
                    A_dev,
                    B_dev,
                    m_idx,
                    n_start,
                    cnt,
                    MC,
                    KC,
                    NC,
                    num_k_tiles,
                    M_real,
                    K_real,
                    N_real,
                    M_pad,
                    N_pad,
                    thread_id,
                    is_hmx,
                    b_read_ptr,
                    num_n_tiles,
                    k_rot,
                    nk_slots,
                )
            else:
                run_matmul_generic_batch[Self.dtype, Self.b_transposed, False](
                    vtcm,
                    A_dev,
                    B_dev,
                    m_idx,
                    n_start,
                    cnt,
                    MC,
                    KC,
                    NC,
                    num_k_tiles,
                    M_real,
                    K_real,
                    N_real,
                    M_pad,
                    N_pad,
                    thread_id,
                    is_hmx,
                    b_read_ptr,
                    num_n_tiles,
                    k_rot,
                    nk_slots,
                )

            # Finalize + store each batch tile: unpack its crouton
            # accumulator (cc_out slot bi) to row-major Cc_crouton, then
            # store it. Sequential (each _store_tile ends in a sync before the
            # next tile reuses Cc_crouton).
            var row_base = m_idx * MC
            var mc_curr = M_pad - row_base
            if mc_curr > MC:
                mc_curr = MC
            var mc_write = M_real - row_base
            if mc_write > MC:
                mc_write = MC
            for bi in range(cnt):
                var n_idx = n_start + bi
                var col_start = n_idx * NC
                var nc_curr = N_pad - col_start
                if nc_curr > NC:
                    nc_curr = NC
                var nc_real = N_real - col_start
                if nc_real > nc_curr:
                    nc_real = nc_curr

                finalize_generic_tile(
                    vtcm, bi * nk_slots, mc_curr, nc_curr, thread_id
                )
                _store_tile[Self.dtype, 64](
                    vtcm.Cc_crouton,
                    C_dev,
                    row_base,
                    col_start,
                    mc_write,
                    nc_real,
                    nc_curr,
                    thread_id,
                )

            t += cnt
