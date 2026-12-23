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
"""HVX decode GEMV over the MXFP6 grid: `C[1, N] = A[1, K] @ dequant(B).T`.

Reads the checkpoint's fixed `(row-tile, K-chunk)` MXFP6 grid directly (the
layout `qaic.matmul.matmul_universal_impl._dma_b`'s `b_mxfp6_fixed_grid`
branch addresses) and never materializes fp16 weights. The tiled backend pads
M up to a 32-row crouton tile, croutonizes A, expands every B tile to fp16 in
VTCM and finalizes per tile -- fixed cost a single output row cannot amortize.

The grid needs no cross-lane work. A chunk holds 128 consecutive K values of
all 32 rows of one row-tile, with element `(row, k)` at
`64 * (k // 2) + 2 * row + (k % 2)`, so each 64-lane vector the chunk decoder
produces is two consecutive K values of all 32 rows, lane `2 * row + k2`. The
matching activation operand is the 32-bit pair `(A[k], A[k+1])` broadcast
across all 32 lane pairs: one multiply-accumulate per weight vector covers 32
output rows, and the only reduction is a pairwise fold of the accumulator at
the end of the row-tile.

Each of the four HVX threads owns whole row-tiles and issues its own weight
DMA, double-buffered a window ahead. Row-tiles are dealt to NSPs before
threads (`tile % num_cores`) to keep the per-NSP byte counts even, since DMA
rate is a per-NSP resource. The window pipeline runs flat across a thread's
whole tile list rather than restarting per tile, so only the first window is
unhidden.
"""

from extensibility import Storable
from layout.coord import Coord
from std.math import align_up, ceildiv
from std.memory import stack_allocation
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.vtcm import VTCMAllocator
from qaic_max._qaic_target_info import default_qaic_gpu_info
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)

from .mxfp6 import (
    HVX_FP16_VECTOR_LEN,
    MXFP6_MAX_SCALE_BYTE,
    MXFP6_MIN_FOLDED_SCALE_BYTE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    NUM_INPUT_HVX_VECS_PER_PACK,
    NUM_OUTPUT_HVX_VECS_PER_PACK,
    NUM_PACKS_PER_SWIZZLED_HVX_VEC,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    unpack_vecs,
    wide_chunk_scales,
)
from .elemwise import _gelu_gate_up_prod_row
from .matmul.epilogue import EpilogueStore, plain_store
from qaic_max.sync import sync_hvx_threads
from .utils import DRAGONFLY_VTCM_BYTES, extract_word, fmac_sf_hf, splat_word_hf
from qaic_max.dma import DMAOps, DMAPointer, UINT16_MAX_U32

comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()
comptime _LANES: Int = 64
comptime _HALF_LANES: Int = 32  # 32-bit words per HVX vector
comptime _TILE_ROWS: Int = 32
# Native K values one chunk covers, across all 32 rows of its row-tile.
comptime _CHUNK_K: Int = 128
comptime _CHUNK_BYTES: Int = Int(MXFP6_NUM_BYTES_PER_CHUNK)
# fp32 accumulator bytes reserved per compute thread.
comptime _ACC_BYTES: Int = _LANES * 4
# Int32 words one splatted activation pair takes (`_splat_activation`).
comptime _SPLAT_WORDS: Int = _HALF_LANES
# Whether the M=1 kernel splats its activation once per launch. The pass pays
# only where more HVX threads share it; on aic100 it costs more than the
# multiply-accumulate loop saves.
comptime _PRESPLAT: Bool = is_aic200()

# Chunks per weight DMA the `matmul.mxfp6` dispatch uses. `wins_per_tile =
# ceildiv(chunks_per_tile, win_chunks)` in `gemv_mxfp6_impl`, and the DMA size
# is separately clamped to `min(win_chunks, chunks_per_tile) * _CHUNK_BYTES`
# -- so any `win_chunks >= chunks_per_tile` degrades to one whole-tile DMA per
# tile regardless of the shape's actual chunk count, with no per-shape
# specialization needed.
#
# 168 is the largest chunks-per-tile value of any Gemma4 dense shape, so on
# aic200 every tile takes one whole-tile DMA.
#
# On ai100 the window is 24 chunks. A `bench_gemv_mxfp6.mojo` sweep over
# the four Gemma4 dense shapes and the 26B's K=2816 reaches its throughput
# plateau below 24, and whole-tile windows lose the mid-tile pipelining.
# 24 also lets the fused FFN's shared down projection
# (`ceildiv(inter, 128) <= win_chunks`) take the GEMV arm at every Gemma4
# 26B tensor-parallel degree, including TP=1's 2112-wide intermediate (17
# chunks). The double-buffered weight footprint at 24 is 0.6 MiB of the
# 8 MiB VTCM; the largest consumer, the FFN arm's 64-row scratch, stays
# under 1.8 MiB.
comptime MXFP6_GEMV_WIN_CHUNKS: Int = 168 if is_aic200() else 24


def gemv_mxfp6_vtcm_bytes[
    win_chunks: Int, fold_gelu_gate_up: Bool = False
](K: Int, rows: Int = 1) -> Int:
    """Scratch the kernel needs: B double buffers, staged A, accumulators,
    and for the M=1 kernel with `_PRESPLAT` A splatted
    (`_splat_activation`).

    Folding the gate/up activation adds a double-buffered landing area for
    the `[1, 2*K]` input, ping-ponged across rows so row m+1's DMA can run
    while row m's is still being consumed into the staged activation.
    `rows` is the batched kernel's query-row count: it scales the staged
    activation and the accumulators, and nothing else -- the weight buffers
    are what they are because the weight is streamed once for all rows, and
    the gate/up landing area is two fixed-size buffers regardless of `rows`.
    It is a runtime argument rather than a parameter so the host dispatch can
    ask this question about a shape whose M it only knows at runtime.
    """
    var k_padded = ceildiv(K, _CHUNK_K) * _CHUNK_K
    var total = (
        _NUM_COMPUTE_THREADS * 2 * win_chunks * _CHUNK_BYTES
        + rows * align_up(k_padded * 2, HVX_VECTOR_SIZE)
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
    )
    # One row is the M=1 kernel; the batched band starts at two.
    comptime if _PRESPLAT:
        if rows == 1:
            total += k_padded // 2 * HVX_VECTOR_SIZE
    comptime if fold_gelu_gate_up:
        total += 2 * align_up(2 * K * 2, HVX_VECTOR_SIZE)
    return total


@always_inline
def gemv_mxfp6_early_reserve_bytes[
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
]() -> Int:
    """VTCM bytes occupied by every worker's early-round weight window."""
    return _NUM_COMPUTE_THREADS * win_chunks * _CHUNK_BYTES


@always_inline
def gemv_mxfp6_early_round_fits[win_chunks: Int](K: Int) -> Bool:
    """Whether the M=1 kernel's scratch stays below the slots its early
    round lands in (`gemv_mxfp6_early_slot`)."""
    return (
        gemv_mxfp6_vtcm_bytes[win_chunks](K)
        + gemv_mxfp6_early_reserve_bytes[win_chunks]()
        <= DRAGONFLY_VTCM_BYTES
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _splat_activation(
    dst: MutPointer[Int32, _],
    src: ImmPointer[Int32, _],
    num_pairs: Int,
    thread_id: Int,
):
    """Expands each of `num_pairs` staged activation pairs (two fp16 as one
    word) to a whole vector, `_SPLAT_WORDS` words apart, so the
    multiply-accumulate loop of `_gemv_chunk[splat=True]` loads it instead of
    extracting and splatting it for every row-tile. `num_pairs` is a multiple
    of `_HALF_LANES`; the HVX threads split it a vector of pairs at a time.
    """
    var out = dst.unsafe_bitcast[Float16]()
    for v in range(thread_id, num_pairs // _HALF_LANES, _NUM_COMPUTE_THREADS):
        var words = src.unsafe_load[
            width=_HALF_LANES, alignment=HVX_VECTOR_SIZE
        ](v * _HALF_LANES)
        comptime for i in range(_HALF_LANES):
            out.unsafe_store[width=_LANES, alignment=HVX_VECTOR_SIZE](
                (v * _HALF_LANES + i) * _LANES,
                splat_word_hf(extract_word[i](words)),
            )


@inline(.always)
def _gemv_chunk[
    splat: Bool = False
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
) -> SIMD[.float32, _LANES]:
    """Accumulates one chunk's contribution to its row-tile's 32 outputs.

    Traverses the chunk exactly as `mxfp6.decompress_chunk` does, but replaces
    its store of each decoded vector with a multiply-accumulate against the
    activation. `a` points at this chunk's first activation pair, splatted
    (`_splat_activation`) when `splat`.

    Each scale vector's 16 products are summed unscaled and the block scale is
    applied once to the fp32 partial, rather than to every weight in fp16.
    A power-of-two scale on an fp32 value is exact, and fp32 covers the whole
    E8M0 range, so wide scales need no separate path.
    """
    var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
        "MXFP6 block scale outside the range the decode covers",
    )
    var (folded, residual) = wide_chunk_scales(scale_bytes)
    # A chunk spans 64 activation pairs, so both operands stay in registers.
    var a_lo = SIMD[.int32, _HALF_LANES](0)
    var a_hi = SIMD[.int32, _HALF_LANES](0)
    comptime if not splat:
        a_lo = a.unsafe_load[width=_HALF_LANES](0)
        a_hi = a.unsafe_load[width=_HALF_LANES](_HALF_LANES)

    var out = acc
    var src_fp16_idx = HVX_FP16_VECTOR_LEN
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        var part = SIMD[.float32, _LANES](0)
        comptime for j in range(NUM_PACKS_PER_SWIZZLED_HVX_VEC):
            var src_vecs = StaticTuple[
                SIMD[.uint16, HVX_FP16_VECTOR_LEN],
                NUM_INPUT_HVX_VECS_PER_PACK,
            ](
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 0),
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 1),
                src.unsafe_bitcast[UInt16]().unsafe_load[
                    width=HVX_FP16_VECTOR_LEN
                ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 2),
            )
            src_fp16_idx += 3 * HVX_FP16_VECTOR_LEN

            var w = unpack_vecs(src_vecs)
            comptime for k in range(NUM_OUTPUT_HVX_VECS_PER_PACK):
                comptime pair = (
                    i * NUM_PACKS_PER_SWIZZLED_HVX_VEC + j
                ) * NUM_OUTPUT_HVX_VECS_PER_PACK + k
                var av: SIMD[.float16, _LANES]
                comptime if splat:
                    av = a.unsafe_bitcast[Float16]().unsafe_load[
                        width=_LANES, alignment=HVX_VECTOR_SIZE
                    ](pair * _LANES)
                elif pair < _HALF_LANES:
                    av = splat_word_hf(extract_word[pair](a_lo))
                else:
                    av = splat_word_hf(extract_word[pair - _HALF_LANES](a_hi))
                part = fmac_sf_hf[.float16, _LANES](
                    part, av, rebind[SIMD[.float16, _LANES]](w[k])
                )
        # The full block scale in fp32, in the multiply-accumulate's lane order.
        var scale = fmac_sf_hf[.float16, _LANES](
            SIMD[.float32, _LANES](0),
            rebind[SIMD[.float16, _LANES]](folded[i]),
            rebind[SIMD[.float16, _LANES]](residual[i]),
        )
        out = out + part * scale
    return out


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate[
    splat: Bool = False
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    num_chunks: Int,
):
    """Folds `num_chunks` back-to-back chunks into the thread's accumulator.

    `hexagon_hvx` is load-bearing: this drives a heavily unrolled HVX body from
    a runtime loop, the same shape `_decompress_mxfp6_b_tile_generic` needed it
    for. The accumulator travels through a scratch slot rather than in and out
    of the call, which keeps the runtime loop's live vector state to one place.
    """
    var acc = acc_slot.unsafe_load[width=_LANES](0)
    comptime CHUNK_WORDS = _CHUNK_K // 2 * (_SPLAT_WORDS if splat else 1)
    for c in range(num_chunks):
        acc = _gemv_chunk[splat](
            acc,
            buf.unsafe_offset(c * _CHUNK_BYTES),
            a.unsafe_offset(c * CHUNK_WORDS),
        )
    acc_slot.unsafe_store[width=_LANES](0, acc)


@inline(.always)
def _window_chunks[win_chunks: Int](w: Int, chunks_per_tile: Int) -> Int:
    """Chunks in window `w` of a tile: a full window, or the tail's remnant."""
    var n = chunks_per_tile - w * win_chunks
    return n if n < win_chunks else win_chunks


@inline(.always)
def _submit_window[
    win_chunks: Int
](
    thread_id: Int,
    tile: DMAPointer[UInt8, _],
    w: Int,
    chunks_per_tile: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
) -> UInt32:
    """Submits window `w` of the tile at `tile` into `dst`, returning its DMA
    handle. All three kernels running this pipeline -- M=1, batched, and the
    grouped GEMV -- prime it with window 0 and then run a window ahead, so the
    tail clamp lives here instead of at each of those six submit sites."""
    return DMAOps.submit_linear(
        UInt32(thread_id),
        tile.unsafe_offset(w * win_chunks * _CHUNK_BYTES),
        UInt32(_window_chunks[win_chunks](w, chunks_per_tile) * _CHUNK_BYTES),
        dst,
        True,
        0,
    )


@always_inline
def gemv_mxfp6_early_slot[
    win_chunks: Int
](thread_id: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """Where `gemv_mxfp6_issue_first` lands a thread's first window: the top
    of VTCM, above what the GEMV itself allocates."""
    var vtcm = VTCMAllocator()
    return vtcm.base.unsafe_offset(
        vtcm.size
        - (_NUM_COMPUTE_THREADS - thread_id) * win_chunks * _CHUNK_BYTES
    ).unsafe_origin_cast[MutUnsafeAnyOrigin]()


@always_inline
def _early_round_tiles(num_cores: Int) -> Int:
    """Tiles in the early round: one per worker on every core but the first
    and the last."""
    return max(num_cores - 2, 0) * _NUM_COMPUTE_THREADS


@always_inline
def _early_round_tile(nsp_id: Int, thread_id: Int, num_cores: Int) -> Int:
    """A worker's early-round tile, or -1 on the first and last cores."""
    if nsp_id == 0 or nsp_id >= num_cores - 1:
        return -1
    return (nsp_id - 1) + (num_cores - 2) * thread_id


@inline(.always)
def gemv_mxfp6_issue_first[
    num_cores: Int, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](B: DMAPointer[UInt8, _], K: Int, N: Int) -> UInt32:
    """Issues this worker's early-round window (the first of its early-round
    tile) into its `gemv_mxfp6_early_slot`, to pass as `first_handle` to a
    GEMV with `early_first_round`; `INVALID_UDMA_HANDLE` on the first and
    last cores and for a worker with no early-round tile. Those two cores
    run a layer launch's collectives and tail while the others idle, so the
    early round goes to the others and streams in ahead of the GEMV."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return INVALID_UDMA_HANDLE
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var tile = _early_round_tile(
        Int(npu_core_idx()), thread_id, effective_num_cores
    )
    if tile < 0 or tile >= ceildiv(N, _TILE_ROWS):
        return INVALID_UDMA_HANDLE
    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    return _submit_window[win_chunks](
        thread_id,
        B.unsafe_offset(tile * chunks_per_tile * _CHUNK_BYTES),
        0,
        chunks_per_tile,
        gemv_mxfp6_early_slot[win_chunks](thread_id),
    )


@always_inline
def _dealt_tile(
    ti: Int, lead: Int, early_tile: Int, first_tile: Int, tile_stride: Int
) -> Int:
    """A worker's `ti`-th tile: its early-round tile if it has one, then one
    every `tile_stride` from `first_tile`."""
    if ti < lead:
        return early_tile
    return first_tile + (ti - lead) * tile_stride


@inline(.always)
def gemv_mxfp6_impl[
    num_cores: Int,
    win_chunks: Int = 6,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
    early_first_round: Bool = False,
](
    C: Some[Storable],
    A: DMAPointer[Float16, _],
    B: DMAPointer[UInt8, _],
    K: Int,
    N: Int,
    first_handle: UInt32 = INVALID_UDMA_HANDLE,
):
    """`C[N] = A[K] @ dequant(B).T` over the fixed MXFP6 grid, for M=1,
    writing each output vector through `C.store`.

    Parameters:
        num_cores: Number of NSPs the row-tiles are dealt across.
        win_chunks: Chunks per DMA request. Sets both the transfer size and
            the pipeline's granularity; the transfer has to stay large enough
            that the request is not dominated by its own fixed cost.
        fold_gelu_gate_up: When True, `A` is the MLP's `gate_up` `[1, 2*K]`
            and the activation staging computes
            `A[k] = gelu(gate_up[k]) * (gate_up[K+k] * gelu_scale)` in place
            of a plain copy -- so the split, the activation and the multiply
            all disappear into this kernel and their intermediate never
            reaches DDR. Mirrors `gemv_impl`'s fold on the fp16 side, down to
            sharing `_gelu_gate_up_prod_row`.
        gelu_scale: The fp16 loss-scale applied to the up half. Only read when
            folding.
        early_first_round: When True, the first round of tiles goes to the
            cores between the first and the last only, their first windows
            landing in `gemv_mxfp6_early_slot` (see
            `gemv_mxfp6_issue_first`), and the rest go to every core.

    Args:
        C: Output, shape [N], written as `C.store[w](Coord(0, j), vals)` for
            each run of output elements from `j`. The calls cover the N
            outputs exactly once.
        A: Activation, fp16, shape [K] -- or `gate_up` `[2*K]` when
            folding. Read only by DMA.
        B: MXFP6 grid, read only by DMA: `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)`
            chunks, `MXFP6_NUM_BYTES_PER_CHUNK` bytes each.
        K: Inner dimension.
        N: Output dimension.
        first_handle: With `early_first_round`, the transfer
            `gemv_mxfp6_issue_first` started for this worker; a worker with
            an early-round tile and no handle issues it here.
    """
    comptime assert type_of(C).dtype == .float16, "C must have the GEMV dtype"
    comptime WIN_BYTES = win_chunks * _CHUNK_BYTES
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    # `num_cores` is the requested launch width, not the live NSP count
    # after the driver's clamp -- see `matmul/adapter.mojo` for why this
    # re-derives it rather than dealing tiles by the raw value.
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var num_tiles = ceildiv(N, _TILE_ROWS)
    var wins_per_tile = ceildiv(chunks_per_tile, win_chunks)

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * WIN_BYTES)
    var a_vtcm = vtcm.alloc(k_padded * 2)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(
        thread_id * _ACC_BYTES
    ).unsafe_bitcast[Float32]()
    var a_splat = vtcm.alloc(
        k_padded // 2 * HVX_VECTOR_SIZE if _PRESPLAT else 0
    ).unsafe_bitcast[Int32]()
    # Thread 0 stages `gate_up` here before folding it into `a_vtcm`; every
    # thread allocates it so the layout is identical across threads.
    var gate_up_buf = vtcm.alloc(2 * K * 2 if fold_gelu_gate_up else 0)
    debug_assert(
        gemv_mxfp6_vtcm_bytes[win_chunks, fold_gelu_gate_up](K) <= vtcm.size,
        "gemv_mxfp6 scratch exceeds the VTCM budget",
    )
    comptime if early_first_round:
        debug_assert(
            vtcm.used() + _NUM_COMPUTE_THREADS * WIN_BYTES <= vtcm.size,
            "gemv_mxfp6 scratch reaches the early-round slots",
        )

    # Thread 0 stages the activation once per NSP. Its transfer is submitted
    # before any weight window, so the windows queue behind it and stream in
    # while thread 0 waits for it.
    var h_a: UInt32 = 0
    if thread_id == 0:
        comptime if fold_gelu_gate_up:
            h_a = DMAOps.submit_linear(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                UInt32(2 * K * 2),
                gate_up_buf,
                True,
                0,
            )
        else:
            h_a = DMAOps.submit_linear(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                UInt32(K * 2),
                a_vtcm,
                True,
                0,
            )
    sync_hvx_threads(UInt32(thread_id))

    # NSPs before threads: the weight stream is a per-NSP resource, so the
    # per-NSP tile count is what bounds the slowest core.
    var first_tile = nsp_id + effective_num_cores * thread_id
    var tile_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    var early_tile = -1
    comptime if early_first_round:
        first_tile += _early_round_tiles(effective_num_cores)
        early_tile = _early_round_tile(nsp_id, thread_id, effective_num_cores)
        if early_tile >= num_tiles:
            early_tile = -1
    var lead = 1 if early_tile >= 0 else 0
    var my_tiles = lead
    if first_tile < num_tiles:
        my_tiles += ceildiv(num_tiles - first_tile, tile_stride)
    var total_wins = my_tiles * wins_per_tile
    var early_slot = gemv_mxfp6_early_slot[win_chunks](thread_id)

    var handle: UInt32 = 0
    if lead == 1:
        handle = first_handle
        if handle == INVALID_UDMA_HANDLE:
            handle = _submit_window[win_chunks](
                thread_id,
                B.unsafe_offset(early_tile * tile_bytes),
                0,
                chunks_per_tile,
                early_slot,
            )
    elif my_tiles > 0:
        handle = _submit_window[win_chunks](
            thread_id,
            B.unsafe_offset(first_tile * tile_bytes),
            0,
            chunks_per_tile,
            bufs,
        )

    # The K tail past `K` is zeroed so the grid's padded last chunk cannot
    # contribute, and the `sync_hvx_threads` barrier publishes it -- DMA/HMX
    # threads have already returned, so a barrier spanning them would
    # deadlock.
    if thread_id == 0:
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        _ = DMAOps.wait(h_a)
        comptime if fold_gelu_gate_up:
            _gelu_gate_up_prod_row[gelu_scale=gelu_scale](
                a_f16, gate_up_buf.unsafe_bitcast[Float16](), K
            )
        for k in range(K, k_padded):
            a_f16.unsafe_offset(k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    comptime if _PRESPLAT:
        _splat_activation(
            a_splat, a_vtcm.unsafe_bitcast[Int32](), k_padded // 2, thread_id
        )
        sync_hvx_threads(UInt32(thread_id))
    var a_src = a_splat if _PRESPLAT else a_vtcm.unsafe_bitcast[Int32]()
    if my_tiles == 0:
        return

    for wi in range(total_wins):
        var ti = wi // wins_per_tile
        var w = wi - ti * wins_per_tile
        var cur = bufs.unsafe_offset((wi & 1) * WIN_BYTES)
        if wi == 0 and lead == 1:
            cur = early_slot

        var next_handle: UInt32 = 0
        if wi + 1 < total_wins:
            var ti_n = (wi + 1) // wins_per_tile
            next_handle = _submit_window[win_chunks](
                thread_id,
                B.unsafe_offset(
                    _dealt_tile(ti_n, lead, early_tile, first_tile, tile_stride)
                    * tile_bytes
                ),
                (wi + 1) - ti_n * wins_per_tile,
                chunks_per_tile,
                bufs.unsafe_offset((1 - (wi & 1)) * WIN_BYTES),
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if w == 0:
            acc_slot.unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var nch = _window_chunks[win_chunks](w, chunks_per_tile)
        _gemv_accumulate[splat=_PRESPLAT](
            acc_slot,
            cur,
            a_src.unsafe_offset(
                w
                * win_chunks
                * (_CHUNK_K // 2)
                * (_SPLAT_WORDS if _PRESPLAT else 1)
            ),
            nch,
        )

        if w + 1 == wins_per_tile:
            # Accumulator lane `r` holds (row r, even K) and lane `32 + r`
            # holds (row r, odd K) -- the multiply-accumulate splits its
            # result pair that way -- so the whole reduction is one add.
            var halves = acc_slot.unsafe_load[width=_LANES](0).split()
            var rows = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
                SIMD[.float32, _HALF_LANES]
            ](halves[1])
            var row0 = (
                _dealt_tile(ti, lead, early_tile, first_tile, tile_stride)
                * _TILE_ROWS
            )
            if row0 + _TILE_ROWS <= N:
                C.store[_HALF_LANES](
                    Coord(0, row0),
                    rebind[SIMD[type_of(C).dtype, _HALF_LANES]](
                        rows.cast[.float16]()
                    ),
                )
            else:
                for r in range(N - row0):
                    C.store[1](
                        Coord(0, row0 + r),
                        rebind[Scalar[type_of(C).dtype]](
                            rows[r].cast[.float16]()
                        ),
                    )


@inline(.never)
def gemv_mxfp6_kernel[
    num_cores: Int,
    win_chunks: Int = 6,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_mxfp6_impl[
        num_cores,
        win_chunks=win_chunks,
        fold_gelu_gate_up=fold_gelu_gate_up,
        gelu_scale=gelu_scale,
    ](plain_store(C, 1, N), A, B, K, N)


@inline(.never)
def gemv_mxfp6_kernel[
    num_cores: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = 6,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
):
    gemv_mxfp6_impl[
        num_cores,
        win_chunks=win_chunks,
        fold_gelu_gate_up=fold_gelu_gate_up,
        gelu_scale=gelu_scale,
    ](EpilogueStore(C, 1, N, epilogue), A, B, K, N)


@inline(.never)
def gemv_mxfp6_store_kernel[
    num_cores: Int, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](
    C: Some[Storable],
    A: DMAPointer[Float16, _],
    B: DMAPointer[UInt8, _],
    K: Int,
    N: Int,
):
    """`gemv_mxfp6_kernel` for device code, writing `C` through its `store`.

    It can't be an overload of `gemv_mxfp6_kernel`:
    `compile_function[gemv_mxfp6_kernel[...]]` names a kernel without its
    arguments, so it can't choose between an overload that takes a pointer and
    one that takes `Some[Storable]`.
    """
    gemv_mxfp6_impl[num_cores, win_chunks=win_chunks](C, A, B, K, N)


@inline(.never)
def gemv_mxfp6_early_kernel[
    num_cores: Int, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: DMAPointer[Float16, _],
    B: DMAPointer[UInt8, _],
    K: Int,
    N: Int,
    first_handle: UInt32,
):
    """`gemv_mxfp6_kernel` with `early_first_round`, taking the worker's
    `gemv_mxfp6_issue_first` handle."""
    gemv_mxfp6_impl[
        num_cores,
        win_chunks=win_chunks,
        early_first_round=True,
    ](plain_store(C, 1, N), A, B, K, N, first_handle)


def gemv_mxfp6[
    num_cores: Int, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    ctx: DeviceContext,
) raises:
    """Decode `C[N] = A @ dequant(B).T` over the MXFP6 grid, one submit."""
    var compiled = ctx.compile_function[
        gemv_mxfp6_kernel[num_cores=num_cores, win_chunks=win_chunks]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C,
        A,
        B,
        K,
        N,
    )


def gemv_mxfp6_gelu_gate_up[
    num_cores: Int, gelu_scale: Float64, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    ctx: DeviceContext,
) raises:
    """Decode down-projection over the MXFP6 grid with the gate/up fold.

    `C[N] = prod @ dequant(W_down).T` where
    `prod[k] = gelu(gate_up[k]) * (gate_up[K+k] * gelu_scale)`, with `prod`
    built inside the kernel's activation staging -- one submit, and the
    intermediate never reaches DDR. `gate_up` is `[1, 2*K] = [gate|up]`.
    The MXFP6 counterpart of `gemv.gemv_gelu_gate_up`.
    """
    comptime npu_fn = gemv_mxfp6_kernel[
        num_cores=num_cores,
        win_chunks=win_chunks,
        fold_gelu_gate_up=True,
        gelu_scale=gelu_scale,
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C,
        gate_up,
        W_down,
        K,
        N,
    )


# Vector registers per HVX thread: the register file over the vector width.
comptime _HVX_VECTOR_REGS: Int = default_qaic_gpu_info().max_registers_per_block // (
    HVX_VECTOR_SIZE * 8
)
# Vector registers one step of the batched fold holds besides its rows: the
# packed source, the unpack masks, the scale decode and the weights. Read
# from the spill-free row counts of each target's asm.
comptime _BATCHED_STEP_VECS: Int = 23 if is_aic200() else 19
# Activation pairs one chunk covers, per row.
comptime _PAIRS_PER_CHUNK: Int = _CHUNK_K // 2


def _batched_pack_steps(M: Int) -> Int:
    """Returns how many runtime-loop steps the batched fold takes per pack.

    One step is one unrolled block. Besides `_BATCHED_STEP_VECS`, it holds
    four vectors per row (the accumulator and partial pairs) and the splats
    the scheduler hoists, one per row and weight vector of the step. Two
    steps per pack halve the splats. The whole pack fits the register file
    while `free >= 4` and half a pack while `free >= 0`. Past that both
    spill, and the whole pack measured faster.

    Args:
        M: Query rows.

    Returns:
        1 or 2.
    """
    var free = _HVX_VECTOR_REGS - _BATCHED_STEP_VECS - 4 * M
    return 2 if 0 <= free < 4 else 1


@inline(.always)
def _stage_chunk_rows[
    M: Int
](
    stage: Pointer[Int32, MutUnsafeUntrackedOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
):
    """Copies the `M` rows' activation words for one chunk to `stage`, row
    `m`'s `_PAIRS_PER_CHUNK` words at `m * _PAIRS_PER_CHUNK`.

    Scalar loads from VTCM are slow and do not overlap.
    Moved to a stack buffer as whole vectors, the fold's per-word loads hit
    the data cache instead (as in `glm53.dsa_decode_core`).
    """
    comptime for m in range(M):
        comptime for h in range(_PAIRS_PER_CHUNK // _HALF_LANES):
            stage.unsafe_offset(m * _PAIRS_PER_CHUNK).unsafe_store[
                width=_HALF_LANES, alignment=HVX_VECTOR_SIZE
            ](
                h * _HALF_LANES,
                a.unsafe_offset(m * a_row_pairs).unsafe_load[width=_HALF_LANES](
                    h * _HALF_LANES
                ),
            )


@inline(.always)
def _gemv_chunk_batched[
    M: Int
](
    mut acc: StaticTuple[SIMD[.float32, _LANES], M],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    stage: Pointer[Int32, MutUnsafeUntrackedOrigin],
):
    """Accumulates one chunk into all `M` query rows' 32-row accumulators.

    Traverses the chunk exactly as `_gemv_chunk` does. The only thing that
    scales with `M` is the multiply-accumulate: the chunk is read once, its
    64 weight vectors are unpacked once, then applied to every row. Each row
    sums and scales its partials in `_gemv_chunk`'s order, so its result is
    bit-identical to an M=1 launch's. `stage` holds the chunk's activation
    words (`_stage_chunk_rows`).

    The scale vectors and the packs (or half packs, `_batched_pack_steps`)
    are runtime loops. With more of the chunk in one block, the scheduler
    hoists the activation splats of every row and spills them, and the
    frame overflows the thread stack without a fault, which hangs the
    kernel (as `grouped_gemv_mxfp4._gemv_chunk_mxfp4_batched_scaled` did).
    Keep them runtime loops even where a style rule asks for `comptime for`.
    """
    var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
        "MXFP6 block scale outside the range the decode covers",
    )
    comptime PAIRS_PER_SCALE_VEC = (
        NUM_PACKS_PER_SWIZZLED_HVX_VEC * NUM_OUTPUT_HVX_VECS_PER_PACK
    )
    comptime PACK_FP16 = NUM_INPUT_HVX_VECS_PER_PACK * HVX_FP16_VECTOR_LEN
    comptime SCALE_BYTES_PER_VEC = (
        HVX_VECTOR_SIZE // NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
    )
    comptime STEPS = _batched_pack_steps(M)
    comptime VECS_PER_STEP = NUM_OUTPUT_HVX_VECS_PER_PACK // STEPS
    for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        # Scale vector `i` is the first one of the bytes from `32 * i` on,
        # which keeps the decoded scales out of a runtime-indexed tuple.
        var (folded, residual) = wide_chunk_scales(
            src.unsafe_load[width=HVX_VECTOR_SIZE](i * SCALE_BYTES_PER_VEC)
        )
        var part = StaticTuple[SIMD[.float32, _LANES], M](
            fill=SIMD[.float32, _LANES](0)
        )
        for js in range(NUM_PACKS_PER_SWIZZLED_HVX_VEC * STEPS):
            var j = js // STEPS
            comptime for step in range(STEPS):
                if js % STEPS != step:
                    continue
                var src_fp16_idx = HVX_FP16_VECTOR_LEN + PACK_FP16 * (
                    i * NUM_PACKS_PER_SWIZZLED_HVX_VEC + j
                )
                var src_vecs = StaticTuple[
                    SIMD[.uint16, HVX_FP16_VECTOR_LEN],
                    NUM_INPUT_HVX_VECS_PER_PACK,
                ](
                    src.unsafe_bitcast[UInt16]().unsafe_load[
                        width=HVX_FP16_VECTOR_LEN
                    ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 0),
                    src.unsafe_bitcast[UInt16]().unsafe_load[
                        width=HVX_FP16_VECTOR_LEN
                    ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 1),
                    src.unsafe_bitcast[UInt16]().unsafe_load[
                        width=HVX_FP16_VECTOR_LEN
                    ](src_fp16_idx + HVX_FP16_VECTOR_LEN * 2),
                )
                var w = unpack_vecs(src_vecs)
                comptime for kk in range(VECS_PER_STEP):
                    comptime k = step * VECS_PER_STEP + kk
                    var pair = (
                        i * PAIRS_PER_SCALE_VEC
                        + j * NUM_OUTPUT_HVX_VECS_PER_PACK
                        + k
                    )
                    var weight = rebind[SIMD[.float16, _LANES]](w[k])
                    comptime for m in range(M):
                        part[m] = fmac_sf_hf[.float16, _LANES](
                            part[m],
                            splat_word_hf(
                                stage.unsafe_offset(
                                    m * _PAIRS_PER_CHUNK + pair
                                ).unsafe_load()
                            ),
                            weight,
                        )
        var scale = fmac_sf_hf[.float16, _LANES](
            SIMD[.float32, _LANES](0),
            rebind[SIMD[.float16, _LANES]](folded[0]),
            rebind[SIMD[.float16, _LANES]](residual[0]),
        )
        comptime for m in range(M):
            acc[m] = acc[m] + part[m] * scale


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_batched[
    M: Int
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """Folds `num_chunks` back-to-back chunks into all `M` accumulators.

    `hexagon_hvx` for the same reason `_gemv_accumulate` needs it.
    """
    var acc = StaticTuple[SIMD[.float32, _LANES], M]()
    comptime for m in range(M):
        acc[m] = acc_slot.unsafe_load[width=_LANES](m * _LANES)
    var stage = stack_allocation[
        M * _PAIRS_PER_CHUNK, Int32, alignment=HVX_VECTOR_SIZE
    ]()
    for c in range(num_chunks):
        _stage_chunk_rows[M](
            stage, a.unsafe_offset(c * _PAIRS_PER_CHUNK), a_row_pairs
        )
        _gemv_chunk_batched[M](acc, buf.unsafe_offset(c * _CHUNK_BYTES), stage)
    comptime for m in range(M):
        acc_slot.unsafe_store[width=_LANES](m * _LANES, acc[m])


@inline(.always)
def gemv_mxfp6_batched_impl[
    num_cores: Int,
    M: Int,
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: Some[Storable],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    """`C[M, N] = A[M, K] @ dequant(B).T` over the fixed MXFP6 grid,
    writing each output vector through `C.store`.

    The few-row counterpart of `gemv_mxfp6_impl`, for the `k + 1` rows a
    speculative verify forward projects -- too few for the tiled backend,
    whose cost is flat in M from the 32-row crouton padding.

    The grid is read once regardless of M: the row-tile loop is over the
    weight stream and the query rows ride inside it. Only the
    multiply-accumulate scales with M, and it does so from the first added row
    because at M=1 the accumulate already fills the weight DMA. See
    `gemv_mxfp6_batch_band_applies` for where that stops paying.

    Bit-identical to `M` separate `gemv_mxfp6_impl` calls: each row keeps its
    own accumulator and sees the same chunks in the same order, so every
    output is the same sequence of multiply-accumulates. A verify forward has
    to agree with what sequential decode would have produced.

    Parameters:
        num_cores: Number of NSPs the row-tiles are dealt across.
        M: Query rows. Comptime: it sets the accumulator count, which has to
            be a register-file quantity rather than a loop bound.
        win_chunks: Chunks per DMA request, as in `gemv_mxfp6_impl`.
        fold_gelu_gate_up: When True, `A` is the MLP's `gate_up` `[M, 2*K]`
            and each row's staging computes
            `A[m][k] = gelu(gate_up[m][k]) * (gate_up[m][K+k] * gelu_scale)`
            instead of a plain copy. Same fold `gemv_mxfp6_impl` does at M=1,
            row by row, sharing `_gelu_gate_up_prod_row` with it -- so the
            MLP's split, activation and multiply disappear into this kernel
            and their intermediate never reaches DDR or needs a lifetime.
        gelu_scale: The fp16 loss-scale applied to the up half. Only read when
            folding.

    Args:
        C: Output, shape [M, N], written as `C.store[w](Coord(m, j), vals)`
            for each run of row `m`'s output elements from `j`. The calls
            cover the `[M, N]` outputs exactly once.
        A: Activation, shape [M, K] row-major -- or `gate_up` `[M, 2*K]` when
            folding.
        B: MXFP6 grid, `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)`
            chunks, `MXFP6_NUM_BYTES_PER_CHUNK` bytes each.
        K: Inner dimension.
        N: Output dimension.
    """
    comptime assert M >= 1, "gemv_mxfp6_batched_impl needs at least one row"
    comptime assert type_of(C).dtype == .float16, "C must have the GEMV dtype"
    comptime WIN_BYTES = win_chunks * _CHUNK_BYTES
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    # `num_cores` is the requested launch width, not the live NSP count
    # after the driver's clamp -- see `matmul/adapter.mojo` for why this
    # re-derives it rather than dealing tiles by the raw value.
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var num_tiles = ceildiv(N, _TILE_ROWS)
    var wins_per_tile = ceildiv(chunks_per_tile, win_chunks)

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * WIN_BYTES)
    # Row stride of the staged activation. `k_padded * 2` is already a
    # multiple of the vector size, so every row starts vector-aligned.
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(M * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * M * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(
        thread_id * M * _ACC_BYTES
    ).unsafe_bitcast[Float32]()
    # Thread 0 stages `gate_up` here before folding it into `a_vtcm`: two
    # ping-ponged landing areas so row m+1's DMA overlaps row m's gelu. Every
    # thread allocates it so the layout is identical across threads.
    var gate_up_base = vtcm.alloc(
        2 * align_up(2 * K * 2, HVX_VECTOR_SIZE) if fold_gelu_gate_up else 0
    )
    # Invariant, not the guard: the dispatch predicate
    # (`gemv_mxfp6_batch_band_applies`) is what keeps an over-budget shape
    # from reaching this kernel at all, because this assert is compiled out at
    # the default assert level.
    debug_assert(
        gemv_mxfp6_vtcm_bytes[win_chunks, fold_gelu_gate_up](K, rows=M)
        <= vtcm.size,
        "gemv_mxfp6_batched scratch exceeds the VTCM budget",
    )

    # Stage all M activation rows once per NSP. Each row lands in its own
    # `k_padded`-wide slot with the tail past `K` zeroed, so the grid's padded
    # last chunk cannot contribute -- a single contiguous (1D) [M, K] transfer
    # would leave row m+1 sitting in row m's padding, hence the 2D descriptor
    # below in the non-folded case.
    #
    # Everything below the barrier reads the staged rows through `a_pairs` and
    # `a_row_pairs` alone, so what fills a row is entirely a matter for this
    # block -- which is what lets the gate/up fold live here and change
    # nothing else.
    if thread_id == 0:
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var row_stride = a_row_bytes // 2
        comptime if fold_gelu_gate_up:
            var gate_up_buf_bytes = align_up(2 * K * 2, HVX_VECTOR_SIZE)
            var hg = DMAOps.submit_linear(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                UInt32(2 * K * 2),
                gate_up_base,
                True,
                0,
            )
            for m in range(M):
                var next_hg: UInt32 = 0
                if m + 1 < M:
                    next_hg = DMAOps.submit_linear(
                        UInt32(0),
                        A.unsafe_offset((m + 1) * 2 * K).unsafe_bitcast[
                            UInt8
                        ](),
                        UInt32(2 * K * 2),
                        gate_up_base.unsafe_offset(
                            ((m + 1) & 1) * gate_up_buf_bytes
                        ),
                        True,
                        0,
                    )
                _ = DMAOps.wait(hg)
                hg = next_hg
                _gelu_gate_up_prod_row[gelu_scale=gelu_scale](
                    a_f16.unsafe_offset(m * row_stride),
                    gate_up_base.unsafe_offset(
                        (m & 1) * gate_up_buf_bytes
                    ).unsafe_bitcast[Float16](),
                    K,
                )
                for k in range(K, k_padded):
                    a_f16.unsafe_offset(m * row_stride + k)[] = 0
        else:
            # Source rows are K*2-contiguous in DDR; destination rows are
            # `a_row_bytes`-strided (padded for `k_padded` and vector
            # alignment). Those strides only coincide when K is already a
            # multiple of 64, so this is a genuine rectangular copy -- one
            # `submit_2d` call for all M rows, not M serialized
            # submit+wait round trips.
            debug_assert(
                UInt32(K * 2) <= UINT16_MAX_U32,
                (
                    "gemv_mxfp6 batched A stage: K*2 exceeds the 2D DMA"
                    " descriptor's 16-bit width field"
                ),
            )
            var ha = DMAOps.submit_2d(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                a_vtcm,
                UInt32(M),
                UInt32(K * 2),
                UInt32(a_row_bytes),
                UInt32(K * 2),
                0,
            )
            _ = DMAOps.wait(ha)
            for m in range(M):
                for k in range(K, k_padded):
                    a_f16.unsafe_offset(m * row_stride + k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()
    var a_row_pairs = a_row_bytes // 4

    var first_tile = nsp_id + effective_num_cores * thread_id
    var tile_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_tiles:
        return
    var my_tiles = ceildiv(num_tiles - first_tile, tile_stride)
    var total_wins = my_tiles * wins_per_tile

    var handle = _submit_window[win_chunks](
        thread_id,
        B.unsafe_offset(first_tile * tile_bytes),
        0,
        chunks_per_tile,
        bufs,
    )

    for wi in range(total_wins):
        var ti = wi // wins_per_tile
        var w = wi - ti * wins_per_tile
        var cur = bufs.unsafe_offset((wi & 1) * WIN_BYTES)

        var next_handle: UInt32 = 0
        if wi + 1 < total_wins:
            var ti_n = (wi + 1) // wins_per_tile
            next_handle = _submit_window[win_chunks](
                thread_id,
                B.unsafe_offset((first_tile + ti_n * tile_stride) * tile_bytes),
                (wi + 1) - ti_n * wins_per_tile,
                chunks_per_tile,
                bufs.unsafe_offset((1 - (wi & 1)) * WIN_BYTES),
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if w == 0:
            comptime for m in range(M):
                acc_slot.unsafe_store[width=_LANES](
                    m * _LANES, SIMD[.float32, _LANES](0)
                )
        var nch = _window_chunks[win_chunks](w, chunks_per_tile)
        _gemv_accumulate_batched[M](
            acc_slot,
            cur,
            a_pairs.unsafe_offset(w * win_chunks * (_CHUNK_K // 2)),
            a_row_pairs,
            nch,
        )

        if w + 1 == wins_per_tile:
            var row0 = (first_tile + ti * tile_stride) * _TILE_ROWS
            comptime for m in range(M):
                var halves = acc_slot.unsafe_load[width=_LANES](
                    m * _LANES
                ).split()
                var rows = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                if row0 + _TILE_ROWS <= N:
                    C.store[_HALF_LANES](
                        Coord(m, row0),
                        rebind[SIMD[type_of(C).dtype, _HALF_LANES]](
                            rows.cast[.float16]()
                        ),
                    )
                else:
                    for r in range(N - row0):
                        C.store[1](
                            Coord(m, row0 + r),
                            rebind[Scalar[type_of(C).dtype]](
                                rows[r].cast[.float16]()
                            ),
                        )


@inline(.never)
def gemv_mxfp6_batched_kernel[
    num_cores: Int,
    M: Int,
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_mxfp6_batched_impl[
        num_cores,
        M=M,
        win_chunks=win_chunks,
        fold_gelu_gate_up=fold_gelu_gate_up,
        gelu_scale=gelu_scale,
    ](plain_store(C, M, N), A, B, K, N)


@inline(.never)
def gemv_mxfp6_batched_kernel[
    num_cores: Int,
    M: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    fold_gelu_gate_up: Bool = False,
    gelu_scale: Float64 = 1.0,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
):
    gemv_mxfp6_batched_impl[
        num_cores,
        M=M,
        win_chunks=win_chunks,
        fold_gelu_gate_up=fold_gelu_gate_up,
        gelu_scale=gelu_scale,
    ](EpilogueStore(C, M, N, epilogue), A, B, K, N)


@inline(.never)
def gemv_mxfp6_batched_store_kernel[
    num_cores: Int, M: Int, win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS
](
    C: Some[Storable],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    """`gemv_mxfp6_batched_kernel` for device code, writing `C` through its
    `store`; see `gemv_mxfp6_store_kernel` for why it has a name of its own."""
    gemv_mxfp6_batched_impl[num_cores, M=M, win_chunks=win_chunks](
        C, A, B, K, N
    )
