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
"""Grouped MXFP4 GEMV for the MiniMax-M3.1-Flash MoE small-M (decode) path:
per active expert `e`, `C[e] = A[e] @ dequant(B[expert_ids[e]]).T` over the
checkpoint's fixed MXFP4 grid -- the MXFP6 grid with the value width narrowed
to 4-bit E2M1 (`qaic/mxfp4.mojo`'s layout contract; see it for the chunk
geometry and the low-nibble-even packing the decode below unpacks).

The scheduling and memory machinery is `grouped_gemv_mxfp6.mojo`'s, imported
where it is format-independent: the flattened `(active expert, N-row-tile)`
tile space dealt across `num_cores * num_hvx_threads()` workers, the up-front
per-worker tile resolution, the double-buffered window pipeline, and the
staged activation/`expert_start_indices`/`expert_ids` VTCM layout. Only the
per-window work differs: the E2M1 nibble unpack and the chunk's folded-scale
decode (this module) in place of `gemv_mxfp6._gemv_accumulate`'s 6-bit one,
and the window submit re-derived here because `gemv_mxfp6._submit_window`
bakes this grid's one format-dependent constant -- the 3200-byte chunk stride
-- into its offsets. The folded-scale machinery itself is shared verbatim:
E2M1 embeds in fp16 at the same `MXFP4_GRID_EXPONENT == MXFP6_GRID_EXPONENT`,
so `mxfp6`'s swizzled-scale and wide-scale paths apply unchanged.

`M_e > 1` loops the row dimension around the per-M=1 accumulate, exactly as
the MXFP6 kernel does: at decode the row loop runs once per tile, and a larger
`M_e` re-decodes a weight chunk per row -- a cost that only lands off the
measured critical path.

`grouped_gemv_mxfp4_applies` is the host dispatch gate, and the sole thing
standing between a dispatch decision and this kernel's fixed-size scratch. A
shape failing it declines to the tiled MXFP4 backend (`b_form="mxfp4"`
through `grouped_matmul_ragged_kernel.mojo`), which is correct and merely
slower.

Tested at the real MiniMax-M3.1-Flash TP=8 per-SoC decode shapes: gate/up
K=6144 N=384, down K=384 N=6144, 4 active experts of 128 slots, 1 routed row
each -- see `test_grouped_gemv_mxfp4.mojo`."""

from std.math import align_up, ceildiv
from std.utils import StaticTuple
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import (
    qshim_get_vtcm_size,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)

from ..gemv_mxfp8 import _chunk_vec
from ..gemv_mxfp6 import (
    _ACC_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _NUM_COMPUTE_THREADS,
    _TILE_ROWS,
    _window_chunks,
)
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK
from ..mxfp4 import (
    MXFP4_GRID_EXPONENT,
    MXFP4_INPUT_VECS_PER_SCALE_VEC,
    MXFP4_NUM_BYTES_PER_CHUNK,
    MXFP4_NUM_SCALES_PER_CHUNK,
    MXFP4_OUTPUT_VECS_PER_INPUT_VEC,
    unpack_mxfp4_vecs,
)
from ..mxfp6 import (
    MXFP6_MAX_SCALE_BYTE,
    MXFP6_MIN_FOLDED_SCALE_BYTE,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    SwizzledScales,
    e8m0_to_fp16_by_hand,
    has_wide_scales,
    swizzle_fp16_scales,
    wide_chunk_scales,
)
from qaic_max.sync import sync_hvx_threads
from ..utils import (
    DRAGONFLY_VTCM_BYTES,
    extract_word,
    fmac_sf_hf,
    splat_word_hf,
)
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from .grouped_gemv_mxfp6 import GROUPED_GEMV_SMALL_ROWS_MAX

# Chunk stride of this grid (2176 bytes: 2048 packed-E2M1 + 128 scale), the
# one constant the shared window plumbing cannot supply.
comptime _CHUNK_BYTES: Int = Int(MXFP4_NUM_BYTES_PER_CHUNK)

# Chunks per weight DMA. Mirrors `MXFP6_GEMV_WIN_CHUNKS`'s aic200/aic100 split
# and its whole-tile-window reasoning: 168 bounds the chunks-per-tile value
# every shape this lane runs produces (the M3.1 experts max out at 48, gate/up
# K=6144), so every tile is one DMA and no per-K specialization is needed. At
# 2176 bytes a chunk, aic200's double-buffered weight footprint at 168 is
# ~5.6 MiB of 16 MiB -- below mxfp6's own ~8.2 MiB at the same window count,
# so the smaller codes buy headroom rather than need a new budget. The aic100
# arm keeps the prior 6, never invalidated by a measurement, for the same
# reason `MXFP6_GEMV_WIN_CHUNKS`'s does (VTCM math suggests 168 fits there
# too, but "suggests" isn't a measurement).
comptime MXFP4_GEMV_WIN_CHUNKS: Int = 168 if is_aic200() else 6

comptime _WIN_CHUNKS: Int = MXFP4_GEMV_WIN_CHUNKS
comptime _WIN_BYTES: Int = _WIN_CHUNKS * _CHUNK_BYTES

# Per-worker cap on resolved (expert, row-tile) entries, the MXFP6 kernel's
# figure unchanged. At the two real M3.1 MoE projection shapes on aic100
# (64 workers: 16 NSPs x 4 HVX threads), `total_rows` at its gated max of 16:
# gate/up (N=384) needs 3, down (N=6144) needs 48.
comptime _MAX_TILES_PER_WORKER: Int = 64


def grouped_gemv_mxfp4_vtcm_bytes(
    K: Int,
    num_total_experts: Int,
    rows_max: Int = GROUPED_GEMV_SMALL_ROWS_MAX,
    gather: Bool = False,
) -> Int:
    """Scratch this kernel needs: B double buffers, staged activation and
    per-row fp32 accumulators (both reserved for the worst case of
    `rows_max` rows), and the staged `expert_start_indices`/`expert_ids`
    pair the tile scans walk, plus the staged row-source slots when
    `gather`."""
    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var a_row_bytes = align_up(chunks_per_tile * _CHUNK_K * 2, HVX_VECTOR_SIZE)
    return (
        _NUM_COMPUTE_THREADS * 2 * _WIN_BYTES
        + rows_max * a_row_bytes
        + _NUM_COMPUTE_THREADS * rows_max * _ACC_BYTES
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + (align_up(rows_max * 4, HVX_VECTOR_SIZE) if gather else 0)
    )


@inline(.always)
def grouped_gemv_mxfp4_applies(
    num_cores: Int, num_total_experts: Int, total_rows: Int, K: Int, N: Int
) -> Bool:
    """Whether the grouped MXFP4 GEMV is safe and preferred over the tiled
    backend for this shape.

    Each bound is a fixed-size budget the kernel would otherwise overrun:
    `total_rows` against the per-row staging and accumulator slots, the
    per-worker tile count against the resolved-tile arrays, the activation row
    width against the 2D DMA descriptor's 16-bit width field, and the whole
    footprint against VTCM. A shape failing any of them declines to the
    tiled path, which is correct and merely slower. `grouped_gemv_mxfp4_kernel`
    keeps `debug_assert`s on the same figures, but those are invariants, not
    this guard: they compile out at the default assert level, so they cannot be
    what stands between a dispatch decision and silent corruption -- the same
    reasoning `grouped_gemv_mxfp6_applies` applies to its own budget check.
    """
    if total_rows > GROUPED_GEMV_SMALL_ROWS_MAX:
        return False
    # An active expert holds at least one routed row, so `total_rows` caps how
    # many of the `num_total_experts` slots can be active -- and is the tighter
    # of the two in the common case (128 slots, <= 16 rows at decode).
    var active_expert_bound = min(num_total_experts, total_rows)
    var worst_case_tiles_per_worker = ceildiv(
        active_expert_bound * ceildiv(N, _TILE_ROWS),
        num_cores * num_hvx_threads(),
    )
    if worst_case_tiles_per_worker > _MAX_TILES_PER_WORKER:
        return False
    # Keeps the activation staging on `submit_2d`'s packed-descriptor fast
    # path (`submit_2d_region` degrades to chunked linear submits past a
    # 16-bit field: correct, slower), and keeps the kernel's matching
    # `debug_assert` an invariant rather than a guard.
    if K * 2 > Int(UINT16_MAX_U32):
        return False
    # The target's VTCM, less the slack the generic backend keeps.
    return (
        grouped_gemv_mxfp4_vtcm_bytes(K, num_total_experts)
        <= DRAGONFLY_VTCM_BYTES - GENERIC_VTCM_SLACK
    )


comptime _K_PER_INPUT_VEC: Int = 2 * MXFP4_OUTPUT_VECS_PER_INPUT_VEC
"""K values in one packed input vector (8): its output vectors are
consecutive activation pairs."""


@inline(.always)
def _gemv_chunk_mxfp4_scaled[
    wide: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    scales: SwizzledScales,
    residual: SwizzledScales,
) -> SIMD[.float32, _LANES]:
    """Accumulates one chunk's contribution to its row-tile's 32 outputs, with
    its scales decoded; `residual` as in `mxfp6.wide_chunk_scales`.

    Traverses the chunk exactly as `mxfp4.decompress_chunk` does -- scale
    vector `i` covers input HVX vectors `(i, q)`, and each of those unpacks to
    4 output vectors, output vector index `16*i + 4*q + t` -- but replaces the
    store of each decoded vector with a multiply-accumulate against the
    activation. Output vector index is activation-pair index (one vector
    covers 2 K values of all 32 rows, lane `2 * row + k2`), so `a`'s word
    `pair` is the operand. `a` points at this chunk's first activation pair.
    `aligned` promises `src` is 128-byte aligned. Only the input vectors
    holding the chunk's first `k` K values are decoded and folded.
    """
    # A chunk spans 64 activation pairs, so both operands stay in registers.
    var a_lo = a.unsafe_load[width=_HALF_LANES](0)
    var a_hi = a.unsafe_load[width=_HALF_LANES](_HALF_LANES)

    var out = acc
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for q in range(MXFP4_INPUT_VECS_PER_SCALE_VEC):
            comptime if (
                MXFP4_INPUT_VECS_PER_SCALE_VEC * i + q
            ) * _K_PER_INPUT_VEC >= k:
                continue
            var vecs = unpack_mxfp4_vecs[aligned](
                src.unsafe_offset(
                    MXFP4_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE * (MXFP4_INPUT_VECS_PER_SCALE_VEC * i + q)
                )
            )
            comptime for t in range(MXFP4_OUTPUT_VECS_PER_INPUT_VEC):
                comptime pair = (
                    i * MXFP4_INPUT_VECS_PER_SCALE_VEC + q
                ) * MXFP4_OUTPUT_VECS_PER_INPUT_VEC + t
                var word: Int32
                comptime if pair < _HALF_LANES:
                    word = extract_word[pair](a_lo)
                else:
                    word = extract_word[pair - _HALF_LANES](a_hi)
                var weight = vecs[t] * scales[i]
                comptime if wide:
                    weight = weight * residual[i]
                out = fmac_sf_hf[.float16, _LANES](
                    out,
                    splat_word_hf(word),
                    rebind[SIMD[.float16, _LANES]](weight),
                )
    return out


@inline(.always)
def _gemv_chunk_mxfp4_once[
    aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    scale_bytes: SIMD[.uint8, HVX_VECTOR_SIZE],
) -> SIMD[.float32, _LANES]:
    """`_gemv_chunk_mxfp4_scaled` with the scale applied once per block:
    products sum unscaled into fp32, then the power-of-two scale is applied
    once. Only fp32 association differs. `k` as in `_gemv_chunk_mxfp4_scaled`;
    a scale vector with none of the first `k` K values is skipped whole."""
    var a_lo = a.unsafe_load[width=_HALF_LANES](0)
    var a_hi = a.unsafe_load[width=_HALF_LANES](_HALF_LANES)
    var (folded, residual) = wide_chunk_scales(scale_bytes)

    var out = acc
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime if MXFP4_INPUT_VECS_PER_SCALE_VEC * i * _K_PER_INPUT_VEC >= k:
            continue
        var part = SIMD[.float32, _LANES](0)
        comptime for q in range(MXFP4_INPUT_VECS_PER_SCALE_VEC):
            comptime if (
                MXFP4_INPUT_VECS_PER_SCALE_VEC * i + q
            ) * _K_PER_INPUT_VEC >= k:
                continue
            var vecs = unpack_mxfp4_vecs[aligned](
                src.unsafe_offset(
                    MXFP4_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE * (MXFP4_INPUT_VECS_PER_SCALE_VEC * i + q)
                )
            )
            comptime for t in range(MXFP4_OUTPUT_VECS_PER_INPUT_VEC):
                comptime pair = (
                    i * MXFP4_INPUT_VECS_PER_SCALE_VEC + q
                ) * MXFP4_OUTPUT_VECS_PER_INPUT_VEC + t
                var word: Int32
                comptime if pair < _HALF_LANES:
                    word = extract_word[pair](a_lo)
                else:
                    word = extract_word[pair - _HALF_LANES](a_hi)
                part = fmac_sf_hf[.float16, _LANES](
                    part,
                    splat_word_hf(word),
                    rebind[SIMD[.float16, _LANES]](vecs[t]),
                )
        var scale = fmac_sf_hf[.float16, _LANES](
            SIMD[.float32, _LANES](0),
            rebind[SIMD[.float16, _LANES]](folded[i]),
            rebind[SIMD[.float16, _LANES]](residual[i]),
        )
        out = out + part * scale
    return out


@inline(.always)
def _gemv_chunk_mxfp4[
    scale_once: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
) -> SIMD[.float32, _LANES]:
    """Accumulates one chunk's contribution to its row-tile's 32 outputs.
    `gemv_mxfp6._gemv_chunk`'s MXFP4 counterpart: same operand flow, E2M1
    nibbles in place of the 6-bit packs. `scale_once` selects
    `_gemv_chunk_mxfp4_once`; `aligned` promises a 128-byte aligned `src`.
    `k` as in `_gemv_chunk_mxfp4_scaled`."""
    var scale_bytes = _chunk_vec[aligned](src, 0)
    # E2M1's largest code magnitude (6.0) sits below E2M3's (7.5) at the same
    # fold, so the mxfp6 scale-byte bounds are this decode's bounds too.
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
        "MXFP4 block scale outside the range the decode covers",
    )
    comptime if scale_once:
        return _gemv_chunk_mxfp4_once[aligned, k=k](acc, src, a, scale_bytes)
    else:
        if has_wide_scales(scale_bytes):
            var (folded, residual) = wide_chunk_scales(scale_bytes)
            return _gemv_chunk_mxfp4_scaled[wide=True, aligned=aligned, k=k](
                acc, src, a, folded, residual
            )
        var scales = swizzle_fp16_scales(
            e8m0_to_fp16_by_hand[MXFP4_GRID_EXPONENT](scale_bytes)
        )
        return _gemv_chunk_mxfp4_scaled[aligned=aligned, k=k](
            acc, src, a, scales, scales
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_mxfp4[
    scale_once: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    num_chunks: Int,
):
    """Folds `num_chunks` chunks into the thread's accumulator; `hexagon_hvx` is
    load-bearing. `scale_once` applies the scale once per block (within R18);
    `aligned` needs `buf` 128-byte aligned. Both default off. Each chunk folds
    only its first `k` K values: a grid's padded last chunk, whose values past
    the grid's K are zero against a zero activation, so the skipped products
    add nothing."""
    comptime if aligned:
        debug_assert(
            (Int(buf) & (HVX_VECTOR_SIZE - 1)) == 0,
            "_gemv_accumulate_mxfp4[aligned]: chunk buffer not 128-B aligned",
        )
    var acc = acc_slot.unsafe_load[width=_LANES](0)
    comptime PAIRS_PER_CHUNK = _CHUNK_K // 2
    for c in range(num_chunks):
        acc = _gemv_chunk_mxfp4[scale_once, aligned, k=k](
            acc,
            buf.unsafe_offset(c * _CHUNK_BYTES),
            a.unsafe_offset(c * PAIRS_PER_CHUNK),
        )
    acc_slot.unsafe_store[width=_LANES](0, acc)


@inline(.always)
def _gemv_chunk_mxfp4_batched_scaled[
    M: Int, wide: Bool, k: Int = _CHUNK_K
](
    mut acc: StaticTuple[SIMD[.float32, _LANES], M],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    scales: SwizzledScales,
    residual: SwizzledScales,
):
    """`_gemv_chunk_mxfp4_scaled` for `M` rows: each weight vector is decoded
    once and applied to every row, in the per-row order, so every row's sum
    is the one-row fold's to the bit.

    The packed vectors are a runtime loop, not unrolled. With the whole chunk
    in one block, the scheduler hoists all `64 * M` activation splats and
    spills them, and the frame (16 KiB at M=2) overflows the thread stack
    without a fault, which hangs the fused MoE decode kernel. `k` as in
    `_gemv_chunk_mxfp4_scaled`.
    """
    comptime PACKED_VECS = min(
        NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK * MXFP4_INPUT_VECS_PER_SCALE_VEC,
        ceildiv(k, _K_PER_INPUT_VEC),
    )
    for g in range(PACKED_VECS):
        var i = g // MXFP4_INPUT_VECS_PER_SCALE_VEC
        var vecs = unpack_mxfp4_vecs(
            src.unsafe_offset(MXFP4_NUM_SCALES_PER_CHUNK + HVX_VECTOR_SIZE * g)
        )
        comptime for t in range(MXFP4_OUTPUT_VECS_PER_INPUT_VEC):
            var pair = g * MXFP4_OUTPUT_VECS_PER_INPUT_VEC + t
            var weight = vecs[t] * scales[i]
            comptime if wide:
                weight = weight * residual[i]
            comptime for m in range(M):
                acc[m] = fmac_sf_hf[.float16, _LANES](
                    acc[m],
                    splat_word_hf(
                        a.unsafe_offset(m * a_row_pairs + pair).unsafe_load()
                    ),
                    rebind[SIMD[.float16, _LANES]](weight),
                )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_mxfp4_batched[
    M: Int, k: Int = _CHUNK_K
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """`_gemv_accumulate_mxfp4` for `M` rows, row `m`'s accumulator `_LANES`
    floats past row `m - 1`'s and its activation `a_row_pairs` words past.
    The chunk decode, the dominant cost, is paid once for all `M`. `k` as in
    `_gemv_accumulate_mxfp4`."""
    var acc = StaticTuple[SIMD[.float32, _LANES], M]()
    comptime for m in range(M):
        acc[m] = acc_slot.unsafe_load[width=_LANES](m * _LANES)
    comptime PAIRS_PER_CHUNK = _CHUNK_K // 2
    for c in range(num_chunks):
        var src = buf.unsafe_offset(c * _CHUNK_BYTES)
        var a_c = a.unsafe_offset(c * PAIRS_PER_CHUNK)
        var scale_bytes = src.unsafe_load[width=HVX_VECTOR_SIZE]()
        debug_assert(
            Bool(scale_bytes.reduce_min() >= MXFP6_MIN_FOLDED_SCALE_BYTE)
            and Bool(scale_bytes.reduce_max() <= MXFP6_MAX_SCALE_BYTE),
            "MXFP4 block scale outside the range the decode covers",
        )
        if has_wide_scales(scale_bytes):
            var (folded, residual) = wide_chunk_scales(scale_bytes)
            _gemv_chunk_mxfp4_batched_scaled[M, True, k](
                acc, src, a_c, a_row_pairs, folded, residual
            )
        else:
            var scales = swizzle_fp16_scales(
                e8m0_to_fp16_by_hand[MXFP4_GRID_EXPONENT](scale_bytes)
            )
            _gemv_chunk_mxfp4_batched_scaled[M, False, k](
                acc, src, a_c, a_row_pairs, scales, scales
            )
    comptime for m in range(M):
        acc_slot.unsafe_store[width=_LANES](m * _LANES, acc[m])


@inline(.always)
def _submit_window[
    win_chunks: Int
](
    thread_id: Int,
    tile: Pointer[UInt8, MutUnsafeAnyOrigin],
    w: Int,
    chunks_per_tile: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
) -> UInt32:
    """Submits window `w` of the tile at `tile` into `dst`, returning its DMA
    handle. `gemv_mxfp6._submit_window`'s MXFP4 counterpart, re-derived here
    because that helper bakes the 3200-byte MXFP6 chunk stride into its
    offsets and DMA sizes; the tail clamp itself is format-independent and
    stays imported. All the window pipeline's submit sites in this kernel prime
    it with window 0 and run a window ahead, as in the MXFP6 kernels."""
    return DMAOps.submit_linear(
        UInt32(thread_id),
        tile.unsafe_offset(w * win_chunks * _CHUNK_BYTES),
        UInt32(_window_chunks[win_chunks](w, chunks_per_tile) * _CHUNK_BYTES),
        dst,
        True,
        0,
    )


@inline(.never)
def grouped_gemv_mxfp4_kernel[
    num_cores: Int,
    rows_max: Int = GROUPED_GEMV_SMALL_ROWS_MAX,
    gather_top_k: Int = 0,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    total_rows: Int,
    K: Int,
    N: Int,
    gather_slots: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """`C[e] = A[e] @ dequant(B[expert_ids[e]]).T` per active expert `e`
    (M_e = expert_start_indices[e+1] - expert_start_indices[e] rows), over
    the fixed MXFP4 grid, for small `total_rows`.

    Parameters:
        num_cores: Number of NSPs the (expert, row-tile) space is dealt
            across (before dealing across this NSP's HVX threads).
        rows_max: Routed-row bound the staged-activation and accumulator
            scratch is reserved for; `grouped_gemv_mxfp4_applies` gates
            dispatch on this kernel's default.
        gather_top_k: Zero reads `A` as the expert-sorted
            `[total_rows, K]`. Otherwise `A` is the unsorted
            `[total_rows // gather_top_k, K]` and sorted row `r` is staged
            from `A` row `gather_slots[r] // gather_top_k`, so the sort
            costs no dispatch of its own.

    Args:
        C: Output, shape [total_rows, N] row-major (same row grouping as A).
        A: Activation, shape [total_rows, K] row-major, grouped by expert.
        B: MXFP4 grid, one `ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)`
            chunks x `MXFP4_NUM_BYTES_PER_CHUNK`-byte grid per expert,
            concatenated in `expert_ids` weight-index order.
        expert_start_indices: [num_total_experts + 1] row boundaries in A/C.
        expert_ids: [num_total_experts] slot -> B weight-index map; inactive
            slots carry -1 and a zero-length span.
        num_total_experts: Length of `expert_ids`.
        total_rows: A.dim(0).
        K: Inner dimension.
        N: Output dimension.
        gather_slots: [total_rows] sorted-row -> source-slot map
            (`token_expert_order`); read only when `gather_top_k > 0`.
    """
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())

    debug_assert(
        total_rows <= rows_max,
        "grouped_gemv_mxfp4: total_rows exceeds the reserved row scratch",
    )
    debug_assert(
        grouped_gemv_mxfp4_vtcm_bytes(
            K, num_total_experts, rows_max, gather_top_k > 0
        )
        <= Int(qshim_get_vtcm_size()),
        "grouped_gemv_mxfp4 scratch exceeds the VTCM budget",
    )
    debug_assert(
        UInt32(K * 2) <= UINT16_MAX_U32,
        (
            "grouped_gemv_mxfp4 A stage: K*2 exceeds the 2D DMA descriptor's"
            " 16-bit width field"
        ),
    )

    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var k_padded = chunks_per_tile * _CHUNK_K
    var row_tiles_per_expert = ceildiv(N, _TILE_ROWS)
    var wins_per_tile = ceildiv(chunks_per_tile, _WIN_CHUNKS)
    var b_expert_stride = row_tiles_per_expert * tile_bytes

    # VTCM: [ B double buffers | staged A | accumulators | esi | eid ]
    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * _WIN_BYTES)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * _WIN_BYTES)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(rows_max * a_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * rows_max * _ACC_BYTES)
    var acc_thread_base = acc_base.unsafe_offset(
        thread_id * rows_max * _ACC_BYTES
    )
    var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
    var eid_bytes = align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
    var slots_bytes = (
        align_up(rows_max * 4, HVX_VECTOR_SIZE) if gather_top_k > 0 else 0
    )
    var meta_base = vtcm.alloc(esi_bytes + eid_bytes + slots_bytes)
    var esi_vtcm = meta_base.unsafe_bitcast[UInt32]()
    var eid_vtcm = meta_base.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()
    var slots_vtcm = meta_base.unsafe_offset(
        esi_bytes + eid_bytes
    ).unsafe_bitcast[UInt32]()

    var a_row_pairs = a_row_bytes // 4
    if thread_id == 0:
        var h_esi = DMAOps.submit_linear(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            UInt32((num_total_experts + 1) * 4),
            meta_base,
            True,
            0,
        )
        var h_eid = DMAOps.submit_linear(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            UInt32(num_total_experts * 4),
            meta_base.unsafe_offset(esi_bytes),
            True,
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)

        # A's rows sit K elements apart in DDR and one padded row apart in
        # VTCM, so the whole activation is one strided 2D transfer rather than
        # `total_rows` linear ones: staging here is submit-side latency, and
        # descriptor count is what moves it, not bytes.
        if total_rows > 0:
            comptime if gather_top_k > 0:
                var h_slots = DMAOps.submit_linear(
                    UInt32(0),
                    gather_slots.unsafe_bitcast[UInt8](),
                    UInt32(total_rows * 4),
                    slots_vtcm.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                _ = DMAOps.wait(h_slots)
                # One linear DMA per sorted row, only the last flagged: it
                # is the ordering point, as `_ffn_issue_a_gathered` does for
                # `FFN_A_LOAD_GATHER_BATCH`.
                var h_last: UInt32 = 0
                for r in range(total_rows):
                    var src_row = (
                        Int(slots_vtcm.unsafe_offset(r)[]) // gather_top_k
                    )
                    h_last = DMAOps.submit_linear(
                        UInt32(0),
                        A.unsafe_bitcast[UInt8]().unsafe_offset(
                            src_row * K * 2
                        ),
                        UInt32(K * 2),
                        a_vtcm.unsafe_offset(r * a_row_bytes),
                        r == total_rows - 1,
                        UInt32(1) if r == total_rows - 1 else UInt32(0),
                    )
                _ = DMAOps.wait(h_last)
            else:
                var h2d = DMAOps.submit_2d(
                    UInt32(0),
                    A.unsafe_bitcast[UInt8](),
                    a_vtcm,
                    UInt32(total_rows),
                    UInt32(K * 2),
                    UInt32(a_row_bytes),
                    UInt32(K * 2),
                    0,
                )
                _ = DMAOps.wait(h2d)

        # The tail past K is zeroed so the grid's padded last chunk cannot
        # contribute, exactly as `gemv_mxfp6_impl` zeros it.
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var a_row_elems = a_row_bytes // 2
        for m in range(total_rows):
            for k in range(K, k_padded):
                a_f16.unsafe_offset(m * a_row_elems + k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()

    var num_active_tiles = 0
    for e in range(num_total_experts):
        if esi_vtcm.unsafe_offset(e + 1)[] > esi_vtcm.unsafe_offset(e)[]:
            num_active_tiles += row_tiles_per_expert

    # NSPs before threads: the weight stream is a per-NSP resource, so the
    # per-NSP tile count is what bounds the slowest core.
    var first_tile = nsp_id + num_cores * thread_id
    var tile_stride = num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_active_tiles:
        return
    var my_tiles = ceildiv(num_active_tiles - first_tile, tile_stride)
    debug_assert(
        my_tiles <= _MAX_TILES_PER_WORKER,
        "grouped_gemv_mxfp4: worker tile count exceeds the resolved-tile list",
    )

    var arr_expert_id = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_row_tile = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_row_base = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var arr_m_count = StaticTuple[Int32, _MAX_TILES_PER_WORKER]()
    var group_idx = 0
    var cumulative = 0
    var M_e = 0
    for i in range(my_tiles):
        var tile_idx = first_tile + i * tile_stride
        while True:
            M_e = Int(
                esi_vtcm.unsafe_offset(group_idx + 1)[]
                - esi_vtcm.unsafe_offset(group_idx)[]
            )
            var next_cumsum = cumulative + (
                row_tiles_per_expert if M_e > 0 else 0
            )
            if tile_idx < next_cumsum:
                break
            group_idx += 1
            cumulative = next_cumsum
        arr_expert_id[i] = eid_vtcm.unsafe_offset(group_idx)[]
        arr_row_tile[i] = Int32(tile_idx - cumulative)
        arr_row_base[i] = Int32(esi_vtcm.unsafe_offset(group_idx)[])
        arr_m_count[i] = Int32(M_e)

    var total_wins = my_tiles * wins_per_tile

    @__allow_legacy_any_origin_fields
    def b_tile_addr(
        ti: Int,
    ) {
        imm B,
        imm arr_expert_id,
        imm arr_row_tile,
        imm b_expert_stride,
        imm tile_bytes,
    } -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return B.unsafe_offset(
            Int(arr_expert_id[ti]) * b_expert_stride
        ).unsafe_offset(Int(arr_row_tile[ti]) * tile_bytes)

    var handle = _submit_window[_WIN_CHUNKS](
        thread_id, b_tile_addr(0), 0, chunks_per_tile, bufs
    )

    for wi in range(total_wins):
        var ti = wi // wins_per_tile
        var w = wi - ti * wins_per_tile
        var cur = bufs.unsafe_offset((wi & 1) * _WIN_BYTES)
        var row_base = Int(arr_row_base[ti])
        var m_count = Int(arr_m_count[ti])

        var next_handle: UInt32 = 0
        if wi + 1 < total_wins:
            var ti_n = (wi + 1) // wins_per_tile
            next_handle = _submit_window[_WIN_CHUNKS](
                thread_id,
                b_tile_addr(ti_n),
                (wi + 1) - ti_n * wins_per_tile,
                chunks_per_tile,
                bufs.unsafe_offset((1 - (wi & 1)) * _WIN_BYTES),
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if w == 0:
            for m in range(m_count):
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ]().unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var nch = _window_chunks[_WIN_CHUNKS](w, chunks_per_tile)
        for m in range(m_count):
            _gemv_accumulate_mxfp4(
                acc_thread_base.unsafe_offset(m * _ACC_BYTES).unsafe_bitcast[
                    Float32
                ](),
                cur,
                a_pairs.unsafe_offset(
                    (row_base + m) * a_row_pairs
                ).unsafe_offset(w * _WIN_CHUNKS * (_CHUNK_K // 2)),
                nch,
            )

        if w + 1 == wins_per_tile:
            var col0 = Int(arr_row_tile[ti]) * _TILE_ROWS
            for m in range(m_count):
                var acc_slot = (
                    acc_thread_base.unsafe_offset(m * _ACC_BYTES)
                ).unsafe_bitcast[Float32]()
                # Lane `r` is (row r, even K) and lane `32 + r` is (row r, odd
                # K) -- `gemv_mxfp6_impl`'s identical tail -- so one add folds
                # the accumulator.
                var halves = acc_slot.unsafe_load[width=_LANES](0).split()
                var rows = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                var c_row = C.unsafe_offset((row_base + m) * N).unsafe_offset(
                    col0
                )
                if col0 + _TILE_ROWS <= N:
                    c_row.unsafe_store[width=_HALF_LANES](
                        0, rows.cast[.float16]()
                    )
                else:
                    for r in range(N - col0):
                        c_row.unsafe_offset(r)[] = rows[r].cast[.float16]()


def grouped_gemv_mxfp4_dispatch[
    num_cores: Int
](
    ctx: DeviceContext,
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    total_rows: Int,
    K: Int,
    N: Int,
) raises:
    """Compiles and enqueues `grouped_gemv_mxfp4_kernel`."""
    comptime npu_fn = grouped_gemv_mxfp4_kernel[num_cores=num_cores]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        C,
        A,
        B,
        expert_start_indices,
        expert_ids,
        num_total_experts,
        total_rows,
        K,
        N,
        # Unread: this dispatch never gathers.
        expert_start_indices,
    )
