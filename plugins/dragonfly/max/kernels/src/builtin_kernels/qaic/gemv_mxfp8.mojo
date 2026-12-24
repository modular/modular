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
"""HVX decode GEMV over the MXFP8 grid: `C[M, N] = A[M, K] @ dequant(B).T`.

`gemv_mxfp6.mojo`'s MXFP8 counterpart, serving the MiniMax-M3.1-Flash
attention, indexer, shared-expert and dense-MLP projections -- plain per-SoC
matmuls, so there is no grouped variant, and no gate/up fold (M3.1 is SwiGLU,
not Gemma4's gelu; a fused epilogue variant is a follow-up). Reads the
checkpoint's fixed `(row-tile, K-chunk)` MXFP8 grid (`qaic/mxfp8.mojo`'s
layout contract) directly and never materializes fp16 weights. The scheduling
and memory machinery is the MXFP6 kernel's, imported where it is
format-independent; only the per-chunk work is new code:

- A chunk is 4224 bytes: 128 E8M0 scale bytes then one E4M3 code byte per
  value, in the same crouton order `v = 64 * (k // 2) + 2 * row + (k % 2)`, so
  the lane mapping is unchanged -- each 64-lane fp16 weight vector the decode
  produces is two consecutive K values of all 32 rows, lane
  `2 * row + k2`, and the activation operand is the 32-bit pair
  `(A[k], A[k+1])` splat across the 32 lane pairs. One 128-code HVX vector
  decodes to two such weight vectors (`_e4m3_bytes_to_fp16`).
- The scale decode must be the mxfp8 codec's own
  `_e8m0_to_fp16_folded_mxfp8`: the shared
  `mxfp6.e8m0_to_fp16_by_hand` computes its rebased exponent in uint8, which
  wraps at the shallower 2**-8 fold E4M3's scale range requires (bytes below
  104 carry into the fp16 sign bit -- see that helper's docstring). The
  shallower fold also buys the codec's whole valid scale byte range
  [95, 134] in ONE multiply, so unlike MXFP6 there is no wide/residual scale
  path at all.
"""

from std.math import align_up, ceildiv, max, min
from std.memory import stack_allocation
from std.utils import StaticTuple

from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from .mxfp8 import (
    MXFP8_GRID_EXPONENT,
    MXFP8_INPUT_VECS_PER_SCALE_VEC,
    MXFP8_MAX_SCALE_BYTE,
    MXFP8_MIN_FOLDED_SCALE_BYTE,
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_SCALES_PER_CHUNK,
    MXFP8_OUTPUT_VECS_PER_INPUT_VEC,
    _e4m3_bytes_to_fp16,
    _e8m0_to_fp16_folded_mxfp8,
)
from .mxfp6 import (
    HVX_FP16_VECTOR_LEN,
    NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK,
    SwizzledScales,
    mx_block_scales_f32,
    swizzle_fp16_scales,
)
from .gemv import gemv_no_epilogue
from .gemv_mxfp6 import (
    _ACC_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _NUM_COMPUTE_THREADS,
    _PAIRS_PER_CHUNK,
    _TILE_ROWS,
    _stage_chunk_rows,
    _window_chunks,
)
from qaic_max.sync import sync_hvx_threads
from .rms_norm import RMSNorm2Pass
from .utils import _prefetch_code_box, extract_word, fmac_sf_hf, splat_word_hf
from qaic_max.dma import DMAOps, UINT16_MAX_U32

# Chunk stride of this grid (4224 bytes: 4096 E4M3 codes + 128 scale bytes),
# the one constant the shared window plumbing cannot supply.
comptime _CHUNK_BYTES: Int = Int(MXFP8_NUM_BYTES_PER_CHUNK)

# Chunks per weight DMA. Mirrors `MXFP6_GEMV_WIN_CHUNKS`'s aic200/aic100 split
# and its whole-tile-window reasoning: 168 bounds the chunks-per-tile value
# every M3.1 shape produces (the linears max out at 48, K=6144), so every tile
# is one DMA. At 4224 bytes a chunk the aic200 double-buffered weight
# footprint at 168 is ~11.3 MiB of 16 MiB -- above mxfp6's ~8.2 MiB at the same
# window count (the wider codes cost bytes, not chunks) but still inside the
# budget. The aic100 arm keeps the prior 6, never invalidated by a
# measurement, for the same reason `MXFP6_GEMV_WIN_CHUNKS`' does.
comptime MXFP8_GEMV_WIN_CHUNKS: Int = 168 if is_aic200() else 6


def gemv_mxfp8_vtcm_bytes[win_chunks: Int](K: Int, rows: Int = 1) -> Int:
    """Scratch the kernel needs: B double buffers, staged A, accumulators.

    `rows` is the batched kernel's query-row count: it scales the staged
    activation and the accumulators, and nothing else. It is a runtime
    argument rather than a parameter so the host dispatch can ask this
    question about a shape whose M it only knows at runtime.
    """
    var k_padded = ceildiv(K, _CHUNK_K) * _CHUNK_K
    return (
        _NUM_COMPUTE_THREADS * 2 * win_chunks * _CHUNK_BYTES
        + rows * align_up(k_padded * 2, HVX_VECTOR_SIZE)
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
    )


comptime _K_PER_INPUT_VEC: Int = 2 * MXFP8_OUTPUT_VECS_PER_INPUT_VEC
"""K values in one code input vector (4): its output vectors are
consecutive activation pairs."""


@inline(.always)
def _chunk_vec[
    aligned: Bool
](src: Pointer[UInt8, MutUnsafeAnyOrigin], offset: Int) -> SIMD[
    .uint8, HVX_VECTOR_SIZE
]:
    """One HVX vector of a chunk at byte `offset` (a multiple of 128). With
    `aligned` the load is `alignment=HVX_VECTOR_SIZE` (one load, no `valign`
    pair); the caller guarantees `src` is 128-byte aligned."""
    comptime if aligned:
        return src.unsafe_offset(offset).unsafe_load[
            width=HVX_VECTOR_SIZE, alignment=HVX_VECTOR_SIZE
        ]()
    else:
        return src.unsafe_offset(offset).unsafe_load[width=HVX_VECTOR_SIZE]()


@inline(.always)
def _gemv_chunk_mxfp8_scaled[
    aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    scales: SwizzledScales,
) -> SIMD[.float32, _LANES]:
    """Accumulates one chunk's contribution to its row-tile's 32 outputs, with
    its scales decoded.

    Traverses the chunk exactly as `mxfp8.decompress_chunk` does -- scale
    vector `i` covers input HVX vectors `(i, q)`, and each of those decodes to
    2 output vectors, output vector index `16*i + 2*q + t` -- but replaces
    the store of each decoded vector with a multiply-accumulate against the
    activation. Output vector index is activation-pair index (one vector
    covers 2 K values of all 32 rows, lane `2 * row + k2`), so `a`'s word
    `pair` is the operand. `a` points at this chunk's first activation pair.
    `aligned` promises `src` is 128-byte aligned (`_chunk_vec`). Only the
    input vectors holding the chunk's first `k` K values are decoded and
    folded.
    """
    # A chunk spans 64 activation pairs, so both operands stay in registers.
    var a_lo = a.unsafe_load[width=_HALF_LANES](0)
    var a_hi = a.unsafe_load[width=_HALF_LANES](_HALF_LANES)

    var out = acc
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime for q in range(MXFP8_INPUT_VECS_PER_SCALE_VEC):
            comptime if (
                MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q
            ) * _K_PER_INPUT_VEC >= k:
                continue
            var decoded = _e4m3_bytes_to_fp16(
                _chunk_vec[aligned](
                    src,
                    MXFP8_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE
                    * (MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q),
                )
            )
            comptime for t in range(MXFP8_OUTPUT_VECS_PER_INPUT_VEC):
                comptime pair = (
                    i * MXFP8_INPUT_VECS_PER_SCALE_VEC + q
                ) * MXFP8_OUTPUT_VECS_PER_INPUT_VEC + t
                var word: Int32
                comptime if pair < _HALF_LANES:
                    word = extract_word[pair](a_lo)
                else:
                    word = extract_word[pair - _HALF_LANES](a_hi)
                var weight = (
                    decoded.slice[
                        HVX_FP16_VECTOR_LEN, offset=HVX_FP16_VECTOR_LEN * t
                    ]()
                    * scales[i]
                )
                out = fmac_sf_hf[.float16, _LANES](
                    out,
                    splat_word_hf(word),
                    rebind[SIMD[.float16, _LANES]](weight),
                )
    return out


@inline(.always)
def _gemv_chunk_mxfp8_once[
    aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    scales: SwizzledScales,
) -> SIMD[.float32, _LANES]:
    """`_gemv_chunk_mxfp8_scaled` with the block scale applied once per block:
    each scale vector's products sum unscaled into fp32, then the (power-of-two,
    exact) scale is applied once. Only the fp32 association differs. `k` as
    in `_gemv_chunk_mxfp8_scaled`; a scale vector with none of the first `k`
    K values is skipped whole."""
    var a_lo = a.unsafe_load[width=_HALF_LANES](0)
    var a_hi = a.unsafe_load[width=_HALF_LANES](_HALF_LANES)
    var one = SIMD[.float16, _LANES](1)

    var out = acc
    comptime for i in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK):
        comptime if MXFP8_INPUT_VECS_PER_SCALE_VEC * i * _K_PER_INPUT_VEC >= k:
            continue
        var part = SIMD[.float32, _LANES](0)
        comptime for q in range(MXFP8_INPUT_VECS_PER_SCALE_VEC):
            comptime if (
                MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q
            ) * _K_PER_INPUT_VEC >= k:
                continue
            var decoded = _e4m3_bytes_to_fp16(
                _chunk_vec[aligned](
                    src,
                    MXFP8_NUM_SCALES_PER_CHUNK
                    + HVX_VECTOR_SIZE
                    * (MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q),
                )
            )
            comptime for t in range(MXFP8_OUTPUT_VECS_PER_INPUT_VEC):
                comptime pair = (
                    i * MXFP8_INPUT_VECS_PER_SCALE_VEC + q
                ) * MXFP8_OUTPUT_VECS_PER_INPUT_VEC + t
                var word: Int32
                comptime if pair < _HALF_LANES:
                    word = extract_word[pair](a_lo)
                else:
                    word = extract_word[pair - _HALF_LANES](a_hi)
                part = fmac_sf_hf[.float16, _LANES](
                    part,
                    splat_word_hf(word),
                    rebind[SIMD[.float16, _LANES]](
                        decoded.slice[
                            HVX_FP16_VECTOR_LEN, offset=HVX_FP16_VECTOR_LEN * t
                        ]()
                    ),
                )
        var scale = fmac_sf_hf[.float16, _LANES](
            SIMD[.float32, _LANES](0),
            rebind[SIMD[.float16, _LANES]](scales[i]),
            one,
        )
        out = out + part * scale
    return out


@inline(.always)
def _gemv_chunk_mxfp8[
    scale_once: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    acc: SIMD[.float32, _LANES],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
) -> SIMD[.float32, _LANES]:
    """Accumulates one chunk's contribution to its row-tile's 32 outputs.
    `gemv_mxfp6._gemv_chunk`'s MXFP8 counterpart: same operand flow, one
    E4M3 code byte per value in place of the 6-bit packs. `scale_once` selects
    `_gemv_chunk_mxfp8_once`; `aligned` promises a 128-byte aligned `src`.
    `k` as in `_gemv_chunk_mxfp8_scaled`."""
    var scale_bytes = _chunk_vec[aligned](src, 0)
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP8_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP8_MAX_SCALE_BYTE),
        "MXFP8 block scale outside the range the decode covers",
    )
    # The folded-scale helper is the mxfp8 codec's own, not
    # `mxfp6.e8m0_to_fp16_by_hand`: see this module's docstring. The whole
    # valid byte range folds in one multiply, so there is no wide path.
    var scales = swizzle_fp16_scales(_e8m0_to_fp16_folded_mxfp8(scale_bytes))
    comptime if scale_once:
        return _gemv_chunk_mxfp8_once[aligned, k=k](acc, src, a, scales)
    else:
        return _gemv_chunk_mxfp8_scaled[aligned, k=k](acc, src, a, scales)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_mxfp8[
    scale_once: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    num_chunks: Int,
):
    """Folds `num_chunks` chunks into the thread's accumulator; `hexagon_hvx` is
    load-bearing. `scale_once`: scale applied once per block (within R18);
    `aligned`: `buf` 128-byte aligned. Both default off. Each chunk folds only
    its first `k` K values: a grid's padded last chunk, whose codes past the
    grid's K are zero against a zero activation, so the skipped products add
    nothing."""
    comptime if aligned:
        debug_assert(
            (Int(buf) & (HVX_VECTOR_SIZE - 1)) == 0,
            "_gemv_accumulate_mxfp8[aligned]: chunk buffer not 128-B aligned",
        )
    comptime if scale_once and aligned and k == _CHUNK_K:
        _gemv_accumulate_mxfp8_fold[1](acc_slot, buf, a, 0, num_chunks)
        return
    var acc = acc_slot.unsafe_load[width=_LANES](0)
    comptime PAIRS_PER_CHUNK = _CHUNK_K // 2
    for c in range(num_chunks):
        acc = _gemv_chunk_mxfp8[scale_once, aligned, k=k](
            acc,
            buf.unsafe_offset(c * _CHUNK_BYTES),
            a.unsafe_offset(c * PAIRS_PER_CHUNK),
        )
    acc_slot.unsafe_store[width=_LANES](0, acc)


comptime MXFP8_FOLD_MAX_ROWS: Int = 2
"""Most rows one scale-once fold decodes for; more spill the register file
and overflow thread 0's ~27 KB stack."""


@inline(.always)
def _gemv_chunk_mxfp8_fold[
    M: Int
](
    mut acc: StaticTuple[SIMD[.float32, _LANES], M],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
):
    """`_gemv_chunk_mxfp8_once` for `M` rows, decoded once for all and with
    several blocks interleaved; each row's sum is the one-row's, bit for bit
    (row `m`'s activation is `m * a_row_pairs` on)."""
    var scale_bytes = _chunk_vec[True](src, 0)
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP8_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP8_MAX_SCALE_BYTE),
        "MXFP8 block scale outside the range the decode covers",
    )
    var scales = mx_block_scales_f32[MXFP8_GRID_EXPONENT](scale_bytes)
    # Blocks folded together: their partials are independent chains of
    # dependent multiply-accumulates, so with few rows several blocks run
    # interleaved to cover the multiply-accumulate latency.
    comptime G = max(1, NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK // M)
    comptime HALVES = 2 if G == NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK else 1
    comptime for grp in range(NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK // G):
        comptime i0 = grp * G
        comptime half0 = 0 if HALVES == 2 else (
            i0 * 2
        ) // NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
        var aw = StaticTuple[SIMD[.int32, _HALF_LANES], M * HALVES]()
        comptime for m in range(M):
            comptime for h in range(HALVES):
                aw[m * HALVES + h] = a.unsafe_offset(
                    m * a_row_pairs
                ).unsafe_load[width=_HALF_LANES]((half0 + h) * _HALF_LANES)
        var part = StaticTuple[SIMD[.float32, _LANES], M * G]()
        comptime for k in range(M * G):
            part[k] = SIMD[.float32, _LANES](0)
        comptime for q in range(MXFP8_INPUT_VECS_PER_SCALE_VEC):
            comptime for gi in range(G):
                comptime i = i0 + gi
                var decoded = _e4m3_bytes_to_fp16(
                    _chunk_vec[True](
                        src,
                        MXFP8_NUM_SCALES_PER_CHUNK
                        + HVX_VECTOR_SIZE
                        * (MXFP8_INPUT_VECS_PER_SCALE_VEC * i + q),
                    )
                )
                comptime for t in range(MXFP8_OUTPUT_VECS_PER_INPUT_VEC):
                    comptime pair = (
                        i * MXFP8_INPUT_VECS_PER_SCALE_VEC + q
                    ) * MXFP8_OUTPUT_VECS_PER_INPUT_VEC + t
                    comptime word_idx = pair % _HALF_LANES
                    comptime h = pair // _HALF_LANES - half0
                    var weight = rebind[SIMD[.float16, _LANES]](
                        decoded.slice[
                            HVX_FP16_VECTOR_LEN, offset=HVX_FP16_VECTOR_LEN * t
                        ]()
                    )
                    comptime for m in range(M):
                        part[gi * M + m] = fmac_sf_hf[.float16, _LANES](
                            part[gi * M + m],
                            splat_word_hf(
                                extract_word[word_idx](aw[m * HALVES + h])
                            ),
                            weight,
                        )
        comptime for gi in range(G):
            comptime for m in range(M):
                acc[m] = acc[m] + part[gi * M + m] * scales[i0 + gi]


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_mxfp8_fold[
    M: Int
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """Folds `num_chunks` chunks into `M <= MXFP8_FOLD_MAX_ROWS` rows'
    accumulators, row `m`'s `_LANES` floats past row `m - 1`'s. `hexagon_hvx`
    is load-bearing (heavily unrolled HVX body in a runtime loop)."""
    comptime assert (
        1 <= M <= MXFP8_FOLD_MAX_ROWS
    ), "_gemv_accumulate_mxfp8_fold: M exceeds the register file"
    debug_assert(
        (Int(buf) & (HVX_VECTOR_SIZE - 1)) == 0,
        "_gemv_accumulate_mxfp8_fold: chunk buffer not 128-B aligned",
    )
    var acc = StaticTuple[SIMD[.float32, _LANES], M]()
    comptime for m in range(M):
        acc[m] = acc_slot.unsafe_load[width=_LANES](m * _LANES)
    comptime PAIRS_PER_CHUNK = _CHUNK_K // 2
    for c in range(num_chunks):
        _gemv_chunk_mxfp8_fold[M](
            acc,
            buf.unsafe_offset(c * _CHUNK_BYTES),
            a.unsafe_offset(c * PAIRS_PER_CHUNK),
            a_row_pairs,
        )
    comptime for m in range(M):
        acc_slot.unsafe_store[width=_LANES](m * _LANES, acc[m])


@inline(.always)
def _fold_mxfp8_rows[
    M: Int
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """`_gemv_accumulate_mxfp8_fold` for `M` rows in passes of
    `MXFP8_FOLD_MAX_ROWS`; a row's sum does not depend on `M`."""
    comptime for g in range(ceildiv(M, MXFP8_FOLD_MAX_ROWS)):
        comptime rows = min(MXFP8_FOLD_MAX_ROWS, M - g * MXFP8_FOLD_MAX_ROWS)
        _gemv_accumulate_mxfp8_fold[rows](
            acc_slot.unsafe_offset(g * MXFP8_FOLD_MAX_ROWS * _LANES),
            buf,
            a.unsafe_offset(g * MXFP8_FOLD_MAX_ROWS * a_row_pairs),
            a_row_pairs,
            num_chunks,
        )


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
    handle. `gemv_mxfp6._submit_window`'s MXFP8 counterpart, re-derived here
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


@inline(.always)
def _standalone_prologue[
    win_chunks: Int, norm_a: Bool = False, norm_eps: Float32 = 0
](
    thread_id: Int,
    first_tile: Int,
    num_tiles: Int,
    chunks_per_tile: Int,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    tile: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    k_padded: Int,
    a_vtcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    bufs: Pointer[UInt8, MutUnsafeAnyOrigin],
    mut vtcm: VTCMAllocator,
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    write_normed: Bool,
    mut normed_handle: UInt32,
) -> UInt32:
    """Stages the activation, as the stage form does, with the launch's other
    first requests in flight beside it: each thread's first weight window
    (whose handle this returns; 0 when the thread has no tile) and the code
    image into the core's L2, one box per thread other than 0. Thread 0
    requests the activation ahead of its window because a thread's transfers
    land in order.

    With `norm_a`, thread 0 also requests `gamma` ahead of its window and
    replaces the staged row with its RMS norm before the caller's barrier
    publishes it. The weight windows land in `bufs` and `gamma` past the
    caller's scratch, so no transfer in flight writes the row. With
    `write_normed`, a transfer of the normed row to `normed` starts, whose
    handle goes to `normed_handle`."""
    var ha: UInt32 = 0
    var hg: UInt32 = 0
    var g_vtcm = a_vtcm
    if thread_id == 0:
        ha = DMAOps.submit_linear(
            UInt32(0),
            A.unsafe_bitcast[UInt8](),
            UInt32(K * 2),
            a_vtcm,
            True,
            0,
        )
        comptime if norm_a:
            g_vtcm = vtcm.alloc[UInt8](K * 2)
            hg = DMAOps.submit_linear(
                UInt32(0),
                gamma.unsafe_bitcast[UInt8](),
                UInt32(K * 2),
                g_vtcm,
                True,
                0,
            )
    else:
        _prefetch_code_box(thread_id - 1)
    var handle: UInt32 = 0
    if first_tile < num_tiles:
        handle = _submit_window[win_chunks](
            thread_id, tile, 0, chunks_per_tile, bufs
        )
    if thread_id == 0:
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        _ = DMAOps.wait(ha)
        comptime if norm_a:
            _ = DMAOps.wait(hg)
            RMSNorm2Pass[.float16, multiply_before_cast=False](K, norm_eps)(
                a_f16, a_f16, g_vtcm.unsafe_bitcast[Float16]()
            )
            if write_normed:
                normed_handle = DMAOps.submit_linear(
                    UInt32(0),
                    a_vtcm,
                    UInt32(K * 2),
                    normed.unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
        for k in range(K, k_padded):
            a_f16.unsafe_offset(k)[] = 0
    return handle


@inline(.always)
def gemv_mxfp8_impl[
    num_cores: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
    standalone: Bool = False,
    norm_a: Bool = False,
    norm_eps: Float32 = 0,
    scale_once: Bool = False,
    aligned: Bool = False,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """`C[N] = A[K] @ dequant(B).T` over the fixed MXFP8 grid, for M=1.

    `gemv_mxfp6_impl`'s MXFP8 counterpart without the gate/up fold (see the
    module docstring). The tiled backend pads M up to a 32-row crouton tile,
    expands every B tile to fp16 in VTCM and finalizes per tile -- fixed cost
    a single output row cannot amortize; this kernel streams the compressed
    grid straight into the multiply-accumulate instead.

    Parameters:
        num_cores: Number of NSPs the row-tiles are dealt across.
        EpiType: The `epilogue` functor's type.
        win_chunks: Chunks per DMA request, as in `gemv_mxfp6_impl`.
        standalone: The GEMV is the whole launch. A launch starts with its
            code out of the core's L2 and its first transfers slow to land,
            so this fetches the code image into L2 and requests each thread's
            first weight window before the activation barrier rather than
            after it. The arithmetic is unchanged. Off where the GEMV is one
            stage of a larger launch, which prefetches its own code.
        norm_a: Multiply by the RMS norm of `A` in place of `A`: the
            `mo.composite.reduce.rms_norm` body (no weight offset, rounded
            before the weight) runs on the staged row on every NSP, so the
            norm needs no launch of its own and no cross-core exchange.
            Needs `standalone`: the norm runs in its prologue.
        norm_eps: The RMS norm's epsilon, with `norm_a`.
        scale_once: Apply each block scale once per block, not per element.
        aligned: `B`'s chunks are 128-byte aligned.

    Args:
        C: Output, shape [N].
        A: Activation, shape [K].
        B: MXFP8 grid, `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)`
            chunks, `MXFP8_NUM_BYTES_PER_CHUNK` bytes each.
        K: Inner dimension.
        N: Output dimension.
        epilogue: Functor called as `epilogue[1, dtype](0, j, val)` for each
            output column `j`, in place of the plain store.
        gamma: The RMS norm's weight, shape [K]. Read only with `norm_a`.
        normed: The normed row, shape [K], which NSP 0 writes for other
            consumers of it. Written only with `norm_a`.
    """
    comptime assert standalone or not norm_a, "`norm_a` needs `standalone`"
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
    debug_assert(
        gemv_mxfp8_vtcm_bytes[win_chunks](K) <= vtcm.size,
        "gemv_mxfp8 scratch exceeds the VTCM budget",
    )

    # Stage the activation once per NSP. The K tail past `K` is zeroed so the
    # grid's padded last chunk cannot contribute, and the existing
    # `sync_hvx_threads` barrier publishes it -- DMA/HMX threads have already
    # returned, so a barrier spanning them would deadlock.
    var first_handle: UInt32 = 0
    var normed_handle: UInt32 = 0
    comptime if standalone:
        first_handle = _standalone_prologue[win_chunks, norm_a, norm_eps](
            thread_id,
            nsp_id + effective_num_cores * thread_id,
            num_tiles,
            chunks_per_tile,
            A,
            B.unsafe_offset(
                (nsp_id + effective_num_cores * thread_id) * tile_bytes
            ),
            K,
            k_padded,
            a_vtcm,
            bufs,
            vtcm,
            gamma,
            normed,
            nsp_id == 0,
            normed_handle,
        )
    else:
        if thread_id == 0:
            var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
            var ha = DMAOps.submit_linear(
                UInt32(0),
                A.unsafe_bitcast[UInt8](),
                UInt32(K * 2),
                a_vtcm,
                True,
                0,
            )
            _ = DMAOps.wait(ha)
            for k in range(K, k_padded):
                a_f16.unsafe_offset(k)[] = 0
    sync_hvx_threads(UInt32(thread_id))
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()

    # NSPs before threads: the weight stream is a per-NSP resource, so the
    # per-NSP tile count is what bounds the slowest core.
    var first_tile = nsp_id + effective_num_cores * thread_id
    var tile_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_tile >= num_tiles:
        comptime if norm_a:
            if normed_handle != 0:
                _ = DMAOps.wait(normed_handle)
        return
    var my_tiles = ceildiv(num_tiles - first_tile, tile_stride)
    var total_wins = my_tiles * wins_per_tile

    var handle: UInt32
    comptime if standalone:
        handle = first_handle
    else:
        handle = _submit_window[win_chunks](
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
            acc_slot.unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var nch = _window_chunks[win_chunks](w, chunks_per_tile)
        _gemv_accumulate_mxfp8[scale_once, aligned](
            acc_slot,
            cur,
            a_pairs.unsafe_offset(w * win_chunks * (_CHUNK_K // 2)),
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
            var row0 = (first_tile + ti * tile_stride) * _TILE_ROWS
            if row0 + _TILE_ROWS <= N:
                C.unsafe_store[width=_HALF_LANES](
                    row0,
                    epilogue[_HALF_LANES, .float16](
                        0, row0, rows.cast[.float16]()
                    ),
                )
            else:
                for r in range(N - row0):
                    var val = rows[r].cast[.float16]()
                    C.unsafe_offset(row0 + r)[] = epilogue[1, .float16](
                        0, row0 + r, SIMD[.float16, 1](val)
                    )[0]
    comptime if norm_a:
        if normed_handle != 0:
            _ = DMAOps.wait(normed_handle)


@inline(.never)
def gemv_mxfp8_kernel[
    num_cores: Int,
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
    standalone: Bool = False,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_mxfp8_impl[
        num_cores,
        win_chunks=win_chunks,
        standalone=standalone,
    ](C, A, B, K, N, gemv_no_epilogue, A, C)


@inline(.never)
def gemv_mxfp8_kernel[
    num_cores: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
    standalone: Bool = False,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
):
    gemv_mxfp8_impl[
        num_cores,
        EpiType=EpiType,
        win_chunks=win_chunks,
        standalone=standalone,
    ](C, A, B, K, N, epilogue, A, C)


@inline(.never)
def gemv_mxfp8_rms_norm_kernel[
    num_cores: Int,
    norm_eps: Float32,
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    """`normed = rms_norm(A) * gamma` and `C = normed @ dequant(B).T` in
    one launch, for M=1: `gemv_mxfp8_impl` with `norm_a`, a standalone
    launch."""
    gemv_mxfp8_impl[
        num_cores,
        win_chunks=win_chunks,
        standalone=True,
        norm_a=True,
        norm_eps=norm_eps,
    ](C, A, B, K, N, gemv_no_epilogue, gamma, normed)


@inline(.always)
def _gemv_chunk_mxfp8_batched[
    M: Int, scale_once: Bool = False, aligned: Bool = False, k: Int = _CHUNK_K
](
    mut acc: StaticTuple[SIMD[.float32, _LANES], M],
    src: Pointer[UInt8, MutUnsafeAnyOrigin],
    stage: Pointer[Int32, MutUnsafeUntrackedOrigin],
):
    """Accumulates one chunk into all `M` query rows' 32-row accumulators.
    `gemv_mxfp6._gemv_chunk_batched`'s MXFP8 counterpart. The only thing that
    scales with `M` is the multiply-accumulate: the chunk is read once and
    decoded once, then each weight vector is applied to every row, in the
    one-row order. `stage` holds the chunk's activation words
    (`gemv_mxfp6._stage_chunk_rows`). `k` as in `_gemv_chunk_mxfp8_scaled`:
    only the input vectors holding the chunk's first `k` K values are
    folded.

    The scale vectors and the code input vectors are runtime loops, one
    input vector a step, for the reason `gemv_mxfp6._gemv_chunk_batched`
    gives: the hoisted activation splats spill and can overflow the thread
    stack. Aligned scale-once full chunks take the fold path instead."""
    var scale_bytes = _chunk_vec[aligned](src, 0)
    debug_assert(
        Bool(scale_bytes.reduce_min() >= MXFP8_MIN_FOLDED_SCALE_BYTE)
        and Bool(scale_bytes.reduce_max() <= MXFP8_MAX_SCALE_BYTE),
        "MXFP8 block scale outside the range the decode covers",
    )
    comptime PACKED_VECS = min(
        NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK * MXFP8_INPUT_VECS_PER_SCALE_VEC,
        ceildiv(k, _K_PER_INPUT_VEC),
    )
    comptime SCALE_BYTES_PER_VEC = (
        MXFP8_NUM_SCALES_PER_CHUNK // NUM_SWIZZLED_SCALE_HVX_VECS_PER_CHUNK
    )
    comptime if scale_once:
        comptime assert M <= 3, "scale_once batched: M <= 3 (registers)"
    for i in range(ceildiv(PACKED_VECS, MXFP8_INPUT_VECS_PER_SCALE_VEC)):
        # Scale vector `i` is the first one of the bytes from `32 * i` on,
        # which keeps the decoded scales out of a runtime-indexed tuple.
        var scale = rebind[SIMD[.float16, _LANES]](
            swizzle_fp16_scales(
                _e8m0_to_fp16_folded_mxfp8(
                    # Offset 32 * i is not 128-byte aligned: plain load.
                    src.unsafe_offset(i * SCALE_BYTES_PER_VEC).unsafe_load[
                        width=HVX_VECTOR_SIZE
                    ]()
                )
            )[0]
        )
        var part = StaticTuple[SIMD[.float32, _LANES], M]()
        comptime if scale_once:
            comptime for m in range(M):
                part[m] = SIMD[.float32, _LANES](0)
        var g0 = i * MXFP8_INPUT_VECS_PER_SCALE_VEC
        for g in range(
            g0, min(g0 + MXFP8_INPUT_VECS_PER_SCALE_VEC, PACKED_VECS)
        ):
            var decoded = _e4m3_bytes_to_fp16(
                _chunk_vec[aligned](
                    src, MXFP8_NUM_SCALES_PER_CHUNK + HVX_VECTOR_SIZE * g
                )
            )
            comptime for t in range(MXFP8_OUTPUT_VECS_PER_INPUT_VEC):
                var pair = g * MXFP8_OUTPUT_VECS_PER_INPUT_VEC + t
                var raw = rebind[SIMD[.float16, _LANES]](
                    decoded.slice[
                        HVX_FP16_VECTOR_LEN, offset=HVX_FP16_VECTOR_LEN * t
                    ]()
                )
                comptime for m in range(M):
                    var word = splat_word_hf(
                        stage.unsafe_offset(
                            m * _PAIRS_PER_CHUNK + pair
                        ).unsafe_load()
                    )
                    comptime if scale_once:
                        part[m] = fmac_sf_hf[.float16, _LANES](
                            part[m], word, raw
                        )
                    else:
                        acc[m] = fmac_sf_hf[.float16, _LANES](
                            acc[m], word, raw * scale
                        )
        comptime if scale_once:
            var scale32 = fmac_sf_hf[.float16, _LANES](
                SIMD[.float32, _LANES](0), scale, SIMD[.float16, _LANES](1)
            )
            comptime for m in range(M):
                acc[m] = acc[m] + part[m] * scale32


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_accumulate_mxfp8_batched[
    M: Int, k: Int = _CHUNK_K, scale_once: Bool = False, aligned: Bool = False
](
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    buf: Pointer[UInt8, MutUnsafeAnyOrigin],
    a: Pointer[Int32, MutUnsafeAnyOrigin],
    a_row_pairs: Int,
    num_chunks: Int,
):
    """Folds `num_chunks` back-to-back chunks into all `M` accumulators.

    `hexagon_hvx` for the same reason `_gemv_accumulate_mxfp8` needs it.
    `k` as in `_gemv_accumulate_mxfp8`.
    """
    comptime if aligned:
        debug_assert(
            (Int(buf) & (HVX_VECTOR_SIZE - 1)) == 0,
            "_gemv_accumulate_mxfp8_batched[aligned]: buffer not 128-B aligned",
        )
    comptime if scale_once and aligned and k == _CHUNK_K:
        _fold_mxfp8_rows[M](acc_slot, buf, a, a_row_pairs, num_chunks)
        return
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
        _gemv_chunk_mxfp8_batched[M, scale_once, aligned, k](
            acc, buf.unsafe_offset(c * _CHUNK_BYTES), stage
        )
    comptime for m in range(M):
        acc_slot.unsafe_store[width=_LANES](m * _LANES, acc[m])


@inline(.always)
def gemv_mxfp8_batched_impl[
    num_cores: Int,
    M: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
    scale_once: Bool = False,
    aligned: Bool = False,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
):
    """`C[M, N] = A[M, K] @ dequant(B).T` over the fixed MXFP8 grid.

    The few-row counterpart of `gemv_mxfp8_impl`, `gemv_mxfp6_batched_impl`'s
    MXFP8 counterpart without the fold. Too few rows for the tiled backend,
    whose cost is flat in M from the 32-row crouton padding; the grid is read
    once regardless of M and the query rows ride inside the weight stream.
    Only the multiply-accumulate scales with M, and it does so from the first
    added row because at M=1 the accumulate already fills the weight DMA. See
    `gemv_mxfp8_batch_band_applies` (adapter.mojo) for where that stops
    paying.

    Bit-identical to `M` separate `gemv_mxfp8_impl` calls: each row keeps its
    own accumulator and sees the same chunks in the same order, so every
    output is the same sequence of multiply-accumulates. A verify forward has
    to agree with what sequential decode would have produced.

    Parameters:
        num_cores: Number of NSPs the row-tiles are dealt across.
        M: Query rows. Comptime: it sets the accumulator count, which has to
            be a register-file quantity rather than a loop bound.
        EpiType: The `epilogue` functor's type.
        win_chunks: Chunks per DMA request, as in `gemv_mxfp8_impl`.
        scale_once: Apply each block scale once per block, not per element.
        aligned: `B`'s chunks are 128-byte aligned.

    Args:
        C: Output, shape [M, N] row-major.
        A: Activation, shape [M, K] row-major.
        B: MXFP8 grid, `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)`
            chunks, `MXFP8_NUM_BYTES_PER_CHUNK` bytes each.
        K: Inner dimension.
        N: Output dimension.
        epilogue: Functor called as `epilogue[w, dtype](m, j, val)` for each
            row `m`'s output columns starting at `j`, in place of the plain
            store.
    """
    comptime assert M >= 1, "gemv_mxfp8_batched_impl needs at least one row"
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
    # Invariant, not the guard: the dispatch predicate
    # (`gemv_mxfp8_batch_band_applies`) is what keeps an over-budget shape
    # from reaching this kernel at all, because this assert is compiled out at
    # the default assert level.
    debug_assert(
        gemv_mxfp8_vtcm_bytes[win_chunks](K, rows=M) <= vtcm.size,
        "gemv_mxfp8 batched scratch exceeds the VTCM budget",
    )

    # Stage all M activation rows once per NSP. Each row lands in its own
    # `k_padded`-wide slot with the tail past `K` zeroed, so the grid's padded
    # last chunk cannot contribute -- a single contiguous (1D) [M, K] transfer
    # would leave row m+1 sitting in row m's padding, hence the 2D descriptor
    # below.
    if thread_id == 0:
        var a_f16 = a_vtcm.unsafe_bitcast[Float16]()
        var row_stride = a_row_bytes // 2
        debug_assert(
            UInt32(K * 2) <= UINT16_MAX_U32,
            (
                "gemv_mxfp8 batched A stage: K*2 exceeds the 2D DMA"
                " descriptor's 16-bit width field"
            ),
        )
        # Source rows are K*2-contiguous in DDR; destination rows are
        # `a_row_bytes`-strided (padded for `k_padded` and vector alignment).
        # Those strides only coincide when K is already a multiple of 64, so
        # this is a genuine rectangular copy -- one `submit_2d` call for all M
        # rows, not M serialized submit+wait round trips.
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
        _gemv_accumulate_mxfp8_batched[
            M, scale_once=scale_once, aligned=aligned
        ](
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
                    C.unsafe_store[width=_HALF_LANES](
                        m * N + row0,
                        epilogue[_HALF_LANES, .float16](
                            m, row0, rows.cast[.float16]()
                        ),
                    )
                else:
                    for r in range(N - row0):
                        var val = rows[r].cast[.float16]()
                        C.unsafe_offset(m * N + row0 + r)[] = epilogue[
                            1, .float16
                        ](m, row0 + r, SIMD[.float16, 1](val))[0]


@inline(.always)
def gemv_mxfp8_batched_tiles[
    M: Int, win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS
](
    C0: Pointer[Float16, MutUnsafeAnyOrigin],
    C1: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    tiles0: Int,
    tile_lo: Int,
    tile_hi: Int,
    a_vtcm: Pointer[Float16, MutUnsafeAnyOrigin],
    a_row_bytes: Int,
    K: Int,
    bufs: Pointer[UInt8, MutUnsafeAnyOrigin],
    acc_slot: Pointer[Float32, MutUnsafeAnyOrigin],
    thread_id: Int,
):
    """One worker's run of whole row-tiles `[tile_lo, tile_hi)` of two back-to-
    back MXFP8 grids `B` (`tiles0` tiles each: the first writes `C0`, the
    second `C1`, both `[M, tiles0 * 32]`)."""
    comptime WIN_BYTES = win_chunks * _CHUNK_BYTES
    var chunks_per_tile = ceildiv(K, _CHUNK_K)
    var tile_bytes = chunks_per_tile * _CHUNK_BYTES
    var wins_per_tile = ceildiv(chunks_per_tile, win_chunks)
    var my_tiles = tile_hi - tile_lo
    if my_tiles <= 0:
        return
    var n_stride = tiles0 * _TILE_ROWS
    var a_pairs = a_vtcm.unsafe_bitcast[Int32]()
    var a_row_pairs = a_row_bytes // 4
    var total_wins = my_tiles * wins_per_tile

    var handle = _submit_window[win_chunks](
        thread_id,
        B.unsafe_offset(tile_lo * tile_bytes),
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
                B.unsafe_offset((tile_lo + ti_n) * tile_bytes),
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
        _gemv_accumulate_mxfp8_batched[M](
            acc_slot,
            cur,
            a_pairs.unsafe_offset(w * win_chunks * (_CHUNK_K // 2)),
            a_row_pairs,
            nch,
        )

        if w + 1 == wins_per_tile:
            var t = tile_lo + ti
            var c = C0
            var row0 = t * _TILE_ROWS
            if t >= tiles0:
                c = C1
                row0 = (t - tiles0) * _TILE_ROWS
            comptime for m in range(M):
                var halves = acc_slot.unsafe_load[width=_LANES](
                    m * _LANES
                ).split()
                var rows = rebind[SIMD[.float32, _HALF_LANES]](
                    halves[0]
                ) + rebind[SIMD[.float32, _HALF_LANES]](halves[1])
                c.unsafe_store[width=_HALF_LANES](
                    m * n_stride + row0, rows.cast[.float16]()
                )


@inline(.never)
def gemv_mxfp8_batched_kernel[
    num_cores: Int,
    M: Int,
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    gemv_mxfp8_batched_impl[
        num_cores,
        M=M,
        win_chunks=win_chunks,
    ](C, A, B, K, N, gemv_no_epilogue)


@inline(.never)
def gemv_mxfp8_batched_kernel[
    num_cores: Int,
    M: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    win_chunks: Int = MXFP8_GEMV_WIN_CHUNKS,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    epilogue: EpiType,
):
    gemv_mxfp8_batched_impl[
        num_cores,
        M=M,
        EpiType=EpiType,
        win_chunks=win_chunks,
    ](C, A, B, K, N, epilogue)


# Chunks per weight DMA of the prestaged-A kernel.
comptime MXFP8_PRESTAGED_WIN_CHUNKS: Int = 10


def gemv_mxfp8_prestaged_vtcm_bytes[
    win_chunks: Int = MXFP8_PRESTAGED_WIN_CHUNKS
](K: Int, N: Int, rows: Int, core_cnt: Int) -> Int:
    """Scratch `gemv_mxfp8_prestaged_impl` allocates from VTCM offset 0 on one
    core: the B double buffers, the accumulators and the per-(tile, thread)
    partial slots of the most tiles one core takes at `core_cnt` cores."""
    var cores = core_cnt if core_cnt > 0 else Int(npu_num_cores())
    var tiles = ceildiv(ceildiv(N, _TILE_ROWS), cores)
    return (
        _NUM_COMPUTE_THREADS * 2 * win_chunks * _CHUNK_BYTES
        + _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
        + tiles * _NUM_COMPUTE_THREADS * rows * _ACC_BYTES
    )


@inline(.always)
def _prestaged_store_tile[
    M: Int
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    N: Int,
    row0: Int,
    sums: StaticTuple[SIMD[.float32, _LANES], M],
):
    """Stores one row-tile's `M` rows of 32 outputs from their fp32 lane
    accumulators (lane `r` holds row `r`'s even K, lane `32 + r` its odd K).
    Rows past `N` are not written."""
    comptime for m in range(M):
        var halves = sums[m].split()
        var rows = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
            SIMD[.float32, _HALF_LANES]
        ](halves[1])
        if row0 + _TILE_ROWS <= N:
            C.unsafe_store[width=_HALF_LANES](
                m * N + row0, rows.cast[.float16]()
            )
        else:
            for r in range(N - row0):
                C.unsafe_offset(m * N + row0 + r)[] = rows[r].cast[.float16]()


@inline(.always)
def gemv_mxfp8_prestaged_impl[
    num_cores: Int,
    M: Int,
    win_chunks: Int = MXFP8_PRESTAGED_WIN_CHUNKS,
    scale_once: Bool = False,
](
    C0: Pointer[Float16, MutUnsafeAnyOrigin],
    B0: Pointer[UInt8, MutUnsafeAnyOrigin],
    N0: Int,
    C1: Pointer[Float16, MutUnsafeAnyOrigin],
    B1: Pointer[UInt8, MutUnsafeAnyOrigin],
    N1: Int,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    K: Int,
    core_lo: Int,
    core_cnt: Int,
):
    """`C0[M, N0] = A @ dequant(B0).T` and `C1[M, N1] = A @ dequant(B1).T` (`N1`
    may be 0) over the fixed MXFP8 grid for `M <= 8` rows, with `A` already
    in this core's VTCM."""
    comptime assert M >= 1, "gemv_mxfp8_prestaged_impl needs at least one row"
    comptime WIN_BYTES = win_chunks * _CHUNK_BYTES
    comptime NT = _NUM_COMPUTE_THREADS
    comptime PAIRS_PER_CHUNK = _CHUNK_K // 2
    var tid = Int(npu_thread_idx())
    if tid >= NT:
        return
    var nsp_id = Int(npu_core_idx())
    var ncores = min(Int(num_cores), Int(npu_num_cores()))
    if core_cnt > 0:
        if nsp_id < core_lo or nsp_id >= core_lo + core_cnt:
            return
        nsp_id -= core_lo
        ncores = core_cnt
    debug_assert(K % _CHUNK_K == 0, "gemv_mxfp8_prestaged: K % 128 != 0")

    var cpt = K // _CHUNK_K
    var t0 = ceildiv(N0, _TILE_ROWS)
    var t_all = t0 + ceildiv(N1, _TILE_ROWS)
    var t_lo = (nsp_id * t_all) // ncores
    var my_tiles = ((nsp_id + 1) * t_all) // ncores - t_lo
    # Uniform over the core's threads: all four return, or none does.
    if my_tiles <= 0:
        return
    var tot = my_tiles * cpt
    var c0 = (tid * tot) // NT
    var c1 = ((tid + 1) * tot) // NT

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(NT * 2 * WIN_BYTES)
    var bufs = win_ring.unsafe_offset(tid * 2 * WIN_BYTES)
    var acc_base = vtcm.alloc(NT * M * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(tid * M * _ACC_BYTES).unsafe_bitcast[
        Float32
    ]()
    var part = vtcm.alloc(my_tiles * NT * M * _ACC_BYTES).unsafe_bitcast[
        Float32
    ]()
    debug_assert(
        vtcm.used() <= vtcm.size, "gemv_mxfp8 prestaged scratch exceeds VTCM"
    )
    var a_pairs = A.unsafe_bitcast[Int32]()
    var a_row_pairs = K // 2

    # The run starting at core-local chunk `g`: its tile, first chunk in the
    # tile, and chunk count (inside the tile and the thread's range).
    var g = c0
    var handle: UInt32 = 0
    if g < c1:
        var tl = g // cpt
        var k0 = g - tl * cpt
        var n = min(win_chunks, min(cpt - k0, c1 - g))
        var gt = t_lo + tl
        var src: Pointer[UInt8, MutUnsafeAnyOrigin]
        if gt < t0:
            src = B0.unsafe_offset((gt * cpt + k0) * _CHUNK_BYTES)
        else:
            src = B1.unsafe_offset(((gt - t0) * cpt + k0) * _CHUNK_BYTES)
        handle = DMAOps.submit_linear(
            UInt32(tid), src, UInt32(n * _CHUNK_BYTES), bufs, True, 0
        )
    var wi = 0
    while g < c1:
        var tl = g // cpt
        var k0 = g - tl * cpt
        var n = min(win_chunks, min(cpt - k0, c1 - g))
        var nxt = g + n
        var next_handle: UInt32 = 0
        if nxt < c1:
            var tl_n = nxt // cpt
            var k0_n = nxt - tl_n * cpt
            var n_n = min(win_chunks, min(cpt - k0_n, c1 - nxt))
            var gt_n = t_lo + tl_n
            var src_n: Pointer[UInt8, MutUnsafeAnyOrigin]
            if gt_n < t0:
                src_n = B0.unsafe_offset((gt_n * cpt + k0_n) * _CHUNK_BYTES)
            else:
                src_n = B1.unsafe_offset(
                    ((gt_n - t0) * cpt + k0_n) * _CHUNK_BYTES
                )
            next_handle = DMAOps.submit_linear(
                UInt32(tid),
                src_n,
                UInt32(n_n * _CHUNK_BYTES),
                bufs.unsafe_offset((1 - (wi & 1)) * WIN_BYTES),
                True,
                0,
            )
        _ = DMAOps.wait(handle)
        handle = next_handle

        if k0 == 0 or g == c0:
            comptime for m in range(M):
                acc_slot.unsafe_store[width=_LANES](
                    m * _LANES, SIMD[.float32, _LANES](0)
                )
        _gemv_accumulate_mxfp8_batched[M, scale_once=scale_once, aligned=True](
            acc_slot,
            bufs.unsafe_offset((wi & 1) * WIN_BYTES),
            a_pairs.unsafe_offset(k0 * PAIRS_PER_CHUNK),
            a_row_pairs,
            n,
        )
        if k0 + n == cpt or nxt == c1:
            var slot = part.unsafe_offset((tl * NT + tid) * M * _LANES)
            comptime for m in range(M):
                slot.unsafe_store[width=_LANES](
                    m * _LANES,
                    acc_slot.unsafe_load[width=_LANES](m * _LANES),
                )
        g = nxt
        wi += 1

    # Every thread's partials are in VTCM; tile `tl` is finished by thread
    # `tl % NT`, summing the threads whose chunk range meets the tile's, in
    # thread order.
    sync_hvx_threads(UInt32(tid))
    for tl in range(tid, my_tiles, NT):
        var lo_c = tl * cpt
        var hi_c = lo_c + cpt
        var sums = StaticTuple[SIMD[.float32, _LANES], M]()
        comptime for m in range(M):
            sums[m] = SIMD[.float32, _LANES](0)
        for t in range(NT):
            var lo = max((t * tot) // NT, lo_c)
            var hi = min(((t + 1) * tot) // NT, hi_c)
            if lo < hi:
                var slot = part.unsafe_offset((tl * NT + t) * M * _LANES)
                comptime for m in range(M):
                    sums[m] = sums[m] + slot.unsafe_load[width=_LANES](
                        m * _LANES
                    )
        var gt = t_lo + tl
        if gt < t0:
            _prestaged_store_tile[M](C0, N0, gt * _TILE_ROWS, sums)
        else:
            _prestaged_store_tile[M](C1, N1, (gt - t0) * _TILE_ROWS, sums)
    # The next stage's scratch overlays this one's: no thread leaves while
    # another still reads the partials.
    sync_hvx_threads(UInt32(tid))


@inline(.never)
def gemv_mxfp8_prestaged_kernel[
    num_cores: Int,
    M: Int,
    win_chunks: Int = MXFP8_PRESTAGED_WIN_CHUNKS,
    scale_once: Bool = False,
](
    C0: Pointer[Float16, MutUnsafeAnyOrigin],
    B0: Pointer[UInt8, MutUnsafeAnyOrigin],
    N0: Int,
    C1: Pointer[Float16, MutUnsafeAnyOrigin],
    B1: Pointer[UInt8, MutUnsafeAnyOrigin],
    N1: Int,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    K: Int,
    core_lo: Int,
    core_cnt: Int,
):
    """`gemv_mxfp8_prestaged_impl` as a kernel entry point."""
    gemv_mxfp8_prestaged_impl[
        num_cores, M, win_chunks=win_chunks, scale_once=scale_once
    ](C0, B0, N0, C1, B1, N1, A, K, core_lo, core_cnt)
