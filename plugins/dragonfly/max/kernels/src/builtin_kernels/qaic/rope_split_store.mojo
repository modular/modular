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
"""Fused RoPE + split + paged-KV-store for the Dragonfly NPU backend.

NPU implementation of the `kv_cache.rope_split_store.ragged.paged` custom op. The
GPU reference lives at `max/kernels/src/nn/rope_split_store.mojo`: it reads a
flat `[total_seq_len, q_dim + k_dim + v_dim]` QKV matmul output, applies RoPE
to the Q and K regions, stores roped K and raw V into the paged KV cache, and
writes roped Q to an output buffer.

Unlike the GPU path we cannot hand the device a `PagedKVCacheCollection`
struct: the NPU closure serializer only handles flat leaf captures (pointers
get zeroed + FAM-patched, `Int`s are truncated to `Int32`), so a named
register-passable struct of pointers is rejected at build time. Every input is
therefore passed as a flat raw pointer plus integer dims, and the page-table
arithmetic (`PagedKVCache.store` in `kv_cache/types.mojo`) is replicated by
hand on-device.

A single fused launch over the (total_seq_len, num_q_heads) work-items:
every work-item applies RoPE to its Q head and writes q_out; because of GQA
(num_q_heads >= num_kv_heads) the first num_kv_heads work-items per token also
RoPE+scatter K (kv_idx 0) and copy V (kv_idx 1) into the paged cache. Folding
RoPE, the split, and the KV-cache store into this single launch avoids a
separate kernel dispatch per step.
"""

import extensibility

from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from std.math import align_up, ceildiv, gcd, sqrt
from std.sys import size_of

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import Coord, coord_to_index_list

from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer
from qaic_max.dma import DMAPointer
from qaic_max.qshim import qshim_get_base_vtcm_addr
from .kv_cache.deferred import (
    KVBlockMapping,
    KVCacheArg,
    deferred_kv_blocks,
    dma_kv_store_row,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hvx_mask,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    num_hvx_threads,
)
from std.utils.index import IndexList
from std.utils.numerics import FPUtils
from std.os import abort

from ._device import DRAGONFLY
from .softmax.reduce import reduce_add
from .utils import DRAGONFLY_NUM_CORES, require_packed_pages


# ===-----------------------------------------------------------------------===#
# Ragged helper (self-contained — avoids a dep on `nn._ragged_utils`).
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _batch_of(
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    global_token_idx: Int,
) -> Int:
    """Maps a flat token index to its sequence index.

    `row_offsets` holds `batch_size + 1` cumulative token counts, so
    sequence `b` owns the flat range `[row_offsets[b], row_offsets[b+1])`.
    Returns the first such `b`, or `batch_size - 1` past the last offset.
    Each read of `row_offsets` is a slow device-memory load and every work
    item calls this, so the search is binary.
    """
    var lo = 0
    var hi = batch_size - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if global_token_idx < Int(row_offsets.unsafe_offset(mid + 1)[]):
            hi = mid
        else:
            lo = mid + 1
    return lo


# ===-----------------------------------------------------------------------===#
# HVX-vectorized inner kernels (per (token, head) work-item).
# ===-----------------------------------------------------------------------===#
#
# These helpers move each head with explicit width-`W` loads/stores so the
# kernel issues HVX vector instructions instead of scalar per-element ones
# (scalar access leaves the NPU's DDR bandwidth largely idle). `W` is the HVX
# fp16 lane count (128-byte vector / 2 bytes). Any head whose half-dim is not a
# multiple of `W` falls back to a scalar tail, so non-aligned shapes stay
# correct.

comptime VW = 64  # HVX fp16 lanes per vector (128 B / 2 B).

# MXINT8 block: one fp16 absmax scale per `mxint8_block[head_dim]()` contiguous
# head-dim elements, the widest block up to `MXINT8_BLOCK_MAX` that divides the
# row: 128 for gemma4's 512 / 256, 64 for MLA's 576-wide latent row. The one
# definition the write kernels, the FA read kernels and the host scale-buffer
# granularity all derive from; a second copy anywhere is how the paged scale
# ring was overrun at depth (host granularity 128 against a kernel block of 64).
comptime MXINT8_BLOCK_MAX: Int = 128


@inline(.always)
def mxint8_block[head_dim: Int]() -> Int:
    """Returns the MXINT8 scale block for a `head_dim`-wide row.

    `gcd(MXINT8_BLOCK_MAX, head_dim)`, so it always divides the row. Below 32
    the per-block scale traffic no longer pays for the int8 bytes it saves,
    so such a row must not run int8.
    """
    comptime block = mxint8_block(head_dim)
    comptime assert block >= 32, (
        "MXINT8 block must be >= 32: head_dim must share a factor of at least"
        " 32 with 128"
    )
    return block


@inline(.always)
def mxint8_block(head_dim: Int) -> Int:
    """Returns the MXINT8 scale block for a `head_dim`-wide row known only at
    run time, for host-side shape checks.

    The device paths call `mxint8_block[head_dim]()`, which also rejects a
    block below 32.
    """
    return gcd(MXINT8_BLOCK_MAX, head_dim)


@inline(.always)
def has_rope_base(rope_base: Pointer[Int32, MutUnsafeAnyOrigin]) -> Bool:
    """Returns whether `rope_base` holds each sequence's first table row rather
    than the dangling default. Unsigned: a device address past 2 GiB is a
    negative `Int`, which would read as the default and drop the table bases."""
    return UInt(Int(rope_base)) >= 4096


@inline(.always)
def mxint8_row_bytes[head_dim: Int]() -> Int:
    """Returns the bytes of one fused MXINT8 K or V row: the `head_dim` int8
    codes, then their `head_dim / mxint8_block` fp16 scales."""
    return head_dim + 2 * (head_dim // mxint8_block[head_dim]())


@inline(.always)
def mxint8_row_stride(head_dim: Int, block: Int) -> Int:
    """Returns the bytes between two cache rows: the payload (codes plus
    scales) padded to 32 B so pages tile with state pages."""
    return align_up(head_dim + 2 * (head_dim // block), 32)


@inline(.always)
def mxint8_row_stride[head_dim: Int]() -> Int:
    """Returns `mxint8_row_stride` of a `head_dim` row at its block."""
    return mxint8_row_stride(head_dim, mxint8_block[head_dim]())


@inline(.always)
def mxint8_row_pitch[head_dim: Int]() -> Int:
    """Returns the VTCM pitch of a fused row: `mxint8_row_bytes` rounded up
    to an HVX vector, so every row's codes and scales load aligned."""
    return align_up(mxint8_row_bytes[head_dim](), HVX_VECTOR_SIZE)


# PER-HEAD int8-KV A/B selector (edit + recompile). When
# True, the int8 KV path quantizes/dequantizes with a FROZEN per-kv-head scale
# (one value per head, constant across tokens AND head_dim) that folds into the
# FA softmax/output scale -- generalizing the per-tensor fold from 1 to Hkv
# constants. Keep in sync with `mha_ragged_paged.mojo`'s `_INT8_KV_PERHEAD`.
comptime _INT8_KV_PERHEAD: Bool = False

# PER-CHANNEL int8-KV A/B selector (edit + recompile, mutually exclusive with
# `_INT8_KV_PERHEAD` / per-block MXINT8 / per-tensor). Generalizes per-head from
# a SCALAR-per-head deq to a D-VECTOR-per-(kv-head, head_dim channel): one fp16
# scale per head_dim CHANNEL, FROZEN over the prompt (isolates gemma4's
# persistent per-channel massive-activation outliers -- the accuracy thesis --
# instead of coarsening a whole head_dim block onto one outlier). Realizes the
# design's per-page x per-channel scheme via the decode-safe FROZEN-per-channel
# form (design "alternative C"): a per-page (per-128-token) refresh is
# decode-append-incompatible without KV read-back / re-quant, so the scale is
# frozen from the prompt and reused (outliers are token-persistent, so the
# per-page vs frozen absmax differ negligibly). Reuses the per-head table
# machinery + the `kv_scales` operand front (no new graph operand, no Python
# scale-shape change). Keep in sync with `mha_ragged_paged.mojo`'s
# `_INT8_KV_PERCHAN`.
comptime _INT8_KV_PERCHAN: Bool = False

# PER-TOKEN int8-KV A/B selector (edit + recompile, mutually exclusive with
# `_INT8_KV_PERHEAD` / `_INT8_KV_PERCHAN` / per-block MXINT8 / per-tensor). ONE
# fp16 absmax scale per (token, kv-head), constant across head_dim but VARYING
# per key -- so it does NOT fold globally (unlike per-tensor/per-head); the read
# side applies it per key (K deq on the QK score column, V deq on the softmax
# probability column). This is MXINT8 with `block == head_dim` (scale-ring
# `sb == 1`): the write reuses the paged `kv_scales` ring the MXINT8 op already
# carries, so no new graph operand and no Python scale-shape change. Keep in
# sync with `mha_ragged_paged.mojo`'s `_INT8_KV_PERTOKEN`.
comptime _INT8_KV_PERTOKEN: Bool = False


@inline(.always)
def _rope_rotate_half_vec[
    dtype: DType,
    freq_dtype: DType,
    //,
    W: Int,
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_off: Int,
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    freq_row: Int,
    half: Int,
):
    """RoPE (HF `rotate_half`) for one head, vectorized over the half-dim.

    Pairs the real half `src[0:half]` with the imaginary half
    `src[half:2*half]`. `freqs` stores cos/sin interleaved per pair, so a
    contiguous `2*W` load deinterleaved into even/odd lanes yields the cos and
    sin vectors. RoPE math runs in fp32 (matching the scalar reference).
    """
    var p0 = 0
    while p0 + W <= half:
        var fpair = freqs.unsafe_load[width=2 * W](freq_row + 2 * p0)
        var cs = fpair.deinterleave()
        # deinterleave reports size (2*W)/2; rebind to the equal width W.
        var cosv = rebind[SIMD[freq_dtype, W]](cs[0]).cast[.float32]()
        var sinv = rebind[SIMD[freq_dtype, W]](cs[1]).cast[.float32]()
        var a = src.unsafe_load[width=W](src_off + p0).cast[.float32]()
        var b = src.unsafe_load[width=W](src_off + p0 + half).cast[.float32]()
        dst.unsafe_store[width=W](
            dst_off + p0, (a * cosv - b * sinv).cast[dtype]()
        )
        dst.unsafe_store[width=W](
            dst_off + p0 + half, (a * sinv + b * cosv).cast[dtype]()
        )
        p0 += W

    # Scalar tail for any remainder (e.g. half not a multiple of W).
    while p0 < half:
        var cos = Float32(freqs.unsafe_offset(freq_row + 2 * p0)[])
        var sin = Float32(freqs.unsafe_offset(freq_row + 2 * p0 + 1)[])
        var x_re = Float32(src.unsafe_offset(src_off + p0)[])
        var x_im = Float32(src.unsafe_offset(src_off + p0 + half)[])
        dst.unsafe_offset(dst_off + p0)[] = Scalar[dtype](
            x_re * cos - x_im * sin
        )
        dst.unsafe_offset(dst_off + p0 + half)[] = Scalar[dtype](
            x_re * sin + x_im * cos
        )
        p0 += 1


@inline(.always)
def _rope_one_head[
    dtype: DType,
    freq_dtype: DType,
    //,
    interleaved: Bool,
    W: Int,
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_off: Int,
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    freq_row: Int,
    rope_dim: Int,
    hs: Int,
):
    """RoPE one `hs`-wide head; dispatches on the comptime pairing.

    Rotates channels `[0, rope_dim)` and copies `[rope_dim, hs)` through
    unchanged (partial rope; `rope_dim == hs` is full-width). `freqs` rows
    hold `rope_dim / 2` interleaved cos/sin pairs. `interleaved=True` pairs
    neighbours `(2p, 2p+1)`; `interleaved=False` is HF `rotate_half` within
    `[0, rope_dim)`. Both paths vectorize full HVX chunks and use scalar
    operations for any remainder.
    """
    var half = rope_dim // 2
    comptime if interleaved:
        comptime pair_width = W // 2
        var p0 = 0
        # One W-lane load holds pair_width adjacent complex values. Splitting
        # even and odd lanes produces the real and imaginary SIMD vectors.
        while p0 + pair_width <= half:
            var x_pair = src.unsafe_load[width=W](src_off + 2 * p0)
            var x_re, x_im = x_pair.deinterleave()
            var freq_pair = freqs.unsafe_load[width=W](freq_row + 2 * p0)
            var cos, sin = freq_pair.deinterleave()

            var out_re = (
                x_re.cast[.float32]() * cos.cast[.float32]()
                - x_im.cast[.float32]() * sin.cast[.float32]()
            )
            var out_im = (
                x_re.cast[.float32]() * sin.cast[.float32]()
                + x_im.cast[.float32]() * cos.cast[.float32]()
            )
            var output = rebind[SIMD[dtype, W]](
                out_re.cast[dtype]().interleave(out_im.cast[dtype]())
            )
            dst.unsafe_store[width=W](
                dst_off + 2 * p0,
                output,
            )
            p0 += pair_width

        # Preserve the scalar path when a head cannot fill another HVX vector.
        for p in range(p0, half):
            var cos = Float32(freqs.unsafe_offset(freq_row + 2 * p)[])
            var sin = Float32(freqs.unsafe_offset(freq_row + 2 * p + 1)[])
            var x_re = Float32(src.unsafe_offset(src_off + 2 * p)[])
            var x_im = Float32(src.unsafe_offset(src_off + 2 * p + 1)[])
            dst.unsafe_offset(dst_off + 2 * p)[] = Scalar[dtype](
                x_re * cos - x_im * sin
            )
            dst.unsafe_offset(dst_off + 2 * p + 1)[] = Scalar[dtype](
                x_re * sin + x_im * cos
            )
    else:
        _rope_rotate_half_vec[W=W](
            src, src_off, dst, dst_off, freqs, freq_row, half
        )
    _copy_vec[W=W](
        src, src_off + rope_dim, dst, dst_off + rope_dim, hs - rope_dim
    )


# Not inlined, and HVX only: inlined, the compiler may hoist its vector
# constants above a caller's thread-role test (`glm53/mla._normalize_rows`).
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def rope_rows[
    interleaved: Bool
](
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    heads: Int,
    rope_dim: Int,
    src_stride: Int,
    dst_stride: Int,
    src_col: Int,
    dst_col: Int,
):
    """RoPE on rows `first..last` of a VTCM tile: row `r`'s `rope_dim`
    channels at `src_col` go rotated to `dst_col` of `dst` row `r`, by the
    `freqs` row `r // heads` (`rope_dim / 2` cos/sin pairs, one row per
    token, `heads` rows per token). `_rope_one_head`'s arithmetic."""
    for r in range(first, last):
        _rope_one_head[interleaved=interleaved, W=VW](
            src,
            r * src_stride + src_col,
            dst,
            r * dst_stride + dst_col,
            freqs,
            (r // heads) * rope_dim,
            rope_dim,
            rope_dim,
        )


@inline(.always)
def _copy_vec[
    dtype: DType, //, W: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_off: Int,
    n: Int,
):
    """Width-`W` contiguous copy of `n` elements with a scalar tail."""
    var d = 0
    while d + W <= n:
        dst.unsafe_store[width=W](
            dst_off + d, src.unsafe_load[width=W](src_off + d)
        )
        d += W
    while d < n:
        dst.unsafe_offset(dst_off + d)[] = src.unsafe_offset(src_off + d)[]
        d += 1


# ===-----------------------------------------------------------------------===#
# int8-KV quantized store (Stage A: per-tensor folded scale).
# ===-----------------------------------------------------------------------===#
#
# When the paged KV cache is stored as int8, each K/V head is quantized on store
# with a fixed symmetric scale: `q = round(x * inv_scale)` clamped to
# [-127, 127].  The read side (FA decode / prefill kernels) widens int8 -> fp16
# with the reciprocal dequant `1/inv_scale`, folded into the softmax scale (K)
# and output scale (V), so the widen stays a pure convert.  `inv_scale` is a
# fixed per-tensor constant (Stage A mechanics); a per-block-32 (MXINT8) scale
# for correctness needs a per-row/block scale slot the shared KV-cache contract
# does not yet have.  127 (not 128) keeps the magnitude symmetric.


@inline(.always)
def _round_rne[W: Int](x: SIMD[.float32, W]) -> SIMD[.float32, W]:
    """Rounds to nearest even without `std.math.round`.

    `round` has no HVX lowering on this target: `LowerPOPToLLVM` lowers only
    `pop.max`/`pop.min`, so a vector `round` scalarizes/faults on the NSP and
    hangs the device (`waitBufObj` timeout). This is the add/subtract-big-
    constant bias trick already run on-device by `softmax/exp.mojo`. The bias
    `1.5 * 2^23` (`3 << (mantissa_width - 1)`, exactly representable, ULP 1)
    snaps `|x| < 2^22` to the nearest integer in fp32; callers here bound `x`
    to `[-127, 127]`.
    """
    comptime ROUND_BIAS = 3 << (FPUtils[.float32].mantissa_width() - 1)
    comptime NEG_ROUND_BIAS = -ROUND_BIAS
    return (x + SIMD[.float32, W](ROUND_BIAS)) + SIMD[.float32, W](
        NEG_ROUND_BIAS
    )


@inline(.always)
def _quant_store_i8[
    dtype: DType, //, W: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Int8, MutUnsafeAnyOrigin],
    dst_off: Int,
    n: Int,
    inv_scale: Float32,
):
    """Quantizes `n` fp16 elems `src[src_off:]` -> int8 `dst[dst_off:]`.

    Symmetric fixed-scale: `round(x * inv_scale)` clamped to [-127, 127].
    Vectorized width `W` with a scalar tail (head_dim not a multiple of `W`).
    """
    var invv = SIMD[.float32, W](inv_scale)
    var lo = SIMD[.float32, W](-127.0)
    var hi = SIMD[.float32, W](127.0)
    var d = 0
    while d + W <= n:
        var x = src.unsafe_load[width=W](src_off + d).cast[.float32]() * invv
        var q = _round_rne(x).clamp(lo, hi)
        dst.unsafe_store[width=W](dst_off + d, q.cast[.int8]())
        d += W
    while d < n:
        var x = Float32(Float32(src.unsafe_offset(src_off + d)[]) * inv_scale)
        var q = _round_rne[1](x).clamp(Float32(-127.0), Float32(127.0))
        dst.unsafe_offset(dst_off + d)[] = Int8(q[0])
        d += 1


@inline(.always)
def _quant_store_i8_mxblock[
    dtype: DType, //, BS: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Int8, MutUnsafeAnyOrigin],
    dst_off: Int,
    scale_dst: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_off: Int,
    n: Int,
):
    """MXINT8 per-block-`BS` quant: `n` fp16 elems -> int8 + per-block fp16 scale.

    For each contiguous `BS`-element block along the head dim: `scale =
    absmax / 127` (stored fp16), then quantize with the reciprocal of the
    fp16-rounded scale so store/load use a reciprocal-consistent value
    (`q = round(x / scale_f16)` clamped [-127, 127]). The read side
    (`_int8_to_f16_mxblock`) dequantizes `float(code) * scale_f16`, exactly the
    stored scale. `absmax == 0` stores scale 0 and codes 0 (dequant 0).
    `_round_rne` (no `round` libcall — see `_quant_store_i8`). `n` and `BS` must
    make `n` a multiple of `BS`; `BS` is the vector load width for the block
    absmax reduction.
    """
    var b = 0
    var blk = 0
    while b + BS <= n:
        var x = src.unsafe_load[width=BS](src_off + b).cast[.float32]()
        var absmax = abs(x).reduce_max()
        var scale_f16 = Float16(absmax * Float32(1.0 / 127.0))
        var scale_f32 = Float32(scale_f16)
        var inv = (Float32(1.0) / scale_f32) if scale_f32 > Float32(
            0
        ) else Float32(0)
        var q = _round_rne(x * SIMD[.float32, BS](inv)).clamp(
            SIMD[.float32, BS](-127.0), SIMD[.float32, BS](127.0)
        )
        dst.unsafe_store[width=BS](dst_off + b, q.cast[.int8]())
        scale_dst.unsafe_offset(scale_off + blk)[] = scale_f16
        b += BS
        blk += 1


@inline(.always)
def _absmax_head[
    dtype: DType
](src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin], n: Int) -> Float32:
    """Max `|x|` over `n` elements of `src` (fp32), width-`VW` + a scalar tail.

    Used by the PER-HEAD int8 producer to size the FROZEN per-head dequant
    (`deq = absmax / 127`), matching `_quant_store_i8_mxblock`'s block absmax
    (`abs(x).reduce_max()`) but reduced across the whole head."""
    comptime W = VW
    var m = Float32(0)
    var p = 0
    while p + W <= n:
        var blk = abs(src.unsafe_load[width=W](p).cast[.float32]()).reduce_max()
        m = max(m, blk)
        p += W
    while p < n:
        m = max(m, abs(Float32(src.unsafe_offset(p)[])))
        p += 1
    return m


@inline(.always)
def _quant_store_i8_perchan[
    dtype: DType, //, W: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Int8, MutUnsafeAnyOrigin],
    dst_off: Int,
    deq: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
):
    """PER-CHANNEL quant: `n` fp16 elems -> int8 by a FROZEN per-channel deq.

    `deq[0:n]` holds one fp16 dequant scale per head_dim channel (the frozen
    per-(kv-head, channel) table the producer wrote). Quantizes each channel
    `d` by the reciprocal of its own scale: `q = round(x / deq[d])` clamped
    [-127, 127], so the read side's `float(code) * deq[d]` is
    reciprocal-consistent (exactly like `_quant_store_i8_mxblock`, but the scale
    varies per channel not per block). `deq[d] <= 0` stores code 0 (dequant 0).
    `_round_rne` (no `round` libcall -- see `_quant_store_i8`). Width `W` load
    with a scalar tail; `n` need not be a multiple of `W`.
    """
    var lo = SIMD[.float32, W](-127.0)
    var hi = SIMD[.float32, W](127.0)
    var d = 0
    while d + W <= n:
        var x = src.unsafe_load[width=W](src_off + d).cast[.float32]()
        var dqv = deq.unsafe_load[width=W](d).cast[.float32]()
        # deq[d] == 0 only if the channel was all-zero over the prompt (so x[d]
        # is 0 too); clamp the divisor to a tiny epsilon so the reciprocal stays
        # finite and 0 * inv == 0 (matches the scalar path's "inv = 0 if
        # scale == 0" for every real value, since deq[d] > 0 => exact 1/deq[d]).
        var inv = SIMD[.float32, W](1.0) / max(dqv, SIMD[.float32, W](1e-30))
        var q = _round_rne(x * inv).clamp(lo, hi)
        dst.unsafe_store[width=W](dst_off + d, q.cast[.int8]())
        d += W
    while d < n:
        var dq = Float32(deq.unsafe_offset(d)[])
        var inv = (Float32(1.0) / dq) if dq > Float32(0) else Float32(0)
        var q = _round_rne[1](
            Float32(Float32(src.unsafe_offset(src_off + d)[]) * inv)
        ).clamp(Float32(-127.0), Float32(127.0))
        dst.unsafe_offset(dst_off + d)[] = Int8(q[0])
        d += 1


@inline(.always)
def _quant_store_i8_pertoken[
    dtype: DType, //, W: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    dst: Pointer[Int8, MutUnsafeAnyOrigin],
    dst_off: Int,
    scale_dst: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_off: Int,
    n: Int,
):
    """PER-TOKEN int8 quant: `n` fp16 elems -> int8 + ONE fp16 scale per head.

    A single per-(token, head) absmax scale (block == the whole head, so scale
    ring `sb == 1`): `scale = absmax / 127` (fp16, stored to
    `scale_dst[scale_off]`), then quantize every channel by its reciprocal
    (`q = round(x / scale_f16)` clamped [-127, 127]) so the read side's
    `float(code) * scale_f16` is reciprocal-consistent -- identical math to
    `_quant_store_i8_mxblock` with `BS == n`, but the absmax reduction and the
    quant store run at width `W` (`_absmax_head`'s width-`VW` loop + a scalar
    tail, reused via `_quant_store_i8`), so head_dim (256/512) need not be a SIMD
    load width. `absmax == 0` stores scale 0 and codes 0 (dequant 0).
    """
    var absmax = Float32(0)
    var a = 0
    while a + W <= n:
        var blk = abs(
            src.unsafe_load[width=W](src_off + a).cast[.float32]()
        ).reduce_max()
        absmax = max(absmax, blk)
        a += W
    while a < n:
        absmax = max(absmax, abs(Float32(src.unsafe_offset(src_off + a)[])))
        a += 1
    var scale_f16 = Float16(absmax * Float32(1.0 / 127.0))
    scale_dst.unsafe_offset(scale_off)[] = scale_f16
    var scale_f32 = Float32(scale_f16)
    var inv = (Float32(1.0) / scale_f32) if scale_f32 > Float32(0) else Float32(
        0
    )
    _quant_store_i8[W=W](src, src_off, dst, dst_off, n, inv)


# ===-----------------------------------------------------------------------===#
# Public entry point — single fused launch.
# ===-----------------------------------------------------------------------===#


def rope_split_store_paged_ragged_npu[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
    deferred_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    ctx: DeviceContext,
) raises:
    """RoPE Q -> `q_out`; RoPE+store K and store V -> paged `kv_blocks`.

    Flat-pointer NPU equivalent of `kv_cache.rope_split_store.ragged.paged`:
    one launch of `rope_split_store_paged_ragged_device` on every core's HVX
    threads. See the module docstring for the cache layout and why nothing is
    passed as a `PagedKVCache` struct.

    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps none
    of, so the pool is not bounded by what one launch can map; each storing
    thread then maps the block it writes (fp16 caches only).
    """
    comptime kernel = rope_split_store_paged_ragged_device[
        dtype=dtype,
        freq_dtype=freq_dtype,
        num_cores=DRAGONFLY_NUM_CORES,
        interleaved=interleaved,
        deferred_kv=deferred_kv,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES, core_thread_mask=UInt32(hvx_mask())
        ),
        compiled,
        qkv,
        freqs,
        q_out,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        total_seq_len,
        batch_size,
        q_dim,
        combined_dim,
        head_size,
        num_kv_heads,
        num_layers,
        page_size,
        lut_stride,
        layer_idx,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def rope_split_store_paged_ragged_device[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    num_cores: Int,
    interleaved: Bool,
    deferred_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
):
    """`rope_split_store_paged_ragged_rows_device` with every sequence on the
    first table row (no `rope_base`); the kernel the generic op launches."""
    rope_split_store_paged_ragged_rows_device[
        num_cores=num_cores, interleaved=interleaved, deferred_kv=deferred_kv
    ](
        qkv,
        freqs,
        q_out,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        total_seq_len,
        batch_size,
        q_dim,
        combined_dim,
        head_size,
        num_kv_heads,
        num_layers,
        page_size,
        lut_stride,
        layer_idx,
        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
    )


struct _NoBlockMapping(Movable):
    """Pointer mode's stand-in for `KVBlockMapping`: the launch maps the whole
    pool, so a storing thread holds no mapping and drops nothing."""

    def __init__(out self):
        pass


comptime _BlockMappingFor[dtype: DType, deferred_kv: Bool] = (
    KVBlockMapping[dtype] if deferred_kv else _NoBlockMapping
)
"""A storing thread's mapping state: `KVBlockMapping` in deferred mode,
an empty `_NoBlockMapping` in pointer mode."""


@__llvm_metadata(`llvm.hexagon_hvx`)
def rope_split_store_paged_ragged_rows_device[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    num_cores: Int,
    interleaved: Bool,
    mx_block: Int = 0,
    deferred_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """Applies RoPE to Q into `q_out`, and to K, and stores K and V into the
    paged `kv_blocks`, as a launch on `num_cores` cores.

    The (token, Q head) work-items go to the HVX threads in contiguous
    ranges, core by core, as an `elementwise` launch deals them. The launch
    must include every HVX thread of each core it uses; the DMA thread
    returns at once.

    Parameters:
        dtype: The element type of `qkv`, `q_out` and `kv_blocks`.
        freq_dtype: The element type of `freqs`.
        num_cores: The number of cores the launch asks for. The work goes to
            this many cores, or to every core the device has if that is
            fewer.
        interleaved: Whether RoPE pairs neighbouring channels.
        mx_block: Zero stores fp16; else the MXINT8 block of an int8 cache,
            whose rows (`kv_blocks` addressed as int8) are `head_size` codes
            then `head_size / mx_block` fp16 scales, `mxint8_row_stride` apart.
            `head_size` must be at most `_MAX_HEAD_DIM`; a larger one aborts.
        deferred_kv: Whether `kv_blocks` is a `DeferredBuffer` the launch
            maps none of, so the pool is not bounded by what one launch can
            map; each storing thread then maps the block it writes. fp16
            stores only (`mx_block == 0`).

    Args:
        qkv: The `[total_seq_len, combined_dim]` Q | K | V rows.
        freqs: The cos/sin table, `head_size` values per position.
        q_out: The `[total_seq_len, q_dim]` roped Q.
        row_offsets: The `batch_size + 1` token offsets of the sequences.
        cache_lengths: The cached tokens of each sequence before this step.
        kv_blocks: The rank-6 paged KV pool, a pointer the launch maps or a
            `DeferredBuffer` it maps none of (`deferred_kv`).
        lookup_table: The physical block of each sequence's logical blocks.
        total_seq_len: The number of tokens in this step.
        batch_size: The number of sequences.
        q_dim: The Q width of a token.
        combined_dim: The `qkv` row width.
        head_size: The width of a head.
        num_kv_heads: The number of KV heads.
        num_layers: The number of layers in the pool.
        page_size: The tokens per block.
        lut_stride: The `lookup_table` row width.
        layer_idx: The layer this step stores.
        rope_base: Each sequence's first `freqs` row, or a dangling pointer
            for row 0.
    """
    comptime if deferred_kv:
        comptime assert (
            mx_block == 0
        ), "the deferred-KV rope store is fp16 only (no MXINT8 rows)"
    comptime num_threads = num_hvx_threads()
    var thread = npu_thread_idx()
    var cores = min(num_cores, npu_num_cores())
    var core = npu_core_idx()
    if thread >= num_threads or core >= cores:
        return

    # This thread's deferred-mapping state: one block mapped at a time,
    # replaced when an item writes a different block. Pointer mode holds an
    # empty `_NoBlockMapping`, so the shared pointer path carries nothing.
    var mapping: _BlockMappingFor[dtype, deferred_kv]
    comptime if deferred_kv:
        mapping = KVBlockMapping[dtype]()
    else:
        mapping = _NoBlockMapping()

    var num_q_heads = q_dim // head_size
    var kv_row = num_kv_heads * head_size
    var k_col0 = q_dim
    var v_col0 = q_dim + kv_row
    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var k_kv_off = layer_idx * page_size * kv_row
    var v_kv_off = num_layers * page_size * kv_row + k_kv_off

    # `npu_work_range`'s split.
    var num_items = total_seq_len * num_q_heads
    var chunk = ceildiv(num_items, cores * num_threads)
    var start = (core * num_threads + thread) * chunk
    var end = min(start + chunk, num_items)
    if start >= end:
        return

    # The roped K row of a fused store; fp16 stores need no scratch.
    comptime if mx_block > 0:
        if head_size > _MAX_HEAD_DIM:
            abort("fused rope store: head_size above _MAX_HEAD_DIM")
    var nrm = Array[Scalar[dtype], _MAX_HEAD_DIM if mx_block > 0 else 1](
        uninitialized=True
    )
    var sp = nrm.unsafe_ptr().as_unsafe_any_origin()

    var token, head = divmod(start, num_q_heads)
    for _ in range(start, end):
        var bi = _batch_of(row_offsets, batch_size, token)
        var pos = (
            Int(cache_lengths.unsafe_offset(bi)[])
            + token
            - Int(row_offsets.unsafe_offset(bi)[])
        )
        var freq_row = pos * head_size
        if has_rope_base(rope_base):
            freq_row += Int(rope_base.unsafe_offset(bi)[]) * head_size

        _rope_one_head[interleaved=interleaved, W=VW](
            qkv,
            token * combined_dim + head * head_size,
            q_out,
            token * q_dim + head * head_size,
            freqs,
            freq_row,
            head_size,
            head_size,
        )

        if head < num_kv_heads:
            var lut_block, tok_in_block = divmod(pos, page_size)
            var block_idx = Int(
                lookup_table.unsafe_offset(bi * lut_stride + lut_block)[]
            )
            var cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            var row_off: Int
            comptime if deferred_kv:
                # The store address is the mapped block's address plus the
                # in-block offset (token row + head); the layer offset rides
                # in `k_kv_off` / `v_kv_off` as before.
                cache = mapping.block(kv_blocks, block_idx, blk_stride0)
                row_off = tok_in_block * kv_row + head * head_size
            else:
                cache = kv_blocks
                row_off = (
                    block_idx * blk_stride0
                    + tok_in_block * kv_row
                    + head * head_size
                )
            comptime if mx_block > 0:
                # The int8 view of the pool: `cache`, which the pointer path
                # holds and the deferred path never reaches (fp16 only).
                var blocks_i8 = cache.unsafe_bitcast[Int8]()
                var rb = mxint8_row_stride(head_size, mx_block)
                var kv_rowb = num_kv_heads * rb
                var k_at = (
                    block_idx * (2 * num_layers * page_size * kv_rowb)
                    + (layer_idx * page_size + tok_in_block) * kv_rowb
                    + head * rb
                )
                var v_at = k_at + num_layers * page_size * kv_rowb
                _rope_one_head[interleaved=interleaved, W=VW](
                    qkv,
                    token * combined_dim + k_col0 + head * head_size,
                    sp,
                    0,
                    freqs,
                    freq_row,
                    head_size,
                    head_size,
                )
                _quant_store_i8_mxblock[BS=mx_block](
                    sp,
                    0,
                    blocks_i8,
                    k_at,
                    blocks_i8.unsafe_offset(k_at + head_size).unsafe_bitcast[
                        Float16
                    ](),
                    0,
                    head_size,
                )
                _quant_store_i8_mxblock[BS=mx_block](
                    qkv,
                    token * combined_dim + v_col0 + head * head_size,
                    blocks_i8,
                    v_at,
                    blocks_i8.unsafe_offset(v_at + head_size).unsafe_bitcast[
                        Float16
                    ](),
                    0,
                    head_size,
                )
            else:
                _rope_one_head[interleaved=interleaved, W=VW](
                    qkv,
                    token * combined_dim + k_col0 + head * head_size,
                    cache,
                    k_kv_off + row_off,
                    freqs,
                    freq_row,
                    head_size,
                    head_size,
                )
                _copy_vec[W=VW](
                    qkv,
                    token * combined_dim + v_col0 + head * head_size,
                    cache,
                    v_kv_off + row_off,
                    head_size,
                )

        head += 1
        if head == num_q_heads:
            head = 0
            token += 1


# ===-----------------------------------------------------------------------===#
# Graph-compiler registration.
# ===-----------------------------------------------------------------------===#
#
# Co-located with the kernel (like `sdpa.mojo`). This module MUST be re-exported
# from the qaic package `__init__.mojo` (`from .rope_split_store import *`):
# `mojo precompile` of the custom-extension package only emits
# `@extensibility.register` structs reachable from `__init__`, and only an emitted
# user kernel decl overrides the monorepo builtin (see MojoRegistry
# `getResolvedKernel`). Without the re-export the builtin GPU kernel is selected
# and fails to lower for the NPU target.


@extensibility.register("kv_cache.rope_split_store.ragged.paged", DRAGONFLY)
struct RopeSplitStoreRaggedPaged:
    @staticmethod
    def execute[
        interleaved: Bool,
        deferred_kv: Bool = False,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        """Flat-pointer NPU dispatch for `kv_cache.rope_split_store.ragged.paged`.

        Operand order mirrors the GPU reference (output first, then the op's
        `values`): see `builtin_kernels/kernels.mojo`. MGP matches this overlay
        against that registration by arity, and an operand added there is
        silent here until the graph fails to compile, so re-check it after any
        merge that touches the canonical op. The paged cache arrives
        as the rank-6 pool `kv_blocks`
        `[num_blocks, 2, num_layers, page_size, num_kv_heads, head_size]`; the
        int dims are recovered from tensor shapes and flat pointers are handed
        to `rope_split_store_paged_ragged_npu` (Dragonfly cannot pass the
        `PagedKVCacheCollection` struct through the NPU closure serializer).

        `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps
        none of, so the pool is not bounded by what one launch can map; each
        storing thread maps the block it writes (fp16 caches only, which the
        asserts below already require).
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime qkv_dtype = type_of(qkv).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "rope_split_store.ragged.paged: unsupported target ",
                ctx.target.device_kind_label(),
            )
        # The op carries independent out/qkv/cache dtypes for the GPU FP8 KV
        # cache path. This NPU kernel only handles fp16 storage (its RoPE math
        # runs in fp32 internally), so require all three data dtypes to be fp16
        # and run the flat kernel on a single dtype.
        comptime assert (
            qkv_dtype == .float16
            and out_dtype == .float16
            and cache_dtype == .float16
        ), "rope_split_store.ragged.paged on QAIC: fp16 only"
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "kv_cache.rope_split_store.ragged.paged",
        )

        # Dims from the rank-6 paged pool and the rank-2 boundary tensors.
        var num_layers = Int(kv_blocks.shape()[2].value())
        var page_size = Int(kv_blocks.shape()[3].value())
        var num_kv_heads = Int(kv_blocks.shape()[4].value())
        var head_size = Int(kv_blocks.shape()[5].value())

        var total_seq_len = Int(qkv.shape()[0].value())
        var combined_dim = Int(qkv.shape()[1].value())
        var q_dim = Int(output.shape()[1].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        var lut_stride = Int(kv_lookup_table.shape()[1].value())

        # `max_prompt_length` / `max_cache_length` are part of the op's operands
        # but the flat kernel derives positions from `cache_lengths` + row
        # offsets, so they are unused here.

        # out/qkv/cache dtypes are all fp16 here (asserted above), so the flat
        # kernel runs on the qkv dtype; bitcast the output and cache pointers to
        # match it.
        var out_ptr = (
            output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[cache_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch. The op's
        # `cache_dtype` and `qkv_dtype` params are distinct comptime values
        # that the assert above proves equal, so rebind names the buffer in
        # the kernel's dtype.
        var blocks_arg: KVCacheArg[qkv_dtype, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = rebind[DeferredBuffer[qkv_dtype]](
                deferred_kv_blocks(kv_blocks.to_tile_tensor[cache_dtype]())
            )
        else:
            blocks_arg = blocks_ptr
        rope_split_store_paged_ragged_npu[
            interleaved=interleaved, deferred_kv=deferred_kv
        ](
            qkv.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor[freq_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            out_ptr.as_unsafe_any_origin(),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            Int(layer_idx),
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Fused per-head RMS-norm + RoPE + split-store (qkv-norm folded into rope).
# ===-----------------------------------------------------------------------===#
#
# Gemma4 RMS-norms each head of Q/K/V (q/k learned gamma, v bare) before RoPE.
# Done as 3 separate `mo.composite.reduce.rms_norm` ops + a re-concat, that is ~4 extra
# launches/layer. The RoPE kernel above already loads every head to rope/store
# it, so the norm rides along for free in the same launch: this op normalizes
# each head into a small scratch, then RoPEs/stores from the scratch.

comptime _MAX_HEAD_DIM: Int = 512  # gemma-4 global_head_dim (sliding is 256)


@inline(.always)
def _rms_inv[
    dtype: DType
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    hs: Int,
    eps: Float32,
) -> Float32:
    """`inv_rms = 1/sqrt(mean(x^2) + eps)` for one `hs`-element head (fp32).

    The reduction half of `_rms_norm_head`, split out so callers that normalize
    the *same* head twice with different gammas (the `k_eq_v` K/V pair) can
    compute it once. `inv_rms` is gamma-independent, so sharing it is
    bit-identical to recomputing it."""
    comptime W = VW
    var acc = SIMD[.float32, W](0)
    var p = 0
    while p + W <= hs:
        var x = src.unsafe_load[width=W](src_off + p).cast[.float32]()
        acc += x * x
        p += W
    var ss = reduce_add(acc)[0]
    # Scalar tail (head_dim not a multiple of W).
    while p < hs:
        var x = Float32(src.unsafe_offset(src_off + p)[])
        ss += x * x
        p += 1
    return Float32(1) / sqrt(ss / Float32(hs) + eps)


@inline(.always)
def _apply_rms[
    dtype: DType
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    inv: Float32,
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    has_gamma: Bool,
    hs: Int,
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """Writes `(x * inv * gamma)` for one head into `scratch[:hs]` (fp32 math).

    The scale half of `_rms_norm_head`. `has_gamma=False` is the bare `v_norm`
    (gamma == 1)."""
    comptime W = VW
    var inv_v = SIMD[.float32, W](inv)
    var p = 0
    while p + W <= hs:
        var x = src.unsafe_load[width=W](src_off + p).cast[.float32]() * inv_v
        if has_gamma:
            x *= gamma.unsafe_load[width=W](p).cast[.float32]()
        scratch.unsafe_store[width=W](p, x.cast[dtype]())
        p += W
    # Scalar tail.
    while p < hs:
        var x = Float32(src.unsafe_offset(src_off + p)[]) * inv
        if has_gamma:
            x *= Float32(gamma.unsafe_offset(p)[])
        scratch.unsafe_offset(p)[] = Scalar[dtype](x)
        p += 1


@inline(.always)
def _rms_norm_head[
    dtype: DType
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    has_gamma: Bool,
    hs: Int,
    eps: Float32,
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """RMS-norm one `hs`-element head from `src[src_off:]` into `scratch[:hs]`.

    Matches `mo.composite.reduce.rms_norm`: fp32 sum-of-squares,
    `inv_rms = 1/sqrt(mean(x^2) + eps)`, `out = (x * inv_rms * gamma)` cast to
    `dtype` (weight_offset 0, multiply_before_cast). `has_gamma=False` is the
    bare `v_norm` (gamma == 1)."""
    _apply_rms(
        src,
        src_off,
        _rms_inv(src, src_off, hs, eps),
        gamma,
        has_gamma,
        hs,
        scratch,
    )


@inline(.always)
def _rope_norm_split_store_item[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    int8_inv_scale: Float32 = 16.0,
    mx_block: Int = 0,
    cache_is_perhead_int8: Bool = False,
    cache_is_perchan_int8: Bool = False,
    cache_is_pertoken_int8: Bool = False,
    deferred_kv: Bool = False,
    # DMA-KV mode (see `KVCacheArg`): each K/V row is stored by DMA.
    # Exclusive with `deferred_kv`.
    dma_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    scales_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    perhead_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    # The caller's per-thread deferred-mapping state; a dangling pointer when
    # `deferred_kv` is False.
    mapping: Pointer[KVBlockMapping[dtype], MutUnsafeAnyOrigin],
    token: Int,
    head: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    kv_row: Int,
    k_col0: Int,
    v_col0: Int,
    page_size: Int,
    lut_stride: Int,
    blk_stride0: Int,
    k_kv_off: Int,
    v_kv_off: Int,
    sb: Int,
    scale_kvrow: Int,
    scale_blk0: Int,
    scale_k_off0: Int,
    scale_v_off0: Int,
    layer_idx: Int,
    eps: Float32,
    # DMA-KV only: this thread's `_MAX_HEAD_DIM`-element VTCM row, which the
    # item uses as its scratch so that each K/V row it DMAs out is in VTCM.
    dma_stage: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """One (token, head) work-item of `rope_norm_split_store_paged_ragged_npu`.

    The shared per-item body of the elementwise launch and of the deferred-KV
    device function: norm Q and RoPE it into `q_out`, and for the first
    `num_kv_heads` heads also norm K (RoPE + store) and V (store) into the
    paged cache. In deferred mode the cache arrives as a `DeferredBuffer` and
    the item maps the block it writes through `mapping`, one block at a time.
    In DMA-KV mode the cache is a `DMAPointer`: each K/V row is finished in
    the item's scratch and stored by DMA to its 64-bit address.
    """
    comptime assert not (
        deferred_kv and dma_kv
    ), "rope split store: deferred_kv and dma_kv are exclusive"
    comptime if deferred_kv or dma_kv:
        comptime assert (
            dtype == .float16
            and not cache_is_int8
            and not cache_is_perhead_int8
            and not cache_is_perchan_int8
            and not cache_is_pertoken_int8
            and mx_block == 0
        ), "rope split store deferred/DMA KV: fp16 cache only"
    var hs = head_size

    var bi = _batch_of(row_offsets, batch_size, token)
    var ti = token - Int(row_offsets.unsafe_offset(bi)[])
    var pos = Int(cache_lengths.unsafe_offset(bi)[]) + ti
    var freq_row = pos * hs

    # Per-work-item scratch for one normalized head.
    var nrm = Array[Scalar[dtype], _MAX_HEAD_DIM](uninitialized=True)
    var sp = nrm.unsafe_ptr().as_unsafe_any_origin()
    comptime if dma_kv:
        # The K/V rows leave by DMA, so they are built in VTCM.
        sp = dma_stage

    # Q region: norm (q_gamma) -> RoPE -> q_out (every work-item).
    var q_src = token * combined_dim + head * hs
    var q_dst = token * q_dim + head * hs
    _rms_norm_head(qkv, q_src, q_gamma, True, hs, eps, sp)
    _rope_one_head[interleaved=interleaved, W=VW](
        sp, 0, q_out, q_dst, freqs, freq_row, hs, hs
    )

    # KV region: the first num_kv_heads work-items also norm+store K and V.
    if head < num_kv_heads:
        var kv_head = head
        var lut_block, tok_in_block = divmod(pos, page_size)
        var block_idx = Int(
            lookup_table.unsafe_offset(bi * lut_stride + lut_block)[]
        )
        var cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
        var row_off: Int
        # DMA-KV only: the pool and the block's 64-bit element offset.
        var dma_pool = DMAPointer[Scalar[dtype]](jit_ptr=0)
        var block_elem_off = UInt64(0)
        comptime if dma_kv:
            # No NSP pointer reaches the pool: the rows are stored by DMA to
            # the block's offset plus the in-block offset.
            cache = Pointer[Scalar[dtype], MutUnsafeAnyOrigin].unsafe_dangling()
            row_off = tok_in_block * kv_row + kv_head * hs
            dma_pool = kv_blocks
            block_elem_off = UInt64(block_idx) * UInt64(blk_stride0)
        elif deferred_kv:
            # The store address is the mapped block's address plus the
            # in-block offset (layer offset + token row + head).
            cache = mapping[].block(kv_blocks, block_idx, blk_stride0)
            row_off = tok_in_block * kv_row + kv_head * hs
        else:
            cache = kv_blocks
            row_off = (
                block_idx * blk_stride0 + tok_in_block * kv_row + kv_head * hs
            )

        var k_src = token * combined_dim + k_col0 + kv_head * hs
        var k_dst = k_kv_off + row_off
        var v_dst = v_kv_off + row_off

        # MXINT8 scale offsets: the paged indexing of the int8 K/V through
        # the scale page table, with the head-dim block count `sb`
        # (= hs / mx_block) in place of `hs`. Unused when `mx_block == 0`
        # (per-tensor), and kept off the deferred instantiation (fp16 only)
        # entirely, so no block-offset product is computed there.
        var k_scale_off = 0
        var v_scale_off = 0
        comptime if not deferred_kv and not dma_kv:
            var scale_block_idx = block_idx
            comptime if mx_block > 0 or cache_is_pertoken_int8:
                scale_block_idx = Int(
                    scales_lookup_table.unsafe_offset(
                        bi * lut_stride + lut_block
                    )[]
                )
            var scale_row_off = (
                scale_block_idx * scale_blk0
                + tok_in_block * scale_kvrow
                + kv_head * sb
            )
            k_scale_off = scale_k_off0 + scale_row_off
            v_scale_off = scale_v_off0 + scale_row_off

        # PER-HEAD int8: this kv-head's FROZEN deqs -> reciprocals for the
        # scalar quant store.  Table layout [layer, {K=0, V=1}, kv_head].
        var inv_s_k = int8_inv_scale
        var inv_s_v = int8_inv_scale
        comptime if cache_is_perhead_int8:
            var kbase = (layer_idx * 2) * num_kv_heads + kv_head
            var deq_k = Float32(perhead_scale.unsafe_offset(kbase)[])
            var deq_v = Float32(
                perhead_scale.unsafe_offset(kbase + num_kv_heads)[]
            )
            inv_s_k = (Float32(1.0) / deq_k) if deq_k > Float32(0) else Float32(
                0
            )
            inv_s_v = (Float32(1.0) / deq_v) if deq_v > Float32(0) else Float32(
                0
            )

        # PER-CHANNEL int8: this kv-head's FROZEN per-channel deq D-vector
        # bases in the reused table [layer, {K=0, V=1}, kv_head, head_dim]
        # (a `hs`-length fp16 run per head). `_quant_store_i8_perchan` reads
        # the reciprocal per channel; unused when not per-channel.
        var pc_k_off = ((layer_idx * 2) * num_kv_heads + kv_head) * hs
        var pc_v_off = pc_k_off + num_kv_heads * hs

        # int8-KV: the paged cache is int8; index it with the (unchanged,
        # element-count) K/V offsets on an int8-reinterpreted base pointer
        # (int8 elem == 1 byte, so element offsets are byte offsets).  K is
        # RoPEd in place in the fp16 scratch, then quant-stored; V is
        # quant-stored straight from the normed fp16 scratch.
        var blocks_i8 = cache.unsafe_bitcast[Int8]()

        comptime if k_eq_v:
            # V reuses the K projection (`qkv` is `[q|k]`, no V region), so
            # K and V normalize the SAME head. `inv_rms` is gamma-independent
            # -> compute it once and emit V (bare) and K (k_gamma) from it.
            # Bit-identical to the independent-norm path, minus one
            # sum-of-squares reduction (and the upstream `concat` that would
            # have duplicated K into a V region).
            var inv = _rms_inv(qkv, k_src, hs, eps)
            # V: bare norm -> store to kv_idx = 1 (no RoPE).
            _apply_rms(qkv, k_src, inv, k_gamma, False, hs, sp)
            comptime if cache_is_int8 and mx_block > 0:
                _quant_store_i8_mxblock[BS=mx_block](
                    sp, 0, blocks_i8, v_dst, kv_scales, v_scale_off, hs
                )
            elif cache_is_perhead_int8:
                _quant_store_i8[W=VW](sp, 0, blocks_i8, v_dst, hs, inv_s_v)
            elif cache_is_perchan_int8:
                _quant_store_i8_perchan[W=VW](
                    sp,
                    0,
                    blocks_i8,
                    v_dst,
                    perhead_scale.unsafe_offset(pc_v_off),
                    hs,
                )
            elif cache_is_pertoken_int8:
                _quant_store_i8_pertoken[W=VW](
                    sp, 0, blocks_i8, v_dst, kv_scales, v_scale_off, hs
                )
            elif cache_is_int8:
                _quant_store_i8[W=VW](
                    sp, 0, blocks_i8, v_dst, hs, int8_inv_scale
                )
            elif dma_kv:
                dma_kv_store_row(
                    sp, dma_pool, block_elem_off + UInt64(v_dst), hs
                )
            else:
                _copy_vec[W=VW](sp, 0, cache, v_dst, hs)
            # K: k_gamma norm -> RoPE -> store to kv_idx = 0.
            _apply_rms(qkv, k_src, inv, k_gamma, True, hs, sp)
            comptime if cache_is_int8 and mx_block > 0:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_mxblock[BS=mx_block](
                    sp, 0, blocks_i8, k_dst, kv_scales, k_scale_off, hs
                )
            elif cache_is_perhead_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8[W=VW](sp, 0, blocks_i8, k_dst, hs, inv_s_k)
            elif cache_is_perchan_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_perchan[W=VW](
                    sp,
                    0,
                    blocks_i8,
                    k_dst,
                    perhead_scale.unsafe_offset(pc_k_off),
                    hs,
                )
            elif cache_is_pertoken_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_pertoken[W=VW](
                    sp, 0, blocks_i8, k_dst, kv_scales, k_scale_off, hs
                )
            elif cache_is_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8[W=VW](
                    sp, 0, blocks_i8, k_dst, hs, int8_inv_scale
                )
            elif dma_kv:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                dma_kv_store_row(
                    sp, dma_pool, block_elem_off + UInt64(k_dst), hs
                )
            else:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, cache, k_dst, freqs, freq_row, hs, hs
                )
        else:
            # K region: norm (k_gamma) -> RoPE -> store to kv_idx = 0.
            _rms_norm_head(qkv, k_src, k_gamma, True, hs, eps, sp)
            comptime if cache_is_int8 and mx_block > 0:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_mxblock[BS=mx_block](
                    sp, 0, blocks_i8, k_dst, kv_scales, k_scale_off, hs
                )
            elif cache_is_perhead_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8[W=VW](sp, 0, blocks_i8, k_dst, hs, inv_s_k)
            elif cache_is_perchan_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_perchan[W=VW](
                    sp,
                    0,
                    blocks_i8,
                    k_dst,
                    perhead_scale.unsafe_offset(pc_k_off),
                    hs,
                )
            elif cache_is_pertoken_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8_pertoken[W=VW](
                    sp, 0, blocks_i8, k_dst, kv_scales, k_scale_off, hs
                )
            elif cache_is_int8:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                _quant_store_i8[W=VW](
                    sp, 0, blocks_i8, k_dst, hs, int8_inv_scale
                )
            elif dma_kv:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, sp, 0, freqs, freq_row, hs, hs
                )
                dma_kv_store_row(
                    sp, dma_pool, block_elem_off + UInt64(k_dst), hs
                )
            else:
                _rope_one_head[interleaved=interleaved, W=VW](
                    sp, 0, cache, k_dst, freqs, freq_row, hs, hs
                )
            # V region: bare norm -> store to kv_idx = 1.
            var v_src = token * combined_dim + v_col0 + kv_head * hs
            _rms_norm_head(qkv, v_src, k_gamma, False, hs, eps, sp)
            comptime if cache_is_int8 and mx_block > 0:
                _quant_store_i8_mxblock[BS=mx_block](
                    sp, 0, blocks_i8, v_dst, kv_scales, v_scale_off, hs
                )
            elif cache_is_perhead_int8:
                _quant_store_i8[W=VW](sp, 0, blocks_i8, v_dst, hs, inv_s_v)
            elif cache_is_perchan_int8:
                _quant_store_i8_perchan[W=VW](
                    sp,
                    0,
                    blocks_i8,
                    v_dst,
                    perhead_scale.unsafe_offset(pc_v_off),
                    hs,
                )
            elif cache_is_pertoken_int8:
                _quant_store_i8_pertoken[W=VW](
                    sp, 0, blocks_i8, v_dst, kv_scales, v_scale_off, hs
                )
            elif cache_is_int8:
                _quant_store_i8[W=VW](
                    sp, 0, blocks_i8, v_dst, hs, int8_inv_scale
                )
            elif dma_kv:
                dma_kv_store_row(
                    sp, dma_pool, block_elem_off + UInt64(v_dst), hs
                )
            else:
                _copy_vec[W=VW](sp, 0, cache, v_dst, hs)


def rope_norm_split_store_paged_ragged_npu[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    int8_inv_scale: Float32 = 16.0,
    # MXINT8 per-block-`mx_block` scale (0 = per-tensor fixed `int8_inv_scale`).
    # When > 0, K/V are quantized with a per-(token, head, D/mx_block) absmax
    # scale written to `kv_scales` (parallel paged buffer, head_dim -> D/mx_block).
    mx_block: Int = 0,
    # PER-HEAD int8: quantize K/V with a FROZEN per-kv-head reciprocal read from
    # `perhead_scale` (a `[num_layers, 2, Hkv]` fp16 DEQ table); apply it via the
    # existing scalar `_quant_store_i8`.  Uses mx_block == 0 (no per-block scale
    # buffer).  The write path only APPLIES the frozen scale (does NOT compute a
    # per-token absmax -- that would vary along the key axis and not fold).
    cache_is_perhead_int8: Bool = False,
    # PER-CHANNEL int8: FROZEN per-(kv-head, head_dim channel) reciprocal read
    # from `perhead_scale` (reused as a `[num_layers, 2, Hkv, head_dim]` fp16 DEQ
    # table -- a D-vector per head). Applied per channel via
    # `_quant_store_i8_perchan`. Uses mx_block == 0. Like per-head, the write
    # path APPLIES a frozen scale (the `perchan_absmax_body` producer below
    # computes it); the per-channel resolution isolates gemma4's outlier
    # channels.
    cache_is_perchan_int8: Bool = False,
    # PER-TOKEN int8: quantize K/V with ONE absmax scale per (token, kv-head)
    # (constant across head_dim, recomputed per token), written to the paged
    # `kv_scales` ring with `sb == 1` -- MXINT8 with block == head_dim. No
    # frozen-table producer launch (the scale is per-token, computed inline at
    # store time); reuses `mx_block == 0` (`_quant_store_i8_pertoken` handles the
    # scale). The read side (decode `kv_is_pertoken_int8`, prefill `mx_block ==
    # head_dim`) applies it per key.
    cache_is_pertoken_int8: Bool = False,
    # Deferred-KV mode: `kv_blocks` is a `DeferredBuffer` the kernel maps
    # block by block, so the pool is not bounded by what one launch can map.
    # fp16 caches only; the int8 stores stay on the pointer path.
    deferred_kv: Bool = False,
    # DMA-KV mode: `kv_blocks` is the pool's pointer, which the device launch
    # receives as a `DMAPointer` (see `KVCacheArg`), and the rows are stored by
    # DMA. fp16 caches only. Exclusive with `deferred_kv`.
    dma_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    # The page table of `kv_scales`, with the shape of `lookup_table` and its
    # own page ids.
    scales_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    # PER-HEAD int8 DEQ table `[num_layers, 2, Hkv]` fp16 (K deqs then V deqs per
    # layer).  Read like a gamma (DDR, this elementwise NPU launch) only on the
    # `cache_is_perhead_int8` path; dangling otherwise.
    perhead_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """As `rope_split_store_paged_ragged_npu`, but RMS-norms each head first.

    Each (token, q-head) work-item norms its Q head with `q_gamma` then RoPEs it;
    the first `num_kv_heads` work-items also norm K with `k_gamma` (RoPE+store)
    and V bare (store). The input `qkv` is the raw (un-normed) projection; the 3
    `mo.composite.reduce.rms_norm` ops + re-concat are removed upstream. When `k_eq_v`,
    `qkv` is `[q|k]` (no V region) and the K head feeds both the K and V stores
    via one shared `inv_rms`; otherwise `qkv` is `[q|k|v]`.

    In deferred and DMA-KV mode the cache is a `DeferredBuffer` or a
    `DMAPointer` and the work runs as one device launch
    (`rope_norm_split_store_paged_ragged_device`) instead of the elementwise
    closure, which cannot carry either (the launch would have to map it like
    a pointer).
    """
    comptime if deferred_kv or dma_kv:
        comptime assert dtype == .float16, (
            "rope_norm_split_store_paged_ragged_npu: deferred/DMA KV is fp16"
            " only"
        )
        comptime assert (
            not cache_is_int8
            and not cache_is_perhead_int8
            and not cache_is_perchan_int8
            and not cache_is_pertoken_int8
            and mx_block == 0
        ), (
            "rope_norm_split_store_paged_ragged_npu: deferred/DMA KV does not"
            " take the int8 stores"
        )
        comptime kernel = rope_norm_split_store_paged_ragged_device[
            dtype=dtype,
            freq_dtype=freq_dtype,
            num_cores=DRAGONFLY_NUM_CORES,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            dma_kv=dma_kv,
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(hvx_mask()),
            ),
            compiled,
            qkv,
            freqs,
            q_out,
            row_offsets,
            cache_lengths,
            kv_blocks,
            lookup_table,
            q_gamma,
            k_gamma,
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            layer_idx,
            eps,
        )
        return

    var num_q_heads = q_dim // head_size
    var kv_row = num_kv_heads * head_size
    var k_col0 = q_dim
    var v_col0 = q_dim + kv_row

    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var layer_off = layer_idx * page_size * kv_row
    var kv_stride = num_layers * page_size * kv_row
    var k_kv_off = layer_off
    var v_kv_off = kv_stride + layer_off

    # MXINT8 scale-buffer strides: same paged layout as `kv_blocks` with the
    # head-dim replaced by the per-head block count `sb = head_size / mx_block`.
    # PER-TOKEN uses `sb == 1` (one scale per token per head, block == head_dim)
    # -- the read side's `_SB == 1` matches this exactly.
    var sb = 1 if cache_is_pertoken_int8 else (
        (head_size // mx_block) if mx_block > 0 else 0
    )
    var scale_kvrow = num_kv_heads * sb
    var scale_blk0 = 2 * num_layers * page_size * scale_kvrow
    var scale_k_off0 = layer_idx * page_size * scale_kvrow
    var scale_v_off0 = (
        num_layers * page_size * scale_kvrow
        + layer_idx * page_size * scale_kvrow
    )

    var p_qkv = qkv
    var p_freqs = freqs
    var p_qout = q_out
    var p_blocks = kv_blocks
    var p_lut = lookup_table
    var p_roff = row_offsets
    var p_clen = cache_lengths
    var p_qg = q_gamma
    var p_kg = k_gamma
    var v_eps = eps
    var v_batch = batch_size
    var v_qdim = q_dim
    var v_comb = combined_dim
    var v_hs = head_size
    var v_nkv = num_kv_heads
    var v_kvrow = kv_row
    var v_kcol0 = k_col0
    var v_vcol0 = v_col0
    var v_ps = page_size
    var v_lutstride = lut_stride
    var v_blk0 = blk_stride0
    var v_kkvoff = k_kv_off
    var v_vkvoff = v_kv_off
    var p_kvscale = kv_scales
    var p_slut = scales_lookup_table
    var v_sb = sb
    var v_scale_kvrow = scale_kvrow
    var v_scale_blk0 = scale_blk0
    var v_scale_koff0 = scale_k_off0
    var v_scale_voff0 = scale_v_off0
    var p_perhead = perhead_scale
    var v_layer_idx = layer_idx

    @__allow_legacy_any_origin_fields
    def fused_body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_qkv,
        var p_freqs,
        var p_qout,
        var p_blocks,
        var p_lut,
        var p_roff,
        var p_clen,
        var p_qg,
        var p_kg,
        var v_eps,
        var v_batch,
        var v_qdim,
        var v_comb,
        var v_hs,
        var v_nkv,
        var v_kvrow,
        var v_kcol0,
        var v_vcol0,
        var v_ps,
        var v_lutstride,
        var v_blk0,
        var v_kkvoff,
        var v_vkvoff,
        var p_kvscale,
        var p_slut,
        var v_sb,
        var v_scale_kvrow,
        var v_scale_blk0,
        var v_scale_koff0,
        var v_scale_voff0,
        var p_perhead,
        var v_layer_idx,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        _rope_norm_split_store_item[
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
            int8_inv_scale=int8_inv_scale,
            mx_block=mx_block,
            cache_is_perhead_int8=cache_is_perhead_int8,
            cache_is_perchan_int8=cache_is_perchan_int8,
            cache_is_pertoken_int8=cache_is_pertoken_int8,
        ](
            p_qkv,
            p_freqs,
            p_qout,
            p_roff,
            p_clen,
            p_blocks,
            p_lut,
            p_qg,
            p_kg,
            p_kvscale,
            p_slut,
            p_perhead,
            # The pointer path never maps; the state pointer is unused.
            Pointer[
                KVBlockMapping[dtype], MutUnsafeAnyOrigin
            ].unsafe_dangling(),
            idx[0],
            idx[1],
            v_batch,
            v_qdim,
            v_comb,
            v_hs,
            v_nkv,
            v_kvrow,
            v_kcol0,
            v_vcol0,
            v_ps,
            v_lutstride,
            v_blk0,
            v_kkvoff,
            v_vkvoff,
            v_sb,
            v_scale_kvrow,
            v_scale_blk0,
            v_scale_koff0,
            v_scale_voff0,
            v_layer_idx,
            v_eps,
        )

    # PER-HEAD int8 PRODUCER (prefill only).  The write-apply above and the FA
    # read kernels all consume a FROZEN per-(K/V, kv-head) dequant from the front
    # of `perhead_scale` (== `kv_scales`), but nothing populates it -- the store's
    # per-(token, head) grid cannot reduce across tokens.  This launch computes
    # `deq = absmax / 127` of each kv-head's post-transform (norm + RoPE-for-K)
    # values over THIS launch's tokens and writes it at `[layer, {K=0, V=1},
    # kv_head]` (the layout the apply/read sites index).  A write-once sentinel
    # (slot already > 0 -> skip) freezes it on the first (prefill) launch; decode
    # REUSES it (a per-step recompute would vary along the key axis -> the scale
    # would not fold, and would corrupt earlier tokens' dequant -> collapse).
    # `kv_scales` persists across steps (KVCacheBuffer.scales), so the freeze
    # survives.  Separate launch => it serializes before the store below on `ctx`.
    # Grid = (num_kv_heads, 2); dedicated `a_*` captures (no aliasing with
    # `fused_body`).  Matches `fused_body`'s transforms exactly so the absmax
    # bounds the actual stored values (no prompt-token clipping).
    comptime if cache_is_perhead_int8:
        var a_qkv = qkv
        var a_freqs = freqs
        var a_kg = k_gamma
        var a_perhead = perhead_scale
        var a_roff = row_offsets
        var a_clen = cache_lengths
        var a_batch = batch_size
        var a_comb = combined_dim
        var a_kcol0 = k_col0
        var a_vcol0 = v_col0
        var a_hs = head_size
        var a_nkv = num_kv_heads
        var a_eps = eps
        var a_layer = layer_idx
        var a_tsl = total_seq_len

        @__allow_legacy_any_origin_fields
        def perhead_absmax_body[
            width: Int, alignment: Int = 1
        ](coord: Coord) {
            var a_qkv,
            var a_freqs,
            var a_kg,
            var a_perhead,
            var a_roff,
            var a_clen,
            var a_batch,
            var a_comb,
            var a_kcol0,
            var a_vcol0,
            var a_hs,
            var a_nkv,
            var a_eps,
            var a_layer,
            var a_tsl,
        }:
            var idx = rebind[IndexList[2]](coord_to_index_list(coord))
            var kv_head = idx[0]
            var is_k = idx[1] == 0
            var hs = a_hs
            # Table layout [layer, {K=0, V=1}, kv_head] (== the apply/read sites).
            var slot = (a_layer * 2) * a_nkv + kv_head
            if not is_k:
                slot += a_nkv
            # Write-once: freeze on the first (prefill) launch; reuse after.
            if Float32(a_perhead.unsafe_offset(slot)[]) <= Float32(0):
                var scr = Array[Scalar[dtype], _MAX_HEAD_DIM](
                    uninitialized=True
                )
                var sp = scr.unsafe_ptr().as_unsafe_any_origin()
                var running = Float32(0)
                var t = 0
                while t < a_tsl:
                    var bi = _batch_of(a_roff, a_batch, t)
                    var ti = t - Int(a_roff.unsafe_offset(bi)[])
                    var pos = Int(a_clen.unsafe_offset(bi)[]) + ti
                    var freq_row = pos * hs
                    var k_src = t * a_comb + a_kcol0 + kv_head * hs
                    comptime if k_eq_v:
                        # V reuses the K projection: shared `inv_rms`, bare norm
                        # for V (no gamma, no RoPE), k_gamma + RoPE for K.
                        var inv = _rms_inv(a_qkv, k_src, hs, a_eps)
                        if is_k:
                            _apply_rms(a_qkv, k_src, inv, a_kg, True, hs, sp)
                            _rope_one_head[interleaved=interleaved, W=VW](
                                sp, 0, sp, 0, a_freqs, freq_row, hs, hs
                            )
                        else:
                            _apply_rms(a_qkv, k_src, inv, a_kg, False, hs, sp)
                    else:
                        if is_k:
                            _rms_norm_head(
                                a_qkv, k_src, a_kg, True, hs, a_eps, sp
                            )
                            _rope_one_head[interleaved=interleaved, W=VW](
                                sp, 0, sp, 0, a_freqs, freq_row, hs, hs
                            )
                        else:
                            var v_src = t * a_comb + a_vcol0 + kv_head * hs
                            _rms_norm_head(
                                a_qkv, v_src, a_kg, False, hs, a_eps, sp
                            )
                    running = max(running, _absmax_head(sp, hs))
                    t += 1
                a_perhead.unsafe_offset(slot)[] = Float16(
                    running * Float32(1.0 / 127.0)
                )

        elementwise[simd_width=1](
            perhead_absmax_body,
            Coord(num_kv_heads, 2),
            ctx,
        )

    # PER-CHANNEL int8 PRODUCER (prefill only).  Same structure/serialization as
    # the per-head producer, but freezes a D-VECTOR per (K/V, kv-head):
    # `deq[d] = (max_t |x[t,d]|) / 127` over THIS launch's tokens PER head_dim
    # channel `d`, written to `[layer, {K=0, V=1}, kv_head, head_dim]` (== the
    # apply/read sites' D-vector layout).  Per-channel isolates gemma4's
    # persistent outlier channels.  The design's per-128-token page refresh is
    # realized here as a FROZEN whole-prompt absmax: decode-append cannot finalise
    # a page absmax without KV read-back, and token-persistent outliers make
    # per-page vs frozen differ negligibly (design "alternative C").
    comptime if cache_is_perchan_int8:
        var a_qkv = qkv
        var a_freqs = freqs
        var a_kg = k_gamma
        var a_perchan = perhead_scale
        var a_roff = row_offsets
        var a_clen = cache_lengths
        var a_batch = batch_size
        var a_comb = combined_dim
        var a_kcol0 = k_col0
        var a_vcol0 = v_col0
        var a_hs = head_size
        var a_nkv = num_kv_heads
        var a_eps = eps
        var a_layer = layer_idx
        var a_tsl = total_seq_len

        @__allow_legacy_any_origin_fields
        def perchan_absmax_body[
            width: Int, alignment: Int = 1
        ](coord: Coord) {
            var a_qkv,
            var a_freqs,
            var a_kg,
            var a_perchan,
            var a_roff,
            var a_clen,
            var a_batch,
            var a_comb,
            var a_kcol0,
            var a_vcol0,
            var a_hs,
            var a_nkv,
            var a_eps,
            var a_layer,
            var a_tsl,
        }:
            var idx = rebind[IndexList[2]](coord_to_index_list(coord))
            var kv_head = idx[0]
            var is_k = idx[1] == 0
            var hs = a_hs
            # Table layout [layer, {K=0, V=1}, kv_head, head_dim]: a D-vector per
            # slot.
            var slot = ((a_layer * 2) * a_nkv + kv_head) * hs
            if not is_k:
                slot += a_nkv * hs
            # Write-once: probe the first VW channels (a fresh table is all-zero;
            # a written D-vector has some > 0 in its first VW).  Freezes on the
            # first (prefill) launch; decode REUSES it (a per-step recompute would
            # vary along the key axis and corrupt earlier tokens' dequant).
            var probe = abs(
                a_perchan.unsafe_load[width=VW](slot).cast[.float32]()
            ).reduce_max()
            if probe <= Float32(0):
                var scr = Array[Scalar[dtype], _MAX_HEAD_DIM](
                    uninitialized=True
                )
                var sp: Pointer[
                    Scalar[dtype], MutUnsafeAnyOrigin
                ] = scr.unsafe_ptr().as_unsafe_any_origin()
                var runv = Array[Float32, _MAX_HEAD_DIM](uninitialized=True)
                var rp: Pointer[
                    Float32, MutUnsafeAnyOrigin
                ] = runv.unsafe_ptr().as_unsafe_any_origin()
                var di = 0
                while di < hs:
                    rp.unsafe_offset(di)[] = Float32(0)
                    di += 1
                var t = 0
                while t < a_tsl:
                    var bi = _batch_of(a_roff, a_batch, t)
                    var ti = t - Int(a_roff.unsafe_offset(bi)[])
                    var pos = Int(a_clen.unsafe_offset(bi)[]) + ti
                    var freq_row = pos * hs
                    var k_src = t * a_comb + a_kcol0 + kv_head * hs
                    comptime if k_eq_v:
                        # V reuses the K projection: shared `inv_rms`, bare norm
                        # for V (no gamma, no RoPE), k_gamma + RoPE for K.
                        var inv = _rms_inv(a_qkv, k_src, hs, a_eps)
                        if is_k:
                            _apply_rms(a_qkv, k_src, inv, a_kg, True, hs, sp)
                            _rope_one_head[interleaved=interleaved, W=VW](
                                sp, 0, sp, 0, a_freqs, freq_row, hs, hs
                            )
                        else:
                            _apply_rms(a_qkv, k_src, inv, a_kg, False, hs, sp)
                    else:
                        if is_k:
                            _rms_norm_head(
                                a_qkv, k_src, a_kg, True, hs, a_eps, sp
                            )
                            _rope_one_head[interleaved=interleaved, W=VW](
                                sp, 0, sp, 0, a_freqs, freq_row, hs, hs
                            )
                        else:
                            var v_src = t * a_comb + a_vcol0 + kv_head * hs
                            _rms_norm_head(
                                a_qkv, v_src, a_kg, False, hs, a_eps, sp
                            )
                    # Running absmax PER channel: runv[d] = max(runv[d], |sp[d]|).
                    var d0 = 0
                    while d0 + VW <= hs:
                        var av = abs(
                            sp.unsafe_load[width=VW](d0).cast[.float32]()
                        )
                        rp.unsafe_store[width=VW](
                            d0, max(rp.unsafe_load[width=VW](d0), av)
                        )
                        d0 += VW
                    while d0 < hs:
                        rp.unsafe_offset(d0)[] = max(
                            rp.unsafe_offset(d0)[],
                            abs(Float32(sp.unsafe_offset(d0)[])),
                        )
                        d0 += 1
                    t += 1
                # Freeze deq[d] = absmax[d] / 127 (fp16, matching the read side).
                var d1 = 0
                while d1 + VW <= hs:
                    var deqv = rp.unsafe_load[width=VW](d1) * SIMD[
                        .float32, VW
                    ](1.0 / 127.0)
                    a_perchan.unsafe_store[width=VW](
                        slot + d1, deqv.cast[.float16]()
                    )
                    d1 += VW
                while d1 < hs:
                    a_perchan.unsafe_offset(slot + d1)[] = Float16(
                        rp.unsafe_offset(d1)[] * Float32(1.0 / 127.0)
                    )
                    d1 += 1

        elementwise[simd_width=1](
            perchan_absmax_body,
            Coord(num_kv_heads, 2),
            ctx,
        )

    elementwise[simd_width=1](
        fused_body,
        Coord(total_seq_len, num_q_heads),
        ctx,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def rope_norm_split_store_paged_ragged_device[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    num_cores: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    # DMA-KV mode: `kv_blocks` is the pool's `DMAPointer` rather than a
    # `DeferredBuffer`, and the rows are stored by DMA.
    dma_kv: Bool = False,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, not dma_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    eps: Float32,
):
    """`rope_norm_split_store_paged_ragged_npu` as one device launch, fp16 only.

    The elementwise launch hands its work items to the vector threads through
    a closure, and a closure cannot carry a `DeferredBuffer` (the launch
    would have to map it like a pointer). This entry runs the same items with
    the same deal -- contiguous ranges, core by core -- so the deferred-KV mode
    of the op has a launch that passes the cache unmapped. The int8 stores
    stay on the elementwise path.

    Parameters:
        dtype: The element type of `qkv`, `q_out` and `kv_blocks` (fp16).
        freq_dtype: The element type of `freqs`.
        num_cores: The number of cores the launch asks for. The work goes to
            this many cores, or to every core the device has if that is
            fewer.
        interleaved: Whether RoPE pairs neighbouring channels.
        k_eq_v: Whether `qkv` is `[q|k]` with V reusing the K projection.
        dma_kv: Whether `kv_blocks` is a `DMAPointer` (see `KVCacheArg`)
            instead of a `DeferredBuffer` the launch maps none of.

    Args:
        qkv: The `[total_seq_len, combined_dim]` raw Q | K | V rows.
        freqs: The cos/sin table, `head_size` values per position.
        q_out: The `[total_seq_len, q_dim]` roped Q.
        row_offsets: The `batch_size + 1` token offsets of the sequences.
        cache_lengths: The cached tokens of each sequence before this step.
        kv_blocks: The rank-6 paged KV pool, unmapped by the launch.
        lookup_table: The physical block of each sequence's logical blocks.
        q_gamma: The per-head Q norm weight.
        k_gamma: The per-head K norm weight.
        total_seq_len: The number of tokens in this step.
        batch_size: The number of sequences.
        q_dim: The Q width of a token.
        combined_dim: The `qkv` row width.
        head_size: The width of a head.
        num_kv_heads: The number of KV heads.
        num_layers: The number of layers in the pool.
        page_size: The tokens per block.
        lut_stride: The `lookup_table` row width.
        layer_idx: The layer this step stores.
        eps: The norm epsilon.
    """
    comptime assert dtype == .float16, (
        "rope_norm_split_store_paged_ragged_device: fp16 only (int8 KV ->"
        " the elementwise launch)"
    )
    comptime num_threads = num_hvx_threads()
    var thread = npu_thread_idx()
    var cores = min(num_cores, npu_num_cores())
    var core = npu_core_idx()
    if thread >= num_threads or core >= cores:
        return

    var num_q_heads = q_dim // head_size
    var kv_row = num_kv_heads * head_size
    var k_col0 = q_dim
    var v_col0 = q_dim + kv_row
    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var layer_off = layer_idx * page_size * kv_row
    var kv_stride = num_layers * page_size * kv_row
    var k_kv_off = layer_off
    var v_kv_off = kv_stride + layer_off

    # This thread's deferred-mapping state; DMA-KV leaves it empty.
    var mapping = KVBlockMapping[dtype]()
    var map_ptr = Pointer(to=mapping).as_unsafe_any_origin()
    # DMA-KV: this thread's VTCM row, for the K/V rows it DMAs out. The
    # launch owns the whole VTCM, so each thread takes one row from the base.
    var dma_stage = Pointer[Scalar[dtype], MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if dma_kv:
        dma_stage = (
            qshim_get_base_vtcm_addr()
            .as_unsafe_any_origin()
            .unsafe_offset(
                Int(thread) * _MAX_HEAD_DIM * size_of[Scalar[dtype]]()
            )
            .unsafe_bitcast[Scalar[dtype]]()
        )

    # `npu_work_range`'s split.
    var num_items = total_seq_len * num_q_heads
    var chunk = ceildiv(num_items, cores * num_threads)
    var start = (core * num_threads + thread) * chunk
    var end = min(start + chunk, num_items)
    if start >= end:
        return

    var token, head = divmod(start, num_q_heads)
    for _ in range(start, end):
        _rope_norm_split_store_item[
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            deferred_kv=not dma_kv,
            dma_kv=dma_kv,
        ](
            qkv,
            freqs,
            q_out,
            row_offsets,
            cache_lengths,
            kv_blocks,
            lookup_table,
            q_gamma,
            k_gamma,
            # The int8 scale operands: absent on the fp16 path.
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            map_ptr,
            token,
            head,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            kv_row,
            k_col0,
            v_col0,
            page_size,
            lut_stride,
            blk_stride0,
            k_kv_off,
            v_kv_off,
            0,  # The int8 scale-ring strides: absent on the fp16 path.
            0,
            0,
            0,
            0,
            layer_idx,
            eps,
            dma_stage=dma_stage,
        )
        head += 1
        if head == num_q_heads:
            head = 0
            token += 1


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_qk_norm", DRAGONFLY
)
struct RopeSplitStoreRaggedPagedWithQkNorm:
    @staticmethod
    def execute[
        interleaved: Bool,
        epsilon: Float32,
        k_eq_v: Bool,
        deferred_kv: Bool = False,
        # DMA-KV mode (see `KVCacheArg`). Exclusive with `deferred_kv`.
        dma_kv: Bool = False,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        """RMS-norm + RoPE + split-store fused op (Dragonfly NPU), fp16 KV only.

        Same operands as `kv_cache.rope_split_store.ragged.paged` plus the per-head
        `q_gamma`/`k_gamma` norm weights and the norm `epsilon`. `qkv` is the
        raw, un-normed projection: `[q|k|v]` normally, or `[q|k]` when `k_eq_v`
        (V reuses the K projection, so the kernel reads K for both and shares
        the norm reduction). Per-block int8-KV (which needs a paged scale
        operand) routes through the `...with_qk_norm.scaled` op below,
        so this signature stays operand-compatible and the fp16 path is
        byte-identical.
        """
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime qkv_dtype = type_of(qkv).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(q_gamma).dtype == qkv_dtype
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == qkv_dtype
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                (
                    "rope_split_store.ragged.paged.with_qk_norm: unsupported"
                    " target "
                ),
                ctx.target.device_kind_label(),
            )
        comptime assert (
            qkv_dtype == .float16
            and out_dtype == .float16
            and cache_dtype == .float16
        ), (
            "rope_split_store.ragged.paged.with_qk_norm on QAIC: fp16 only"
            " (int8 KV -> .scaled op)"
        )
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "kv_cache.rope_split_store.ragged.paged.with_qk_norm",
        )

        var num_layers = Int(kv_blocks.shape()[2].value())
        var page_size = Int(kv_blocks.shape()[3].value())
        var num_kv_heads = Int(kv_blocks.shape()[4].value())
        var head_size = Int(kv_blocks.shape()[5].value())

        var total_seq_len = Int(qkv.shape()[0].value())
        var combined_dim = Int(qkv.shape()[1].value())
        var q_dim = Int(output.shape()[1].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        var lut_stride = Int(kv_lookup_table.shape()[1].value())

        var out_ptr = (
            output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[cache_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch. The op's
        # `cache_dtype` and `qkv_dtype` params are distinct comptime values
        # that the assert above proves equal, so rebind names the buffer in
        # the kernel's dtype.
        var blocks_arg: KVCacheArg[qkv_dtype, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = rebind[DeferredBuffer[qkv_dtype]](
                deferred_kv_blocks(kv_blocks.to_tile_tensor[cache_dtype]())
            )
        else:
            blocks_arg = blocks_ptr
        var lut_ptr = (
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        rope_norm_split_store_paged_ragged_npu[
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            qkv.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor[freq_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            out_ptr.as_unsafe_any_origin(),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            # int8 routes through the `.scaled` op, which supplies the real
            # paged kv_scales / per-head deq table.
            blocks_ptr.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
            lut_ptr,
            blocks_ptr.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            Int(layer_idx),
            epsilon,
            ctx,
        )


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled", DRAGONFLY
)
struct RopeSplitStoreRaggedPagedWithQkNormScaled:
    """Per-block MXINT8 int8-KV RoPE + norm + quantized split-store.

    The kernel of the built-in `rope_split_store_ragged` over a scaled
    quantized cache. Same operands as `...with_qk_norm` plus a paged fp16
    `kv_scales` buffer, its page stride and its lookup table (inserted after
    `max_cache_length`, matching `flatten_without_attention_dispatch_metadata`);
    `kv_scales` receives the per-(token, head, D/block) absmax scales."""

    @staticmethod
    def execute[
        interleaved: Bool,
        epsilon: Float32,
        k_eq_v: Bool,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        # Paged per-(token, head, D/32) absmax dequant scales (fp16), written
        # here and read by the FA int8 widen.
        kv_scales: Some[MutableInput & Tensor],
        kv_scales_page_stride: Some[Input & Tensor],
        # Page lookup table for `kv_scales`, whose page ids can differ from
        # those of `kv_lookup_table`.
        kv_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(kv_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(kv_scales_lookup_table), TileTensorable
        )
        comptime out_dtype = type_of(output).dtype
        comptime qkv_dtype = type_of(qkv).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(q_gamma).dtype == qkv_dtype
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == qkv_dtype
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(kv_scales).dtype == DType.float16
        comptime assert type_of(kv_scales_page_stride).rank == 1
        comptime assert type_of(kv_scales_page_stride).dtype == DType.int64
        comptime assert type_of(kv_scales_lookup_table).rank == 2
        comptime assert type_of(kv_scales_lookup_table).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                (
                    "rope_split_store.ragged.paged.with_qk_norm.scaled:"
                    " unsupported target "
                ),
                ctx.target.device_kind_label(),
            )
        comptime assert qkv_dtype == .float16 and out_dtype == .float16, (
            "rope_split_store.ragged.paged.with_qk_norm.scaled on QAIC: q/out"
            " fp16 only"
        )
        comptime assert cache_dtype == .int8, (
            "rope_split_store.ragged.paged.with_qk_norm.scaled on QAIC: KV"
            " cache must be int8"
        )
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled",
        )
        require_packed_pages(
            kv_scales_page_stride.to_tile_tensor[DType.int64](),
            (
                "kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled"
                " (kv_scales)"
            ),
        )
        if Int(kv_scales_lookup_table.shape()[1].value()) != Int(
            kv_lookup_table.shape()[1].value()
        ):
            raise Error(
                "kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled on"
                " QAIC: the kv_scales and KV lookup tables differ in width"
            )
        # MXINT8 per-block (per-(token, head, D/block) absmax scale); the block
        # follows the cache's static head dim.
        comptime _head_dim = type_of(kv_blocks.to_tile_tensor()).static_shape[5]
        comptime _mx_block = mxint8_block[_head_dim]()
        # The per-block ring overruns at depth if the host sized it for
        # another block. The other modes reuse `kv_scales` as a table.
        comptime assert (
            _INT8_KV_PERHEAD
            or _INT8_KV_PERCHAN
            or _INT8_KV_PERTOKEN
            or type_of(kv_scales.to_tile_tensor()).static_shape[5]
            == _head_dim // _mx_block
        ), (
            "rope_split_store.ragged.paged.with_qk_norm.scaled on QAIC: the"
            " scales must have one per mxint8_block of the head dim"
        )

        var num_layers = Int(kv_blocks.shape()[2].value())
        var page_size = Int(kv_blocks.shape()[3].value())
        var num_kv_heads = Int(kv_blocks.shape()[4].value())
        var head_size = Int(kv_blocks.shape()[5].value())

        var total_seq_len = Int(qkv.shape()[0].value())
        var combined_dim = Int(qkv.shape()[1].value())
        var q_dim = Int(output.shape()[1].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        var lut_stride = Int(kv_lookup_table.shape()[1].value())

        var out_ptr = (
            output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[cache_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
        )
        # PER-HEAD / PER-CHANNEL use the mx_block == 0 store (no per-block scale
        # buffer) and reuse `kv_scales` as the resident FROZEN DEQ table source
        # (scalar per head / D-vector per head; no new graph operand). Default
        # stays per-block. Per-head and per-channel are mutually exclusive.
        comptime assert not (
            (_INT8_KV_PERHEAD and _INT8_KV_PERCHAN)
            or (_INT8_KV_PERHEAD and _INT8_KV_PERTOKEN)
            or (_INT8_KV_PERCHAN and _INT8_KV_PERTOKEN)
        ), "int8-KV: per-head, per-channel, per-token are mutually exclusive"
        rope_norm_split_store_paged_ragged_npu[
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=True,
            cache_is_perhead_int8=_INT8_KV_PERHEAD,
            cache_is_perchan_int8=_INT8_KV_PERCHAN,
            cache_is_pertoken_int8=_INT8_KV_PERTOKEN,
            # PER-TOKEN uses the mx_block == 0 store (the pertoken producer
            # computes the per-(token, head) scale inline; sb == 1 comes from the
            # `cache_is_pertoken_int8` special-case, not from mx_block).
            mx_block=(
                0 if (
                    _INT8_KV_PERHEAD or _INT8_KV_PERCHAN or _INT8_KV_PERTOKEN
                ) else _mx_block
            ),
        ](
            qkv.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor[freq_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            out_ptr.as_unsafe_any_origin(),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_ptr.as_unsafe_any_origin(),
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            kv_scales_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            total_seq_len,
            batch_size,
            q_dim,
            combined_dim,
            head_size,
            num_kv_heads,
            num_layers,
            page_size,
            lut_stride,
            Int(layer_idx),
            epsilon,
            ctx,
        )


# ===-----------------------------------------------------------------------===#
# Dual-band QK norm + partial RoPE + split-store (sparse-indexer layers).
# ===-----------------------------------------------------------------------===#
#
# A layer with a sparse attention indexer projects `[q | k | v | iq | ik]` in
# one matmul: the main GQA Q/K/V plus the indexer's IndexQ/IndexK. Both Q/K
# pairs are normed with their own gamma and roped with one shared (possibly
# partial) table. K/V go to the main paged cache, IndexK to the indexer's
# one-plane (`is_mla`) cache. One launch reads each projection row once for all
# five bands.


@inline(.always)
def _norm_rope_head[
    dtype: DType,
    freq_dtype: DType,
    //,
    interleaved: Bool,
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    src_off: Int,
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    eps: Float32,
    dst: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_off: Int,
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    freq_row: Int,
    rope_dim: Int,
    hs: Int,
    scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    """RMS-norms one head into `scratch`, then ropes it into `dst[dst_off:]`."""
    _rms_norm_head(src, src_off, gamma, True, hs, eps, scratch)
    _rope_one_head[interleaved=interleaved, W=VW](
        scratch, 0, dst, dst_off, freqs, freq_row, rope_dim, hs
    )


def rope_norm_split_store_dual_paged_ragged_npu[
    dtype: DType,
    freq_dtype: DType,
    //,
    *,
    interleaved: Bool,
](
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    iq_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    index_cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    index_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    index_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    iq_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ik_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    head_size: Int,
    rope_dim: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    num_iq_heads: Int,
    num_ik_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    index_num_layers: Int,
    index_page_size: Int,
    index_lut_stride: Int,
    layer_idx: Int,
    eps: Float32,
    index_eps: Float32,
    ctx: DeviceContext,
) raises:
    """Norms and ropes two Q/K pairs, writes both Qs, and stores K, V and IndexK.

    Each `qkv` row is `[q | k | v | iq | ik]`, every band `head_size`-wide
    heads. Q and IndexQ are normed (`q_gamma`, `iq_gamma`), roped and written
    to `q_out` / `iq_out`. K is normed (`k_gamma`), roped and stored to the
    main cache's K plane, V is stored unchanged to its V plane, and IndexK is
    normed (`ik_gamma`), roped and stored to the single-plane `index_blocks`.
    RoPE rotates `[0, rope_dim)` of each head with the `freqs` row of the
    token's position and passes `[rope_dim, head_size)` through. The main
    bands use `eps` and the main cache's lengths, the index bands `index_eps`
    and the index cache's.

    One `elementwise` launch over (token, head), where `head` spans the widest
    band. Q and K/V take heads from the front of that range and the index
    bands from the back, so the index work lands on items that only carry Q.
    """
    var q_dim = num_q_heads * head_size
    var kv_row = num_kv_heads * head_size
    var iq_dim = num_iq_heads * head_size
    var ik_row = num_ik_heads * head_size
    var v_col0 = q_dim + kv_row
    var iq_col0 = v_col0 + kv_row
    var ik_col0 = iq_col0 + iq_dim
    var combined_dim = ik_col0 + ik_row
    var num_heads = max(
        max(num_q_heads, num_kv_heads), max(num_iq_heads, num_ik_heads)
    )

    # Main pool `[blocks, 2, layers, page, kv_heads, hs]`, K then V plane.
    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var k_kv_off = layer_idx * page_size * kv_row
    var v_kv_off = num_layers * page_size * kv_row + k_kv_off
    # Index pool `[blocks, 1, layers, page, ik_heads, hs]`: K plane only.
    var idx_blk_stride0 = index_num_layers * index_page_size * ik_row
    var idx_layer_off = layer_idx * index_page_size * ik_row

    var p_qkv = qkv
    var p_freqs = freqs
    var p_qout = q_out
    var p_iqout = iq_out
    var p_roff = row_offsets
    var p_clen = cache_lengths
    var p_blocks = kv_blocks
    var p_lut = lookup_table
    var p_iclen = index_cache_lengths
    var p_iblocks = index_blocks
    var p_ilut = index_lookup_table
    var p_qg = q_gamma
    var p_kg = k_gamma
    var p_iqg = iq_gamma
    var p_ikg = ik_gamma
    var v_batch = batch_size
    var v_hs = head_size
    var v_rd = rope_dim
    var v_nq = num_q_heads
    var v_nkv = num_kv_heads
    var v_niq = num_iq_heads
    var v_nik = num_ik_heads
    var v_qdim = q_dim
    var v_iqdim = iq_dim
    var v_comb = combined_dim
    var v_vcol0 = v_col0
    var v_nheads = num_heads
    var v_iqcol0 = iq_col0
    var v_ikcol0 = ik_col0
    var v_kvrow = kv_row
    var v_ikrow = ik_row
    var v_ps = page_size
    var v_lutstride = lut_stride
    var v_blk0 = blk_stride0
    var v_kkvoff = k_kv_off
    var v_vkvoff = v_kv_off
    var v_ips = index_page_size
    var v_ilutstride = index_lut_stride
    var v_iblk0 = idx_blk_stride0
    var v_ilayeroff = idx_layer_off
    var v_eps = eps
    var v_ieps = index_eps

    @__allow_legacy_any_origin_fields
    def fused_body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_qkv,
        var p_freqs,
        var p_qout,
        var p_iqout,
        var p_roff,
        var p_clen,
        var p_blocks,
        var p_lut,
        var p_iclen,
        var p_iblocks,
        var p_ilut,
        var p_qg,
        var p_kg,
        var p_iqg,
        var p_ikg,
        var v_batch,
        var v_hs,
        var v_rd,
        var v_nq,
        var v_nkv,
        var v_niq,
        var v_nik,
        var v_qdim,
        var v_iqdim,
        var v_comb,
        var v_vcol0,
        var v_nheads,
        var v_iqcol0,
        var v_ikcol0,
        var v_kvrow,
        var v_ikrow,
        var v_ps,
        var v_lutstride,
        var v_blk0,
        var v_kkvoff,
        var v_vkvoff,
        var v_ips,
        var v_ilutstride,
        var v_iblk0,
        var v_ilayeroff,
        var v_eps,
        var v_ieps,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var token = idx[0]
        var head = idx[1]
        var hs = v_hs
        var rd = v_rd
        var row = token * v_comb

        var bi = _batch_of(p_roff, v_batch, token)
        var ti = token - Int(p_roff.unsafe_offset(bi)[])
        var pos = Int(p_clen.unsafe_offset(bi)[]) + ti
        var freq_row = pos * rd
        var ipos = Int(p_iclen.unsafe_offset(bi)[]) + ti
        var ifreq_row = ipos * rd

        var nrm = Array[Scalar[dtype], _MAX_HEAD_DIM](uninitialized=True)
        var sp = nrm.unsafe_ptr().as_unsafe_any_origin()

        if head < v_nq:
            _norm_rope_head[interleaved](
                p_qkv,
                row + head * hs,
                p_qg,
                v_eps,
                p_qout,
                token * v_qdim + head * hs,
                p_freqs,
                freq_row,
                rd,
                hs,
                sp,
            )

        if head < v_nkv:
            var lut_block, tok_in_block = divmod(pos, v_ps)
            var block_idx = Int(
                p_lut.unsafe_offset(bi * v_lutstride + lut_block)[]
            )
            var row_off = (
                block_idx * v_blk0 + tok_in_block * v_kvrow + head * hs
            )
            _norm_rope_head[interleaved](
                p_qkv,
                row + v_qdim + head * hs,
                p_kg,
                v_eps,
                p_blocks,
                v_kkvoff + row_off,
                p_freqs,
                freq_row,
                rd,
                hs,
                sp,
            )
            _copy_vec[W=VW](
                p_qkv,
                row + v_vcol0 + head * hs,
                p_blocks,
                v_vkvoff + row_off,
                hs,
            )

        var ik_head = head - (v_nheads - v_nik)
        var iq_head = ik_head + v_niq
        if iq_head >= 0 and iq_head < v_niq:
            _norm_rope_head[interleaved](
                p_qkv,
                row + v_iqcol0 + iq_head * hs,
                p_iqg,
                v_ieps,
                p_iqout,
                token * v_iqdim + iq_head * hs,
                p_freqs,
                ifreq_row,
                rd,
                hs,
                sp,
            )

        if ik_head >= 0 and ik_head < v_nik:
            var lut_block, tok_in_block = divmod(ipos, v_ips)
            var block_idx = Int(
                p_ilut.unsafe_offset(bi * v_ilutstride + lut_block)[]
            )
            var dst = (
                block_idx * v_iblk0
                + v_ilayeroff
                + tok_in_block * v_ikrow
                + ik_head * hs
            )
            _norm_rope_head[interleaved](
                p_qkv,
                row + v_ikcol0 + ik_head * hs,
                p_ikg,
                v_ieps,
                p_iblocks,
                dst,
                p_freqs,
                ifreq_row,
                rd,
                hs,
                sp,
            )

    elementwise[simd_width=1](
        fused_body,
        Coord(total_seq_len, num_heads),
        ctx,
    )


@extensibility.register(
    "kv_cache.rope_split_store.ragged.paged.with_qk_norm.dual", DRAGONFLY
)
struct RopeSplitStoreRaggedPagedWithQkNormDual:
    """QAIC-only dual-band QK norm + partial RoPE + split-store.

    `qkv` rows are the raw `[q | k | v | iq | ik]` projection. Writes normed,
    roped Q and IndexQ to the two outputs, stores normed, roped K and raw V to
    the main paged cache, and normed, roped IndexK to the one-plane index
    cache. The rope width is `freqs_cis.dim_size(1)`; channels past it are
    only normed. Norm weights carry any `1 + w` offset folded in (the kernel's
    weight offset is 0). The integer reciprocals `eps_recip` and
    `index_eps_recip` give the main and index norm epsilons. There is no
    canonical registration for this name; the operands follow the GPU
    `kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual` cache operands.
    """

    @staticmethod
    def execute[
        interleaved: Bool,
        eps_recip: Int,
        index_eps_recip: Int,
    ](
        q_output: Some[Output & Tensor],
        iq_output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        iq_gamma: Some[Input & Tensor],
        ik_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(iq_output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(iq_gamma), TileTensorable)
        comptime assert conforms_to(type_of(ik_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime out_dtype = type_of(q_output).dtype
        comptime qkv_dtype = type_of(qkv).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(q_output).rank == 2
        comptime assert type_of(iq_output).rank == 2
        comptime assert type_of(iq_output).dtype == out_dtype
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(q_gamma).dtype == qkv_dtype
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == qkv_dtype
        comptime assert type_of(iq_gamma).rank == 1
        comptime assert type_of(iq_gamma).dtype == qkv_dtype
        comptime assert type_of(ik_gamma).rank == 1
        comptime assert type_of(ik_gamma).dtype == qkv_dtype
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_kv_blocks).dtype == cache_dtype
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_page_stride).dtype == DType.int64
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_cache_lengths).dtype == DType.uint32
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_prompt_length).dtype == DType.uint32
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(index_max_cache_length).dtype == DType.uint32
        comptime name = (
            "kv_cache.rope_split_store.ragged.paged.with_qk_norm.dual"
        )
        comptime index_name = name + " (index cache)"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            qkv_dtype == .float16
            and out_dtype == .float16
            and cache_dtype == .float16
        ), "rope_split_store.ragged.paged.with_qk_norm.dual on QAIC: fp16 only"
        require_packed_pages(page_stride.to_tile_tensor[DType.int64](), name)
        require_packed_pages(
            index_page_stride.to_tile_tensor[DType.int64](), index_name
        )

        var head_size = Int(kv_blocks.shape()[5].value())
        var rope_dim = Int(freqs_cis.shape()[1].value())
        var total_seq_len = Int(qkv.shape()[0].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        var q_dim = Int(q_output.shape()[1].value())
        var iq_dim = Int(iq_output.shape()[1].value())
        var num_kv_heads = Int(kv_blocks.shape()[4].value())
        var num_ik_heads = Int(index_kv_blocks.shape()[4].value())

        if head_size > _MAX_HEAD_DIM:
            raise Error(
                name, ": head size ", head_size, " exceeds ", _MAX_HEAD_DIM
            )
        if Int(index_kv_blocks.shape()[5].value()) != head_size:
            raise Error(
                name,
                ": index head size ",
                index_kv_blocks.shape()[5].value(),
                " != main head size ",
                head_size,
            )
        if Int(kv_blocks.shape()[1].value()) != 2:
            raise Error(name, ": main cache must have K and V planes")
        if Int(index_kv_blocks.shape()[1].value()) != 1:
            raise Error(name, ": index cache must have one (K) plane")
        if rope_dim <= 0 or rope_dim > head_size or rope_dim % 2 != 0:
            raise Error(
                name, ": rope width ", rope_dim, " for head size ", head_size
            )
        if q_dim % head_size != 0 or iq_dim % head_size != 0:
            raise Error(
                name,
                ": Q width ",
                q_dim,
                " and IndexQ width ",
                iq_dim,
                " must be multiples of the head size ",
                head_size,
            )
        if (
            Int(q_gamma.shape()[0].value()) != head_size
            or Int(k_gamma.shape()[0].value()) != head_size
            or Int(iq_gamma.shape()[0].value()) != head_size
            or Int(ik_gamma.shape()[0].value()) != head_size
        ):
            raise Error(name, ": every gamma must have head size ", head_size)
        var num_q_heads = q_dim // head_size
        var num_iq_heads = iq_dim // head_size
        var expected = (
            q_dim + (2 * num_kv_heads + num_ik_heads) * head_size + iq_dim
        )
        if Int(qkv.shape()[1].value()) != expected:
            raise Error(
                name,
                ": projection width ",
                qkv.shape()[1].value(),
                " != q + 2*kv + iq + ik = ",
                expected,
            )
        if (
            Int(q_output.shape()[0].value()) != total_seq_len
            or Int(iq_output.shape()[0].value()) != total_seq_len
        ):
            raise Error(name, ": output rows must match the projection's")
        if (
            Int(cache_lengths.shape()[0].value()) != batch_size
            or Int(index_cache_lengths.shape()[0].value()) != batch_size
            or Int(kv_lookup_table.shape()[0].value()) != batch_size
            or Int(index_kv_lookup_table.shape()[0].value()) != batch_size
        ):
            raise Error(name, ": cache operands must have one row per sequence")
        var layer = Int(layer_idx)
        if layer >= Int(kv_blocks.shape()[2].value()) or layer >= Int(
            index_kv_blocks.shape()[2].value()
        ):
            raise Error(name, ": layer ", layer, " out of range")

        var eps = Float32(1) / Float32(eps_recip)
        var index_eps = Float32(1) / Float32(index_eps_recip)

        rope_norm_split_store_dual_paged_ragged_npu[interleaved=interleaved](
            qkv.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor[freq_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
            .as_unsafe_any_origin(),
            iq_output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
            .as_unsafe_any_origin(),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_blocks.to_tile_tensor[cache_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
            .as_unsafe_any_origin(),
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            index_cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            index_kv_blocks.to_tile_tensor[cache_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[qkv_dtype]]()
            .as_unsafe_any_origin(),
            index_kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            iq_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            ik_gamma.to_tile_tensor[qkv_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            total_seq_len,
            batch_size,
            head_size,
            rope_dim,
            num_q_heads,
            num_kv_heads,
            num_iq_heads,
            num_ik_heads,
            Int(kv_blocks.shape()[2].value()),
            Int(kv_blocks.shape()[3].value()),
            Int(kv_lookup_table.shape()[1].value()),
            Int(index_kv_blocks.shape()[2].value()),
            Int(index_kv_blocks.shape()[3].value()),
            Int(index_kv_lookup_table.shape()[1].value()),
            layer,
            eps,
            index_eps,
            ctx,
        )
