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

# ===----------------------------------------------------------------------=== #
# int8-KV PREFILL A/B: fp16 KV cache vs quantized int8 KV cache.
# Target: dragonfly NPU.  ISOLATED standalone bench (no model / pipeline): synthetic
# gemma4-shaped inputs fed directly to the production paged-ragged prefill op
# (`flash_attention_ragged_paged`, the HMX split-barrier path), same session.
#
# Companion to `bench_fa_decode_fp8_kv.mojo` (decode).  Same six scale schemes
# (adds PER-CHANNEL), same gemma4 per-device TP=4 shard shapes (H=8), so the two
# benches produce one comparable decode-vs-prefill int8-KV table.
#
# Modes (all same-session, same seeded inputs, apples-to-apples):
#   fp16            : `flash_attention_ragged_paged` (production, KV fp16)
#   int8 per-tensor : kv_is_int8=True, mx_block=0; ONE dequant scale folded into
#                     the int8->fp16 widen (int8_dequant), NATIVE two-step widen.
#   MXINT8 blk=64   : kv_is_int8=True, mx_block=64; per-block scale read from the
#                     paged `kv_scales`, applied in the fused int8->crouton widen.
#   PER-HEAD int8   : kv_is_perhead_int8=True, mx_block=0; per-kv-head deq (K/V)
#                     from the resident per-head table folded into the widen.
#   PER-TOKEN int8  : kv_is_int8=True, mx_block=head_dim (=> _SB=1, one scale per
#                     key).  This is the ENGINE-NATURAL per-token realization on
#                     the HMX prefill path: the single per-key scale is broadcast
#                     across the whole head_dim row inside the EXISTING per-block
#                     crouton widen (a degenerate one-block-per-key case), NOT the
#                     decode-style QK-score / PV-probability column FOLD.  The
#                     column fold on the HMX crouton S/P is a scoped follow-up
#                     (it needs split-barrier-kernel surgery + device validation);
#                     the widen-multiply here bounds per-token prefill cost with
#                     zero kernel risk.  See the decode bench for the fold variant.
#
# PER-HEAD and PER-TOKEN reuse the SAME per-tensor int8 bytes + a scale table
# filled with the per-tensor scale, so their output is BIT-IDENTICAL to
# per-tensor int8 -- the A/B isolates each path's *overhead* (the perf question),
# not accuracy.  Real (distinct) scale accuracy is validated by gemma4, not here.
#
# The on-device PCYCLE counter is unreliable on this HEAD (~2e18); HOST WALL-NS
# (perf_counter_ns over OUTER launches after WARMUP) is the reported metric.
# ===----------------------------------------------------------------------=== #

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime OUTER = 20
comptime WARMUP = 3
comptime NUM_CORES = DRAGONFLY_NUM_CORES


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def abs_f32(x: Float32) -> Float32:
    return x if x >= Float32(0.0) else -x


comptime INT8_SCALE: Float32 = 0.5 / 127.0  # per-tensor symmetric int8, KV in [-0.5, 0.5]
comptime MX_BLOCK: Int = 64  # per-block int8 block size (contiguous head_dim); = committed _MXINT8_BLOCK (VW-aligned)


def quant_int8(v: Float32) -> UInt8:
    # symmetric int8: round(v / INT8_SCALE), clamp [-127, 127], two's-complement byte.
    var q = v / INT8_SCALE
    var r = Int(q + Float32(0.5)) if q >= Float32(0.0) else Int(
        q - Float32(0.5)
    )
    if r > 127:
        r = 127
    if r < -127:
        r = -127
    return UInt8(r & 0xFF)


def quant_int8_scaled(v: Float32, s: Float32) -> UInt8:
    # symmetric int8 with an explicit per-block scale `s` (MXINT8).
    var q = v / s
    var r = Int(q + Float32(0.5)) if q >= Float32(0.0) else Int(
        q - Float32(0.5)
    )
    if r > 127:
        r = 127
    if r < -127:
        r = -127
    return UInt8(r & 0xFF)


# ===----------------------------------------------------------------------=== #
# Kernel wrappers for compile_function.  Each forwards to the production paged
# prefill op with the scheme's comptime flags.  int8 KV bytes are handed to the
# fp16-typed kernel as an fp16 reinterpret (re-bitcast to int8 inside the widen),
# matching the dispatch's `kv_ptr_fp16` idiom.
# ===----------------------------------------------------------------------=== #


def fp16_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
    ](
        q,
        kv_blocks,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def int8_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    # PER-TENSOR int8: one folded dequant scale (int8_dequant, comptime), NATIVE
    # two-step widen (mx_block=0 => no crouton fusion).  kv_scales is a never-read
    # stand-in (the per-tensor scale rides int8_dequant).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        int8_dequant=INT8_SCALE,
        mx_block=0,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def mxint8_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    mx_block: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    # MXINT8 per-block: per-(token, block) scale from paged kv_scales, applied in
    # the fused int8->crouton widen (mx_block>0, D%128==0 => FUSE_INT8_CROUTON).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        mx_block=mx_block,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def perhead_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    # PER-HEAD int8: FROZEN per-kv-head deqs (distinct K/V) from the resident
    # per-head table (reused kv_scales); mx_block=0 => two-step widen, deq folds.
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        mx_block=0,
        kv_is_perhead_int8=True,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def perchan_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    # PER-CHANNEL int8: FROZEN per-(kv-head, head_dim CHANNEL) deq D-vector
    # (distinct K/V) from the resident table (reused `kv_scales`, laid out
    # [num_layers, 2, Hkv, head_dim]); mx_block=0 => two-step widen (NOT fused),
    # `_widen_i8_to_f16_perchan` multiplies each channel by its own deq.  The
    # per-channel scale CANNOT fold into a scalar (varies per channel), so it is
    # applied in the widen.  Preserves qaic_sync (mx_block == 0).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        mx_block=0,
        kv_is_perchan_int8=True,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def pertoken_prefill_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    # PER-TOKEN int8 via mx_block=head_dim (=> _SB=1, one scale per key): the
    # engine-natural HMX realization -- the single per-key scale broadcasts across
    # the whole head_dim row inside the existing per-block crouton widen (the
    # degenerate one-block-per-key case; `_widen_hd64_scaled` BLK_PER_VEC==0).
    # This is the widen-multiply cost, NOT the decode-style QK/PV column fold.
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var kvf16 = kv_blocks.unsafe_bitcast[Float16]()
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_int8=True,
        mx_block=head_dim,
    ](
        q,
        kvf16,
        o,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


# ===----------------------------------------------------------------------=== #
# Driver.
# ===----------------------------------------------------------------------=== #


def run_prefill_shape[
    head_dim: Int,
    seq_len: Int,
    n_kv_heads: Int,
    batch: Int = 1,
    H: Int = 8,
    local_window: Int = 0,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    comptime num_cores = NUM_CORES
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime page_size = 128
    comptime batch_size = batch
    comptime num_layers = 1
    var q_len = seq_len
    # Pure prefill: cache_length (pre-step) = 0, so effective kv_len = q_len.
    var pages_per_seq = ceildiv(seq_len, page_size)
    if pages_per_seq == 0:
        pages_per_seq = 1
    var num_blocks = pages_per_seq * batch_size

    var total_q = q_len * batch_size
    var q_elems = total_q * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = total_q * H * D

    print("")
    print("############################################################")
    print(
        "## PREFILL int8-KV vs fp16  D=",
        D,
        " Hkv=",
        Hkv,
        " H=",
        H,
        " batch=",
        batch_size,
        " seq_len=",
        seq_len,
        " lw=",
        local_window,
        " --",
        label,
    )
    print("############################################################")

    comptime nblk32 = D // MX_BLOCK
    comptime _PHS_N = 2 * Hkv  # per-head deq table: K deqs then V deqs
    comptime _PCS_N = 2 * Hkv * D  # per-channel deq table: K D-vectors then V D-vectors
    comptime nblk_pt = 1  # per-token: one scale per key (mx_block == head_dim)

    var q_h = List(length=q_elems, fill=Float16(0))
    var kv16_h = List(length=kv_elems, fill=Float16(0))
    var kvI8_h = List(
        length=kv_elems, fill=UInt8(0)
    )  # int8 bytes (per-tensor scale)
    var kvMX8_h = List(
        length=kv_elems, fill=UInt8(0)
    )  # int8 bytes (per-block-32 scale)
    var o16_h = List(length=o_elems, fill=Float16(0))
    var oI8_h = List(length=o_elems, fill=Float16(0))
    var oMX8_h = List(length=o_elems, fill=Float16(0))
    var oPH_h = List(length=o_elems, fill=Float16(0))
    var oPT_h = List(length=o_elems, fill=Float16(0))
    var oPC_h = List(length=o_elems, fill=Float16(0))  # per-channel output

    # Per-head deq table [num_layers, 2, Hkv] fp16, all = INT8_SCALE so per-head
    # output == per-tensor int8 output (isolates the per-head path overhead).
    var perhead_h = List(length=num_layers * _PHS_N, fill=Float16(INT8_SCALE))

    # Per-channel deq table [num_layers, 2, Hkv, D] fp16, all = INT8_SCALE so the
    # per-channel output == per-tensor int8 output (isolates the per-channel widen
    # OVERHEAD: the 2*Hkv*D-fp16 resident DMA + a per-channel vmpy in the two-step
    # widen, vs per-tensor's fully-folded scalar deq).
    var perchan_h = List(length=num_layers * _PCS_N, fill=Float16(INT8_SCALE))

    # MXINT8 per-block scale source + full paged buffer.
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk32
    var mx_scale32_h = List(length=nblk32, fill=Float16(0))
    var mxs32_paged_h = List(length=scale_elems, fill=Float16(0))
    var mxmax = List(length=nblk32, fill=Float32(1.0e-12))

    # PER-TOKEN scale buffer (paged, _SB=1: one fp16 per key per K/V), all set to
    # INT8_SCALE so the per-token widen reproduces the per-tensor int8 output --
    # isolates the widen OVERHEAD (the perf question), reusing the kvI8 bytes.
    var pt_scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk_pt
    var pts_paged_h = List(length=pt_scale_elems, fill=Float16(INT8_SCALE))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_h[i] = Float16((rng.next_unit() - 0.5))

    # KV init: quantize a base block, then replicate (keeps kv16/kvI8/kvMX8 a
    # consistent quantized set across modes; the paged buffer's innermost dim is
    # D, so block position db = (i % D) // MX_BLOCK, exactly like decode).
    var base = kv_elems
    if base > (1 << 20):
        base = 1 << 20
    for i in range(base):
        var v = rng.next_unit() - 0.5
        kv16_h[i] = Float16(v)
        kvI8_h[i] = quant_int8(v)
        var db = (i % D) // MX_BLOCK
        var av = abs_f32(v)
        if av > mxmax[db]:
            mxmax[db] = av
    for j in range(nblk32):
        mx_scale32_h[j] = Float16(mxmax[j] / Float32(127.0))
    for i in range(scale_elems):
        mxs32_paged_h[i] = mx_scale32_h[i % nblk32]
    for i in range(base):
        var v = Float32(kv16_h[i])
        var db = (i % D) // MX_BLOCK
        kvMX8_h[i] = quant_int8_scaled(v, Float32(mx_scale32_h[db]))
    for i in range(base, kv_elems):
        kv16_h[i] = kv16_h[i - base]
        kvI8_h[i] = kvI8_h[i - base]
        kvMX8_h[i] = kvMX8_h[i - base]

    var qoff_h = List(length=batch_size + 1, fill=UInt32(0))
    qoff_h[0] = UInt32(0)
    for b in range(batch_size):
        qoff_h[b + 1] = qoff_h[b] + UInt32(q_len)
    # Pure prefill: pre-step cache length is 0 (kernel adds q_len internally).
    var clen_h = List(length=batch_size, fill=UInt32(0))
    var lut_h = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv16_d = ctx.enqueue_create_buffer[.float16](kv_elems)
    var kvI8_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var kvMX8_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var o16_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oI8_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oMX8_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oPH_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oPT_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oPC_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    var perhead_d = ctx.enqueue_create_buffer[.float16](num_layers * _PHS_N)
    var perchan_d = ctx.enqueue_create_buffer[.float16](num_layers * _PCS_N)
    var mxs32_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var pts_d = ctx.enqueue_create_buffer[.float16](pt_scale_elems)

    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(kv16_d, kv16_h)
    ctx.enqueue_copy(kvI8_d, kvI8_h)
    ctx.enqueue_copy(kvMX8_d, kvMX8_h)
    ctx.enqueue_copy(perhead_d, perhead_h)
    ctx.enqueue_copy(perchan_d, perchan_h)
    ctx.enqueue_copy(mxs32_d, mxs32_paged_h)
    ctx.enqueue_copy(pts_d, pts_paged_h)
    ctx.enqueue_copy(qoff_d, qoff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    # ---- fp16 ----
    comptime f16k = fp16_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var f16c = ctx.compile_function[f16k]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            f16c,
            q_d,
            kv16_d,
            o16_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            f16c,
            q_d,
            kv16_d,
            o16_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var f16_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(o16_h, o16_d)
    ctx.synchronize()

    # ---- int8 per-tensor ----
    comptime ik = int8_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var ic = ctx.compile_function[ik]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            ic,
            q_d,
            kvI8_d,
            oI8_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            mxs32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            ic,
            q_d,
            kvI8_d,
            oI8_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            mxs32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var i8_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oI8_h, oI8_d)
    ctx.synchronize()

    # ---- MXINT8 per-block-32 ----
    comptime mxk = mxint8_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        mx_block=MX_BLOCK,
    ]
    var mxc = ctx.compile_function[mxk]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            mxc,
            q_d,
            kvMX8_d,
            oMX8_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            mxs32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            mxc,
            q_d,
            kvMX8_d,
            oMX8_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            mxs32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var mx_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oMX8_h, oMX8_d)
    ctx.synchronize()

    # ---- PER-HEAD int8 ----
    comptime phk = perhead_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var phc = ctx.compile_function[phk]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            phc,
            q_d,
            kvI8_d,
            oPH_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            perhead_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            phc,
            q_d,
            kvI8_d,
            oPH_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            perhead_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var ph_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPH_h, oPH_d)
    ctx.synchronize()

    # ---- PER-TOKEN int8 (mx_block=D widen-multiply; see wrapper note) ----
    comptime ptk = pertoken_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var ptc = ctx.compile_function[ptk]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            ptc,
            q_d,
            kvI8_d,
            oPT_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            pts_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            ptc,
            q_d,
            kvI8_d,
            oPT_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            pts_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var pt_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPT_h, oPT_d)
    ctx.synchronize()

    # ---- PER-CHANNEL int8 (uniform INT8_SCALE D-vector deq table => output ==
    # per-tensor int8; isolates the per-channel two-step-widen overhead) ----
    comptime pck = perchan_prefill_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var pcc = ctx.compile_function[pck]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            pcc,
            q_d,
            kvI8_d,
            oPC_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            perchan_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            pcc,
            q_d,
            kvI8_d,
            oPC_d,
            qoff_d,
            clen_d,
            lut_d,
            pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            perchan_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var pc_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPC_h, oPC_d)
    ctx.synchronize()

    # ---- correctness (quantized variants vs fp16; per-head/per-token == int8) ----
    var i8_err = Float32(0.0)
    var mx_err = Float32(0.0)
    var ph_err = Float32(0.0)
    var ph_vs_i8 = Float32(0.0)
    var pt_err = Float32(0.0)
    var pt_vs_i8 = Float32(0.0)
    var pc_err = Float32(0.0)
    var pc_vs_i8 = Float32(0.0)
    var max_ref = Float32(0.0)
    for i in range(o_elems):
        var r = Float32(o16_h[i])
        var i8 = abs_f32(Float32(oI8_h[i]) - r)
        var mx = abs_f32(Float32(oMX8_h[i]) - r)
        var ph = abs_f32(Float32(oPH_h[i]) - r)
        var pv = abs_f32(Float32(oPH_h[i]) - Float32(oI8_h[i]))
        var pt = abs_f32(Float32(oPT_h[i]) - r)
        var ptv = abs_f32(Float32(oPT_h[i]) - Float32(oI8_h[i]))
        if i8 > i8_err:
            i8_err = i8
        if mx > mx_err:
            mx_err = mx
        if ph > ph_err:
            ph_err = ph
        if pv > ph_vs_i8:
            ph_vs_i8 = pv
        if pt > pt_err:
            pt_err = pt
        if ptv > pt_vs_i8:
            pt_vs_i8 = ptv
        var pc = abs_f32(Float32(oPC_h[i]) - r)
        var pcv = abs_f32(Float32(oPC_h[i]) - Float32(oI8_h[i]))
        if pc > pc_err:
            pc_err = pc
        if pcv > pc_vs_i8:
            pc_vs_i8 = pcv
        var a = abs_f32(r)
        if a > max_ref:
            max_ref = a

    print("")
    print(
        "CORRECTNESS (quantized-KV output vs fp16-KV output, ref max |o| =",
        max_ref,
        "):",
    )
    print("  int8 per-tensor max abs err =", i8_err, " rel =", i8_err / max_ref)
    print("  MXINT8 (blk=64) max abs err =", mx_err, " rel =", mx_err / max_ref)
    print("  PER-HEAD int8   max abs err =", ph_err, " rel =", ph_err / max_ref)
    print(
        "  PER-HEAD vs int8-per-tensor max abs diff =",
        ph_vs_i8,
        " (MUST be ~0 => same widen + folded scale)",
    )
    print("  PER-TOKEN int8  max abs err =", pt_err, " rel =", pt_err / max_ref)
    print(
        "  PER-TOKEN vs int8-per-tensor max abs diff =",
        pt_vs_i8,
        " (should be ~0 => crouton widen of a constant scale)",
    )
    print(
        "  PER-CHANNEL int8 max abs err =", pc_err, " rel =", pc_err / max_ref
    )
    print(
        "  PER-CHANNEL vs int8-per-tensor max abs diff =",
        pc_vs_i8,
        " (should be ~0 => two-step widen of a uniform per-channel scale)",
    )

    # tokens/sec: each launch prefills `batch_size * seq_len` query tokens.
    var f16_tps = (total_q * 1_000_000_000) // f16_ns if f16_ns > 0 else 0
    var i8_tps = (total_q * 1_000_000_000) // i8_ns if i8_ns > 0 else 0
    var mx_tps = (total_q * 1_000_000_000) // mx_ns if mx_ns > 0 else 0
    var ph_tps = (total_q * 1_000_000_000) // ph_ns if ph_ns > 0 else 0
    var pt_tps = (total_q * 1_000_000_000) // pt_ns if pt_ns > 0 else 0
    var pc_tps = (total_q * 1_000_000_000) // pc_ns if pc_ns > 0 else 0

    print("")
    print(
        "====== WALL-NS SUMMARY  D=",
        D,
        " Hkv=",
        Hkv,
        " H=",
        H,
        " batch=",
        batch_size,
        " seq_len=",
        seq_len,
        " (mean of",
        OUTER,
        "launches,",
        WARMUP,
        "warmup) ======",
    )
    print(
        "  mode            | wall ns | ratio vs fp16 (x1000, >1000 = faster) |"
        " prefill tok/sec | rel err"
    )
    print(
        "  fp16            |",
        f16_ns,
        "|         1000 (ref)         |",
        f16_tps,
        "|    -",
    )
    print(
        "  int8 per-tensor |",
        i8_ns,
        "|",
        (f16_ns * 1000) // i8_ns if i8_ns > 0 else 0,
        "|",
        i8_tps,
        "|",
        i8_err / max_ref,
    )
    print(
        "  MXINT8 (blk=64) |",
        mx_ns,
        "|",
        (f16_ns * 1000) // mx_ns if mx_ns > 0 else 0,
        "|",
        mx_tps,
        "|",
        mx_err / max_ref,
    )
    print(
        "  PER-HEAD int8   |",
        ph_ns,
        "|",
        (f16_ns * 1000) // ph_ns if ph_ns > 0 else 0,
        "|",
        ph_tps,
        "|",
        ph_err / max_ref,
    )
    print(
        "  PER-TOKEN int8  |",
        pt_ns,
        "|",
        (f16_ns * 1000) // pt_ns if pt_ns > 0 else 0,
        "|",
        pt_tps,
        "|",
        pt_err / max_ref,
    )
    print(
        "  PER-CHANNEL int8|",
        pc_ns,
        "|",
        (f16_ns * 1000) // pc_ns if pc_ns > 0 else 0,
        "|",
        pc_tps,
        "|",
        pc_err / max_ref,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv16_h^
    _ = kvI8_h^
    _ = kvMX8_h^
    _ = perhead_h^
    _ = perchan_h^
    _ = mxs32_paged_h^
    _ = pts_paged_h^
    _ = qoff_h^
    _ = clen_h^
    _ = lut_h^


def main() raises:
    with DeviceContext.qaic() as ctx:
        # int8-KV PREFILL A/B matrix, gemma4 per-device TP=4 shard (H=8).  Five
        # modes per cell: fp16 | int8 per-tensor | MXINT8 blk=64 | PER-HEAD |
        # PER-TOKEN (mx_block=D widen).  Batch sweep 1/8/16/32.
        #
        # SLIDING (D=256, Hkv=4): local_window=1024.  GLOBAL (D=512, Hkv=1): full
        # (local_window=0).  Prefill seq_len=512 across the batch sweep; a
        # seq_len=2048 batch=1 cell per shape exercises the longer-prefill regime
        # (where SLIDING's window actually clips) without the batch=32 blow-up.
        #
        # Ordered smallest->largest so a hang on a big cell still leaves every
        # smaller cell's result in the log.

        # --- SLIDING D=256 Hkv=4 seq_len=512 ---
        run_prefill_shape[
            head_dim=256,
            seq_len=512,
            n_kv_heads=4,
            batch=1,
            H=8,
            local_window=1024,
        ](ctx, UInt32(0x9D1D0501), String("SLIDING D=256 Hkv=4 H=8 b1 S=512"))
        run_prefill_shape[
            head_dim=256,
            seq_len=512,
            n_kv_heads=4,
            batch=8,
            H=8,
            local_window=1024,
        ](ctx, UInt32(0x9D1D0508), String("SLIDING D=256 Hkv=4 H=8 b8 S=512"))
        run_prefill_shape[
            head_dim=256,
            seq_len=512,
            n_kv_heads=4,
            batch=16,
            H=8,
            local_window=1024,
        ](ctx, UInt32(0x9D1D0510), String("SLIDING D=256 Hkv=4 H=8 b16 S=512"))
        run_prefill_shape[
            head_dim=256,
            seq_len=512,
            n_kv_heads=4,
            batch=32,
            H=8,
            local_window=1024,
        ](ctx, UInt32(0x9D1D0520), String("SLIDING D=256 Hkv=4 H=8 b32 S=512"))

        # --- GLOBAL D=512 Hkv=1 seq_len=512 ---
        run_prefill_shape[
            head_dim=512,
            seq_len=512,
            n_kv_heads=1,
            batch=1,
            H=8,
            local_window=0,
        ](ctx, UInt32(0x6C0B0501), String("GLOBAL D=512 Hkv=1 H=8 b1 S=512"))
        run_prefill_shape[
            head_dim=512,
            seq_len=512,
            n_kv_heads=1,
            batch=8,
            H=8,
            local_window=0,
        ](ctx, UInt32(0x6C0B0508), String("GLOBAL D=512 Hkv=1 H=8 b8 S=512"))
        run_prefill_shape[
            head_dim=512,
            seq_len=512,
            n_kv_heads=1,
            batch=16,
            H=8,
            local_window=0,
        ](ctx, UInt32(0x6C0B0510), String("GLOBAL D=512 Hkv=1 H=8 b16 S=512"))
        run_prefill_shape[
            head_dim=512,
            seq_len=512,
            n_kv_heads=1,
            batch=32,
            H=8,
            local_window=0,
        ](ctx, UInt32(0x6C0B0520), String("GLOBAL D=512 Hkv=1 H=8 b32 S=512"))

        # --- longer-prefill regime (seq_len=2048, batch=1) ---
        run_prefill_shape[
            head_dim=256,
            seq_len=2048,
            n_kv_heads=4,
            batch=1,
            H=8,
            local_window=1024,
        ](ctx, UInt32(0x9D1D2001), String("SLIDING D=256 Hkv=4 H=8 b1 S=2048"))
        run_prefill_shape[
            head_dim=512,
            seq_len=2048,
            n_kv_heads=1,
            batch=1,
            H=8,
            local_window=0,
        ](ctx, UInt32(0x6C0B2001), String("GLOBAL D=512 Hkv=1 H=8 b1 S=2048"))
