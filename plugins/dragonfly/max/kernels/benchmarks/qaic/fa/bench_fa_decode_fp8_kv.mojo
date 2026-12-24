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
# int8-KV decode A/B: fp16 KV cache vs quantized int8 KV cache (fused upcast).
# Target: dragonfly NPU.  ISOLATED standalone bench (no model / pipeline): synthetic
# gemma4-shaped inputs fed directly to the decode kernels, same session.
#
# Modes (all same-session, same seeded inputs, apples-to-apples):
#   fp16            : `fa_decode_hvx_ragged_paged`      (production, KV fp16)
#   int8 per-tensor : `fa_decode_hvx_ragged_paged_fp8` kv_is_int8=True; ONE
#                     dequant scale folded into softmax (qk_scale) + output
#                     (out_scale); NATIVE scale-free int8 widen.
#   MXINT8 blk=64   : same kernel kv_is_mxint8=True; per-`mx_block` scale that
#                     CANNOT fold -> a per-block vmpy lives in the widen.
#   PER-HEAD int8   : same kernel kv_is_perhead_int8=True; the dequant scale is
#                     CONSTANT per kv-head (invariant across tokens AND
#                     head_dim), so it folds into sf32/out_scale per head --
#                     the per-tensor fold generalized from 1 constant to Hkv
#                     constants.  Same NATIVE scale-free widen as per-tensor;
#                     the only extra work vs per-tensor is a tiny 2*Hkv-fp16 DMA
#                     at kernel start + one VTCM scalar read per head-group.
#
# The PER-HEAD run reuses the SAME per-tensor int8 codes + a resident
# perhead_scale table filled with the per-tensor scale, so its output is
# BIT-IDENTICAL to per-tensor int8 -- the A/B isolates the per-head path's
# *overhead* (extra DMA + per-head scalar reads), which is the question:
# does per-head keep the per-tensor decode win?  Accuracy of the real
# (distinct-per-head) scales is validated by gemma4_full_model, not here.
#
# The on-device PCYCLE counter is unreliable on this HEAD (~2e18); HOST WALL-NS
# (perf_counter_ns over OUTER launches after WARMUP) is the reported metric.
# ===----------------------------------------------------------------------=== #

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
    TS_SLOTS_PER_CORE,
    TILE_TS_SLOTS_PER_CORE,
    MAX_PROFILED_TILES,
    TILE_TS_STAMPS as TILE_TS_STAMPS_F16,
)
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    MAX_PROFILED_TILES as MAX_PROFILED_TILES_FP8,
)
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged_quantised import (
    fa_decode_hvx_ragged_paged_fp8,
    DEQ_TABLE_HWORDS,
    TILE_TS_SLOTS_PER_CORE_QUANT as TILE_TS_SLOTS_FP8,
)
from builtin_kernels.qaic.rope_split_store import _MXINT8_BLOCK
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from std.sys import argv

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


def _gen_mxint8_kv[
    D: Int, mx_block: Int
](
    kv16_h: ImmPointer[Float16, _],
    kv_elems: Int,
    base: Int,
    num_blocks: Int,
    Hkv: Int,
    page_size: Int,
    num_layers: Int,
    kv8_out: MutPointer[UInt8, _],
    scale_paged_out: MutPointer[Float16, _],
):
    # Same per-block-absmax quantization as the inline blk=64 setup below,
    # generalized to any `mx_block` dividing `D`. `scale_paged_out` MUST be
    # sized `num_blocks*2*num_layers*page_size*Hkv*(D//mx_block)` -- the
    # kernel's own paged scale stride is `D // mx_block`, so an under-sized
    # buffer (e.g. sized for a different block) reads OOB at depth.
    comptime nblk = D // mx_block
    var mxmax = List(length=nblk, fill=Float32(1.0e-12))
    for i in range(base):
        var v = Float32(kv16_h.unsafe_offset(i)[])
        var db = (i % D) // mx_block
        var av = abs_f32(v)
        if av > mxmax[db]:
            mxmax[db] = av
    var mx_scale_h = List(
        length=nblk,
        fill_with=lambda (j: Int) {imm} -> Float16: Float16(
            mxmax[j] / Float32(127.0)
        ),
    )
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk
    for i in range(scale_elems):
        scale_paged_out.unsafe_offset(i)[] = mx_scale_h[i % nblk]
    for i in range(base):
        var v = Float32(kv16_h.unsafe_offset(i)[])
        var db = (i % D) // mx_block
        kv8_out.unsafe_offset(i)[] = quant_int8_scaled(
            v, Float32(mx_scale_h[db])
        )
    for i in range(base, kv_elems):
        kv8_out.unsafe_offset(i)[] = kv8_out.unsafe_offset(i - base)[]


# ===----------------------------------------------------------------------=== #
# Kernel wrappers (instrumented) for compile_function.
# ===----------------------------------------------------------------------=== #


def fp16_kernel[
    num_cores: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int, page_size: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        instrumented=True,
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
        ts_buf,
        tile_ts_buf,
    )


def int8_kernel[
    num_cores: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int, page_size: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    k_scale: Float32,
    v_scale: Float32,
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    # kv_is_int8=True: NATIVE int8 widen; the per-tensor KV dequant scales fold
    # into softmax (k_scale) and output (v_scale). deq_table unused (dummy arg).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        kv_is_int8=True,
        instrumented=True,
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
        deq_table,
        qk_scale=k_scale,
        out_scale=v_scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


def mxint8_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    mx_block: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    mx_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    # MXINT8 per-block (kv_is_mxint8=True): int8 NATIVE widen then a per-`mx_block`
    # scale multiply (one vmpy per 64-lane vector); the scale CANNOT be folded
    # (varies per block), so the whole dequant lives in the widen. packed_qk
    # stays at its default (True). deq_table unused (dummy arg).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        kv_is_mxint8=True,
        mx_block=mx_block,
        instrumented=True,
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
        deq_table,
        mx_scale=mx_scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


def perhead_int8_kernel[
    num_cores: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int, page_size: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    perhead_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    # PER-HEAD int8 (kv_is_perhead_int8=True): NATIVE scale-free int8 widen (same
    # as per-tensor); the per-head deqs from `perhead_scale` ([num_layers,2,Hkv]
    # fp16, K deqs then V deqs) fold into sf32/out_scale per head-group.
    # qk_scale/out_scale stay 1.0 (the fold happens via the table). deq_table
    # unused (dummy arg).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        kv_is_perhead_int8=True,
        instrumented=True,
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
        deq_table,
        perhead_scale=perhead_scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


def perchan_int8_kernel[
    num_cores: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int, page_size: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    perchan_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    # PER-CHANNEL int8 (kv_is_perchan_int8=True): NATIVE scale-free int8 widen
    # then a per-head_dim-CHANNEL `vmpy.hf.hf` by this kv-head's FROZEN deq
    # D-vector (from `perchan_scale`, laid out [num_layers, 2, Hkv, head_dim],
    # K deqs then V deqs).  The per-channel scale CANNOT fold into sf32/out_scale
    # (it varies per channel), so it is applied in the widen (contiguous D-vector
    # => plain scale loads, NO vror/vdelta broadcast tree).  qk_scale/out_scale
    # stay 1.0.  deq_table unused (dummy arg).  Reuses the `perhead_scale` kernel
    # operand (same front, D-vector/head instead of scalar/head).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        kv_is_perchan_int8=True,
        instrumented=True,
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
        deq_table,
        perhead_scale=perchan_scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


def pertoken_int8_kernel[
    num_cores: Int, n_heads: Int, n_kv_heads: Int, head_dim: Int, page_size: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    pt_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    # PER-TOKEN int8 (kv_is_pertoken_int8=True): NATIVE scale-free int8 widen
    # (same as per-tensor); the per-(token, kv-head) deqs stream through the same
    # paged ring as MXINT8 (`pt_scale`, _SB==1) and fold per key into the QK
    # score column (before the softmax max) and the PV probability column (before
    # PV, leaving the denominator unscaled).  qk_scale/out_scale stay 1.0.
    # deq_table unused (dummy arg).
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        kv_is_pertoken_int8=True,
        instrumented=True,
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
        deq_table,
        mx_scale=pt_scale,
        ts_buf=ts_buf,
        tile_ts_buf=tile_ts_buf,
    )


# ===----------------------------------------------------------------------=== #
# Per-tile breakdown printers (avg across cores).
# ===----------------------------------------------------------------------=== #


def _print_tiles(
    name: String,
    tile_ts: ImmPointer[UInt64, _],
    num_tiles: Int,
) raises:
    # fp16 kernel: 4 slots/tile (entry, after DMA, after QK, after softmax+PV).
    print("  -- ", name, "per-tile (avg across the ACTIVE NSPs):")
    print("   tile | nsp | dma_wait | QK | soft+PV | tail | total")
    for t in range(num_tiles):
        var sw: Int = 0
        var sq: Int = 0
        var sp: Int = 0
        var st: Int = 0
        # Only cores that reached the tile loop wrote stamps. At n_heads <
        # num_cores the high cores early-return at `h_start >= n_heads`, so
        # dividing by NUM_CORES understates every figure by num_cores/active.
        var nc: Int = 0
        for c in range(NUM_CORES):
            var base = c * TILE_TS_SLOTS_PER_CORE
            var s0 = tile_ts.unsafe_offset(base + t * TILE_TS_STAMPS_F16 + 0)[]
            if s0 == 0:
                continue
            nc += 1
            var s1 = tile_ts.unsafe_offset(base + t * TILE_TS_STAMPS_F16 + 1)[]
            var s2 = tile_ts.unsafe_offset(base + t * TILE_TS_STAMPS_F16 + 2)[]
            var s3 = tile_ts.unsafe_offset(base + t * TILE_TS_STAMPS_F16 + 3)[]
            var nxt: UInt64 = s3
            if t + 1 < num_tiles:
                nxt = tile_ts.unsafe_offset(
                    base + (t + 1) * TILE_TS_STAMPS_F16 + 0
                )[]
            sw += Int(s1 - s0)
            sq += Int(s2 - s1)
            sp += Int(s3 - s2)
            st += Int(nxt - s3)
        if nc == 0:
            nc = 1
        print(
            "    ",
            t,
            " |",
            nc,
            "|",
            sw // nc,
            "|",
            sq // nc,
            "|",
            sp // nc,
            "|",
            st // nc,
            "|",
            (sw + sq + sp + st) // nc,
        )


def _print_tiles_fp8(
    name: String,
    tile_ts: ImmPointer[UInt64, _],
    num_tiles: Int,
) raises:
    # fp8/int8/mxint8/perhead kernel: 7 slots/tile (dma | convert(widen) | QK |
    # corr | soft | PV | tail).
    print("  -- ", name, "per-tile (avg across the ACTIVE NSPs), gi==0:")
    print(
        "   tile | nsp | dma_wait | widen | QK | corr | softmax | PV | tail |"
        " total"
    )
    for t in range(num_tiles):
        var sw: Int = 0
        var sv: Int = 0
        var sq: Int = 0
        var sco: Int = 0
        var ss: Int = 0
        var spv: Int = 0
        var st: Int = 0
        # See `_print_tiles`: inactive cores write nothing, so the divisor must
        # be the active-core count, not NUM_CORES.
        var nc: Int = 0
        for c in range(NUM_CORES):
            var base = c * TILE_TS_SLOTS_FP8
            var s0 = tile_ts.unsafe_offset(base + t * 7 + 0)[]
            if s0 == 0:
                continue
            nc += 1
            var s1 = tile_ts.unsafe_offset(base + t * 7 + 1)[]
            var s2 = tile_ts.unsafe_offset(base + t * 7 + 2)[]
            var s3 = tile_ts.unsafe_offset(base + t * 7 + 3)[]
            var s4 = tile_ts.unsafe_offset(base + t * 7 + 4)[]
            var s5 = tile_ts.unsafe_offset(base + t * 7 + 5)[]
            var s6 = tile_ts.unsafe_offset(base + t * 7 + 6)[]
            var nxt: UInt64 = s6
            if t + 1 < num_tiles:
                nxt = tile_ts.unsafe_offset(base + (t + 1) * 7 + 0)[]
            sw += Int(s1 - s0)
            sv += Int(s2 - s1)
            sq += Int(s3 - s2)
            sco += Int(s4 - s3)
            ss += Int(s5 - s4)
            spv += Int(s6 - s5)
            st += Int(nxt - s6)
        if nc == 0:
            nc = 1
        print(
            "    ",
            t,
            " |",
            nc,
            "|",
            sw // nc,
            "|",
            sv // nc,
            "|",
            sq // nc,
            "|",
            sco // nc,
            "|",
            ss // nc,
            "|",
            spv // nc,
            "|",
            st // nc,
            "|",
            (sw + sv + sq + sco + ss + spv + st) // nc,
        )


def _convert_cost(tile_ts: ImmPointer[UInt64, _], tile_idx: Int) -> Int:
    # Per-tile widen phase (slot 2 - slot 1) for a 7-slot tile, avg across NSPs.
    var s: Int = 0
    var nc: Int = 0
    for c in range(NUM_CORES):
        var base = c * TILE_TS_SLOTS_FP8
        if tile_ts.unsafe_offset(base + tile_idx * 7 + 0)[] == 0:
            continue
        nc += 1
        s += Int(
            tile_ts.unsafe_offset(base + tile_idx * 7 + 2)[]
            - tile_ts.unsafe_offset(base + tile_idx * 7 + 1)[]
        )
    if nc == 0:
        nc = 1
    return s // nc


# ===----------------------------------------------------------------------=== #
# Paired, interleaved A/B of the ACROSS-HEADS kv slice on the int8 kernel.
#
# Three arms in ONE binary, so no rebuild ever separates them and no DVFS drift
# between processes can be mistaken for the effect:
#   arm 0  slice OFF -- one core per head, half the part idle (the frozen
#          baseline, and the reference the numeric check is taken against)
#   arm 1  slice ON  -- every core a distinct kv slice x ALL heads, reduced
#          over the cores by a binary tree
#   arm 2  identical to arm 0 -- the NULL CONTROL. Any arm-0-vs-arm-2 gap at a
#          depth is that depth's noise floor, and a real effect has to clear it.
# Arm order rotates every rep so each arm spends equal time in every slot of the
# round. Samples are printed raw; median / IQR / sign test are reduced offline.
# ===----------------------------------------------------------------------=== #

comptime SLICE_ARMS = 3
comptime SLICE_OUTER = 10
comptime SLICE_REPS = 12
comptime N_SLICE_DEPTHS = 7
comptime MAX_KV_SLICE = 32800


def slice_depth_at(i: Int) -> Int:
    """Depth table: two below the `num_cores`-tile gate, then the deep rows."""
    if i == 0:
        return 136
    if i == 1:
        return 1000
    if i == 2:
        return 2048
    if i == 3:
        return 4096
    if i == 4:
        return 8192
    if i == 5:
        return 16384
    return 32800


def mxint8_ab_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    mx_block: Int,
    kv_slice_across_heads: Bool,
    local_window: Int,
    pv_fmac: Bool = True,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    mx_scale: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """`mxint8_kernel` with the slice flag exposed and NO instrumentation.

    The cycle-counter stores the instrumented wrapper adds sit inside the tile
    loop, so they dilute exactly the term this lever removes; the A/B arms are
    built without them.
    """
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_fp8[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_is_mxint8=True,
        mx_block=mx_block,
        kv_slice_across_heads=kv_slice_across_heads,
        pv_fmac=pv_fmac,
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
        deq_table,
        mx_scale=mx_scale,
    )


def sweep_slice_i8_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    mx_block: Int = 128,
    local_window: Int = 0,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime nblk = D // mx_block
    var num_layers = 1
    var max_pages_per_seq = ceildiv(MAX_KV_SLICE, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk
    var o_elems = batch_size * H * D

    # Only the first `base` elements are drawn; `_gen_mxint8_kv` tiles the
    # quantized bytes over the rest. Every PHYSICAL page stays distinct, which
    # is the part that matters for transfer cost, while a per-element RNG over
    # 268M elements would cost minutes of pure fill.
    var base = page_size * Hkv * D * 2
    if base > kv_elems:
        base = kv_elems

    var q_h = List(length=q_elems, fill=Float16(0))
    var kv16_h = List(length=base, fill=Float16(0))
    var kv8_h = List(length=kv_elems, fill=UInt8(0))
    var mxs_h = List(length=scale_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_h[i] = Float16((rng.next_unit() - 0.5))
    for i in range(base):
        kv16_h[i] = Float16((rng.next_unit() - 0.5))
    _gen_mxint8_kv[D=D, mx_block=mx_block](
        kv16_h.unsafe_ptr(),
        kv_elems,
        base,
        num_blocks,
        Hkv,
        page_size,
        num_layers,
        kv8_h.unsafe_ptr(),
        mxs_h.unsafe_ptr(),
    )

    var qoff_h = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var clen_h = List(length=batch_size, fill=UInt32(0))
    var lut_h = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    var o_h = List(length=o_elems, fill=Float16(0))
    var oref_h = List(length=o_elems, fill=Float16(0))

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var mxs_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var deq_d = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    var qoff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(kv_d, kv8_h)
    ctx.enqueue_copy(mxs_d, mxs_h)
    ctx.enqueue_copy(qoff_d, qoff_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    comptime fn_off = mxint8_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        kv_slice_across_heads=False,
        local_window=local_window,
    ]
    comptime fn_on = mxint8_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        kv_slice_across_heads=True,
        local_window=local_window,
    ]
    var c_off = ctx.compile_function[fn_off]()
    var c_on = ctx.compile_function[fn_on]()
    var c_null = ctx.compile_function[fn_off]()

    print("")
    print("== SLICE-I8 A/B ", label, " b=", batch_size, " D=", D, " Hkv=", Hkv)
    print(
        "   arms: 0=slice_off 1=slice_ON 2=null(off)  REPS=",
        SLICE_REPS,
        " OUTER=",
        SLICE_OUTER,
        " mx_block=",
        mx_block,
    )

    for di in range(N_SLICE_DEPTHS):
        var kv = slice_depth_at(di)
        for b in range(batch_size):
            clen_h[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_d, clen_h)
        ctx.synchronize()

        # ---- Numeric gate: slice ON vs the frozen slice-OFF baseline, and the
        # null arm against the same baseline (which must be exactly zero). ----
        for arm in range(SLICE_ARMS):
            # Arms 0 and 2 share a compiled-function TYPE (both from `fn_off`),
            # so they can share a branch; arm 1's type differs because the flag
            # is a comptime parameter.
            if arm == 1:
                ctx.enqueue_function(
                    c_on,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            else:
                ctx.enqueue_function(
                    c_off if arm == 0 else c_null,
                    q_d,
                    kv_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            ctx.synchronize()
            if arm == 0:
                ctx.enqueue_copy(oref_h, o_d)
                ctx.synchronize()
            else:
                ctx.enqueue_copy(o_h, o_d)
                ctx.synchronize()
                var err = Float32(0.0)
                var mag = Float32(0.0)
                for i in range(o_elems):
                    var r = Float32(oref_h[i])
                    var d = abs_f32(Float32(o_h[i]) - r)
                    if d > err:
                        err = d
                    var a = abs_f32(r)
                    if a > mag:
                        mag = a
                print(
                    "ERR ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " max_abs_err=",
                    err,
                    " ref_max=",
                    mag,
                )

        for rep in range(SLICE_REPS):
            for slot in range(SLICE_ARMS):
                var arm = (slot + rep) % SLICE_ARMS
                var t0: Int = 0
                if arm == 1:
                    ctx.enqueue_function(
                        c_on,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(SLICE_OUTER):
                        ctx.enqueue_function(
                            c_on,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                else:
                    ctx.enqueue_function(
                        c_off if arm == 0 else c_null,
                        q_d,
                        kv_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(SLICE_OUTER):
                        ctx.enqueue_function(
                            c_off if arm == 0 else c_null,
                            q_d,
                            kv_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                ctx.synchronize()
                var ns = (Int(perf_counter_ns()) - t0) // SLICE_OUTER
                print(
                    "SAMPLE ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " rep=",
                    rep,
                    " ns=",
                    ns,
                )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv8_h^
    _ = mxs_h^
    _ = qoff_h^
    _ = clen_h^
    _ = lut_h^


# ===----------------------------------------------------------------------=== #
# KV-DTYPE A/B: fp16 KV vs MXINT8 KV, paired and interleaved in ONE binary.
#
# `run_shape` below already prints an fp16 row and an MXINT8 row, but it times
# each mode in its own block of OUTER launches, so the two numbers are minutes
# apart and NSP DVFS drifts between them -- adequate for a large gap,
# useless for a few-percent one. This sweep runs the
# same two modes as rotating arms of ONE interleave with an identical-binary
# fp16 null control in the same rotation, so a percent-level dtype gap is
# resolvable.
#
#   arm 0  fp16 KV   (`fa_decode_hvx_ragged_paged`)
#   arm 1  MXINT8 KV (`fa_decode_hvx_ragged_paged_fp8`, kv_is_mxint8, blk=128)
#   arm 2  identical to arm 0 -- the NULL CONTROL
#
# Both arms take the production comptime defaults (sliding-window tile bound,
# across-heads kv slice, `po_seed_variant=3`), so the ratio is the shipped
# configuration's rather than a lab one. The int8 bytes are a per-block-absmax
# quantization of the SAME fp16 cache arm 0 reads, so the gate's `max_abs_err`
# is the real quantization error, not an artifact of two independent fills.
# Emits `DTSAMPLE` lines; reduce offline (median + IQR + paired sign test).
# ===----------------------------------------------------------------------=== #

comptime DT_ARMS = 5
comptime DT_OUTER = 10
comptime DT_REPS = 15


def fp16_ab_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    kv_slice_across_heads: Bool,
    po_seed_variant: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    """`fp16_kernel` without the instrumentation, for the dtype A/B arms.

    The cycle-counter stores the instrumented wrapper adds sit inside the tile
    loop, which is where the two dtypes differ most, so they would dilute the
    very term under measurement.
    """
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_slice_across_heads=kv_slice_across_heads,
        po_seed_variant=po_seed_variant,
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
    )


def sweep_dtype_ab[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    mx_block: Int = _MXINT8_BLOCK,
    local_window: Int = 0,
    # Production default. Set False to hold BOTH arms on the pre-split work
    # partition: the split divides the shared per-tile term by the core count
    # and the per-head term only by two, so it pays the two dtypes very
    # differently and is the control that says whether a dtype gap is the
    # format's or the partition's.
    kv_slice_across_heads: Bool = True,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime nblk = D // mx_block
    var num_layers = 1
    var max_pages_per_seq = ceildiv(MAX_KV_SLICE, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var q_elems = batch_size * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk
    var o_elems = batch_size * H * D

    # `base` is the drawn prefix; both the fp16 and the int8 cache tile it over
    # the rest, so element `i` of one is the quantization of element `i` of the
    # other at every depth.
    var base = page_size * Hkv * D * 2
    if base > kv_elems:
        base = kv_elems

    var q_h = List(length=q_elems, fill=Float16(0))
    var kv16_h = List(length=kv_elems, fill=Float16(0))
    var kv8_h = List(length=kv_elems, fill=UInt8(0))
    var mxs_h = List(length=scale_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_h[i] = Float16((rng.next_unit() - 0.5))
    for i in range(base):
        kv16_h[i] = Float16((rng.next_unit() - 0.5))
    _gen_mxint8_kv[D=D, mx_block=mx_block](
        kv16_h.unsafe_ptr(),
        kv_elems,
        base,
        num_blocks,
        Hkv,
        page_size,
        num_layers,
        kv8_h.unsafe_ptr(),
        mxs_h.unsafe_ptr(),
    )
    for i in range(base, kv_elems):
        kv16_h[i] = kv16_h[i - base]

    var qoff_h = List(
        length=batch_size + 1, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )
    var clen_h = List(length=batch_size, fill=UInt32(0))
    var lut_h = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    var o_h = List(length=o_elems, fill=Float16(0))
    var oref_h = List(length=o_elems, fill=Float16(0))

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv16_d = ctx.enqueue_create_buffer[.float16](kv_elems)
    var kv8_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var mxs_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var o_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var deq_d = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    var qoff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(kv16_d, kv16_h)
    ctx.enqueue_copy(kv8_d, kv8_h)
    ctx.enqueue_copy(mxs_d, mxs_h)
    ctx.enqueue_copy(qoff_d, qoff_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    comptime fn_f16 = fp16_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        kv_slice_across_heads=kv_slice_across_heads,
        # Pinned, not defaulted: arm 0 is the PRE-change fp16 behaviour so the
        # arm-0-vs-arm-3 comparison stays reproducible after the kernel's
        # default moved to 3.
        po_seed_variant=0,
    ]
    comptime fn_i8 = mxint8_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        kv_slice_across_heads=kv_slice_across_heads,
        local_window=local_window,
    ]
    # Arm 3: the fp16 control with the quantised twin's PV-accumulator seeding
    # (`po_seed_variant=3`). Arm 0 is the shipped fp16 kernel, which hard-wires
    # variant 0, so an arm-0-vs-arm-1 dtype comparison also carries a
    # seeding-arm difference. Without this arm that confound is invisible and
    # any int8 win at depth could be arm 0's spilled accumulator rather than
    # the format. Bit-identical to arm 0 by construction, so the numeric gate
    # below must read `max_abs_err` exactly 0.0 for it.
    comptime fn_f16v3 = fp16_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        kv_slice_across_heads=kv_slice_across_heads,
        po_seed_variant=3,
    ]
    # Arm 4: the PRE-port quantised arm (`pv_fmac=False`, the nine-op fp32 PV
    # accumulate this path used to ship). Kept so the arm-4-to-arm-1 delta
    # stays visible and the deficit attributable to un-ported work can be
    # separated from the format's own cost.
    comptime fn_i8_nofmac = mxint8_ab_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=mx_block,
        kv_slice_across_heads=kv_slice_across_heads,
        local_window=local_window,
        pv_fmac=False,
    ]
    var c_f16 = ctx.compile_function[fn_f16]()
    var c_i8_nofmac = ctx.compile_function[fn_i8_nofmac]()
    var c_f16v3 = ctx.compile_function[fn_f16v3]()
    var c_i8 = ctx.compile_function[fn_i8]()
    # Arm 2 reuses arm 0's compiled function: a second identical compile buys
    # nothing against the device's kernel-offload budget and the arm is still a
    # genuine noise floor -- identical code in a different rotation slot.
    var c_null = c_f16

    print("")
    print("== DTYPE A/B ", label, " b=", batch_size, " D=", D, " Hkv=", Hkv)
    print(
        (
            "   arms: 0=fp16(v0) 1=MXINT8 2=null 3=fp16(v3) 4=MXINT8-no-fmac "
            " REPS="
        ),
        DT_REPS,
        " OUTER=",
        DT_OUTER,
        " mx_block=",
        mx_block,
    )

    for di in range(N_SLICE_DEPTHS):
        var kv = slice_depth_at(di)
        for b in range(batch_size):
            clen_h[b] = UInt32(kv - 1)
        ctx.enqueue_copy(clen_d, clen_h)
        ctx.synchronize()

        # ---- Numeric gate. Arm 1 against the fp16 reference is the real
        # quantization error (a few 1e-3 of |o|max, NOT zero); arm 2 against it
        # must be exactly zero or the interleave itself is unsound. ----
        for arm in range(DT_ARMS):
            if arm == 1:
                ctx.enqueue_function(
                    c_i8,
                    q_d,
                    kv8_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            elif arm == 4:
                ctx.enqueue_function(
                    c_i8_nofmac,
                    q_d,
                    kv8_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    deq_d,
                    mxs_d,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            elif arm == 3:
                ctx.enqueue_function(
                    c_f16v3,
                    q_d,
                    kv16_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            else:
                ctx.enqueue_function(
                    c_f16 if arm == 0 else c_null,
                    q_d,
                    kv16_d,
                    o_d,
                    qoff_d,
                    clen_d,
                    lut_d,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(0x1F),
                )
            ctx.synchronize()
            if arm == 0:
                ctx.enqueue_copy(oref_h, o_d)
                ctx.synchronize()
            else:
                ctx.enqueue_copy(o_h, o_d)
                ctx.synchronize()
                var err = Float32(0.0)
                var mag = Float32(0.0)
                for i in range(o_elems):
                    var r = Float32(oref_h[i])
                    var d = abs_f32(Float32(o_h[i]) - r)
                    if d > err:
                        err = d
                    var a = abs_f32(r)
                    if a > mag:
                        mag = a
                print(
                    "DTERR ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " max_abs_err=",
                    err,
                    " ref_max=",
                    mag,
                )

        for rep in range(DT_REPS):
            for slot in range(DT_ARMS):
                var arm = (slot + rep) % DT_ARMS
                var t0: Int = 0
                if arm == 1:
                    ctx.enqueue_function(
                        c_i8,
                        q_d,
                        kv8_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(DT_OUTER):
                        ctx.enqueue_function(
                            c_i8,
                            q_d,
                            kv8_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                elif arm == 4:
                    ctx.enqueue_function(
                        c_i8_nofmac,
                        q_d,
                        kv8_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        deq_d,
                        mxs_d,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(DT_OUTER):
                        ctx.enqueue_function(
                            c_i8_nofmac,
                            q_d,
                            kv8_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            deq_d,
                            mxs_d,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                elif arm == 3:
                    ctx.enqueue_function(
                        c_f16v3,
                        q_d,
                        kv16_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(DT_OUTER):
                        ctx.enqueue_function(
                            c_f16v3,
                            q_d,
                            kv16_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                else:
                    ctx.enqueue_function(
                        c_f16 if arm == 0 else c_null,
                        q_d,
                        kv16_d,
                        o_d,
                        qoff_d,
                        clen_d,
                        lut_d,
                        max_pages_per_seq,
                        num_layers,
                        UInt32(0),
                        batch_size,
                        grid_dim=Dim(num_cores),
                        block_dim=Dim(0x1F),
                    )
                    ctx.synchronize()
                    t0 = Int(perf_counter_ns())
                    for _ in range(DT_OUTER):
                        ctx.enqueue_function(
                            c_f16 if arm == 0 else c_null,
                            q_d,
                            kv16_d,
                            o_d,
                            qoff_d,
                            clen_d,
                            lut_d,
                            max_pages_per_seq,
                            num_layers,
                            UInt32(0),
                            batch_size,
                            grid_dim=Dim(num_cores),
                            block_dim=Dim(0x1F),
                        )
                ctx.synchronize()
                var ns = (Int(perf_counter_ns()) - t0) // DT_OUTER
                print(
                    "DTSAMPLE ",
                    label,
                    " b=",
                    batch_size,
                    " kv=",
                    kv,
                    " arm=",
                    arm,
                    " rep=",
                    rep,
                    " ns=",
                    ns,
                )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv16_h^
    _ = kv8_h^
    _ = mxs_h^
    _ = qoff_h^
    _ = clen_h^
    _ = lut_h^


# ===----------------------------------------------------------------------=== #
# Driver.
# ===----------------------------------------------------------------------=== #


def run_shape[
    head_dim: Int,
    cache_len: Int,
    n_kv_heads: Int,
    batch: Int = 1,
    H: Int = 32,
](ctx: DeviceContext, seed: UInt32, label: String) raises:
    comptime num_cores = NUM_CORES
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime page_size = 128
    comptime batch_size = batch
    var q_len = 1
    var num_layers = 1
    var max_pages_per_seq = ceildiv(cache_len, page_size)
    var num_blocks = max_pages_per_seq * batch_size
    var num_tiles = (cache_len + 127) // 128

    var total_q = q_len * batch_size
    var q_elems = total_q * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = total_q * H * D
    var ts_elems = num_cores * TS_SLOTS_PER_CORE
    var tile_ts_elems = num_cores * TILE_TS_SLOTS_PER_CORE
    var tile_ts_elems_fp8 = num_cores * TILE_TS_SLOTS_FP8

    print("")
    print("############################################################")
    print(
        "## DECODE int8-KV vs fp16  D=",
        D,
        " Hkv=",
        Hkv,
        " H=",
        H,
        " batch=",
        batch_size,
        " cache=",
        cache_len,
        " tiles=",
        num_tiles,
        " --",
        label,
    )
    print("############################################################")

    comptime nblk32 = D // MX_BLOCK
    comptime _PHS_N = 2 * Hkv  # per-head deq table: K deqs then V deqs
    comptime _PCS_N = 2 * Hkv * D  # per-channel deq table: K D-vectors then V D-vectors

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

    # Dummy deq table (required kernel arg; unused by int8 / mxint8 / perhead).
    var deq_dummy = List(length=DEQ_TABLE_HWORDS, fill=Float16(0))

    # Per-head deq table [num_layers, 2, Hkv] fp16, all = INT8_SCALE so per-head
    # output == per-tensor int8 output (isolates the per-head path overhead).
    var perhead_h = List(length=num_layers * _PHS_N, fill=Float16(INT8_SCALE))

    # Per-channel deq table [num_layers, 2, Hkv, D] fp16, all = INT8_SCALE so the
    # per-channel output == per-tensor int8 output (isolates the per-channel widen
    # OVERHEAD: the extra 2*Hkv*D-fp16 resident DMA + the per-channel vmpy in the
    # widen, vs per-tensor's fully-folded scale).  Real distinct-per-channel scale
    # accuracy is validated by gemma4, not here.
    var perchan_h = List(length=num_layers * _PCS_N, fill=Float16(INT8_SCALE))

    # MXINT8 per-block scale source + full paged buffer.
    var scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk32
    var mx_scale32_h = List(length=nblk32, fill=Float16(0))
    var mxs32_paged_h = List(length=scale_elems, fill=Float16(0))
    var mxmax = List(length=nblk32, fill=Float32(1.0e-12))

    # PER-TOKEN scale buffer (paged, _SB=1: one fp16 per key per K/V), all set to
    # INT8_SCALE so the per-token fold reproduces the per-tensor int8 output
    # bit-for-bit (reuses the kvI8 bytes) -- isolates the per-key fold OVERHEAD,
    # which is the perf question ("does the per-key fold beat per-block?").
    comptime nblk_pt = 1
    var pt_scale_elems = num_blocks * 2 * num_layers * page_size * Hkv * nblk_pt
    var pts_paged_h = List(length=pt_scale_elems, fill=Float16(INT8_SCALE))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_h[i] = Float16((rng.next_unit() - 0.5))

    # KV init: quantize a base block, then replicate (keeps kv16/kvI8/kvMX8 a
    # consistent quantized set; random KV makes replication representative).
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

    # MXINT8 blk=32 and blk=128 (same base fp16 reference data, own per-block
    # scale + own quantized bytes -- generated via _gen_mxint8_kv).
    comptime nblk_b32 = D // 32
    comptime nblk_b128 = D // 128
    var scale_elems_b32 = (
        num_blocks * 2 * num_layers * page_size * Hkv * nblk_b32
    )
    var scale_elems_b128 = (
        num_blocks * 2 * num_layers * page_size * Hkv * nblk_b128
    )
    var kvMX_b32_h = List(length=kv_elems, fill=UInt8(0))
    var kvMX_b128_h = List(length=kv_elems, fill=UInt8(0))
    var mxs_b32_paged_h = List(length=scale_elems_b32, fill=Float16(0))
    var mxs_b128_paged_h = List(length=scale_elems_b128, fill=Float16(0))
    _gen_mxint8_kv[D=D, mx_block=32](
        kv16_h.unsafe_ptr(),
        kv_elems,
        base,
        num_blocks,
        Hkv,
        page_size,
        num_layers,
        kvMX_b32_h.unsafe_ptr(),
        mxs_b32_paged_h.unsafe_ptr(),
    )
    _gen_mxint8_kv[D=D, mx_block=128](
        kv16_h.unsafe_ptr(),
        kv_elems,
        base,
        num_blocks,
        Hkv,
        page_size,
        num_layers,
        kvMX_b128_h.unsafe_ptr(),
        mxs_b128_paged_h.unsafe_ptr(),
    )

    var oMXb32_h = List(length=o_elems, fill=Float16(0))
    var oMXb128_h = List(length=o_elems, fill=Float16(0))

    var qoff_h = List(length=batch_size + 1, fill=UInt32(0))
    qoff_h[0] = UInt32(0)
    for b in range(batch_size):
        qoff_h[b + 1] = qoff_h[b] + UInt32(q_len)
    var clen_h = List(length=batch_size, fill=UInt32(cache_len - q_len))
    var lut_h = List(
        length=batch_size * max_pages_per_seq,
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
    var lut_d = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    var ts16_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsI8_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsMX_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsPH_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsPT_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsPC_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tile16_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems)
    var tileI8_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var tileMX_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var tilePH_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var tilePT_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var tilePC_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var deq_d = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    var perhead_d = ctx.enqueue_create_buffer[.float16](num_layers * _PHS_N)
    var perchan_d = ctx.enqueue_create_buffer[.float16](num_layers * _PCS_N)
    var mxs32_d = ctx.enqueue_create_buffer[.float16](scale_elems)
    var pts_d = ctx.enqueue_create_buffer[.float16](pt_scale_elems)
    var kvMX_b32_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var kvMX_b128_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var mxs_b32_d = ctx.enqueue_create_buffer[.float16](scale_elems_b32)
    var mxs_b128_d = ctx.enqueue_create_buffer[.float16](scale_elems_b128)
    var oMXb32_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var oMXb128_d = ctx.enqueue_create_buffer[.float16](o_elems)
    var tsMXb32_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tsMXb128_d = ctx.enqueue_create_buffer[.uint64](ts_elems)
    var tileMXb32_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)
    var tileMXb128_d = ctx.enqueue_create_buffer[.uint64](tile_ts_elems_fp8)

    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(kv16_d, kv16_h)
    ctx.enqueue_copy(kvI8_d, kvI8_h)
    ctx.enqueue_copy(kvMX8_d, kvMX8_h)
    ctx.enqueue_copy(kvMX_b32_d, kvMX_b32_h)
    ctx.enqueue_copy(kvMX_b128_d, kvMX_b128_h)
    ctx.enqueue_copy(deq_d, deq_dummy)
    ctx.enqueue_copy(perhead_d, perhead_h)
    ctx.enqueue_copy(perchan_d, perchan_h)
    ctx.enqueue_copy(mxs32_d, mxs32_paged_h)
    ctx.enqueue_copy(mxs_b32_d, mxs_b32_paged_h)
    ctx.enqueue_copy(mxs_b128_d, mxs_b128_paged_h)
    ctx.enqueue_copy(pts_d, pts_paged_h)
    ctx.enqueue_copy(qoff_d, qoff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)

    # Zero the per-tile stamp buffers. `enqueue_create_buffer` does not clear,
    # and the cores that early-return at `h_start >= n_heads` never write their
    # slots -- so without this the "did this core run" test below reads stale
    # device memory and the active-core divisor (and `_convert_cost`) go wrong.
    var ztile16_h = List(length=tile_ts_elems, fill=UInt64(0))
    var ztile8_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    ctx.enqueue_copy(tile16_d, ztile16_h)
    ctx.enqueue_copy(tileI8_d, ztile8_h)
    ctx.enqueue_copy(tileMX_d, ztile8_h)
    ctx.enqueue_copy(tilePH_d, ztile8_h)
    ctx.enqueue_copy(tilePT_d, ztile8_h)
    ctx.enqueue_copy(tilePC_d, ztile8_h)
    ctx.enqueue_copy(tileMXb32_d, ztile8_h)
    ctx.enqueue_copy(tileMXb128_d, ztile8_h)
    ctx.synchronize()
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = ztile16_h^
    _ = ztile8_h^

    var ts16_h = List(length=ts_elems, fill=UInt64(0))
    var tsI8_h = List(length=ts_elems, fill=UInt64(0))
    var tsMX_h = List(length=ts_elems, fill=UInt64(0))
    var tsMXb32_h = List(length=ts_elems, fill=UInt64(0))
    var tsMXb128_h = List(length=ts_elems, fill=UInt64(0))
    var tsPH_h = List(length=ts_elems, fill=UInt64(0))
    var tsPT_h = List(length=ts_elems, fill=UInt64(0))
    var tsPC_h = List(length=ts_elems, fill=UInt64(0))
    var tile16_h = List(length=tile_ts_elems, fill=UInt64(0))
    var tileI8_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tileMX_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tileMXb32_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tileMXb128_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tilePH_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tilePT_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))
    var tilePC_h = List(length=tile_ts_elems_fp8, fill=UInt64(0))

    # ---- fp16 ----
    comptime f16k = fp16_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            ts16_d,
            tile16_d,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            ts16_d,
            tile16_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var f16_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(o16_h, o16_d)
    ctx.enqueue_copy(ts16_h, ts16_d)
    ctx.enqueue_copy(tile16_h, tile16_d)
    ctx.synchronize()

    # ---- int8 per-tensor ----
    comptime ik = int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            INT8_SCALE,
            INT8_SCALE,
            tsI8_d,
            tileI8_d,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            INT8_SCALE,
            INT8_SCALE,
            tsI8_d,
            tileI8_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var i8_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oI8_h, oI8_d)
    ctx.enqueue_copy(tsI8_h, tsI8_d)
    ctx.enqueue_copy(tileI8_h, tileI8_d)
    ctx.synchronize()

    # ---- MXINT8 per-block-32 ----
    comptime mxk32 = mxint8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=MX_BLOCK,
    ]
    var mxc32 = ctx.compile_function[mxk32]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            mxc32,
            q_d,
            kvMX8_d,
            oMX8_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs32_d,
            tsMX_d,
            tileMX_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            mxc32,
            q_d,
            kvMX8_d,
            oMX8_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs32_d,
            tsMX_d,
            tileMX_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var mx32_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oMX8_h, oMX8_d)
    ctx.enqueue_copy(tsMX_h, tsMX_d)
    ctx.enqueue_copy(tileMX_h, tileMX_d)
    ctx.synchronize()

    # ---- MXINT8 per-block-32 (finer block) ----
    comptime mxk_b32 = mxint8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=32,
    ]
    var mxc_b32 = ctx.compile_function[mxk_b32]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            mxc_b32,
            q_d,
            kvMX_b32_d,
            oMXb32_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs_b32_d,
            tsMXb32_d,
            tileMXb32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            mxc_b32,
            q_d,
            kvMX_b32_d,
            oMXb32_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs_b32_d,
            tsMXb32_d,
            tileMXb32_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var mxb32_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oMXb32_h, oMXb32_d)
    ctx.enqueue_copy(tsMXb32_h, tsMXb32_d)
    ctx.enqueue_copy(tileMXb32_h, tileMXb32_d)
    ctx.synchronize()

    # ---- MXINT8 per-block-128 (coarser block) ----
    comptime mxk_b128 = mxint8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        mx_block=128,
    ]
    var mxc_b128 = ctx.compile_function[mxk_b128]()
    for _ in range(WARMUP):
        ctx.enqueue_function(
            mxc_b128,
            q_d,
            kvMX_b128_d,
            oMXb128_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs_b128_d,
            tsMXb128_d,
            tileMXb128_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            mxc_b128,
            q_d,
            kvMX_b128_d,
            oMXb128_d,
            qoff_d,
            clen_d,
            lut_d,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            mxs_b128_d,
            tsMXb128_d,
            tileMXb128_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var mxb128_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oMXb128_h, oMXb128_d)
    ctx.enqueue_copy(tsMXb128_h, tsMXb128_d)
    ctx.enqueue_copy(tileMXb128_h, tileMXb128_d)
    ctx.synchronize()

    # ---- PER-HEAD int8 ----
    comptime phk = perhead_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            perhead_d,
            tsPH_d,
            tilePH_d,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            perhead_d,
            tsPH_d,
            tilePH_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var ph_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPH_h, oPH_d)
    ctx.enqueue_copy(tsPH_h, tsPH_d)
    ctx.enqueue_copy(tilePH_h, tilePH_d)
    ctx.synchronize()

    # ---- PER-TOKEN int8 (reuses kvI8 bytes + a constant INT8_SCALE per-key
    # scale ring, so its output MUST == int8 per-tensor -- isolates the fold) ----
    comptime ptk = pertoken_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            pts_d,
            tsPT_d,
            tilePT_d,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            pts_d,
            tsPT_d,
            tilePT_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var pt_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPT_h, oPT_d)
    ctx.enqueue_copy(tsPT_h, tsPT_d)
    ctx.enqueue_copy(tilePT_h, tilePT_d)
    ctx.synchronize()

    # ---- PER-CHANNEL int8 (reuses kvI8 bytes + a UNIFORM INT8_SCALE D-vector deq
    # table, so its output MUST == int8 per-tensor -- isolates the per-channel
    # widen overhead: 2*Hkv*D-fp16 resident DMA + a per-channel vmpy in the widen,
    # vs per-block's vror/vdelta broadcast and per-tensor's folded scale) ----
    comptime pck = perchan_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            perchan_d,
            tsPC_d,
            tilePC_d,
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
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            deq_d,
            perchan_d,
            tsPC_d,
            tilePC_d,
            grid_dim=Dim(num_cores),
            block_dim=Dim(0x1F),
        )
    ctx.synchronize()
    var pc_ns = Int(perf_counter_ns() - t0) // OUTER
    ctx.enqueue_copy(oPC_h, oPC_d)
    ctx.enqueue_copy(tsPC_h, tsPC_d)
    ctx.enqueue_copy(tilePC_h, tilePC_d)
    ctx.synchronize()

    # ---- correctness (all quantized variants vs fp16; per-head/per-token == int8) ----
    var i8_err = Float32(0.0)
    var mx_err = Float32(0.0)
    var mxb32_err = Float32(0.0)
    var mxb128_err = Float32(0.0)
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
        var mxb32 = abs_f32(Float32(oMXb32_h[i]) - r)
        var mxb128 = abs_f32(Float32(oMXb128_h[i]) - r)
        var ph = abs_f32(Float32(oPH_h[i]) - r)
        var pv = abs_f32(Float32(oPH_h[i]) - Float32(oI8_h[i]))
        var pt = abs_f32(Float32(oPT_h[i]) - r)
        var ptv = abs_f32(Float32(oPT_h[i]) - Float32(oI8_h[i]))
        if i8 > i8_err:
            i8_err = i8
        if mx > mx_err:
            mx_err = mx
        if mxb32 > mxb32_err:
            mxb32_err = mxb32
        if mxb128 > mxb128_err:
            mxb128_err = mxb128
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
    print(
        "  MXINT8 (blk=32) max abs err =",
        mxb32_err,
        " rel =",
        mxb32_err / max_ref,
    )
    print("  MXINT8 (blk=64) max abs err =", mx_err, " rel =", mx_err / max_ref)
    print(
        "  MXINT8 (blk=128) max abs err =",
        mxb128_err,
        " rel =",
        mxb128_err / max_ref,
    )
    print("  PER-HEAD int8   max abs err =", ph_err, " rel =", ph_err / max_ref)
    print(
        "  PER-HEAD vs int8-per-tensor max abs diff =",
        ph_vs_i8,
        " (MUST be 0 => same widen + folded scale)",
    )
    print("  PER-TOKEN int8  max abs err =", pt_err, " rel =", pt_err / max_ref)
    print(
        "  PER-TOKEN vs int8-per-tensor max abs diff =",
        pt_vs_i8,
        " (MUST be ~0 => native widen + per-key fold of constant scale)",
    )
    print(
        "  PER-CHANNEL int8 max abs err =", pc_err, " rel =", pc_err / max_ref
    )
    print(
        "  PER-CHANNEL vs int8-per-tensor max abs diff =",
        pc_vs_i8,
        " (MUST be ~0 => native widen + per-channel vmpy of a uniform scale)",
    )

    # tokens/sec: each launch decodes `batch_size` tokens (1 per seq).
    var f16_tps = (batch_size * 1_000_000_000) // f16_ns if f16_ns > 0 else 0
    var i8_tps = (batch_size * 1_000_000_000) // i8_ns if i8_ns > 0 else 0
    var mx_tps = (batch_size * 1_000_000_000) // mx32_ns if mx32_ns > 0 else 0
    var mxb32_tps = (
        batch_size * 1_000_000_000
    ) // mxb32_ns if mxb32_ns > 0 else 0
    var mxb128_tps = (
        batch_size * 1_000_000_000
    ) // mxb128_ns if mxb128_ns > 0 else 0
    var ph_tps = (batch_size * 1_000_000_000) // ph_ns if ph_ns > 0 else 0
    var pt_tps = (batch_size * 1_000_000_000) // pt_ns if pt_ns > 0 else 0
    var pc_tps = (batch_size * 1_000_000_000) // pc_ns if pc_ns > 0 else 0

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
        " cache=",
        cache_len,
        " (mean of",
        OUTER,
        "launches,",
        WARMUP,
        "warmup) ======",
    )
    print("  mode            | wall ns | vs fp16 | tokens/sec | rel err")
    # The cross-mode ratio is DELIBERATELY not computed here, and `wall ns` is
    # only a coarse guide between MODES. Each mode is timed in
    # its own block of launches, minutes apart, so the first mode timed (fp16)
    # pays the NSP DVFS ramp that the later ones run above, so this path and
    # the interleaved `sweep_dtype_ab` can disagree on which dtype is faster.
    # For any dtype comparison use `--dtype-only`, which rotates the arms
    # within one rep and carries an identical-binary null. What IS sound here
    # is the per-tile cycle table below (cycle counts do not move with the
    # clock) and the `rel err` column.
    print(
        "  (cross-mode ratios withheld: modes are timed in separate blocks and"
        " the first pays the DVFS ramp -- use --dtype-only)"
    )
    print(
        "  fp16            |",
        f16_ns,
        String("|   n/a   |"),
        f16_tps,
        "|    -",
    )
    print(
        "  int8 per-tensor |",
        i8_ns,
        "|",
        String("n/a"),
        "|",
        i8_tps,
        "|",
        i8_err / max_ref,
    )
    print(
        "  MXINT8 (blk=32) |",
        mxb32_ns,
        "|",
        String("n/a"),
        "|",
        mxb32_tps,
        "|",
        mxb32_err / max_ref,
    )
    print(
        "  MXINT8 (blk=64) |",
        mx32_ns,
        "|",
        String("n/a"),
        "|",
        mx_tps,
        "|",
        mx_err / max_ref,
    )
    print(
        "  MXINT8 (blk=128)|",
        mxb128_ns,
        "|",
        String("n/a"),
        "|",
        mxb128_tps,
        "|",
        mxb128_err / max_ref,
    )
    print(
        "  PER-HEAD int8   |",
        ph_ns,
        "|",
        String("n/a"),
        "|",
        ph_tps,
        "|",
        ph_err / max_ref,
    )
    print(
        "  PER-TOKEN int8  |",
        pt_ns,
        "|",
        String("n/a"),
        "|",
        pt_tps,
        "|",
        pt_err / max_ref,
    )
    print(
        "  PER-CHANNEL int8|",
        pc_ns,
        "|",
        String("n/a"),
        "|",
        pc_tps,
        "|",
        pc_err / max_ref,
    )

    # Steady-tile widen cost (mid tile for deep cache, tile 0 for single-tile).
    var nt = num_tiles
    if nt > MAX_PROFILED_TILES:
        nt = MAX_PROFILED_TILES
    if nt > MAX_PROFILED_TILES_FP8:
        nt = MAX_PROFILED_TILES_FP8
    var steady = 0
    if nt > 1:
        steady = nt // 2
    print("")
    print(
        "  steady-tile (",
        steady,
        ") widen cy/tile: int8=",
        _convert_cost(tileI8_h.unsafe_ptr(), steady),
        " mxint8(blk32)=",
        _convert_cost(tileMXb32_h.unsafe_ptr(), steady),
        " mxint8(blk64)=",
        _convert_cost(tileMX_h.unsafe_ptr(), steady),
        " mxint8(blk128)=",
        _convert_cost(tileMXb128_h.unsafe_ptr(), steady),
        " perhead=",
        _convert_cost(tilePH_h.unsafe_ptr(), steady),
        " pertoken=",
        _convert_cost(tilePT_h.unsafe_ptr(), steady),
        " perchan=",
        _convert_cost(tilePC_h.unsafe_ptr(), steady),
    )

    print("")
    _print_tiles("fp16", tile16_h.unsafe_ptr(), nt)
    _print_tiles_fp8("int8 per-tensor", tileI8_h.unsafe_ptr(), nt)
    _print_tiles_fp8("MXINT8 (blk=32)", tileMXb32_h.unsafe_ptr(), nt)
    _print_tiles_fp8("MXINT8 (blk=64)", tileMX_h.unsafe_ptr(), nt)
    _print_tiles_fp8("MXINT8 (blk=128)", tileMXb128_h.unsafe_ptr(), nt)
    _print_tiles_fp8("PER-HEAD int8", tilePH_h.unsafe_ptr(), nt)
    _print_tiles_fp8("PER-TOKEN int8", tilePT_h.unsafe_ptr(), nt)
    _print_tiles_fp8("PER-CHANNEL int8", tilePC_h.unsafe_ptr(), nt)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_h^
    _ = kv16_h^
    _ = kvI8_h^
    _ = kvMX8_h^
    _ = kvMX_b32_h^
    _ = kvMX_b128_h^
    _ = deq_dummy^
    _ = perhead_h^
    _ = perchan_h^
    _ = mxs32_paged_h^
    _ = mxs_b32_paged_h^
    _ = mxs_b128_paged_h^
    _ = pts_paged_h^
    _ = qoff_h^
    _ = clen_h^
    _ = lut_h^
    _ = ts16_h^
    _ = tsI8_h^
    _ = tsMX_h^
    _ = tsMXb32_h^
    _ = tsMXb128_h^
    _ = tsPH_h^
    _ = tsPT_h^
    _ = tsPC_h^


def main() raises:
    # `--dtype-only` runs just the fp16-vs-MXINT8 interleave (item 9's
    # question). Without it the driver behaves exactly as before.
    var dtype_only = False
    # `--profile-only` runs just the per-tile stage decomposition on the cells
    # the int8-vs-fp16 depth question lives on. The full driver below profiles
    # ten shapes with eight arms each, which is minutes of device time for rows
    # that say nothing about depth growth.
    var profile_only = False
    var args = argv()
    for i in range(len(args)):
        if args[i] == "--dtype-only":
            dtype_only = True
        if args[i] == "--profile-only":
            profile_only = True

    with DeviceContext.qaic() as ctx:
        if profile_only:
            # The GLOBAL ladder in per-core TILE count, which is what the
            # across-heads split makes the governing variable: at `num_cores`
            # = 16 the slice gives each core `ceildiv(tiles, 16)` tiles, so
            # 2048 -> 1, 8192 -> 4, 32800 -> 17. The prologue primes
            # `P_STAGES - 1` = 3 of them, so the share of the walk whose DMA
            # is exposed falls 100% -> 75% -> 18% across these three rows.
            run_shape[head_dim=512, cache_len=2048, n_kv_heads=1, batch=8, H=8](
                ctx,
                UInt32(0x6C0B0808),
                String("GLOBAL D=512 Hkv=1 H=8 b8 KV=2048 (tiles/core=1)"),
            )
            run_shape[head_dim=512, cache_len=8192, n_kv_heads=1, batch=8, H=8](
                ctx,
                UInt32(0x6C0B2008),
                String("GLOBAL D=512 Hkv=1 H=8 b8 KV=8192 (tiles/core=4)"),
            )
            run_shape[
                head_dim=512, cache_len=32800, n_kv_heads=1, batch=8, H=8
            ](
                ctx,
                UInt32(0x6C0B8008),
                String("GLOBAL D=512 Hkv=1 H=8 b8 KV=32800 (tiles/core=17)"),
            )
            # SLIDING is the flat-penalty control: Hkv=4 cannot engage the
            # split, and the window bound caps the walk, so its per-tile rows
            # must not move with depth.
            run_shape[head_dim=256, cache_len=1024, n_kv_heads=4, batch=8, H=8](
                ctx,
                UInt32(0x511D0801),
                String("SLIDING D=256 Hkv=4 H=8 b8 effKV=1024"),
            )
            return

        if dtype_only:
            # Both production shards x {b1, b8}. SLIDING is 50 of gemma4's 60
            # attention layers, so it decides the model-weighted verdict; the
            # b=8 rows are the regime item 9 was reported against.
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=4,
                head_dim=256,
                page_size=128,
                batch_size=1,
                local_window=1024,
            ](ctx, UInt32(0xD7CE0104), String("dtype_sliding"))
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=4,
                head_dim=256,
                page_size=128,
                batch_size=8,
                local_window=1024,
            ](ctx, UInt32(0xD7CE0804), String("dtype_sliding"))
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                batch_size=1,
            ](ctx, UInt32(0xD7CE0101), String("dtype_global"))
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                batch_size=8,
            ](ctx, UInt32(0xD7CE0801), String("dtype_global"))
            # Same two GLOBAL cells on the pre-split partition. SLIDING needs
            # no counterpart: at Hkv=4 the split cannot engage on either arm,
            # so those rows are already their own control.
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                batch_size=1,
                kv_slice_across_heads=False,
            ](ctx, UInt32(0xD7CE0111), String("dtype_global_noslice"))
            sweep_dtype_ab[
                num_cores=NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                batch_size=8,
                kv_slice_across_heads=False,
            ](ctx, UInt32(0xD7CE0811), String("dtype_global_noslice"))
            return

        # ---- ACROSS-HEADS kv slice, paired A/B + numeric gate. GLOBAL
        # (Hkv=1) is where it engages; SLIDING (Hkv=4) is the comptime-off
        # control and must read as noise on every row. ----
        sweep_slice_i8_ab[
            num_cores=NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, UInt32(0x51CE0001), String("slice_global"))
        sweep_slice_i8_ab[
            num_cores=NUM_CORES,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=8,
        ](ctx, UInt32(0x51CE0008), String("slice_global"))
        sweep_slice_i8_ab[
            num_cores=NUM_CORES,
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, UInt32(0x51CE0104), String("slice_sliding_ctl"))

        # int8-KV decode A/B matrix, gemma4 per-device TP=4 shard (H=8).
        # Six modes per cell: fp16 | int8 per-tensor | MXINT8 blk=64 (= committed
        # per-block baseline) | PER-HEAD | PER-TOKEN | PER-CHANNEL.  Batch sweep
        # 1/8/16/32 (batch=1 = TPOT-per-seq).  MEASURE-phase question: is the
        # PER-CHANNEL scheme faster / parity vs the committed block=64 and vs fp16?
        #
        # SLIDING (D=256, Hkv=4): the model's sliding KV cache is capped at the
        # 1024 window, so effective KV = 1024 for every context column.  Batch
        # sweep at cache=1024.
        # GLOBAL (D=512, Hkv=1): full context.  Batch sweep at cache=8k (deep
        # steady reference) + batch=1 at 16k/32k for the DMA-bound deep regime.
        #
        # Ordered smallest->largest so a hang on a big cell still leaves every
        # smaller cell's result in the log.

        # --- SLIDING D=256 Hkv=4 (effKV=1024) ---
        run_shape[head_dim=256, cache_len=1024, n_kv_heads=4, batch=1, H=8](
            ctx,
            UInt32(0x511D0101),
            String("SLIDING D=256 Hkv=4 H=8 b1 effKV=1024"),
        )
        run_shape[head_dim=256, cache_len=1024, n_kv_heads=4, batch=8, H=8](
            ctx,
            UInt32(0x511D0801),
            String("SLIDING D=256 Hkv=4 H=8 b8 effKV=1024"),
        )
        run_shape[head_dim=256, cache_len=1024, n_kv_heads=4, batch=16, H=8](
            ctx,
            UInt32(0x511D1001),
            String("SLIDING D=256 Hkv=4 H=8 b16 effKV=1024"),
        )
        run_shape[head_dim=256, cache_len=1024, n_kv_heads=4, batch=32, H=8](
            ctx,
            UInt32(0x511D2001),
            String("SLIDING D=256 Hkv=4 H=8 b32 effKV=1024"),
        )

        # --- GLOBAL D=512 Hkv=1 cache=8k ---
        run_shape[head_dim=512, cache_len=8192, n_kv_heads=1, batch=1, H=8](
            ctx, UInt32(0x6C0B2001), String("GLOBAL D=512 Hkv=1 H=8 b1 KV=8k")
        )
        run_shape[head_dim=512, cache_len=8192, n_kv_heads=1, batch=8, H=8](
            ctx, UInt32(0x6C0B2008), String("GLOBAL D=512 Hkv=1 H=8 b8 KV=8k")
        )
        run_shape[head_dim=512, cache_len=8192, n_kv_heads=1, batch=16, H=8](
            ctx, UInt32(0x6C0B2010), String("GLOBAL D=512 Hkv=1 H=8 b16 KV=8k")
        )
        run_shape[head_dim=512, cache_len=8192, n_kv_heads=1, batch=32, H=8](
            ctx, UInt32(0x6C0B2020), String("GLOBAL D=512 Hkv=1 H=8 b32 KV=8k")
        )

        # --- GLOBAL D=512 Hkv=1 deep-cache b1 (DMA-bound regime; b1 only to
        # avoid the batch-32 x 32k ~2 GB host/device alloc) ---
        run_shape[head_dim=512, cache_len=16384, n_kv_heads=1, batch=1, H=8](
            ctx, UInt32(0x6C0B4001), String("GLOBAL D=512 Hkv=1 H=8 b1 KV=16k")
        )
        run_shape[head_dim=512, cache_len=32768, n_kv_heads=1, batch=1, H=8](
            ctx, UInt32(0x6C0B8001), String("GLOBAL D=512 Hkv=1 H=8 b1 KV=32k")
        )

        # --- RAGGED last tile (`kv % BN != 0`). Every row above is a multiple
        # of BN=128, so none of them exercises the per-key tail path or a
        # partial-row DMA descriptor -- which is exactly where a prefetch-ring
        # or descriptor-ordering change goes wrong. Appended (not inserted) so
        # the rows above keep their arm order across runs. ---
        run_shape[head_dim=512, cache_len=8321, n_kv_heads=1, batch=1, H=8](
            ctx,
            UInt32(0x6C0B2101),
            String("GLOBAL D=512 Hkv=1 H=8 b1 KV=8321 (ragged tail)"),
        )
        run_shape[head_dim=256, cache_len=1001, n_kv_heads=4, batch=8, H=8](
            ctx,
            UInt32(0x511D0809),
            String("SLIDING D=256 Hkv=4 H=8 b8 KV=1001 (ragged tail)"),
        )
