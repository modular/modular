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

# Correctness gate for the QUANTIZED-KV paged FA decode kernel
# (`fa_decode_hvx_ragged_paged_fp8`) against an fp32 paged-SDPA reference
# computed over the DEQUANTIZED cache.
#
# Why this file exists. Before it, the only numerical gate on the shipped int8
# decode path was a table printed by an 87 KB benchmark
# (`benchmarks/qaic/fa/bench_fa_decode_fp8_kv.mojo`), and that table fills every
# per-token and per-channel scale with a single constant and makes the per-block
# scale `mx_scale_h[i % nblk]` -- distinct across head_dim blocks but IDENTICAL
# across keys, pages and layers. Three of the five live quantized formats could
# therefore pass with their scale ADDRESSING wrong, which is exactly the failure
# mode of any change to the scale ring or the tile-index convention.
#
# What this gate does differently:
#   * every scale slot holds an independently hashed value, so a wrong flat
#     scale index reads a different number with probability 31/32 per element;
#   * the reference dequantizes with the SAME addressing the format documents,
#     in fp32, so a wrong index shows up as a wrong output rather than as a
#     tolerance question;
#   * the lattice values are `m * 2^-e` with `m` odd in 1..15, so
#     `int8 * scale` needs at most 11 significand bits and is EXACT in fp16 --
#     the kernel's `vmpy.hf.hf` widen and the fp32 host dequant agree to the
#     bit, and the residual error under test is only the attention arithmetic;
#   * a live-element count is printed, so an all-zero output cannot pass
#     vacuously;
#   * `SCALE_INDEX_PERTURB` shifts the reference's scale index. A non-zero value
#     MUST make every paged-scale case FAIL -- that is how this gate is shown to
#     be capable of failing at all.
#
# Shapes cover both production shards and the tile-range edges a ring or index
# change breaks: one tile, no window bound, a bounded walk whose first tile is
# NOT a multiple of the 4-slot prefetch ring, a ragged last tile, a bounded walk
# whose first tile IS a multiple of the ring (the control), and a mixed batch.

from max.gpu.host import DeviceContext
from std.math import ceildiv, exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged_quantised import (
    DEQ_TABLE_HWORDS,
    fa_decode_hvx_ragged_paged_fp8,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from sparse_test_utils import (
    Rng,
    SELECT_ALL,
    SELECT_EMPTY_ROWS,
    SELECT_HOLES,
    SELECT_ROW_SUBSETS,
    fill_indexer_lists,
    sparse_reference_fp32,
)


# Set non-zero to perturb the REFERENCE's scale index by this many slots. Every
# case with a per-slot-distinct scale table must then FAIL. Keep 0 in the tree.
comptime SCALE_INDEX_PERTURB: Int = 0

comptime FMT_FP16: Int = 0
comptime FMT_INT8: Int = 1
comptime FMT_MXINT8: Int = 2
comptime FMT_PERTOKEN: Int = 3
comptime FMT_PERCHAN: Int = 4
comptime FMT_PERHEAD: Int = 5
comptime FMT_FP8: Int = 6

# Baked into the E4M3UZ dequant table and into the fp8 reference. A power of two
# keeps every table entry exactly representable in fp16 and bounds the widened
# magnitude at 240 / 64 = 3.75.
comptime FP8_DEQ: Float32 = 0.015625


def lattice_scale(flat_index: Int) -> Float32:
    """Per-slot-distinct dequant scale, exact against any int8 in fp16.

    Returns `m * 2^-e` with `m` odd in 1..15 and `e` in 7..10, hashed off the
    slot's flat index. `|int8| <= 127` needs 7 bits and `m` needs 4, so the
    product needs at most 11 -- exactly fp16's significand -- which makes the
    kernel's fp16 widen and this test's fp32 dequant agree bit for bit.
    """
    var h = (flat_index * 2654435761) & 0x7FFFFFF
    var m = 2 * (h % 8) + 1
    var e = 7 + ((h // 8) % 4)
    var v = Float32(m)
    for _ in range(e):
        v = v * Float32(0.5)
    return v


def e4m3uz_decode(byte: Int) -> Float32:
    """E4M3UZ (bias 8, no infinities, 0x80 == NaN) -> exact fp32."""
    var s = Float32(-1.0) if (byte >> 7) != 0 else Float32(1.0)
    var ef = (byte >> 3) & 0xF
    var mf = byte & 0x7
    if ef == 0:
        # Subnormal: m * 2^-10.
        var v = Float32(mf)
        for _ in range(10):
            v = v * Float32(0.5)
        return s * v
    var mant = Float32(1.0) + Float32(mf) * Float32(0.125)
    var p = Float32(1.0)
    if ef >= 8:
        for _ in range(ef - 8):
            p = p * Float32(2.0)
    else:
        for _ in range(8 - ef):
            p = p * Float32(0.5)
    return s * mant * p


def build_e4m3uz_table(tbl: Pointer[Float16, MutUnsafeAnyOrigin]):
    """Host layout for `_e4m3uz_to_f16_vlut`'s 4 packed table vectors.

    `V6_vlutvwh_oracc(acc, Vu, Vv, Rt)` matches input bytes whose high nibble
    equals `Rt & 0xF` and looks up `Vv.w[byte % 32].h[(Rt >> 1) & 1]`. The
    convert hoists four table vectors and drives pass `p` with
    `Vv = tbl[(p >> 2) * 64 ...]`, so byte `b` (pass `p = b >> 4`) is served by
    hword `(p >> 2) * 64 + (b % 32) * 2 + ((p >> 1) & 1)`. That map is a
    bijection on 0..255: fixing `b % 32` fixes bit 4 of `b`, so `p >> 2` and
    `(p >> 1) & 1` together recover `b >> 5`.
    """
    for i in range(DEQ_TABLE_HWORDS):
        tbl.unsafe_offset(i)[] = Float16(0)
    for b in range(256):
        var p = b >> 4
        var idx = (p >> 2) * 64 + (b % 32) * 2 + ((p >> 1) & 1)
        tbl.unsafe_offset(idx)[] = Float16(e4m3uz_decode(b) * FP8_DEQ)


def kvquant_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    fmt: Int,
    mx_block: Int,
    # Block-sparse walk (FMT_INT8 and FMT_MXINT8 only); 0 = dense.
    selected_block_count: Int = 0,
    # FMT_MXINT8 only: the HMX heads-as-rows key-split decode kernel instead
    # of the HVX one.
    hmx: Bool = False,
    # HVX only: cores per (token, KV head) unit; 0 = the default distribution.
    hvx_unit_cores: Int = 0,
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
    paged_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    resident_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    k_scale: Float32,
    v_scale: Float32,
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin],
    total_rows: Int,
):
    """One runtime signature for every format, so the harness has one call site.

    Unused scale operands still name a live buffer, which is the calling
    convention the production dispatch uses for the same reason.
    """
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    comptime assert (
        selected_block_count == 0 or fmt == FMT_INT8 or fmt == FMT_MXINT8
    ), "block-sparse decode is wired for the int8 and MXINT8 caches"
    comptime if fmt == FMT_FP16:
        fa_decode_hvx_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        ](
            q,
            kv_blocks.unsafe_bitcast[Float16](),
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
    elif fmt == FMT_INT8:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_int8=True,
            selected_block_count=selected_block_count,
            hvx_unit_cores=hvx_unit_cores,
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
            k_scale,
            v_scale,
            selected_blocks=selected_blocks,
            total_rows=total_rows,
        )
    elif fmt == FMT_MXINT8 and hmx:
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            fa_decode_hmx_kv_split=True,
            kv_is_int8=True,
            mx_block=mx_block,
            selected_block_count=selected_block_count,
        ](
            q,
            kv_blocks.unsafe_bitcast[Float16](),
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            scale,
            kv_scales=paged_scale,
            selected_blocks=selected_blocks,
        )
    elif fmt == FMT_MXINT8:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_mxint8=True,
            mx_block=mx_block,
            selected_block_count=selected_block_count,
            hvx_unit_cores=hvx_unit_cores,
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
            mx_scale=paged_scale,
            selected_blocks=selected_blocks,
            total_rows=total_rows,
        )
    elif fmt == FMT_PERTOKEN:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_pertoken_int8=True,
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
            mx_scale=paged_scale,
        )
    elif fmt == FMT_PERCHAN:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_perchan_int8=True,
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
            perhead_scale=resident_scale,
        )
    elif fmt == FMT_PERHEAD:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            kv_is_perhead_int8=True,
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
            perhead_scale=resident_scale,
        )
    else:
        fa_decode_hvx_ragged_paged_fp8[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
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
        )


def sdpa_paged_ref_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_deq: Pointer[Float32, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    batch_size: Int,
    max_pages_per_seq: Int,
    local_window: Int,
):
    """Paged SDPA for q_len=1 per batch over the dequantized fp32 cache."""
    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    var group_size = H // Hkv
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var layer_stride = page_size * Hkv * D
    var dim1_stride = num_layers * layer_stride
    var block_stride = 2 * dim1_stride

    for b in range(batch_size):
        var q_seq_start = Int(q_offsets.unsafe_offset(b)[])
        var q_len_b = Int(q_offsets.unsafe_offset(b + 1)[]) - q_seq_start
        if q_len_b != 1:
            continue
        var kv_len_b = Int(cache_lengths.unsafe_offset(b)[]) + q_len_b
        var scores = List(length=kv_len_b, fill=Float32(0))
        var kept_low: Int = 0
        if local_window > 0 and kv_len_b > local_window:
            kept_low = kv_len_b - local_window
        for h in range(H):
            var kv_h = h // group_size
            var q_off = q_seq_start * H * D + h * D
            var max_s = Float32(-1.0e30)
            for c in range(kv_len_b):
                if c < kept_low:
                    scores[c] = Float32(-1.0e30)
                    continue
                var block_id = Int(
                    lut.unsafe_offset(b * max_pages_per_seq + c // page_size)[]
                )
                var k_base = (
                    block_id * block_stride
                    + layer_idx * layer_stride
                    + (c % page_size) * (Hkv * D)
                    + kv_h * D
                )
                var acc = Float32(0.0)
                for d in range(D):
                    acc += (
                        q.unsafe_offset(q_off + d)[].cast[.float32]()
                        * kv_deq.unsafe_offset(k_base + d)[]
                    )
                scores[c] = acc * inv_sqrt_d
                if scores[c] > max_s:
                    max_s = scores[c]
            var ssum = Float32(0.0)
            for c in range(kv_len_b):
                scores[c] = std_exp(scores[c] - max_s)
                ssum += scores[c]
            var inv_sum = Float32(1.0) / ssum
            for d in range(D):
                o_ref.unsafe_offset(q_off + d)[] = Float32(0)
            for c in range(kv_len_b):
                var p = scores[c] * inv_sum
                if p == Float32(0):
                    continue
                var block_id = Int(
                    lut.unsafe_offset(b * max_pages_per_seq + c // page_size)[]
                )
                var v_base = (
                    block_id * block_stride
                    + dim1_stride
                    + layer_idx * layer_stride
                    + (c % page_size) * (Hkv * D)
                    + kv_h * D
                )
                for d in range(D):
                    o_ref.unsafe_offset(q_off + d)[] += (
                        p * kv_deq.unsafe_offset(v_base + d)[]
                    )


def run_kvquant[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int,
    fmt: Int,
    mx_block: Int = mxint8_block[head_dim](),
    # Block-sparse run: lists of this many blocks per (KV head, request). All
    # blocks must equal the dense kernel bit for bit (no window); a subset must
    # differ from it and match the sparse reference. The page table is
    # reversed so logical and physical block ids cannot be confused.
    selected_block_count: Int = 0,
    selection: Int = SELECT_ALL,
    hmx: Bool = False,
    # Draft tokens per request (each a unit of its own; `kv_lens` is the length
    # after the step) and HVX cores per unit.
    tokens: Int = 1,
    hvx_unit_cores: Int = 0,
](
    ctx: DeviceContext,
    kv_lens: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    # A unit of more cores than the chip has is a unit of all of them.
    comptime unit_cores_effective = min(hvx_unit_cores, num_cores)
    comptime SB = 1 if fmt == FMT_PERTOKEN else D // mx_block
    comptime KV_BYTES = 2 if fmt == FMT_FP16 else 1
    comptime PAGED_SCALE = fmt == FMT_MXINT8 or fmt == FMT_PERTOKEN
    comptime RESIDENT_N = (2 * Hkv * D) if fmt == FMT_PERCHAN else (2 * Hkv)
    comptime BN = 128
    comptime P_STAGES = 4
    var num_layers = 1
    var layer_idx = 0

    var batch_size = len(kv_lens)
    var max_kv = 0
    for b in range(batch_size):
        if kv_lens[b] > max_kv:
            max_kv = kv_lens[b]
    var max_pages_per_seq = ceildiv(max_kv, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var total_q = batch_size * tokens
    var q_elems = total_q * H * D
    var kv_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var sc_elems = num_blocks * 2 * num_layers * page_size * Hkv * SB
    var o_elems = total_q * H * D

    var layer_stride = page_size * Hkv * D
    var dim1_stride = num_layers * layer_stride
    var block_stride = 2 * dim1_stride
    var s_layer_stride = page_size * Hkv * SB
    var s_dim1_stride = num_layers * s_layer_stride
    var s_block_stride = 2 * s_dim1_stride

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems * KV_BYTES, fill=UInt8(0))
    var kv_deq = List(length=kv_elems, fill=Float32(0))
    # Per-slot-distinct scale tables. The reference reads the same flat index,
    # so a kernel that addresses any axis wrong reads a different value.
    var sc_host = List(
        length=sc_elems,
        fill_with=lambda (i: Int) -> Float16: Float16(lattice_scale(i)),
    )
    var res_host = List(
        length=num_layers * RESIDENT_N,
        fill_with=lambda (i: Int) -> Float16: Float16(
            lattice_scale(0x5000 + i)
        ),
    )
    var deq_host = List(length=DEQ_TABLE_HWORDS, fill=Float16(0))
    # A sentinel, not zero: an empty row's reference is 0, so a zero-filled
    # buffer cannot tell a row the kernel wrote from one it skipped.
    var o_host = List(
        length=o_elems,
        fill=Float16(-7.0) if selected_block_count > 0 else Float16(0),
    )
    var o_ref = List(length=o_elems, fill=Float32(0))
    var qoff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
    var lut_host = List(length=batch_size * max_pages_per_seq, fill=UInt32(0))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)

    for b in range(batch_size):
        qoff_host[b + 1] = qoff_host[b] + UInt32(tokens)
        clen_host[b] = UInt32(kv_lens[b] - tokens)
        for p in range(max_pages_per_seq):
            lut_host[b * max_pages_per_seq + p] = UInt32(
                b * max_pages_per_seq
                + (max_pages_per_seq - 1 - p if selected_block_count > 0 else p)
            )
    var sel_host = List(
        length=Hkv * total_q * max(selected_block_count, 1), fill=Int32(0)
    )
    comptime if selected_block_count > 0:
        fill_indexer_lists(
            sel_host.unsafe_ptr(),
            Hkv,
            batch_size,
            qoff_host.unsafe_ptr(),
            clen_host.unsafe_ptr(),
            selected_block_count,
            page_size,
            selection,
            rng,
        )

    build_e4m3uz_table(deq_host.unsafe_ptr())

    var k_pertensor = lattice_scale(0x9000)
    var v_pertensor = lattice_scale(0x9001)

    # Raw cache bytes plus the exact fp32 values the kernel's widen must
    # produce. Both are written in the same pass so the two can never drift.
    var kv_i8 = kv_host.unsafe_ptr().unsafe_bitcast[Int8]()
    var kv_f16 = kv_host.unsafe_ptr().unsafe_bitcast[Float16]()
    for blk in range(num_blocks):
        for kvsel in range(2):
            for row in range(page_size):
                for kh in range(Hkv):
                    for d in range(D):
                        var e = (
                            blk * block_stride
                            + kvsel * dim1_stride
                            + layer_idx * layer_stride
                            + row * (Hkv * D)
                            + kh * D
                            + d
                        )
                        var code = Int(rng.next_u32() & 0xFF)
                        var deq: Float32
                        comptime if fmt == FMT_FP8:
                            # 0x80 is E4M3UZ NaN; remap so the reference stays
                            # finite.
                            if code == 0x80:
                                code = 0
                            deq = e4m3uz_decode(code) * FP8_DEQ
                        else:
                            var iv = code - 256 if code > 127 else code
                            # -128 has no positive counterpart; keeping the
                            # range symmetric costs nothing here.
                            if iv == -128:
                                iv = -127
                            code = iv & 0xFF
                            var s: Float32
                            comptime if fmt == FMT_MXINT8:
                                var si = (
                                    blk * s_block_stride
                                    + kvsel * s_dim1_stride
                                    + layer_idx * s_layer_stride
                                    + row * (Hkv * SB)
                                    + kh * SB
                                    + d // mx_block
                                    + SCALE_INDEX_PERTURB
                                ) % sc_elems
                                s = Float32(sc_host[si])
                            elif fmt == FMT_PERTOKEN:
                                var si = (
                                    blk * s_block_stride
                                    + kvsel * s_dim1_stride
                                    + layer_idx * s_layer_stride
                                    + row * Hkv
                                    + kh
                                    + SCALE_INDEX_PERTURB
                                ) % sc_elems
                                s = Float32(sc_host[si])
                            elif fmt == FMT_PERCHAN:
                                var ri = (
                                    layer_idx * RESIDENT_N
                                    + kvsel * (Hkv * D)
                                    + kh * D
                                    + d
                                    + SCALE_INDEX_PERTURB
                                ) % (num_layers * RESIDENT_N)
                                s = Float32(res_host[ri])
                            elif fmt == FMT_PERHEAD:
                                var ri = (
                                    layer_idx * RESIDENT_N
                                    + kvsel * Hkv
                                    + kh
                                    + SCALE_INDEX_PERTURB
                                ) % (num_layers * RESIDENT_N)
                                s = Float32(res_host[ri])
                            else:
                                s = v_pertensor if kvsel == 1 else k_pertensor
                            deq = Float32(iv) * s
                        kv_deq[e] = deq
                        comptime if fmt == FMT_FP16:
                            kv_f16.unsafe_offset(e)[] = Float16(deq)
                        else:
                            kv_i8.unsafe_offset(e)[] = Int8(
                                code - 256 if code > 127 else code
                            )

    comptime if selected_block_count > 0:
        sparse_reference_fp32(
            q_host.unsafe_ptr(),
            kv_deq.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            qoff_host.unsafe_ptr(),
            clen_host.unsafe_ptr(),
            lut_host.unsafe_ptr(),
            sel_host.unsafe_ptr(),
            selected_block_count,
            max_pages_per_seq,
            batch_size,
            H,
            Hkv,
            D,
            page_size,
            local_window,
        )
    else:
        sdpa_paged_ref_fp32(
            q_host.unsafe_ptr(),
            kv_deq.unsafe_ptr(),
            o_ref.unsafe_ptr(),
            lut_host.unsafe_ptr(),
            clen_host.unsafe_ptr(),
            qoff_host.unsafe_ptr(),
            H,
            Hkv,
            D,
            page_size,
            num_layers,
            layer_idx,
            batch_size,
            max_pages_per_seq,
            local_window,
        )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.uint8](kv_elems * KV_BYTES)
    var sc_dev = ctx.enqueue_create_buffer[.float16](sc_elems)
    var res_dev = ctx.enqueue_create_buffer[.float16](num_layers * RESIDENT_N)
    var deq_dev = ctx.enqueue_create_buffer[.float16](DEQ_TABLE_HWORDS)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(res_dev, res_host)
    ctx.enqueue_copy(deq_dev, deq_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    var sel_dev = ctx.enqueue_create_buffer[.int32](
        Hkv * total_q * max(selected_block_count, 1)
    )
    ctx.enqueue_copy(sel_dev, sel_host)
    var o_dense = List(length=o_elems, fill=Float16(0))
    var o_dev_dense = ctx.enqueue_create_buffer[.float16](o_elems)
    ctx.synchronize()

    comptime kernel = kvquant_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
        selected_block_count=selected_block_count,
        hmx=hmx,
        hvx_unit_cores=unit_cores_effective,
    ]
    var compiled = ctx.compile_function[kernel]()
    comptime LAUNCH_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=Hkv
    ]() if hmx else FA_DECODE_THREAD_MASK
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(LAUNCH_MASK)
        ),
        compiled,
        q_dev,
        kv_dev,
        o_dev,
        qoff_dev,
        clen_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        deq_dev,
        sc_dev,
        res_dev,
        k_pertensor,
        v_pertensor,
        sel_dev,
        total_q,
    )
    ctx.enqueue_copy(o_host, o_dev)
    comptime if selected_block_count > 0:
        # The dense kernel over the same cache.
        comptime dense_kernel = kvquant_kernel[
            num_cores=num_cores,
            n_heads=H,
            n_kv_heads=Hkv,
            head_dim=D,
            page_size=page_size,
            local_window=local_window,
            fmt=fmt,
            mx_block=mx_block,
            hmx=hmx,
            hvx_unit_cores=unit_cores_effective,
        ]
        var dense_compiled = ctx.compile_function[dense_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(LAUNCH_MASK)
            ),
            dense_compiled,
            q_dev,
            kv_dev,
            o_dev_dense,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            deq_dev,
            sc_dev,
            res_dev,
            k_pertensor,
            v_pertensor,
            sel_dev,
            total_q,
        )
        ctx.enqueue_copy(o_dense, o_dev_dense)
    ctx.synchronize()

    var err = Float32(0)
    var max_ref = Float32(0)
    var nonzero = 0
    for i in range(o_elems):
        var g = o_host[i].cast[.float32]()
        var r = o_ref[i]
        if g != Float32(0):
            nonzero += 1
        var a = r if r > Float32(0) else -r
        if a > max_ref:
            max_ref = a
        # `NaN > err` is false, so a NaN output (an empty row's 0/0) would pass.
        var e = Float32(1.0e30) if g != g else (g - r if g > r else r - g)
        if e > err:
            err = e

    # The walked tile range's first tile and its ring slot: `% P_STAGES != 0` is
    # the case a tile-index or ring-convention change breaks silently. This is
    # the WINDOW bound only; on the GLOBAL shard (`local_window == 0`) it is
    # always 0 and what makes `tile_base` non-zero is instead the across-heads
    # slice, which picks a different range per core at runtime.
    var first_tile = 0
    comptime if local_window > 0:
        var first_live = kv_lens[0] - local_window
        if first_live > 0:
            first_tile = first_live // BN
    # RELATIVE, because the dequantized magnitudes here are 10-100x the fp16
    # test's and the fp16 noise floor scales with them. Measured across all 66
    # cases and every format -- including the fp16 control, which shares the
    # reference and so reports the harness's own floor -- the worst relative
    # error is 7.6e-3; 1.5e-2 leaves 2x for seed variation. A wrong scale index
    # moves the output by O(1) relative, so this is still ~60x tighter than the
    # signal the gate exists to catch.
    var rel = err / max_ref if max_ref > Float32(0) else err
    var passed = (
        err < Float32(1.0e-3) or rel < Float32(1.5e-2)
    ) and nonzero > 0
    comptime if selected_block_count > 0:
        var mismatches = 0
        var vs_dense = Float32(0)
        for i in range(o_elems):
            if o_host[i].to_bits() != o_dense[i].to_bits():
                mismatches += 1
            vs_dense = max(
                vs_dense,
                abs(o_host[i].cast[.float32]() - o_dense[i].cast[.float32]()),
            )
        # See the fp16 decode test: all blocks equal the dense walk bit for
        # bit (a window changes the dense core split), a subset differs.
        if selection == SELECT_ALL and local_window == 0:
            passed = passed and mismatches == 0
        elif selection != SELECT_ALL:
            passed = passed and vs_dense > err
        print(
            "    sparse k=",
            selected_block_count,
            " bit_mismatches=",
            mismatches,
            " vs_dense=",
            vs_dense,
        )
    print(
        "  ",
        label,
        " D=",
        D,
        " Hkv=",
        Hkv,
        " W=",
        local_window,
        " B=",
        batch_size,
        " kv0=",
        kv_lens[0],
        " t0=",
        first_tile,
        " t0%P=",
        first_tile % P_STAGES,
        " nonzero=",
        nonzero,
        "/",
        o_elems,
        " max|ref|=",
        max_ref,
        " max_abs_err=",
        err,
        " rel=",
        rel,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = sc_host^
    _ = res_host^
    _ = deq_host^
    _ = sel_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^
    return passed


def sweep_fmt[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    local_window: Int,
    fmt: Int,
    mx_block: Int = mxint8_block[head_dim](),
](ctx: DeviceContext, seed: UInt32, tag: String) raises -> Bool:
    """One format over the tile-range edge cases at one production shard."""
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime PS = 128
    var ok = True

    # 1 tile: the prefetch ring is primed and the hoist never fires.
    var c1: List[Int] = [128]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c1, seed + 1, tag + " 1tile ")

    # Several tiles, entirely inside the window: no bound, first tile 0.
    var c2: List[Int] = [640]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c2, seed + 2, tag + " short ")

    # Bounded walk whose first tile is NOT a multiple of the 4-slot ring.
    var c3: List[Int] = [1408]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c3, seed + 3, tag + " t0%P!=0")

    # Ragged last tile (2005 = 15 * 128 + 85) on a bounded walk.
    var c4: List[Int] = [2005]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c4, seed + 4, tag + " ragged ")

    # Bounded walk whose first tile IS a multiple of the ring: the control for
    # the case above.
    var c5: List[Int] = [2560]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c5, seed + 5, tag + " t0%P==0")

    # Mixed batch: deep, shallow and single-tile in one launch.
    var c6: List[Int] = [2005, 640, 128]
    ok &= run_kvquant[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=PS,
        local_window=local_window,
        fmt=fmt,
        mx_block=mx_block,
    ](ctx, c6, seed + 6, tag + " mixedB3")
    return ok


def main() raises:
    print(
        "== test_fa_decode_kvquant: quantized-KV paged decode vs fp32 SDPA over"
        " the dequantized cache =="
    )
    print("   scale index perturbation =", SCALE_INDEX_PERTURB)
    with DeviceContext.qaic() as ctx:
        var all_ok = True

        # --- production SLIDING shard: H=8 Hkv=4 D=256, window 1024. ---
        print(" -- SLIDING H=8 Hkv=4 D=256 W=1024 --")
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_FP16,
        ](ctx, UInt32(0x51D00010), String("fp16 ctl"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_MXINT8,
        ](ctx, UInt32(0x51D00020), String("mxint8  "))
        # The 64-block GQA path (the block MLA's 576-wide row selects).
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_MXINT8,
            mx_block=64,
        ](ctx, UInt32(0x51D00021), String("mxint8b64"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_PERTOKEN,
        ](ctx, UInt32(0x51D00030), String("pertoken"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_PERCHAN,
        ](ctx, UInt32(0x51D00040), String("perchan "))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_PERHEAD,
        ](ctx, UInt32(0x51D00050), String("perhead "))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_INT8,
        ](ctx, UInt32(0x51D00060), String("int8 1/T"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=4,
            head_dim=256,
            local_window=1024,
            fmt=FMT_FP8,
        ](ctx, UInt32(0x51D00070), String("fp8 e4m3"))

        # --- production GLOBAL shard: H=8 Hkv=1 D=512, no window. This is the
        # shard where the across-heads kv slice engages, so every core walks a
        # DIFFERENT tile slice and the per-head partials come back through the
        # NoC tree -- the configuration a tile-index change is most likely to
        # break. Only the two paged-scale formats run here; the resident-table
        # formats index no per-key axis. ---
        print(" -- GLOBAL H=8 Hkv=1 D=512 W=0 (across-heads slice) --")
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            local_window=0,
            fmt=FMT_FP16,
        ](ctx, UInt32(0x61D00010), String("g fp16  "))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            local_window=0,
            fmt=FMT_MXINT8,
        ](ctx, UInt32(0x61D00020), String("g mxint8"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            local_window=0,
            fmt=FMT_MXINT8,
            mx_block=64,
        ](ctx, UInt32(0x61D00021), String("g mxi8b64"))
        all_ok &= sweep_fmt[
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            local_window=0,
            fmt=FMT_PERTOKEN,
        ](ctx, UInt32(0x61D00030), String("g pertok"))

        # One sequence past 1024 pages per row: 1100 pages of 128
        # tokens. The VTCM table copy holds 32 x 1024 entries in total,
        # so a single sequence this deep fits only under the total bound. The
        # `nonzero` gate below fails a launch that writes nothing.
        var g_deep: List[Int] = [140800]
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=1,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
        ](ctx, g_deep, UInt32(0x61D00040), String("g deep 1100pg"))

        # --- block-sparse decode on the int8 and MXINT8 caches: gemma-4 shard
        # and MiniMax M3 (top-16 blocks; TP=4 shard H=16 Hkv=1, full H=64
        # Hkv=4, D=128). All blocks equal the dense kernel bit for bit. ---
        print(" -- block-sparse --")
        var sp_g4: List[Int] = [8200]
        var sp_2k: List[Int] = [2048]
        var sp_32k: List[Int] = [32768]
        var sp_b8: List[Int] = [2048, 4100, 8200, 3000, 130, 6000, 2048, 9000]
        comptime for fmt in [FMT_INT8, FMT_MXINT8]:
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=65,
            ](ctx, sp_g4, UInt32(0x7A000001), String("sp all g4 shard"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=24,
                selection=SELECT_ROW_SUBSETS,
            ](ctx, sp_g4, UInt32(0x7A000002), String("sp top g4 shard"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
            ](ctx, sp_2k, UInt32(0x7A000003), String("sp all M3 shard"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](ctx, sp_32k, UInt32(0x7A000004), String("sp top M3 shard 32k"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](ctx, sp_b8, UInt32(0x7A000005), String("sp top M3 shard B=8"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
            ](ctx, sp_2k, UInt32(0x7A000006), String("sp all M3 full"))
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
            ](ctx, sp_b8, UInt32(0x7A000007), String("sp top M3 full B=8"))

        # The same MXINT8 cache on the HMX heads-as-rows key-split decode
        # kernel: all blocks equal the dense HMX kernel, subsets the reference.
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
            selected_block_count=16,
            hmx=True,
        ](ctx, sp_2k, UInt32(2063597569), String("hmx sp all M3 shard"))
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hmx=True,
        ](ctx, sp_32k, UInt32(2063597570), String("hmx sp top M3 shard 32k"))
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=16,
            n_kv_heads=1,
            head_dim=128,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hmx=True,
        ](ctx, sp_b8, UInt32(2063597571), String("hmx sp top M3 shard B=8"))
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
            selected_block_count=16,
            hmx=True,
        ](ctx, sp_2k, UInt32(2063597572), String("hmx sp all M3 full"))
        all_ok &= run_kvquant[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=64,
            n_kv_heads=4,
            head_dim=128,
            page_size=128,
            local_window=0,
            fmt=FMT_MXINT8,
            selected_block_count=16,
            selection=SELECT_ROW_SUBSETS,
            hmx=True,
        ](ctx, sp_b8, UInt32(2063597573), String("hmx sp top M3 full B=8"))

        # Unit slots on the HVX decode kernel (int8 and MXINT8): cores per
        # (token, KV head) unit, draft tokens as units of their own, -1 inside
        # the lists.
        comptime for fmt in [FMT_INT8, FMT_MXINT8]:
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=1,
                hvx_unit_cores=1,
            ](
                ctx,
                sp_b8,
                UInt32(2080374785),
                String("unit top M3 shard B=8 g=1"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=1,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(2080374786),
                String("unit top M3 shard B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=1,
                hvx_unit_cores=16,
            ](
                ctx,
                sp_b8,
                UInt32(2080374787),
                String("unit top M3 shard B=8 g=16"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=1,
                hvx_unit_cores=1,
            ](
                ctx,
                sp_b8,
                UInt32(2080374788),
                String("unit holes M3 shard B=8 g=1"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=1,
                hvx_unit_cores=1,
            ](
                ctx,
                sp_b8,
                UInt32(2080374789),
                String("unit top M3 full B=8 g=1"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=1,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(2080374790),
                String("unit holes M3 shard B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=1,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(2080374791),
                String("unit top M3 full B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=2,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_32k,
                UInt32(2080374792),
                String("unit spec T=2 M3 shard g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=5,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_32k,
                UInt32(2080374793),
                String("unit spec T=5 M3 shard g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=3,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_2k,
                UInt32(2080374794),
                String("unit spec T=3 M3 full g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=5,
                hvx_unit_cores=1,
            ](
                ctx,
                sp_b8,
                UInt32(1240001),
                String("unit spec T=5 M3 full B=8 g=1"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=3,
                hvx_unit_cores=0,
            ](
                ctx,
                sp_b8,
                UInt32(1240002),
                String("default spec T=3 M3 shard B=8 g=0"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_ROW_SUBSETS,
                tokens=5,
                hvx_unit_cores=0,
            ](
                ctx,
                sp_b8,
                UInt32(1240003),
                String("default spec T=5 M3 full B=8 g=0"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=1,
                hvx_unit_cores=2,
            ](
                ctx,
                sp_b8,
                UInt32(1240004),
                String("unit holes M3 shard B=8 g=2"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=1,
                hvx_unit_cores=8,
            ](
                ctx,
                sp_b8,
                UInt32(1240005),
                String("unit holes M3 shard B=8 g=8"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=3,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(1240006),
                String("unit holes spec T=3 M3 shard B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_HOLES,
                tokens=3,
                hvx_unit_cores=0,
            ](
                ctx,
                sp_b8,
                UInt32(1240007),
                String("default holes spec T=3 M3 shard B=8 g=0"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                tokens=1,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(1240008),
                String("unit empty rows M3 shard B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                tokens=1,
                hvx_unit_cores=0,
            ](
                ctx,
                sp_b8,
                UInt32(1240009),
                String("default empty rows M3 shard B=8 g=0"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=16,
                n_kv_heads=1,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                tokens=3,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(1240010),
                String("unit empty rows spec T=3 M3 shard B=8 g=4"),
            )
            all_ok &= run_kvquant[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=64,
                n_kv_heads=4,
                head_dim=128,
                page_size=128,
                local_window=0,
                fmt=fmt,
                selected_block_count=16,
                selection=SELECT_EMPTY_ROWS,
                tokens=1,
                hvx_unit_cores=4,
            ](
                ctx,
                sp_b8,
                UInt32(1240011),
                String("unit empty rows M3 full B=8 g=4"),
            )

        print()
        print("==== summary ====")
        print(
            "  quantized-KV decode correctness: ", "PASS" if all_ok else "FAIL"
        )
        comptime if SCALE_INDEX_PERTURB != 0:
            print(
                "  NOTE: SCALE_INDEX_PERTURB is non-zero -- every"
                " per-slot-distinct scale case MUST report FAIL above."
            )
        if not all_ok:
            exit(1)
