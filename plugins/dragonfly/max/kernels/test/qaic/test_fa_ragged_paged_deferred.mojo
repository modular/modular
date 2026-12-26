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

# Correctness: the paged prefill body in its uncapped KV modes vs pointer
# mode.
#
# Every case runs the SAME inputs through `flash_attention_ragged_paged` (the
# runtime-mapped cache) and `flash_attention_ragged_paged_deferred` with the
# cache as a `DeferredBuffer` the launch maps none of and, on AI200, with
# `dma_kv` (the cache as a `DMAPointer` the launch maps as HSV39), and
# requires bit-identical outputs. Covers prefill on top of an existing cache,
# chunks whose rows span many pages, sliding windows, batch > 1 and a
# scattered page table.
#
# On AI200 the steps pointer mode cannot take -- more than 32 rows, and
# lookup tables past 32 * 1024 entries -- also run through
# `attention.mha.ragged.paged`'s DMA-KV dispatch and are checked against an
# fp32 host reference: 128 rows over 2056-page tables, decode and ragged
# prefill, with one row of 1030 live pages.

from layout import TileTensor, row_major
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, exp as std_exp, sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import is_aic200

from builtin_kernels.qaic.attention._mha_per_tile import (
    _FA_PAGED_DMA_MAX_BATCH,
    _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ,
    FA_NUM_CORES,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    flash_attention_ragged_paged_deferred,
    flash_attention_ragged_paged_dispatch,
)
from builtin_kernels.qaic.kv_cache.deferred import KVCacheArg
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime LUT_CONTIGUOUS: Int = 0
comptime LUT_SCATTERED: Int = 1


struct Rng:
    """A tiny deterministic LCG, so the test needs no shared helpers."""

    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_unit(mut self) -> Float32:
        self.s = self.s * 1103515245 + UInt32(12345)
        return Float32((self.s >> 8) & UInt32(0xFFFF)) / Float32(65535.0)


def fa_ragged_paged_ptr_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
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


def fa_ragged_paged_uncapped_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
    dma: Bool = False,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv: KVCacheArg[DType.float16, not dma, dma],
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
    flash_attention_ragged_paged_deferred[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
        dma_kv=dma,
    ](
        q,
        kv,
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


comptime _KVPoolArg[dma: Bool] = DeviceBuffer[
    DType.float16
] if dma else DeferredBuffer[DType.float16]


def _kv_arg[dma: Bool](kv: DeviceBuffer[DType.float16]) -> _KVPoolArg[dma]:
    """The pool as the uncapped kernel's argument: the buffer itself in DMA-KV
    mode, so the launch maps it whole as HSV39, else unmapped."""
    comptime if dma:
        return rebind_var[_KVPoolArg[dma]](kv)
    else:
        return rebind_var[_KVPoolArg[dma]](qaic_deferred(kv))


def _run_uncapped[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    dma: Bool,
    local_window: Int = 0,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
](
    ctx: DeviceContext,
    q_dev: DeviceBuffer[DType.float16],
    kv_dev: DeviceBuffer[DType.float16],
    qoffs_dev: DeviceBuffer[DType.uint32],
    clens_dev: DeviceBuffer[DType.uint32],
    lut_dev: DeviceBuffer[DType.uint32],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: Int,
    batch_size: Int,
    o_elems: Int,
) raises -> List[Float16]:
    """Runs one prefill step in deferred mode or, with `dma`, DMA-KV mode,
    and returns its output."""
    comptime kernel = fa_ragged_paged_uncapped_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        local_window=local_window,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
        dma=dma,
    ]
    comptime FA_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=n_kv_heads, multicast_kv=False
    ]()
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        compiled,
        q_dev,
        _kv_arg[dma](kv_dev),
        o_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )
    var o_host = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()
    return o_host^


def _report(
    label: String,
    mode: StaticString,
    want: List[Float16],
    got: List[Float16],
) -> Bool:
    var mismatches = 0
    for i in range(len(want)):
        if want[i].to_bits() != got[i].to_bits():
            mismatches += 1
    var ok = mismatches == 0
    print(
        "  ",
        label,
        " [",
        mode,
        "] bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    return ok


def run_deferred_vs_ptr[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    //,
    batch_size: Int,
    num_layers: Int,
    layer_idx: Int,
    local_window: Int = 0,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
    lut_kind: Int = LUT_CONTIGUOUS,
    dma_arm: Bool = True,
](
    ctx: DeviceContext,
    q_lens: Array[Int, batch_size],
    cache_lens_prior: Array[Int, batch_size],
    num_blocks: Int,
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs one prefill shape in both modes and bit-compares the outputs.

    `cache_lens_prior[b]` is the pre-step length; the kernel adds `q_lens[b]`
    internally, so both modes derive the same kv length.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime FA_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window, n_kv_heads=Hkv, multicast_kv=False
    ]()

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])
        cache_lengths_host[b] = UInt32(cache_lens_prior[b])
    var total_q_S = Int(q_offsets_host[batch_size])

    var max_pages_per_seq = 0
    for b in range(batch_size):
        var pages_b = ceildiv(cache_lens_prior[b] + q_lens[b], PS)
        if pages_b > max_pages_per_seq:
            max_pages_per_seq = pages_b
    if max_pages_per_seq == 0:
        max_pages_per_seq = 1

    # The page table: contiguous rows name consecutive blocks; scattered rows
    # name every other block, so no two adjacent entries are consecutive.
    var kv_lookup_host = List(
        length=batch_size * max_pages_per_seq, fill=UInt32(0)
    )
    for b in range(batch_size):
        var pages_b = ceildiv(cache_lens_prior[b] + q_lens[b], PS)
        for p in range(pages_b):
            var block: Int
            comptime if lut_kind == LUT_CONTIGUOUS:
                block = b * max_pages_per_seq + p
            else:
                block = b * 2 * max_pages_per_seq + 2 * p
            kv_lookup_host[b * max_pages_per_seq + p] = UInt32(block)

    var q_elems = total_q_S * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = q_elems

    var rng = Rng(seed)
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_blocks_elems, fill=Float16(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_blocks_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_ptr_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    ctx.synchronize()

    comptime ptr_kernel = fa_ragged_paged_ptr_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
    ]
    var ptr_compiled = ctx.compile_function[ptr_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        ptr_compiled,
        q_dev,
        kv_dev,
        o_ptr_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )

    var o_def_host = _run_uncapped[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        dma=False,
        local_window=local_window,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
    ](
        ctx,
        q_dev,
        kv_dev,
        qoffs_dev,
        clens_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        o_elems,
    )
    var o_ptr_host = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_ptr_host, o_ptr_dev)
    ctx.synchronize()
    var ok = _report(label, "deferred", o_ptr_host, o_def_host)
    comptime if is_aic200() and dma_arm:
        var o_dma_host = _run_uncapped[
            num_cores=num_cores,
            n_heads=H,
            n_kv_heads=Hkv,
            head_dim=D,
            page_size=PS,
            dma=True,
            local_window=local_window,
        ](
            ctx,
            q_dev,
            kv_dev,
            qoffs_dev,
            clens_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            o_elems,
        )
        ok = _report(label, "dma", o_ptr_host, o_dma_host) and ok
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    return ok


# The DMA-KV dispatch cases' geometry: one layer, so a block is 256 KiB, and
# their pool of 1280 blocks (320 MiB) holds the longest case.
comptime WIDE_H: Int = 8
comptime WIDE_HKV: Int = 2
comptime WIDE_D: Int = 256
comptime WIDE_PS: Int = 128
comptime WIDE_BLOCK_ELEMS: Int = 2 * WIDE_PS * WIDE_HKV * WIDE_D
comptime WIDE_POOL_BLOCKS: Int = 1280
# What a block named by a table entry past a row's live pages holds: a key
# and a value far from the live ones, so a read of one moves the output far
# past the tolerance.
comptime POISON_K: Float16 = 4.0
comptime POISON_V: Float16 = 64.0


def paged_reference_fp32(
    q: ImmPointer[Float16, _],
    pool: ImmPointer[Float16, _],
    o_ref: MutPointer[Float32, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    lut: ImmPointer[UInt32, _],
    table_width: Int,
    batch_size: Int,
    scale: Float32,
):
    """Computes causal attention per query row and head over the one-layer
    paged pool `[blocks, 2, WIDE_PS, WIDE_HKV, WIDE_D]`, reading every key
    through the lookup table. `cache_lengths` is the pre-step length."""
    comptime H = WIDE_H
    comptime D = WIDE_D
    comptime row_stride = WIDE_HKV * D
    comptime v_off = WIDE_PS * row_stride
    for b in range(batch_size):
        var start = Int(q_offsets.unsafe_offset(b)[])
        var q_len = Int(q_offsets.unsafe_offset(b + 1)[]) - start
        var prior = Int(cache_lengths.unsafe_offset(b)[])
        var kv_len = prior + q_len
        var scores = List(length=kv_len, fill=Float32(0))
        var key_base = List(length=kv_len, fill=0)
        for c in range(kv_len):
            var page, row = divmod(c, WIDE_PS)
            var block = Int(lut.unsafe_offset(b * table_width + page)[])
            key_base[c] = block * WIDE_BLOCK_ELEMS + row * row_stride
        for h in range(H):
            var kv_off = (h // (H // WIDE_HKV)) * D
            for t in range(q_len):
                var q_row = q.unsafe_offset((start + t) * H * D + h * D)
                var seen = prior + t + 1
                var max_s = Float32(-1.0e30)
                for c in range(seen):
                    var k = pool.unsafe_offset(key_base[c] + kv_off)
                    var acc = Float32(0)
                    for d in range(D):
                        acc += (
                            q_row.unsafe_offset(d)[].cast[.float32]()
                            * k.unsafe_offset(d)[].cast[.float32]()
                        )
                    scores[c] = acc * scale
                    max_s = max(max_s, scores[c])
                var ssum = Float32(0)
                for c in range(seen):
                    scores[c] = std_exp(scores[c] - max_s)
                    ssum += scores[c]
                var o_row = o_ref.unsafe_offset((start + t) * H * D + h * D)
                for d in range(D):
                    o_row.unsafe_offset(d)[] = 0
                for c in range(seen):
                    var w = scores[c] / ssum
                    var v = pool.unsafe_offset(key_base[c] + v_off + kv_off)
                    for d in range(D):
                        o_row.unsafe_offset(d)[] += (
                            w * v.unsafe_offset(d)[].cast[.float32]()
                        )


def run_dispatch_vs_reference[
    batch_size: Int,
    total_q: Int,
    table_width: Int,
](
    ctx: DeviceContext,
    pool_dev: DeviceBuffer[DType.float16],
    q_lens: List[Int],
    cache_lens_prior: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs one step through the DMA-KV `attention.mha.ragged.paged` dispatch
    and checks it against `paged_reference_fp32`.

    An all-decode step takes the decode body, any other the prefill body,
    both at the DMA-KV caps. Each row's table holds its live pages first and
    names a poison block in every later entry, so a body that reads the
    table at a wrong stride or past a row's pages fails. `pool_dev` holds
    `WIDE_POOL_BLOCKS` blocks.
    """
    comptime H = WIDE_H
    comptime D = WIDE_D
    comptime PS = WIDE_PS
    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    var lut_host = List(length=batch_size * table_width, fill=UInt32(0))
    var live_blocks = 0
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_lens[b])
        cache_lengths_host[b] = UInt32(cache_lens_prior[b])
        var pages = ceildiv(cache_lens_prior[b] + q_lens[b], PS)
        if pages > table_width:
            raise Error(label, ": a row outgrows its table")
        for p in range(pages):
            lut_host[b * table_width + p] = UInt32(live_blocks)
            live_blocks += 1
    if Int(q_offsets_host[batch_size]) != total_q:
        raise Error(label, ": q_lens do not add up to total_q")
    var poison = live_blocks
    for b in range(batch_size):
        var pages = ceildiv(cache_lens_prior[b] + q_lens[b], PS)
        for p in range(pages, table_width):
            lut_host[b * table_width + p] = UInt32(poison)
    var case_blocks = live_blocks + 1
    if case_blocks > WIDE_POOL_BLOCKS:
        raise Error(label, ": case does not fit the DMA pool")

    var rng = Rng(seed)
    var q_host = List(length=total_q * H * D, fill=Float16(0))
    for i in range(total_q * H * D):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    var kv_host = List(length=case_blocks * WIDE_BLOCK_ELEMS, fill=Float16(0))
    for i in range(live_blocks * WIDE_BLOCK_ELEMS):
        kv_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(WIDE_BLOCK_ELEMS // 2):
        kv_host[poison * WIDE_BLOCK_ELEMS + i] = POISON_K
        kv_host[
            poison * WIDE_BLOCK_ELEMS + WIDE_BLOCK_ELEMS // 2 + i
        ] = POISON_V

    var scale = Float16(1.0) / Float16(std_sqrt(Float32(D)))
    var o_ref = List(length=total_q * H * D, fill=Float32(0))
    paged_reference_fp32(
        q_host.unsafe_ptr(),
        kv_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        q_offsets_host.unsafe_ptr(),
        cache_lengths_host.unsafe_ptr(),
        lut_host.unsafe_ptr(),
        table_width,
        batch_size,
        scale.cast[.float32](),
    )

    var case_view = pool_dev.create_sub_buffer[DType.float16](
        0, case_blocks * WIDE_BLOCK_ELEMS
    )
    var q_dev = ctx.enqueue_create_buffer[.float16](total_q * H * D)
    var o_dev = ctx.enqueue_create_buffer[.float16](total_q * H * D)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch_size * table_width)
    # A sentinel, so a row the kernel skips cannot pass for a result.
    var o_host = List(length=total_q * H * D, fill=Float16(-7.0))
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(case_view, kv_host)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    flash_attention_ragged_paged_dispatch[num_cores=FA_NUM_CORES, dma_kv=True](
        TileTensor(
            o_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[total_q, H, D](),
        ),
        TileTensor(
            q_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[total_q, H, D](),
        ),
        TileTensor(
            pool_dev.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin(),
            row_major[WIDE_POOL_BLOCKS, 2, 1, PS, WIDE_HKV, D](),
        ),
        TileTensor(
            qoffs_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size + 1](),
        ),
        TileTensor(
            clens_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size](),
        ),
        TileTensor(
            lut_dev.unsafe_ptr().as_unsafe_any_origin(),
            row_major[batch_size, table_width](),
        ),
        UInt32(0),
        scale,
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    # Bare `e > max_err` lets a NaN through; check `g != g` too.
    var max_err = Float32(0)
    for i in range(total_q * H * D):
        var g = o_host[i].cast[.float32]()
        var e = Float32(1.0e30) if g != g else abs(g - o_ref[i])
        max_err = max(max_err, e)
    # The fp16 floor `test_fa_ragged_paged` checks the same bodies against.
    var ok = max_err <= Float32(2.0e-3)
    print(
        "  ",
        label,
        " B=",
        batch_size,
        " rows=",
        total_q,
        " table=",
        table_width,
        " live_blocks=",
        live_blocks,
        " max_abs_err=",
        max_err,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^
    _ = o_host^
    return ok


def check_dispatch_rejects[
    batch_size: Int, table_width: Int
](
    ctx: DeviceContext, pool_dev: DeviceBuffer[DType.float16], label: String
) raises -> Bool:
    """Returns whether the DMA-KV dispatch's host check raises for a step past
    its caps, before any launch."""
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch_size * table_width)
    var raised = False
    try:
        flash_attention_ragged_paged_dispatch[
            num_cores=FA_NUM_CORES, dma_kv=True
        ](
            TileTensor(
                pool_dev.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin(),
                row_major[batch_size, WIDE_H, WIDE_D](),
            ),
            TileTensor(
                pool_dev.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin(),
                row_major[batch_size, WIDE_H, WIDE_D](),
            ),
            TileTensor(
                pool_dev.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin(),
                row_major[WIDE_POOL_BLOCKS, 2, 1, WIDE_PS, WIDE_HKV, WIDE_D](),
            ),
            TileTensor(
                qoffs_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size + 1](),
            ),
            TileTensor(
                qoffs_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size](),
            ),
            TileTensor(
                lut_dev.unsafe_ptr().as_unsafe_any_origin(),
                row_major[batch_size, table_width](),
            ),
            UInt32(0),
            Float16(1.0),
            ctx,
        )
    except e:
        raised = True
        print("  ", label, " raised: ", e)
    if not raised:
        print("  ", label, " did not raise FAIL")
    return raised


def run_wide_cases(ctx: DeviceContext) raises -> Bool:
    """The DMA-KV dispatch at its caps, past the 32-row, 32 * 1024-entry
    shared ones: 128 rows over the 128 x 2056 table, a 1 MiB VTCM copy,
    through both bodies. Row 7 has 1030 live pages, so its entries past 1024
    are read. Past the caps the host check raises before any launch."""
    var wide_pool = ctx.enqueue_create_buffer[.float16](
        WIDE_POOL_BLOCKS * WIDE_BLOCK_ELEMS
    )
    comptime W = _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ
    comptime B_MAX = _FA_PAGED_DMA_MAX_BATCH
    var dec_q = List(length=B_MAX, fill=1)
    var prior = List(length=B_MAX, fill=0)
    for b in range(B_MAX):
        prior[b] = (b * 53) % 384
    prior[7] = 1030 * 128 - 1
    var ok = run_dispatch_vs_reference[
        batch_size=B_MAX, total_q=B_MAX, table_width=W
    ](
        ctx,
        wide_pool,
        dec_q,
        prior,
        UInt32(0x5EED1103),
        String("decode body, 128 rows"),
    )
    var pre_q = List(length=B_MAX, fill=1)
    for b in range(B_MAX):
        pre_q[b] = 1 + b % 3
    ok = (
        run_dispatch_vs_reference[batch_size=B_MAX, total_q=255, table_width=W](
            ctx,
            wide_pool,
            pre_q,
            prior,
            UInt32(0x5EED1104),
            String("prefill body, 128 rows"),
        )
        and ok
    )
    ok = (
        check_dispatch_rejects[batch_size=B_MAX + 1, table_width=1](
            ctx, wide_pool, String("129 rows")
        )
        and ok
    )
    ok = (
        check_dispatch_rejects[batch_size=B_MAX, table_width=W + 1](
            ctx, wide_pool, String("128 x 2057 entries")
        )
        and ok
    )
    return ok


def main() raises:
    print("== test_fa_ragged_paged_deferred: deferred vs pointer ==")
    var all_ok = True
    comptime num_cores = DRAGONFLY_NUM_CORES
    with DeviceContext.qaic() as ctx:
        # Prefill on top of an existing cache: 64 new rows over 1920 resident
        # tokens. Nonzero layer index and layer count, so the deferred base
        # holds a real in-block offset.
        var q_lens_a = Array[Int, 1](fill=64)
        var cache_a = Array[Int, 1](fill=1920)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=3,
            layer_idx=1,
        ](ctx, q_lens_a, cache_a, 16, UInt32(0x5EED1001), String("on cache"))

        # Layer 0, KV head 0: the K base's in-block offset is 0.
        var q_lens_l0 = Array[Int, 1](fill=64)
        var cache_l0 = Array[Int, 1](fill=1920)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=3,
            layer_idx=0,
        ](ctx, q_lens_l0, cache_l0, 16, UInt32(0x5EED1005), String("layer 0"))

        # A chunk whose rows span many pages: 512 new rows over 3584 resident
        # tokens, 32 pages of walk.
        var q_lens_b = Array[Int, 1](fill=512)
        var cache_b = Array[Int, 1](fill=3584)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
        ](ctx, q_lens_b, cache_b, 32, UInt32(0x5EED1002), String("wide chunk"))

        # Sliding window 1024 over a deeper cache.
        var q_lens_c = Array[Int, 1](fill=128)
        var cache_c = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            local_window=1024,
        ](ctx, q_lens_c, cache_c, 32, UInt32(0x5EED1003), String("sliding"))

        # Batch of two rows with different lengths, scattered table (one run
        # per page, more runs than the map's slots).
        var q_lens_d: Array[Int, 2] = [64, 128]
        var cache_d: Array[Int, 2] = [1024, 512]
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=2,
            num_layers=2,
            layer_idx=1,
            lut_kind=LUT_SCATTERED,
        ](ctx, q_lens_d, cache_d, 32, UInt32(0x5EED1004), String("batch 2"))

        # Gemma 4's global-attention shape: one KV head of a 512-wide head
        # dim, the geometry the model's full-attention layers run.
        var q_lens_g = Array[Int, 1](fill=64)
        var cache_g = Array[Int, 1](fill=1920)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
        ](ctx, q_lens_g, cache_g, 16, UInt32(0x5EED1006), String("global"))

        # The page map at its assert minimum of slots, on a scattered table:
        # one run per page, so the map recycles its slots as it walks.
        var q_lens_m = Array[Int, 1](fill=128)
        var cache_m = Array[Int, 1](fill=1024)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            kv_map_slots=3,
            lut_kind=LUT_SCATTERED,
            dma_arm=False,
        ](ctx, q_lens_m, cache_m, 32, UInt32(0x5EED1007), String("min slots"))

        comptime if is_aic200():
            all_ok = run_wide_cases(ctx) and all_ok

    if not all_ok:
        raise Error("test_fa_ragged_paged_deferred failed")
    print("== test_fa_ragged_paged_deferred: PASS ==")
