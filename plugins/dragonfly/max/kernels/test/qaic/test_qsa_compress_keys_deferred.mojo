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
# Correctness: the QSA index-key compression in deferred-KV mode vs pointer
# mode.
#
# Every case runs the SAME inputs through the pointer-mode kernel and the
# deferred-mode kernel (the pool as a `DeferredBuffer` the launch maps none
# of) and requires bit-identical outputs: the mapping changes where the DMA
# reads come from, not the math. Covers the fp16 pool the
# `attention.qsa.compress_keys.paged` op reads, and the int8 codes + fp16
# scales leaves the fused `qwen4_exp.qsa_layer` op reads (one-plane codes,
# `qsa_compress_keys_pool_npu` with `INCREMENTAL`, the pooled rows).

from std.math import ceildiv, cos, sin
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max import NPUExecutionConfiguration
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.qsa.compress_keys import (
    qsa_compress_keys_npu_dispatch,
    QSA_DEFERRED_KV_FITS,
    qsa_compress_keys_pool_npu,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime DTYPE = DType.float16
comptime EPS = Float32(1e-6)
comptime NUM_LAYERS = 2
comptime LAYER_IDX = 1

comptime LUT_REVERSED: Int = 0
comptime LUT_CONTIGUOUS: Int = 1


struct Rng:
    """A tiny deterministic LCG, so the test needs no shared helpers."""

    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_unit(mut self) -> Float32:
        self.s = self.s * UInt32(1103515245) + UInt32(12345)
        return Float32((self.s >> 8) & UInt32(0xFFFF)) / Float32(65535.0)


def _fill_freqs[rotary_dim: Int](dst: MutPointer[Float32, _], positions: Int):
    """Interleaved cos/sin rows, `rotary_dim` values per position."""
    for pos in range(positions):
        for i in range(rotary_dim // 2):
            var angle = Float32(pos) / Float32(1 << (i % 7 + 3))
            dst.unsafe_offset(pos * rotary_dim + 2 * i)[] = cos(angle)
            dst.unsafe_offset(pos * rotary_dim + 2 * i + 1)[] = sin(angle)


def _run_fp16_case[
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    page_size: Int,
    lut_kind: Int,
](counts: List[Int], seed: UInt32, label: String,) raises -> Bool:
    """Compresses one fp16-cache batch in both modes and bit-compares."""
    var batch = len(counts)
    var pages_per_seq = 0
    for b in range(batch):
        pages_per_seq = max(pages_per_seq, ceildiv(counts[b], page_size))
    var num_pages = batch * pages_per_seq
    var max_blocks = 0
    for b in range(batch):
        max_blocks = max(max_blocks, ceildiv(counts[b], ratio))
    var kv_elems = num_pages * 2 * NUM_LAYERS * page_size * head_dim
    var out_elems = batch * max_blocks * head_dim

    var rng = Rng(seed)
    var kv_host = List(length=kv_elems, fill=Scalar[DTYPE](0))
    for i in range(kv_elems):
        kv_host[i] = Scalar[DTYPE](rng.next_unit() - 0.5)
    var gamma_host = List(length=head_dim, fill=Scalar[DTYPE](1.0))
    var freqs_host = List(
        length=max_blocks * ratio * rotary_dim, fill=Float32(0)
    )
    _fill_freqs[rotary_dim](freqs_host.unsafe_ptr(), max_blocks * ratio)
    var counts_host = List(length=batch, fill=Int32(0))
    for b in range(batch):
        counts_host[b] = Int32(counts[b])
    var lut_host = List(length=batch * pages_per_seq, fill=UInt32(0))
    for b in range(batch):
        for p in range(pages_per_seq):
            var page: Int
            comptime if lut_kind == LUT_REVERSED:
                # Physical pages in reverse, so the lookup cannot be skipped.
                page = b * pages_per_seq + pages_per_seq - 1 - p
            else:
                # Consecutive physical pages, so the page map's runs grow
                # past one page.
                page = b * pages_per_seq + p
            lut_host[b * pages_per_seq + p] = UInt32(page)

    var got_ptr = List(length=out_elems, fill=Scalar[DTYPE](0))
    var got_def = List(length=out_elems, fill=Scalar[DTYPE](0))
    with DeviceContext.qaic() as ctx:
        var kv_d = ctx.enqueue_create_buffer[DTYPE](kv_elems)
        var lut_d = ctx.enqueue_create_buffer[.uint32](batch * pages_per_seq)
        var gamma_d = ctx.enqueue_create_buffer[DTYPE](head_dim)
        var freqs_d = ctx.enqueue_create_buffer[.float32](
            max_blocks * ratio * rotary_dim
        )
        var counts_d = ctx.enqueue_create_buffer[.int32](batch)
        var out_ptr_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
        var out_def_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
        # The same sentinel in both, so the padding rows the compress leaves
        # untouched compare equal too.
        out_ptr_d.enqueue_fill(Scalar[DTYPE](-7.0))
        out_def_d.enqueue_fill(Scalar[DTYPE](-7.0))
        ctx.enqueue_copy(kv_d, kv_host)
        ctx.enqueue_copy(lut_d, lut_host)
        ctx.enqueue_copy(gamma_d, gamma_host)
        ctx.enqueue_copy(freqs_d, freqs_host)
        ctx.enqueue_copy(counts_d, counts_host)
        ctx.synchronize()

        qsa_compress_keys_npu_dispatch[
            DTYPE, DType.float32, head_dim, rotary_dim, ratio
        ](
            out_ptr_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            kv_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_blocks,
            page_size,
            pages_per_seq,
            NUM_LAYERS,
            LAYER_IDX,
            EPS,
            ctx,
        )
        qsa_compress_keys_npu_dispatch[
            DTYPE, DType.float32, head_dim, rotary_dim, ratio, True
        ](
            out_def_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
                count=kv_elems,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_blocks,
            page_size,
            pages_per_seq,
            NUM_LAYERS,
            LAYER_IDX,
            EPS,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got_ptr, out_ptr_d)
        ctx.enqueue_copy(got_def, out_def_d)
        ctx.synchronize()

    var mismatches = 0
    for i in range(out_elems):
        if got_ptr[i].to_bits() != got_def[i].to_bits():
            mismatches += 1
    var ok = mismatches == 0
    print(
        "  ",
        label,
        " fp16: bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = kv_host^
    _ = got_ptr^
    _ = got_def^
    return ok


def _pool_i8_ptr_kernel[
    head_dim: Int, rotary_dim: Int, ratio: Int
](
    pool: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    # The int8 codes ride behind the fp16-typed pointer, as the fused layer
    # op passes them.
    codes: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
    pool_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """The pooled int8 compress, pointer mode, from a host launch."""
    qsa_compress_keys_pool_npu[
        DTYPE,
        DType.float32,
        head_dim,
        rotary_dim,
        ratio,
        DRAGONFLY_NUM_CORES,
        True,
    ](
        pool,
        rows,
        gamma,
        freqs,
        key_counts,
        cache_lengths,
        codes,
        lut,
        batch,
        max_blocks,
        pool_stride,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        rope_base,
        scales,
        True,
    )


def _pool_i8_deferred_kernel[
    head_dim: Int, rotary_dim: Int, ratio: Int
](
    pool: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    codes: DeferredBuffer[DType.int8],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
    pool_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    scales: DeferredBuffer[DTYPE],
):
    """The pooled int8 compress, deferred-KV mode, from a host launch."""
    qsa_compress_keys_pool_npu[
        DTYPE,
        DType.float32,
        head_dim,
        rotary_dim,
        ratio,
        DRAGONFLY_NUM_CORES,
        True,
        True,
        DType.int8,
    ](
        pool,
        rows,
        gamma,
        freqs,
        key_counts,
        cache_lengths,
        codes,
        lut,
        batch,
        max_blocks,
        pool_stride,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        rope_base,
        scales,
        True,
    )


def _run_i8_case[
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    page_size: Int,
    lut_kind: Int,
](
    cache_lengths: List[Int],
    key_counts: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Compresses one int8-codes batch in both modes and bit-compares.

    The pooled, `INCREMENTAL` variant the fused layer op takes: only the
    blocks this forward completes are compressed, into the pool rows
    `out_rows` names. The codes and scales leaves are the int8 index cache
    Qwen3.8 declares at tensor-parallel serving sizes.
    """
    comptime nblk = head_dim // mxint8_block[head_dim]()
    var batch = len(cache_lengths)
    var pages_per_seq = 0
    for b in range(batch):
        pages_per_seq = max(pages_per_seq, ceildiv(key_counts[b], page_size))
    var num_pages = batch * pages_per_seq
    var max_blocks = 0
    for b in range(batch):
        max_blocks = max(max_blocks, ceildiv(key_counts[b], ratio))
    var codes_elems = num_pages * NUM_LAYERS * page_size * head_dim
    var scales_elems = num_pages * NUM_LAYERS * page_size * nblk
    var out_elems = batch * max_blocks * head_dim

    var rng = Rng(seed)
    var codes_host = List(length=codes_elems, fill=Int8(0))
    for i in range(codes_elems):
        codes_host[i] = Int8(Int(rng.next_unit() * 200) - 100)
    # A distinct power-of-two scale per (page, layer, row, block): a scale
    # read from the wrong page or row changes the dequantized keys.
    var scales_host = List(length=scales_elems, fill=Scalar[DTYPE](1.0))
    for i in range(scales_elems):
        var e = Int((UInt32(i) * UInt32(2654435761)) >> 28) % 5
        scales_host[i] = Scalar[DTYPE](Float32(1 << e) * 0.25)
    var gamma_host = List(length=head_dim, fill=Scalar[DTYPE](1.0))
    var freqs_host = List(
        length=max_blocks * ratio * rotary_dim, fill=Float32(0)
    )
    _fill_freqs[rotary_dim](freqs_host.unsafe_ptr(), max_blocks * ratio)
    var counts_host = List(length=batch, fill=Int32(0))
    var clen_host = List(length=batch, fill=UInt32(0))
    for b in range(batch):
        counts_host[b] = Int32(key_counts[b])
        clen_host[b] = UInt32(cache_lengths[b])
    var lut_host = List(length=batch * pages_per_seq, fill=UInt32(0))
    for b in range(batch):
        for p in range(pages_per_seq):
            var page: Int
            comptime if lut_kind == LUT_REVERSED:
                page = b * pages_per_seq + pages_per_seq - 1 - p
            else:
                page = b * pages_per_seq + p
            lut_host[b * pages_per_seq + p] = UInt32(page)
    var rows_host = List(length=batch, fill=UInt32(0))
    for b in range(batch):
        rows_host[b] = UInt32(batch - 1 - b)

    var got_ptr = List(length=out_elems, fill=Scalar[DTYPE](0))
    var got_def = List(length=out_elems, fill=Scalar[DTYPE](0))
    with DeviceContext.qaic() as ctx:
        var codes_d = ctx.enqueue_create_buffer[.int8](codes_elems)
        var scales_d = ctx.enqueue_create_buffer[DTYPE](scales_elems)
        var lut_d = ctx.enqueue_create_buffer[.uint32](batch * pages_per_seq)
        var gamma_d = ctx.enqueue_create_buffer[DTYPE](head_dim)
        var freqs_d = ctx.enqueue_create_buffer[.float32](
            max_blocks * ratio * rotary_dim
        )
        var counts_d = ctx.enqueue_create_buffer[.int32](batch)
        var clen_d = ctx.enqueue_create_buffer[.uint32](batch)
        var rows_d = ctx.enqueue_create_buffer[.uint32](batch)
        var rope_base_d = ctx.enqueue_create_buffer[.int32](batch)
        var out_ptr_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
        var out_def_d = ctx.enqueue_create_buffer[DTYPE](out_elems)
        # The same sentinel in both, so the padding rows the compress leaves
        # untouched compare equal too.
        out_ptr_d.enqueue_fill(Scalar[DTYPE](-7.0))
        out_def_d.enqueue_fill(Scalar[DTYPE](-7.0))
        ctx.enqueue_copy(codes_d, codes_host)
        ctx.enqueue_copy(scales_d, scales_host)
        ctx.enqueue_copy(lut_d, lut_host)
        ctx.enqueue_copy(gamma_d, gamma_host)
        ctx.enqueue_copy(freqs_d, freqs_host)
        ctx.enqueue_copy(counts_d, counts_host)
        ctx.enqueue_copy(clen_d, clen_host)
        ctx.enqueue_copy(rows_d, rows_host)
        rope_base_d.enqueue_fill(Int32(0))
        ctx.synchronize()

        # `Bool` is not device-passable, so the i8 flag rides inside the
        # wrapper kernels rather than as a launch argument.
        comptime ptr_kernel = _pool_i8_ptr_kernel[head_dim, rotary_dim, ratio]
        comptime def_kernel = _pool_i8_deferred_kernel[
            head_dim, rotary_dim, ratio
        ]
        var ptr_compiled = ctx.compile_function[ptr_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            ptr_compiled,
            out_ptr_d.unsafe_ptr().as_unsafe_any_origin(),
            rows_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr()
            .unsafe_bitcast[Scalar[DTYPE]]()
            .as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_blocks,
            max_blocks,
            page_size,
            pages_per_seq,
            NUM_LAYERS,
            LAYER_IDX,
            EPS,
            rope_base_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
        )
        var def_compiled = ctx.compile_function[def_kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            def_compiled,
            out_def_d.unsafe_ptr().as_unsafe_any_origin(),
            rows_d.unsafe_ptr().as_unsafe_any_origin(),
            gamma_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            counts_d.unsafe_ptr().as_unsafe_any_origin(),
            clen_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DType.int8](
                unsafe_device_ptr=codes_d.unsafe_ptr().as_unsafe_any_origin(),
                count=codes_elems,
            ),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            max_blocks,
            max_blocks,
            page_size,
            pages_per_seq,
            NUM_LAYERS,
            LAYER_IDX,
            EPS,
            rope_base_d.unsafe_ptr().as_unsafe_any_origin(),
            DeferredBuffer[DTYPE](
                unsafe_device_ptr=scales_d.unsafe_ptr().as_unsafe_any_origin(),
                count=scales_elems,
            ),
        )
        ctx.synchronize()
        ctx.enqueue_copy(got_ptr, out_ptr_d)
        ctx.enqueue_copy(got_def, out_def_d)
        ctx.synchronize()

    var mismatches = 0
    for i in range(out_elems):
        if got_ptr[i].to_bits() != got_def[i].to_bits():
            mismatches += 1
    var ok = mismatches == 0
    print(
        "  ",
        label,
        " int8: bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = codes_host^
    _ = scales_host^
    _ = got_ptr^
    _ = got_def^
    return ok


def main() raises:
    print("== test_qsa_compress_keys_deferred: deferred vs pointer ==")
    comptime if not QSA_DEFERRED_KV_FITS:
        print("SKIP: the deferred compressor doesn't fit this target")
    else:
        var all_ok = True
        # The fp16 op's shape: whole pages of raw keys, several blocks per page.
        all_ok = all_ok and _run_fp16_case[128, 64, 4, 32, LUT_REVERSED](
            [96, 70, 32], UInt32(0x5EED2001), String("batch 3")
        )
        # Page 6, ratio 4: block 1 (tokens 4..7) straddles a page boundary.
        # Also a one-sequence decode step.
        all_ok = all_ok and _run_fp16_case[128, 64, 4, 6, LUT_REVERSED](
            [13], UInt32(0x5EED2002), String("straddling block")
        )
        # Consecutive physical pages: the page map's runs grow past one page.
        all_ok = all_ok and _run_fp16_case[128, 64, 4, 32, LUT_CONTIGUOUS](
            [96, 70, 32], UInt32(0x5EED2005), String("contiguous table")
        )
        # One block per page (page_size == ratio): a lookup per block, and runs
        # that stop at every reversed table entry. The pool fits one granule
        # window; the large test covers eviction.
        all_ok = all_ok and _run_fp16_case[128, 64, 4, 4, LUT_REVERSED](
            [1152], UInt32(0x5EED2006), String("page per block")
        )
        # The int8 leaves: an incremental window on top of a cached prefix.
        all_ok = all_ok and _run_i8_case[128, 64, 4, 32, LUT_REVERSED](
            [64, 32], [96, 64], UInt32(0x5EED2003), String("incremental")
        )
        all_ok = all_ok and _run_i8_case[256, 128, 4, 128, LUT_CONTIGUOUS](
            [512], [640], UInt32(0x5EED2004), String("qwen shape")
        )
        if not all_ok:
            print("FAIL")
            exit(1)
        print("PASS")
