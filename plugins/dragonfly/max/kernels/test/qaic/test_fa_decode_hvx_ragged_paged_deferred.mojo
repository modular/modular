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

# Correctness: the paged decode body in deferred-KV mode vs pointer mode.
#
# Every case runs the SAME inputs through `fa_decode_hvx_ragged_paged` (the
# runtime-mapped cache) and `fa_decode_hvx_ragged_paged_deferred` (the cache as
# a `DeferredBuffer` the launch maps none of) and requires bit-identical
# outputs. Covers the across-heads slice and the one-core-per-head fallback,
# sliding windows, batch > 1, scattered and shared-prefix page tables, small
# run caps, and a pool of several 16 MiB granules whose pages hop granules, so
# the page map evicts windows while the K/V ring is full. The window-exceeding
# pool lives in `test_fa_deferred_kv_large.mojo` (manual).

from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
    fa_decode_hvx_ragged_paged_deferred,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


# Page-table shapes the runner can build.
comptime LUT_CONTIGUOUS: Int = 0
comptime LUT_SCATTERED: Int = 1
comptime LUT_SHARED_PREFIX: Int = 2
comptime LUT_GRANULE_HOP: Int = 3


struct Rng:
    """A tiny deterministic LCG, so the test needs no shared helpers."""

    var s: UInt32

    def __init__(out self, seed: UInt32):
        self.s = seed

    def next_unit(mut self) -> Float32:
        self.s = self.s * 1103515245 + UInt32(12345)
        return Float32((self.s >> 8) & UInt32(0xFFFF)) / Float32(65535.0)


def fa_paged_decode_ptr_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    num_hvx_threads: Int = FA_DECODE_NUM_HVX,
    load_thread_id: Int = FA_DECODE_LOAD_THREAD_ID,
    kv_slice_across_heads: Bool = True,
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
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        num_hvx_threads=num_hvx_threads,
        load_thread_id=load_thread_id,
        kv_slice_across_heads=kv_slice_across_heads,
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


def fa_paged_decode_deferred_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    num_hvx_threads: Int = FA_DECODE_NUM_HVX,
    load_thread_id: Int = FA_DECODE_LOAD_THREAD_ID,
    kv_slice_across_heads: Bool = True,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_deferred: DeferredBuffer[DType.float16],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx_ragged_paged_deferred[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        num_hvx_threads=num_hvx_threads,
        load_thread_id=load_thread_id,
        kv_slice_across_heads=kv_slice_across_heads,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
    ](
        q,
        kv_deferred,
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
    kv_slice_across_heads: Bool = True,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
    lut_kind: Int = LUT_CONTIGUOUS,
](
    ctx: DeviceContext,
    kv_lens: Array[Int, batch_size],
    num_blocks: Int,
    seed: UInt32,
    label: String,
) raises -> Bool:
    """Runs one decode shape in both modes and bit-compares the outputs.

    `kv_lens[b]` is row b's kv length after the step; `cache_lengths` holds
    the pre-step value, so the kernel derives the same length in both modes.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim

    var max_pages_per_seq = 0
    for b in range(batch_size):
        var p = ceildiv(kv_lens[b], page_size)
        if p > max_pages_per_seq:
            max_pages_per_seq = p
    var total_q = batch_size
    var q_elems = total_q * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = q_elems

    var rng = Rng(seed)
    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_blocks_elems, fill=Float16(0))
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_blocks_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    for b in range(batch_size):
        q_offsets_host[b + 1] = UInt32(b + 1)
    var cache_lengths_host = List(length=batch_size, fill=UInt32(0))
    for b in range(batch_size):
        cache_lengths_host[b] = UInt32(kv_lens[b] - 1)

    # The page table. Every row's live pages name distinct blocks; the kinds:
    #   CONTIGUOUS    row b's page i -> block b * max_pages_per_seq + i, so a
    #                 row is one long run of consecutive block ids.
    #   SCATTERED     row b's page i -> block b * 2 * max_pages_per_seq + 2*i,
    #                 so no two adjacent entries name consecutive blocks; on a
    #                 pool of a granule or two they still share windows.
    #   SHARED_PREFIX every row names the SAME first pages, then its own tail,
    #                 so a window mapped for one row must serve the next.
    #   GRANULE_HOP   page j (row-major over rows) -> block 11*j % num_blocks:
    #                 with 1.5 MiB blocks each page lands a granule further.
    var lut_host = List(length=batch_size * max_pages_per_seq, fill=UInt32(0))
    for b in range(batch_size):
        for i in range(max_pages_per_seq):
            var block: Int
            comptime if lut_kind == LUT_CONTIGUOUS:
                block = b * max_pages_per_seq + i
            elif lut_kind == LUT_SCATTERED:
                block = b * 2 * max_pages_per_seq + 2 * i
            elif lut_kind == LUT_GRANULE_HOP:
                block = (11 * (b * max_pages_per_seq + i)) % num_blocks
            else:
                if i < max_pages_per_seq // 2:
                    block = i
                else:
                    block = (
                        max_pages_per_seq
                        + b * ceildiv(max_pages_per_seq, 2)
                        + (i - max_pages_per_seq // 2)
                    )
            lut_host[b * max_pages_per_seq + i] = UInt32(block)

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_ptr_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_def_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(clen_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime ptr_kernel = fa_paged_decode_ptr_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        kv_slice_across_heads=kv_slice_across_heads,
    ]
    var ptr_compiled = ctx.compile_function[ptr_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores,
            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
        ),
        ptr_compiled,
        q_dev,
        kv_dev,
        o_ptr_dev,
        qoff_dev,
        clen_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )

    comptime def_kernel = fa_paged_decode_deferred_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
        kv_slice_across_heads=kv_slice_across_heads,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
    ]
    var def_compiled = ctx.compile_function[def_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores,
            core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
        ),
        def_compiled,
        q_dev,
        qaic_deferred(kv_dev),
        o_def_dev,
        qoff_dev,
        clen_dev,
        lut_dev,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
    )
    ctx.synchronize()

    var o_ptr_host = List(length=o_elems, fill=Float16(0))
    var o_def_host = List(length=o_elems, fill=Float16(0))
    ctx.enqueue_copy(o_ptr_host, o_ptr_dev)
    ctx.enqueue_copy(o_def_host, o_def_dev)
    ctx.synchronize()

    var mismatches = 0
    for i in range(o_elems):
        if o_ptr_host[i].to_bits() != o_def_host[i].to_bits():
            mismatches += 1
    var ok = mismatches == 0
    print(
        "  ",
        label,
        " D=",
        D,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " B=",
        batch_size,
        " bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = o_ptr_host^
    _ = o_def_host^
    return ok


def main() raises:
    print("== test_fa_decode_hvx_ragged_paged_deferred: deferred vs pointer ==")
    var all_ok = True
    comptime num_cores = DRAGONFLY_NUM_CORES
    with DeviceContext.qaic() as ctx:
        # Full-attention layer shape (one KV head per device): the
        # across-heads slice engages at >= 16 live tiles. Nonzero layer index
        # and layer count, so the deferred base holds a real in-block offset.
        var kv_slice = Array[Int, 1](fill=4096)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            num_layers=4,
            layer_idx=2,
        ](
            ctx,
            kv_slice,
            32,
            UInt32(0x5EED0001),
            String("slice 32 tiles"),
        )

        # Layer 0, KV head 0: the K base's in-block offset is 0.
        var kv_layer0 = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            num_layers=4,
            layer_idx=0,
        ](
            ctx,
            kv_layer0,
            16,
            UInt32(0x5EED0005),
            String("layer 0"),
        )

        # Below the slice threshold: the one-core-per-head fallback.
        var kv_fallback = Array[Int, 1](fill=1024)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=512,
            page_size=128,
            batch_size=1,
            num_layers=4,
            layer_idx=2,
        ](
            ctx,
            kv_fallback,
            8,
            UInt32(0x5EED0002),
            String("fallback 8 tiles"),
        )

        # Sliding window 1024 over a deeper cache.
        var kv_window = Array[Int, 1](fill=4096)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=4,
            layer_idx=1,
            local_window=1024,
        ](
            ctx,
            kv_window,
            32,
            UInt32(0x5EED0003),
            String("sliding 1024"),
        )

        # Batch of mixed lengths, contiguous tables.
        var kv_b4: Array[Int, 4] = [1024, 2048, 1536, 512]
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=4,
            num_layers=3,
            layer_idx=1,
        ](
            ctx,
            kv_b4,
            64,
            UInt32(0x5EED0004),
            String("batch 4"),
        )

        # Scattered table: no two adjacent entries name consecutive blocks.
        # The 8 MiB pool fits one or two granule windows, so the run
        # extension never grows past a page and nothing is evicted.
        var kv_scatter = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            lut_kind=LUT_SCATTERED,
        ](
            ctx,
            kv_scatter,
            32,
            UInt32(0x5EED0005),
            String("scattered lut"),
        )

        # The page map at its assert minimum of slots on the scattered table.
        # The pool is one or two granules, so the windows fit those slots;
        # "granule hop" below drives the evictions.
        var kv_min_slots = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            kv_map_slots=4,
            lut_kind=LUT_SCATTERED,
        ](
            ctx,
            kv_min_slots,
            32,
            UInt32(0x5EED0006),
            String("min slots"),
        )

        # A run cap of three blocks, below one granule: each window is still
        # the whole granule, so the 4 MiB pool is one window.
        var kv_runcap = Array[Int, 1](fill=2048)
        comptime block_bytes = 2 * 2 * 128 * 1 * 256 * 2
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            kv_map_max_run_bytes=3 * block_bytes,
        ](
            ctx,
            kv_runcap,
            16,
            UInt32(0x5EED0006),
            String("run byte cap"),
        )

        # Scattered table with one core per head (Hkv=2 never slices), so
        # every active core walks all 16 pages through the same windows.
        var kv_scatter_head = Array[Int, 1](fill=2048)
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            lut_kind=LUT_SCATTERED,
        ](
            ctx,
            kv_scatter_head,
            32,
            UInt32(0x5EED0008),
            String("scattered per-head"),
        )

        # Run cap below one block with 15 live tiles, below the slice
        # threshold: one core per head walks every page, and the cap still
        # rounds up to the one granule the pool fits in.
        var kv_runcap_head = Array[Int, 1](fill=1920)
        comptime head_block_bytes = 2 * 2 * 128 * 1 * 256 * 2
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=2,
            layer_idx=1,
            kv_map_max_run_bytes=head_block_bytes // 2,
        ](
            ctx,
            kv_runcap_head,
            15,
            UInt32(0x5EED0009),
            String("run cap per-head"),
        )

        # Two rows sharing their first pages: a window mapped for one row must
        # serve the other.
        var kv_shared: Array[Int, 2] = [2048, 1024]
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=1,
            head_dim=256,
            page_size=128,
            batch_size=2,
            num_layers=2,
            layer_idx=1,
            lut_kind=LUT_SHARED_PREFIX,
        ](
            ctx,
            kv_shared,
            32,
            UInt32(0x5EED0007),
            String("shared prefix"),
        )

        # 1.5 MiB blocks over a 96 MiB pool, each page a granule past the last:
        # one core per head walks 32 pages with 4 slots and 8 granules, so a
        # miss evicts a window the K/V ring read from a few tiles earlier.
        var kv_hop = Array[Int, 1](fill=4096)
        comptime hop_block_bytes = 2 * 6 * 128 * 2 * 256 * 2
        all_ok = all_ok and run_deferred_vs_ptr[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=256,
            page_size=128,
            batch_size=1,
            num_layers=6,
            layer_idx=5,
            kv_map_slots=4,
            kv_map_max_run_bytes=hop_block_bytes,
            lut_kind=LUT_GRANULE_HOP,
        ](
            ctx,
            kv_hop,
            64,
            UInt32(0x5EED000A),
            String("granule hop"),
        )

    if not all_ok:
        raise Error("test_fa_decode_hvx_ragged_paged_deferred failed")
    print("== test_fa_decode_hvx_ragged_paged_deferred: PASS ==")
