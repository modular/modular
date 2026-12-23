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

# Correctness: the paged prefill body in deferred-KV mode vs pointer mode.
#
# Every case runs the SAME inputs through `flash_attention_ragged_paged` (the
# runtime-mapped cache) and `flash_attention_ragged_paged_deferred` (the cache
# as a `DeferredBuffer` the launch maps none of) and requires bit-identical
# outputs. Covers prefill on top of an existing cache, chunks whose rows span
# many pages, sliding windows, batch > 1 and a scattered page table.

from max.gpu.host import DeviceContext
from std.math import ceildiv, sqrt as std_sqrt

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    flash_attention_ragged_paged_deferred,
)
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


def fa_ragged_paged_deferred_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
    kv_map_slots: Int = 8,
    kv_map_max_run_bytes: Int = 128 * 1024 * 1024,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_deferred: DeferredBuffer[DType.float16],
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
    ](
        q,
        kv_deferred,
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
    var o_def_dev = ctx.enqueue_create_buffer[.float16](o_elems)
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

    comptime def_kernel = fa_ragged_paged_deferred_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
        kv_map_slots=kv_map_slots,
        kv_map_max_run_bytes=kv_map_max_run_bytes,
    ]
    var def_compiled = ctx.compile_function[def_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_MASK)
        ),
        def_compiled,
        q_dev,
        qaic_deferred(kv_dev),
        o_def_dev,
        qoffs_dev,
        clens_dev,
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

        # Layer 0: the deferred base's in-block offset is 0, the case a
        # base pointer held as an address could not express.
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
        ](ctx, q_lens_m, cache_m, 32, UInt32(0x5EED1007), String("min slots"))

    if not all_ok:
        raise Error("test_fa_ragged_paged_deferred failed")
    print("== test_fa_ragged_paged_deferred: PASS ==")
