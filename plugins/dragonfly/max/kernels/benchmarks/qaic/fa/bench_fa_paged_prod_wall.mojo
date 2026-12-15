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

# Production-shaped wall-clock bench for the paged ragged FA kernel
# (`flash_attention_ragged_paged`), which is the production Gemma 4 31B
# prefill path. Companion to `bench_fa_prod_wall.mojo`, which covers the
# dense entry point.
#
# Setup matches the Gemma 4 31B configs the pipeline actually uses:
#
#   sliding (D=256):  H=32, Hkv=16  (GQA group=2), local_window=1024
#   global  (D=512):  H=32, Hkv=4   (GQA group=8)
#
# Batch=1, q_len=32 prefill. kv_len sweep spans both the bulk path
# (D=512, kv=2048: bulk_kv_bytes = 64 * 512 * 2 * 32 = 2 MiB, on the
# knife-edge of the 2 MiB BULK_PER_ARRAY_BUDGET) and the tile path
# (D=512, kv=4096: bulk_kv_bytes = 4 MiB > 2 MiB → kv_pre_converted
# =False, per-tile DMA + convert ring). page_size=128.
#
# Per-call wall = total_window_ns / OUTER. HONEST wall clock: no
# per-kvi instrumentation (`flash_attention_ragged_paged` doesn't
# expose one), native fp16 precision, no capture. Output units are
# microseconds so the numbers compare directly to
# `bench_fa_prod_wall` and to Qualcomm's `TotalDuration /
# InferenceCnt`.

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 50
comptime WARMUP = 10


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


def fa_paged_prod_kernel[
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


def bench_paged_shape[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    q_len: Int,
    local_window: Int = 0,
](ctx: DeviceContext, kv_len_prior: Int, seed: UInt32, label: String) raises:
    """Runs a single (H, Hkv, D, q_len, kv_len_prior) shape through
    `flash_attention_ragged_paged` and prints per-call microseconds.

    `kv_len_prior` is the pre-step cache length (matches the kernel's
    `_is_cache_length_accurate=False` default): total kv attended is
    `kv_len_prior + q_len`.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime num_layers = 1
    comptime layer_idx = 0
    comptime batch_size = 1

    var kv_len_total = kv_len_prior + q_len
    var pages_per_seq = ceildiv(kv_len_total, PS)
    if pages_per_seq == 0:
        pages_per_seq = 1
    var total_blocks = pages_per_seq

    # Host-side inputs. HSD ragged Q, rank-6 paged KV blocks, HSD output.
    var q_elems = q_len * H * D
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = q_len * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    # Zero-fill blocks then populate real cache rows so we don't attend
    # over uninitialised memory (softmax on random fp16 gets NaN quickly
    # once accumulated across long kv).
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var q_offsets_host: List[UInt32] = [UInt32(0), UInt32(q_len)]
    var cache_lengths_host: List[UInt32] = [UInt32(kv_len_prior)]
    var kv_lookup_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (p: Int) -> UInt32: UInt32(p),
    )

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride_elems = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for c in range(kv_len_total):
        var page_idx, row_in_page = divmod(c, PS)
        var block_id = Int(kv_lookup_host[page_idx])
        for kh in range(Hkv):
            for d in range(D):
                var k_off = (
                    block_id * block_stride_elems
                    + k_layer_off
                    + row_in_page * row_stride
                    + kh * D
                    + d
                )
                var v_off = (
                    block_id * block_stride_elems
                    + v_layer_off
                    + row_in_page * row_stride
                    + kh * D
                    + d
                )
                kv_blocks_host[k_off] = Float16((rng.next_unit() - 0.5))
                kv_blocks_host[v_off] = Float16((rng.next_unit() - 0.5))

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_blocks_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoffs_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clens_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_blocks_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoffs_dev, q_offsets_host)
    ctx.enqueue_copy(clens_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, kv_lookup_host)
    ctx.synchronize()

    comptime kernel_func = fa_paged_prod_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=PS,
        local_window=local_window,
    ]
    var compiled = ctx.compile_function[kernel_func]()

    for _ in range(WARMUP):
        ctx.enqueue_function(
            compiled,
            q_dev,
            kv_blocks_dev,
            o_dev,
            qoffs_dev,
            clens_dev,
            lut_dev,
            pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()

    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            compiled,
            q_dev,
            kv_blocks_dev,
            o_dev,
            qoffs_dev,
            clens_dev,
            lut_dev,
            pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var t1 = perf_counter_ns()

    var total_ns = Int(t1 - t0)
    var per_call_us = Float64(total_ns) / Float64(OUTER) / 1000.0
    print(
        "  ",
        label,
        "  H=",
        H,
        " Hkv=",
        Hkv,
        " D=",
        D,
        " q_len=",
        q_len,
        " kv_prior=",
        kv_len_prior,
        " kv_total=",
        kv_len_total,
        " PS=",
        PS,
        " num_cores=",
        num_cores,
        " local_window=",
        local_window,
        "  per-call =",
        per_call_us,
        "us  (n=",
        OUTER,
        ")",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = kv_lookup_host^


def main() raises:
    var ctx = DeviceContext.qaic()
    print("== bench_fa_paged_prod_wall: production paged-FA wall-clock ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)

    print("== PREFILL (q=32, batch=1, page_size=128) ==")

    # Gemma 4 31B sliding, H=32 Hkv=16 D=256.
    bench_paged_shape[
        n_heads=32,
        n_kv_heads=16,
        head_dim=256,
        page_size=128,
        q_len=32,
        local_window=1024,
    ](ctx, kv_len_prior=480, seed=UInt32(101), label="sliding kv=512  ")
    bench_paged_shape[
        n_heads=32,
        n_kv_heads=16,
        head_dim=256,
        page_size=128,
        q_len=32,
        local_window=1024,
    ](ctx, kv_len_prior=2016, seed=UInt32(102), label="sliding kv=2048 ")

    # Gemma 4 31B global, H=32 Hkv=4 D=512.
    #   kv=512  : bulk path fits (bulk_kv_bytes = 64*512*2 = 64KiB per tile → total under 2 MiB budget)
    #   kv=2048 : bulk path fits at the knife-edge
    #   kv=4096 : bulk overflows 2 MiB budget → tile-path (kv_pre_converted=False).
    #             This is the split-barrier hot path where sub-stage 2.1/2.2 changes matter.
    bench_paged_shape[
        n_heads=32,
        n_kv_heads=4,
        head_dim=512,
        page_size=128,
        q_len=32,
    ](ctx, kv_len_prior=480, seed=UInt32(103), label="global  kv=512  ")
    bench_paged_shape[
        n_heads=32,
        n_kv_heads=4,
        head_dim=512,
        page_size=128,
        q_len=32,
    ](ctx, kv_len_prior=2016, seed=UInt32(104), label="global  kv=2048 ")
    bench_paged_shape[
        n_heads=32,
        n_kv_heads=4,
        head_dim=512,
        page_size=128,
        q_len=32,
    ](ctx, kv_len_prior=4064, seed=UInt32(105), label="global  kv=4096 ")
