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

# Low-q (spec-verify / decode-as-prefill) wall-clock A/B for the M-aware Q
# croutonize in the split-barrier paged FA prologue
# (`_mha_per_tile_split_barrier._prologue_hvx`).
#
# The prologue used to convert the full BM=32 Q M-tile per packed head
# even when only 1-5 rows are real (q=1 decode-as-prefill, q=5 spec-verify).
# The M-aware croutonizer converts only the real row-pairs and zero-fills the
# dead crouton region. This bench drives the production entry point
# (`flash_attention_ragged_paged`, HMX split-barrier path) at the gemma4
# per-device TP=4 GLOBAL shard shape (H=8, Hkv=1, D=512) with a real KV cache
# prior, at q_len in {1, 5, 32}:
#
#   q=1  : decode-as-prefill, 1 real row / 32
#   q=5  : spec-verify (draft K=4), 5 real rows / 32
#   q=32 : full tile CONTROL -- every row is real, so the M-aware pack
#          converts the whole tile.
#
# batch=8 amplifies per-launch kernel work (8 seqs x 8 heads = 64 work items,
# 4 per core, engages the N_Q GQA pack) so the per-call launch overhead does
# not drown the prologue delta visible at batch=1.
#
# A/B protocol (no toggle in production code): run this bench on the PRISTINE
# kernel (baseline), apply the M-aware edit, rerun SAME SESSION (treatment).
# HOST WALL-NS per call over OUTER launches after WARMUP is the metric (the
# on-device PCYCLE counter is unreliable on this host).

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


def fa_paged_lowq_kernel[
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
    batch_size: Int,
    local_window: Int = 0,
](ctx: DeviceContext, kv_len_prior: Int, seed: UInt32, label: String) raises:
    """Runs a single (H, Hkv, D, q_len, kv_len_prior, batch) shape through
    `flash_attention_ragged_paged` and prints per-call microseconds.

    `kv_len_prior` is the pre-step cache length (matches the kernel's
    `_is_cache_length_accurate=False` default): total kv attended per
    sequence is `kv_len_prior + q_len`. All `batch_size` sequences share
    the same (q_len, kv_len_prior) but own distinct paged blocks.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime PS = page_size
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime num_layers = 1
    comptime layer_idx = 0

    var kv_len_total = kv_len_prior + q_len
    var pages_per_seq = ceildiv(kv_len_total, PS)
    if pages_per_seq == 0:
        pages_per_seq = 1
    var total_blocks = batch_size * pages_per_seq

    # Host-side inputs. HSD ragged Q, rank-6 paged KV blocks, HSD output.
    var q_elems = batch_size * q_len * H * D
    var kv_blocks_elems = total_blocks * 2 * num_layers * PS * Hkv * D
    var o_elems = batch_size * q_len * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    # Zero-fill blocks then populate real cache rows so we don't attend
    # over uninitialised memory (softmax on random fp16 gets NaN quickly
    # once accumulated across long kv).
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    var cache_lengths_host = List(length=batch_size, fill=UInt32(kv_len_prior))
    var kv_lookup_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    q_offsets_host[0] = UInt32(0)
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_len)

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    var row_stride = Hkv * D
    var layer_stride = PS * row_stride
    var dim1_stride = num_layers * layer_stride
    var block_stride_elems = 2 * dim1_stride
    var k_layer_off = 0 * dim1_stride + layer_idx * layer_stride
    var v_layer_off = 1 * dim1_stride + layer_idx * layer_stride
    for b in range(batch_size):
        for c in range(kv_len_total):
            var page_idx, row_in_page = divmod(c, PS)
            var block_id = Int(kv_lookup_host[b * pages_per_seq + page_idx])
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
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = kv_lookup_host^

    comptime kernel_func = fa_paged_lowq_kernel[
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
        " batch=",
        batch_size,
        "  per-call =",
        per_call_us,
        "us  (n=",
        OUTER,
        ")",
    )


def run_sweep(ctx: DeviceContext) raises:
    # Gemma4 per-device TP=4 GLOBAL shard: H=8, Hkv=1, D=512, page_size=128.
    comptime for bi in range(2):
        comptime B = 1 if bi == 0 else 8
        comptime for qi in range(3):
            comptime QL = 1 if qi == 0 else (5 if qi == 1 else 32)
            bench_paged_shape[
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                q_len=QL,
                batch_size=B,
            ](
                ctx,
                kv_len_prior=1024,
                seed=UInt32(0x51 + 16 * B + QL),
                label=String("global kv=1024"),
            )
            bench_paged_shape[
                n_heads=8,
                n_kv_heads=1,
                head_dim=512,
                page_size=128,
                q_len=QL,
                batch_size=B,
            ](
                ctx,
                kv_len_prior=4096,
                seed=UInt32(0x52 + 16 * B + QL),
                label=String("global kv=4096"),
            )


def main() raises:
    var ctx = DeviceContext.qaic()
    print("== bench_fa_prefill_lowq_maware: low-q paged-FA wall-clock ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)
    print("-- pass 1 --")
    run_sweep(ctx)
    print("-- pass 2 --")
    run_sweep(ctx)
