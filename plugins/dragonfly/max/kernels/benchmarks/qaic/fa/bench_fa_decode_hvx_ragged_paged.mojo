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

# Bench paged decode HVX kernel vs the HMX prefill body at q_len=1
# (which wastes 31/32 of the cube on the M-axis). Same paged KV inputs
# feed both kernels; reports per-iter wall-clock and the HMX/HVX ratio.
# Sweeps Gemma 4 sliding (D=256) and global (D=512) at B=1 and B=4,
# plus sliding-window decode at sw=1024.

from max.gpu.host import Dim
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    flash_attention_ragged_paged,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 50
comptime WARMUP = 5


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


def fa_paged_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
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


def hmx_paged_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    local_window: Int = 0,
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


def bench_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    batch_size: Int,
    local_window: Int = 0,
    q_len_param: Int = 1,
](
    ctx: DeviceContext,
    kv_lens: Array[Int, batch_size],
    seed: UInt32,
    label: String,
) raises:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    var q_len = q_len_param
    var num_layers = 1
    var max_kv = 0
    for b in range(batch_size):
        if kv_lens[b] > max_kv:
            max_kv = kv_lens[b]
    var max_pages_per_seq = ceildiv(max_kv, page_size)
    var num_blocks = max_pages_per_seq * batch_size

    var total_q = q_len * batch_size
    var q_elems = total_q * H * D
    var kv_blocks_elems = num_blocks * 2 * num_layers * page_size * Hkv * D
    var o_elems = total_q * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_blocks_host = List(length=kv_blocks_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(kv_blocks_elems):
        kv_blocks_host[i] = Float16((rng.next_unit() - 0.5))

    var q_offsets_host = List(length=batch_size + 1, fill=UInt32(0))
    q_offsets_host[0] = UInt32(0)
    for b in range(batch_size):
        q_offsets_host[b + 1] = q_offsets_host[b] + UInt32(q_len)
    var cache_lengths_host = List(
        length=batch_size,
        fill_with=lambda (b: Int) {imm} -> UInt32: UInt32(kv_lens[b] - q_len),
    )
    var lut_host = List(
        length=batch_size * max_pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_blocks_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_blocks_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(qoff_dev, q_offsets_host)
    ctx.enqueue_copy(clen_dev, cache_lengths_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime hmx_fn = hmx_paged_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var hmx_compiled = ctx.compile_function[hmx_fn]()

    comptime fa_fn = fa_paged_decode_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        page_size=page_size,
        local_window=local_window,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    # HMX prefill body at q_len=1 (current Gemma 4 decode path).
    for _ in range(WARMUP):
        ctx.enqueue_function(
            hmx_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            hmx_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var hmx_ns = Int(perf_counter_ns() - t0) // OUTER

    # New paged HVX decode kernel.
    for _ in range(WARMUP):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var t1 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            kv_dev,
            o_dev,
            qoff_dev,
            clen_dev,
            lut_dev,
            max_pages_per_seq,
            num_layers,
            UInt32(0),
            batch_size,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var fa_ns = Int(perf_counter_ns() - t1) // OUTER

    var speedup = Float32(hmx_ns) / Float32(fa_ns)
    print(
        "  ",
        label,
        " D=",
        D,
        " B=",
        batch_size,
        " max_kv=",
        max_kv,
        " hmx_prefill_body=",
        hmx_ns,
        "ns",
        " fa_decode_hvx_paged=",
        fa_ns,
        "ns",
        " speedup=",
        speedup,
        "x",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_blocks_host^
    _ = o_host^
    _ = q_offsets_host^
    _ = cache_lengths_host^
    _ = lut_host^


def main() raises:
    print(
        "== bench_fa_decode_hvx_ragged_paged: paged decode vs HMX prefill"
        " body =="
    )
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)

    with DeviceContext.qaic() as ctx:
        # Apples-to-apples vs Qualcomm AOT — real Gemma 4 31B HF config
        # (sliding layers: Hkv=16 D=256; global layers: Hkv=4 D=512).
        # These match the ONNX shapes used in qaic_attn_bench/.
        var aa_s512 = Array[Int, 1](fill=512)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, aa_s512, UInt32(0xAA000001), String("g4-31B sliding Hkv=16"))

        var aa_s2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, aa_s2k, UInt32(0xAA000002), String("g4-31B sliding Hkv=16"))

        var aa_g512 = Array[Int, 1](fill=512)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, aa_g512, UInt32(0xAA000003), String("g4-31B global Hkv=4"))

        # Apples-to-apples prefill (q_len=32) at real Gemma 4 31B config.
        # Same shapes as the decode set above, but q_len=32 — matches the
        # Qualcomm AOT prefill ONNX in qaic_attn_bench/.
        var ap_s512 = Array[Int, 1](fill=512)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
            q_len_param=32,
        ](
            ctx,
            ap_s512,
            UInt32(0xAA010001),
            String("g4-31B sliding prefill q=32"),
        )

        var ap_s2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=16,
            head_dim=256,
            page_size=128,
            batch_size=1,
            q_len_param=32,
        ](
            ctx,
            ap_s2k,
            UInt32(0xAA010002),
            String("g4-31B sliding prefill q=32"),
        )

        var ap_g512 = Array[Int, 1](fill=512)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
            q_len_param=32,
        ](
            ctx,
            ap_g512,
            UInt32(0xAA010003),
            String("g4-31B global prefill q=32"),
        )

        var ap_g2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
            q_len_param=32,
        ](
            ctx,
            ap_g2k,
            UInt32(0xAA010004),
            String("g4-31B global prefill q=32"),
        )

        # B=1 — legacy bench shapes (Hkv=8 for sliding; predates real-config sweep).
        var s2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, s2k, UInt32(0xBEEF0001), String("g4 sliding"))

        var s4k = Array[Int, 1](fill=4096)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, s4k, UInt32(0xBEEF0002), String("g4 sliding"))

        var s8k = Array[Int, 1](fill=8192)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
        ](ctx, s8k, UInt32(0xBEEF0003), String("g4 sliding"))

        var g1k = Array[Int, 1](fill=1024)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, g1k, UInt32(0xBEEF0004), String("g4 global "))

        var g2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=1,
        ](ctx, g2k, UInt32(0xBEEF0005), String("g4 global "))

        # B=4 (mixed kv_lens, more realistic serving shape).
        var sb4: Array[Int, 4] = [1024, 2048, 1536, 4096]
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
        ](ctx, sb4, UInt32(0xBEEF0006), String("g4 sliding"))

        var gb4: Array[Int, 4] = [1024, 2048, 1024, 1024]
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=4,
        ](ctx, gb4, UInt32(0xBEEF0007), String("g4 global  mix"))

        # UNIFORM kv_lens — isolates work-distribution from tail imbalance.
        var sb4u4 = Array[Int, 4](fill=4096)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
        ](ctx, sb4u4, UInt32(0xBEEF0009), String("g4 sliding uni4K"))

        var gb4u = Array[Int, 4](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            page_size=128,
            batch_size=4,
        ](ctx, gb4u, UInt32(0xBEEF000A), String("g4 global  uni2K"))

        # B=2 uniform kv: exactly one unit per core; the pure parallel-batch
        # baseline.
        var sb2u = Array[Int, 2](fill=4096)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=2,
        ](ctx, sb2u, UInt32(0xBEEF000B), String("g4 sliding B=2"))

        # Sliding-window decode at the production Gemma 4 window (sw=1024).
        var sw2k = Array[Int, 1](fill=2048)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, sw2k, UInt32(0xBEEF000C), String("g4 sliding sw=1024 kv=2K"))

        var sw4k = Array[Int, 1](fill=4096)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, sw4k, UInt32(0xBEEF000D), String("g4 sliding sw=1024 kv=4K"))

        var sw8k = Array[Int, 1](fill=8192)
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=1,
            local_window=1024,
        ](ctx, sw8k, UInt32(0xBEEF000E), String("g4 sliding sw=1024 kv=8K"))

        var swb4: Array[Int, 4] = [1024, 2048, 1536, 4096]
        bench_shape[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
            page_size=128,
            batch_size=4,
            local_window=1024,
        ](ctx, swb4, UInt32(0xBEEF000F), String("g4 sliding sw=1024 B=4 mix"))
