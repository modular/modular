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

# Profile bench for fa_decode_hvx (dense MHA/GQA decode kernel).
# Drives the kernel with instrumented=True; NSP-0 T0 stamps per-kvi
# PCYCLE values at the DMA-wait barrier, end of gi loop, and post-gi
# sync. See the slot comment in fa_decode_hvx.mojo for slot meaning.
#
# Shapes cover GPT-2 (D=64 MHA), Gemma 4 sliding (D=256 GQA group=4),
# and Gemma 4 global (D=512 GQA group=8) at a few kv lengths.

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from std.math import ceildiv, sqrt as std_sqrt
from std.time import perf_counter_ns

from builtin_kernels.qaic.attention.fa_decode_hvx import (
    fa_decode_hvx,
    DEC_TILE_STAMP_SLOTS,
    DEC_MAX_PROFILED_TILES,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS


comptime OUTER = 30
comptime WARMUP = 5
comptime BN_DEC: Int = 128
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime _TS_SENTINEL: UInt64 = 0xFEEDFACE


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


def fa_decode_profile_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_len: Int,
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        q_row_stride_elems=n_heads * head_dim,
        kv_row_stride_elems=n_kv_heads * head_dim,
        o_row_stride_elems=n_heads * head_dim,
        instrumented=True,
    ](q, k, v, output, kv_len, scale, tile_ts_buf)


def profile_shape[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](ctx: DeviceContext, kv_len: Int, seed: UInt32, label: String,) raises:
    comptime D = head_dim
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime num_cores = NUM_CORES

    var q_elems = H * D
    var k_elems = kv_len * Hkv * D
    var v_elems = kv_len * Hkv * D
    var o_elems = H * D
    var tile_ts_elems = DEC_MAX_PROFILED_TILES * DEC_TILE_STAMP_SLOTS

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=k_elems, fill=Float16(0))
    var v_host = List(length=v_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var tile_ts_host = List(length=tile_ts_elems, fill=_TS_SENTINEL)

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(k_elems):
        k_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(v_elems):
        v_host[i] = Float16((rng.next_unit() - 0.5))

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](k_elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](v_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var tile_ts_dev = ctx.enqueue_create_buffer[.uint64](tile_ts_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(tile_ts_dev, tile_ts_host)
    ctx.synchronize()

    comptime fa_fn = fa_decode_profile_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    for _ in range(WARMUP):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            k_dev,
            v_dev,
            o_dev,
            kv_len,
            tile_ts_dev,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()

    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            k_dev,
            v_dev,
            o_dev,
            kv_len,
            tile_ts_dev,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    var fa_ns = Int(perf_counter_ns() - t0) // OUTER

    ctx.enqueue_copy(tile_ts_host, tile_ts_dev)
    ctx.synchronize()

    var num_kv_tiles = ceildiv(kv_len, BN_DEC)
    if num_kv_tiles > DEC_MAX_PROFILED_TILES:
        num_kv_tiles = DEC_MAX_PROFILED_TILES

    print()
    print(
        "==",
        label,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " D=",
        D,
        " kv_len=",
        kv_len,
        " num_kv_tiles=",
        num_kv_tiles,
        "==",
    )
    print("    avg wall-clock per call =", fa_ns, "ns")
    print()
    print("   kvi |dma_wait| gi_work |post_sync| total")
    print("  -----+--------+---------+---------+-------")

    var sum_dma: Int = 0
    var sum_work: Int = 0
    var sum_post: Int = 0
    var sum_total: Int = 0
    var sum_n: Int = 0

    for kvi in range(num_kv_tiles):
        var base = kvi * DEC_TILE_STAMP_SLOTS
        var s0 = tile_ts_host[base + 0]
        var s1 = tile_ts_host[base + 1]
        var s2 = tile_ts_host[base + 2]
        var s3 = tile_ts_host[base + 3]
        if s0 == _TS_SENTINEL or s3 == _TS_SENTINEL:
            print("   [", kvi, "] slots missing")
            continue
        var dma_d = Int(s1 - s0)
        var work_d = Int(s2 - s1)
        var post_d = Int(s3 - s2)
        var total = Int(s3 - s0)
        sum_dma += dma_d
        sum_work += work_d
        sum_post += post_d
        sum_total += total
        sum_n += 1
        print(
            "  ",
            kvi,
            " |",
            dma_d,
            "|",
            work_d,
            "|",
            post_d,
            "|",
            total,
        )

    if sum_n > 0:
        print()
        print(
            "  avg/kvi (n=",
            sum_n,
            "): dma_wait=",
            sum_dma // sum_n,
            " gi_work=",
            sum_work // sum_n,
            " post_sync=",
            sum_post // sum_n,
            " total=",
            sum_total // sum_n,
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    _ = v_host^
    _ = o_host^


def main() raises:
    var ctx = DeviceContext.qaic()
    print("== bench_fa_decode_hvx_profile: per-kvi PCYCLE breakdown ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)

    # GPT-2 small: H=Hkv=12, D=64 (MHA, no GQA). Sweep across decode-step
    # kv lengths to see how per-kvi cost scales.
    profile_shape[n_heads=12, n_kv_heads=12, head_dim=64](
        ctx, kv_len=64, seed=UInt32(1), label="gpt2 D=64 H=Hkv=12 kv=64"
    )
    profile_shape[n_heads=12, n_kv_heads=12, head_dim=64](
        ctx, kv_len=256, seed=UInt32(2), label="gpt2 D=64 H=Hkv=12 kv=256"
    )
    profile_shape[n_heads=12, n_kv_heads=12, head_dim=64](
        ctx, kv_len=1024, seed=UInt32(3), label="gpt2 D=64 H=Hkv=12 kv=1024"
    )

    # Gemma 4 sliding (D=256, GQA group=4): H=32, Hkv=8.
    profile_shape[n_heads=32, n_kv_heads=8, head_dim=256](
        ctx, kv_len=128, seed=UInt32(4), label="g4 sliding D=256 group=4 kv=128"
    )
    profile_shape[n_heads=32, n_kv_heads=8, head_dim=256](
        ctx,
        kv_len=1024,
        seed=UInt32(5),
        label="g4 sliding D=256 group=4 kv=1024",
    )

    # Gemma 4 global (D=512, GQA group=8): H=32, Hkv=4.
    profile_shape[n_heads=32, n_kv_heads=4, head_dim=512](
        ctx, kv_len=128, seed=UInt32(6), label="g4 global D=512 group=8 kv=128"
    )
    profile_shape[n_heads=32, n_kv_heads=4, head_dim=512](
        ctx,
        kv_len=1024,
        seed=UInt32(7),
        label="g4 global D=512 group=8 kv=1024",
    )
