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

# Production-shaped wall-clock bench for FA, used for apples-to-apples
# comparison against Qualcomm's compiled SDPA at real Gemma 4 31B configs.
#
# Setup matches what Qualcomm's qaic-runner sees when feeding the
# `gemma4_{sliding,global}_q{1,32}_kv*` .qpc binaries we built from
# `qaic_attn_bench/export_gemma4_attn.py`:
#
#   sliding (D=256):  H=32, Hkv=16  (GQA group=2)
#   global  (D=512):  H=32, Hkv=4   (GQA group=8)
#   all NSPs of one SoC, q_len ∈ {1 decode, 32 prefill}, kv_len ∈ {512, 2048}
#
# Per-call wall = total_window_ns / OUTER. NO per-kvi instrumentation here;
# instrumented=False so the kernel runs as production would. Output is host
# wall in ns for each labelled shape — divide and compare to Qualcomm's
# `TotalDuration / InferenceCnt` from the corresponding qaic-runner row.

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from std.math import sqrt as std_sqrt
from std.time import perf_counter_ns

from builtin_kernels.qaic.attention.fa_decode_hvx import fa_decode_hvx
from builtin_kernels.qaic.attention.mha import flash_attention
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


def fa_prod_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    q_len: Int,
    local_window: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_len: Int,
    current_t: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    var scale_arr = Array[Float16, 32](fill=scale)
    # Comptime branch on q_len so each specialised kernel ELF carries only
    # its own path's body, matching the graph-side
    # qaic_flash_attention / qaic_flash_attention_decode split.
    comptime if q_len == 1:
        fa_decode_hvx[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            q_row_stride_elems=n_heads * head_dim,
            kv_row_stride_elems=n_kv_heads * head_dim,
            o_row_stride_elems=n_heads * head_dim,
        ](q, k, v, output, kv_len, scale)
    else:
        flash_attention[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            seq_len=seq_len,
            n_kv_heads=n_kv_heads,
            local_window=local_window,
            instrumented=False,
            n_q_tile=1,
        ](
            q,
            k,
            v,
            output,
            q_len,
            kv_len,
            current_t,
            scale_arr.unsafe_ptr().as_unsafe_any_origin(),
        )


def bench_shape[
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    q_len: Int,
    local_window: Int = 0,
](ctx: DeviceContext, kv_len: Int, seed: UInt32, label: String,) raises:
    comptime D = head_dim
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime SEQ_LEN = 16384  # passed through to kernel signature; not perf-relevant

    var q_elems = q_len * H * D
    var k_elems = kv_len * Hkv * D
    var v_elems = kv_len * Hkv * D
    var o_elems = q_len * H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=k_elems, fill=Float16(0))
    var v_host = List(length=v_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))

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
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.synchronize()

    comptime fa_fn = fa_prod_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        seq_len=SEQ_LEN,
        q_len=q_len,
        local_window=local_window,
    ]
    var fa_compiled = ctx.compile_function[fa_fn]()

    var current_t = kv_len - q_len
    if current_t < 0:
        current_t = 0

    for _ in range(WARMUP):
        ctx.enqueue_function(
            fa_compiled,
            q_dev,
            k_dev,
            v_dev,
            o_dev,
            kv_len,
            current_t,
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
            current_t,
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
        " kv_len=",
        kv_len,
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
    _ = k_host^
    _ = v_host^
    _ = o_host^


def main() raises:
    var ctx = DeviceContext.qaic()
    print("== bench_fa_prod_wall: production-shaped wall-clock vs Qualcomm ==")
    print("   OUTER=", OUTER, " WARMUP=", WARMUP)

    print("== PREFILL (q=32) ==")
    # Gemma 4 31B sliding, H=32 Hkv=16 D=256.
    bench_shape[
        n_heads=32, n_kv_heads=16, head_dim=256, q_len=32, local_window=1024
    ](ctx, kv_len=512, seed=UInt32(1), label="sliding kv=512  ")
    bench_shape[
        n_heads=32, n_kv_heads=16, head_dim=256, q_len=32, local_window=1024
    ](ctx, kv_len=2048, seed=UInt32(2), label="sliding kv=2048 ")

    # Gemma 4 31B global, H=32 Hkv=4 D=512.
    bench_shape[n_heads=32, n_kv_heads=4, head_dim=512, q_len=32](
        ctx, kv_len=512, seed=UInt32(3), label="global  kv=512  "
    )
    bench_shape[n_heads=32, n_kv_heads=4, head_dim=512, q_len=32](
        ctx, kv_len=2048, seed=UInt32(4), label="global  kv=2048 "
    )

    print("== DECODE (q=1) ==")
    bench_shape[
        n_heads=32, n_kv_heads=16, head_dim=256, q_len=1, local_window=1024
    ](ctx, kv_len=512, seed=UInt32(11), label="sliding kv=512  ")
    bench_shape[
        n_heads=32, n_kv_heads=16, head_dim=256, q_len=1, local_window=1024
    ](ctx, kv_len=2048, seed=UInt32(12), label="sliding kv=2048 ")
    bench_shape[n_heads=32, n_kv_heads=4, head_dim=512, q_len=1](
        ctx, kv_len=512, seed=UInt32(13), label="global  kv=512  "
    )
    bench_shape[n_heads=32, n_kv_heads=4, head_dim=512, q_len=1](
        ctx, kv_len=2048, seed=UInt32(14), label="global  kv=2048 "
    )
