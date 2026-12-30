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
"""Host-timed batched MXFP8 GEMV at M = 1..8, the MXFP8 counterpart of
`bench_gemv_mxfp6_batched.mojo`'s GEMV arm.

The shapes are the per-device decode projections of a TP=8 model whose
decode band runs to 8 rows. Before timing, every point checks that its M rows
equal M separate one-row launches bit for bit. Each point prints the minimum
and mean over `NUM_REPS` repetitions of `NUM_ITERS` back-to-back launches,
per launch, host dispatch included.
"""

from std.math import ceildiv
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp8 import (
    gemv_mxfp8_batched_kernel,
    gemv_mxfp8_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime CHUNK_K: Int = 128
comptime CHUNK_BYTES: Int = 4224
comptime MAX_M: Int = 8
comptime NUM_ITERS: Int = 20
comptime NUM_REPS: Int = 7


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _run_m[
    K: Int, N: Int, M: Int
](
    label: String,
    c_d: DeviceBuffer[.float16],
    c_p: Pointer[Float16, MutUnsafeAnyOrigin],
    a_p: Pointer[Float16, MutUnsafeAnyOrigin],
    b_p: Pointer[UInt8, MutUnsafeAnyOrigin],
    got: MutPointer[Float16, _],
    want: MutPointer[Float16, _],
    ctx: DeviceContext,
) raises:
    var batched = ctx.compile_function[
        gemv_mxfp8_batched_kernel[num_cores=NUM_CORES, M=M]
    ]()
    var single = ctx.compile_function[gemv_mxfp8_kernel[num_cores=NUM_CORES]]()
    for m in range(M):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            single,
            c_p.unsafe_offset(m * N),
            a_p.unsafe_offset(m * K),
            b_p,
            K,
            N,
        )
    ctx.synchronize()
    ctx.enqueue_copy(want, c_d)
    ctx.synchronize()

    var times = List(length=NUM_REPS, fill=Float64(0))
    for r in range(NUM_REPS + 1):
        var t0 = perf_counter_ns()
        for _ in range(NUM_ITERS):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                batched,
                c_p,
                a_p,
                b_p,
                K,
                N,
            )
        ctx.synchronize()
        # The first repetition warms the launch path and is not counted.
        if r > 0:
            times[r - 1] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
            )
    ctx.enqueue_copy(got, c_d)
    ctx.synchronize()

    var differing = 0
    for i in range(M * N):
        if (
            got.unsafe_bitcast[UInt16]().unsafe_offset(i)[]
            != want.unsafe_bitcast[UInt16]().unsafe_offset(i)[]
        ):
            differing += 1
    var t_min = times[0]
    var t_sum: Float64 = 0.0
    for r in range(NUM_REPS):
        t_min = min(t_min, times[r])
        t_sum += times[r]
    print(
        "   ",
        label,
        " M=",
        M,
        " min_us=",
        t_min,
        " mean_us=",
        t_sum / Float64(NUM_REPS),
        " differing from M x M=1=",
        differing,
    )
    if differing != 0:
        raise Error(
            "batched MXFP8 GEMV is not bit-identical to M one-row launches"
        )


def _bench_shape[K: Int, N: Int](label: String) raises:
    comptime GRID_BYTES = ceildiv(N, 32) * ceildiv(K, CHUNK_K) * CHUNK_BYTES
    var a_host = List(length=MAX_M * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var got = List(length=MAX_M * N, fill=Float16(0))
    var want = List(length=MAX_M * N, fill=Float16(0))
    var rng: UInt32 = 0xA5C0FFEE
    for i in range(MAX_M * K):
        a_host[i] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    # Scale bytes in [112, 121]; finite E4M3 codes (never 0x7F or 0xFF).
    for chunk in range(GRID_BYTES // CHUNK_BYTES):
        var base = chunk * CHUNK_BYTES
        for s in range(128):
            grid[base + s] = UInt8(112 + Int(_next_rand(rng) % 10))
        for p in range(128, CHUNK_BYTES):
            var code = UInt8(_next_rand(rng) & 0xFF)
            if (code & 0x7F) == 0x7F:
                code ^= 1
            grid[base + p] = code

    print("=== ", label, " K=", K, " N=", N, " ===")
    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](MAX_M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](MAX_M * N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()
        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
        comptime for M in range(1, MAX_M + 1):
            _run_m[K, N, M](
                label,
                c_d,
                c_p,
                a_p,
                b_p,
                got.unsafe_ptr(),
                want.unsafe_ptr(),
                ctx,
            )
        _ = a_d^
        _ = b_d^
        _ = c_d^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^


def main() raises:
    print("Batched MXFP8 GEMV, M sweep, host-timed per launch")
    _bench_shape[6144, 1024]("q_proj ")
    _bench_shape[1024, 6144]("o_proj ")
    _bench_shape[6144, 1536]("gate_up")
    _bench_shape[1536, 6144]("down   ")
