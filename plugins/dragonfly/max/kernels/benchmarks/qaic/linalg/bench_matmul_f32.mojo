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
"""`matmul_f32_device`, the fp32 `c = a @ b^T` of `mo.matmul`, at the stock
`glm5_next`'s fp32 projections.

The shapes are the mHC mix (`K = 16384`, `N = 24`), the router gate
(`K = 4096`, `N = 288`) and the indexer's head weights (`K = 4096`, `N = 32`),
each at decode (M = 1), a speculative verify step (M = 4) and a prefill chunk
(M = 300). All three are replicated under tensor parallelism, so these are
also the per-device shapes at TP4. Each shape is checked against a float64 host
reference before it is timed.

Each row prints the median time per launch, with launches batched and one
synchronize per batch, and the time the shape's operand bytes take at the
measured DDR read ceiling. The first row is a shape whose body is negligible,
so its time is the launch cost every other row also pays.
"""

from std.time import perf_counter_ns

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extends DeviceContext with qaic()

from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.matmul.matmul_f32 import (
    matmul_f32_device,
    matmul_f32_supports_k,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS

comptime num_cores: Int = DRAGONFLY_NUM_CORES

# Measured DDR read ceiling for this part, in bytes per microsecond; the same
# figure `bench_gemv_mxfp6.mojo` uses.
comptime ddr_bytes_per_us: Float64 = 108000.0

comptime num_iters: Int = 20
comptime num_reps: Int = 7

# fp32 sums of K products in another order than the reference's.
comptime rel_tol: Float64 = 1e-5


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _uniform(mut rng: UInt32) -> Float32:
    """Returns a value in `[-0.5, 0.5)`."""
    return Float32(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5


def _median(mut times: List[Float64]) -> Float64:
    sort(times)
    return times[len(times) // 2]


def _bench_one(label: String, m: Int, k: Int, n: Int) raises -> Float64:
    """Checks and times one shape; returns the median microseconds per launch.
    """
    if not matmul_f32_supports_k(k):
        raise Error("unsupported shape: ", label)

    var rng: UInt32 = UInt32(0x9E3779B9) ^ UInt32(m * 131 + n)
    var a_host = List[Float32](length=m * k, fill=0)
    var b_host = List[Float32](length=n * k, fill=0)
    for i in range(m * k):
        a_host[i] = _uniform(rng)
    for i in range(n * k):
        b_host[i] = _uniform(rng)

    var want = List[Float64](length=m * n, fill=0)
    var peak: Float64 = 0
    for r in range(m):
        for j in range(n):
            var acc: Float64 = 0
            for i in range(k):
                acc += Float64(a_host[r * k + i]) * Float64(b_host[j * k + i])
            want[r * n + j] = acc
            peak = max(peak, abs(acc))
    var got = List[Float32](length=m * n, fill=0)

    var median_us: Float64
    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float32](m * k)
        var b_d = ctx.enqueue_create_buffer[.float32](n * k)
        var c_d = ctx.enqueue_create_buffer[.float32](m * n)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, b_host)
        ctx.synchronize()

        # The buffers outlive every launch: they are kept to the end of the
        # block, after the last synchronize.
        var a_p = (
            a_d.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var b_p = (
            b_d.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var c_p = c_d.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def kern() {var a_p, var b_p, var c_p, var m, var k, var n}:
            matmul_f32_device[num_cores](
                EpilogueStore(c_p, m, n, matmul_no_epilogue),
                a_p,
                b_p,
                m,
                k,
                n,
            )

        var compiled = ctx.compile_closure[type_of(kern)]()
        ctx.enqueue_closure(
            compiled,
            kern,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()

        # `not (x <= tol)` also rejects a NaN, which every comparison fails.
        var tol = rel_tol * peak
        for i in range(m * n):
            var err = abs(Float64(got[i]) - want[i])
            if not (err <= tol):
                raise Error(label, ": element ", i, " error ", err, " > ", tol)

        # Batch the launches and synchronize once per batch, so the host's
        # synchronize cost is spread over the batch.
        var times = List[Float64](length=num_reps, fill=0)
        for _ in range(num_iters):
            ctx.enqueue_closure(
                compiled,
                kern,
                grid_dim=Dim(num_cores),
                block_dim=Dim(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        for r in range(num_reps):
            var t0 = perf_counter_ns()
            for _ in range(num_iters):
                ctx.enqueue_closure(
                    compiled,
                    kern,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(NPU_ALL_THREADS),
                )
            ctx.synchronize()
            times[r] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(num_iters)
            )
        median_us = _median(times)
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var floor_us = Float64((m + n) * k * 4 + m * n * 4) / ddr_bytes_per_us
    print(
        label,
        " M=",
        m,
        " K=",
        k,
        " N=",
        n,
        "  median_us=",
        median_us,
        "  ddr_floor_us=",
        floor_us,
        sep="",
    )
    return median_us


def main() raises:
    print("fp32 mo.matmul (a @ b^T),", num_cores, "cores")
    _ = _bench_one("launch floor ", 1, 32, 16)
    comptime HIDDEN = 4096
    comptime HC_MULT = 4
    comptime HC_K = HC_MULT * HIDDEN
    comptime HC_N = (2 + HC_MULT) * HC_MULT
    for m in [1, 4, 300]:
        _ = _bench_one("mhc          ", m, HC_K, HC_N)
    for m in [1, 4, 300]:
        _ = _bench_one("router       ", m, HIDDEN, 288)
    for m in [1, 4, 300]:
        _ = _bench_one("indexer      ", m, HIDDEN, 32)
