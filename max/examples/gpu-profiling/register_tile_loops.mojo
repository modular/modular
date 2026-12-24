# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Times two versions of a register-tiled matmul that differ only in how they
loop over each thread's tile of accumulators.

Each thread computes an 8x8 tile of the output, which it keeps in a `local`
array. The first kernel indexes that array in `comptime for` loops, so every
index is a compile-time constant and the compiler can keep the array in
registers. The second uses ordinary `for` loops, so the indexes are only known
at run time and the array lives in local memory. The program times each kernel
on the device, checks its result, and also shows what a host timer around the
launch measures.
"""

from std.math import ceildiv
from std.sys import has_accelerator
from std.time import perf_counter_ns

from layout import ImmTileTensor, MutTileTensor, TileTensor
from layout import row_major, stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

comptime dtype = DType.float32
comptime N = 2048
comptime TM = 8
comptime TN = 8
comptime BLOCK = 16
comptime mat = row_major[N, N]()


def matmul[
    unrolled: Bool
](
    a: ImmTileTensor[dtype, type_of(mat), ImmUnsafeUntrackedOrigin],
    b: ImmTileTensor[dtype, type_of(mat), ImmUnsafeUntrackedOrigin],
    c: MutTileTensor[dtype, type_of(mat), MutUnsafeUntrackedOrigin],
):
    var row0 = (block_idx.y * BLOCK + thread_idx.y) * TM
    var col0 = (block_idx.x * BLOCK + thread_idx.x) * TN
    var acc = stack_allocation[dtype, address_space=.local](
        row_major[TM, TN]()
    )  # fmt: skip
    comptime for i in range(TM):
        comptime for j in range(TN):
            acc[i, j] = 0
    for k in range(N):
        comptime if unrolled:
            comptime for i in range(TM):
                comptime for j in range(TN):
                    acc[i, j] += a[row0 + i, k] * b[k, col0 + j]
        else:
            for i in range(TM):
                for j in range(TN):
                    acc[i, j] += a[row0 + i, k] * b[k, col0 + j]
    comptime for i in range(TM):
        comptime for j in range(TN):
            c[row0 + i, col0 + j] = acc[i, j]


def bench[
    unrolled: Bool
](
    ctx: DeviceContext,
    a: DeviceBuffer[dtype],
    b: DeviceBuffer[dtype],
    c: DeviceBuffer[dtype],
    name: StaticString,
) raises:
    var grid = ceildiv(N, BLOCK * TM)

    def launch() raises {imm}:
        ctx.enqueue_function[matmul[unrolled]](
            TileTensor(a, mat).as_imm(),
            TileTensor(b, mat).as_imm(),
            TileTensor(c, mat),
            grid_dim=(grid, grid),
            block_dim=(BLOCK, BLOCK),
        )

    # Warm up, so the timings don't include compiling and loading the kernel.
    launch()
    ctx.synchronize()

    # A host timer around an asynchronous launch measures only the enqueue.
    var start = perf_counter_ns()
    launch()
    var host_ns = perf_counter_ns() - start
    ctx.synchronize()

    comptime ITERATIONS = 5
    var device_ns = ctx.execution_time(launch, ITERATIONS) / ITERATIONS
    var gflops = 2.0 * Float64(N) ** 3 / Float64(device_ns)
    print(
        name,
        "execution_time():",
        Float64(device_ns) / 1e6,
        "ms,",
        Int(gflops),
        "GFLOPS | host timer around the launch:",
        Float64(host_ns) / 1e6,
        "ms",
    )

    # Each output is a dot product of N ones and N twos.
    with c.map_to_host() as host_c:
        for i in range(N * N):
            if host_c[i] != 2.0 * Float32(N):
                raise Error(t"{name}: element {i} is {host_c[i]}")


def main() raises:
    comptime assert has_accelerator(), "This example requires a supported GPU"

    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[dtype](N * N)
    var b = ctx.enqueue_create_buffer[dtype](N * N)
    var c = ctx.enqueue_create_buffer[dtype](N * N)
    a.enqueue_fill(1.0)
    b.enqueue_fill(2.0)
    bench[True](ctx, a, b, c, "comptime for:")
    bench[False](ctx, a, b, c, "for:         ")
