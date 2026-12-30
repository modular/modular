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
"""Times `gelu_gate_up_prod_kernel`, the body of the declarative
`elementwise.gelu_gate_up_prod`, at Gemma4 31B's MLP width.

Each launch runs on every core, as inside a graph blob. A launch of an empty
kernel on the same cores is timed too: subtract it to get the kernel's own
time. Each time is the median of several batches of launches, per launch.

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/linalg:bench_gelu_gate_up_prod
"""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import gelu_gate_up_prod_kernel
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime DTYPE = DType.float16
comptime K = 21504
comptime GELU_SCALE = 1.0 / 256.0
comptime NUM_ITERS = 50
comptime NUM_REPS = 5


def _empty_kernel(x: Int):
    pass


def _median(times: MutPointer[Float64, _], n: Int) -> Float64:
    for i in range(1, n):
        var key = times.unsafe_offset(i)[]
        var j = i - 1
        while j >= 0 and times.unsafe_offset(j)[] > key:
            times.unsafe_offset(j + 1)[] = times.unsafe_offset(j)[]
            j -= 1
        times.unsafe_offset(j + 1)[] = key
    return times.unsafe_offset(n // 2)[]


def _time_launches[
    F: def() raises -> None
](ctx: DeviceContext, launch: F) raises -> Float64:
    """Returns the median over `NUM_REPS` batches of the time per launch, in
    microseconds."""
    for _ in range(NUM_ITERS):
        launch()
    ctx.synchronize()
    var times = List(length=NUM_REPS, fill=Float64(0))
    for r in range(NUM_REPS):
        var t0 = perf_counter_ns()
        for _ in range(NUM_ITERS):
            launch()
        ctx.synchronize()
        times[r] = Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
    var median = _median(times.unsafe_ptr(), NUM_REPS)
    return median


def main() raises:
    with DeviceContext.qaic() as ctx:
        var empty = ctx.compile_function[_empty_kernel]()

        def launch_empty() raises {imm ctx, imm empty}:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                empty,
                0,
            )

        var floor = _time_launches(ctx, launch_empty)
        print("empty launch: ", floor, " us")

        comptime kernel = gelu_gate_up_prod_kernel[
            dtype=DTYPE, num_cores=DRAGONFLY_NUM_CORES, gelu_scale=GELU_SCALE
        ]
        var compiled = ctx.compile_function[kernel]()
        var row_counts: List[Int] = [1, 4, 8, 128]
        for i in range(len(row_counts)):
            var M = row_counts[i]
            var gate_up = ctx.enqueue_create_buffer[DTYPE](M * 2 * K)
            var prod = ctx.enqueue_create_buffer[DTYPE](M * K)
            gate_up.enqueue_fill(Scalar[DTYPE](0.5))
            ctx.synchronize()
            var prod_ptr = prod.unsafe_ptr().as_unsafe_any_origin()
            var gate_up_ptr = gate_up.unsafe_ptr().as_unsafe_any_origin()

            @__allow_legacy_any_origin_fields
            def launch() raises {
                imm ctx, imm compiled, var prod_ptr, var gate_up_ptr, var M
            }:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                    compiled,
                    prod_ptr,
                    gate_up_ptr,
                    M,
                    K,
                )

            var t = _time_launches(ctx, launch)
            print(
                "M=",
                M,
                " K=",
                K,
                ": ",
                t,
                " us per launch, ",
                t - floor,
                " us over the empty launch",
            )
            _ = gate_up^
            _ = prod^
