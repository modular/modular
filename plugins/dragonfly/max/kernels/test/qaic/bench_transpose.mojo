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
# Times `dragonfly.transpose` at the FLUX.2 VAE decoder's conv permutes for a
# 512 x 512 image: `[1, C, H * W]` into a conv, `[1, H * W, C]` out of one.
# Launches are queued and timed per batch, because a synchronize after each
# launch would add its own latency to the time.
from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import NPU_ALL_THREADS
from std.time import perf_counter_ns

from builtin_kernels.qaic.transpose import transpose_kernel
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _QUEUED = 20
comptime _REPEATS = 3


def _time(ctx: DeviceContext, batch: Int, rows: Int, cols: Int) raises:
    var size = batch * rows * cols
    var input = ctx.enqueue_create_buffer[DType.float16](size)
    var output = ctx.enqueue_create_buffer[DType.float16](size)
    var compiled = ctx.compile_function[transpose_kernel]()

    def launch() raises {imm}:
        ctx.enqueue_function(
            compiled,
            output.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            input.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            batch,
            rows,
            cols,
            DRAGONFLY_NUM_CORES,
            grid_dim=Dim(DRAGONFLY_NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )

    launch()
    ctx.synchronize()
    var best = Int.max
    for _ in range(_REPEATS):
        var t0 = perf_counter_ns()
        for _ in range(_QUEUED):
            launch()
        ctx.synchronize()
        best = min(best, Int(perf_counter_ns() - t0))
    var ns = Float64(best) / Float64(_QUEUED)
    print(
        "[",
        batch,
        ", ",
        rows,
        ", ",
        cols,
        "]: ",
        ns / 1e3,
        " us, ",
        Float64(2 * 2 * size) / ns,
        " GB/s",
        sep="",
    )
    _ = input^
    _ = output^


def main() raises:
    with DeviceContext.qaic() as ctx:
        _time(ctx, 1, 32, 4096)
        _time(ctx, 1, 512, 4096)
        _time(ctx, 1, 4096, 512)
        _time(ctx, 1, 512, 16384)
        _time(ctx, 1, 16384, 512)
        _time(ctx, 1, 512, 65536)
        _time(ctx, 1, 65536, 512)
        _time(ctx, 1, 256, 262144)
        _time(ctx, 1, 262144, 256)
        _time(ctx, 1, 128, 262144)
        _time(ctx, 1, 262144, 128)
        _time(ctx, 1, 262144, 3)
