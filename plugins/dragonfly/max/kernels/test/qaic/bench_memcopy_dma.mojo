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
#
# What `qaic.utils.memcopy` costs, DMA against the scalar body it replaced.
# The largest instance in a decode step is the all-gather preload of one
# lm_head vocab shard, 65536 fp16 = 131072 bytes.
#
# Each arm is timed as `DEPTH` back-to-back enqueues under one synchronize and
# reported per copy: a copy timed alone gets a pipeline to itself and does not
# read like the same copy in a stream of dispatches. If the arms converge as
# depth grows, the difference was dispatch rather than transfer.
#
# Both arms run interleaved in one process over identical inputs, so machine
# drift cannot align with an arm. `test_memcopy_dma.mojo` owns correctness.
from std.math import ceildiv
from std.memory import unsafe_memcpy
from std.sys import size_of
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
)

from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, memcopy

comptime WARMUP = 3
comptime DEPTHS = [1, 2, 4, 8, 16]
# The platform's directly measured DDR streaming ceiling, bytes per us.
comptime DDR_B_PER_US = 108000.0


def _memcopy_scalar_kernel[
    dtype: DType, num_cores: Int
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst: type_of(src),
    size: Int,
):
    """The pre-DMA production body, kept here as the comparison arm."""
    var core = Int(npu_core_idx())
    if Int(npu_thread_idx()) != 0:
        return
    var chunk = ceildiv(size, num_cores)
    var start = core * chunk
    if start >= size:
        return
    var n = min(chunk, size - start)
    unsafe_memcpy(
        dest=dst.unsafe_offset(start), src=src.unsafe_offset(start), count=n
    )


def run_size(size: Int) raises:
    comptime dtype = DType.float16
    var bytes_moved = Float64(size * size_of[Scalar[dtype]]() * 2)
    var roof_us = bytes_moved / DDR_B_PER_US
    var host = List(
        length=size,
        fill_with=lambda (i: Int) -> Scalar[dtype]: Float16(
            Float32(i % 1024) * 0.001
        ),
    )

    with DeviceContext.qaic() as ctx:
        var src_dev = ctx.enqueue_create_buffer[dtype](size)
        var dst_dev = ctx.enqueue_create_buffer[dtype](size)
        ctx.enqueue_copy(src_dev, host)
        ctx.synchronize()
        var src_p = src_dev.unsafe_ptr().as_unsafe_any_origin()
        var dst_p = dst_dev.unsafe_ptr().as_unsafe_any_origin()

        comptime ref_fn = _memcopy_scalar_kernel[dtype, DRAGONFLY_NUM_CORES]
        var ref_compiled = ctx.compile_function[ref_fn]()

        @__allow_legacy_any_origin_fields
        def scalar_launch() raises {
            imm ctx, imm ref_compiled, imm src_p, imm dst_p, imm size
        }:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                ref_compiled,
                src_p,
                dst_p,
                size,
            )

        @__allow_legacy_any_origin_fields
        def dma_launch() raises {imm ctx, imm src_p, imm dst_p, imm size}:
            memcopy(src_p, dst_p, size, ctx)

        for _ in range(WARMUP):
            scalar_launch()
            dma_launch()
        ctx.synchronize()

        comptime for d in range(len(DEPTHS)):
            comptime depth = DEPTHS[d]

            var t0 = perf_counter_ns()
            for _ in range(depth):
                scalar_launch()
            ctx.synchronize()
            var t1 = perf_counter_ns()

            var t2 = perf_counter_ns()
            for _ in range(depth):
                dma_launch()
            ctx.synchronize()
            var t3 = perf_counter_ns()

            var scalar_us = Float64(t1 - t0) * 1e-3 / Float64(depth)
            var dma_us = Float64(t3 - t2) * 1e-3 / Float64(depth)
            print(
                "  bytes=",
                Int(bytes_moved / 2.0),
                " depth=",
                depth,
                " scalar=",
                scalar_us,
                "us  dma=",
                dma_us,
                "us  speedup=",
                scalar_us / dma_us,
                "x  roofline=",
                roof_us,
                "us  dma_ratio=",
                dma_us / roof_us,
                "x",
            )

        _ = src_dev^
        _ = dst_dev^

    # This list's last use is an async copy; keep it alive past the sync.
    _ = host^


def main() raises:
    print("==== memcopy: DMA against the scalar body it replaced ====")
    print("(roofline = (read + write) bytes / 108000 bytes-per-us)")
    # The real all-gather preload: one lm_head vocab shard in fp16.
    print("-- allgather preload, 65536 fp16 --")
    run_size(65536)
    # A tenth and ten times it, to show where the crossover is.
    print("-- 6553 fp16 --")
    run_size(6553)
    print("-- 655360 fp16 --")
    run_size(655360)
