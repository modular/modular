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
"""Times the two candidate-sampling kernels at Gemma 4's vocabulary over TP4.

`vocab_shard_candidates_kernel` runs over one rank's 65536-column shard, and
`sample_candidates_kernel` over four ranks' candidate rows, for each decode
batch. A launch of an empty kernel on each kernel's cores is timed too:
subtract it to get the kernel's own time. Each time is the median of several
batches of launches, per launch.

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai200 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/sampling:bench_candidate_sampling
"""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.candidate_sampling import (
    CANDIDATE_SLOTS,
    sample_candidates_cores,
    sample_candidates_kernel,
    vocab_shard_candidates_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime VOCAB = 262144
comptime RANKS = 4
comptime SHARD = VOCAB // RANKS
comptime CAP = Float32(30.0)
comptime NUM_ITERS = 20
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
    return _median(times.unsafe_ptr(), NUM_REPS)


def _logits(batch: Int) -> List[Float16]:
    """A served row's shape: a long tail with a few likely tokens."""
    var out = List(length=batch * SHARD, fill=Float16(0))
    var s = UInt32(0x2545F491)
    for i in range(batch * SHARD):
        s ^= s << 13
        s ^= s >> 17
        s ^= s << 5
        var u = Float32(s >> 8) / Float32(1 << 24)
        var v = (u - Float32(0.5)) * Float32(12.0)
        if u > Float32(0.9999):
            v += Float32(14.0)
        out[i] = v.cast[DType.float16]()
    return out^


def main() raises:
    with DeviceContext.qaic() as ctx:
        var empty = ctx.compile_function[_empty_kernel]()
        var shard_fn = ctx.compile_function[vocab_shard_candidates_kernel]()
        var sample_fn = ctx.compile_function[sample_candidates_kernel]()
        var batches: List[Int] = [1, 16, 32, 64, 128]
        for i in range(len(batches)):
            var batch = batches[i]
            var shard_cores = min(DRAGONFLY_NUM_CORES, batch)
            var sample_cores = sample_candidates_cores(batch)

            def launch_empty_shard() raises {
                imm ctx,
                imm empty,
                var shard_cores,
            }:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=shard_cores), empty, 0
                )

            def launch_empty_sample() raises {
                imm ctx,
                imm empty,
                var sample_cores,
            }:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=sample_cores), empty, 0
                )

            var shard_floor = _time_launches(ctx, launch_empty_shard)
            var sample_floor = _time_launches(ctx, launch_empty_sample)

            var host = _logits(batch)
            var logits = ctx.enqueue_create_buffer[DType.float16](batch * SHARD)
            ctx.enqueue_copy(logits, host.unsafe_ptr())
            var keys = ctx.enqueue_create_buffer[DType.uint64](
                RANKS * batch * CANDIDATE_SLOTS
            )
            var temp = ctx.enqueue_create_buffer[DType.float32](batch)
            var top_k = ctx.enqueue_create_buffer[DType.int64](batch)
            var top_p = ctx.enqueue_create_buffer[DType.float32](batch)
            var min_p = ctx.enqueue_create_buffer[DType.float32](batch)
            var seed = ctx.enqueue_create_buffer[DType.uint64](batch)
            var ids = ctx.enqueue_create_buffer[DType.int64](batch)
            temp.enqueue_fill(Float32(1.0))
            top_k.enqueue_fill(Int64(64))
            top_p.enqueue_fill(Float32(0.95))
            min_p.enqueue_fill(Float32(0.0))
            seed.enqueue_fill(UInt64(7))
            ctx.synchronize()
            var logits_ptr = logits.unsafe_ptr().as_unsafe_any_origin()
            var keys_ptr = keys.unsafe_ptr().as_unsafe_any_origin()
            var temp_ptr = temp.unsafe_ptr().as_unsafe_any_origin()
            var top_k_ptr = top_k.unsafe_ptr().as_unsafe_any_origin()
            var top_p_ptr = top_p.unsafe_ptr().as_unsafe_any_origin()
            var min_p_ptr = min_p.unsafe_ptr().as_unsafe_any_origin()
            var seed_ptr = seed.unsafe_ptr().as_unsafe_any_origin()
            var ids_ptr = ids.unsafe_ptr().as_unsafe_any_origin()

            # Every rank's rows hold the same shard's candidates, which costs
            # the sampler the same as distinct ones.
            for r in range(RANKS):
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=shard_cores),
                    shard_fn,
                    keys_ptr.unsafe_offset(r * batch * CANDIDATE_SLOTS),
                    logits_ptr,
                    temp_ptr,
                    batch,
                    batch,
                    SHARD,
                    r * SHARD,
                    CAP,
                    shard_cores,
                )
            ctx.synchronize()

            @__allow_legacy_any_origin_fields
            def launch_shard() raises {
                imm ctx,
                imm shard_fn,
                var keys_ptr,
                var logits_ptr,
                var temp_ptr,
                var batch,
                var shard_cores,
            }:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=shard_cores),
                    shard_fn,
                    keys_ptr,
                    logits_ptr,
                    temp_ptr,
                    batch,
                    batch,
                    SHARD,
                    0,
                    CAP,
                    shard_cores,
                )

            @__allow_legacy_any_origin_fields
            def launch_sample() raises {
                imm ctx,
                imm sample_fn,
                var ids_ptr,
                var keys_ptr,
                var temp_ptr,
                var top_k_ptr,
                var top_p_ptr,
                var min_p_ptr,
                var seed_ptr,
                var batch,
                var sample_cores,
            }:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=sample_cores),
                    sample_fn,
                    ids_ptr,
                    keys_ptr,
                    temp_ptr,
                    top_k_ptr,
                    top_p_ptr,
                    min_p_ptr,
                    seed_ptr,
                    RANKS,
                    batch,
                    batch,
                    CAP,
                    sample_cores,
                )

            var t_shard = _time_launches(ctx, launch_shard)
            var t_sample = _time_launches(ctx, launch_sample)
            print(
                "batch=",
                batch,
                " | vocab_shard_candidates ",
                t_shard,
                " us (",
                t_shard - shard_floor,
                " over empty on ",
                shard_cores,
                " cores) | sample_candidates ",
                t_sample,
                " us (",
                t_sample - sample_floor,
                " over empty on ",
                sample_cores,
                " cores)",
            )
            _ = logits^
            _ = keys^
            _ = temp^
            _ = top_k^
            _ = top_p^
            _ = min_p^
            _ = seed^
            _ = ids^
