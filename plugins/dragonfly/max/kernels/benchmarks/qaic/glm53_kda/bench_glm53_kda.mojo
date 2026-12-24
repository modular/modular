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
"""Wall-clock per-call time of GLM-5.3-Flash's KDA kernels on AI100.

Target: AI100 (aic100), `DRAGONFLY_NUM_CORES` NSPs, at the TP8 per-device shape:
`kda_conv1d` over 3072 channels with a 4-tap window, and `kda_recurrence`
over 8 heads of 128 x 128 fp32 state.

Both kernels are called through their launchers (`kda_conv1d`,
`kda_recurrence`), the functions the registered ops call, so the bench times
whichever kernel version the tree holds and includes the per-call host
dispatch production pays. The empty kernel is launched the same way: it is the
floor each decode row is read against.

The `decode_core` rows are an A/B of the fused decode op
(`kda_decode_core`, one launch) against the launches it replaces on the
decode path: `kda_conv1d`, `kda_recurrence` and one empty kernel for each of
the `GLUE_LAUNCHES` pointwise glue ops (concat and cast, silu, gate sigmoid
and norm, cast; `glm53_profile` session 3). The two are timed in alternating
windows of the same run, so drift hits both alike; a `sequence` window's time
is per decode step, all its launches included.
The `recurrence_a_log` rows run `kda_recurrence` with `a_log`,
as the stock `kda_decode` op does.

Each row is `RUNS` timed windows after one untimed warm-up window; a window
enqueues `launches` back-to-back calls and synchronizes once, and its time is
divided by `launches`. The pools are not reset between calls, so every call
carries state from the one before it, as decode does. Outputs and pools are
checked for non-finite values afterwards as a sanity check only; the kernel
tests own correctness.

One line per row:

```text
KDABENCH,<kernel>,<shape>,mean_us=..,min_us=..,max_us=..,n=..,launches=..,nonfinite=..
```
"""

from std.math import max, min
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.kda_conv import kda_conv1d
from builtin_kernels.qaic.glm53.kda_decode_core import kda_decode_core
from builtin_kernels.qaic.glm53.kda_recurrence import kda_recurrence
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime RUNS: Int = 10
comptime DECODE_LAUNCHES: Int = 20

comptime CONV_CHANNELS: Int = 3072
comptime CONV_KERNEL_SIZE: Int = 4
comptime CONV_WINDOW: Int = CONV_KERNEL_SIZE - 1

comptime RECURRENCE_HEADS: Int = 8
comptime RECURRENCE_HEAD_DIM: Int = 128

comptime GLUE_LAUNCHES: Int = 4
"""Pointwise glue launches per KDA layer the fused decode op removes."""
comptime NORM_EPS: Float32 = 1e-5


def _report(
    kernel: String,
    shape: String,
    times_us: List[Float64],
    launches: Int,
    nonfinite: Int,
):
    var total = Float64(0)
    var low = times_us[0]
    var high = times_us[0]
    for t in times_us:
        total += t
        low = min(low, t)
        high = max(high, t)
    print(
        "KDABENCH,",
        kernel,
        ",",
        shape,
        ",mean_us=",
        total / Float64(len(times_us)),
        ",min_us=",
        low,
        ",max_us=",
        high,
        ",n=",
        len(times_us),
        ",launches=",
        launches,
        ",nonfinite=",
        nonfinite,
        sep="",
    )


def _fill(
    ptr: Pointer[Float32, MutUnsafeAnyOrigin],
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
):
    for i in range(count):
        seed = seed * 1103515245 + 12345
        var unit = Float32(Int(seed >> 8) % 1000001) * 1e-6
        ptr.unsafe_store(i, low + (high - low) * unit)


def _fill_half(
    ptr: Pointer[Float16, MutUnsafeAnyOrigin],
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
):
    for i in range(count):
        seed = seed * 1103515245 + 12345
        var unit = Float32(Int(seed >> 8) % 1000001) * 1e-6
        ptr.unsafe_store(i, (low + (high - low) * unit).cast[.float16]())


def _count_nonfinite[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], count: Int) raises -> Int:
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.enqueue_copy(host, buffer)
    ctx.synchronize()
    var bad = 0
    for i in range(count):
        if not isfinite(host[i]):
            bad += 1
    return bad


def _bench_conv(
    ctx: DeviceContext,
    shape: String,
    lengths: List[Int],
    slots: List[Int],
    pool_rows: Int,
    launches: Int,
) raises -> Int:
    var batch = len(lengths)
    var tokens = 0
    for n in lengths:
        tokens += n
    var activations = tokens * CONV_CHANNELS
    var pool_elems = pool_rows * CONV_CHANNELS * CONV_WINDOW

    var qkv_h = ctx.enqueue_create_host_buffer[.float32](activations)
    var weight_h = ctx.enqueue_create_host_buffer[.float32](
        CONV_CHANNELS * CONV_KERNEL_SIZE
    )
    var pool_h = ctx.enqueue_create_host_buffer[.float32](pool_elems)
    var slot_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    var offsets_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    ctx.synchronize()
    var seed: UInt32 = 12345
    _fill(qkv_h.unsafe_ptr().as_unsafe_any_origin(), activations, seed, -1, 1)
    _fill(
        weight_h.unsafe_ptr().as_unsafe_any_origin(),
        CONV_CHANNELS * CONV_KERNEL_SIZE,
        seed,
        -0.1,
        0.1,
    )
    _fill(pool_h.unsafe_ptr().as_unsafe_any_origin(), pool_elems, seed, -1, 1)
    offsets_h[0] = 0
    for b in range(batch):
        slot_h[b] = UInt32(slots[b])
        offsets_h[b + 1] = offsets_h[b] + UInt32(lengths[b])

    var qkv_d = ctx.enqueue_create_buffer[.float32](activations)
    var weight_d = ctx.enqueue_create_buffer[.float32](
        CONV_CHANNELS * CONV_KERNEL_SIZE
    )
    var pool_d = ctx.enqueue_create_buffer[.float32](pool_elems)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    var offsets_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var out_d = ctx.enqueue_create_buffer[.float32](activations)
    ctx.enqueue_copy(qkv_d, qkv_h)
    ctx.enqueue_copy(weight_d, weight_h)
    ctx.enqueue_copy(pool_d, pool_h)
    ctx.enqueue_copy(slot_d, slot_h)
    ctx.enqueue_copy(offsets_d, offsets_h)
    ctx.synchronize()

    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            kda_conv1d(
                qkv_d.unsafe_ptr().as_unsafe_any_origin(),
                weight_d.unsafe_ptr().as_unsafe_any_origin(),
                pool_d.unsafe_ptr().as_unsafe_any_origin(),
                slot_d.unsafe_ptr().as_unsafe_any_origin(),
                offsets_d.unsafe_ptr().as_unsafe_any_origin(),
                out_d.unsafe_ptr().as_unsafe_any_origin(),
                CONV_CHANNELS,
                CONV_KERNEL_SIZE,
                batch,
                ctx,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(
                Float64(Int(end - start)) / (Float64(launches) * 1000.0)
            )

    var nonfinite = _count_nonfinite(ctx, out_d, activations)
    nonfinite += _count_nonfinite(ctx, pool_d, pool_elems)
    _report("conv1d", shape, times_us, launches, nonfinite)
    return nonfinite


def _bench_recurrence[
    a_log: Bool = False
](
    ctx: DeviceContext,
    shape: String,
    lengths: List[Int],
    slots: List[Int],
    pool_rows: Int,
    launches: Int,
) raises -> Int:
    var batch = len(lengths)
    var tokens = 0
    for n in lengths:
        tokens += n
    var activations = tokens * RECURRENCE_HEADS * RECURRENCE_HEAD_DIM
    var beta_elems = tokens * RECURRENCE_HEADS
    var bias_elems = RECURRENCE_HEADS * RECURRENCE_HEAD_DIM
    var pool_elems = (
        pool_rows * RECURRENCE_HEADS * RECURRENCE_HEAD_DIM * RECURRENCE_HEAD_DIM
    )

    var q_h = ctx.enqueue_create_host_buffer[.float32](activations)
    var k_h = ctx.enqueue_create_host_buffer[.float32](activations)
    var v_h = ctx.enqueue_create_host_buffer[.float32](activations)
    var gate_h = ctx.enqueue_create_host_buffer[.float32](activations)
    var beta_h = ctx.enqueue_create_host_buffer[.float32](beta_elems)
    var decay_h = ctx.enqueue_create_host_buffer[.float32](RECURRENCE_HEADS)
    var bias_h = ctx.enqueue_create_host_buffer[.float32](bias_elems)
    var seqlens_h = ctx.enqueue_create_host_buffer[.int32](batch + 1)
    var indices_h = ctx.enqueue_create_host_buffer[.int32](batch)
    var pool_h = ctx.enqueue_create_host_buffer[.float32](pool_elems)
    ctx.synchronize()
    var seed: UInt32 = 20261030
    _fill(q_h.unsafe_ptr().as_unsafe_any_origin(), activations, seed, -0.3, 1.2)
    _fill(k_h.unsafe_ptr().as_unsafe_any_origin(), activations, seed, -0.3, 1.2)
    _fill(v_h.unsafe_ptr().as_unsafe_any_origin(), activations, seed, -0.3, 1.2)
    _fill(
        gate_h.unsafe_ptr().as_unsafe_any_origin(), activations, seed, -2.0, 2.0
    )
    _fill(
        beta_h.unsafe_ptr().as_unsafe_any_origin(), beta_elems, seed, -3.0, 3.0
    )
    # With `a_log`, the operand is `A_log`, over about the log of that range.
    _fill(
        decay_h.unsafe_ptr().as_unsafe_any_origin(),
        RECURRENCE_HEADS,
        seed,
        Float32(-0.1) if a_log else 0.9,
        Float32(2.0) if a_log else 8.0,
    )
    _fill(
        bias_h.unsafe_ptr().as_unsafe_any_origin(), bias_elems, seed, -4.0, 0.7
    )
    _fill(
        pool_h.unsafe_ptr().as_unsafe_any_origin(), pool_elems, seed, -0.2, 0.2
    )
    seqlens_h[0] = 0
    for b in range(batch):
        seqlens_h[b + 1] = seqlens_h[b] + Int32(lengths[b])
        indices_h[b] = Int32(slots[b])

    var q_d = ctx.enqueue_create_buffer[.float32](activations)
    var k_d = ctx.enqueue_create_buffer[.float32](activations)
    var v_d = ctx.enqueue_create_buffer[.float32](activations)
    var gate_d = ctx.enqueue_create_buffer[.float32](activations)
    var beta_d = ctx.enqueue_create_buffer[.float32](beta_elems)
    var decay_d = ctx.enqueue_create_buffer[.float32](RECURRENCE_HEADS)
    var bias_d = ctx.enqueue_create_buffer[.float32](bias_elems)
    var seqlens_d = ctx.enqueue_create_buffer[.int32](batch + 1)
    var indices_d = ctx.enqueue_create_buffer[.int32](batch)
    var pool_d = ctx.enqueue_create_buffer[.float32](pool_elems)
    var out_d = ctx.enqueue_create_buffer[.float32](activations)
    ctx.enqueue_copy(q_d, q_h)
    ctx.enqueue_copy(k_d, k_h)
    ctx.enqueue_copy(v_d, v_h)
    ctx.enqueue_copy(gate_d, gate_h)
    ctx.enqueue_copy(beta_d, beta_h)
    ctx.enqueue_copy(decay_d, decay_h)
    ctx.enqueue_copy(bias_d, bias_h)
    ctx.enqueue_copy(seqlens_d, seqlens_h)
    ctx.enqueue_copy(indices_d, indices_h)
    ctx.enqueue_copy(pool_d, pool_h)
    ctx.synchronize()

    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            kda_recurrence[a_log=a_log](
                q_d.unsafe_ptr().as_unsafe_any_origin(),
                k_d.unsafe_ptr().as_unsafe_any_origin(),
                v_d.unsafe_ptr().as_unsafe_any_origin(),
                gate_d.unsafe_ptr().as_unsafe_any_origin(),
                beta_d.unsafe_ptr().as_unsafe_any_origin(),
                decay_d.unsafe_ptr().as_unsafe_any_origin(),
                bias_d.unsafe_ptr().as_unsafe_any_origin(),
                seqlens_d.unsafe_ptr().as_unsafe_any_origin(),
                pool_d.unsafe_ptr().as_unsafe_any_origin(),
                indices_d.unsafe_ptr().as_unsafe_any_origin(),
                out_d.unsafe_ptr().as_unsafe_any_origin(),
                RECURRENCE_HEADS,
                RECURRENCE_HEAD_DIM,
                batch,
                ctx,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(
                Float64(Int(end - start)) / (Float64(launches) * 1000.0)
            )

    var nonfinite = _count_nonfinite(ctx, out_d, activations)
    nonfinite += _count_nonfinite(ctx, pool_d, pool_elems)
    _report(
        "recurrence_a_log" if a_log else "recurrence",
        shape,
        times_us,
        launches,
        nonfinite,
    )
    return nonfinite


def _device_buffer[
    dtype: DType
](
    ctx: DeviceContext,
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
) raises -> DeviceBuffer[dtype]:
    """A device buffer of `count` values drawn from `[low, high)`."""
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.synchronize()
    comptime if dtype == .float16:
        _fill_half(
            host.unsafe_ptr().unsafe_bitcast[Float16]().as_unsafe_any_origin(),
            count,
            seed,
            low,
            high,
        )
    else:
        _fill(
            host.unsafe_ptr().unsafe_bitcast[Float32]().as_unsafe_any_origin(),
            count,
            seed,
            low,
            high,
        )
    var device = ctx.enqueue_create_buffer[dtype](count)
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


def _bench_decode_core(
    ctx: DeviceContext,
    shape: String,
    slots: List[Int],
    pool_rows: Int,
    launches: Int,
) raises -> Int:
    var batch = len(slots)
    var heads = RECURRENCE_HEADS
    var head_dim = RECURRENCE_HEAD_DIM
    var width = heads * head_dim
    var activations = batch * width
    var conv_pool_elems = pool_rows * CONV_CHANNELS * CONV_WINDOW
    var state_pool_elems = pool_rows * heads * head_dim * head_dim
    var seed: UInt32 = 20261031

    # The fused op's operands: fp16 projection outputs, fp32 weights.
    var q16 = _device_buffer[.float16](ctx, activations, seed, -1.0, 1.0)
    var k16 = _device_buffer[.float16](ctx, activations, seed, -1.0, 1.0)
    var v16 = _device_buffer[.float16](ctx, activations, seed, -1.0, 1.0)
    var gate16 = _device_buffer[.float16](ctx, activations, seed, -2.0, 2.0)
    var beta16 = _device_buffer[.float16](ctx, batch * heads, seed, -3.0, 3.0)
    var out_gate16 = _device_buffer[.float16](ctx, activations, seed, -2.0, 2.0)
    var weight = _device_buffer[.float32](
        ctx, CONV_CHANNELS * CONV_KERNEL_SIZE, seed, -0.5, 0.5
    )
    var decay = _device_buffer[.float32](ctx, heads, seed, 0.9, 8.0)
    var bias = _device_buffer[.float32](ctx, width, seed, -4.0, 0.7)
    var norm_weight = _device_buffer[.float32](ctx, head_dim, seed, 0.8, 1.2)
    var conv_pool = _device_buffer[.float32](
        ctx, conv_pool_elems, seed, -1.0, 1.0
    )
    var state_pool = _device_buffer[.float32](
        ctx, state_pool_elems, seed, -0.2, 0.2
    )
    var normed = ctx.enqueue_create_buffer[.float16](activations)

    # The separate ops' operands: the fp32 activations the glue produces.
    var qkv = _device_buffer[.float32](
        ctx, batch * CONV_CHANNELS, seed, -1.0, 1.0
    )
    var conv_out = ctx.enqueue_create_buffer[.float32](batch * CONV_CHANNELS)
    var q = _device_buffer[.float32](ctx, activations, seed, -0.3, 1.2)
    var k = _device_buffer[.float32](ctx, activations, seed, -0.3, 1.2)
    var v = _device_buffer[.float32](ctx, activations, seed, -0.3, 1.2)
    var gate = _device_buffer[.float32](ctx, activations, seed, -2.0, 2.0)
    var beta = _device_buffer[.float32](ctx, batch * heads, seed, -3.0, 3.0)
    var core_out = ctx.enqueue_create_buffer[.float32](activations)
    var unfused_conv_pool = _device_buffer[.float32](
        ctx, conv_pool_elems, seed, -1.0, 1.0
    )
    var unfused_state_pool = _device_buffer[.float32](
        ctx, state_pool_elems, seed, -0.2, 0.2
    )

    var slot_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    var offsets_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var seqlens_h = ctx.enqueue_create_host_buffer[.int32](batch + 1)
    var indices_h = ctx.enqueue_create_host_buffer[.int32](batch)
    ctx.synchronize()
    offsets_h[0] = 0
    seqlens_h[0] = 0
    for b in range(batch):
        slot_h[b] = UInt32(slots[b])
        indices_h[b] = Int32(slots[b])
        offsets_h[b + 1] = UInt32(b + 1)
        seqlens_h[b + 1] = Int32(b + 1)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    var offsets_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var seqlens_d = ctx.enqueue_create_buffer[.int32](batch + 1)
    var indices_d = ctx.enqueue_create_buffer[.int32](batch)
    ctx.enqueue_copy(slot_d, slot_h)
    ctx.enqueue_copy(offsets_d, offsets_h)
    ctx.enqueue_copy(seqlens_d, seqlens_h)
    ctx.enqueue_copy(indices_d, indices_h)
    var empty_target = ctx.enqueue_create_buffer[.float32](32)
    ctx.synchronize()

    var fused_us = List[Float64]()
    var sequence_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            kda_decode_core(
                q16.unsafe_ptr().as_unsafe_any_origin(),
                k16.unsafe_ptr().as_unsafe_any_origin(),
                v16.unsafe_ptr().as_unsafe_any_origin(),
                gate16.unsafe_ptr().as_unsafe_any_origin(),
                beta16.unsafe_ptr().as_unsafe_any_origin(),
                out_gate16.unsafe_ptr().as_unsafe_any_origin(),
                weight.unsafe_ptr().as_unsafe_any_origin(),
                decay.unsafe_ptr().as_unsafe_any_origin(),
                bias.unsafe_ptr().as_unsafe_any_origin(),
                norm_weight.unsafe_ptr().as_unsafe_any_origin(),
                conv_pool.unsafe_ptr().as_unsafe_any_origin(),
                state_pool.unsafe_ptr().as_unsafe_any_origin(),
                slot_d.unsafe_ptr().as_unsafe_any_origin(),
                normed.unsafe_ptr().as_unsafe_any_origin(),
                heads,
                head_dim,
                batch,
                NORM_EPS,
                ctx,
            )
        ctx.synchronize()
        var middle = perf_counter_ns()
        for _ in range(launches):
            kda_conv1d(
                qkv.unsafe_ptr().as_unsafe_any_origin(),
                weight.unsafe_ptr().as_unsafe_any_origin(),
                unfused_conv_pool.unsafe_ptr().as_unsafe_any_origin(),
                slot_d.unsafe_ptr().as_unsafe_any_origin(),
                offsets_d.unsafe_ptr().as_unsafe_any_origin(),
                conv_out.unsafe_ptr().as_unsafe_any_origin(),
                CONV_CHANNELS,
                CONV_KERNEL_SIZE,
                batch,
                ctx,
            )
            for _ in range(GLUE_LAUNCHES):
                var compiled = ctx.compile_function[empty_kernel]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                    compiled,
                    empty_target.unsafe_ptr().as_unsafe_any_origin(),
                )
            kda_recurrence(
                q.unsafe_ptr().as_unsafe_any_origin(),
                k.unsafe_ptr().as_unsafe_any_origin(),
                v.unsafe_ptr().as_unsafe_any_origin(),
                gate.unsafe_ptr().as_unsafe_any_origin(),
                beta.unsafe_ptr().as_unsafe_any_origin(),
                decay.unsafe_ptr().as_unsafe_any_origin(),
                bias.unsafe_ptr().as_unsafe_any_origin(),
                seqlens_d.unsafe_ptr().as_unsafe_any_origin(),
                unfused_state_pool.unsafe_ptr().as_unsafe_any_origin(),
                indices_d.unsafe_ptr().as_unsafe_any_origin(),
                core_out.unsafe_ptr().as_unsafe_any_origin(),
                heads,
                head_dim,
                batch,
                ctx,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            fused_us.append(
                Float64(Int(middle - start)) / (Float64(launches) * 1000.0)
            )
            sequence_us.append(
                Float64(Int(end - middle)) / (Float64(launches) * 1000.0)
            )

    var fused_nonfinite = _count_nonfinite(ctx, normed, activations)
    fused_nonfinite += _count_nonfinite(ctx, conv_pool, conv_pool_elems)
    fused_nonfinite += _count_nonfinite(ctx, state_pool, state_pool_elems)
    var sequence_nonfinite = _count_nonfinite(ctx, core_out, activations)
    sequence_nonfinite += _count_nonfinite(
        ctx, unfused_state_pool, state_pool_elems
    )
    _report("decode_core", shape, fused_us, launches, fused_nonfinite)
    _report(
        String("sequence_conv_glue", GLUE_LAUNCHES, "_recurrence"),
        shape,
        sequence_us,
        launches,
        sequence_nonfinite,
    )
    return fused_nonfinite + sequence_nonfinite


def empty_kernel(output: Pointer[Float32, MutUnsafeAnyOrigin]):
    """Returns at once on every thread: the cost of a launch and nothing else.
    """
    return


def _bench_launch_floor(ctx: DeviceContext) raises:
    var buffer = ctx.enqueue_create_buffer[.float32](32)
    var output = buffer.unsafe_ptr().as_unsafe_any_origin()
    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        # Compiled per call, as the KDA launchers do, so the floor carries the
        # same host-side function lookup the decode rows carry.
        for _ in range(DECODE_LAUNCHES):
            var compiled = ctx.compile_function[empty_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                output,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(
                Float64(Int(end - start)) / (Float64(DECODE_LAUNCHES) * 1000.0)
            )
    _report("empty_kernel", "launch_floor", times_us, DECODE_LAUNCHES, 0)


def main() raises:
    with DeviceContext.qaic() as ctx:
        _bench_launch_floor(ctx)
        var nonfinite = 0
        # Distinct, unsorted pool rows with untouched rows between them, so a
        # batched call reads and writes scattered rows as the scheduler hands
        # them out.
        nonfinite += _bench_conv(ctx, "decode_b1", [1], [1], 3, DECODE_LAUNCHES)
        nonfinite += _bench_conv(
            ctx,
            "decode_b8",
            [1, 1, 1, 1, 1, 1, 1, 1],
            [5, 2, 7, 0, 9, 3, 1, 6],
            10,
            DECODE_LAUNCHES,
        )
        nonfinite += _bench_conv(ctx, "prefill_T1024_b1", [1024], [1], 3, 10)
        nonfinite += _bench_conv(ctx, "prefill_T4096_b1", [4096], [1], 3, 4)
        nonfinite += _bench_recurrence(
            ctx, "decode_b1", [1], [1], 3, DECODE_LAUNCHES
        )
        nonfinite += _bench_recurrence(
            ctx, "decode_b4", [1, 1, 1, 1], [3, 1, 0, 4], 5, DECODE_LAUNCHES
        )
        nonfinite += _bench_recurrence(
            ctx,
            "decode_b8",
            [1, 1, 1, 1, 1, 1, 1, 1],
            [3, 7, 1, 8, 0, 5, 2, 6],
            9,
            DECODE_LAUNCHES,
        )
        nonfinite += _bench_recurrence(ctx, "prefill_T256_b1", [256], [1], 3, 4)
        nonfinite += _bench_decode_core(
            ctx, "decode_b1", [1], 3, DECODE_LAUNCHES
        )
        nonfinite += _bench_decode_core(
            ctx,
            "decode_b8",
            [3, 7, 1, 8, 0, 5, 2, 6],
            9,
            DECODE_LAUNCHES,
        )
        nonfinite += _bench_recurrence[a_log=True](
            ctx, "decode_b1", [1], [1], 3, DECODE_LAUNCHES
        )
        nonfinite += _bench_recurrence[a_log=True](
            ctx,
            "decode_b8",
            [1, 1, 1, 1, 1, 1, 1, 1],
            [3, 7, 1, 8, 0, 5, 2, 6],
            9,
            DECODE_LAUNCHES,
        )
        nonfinite += _bench_recurrence[a_log=True](
            ctx, "prefill_T256_b1", [256], [1], 3, 4
        )
        if nonfinite > 0:
            raise Error(
                "bench_glm53_kda: ", nonfinite, " non-finite output values"
            )
