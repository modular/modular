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
"""Wall time of the Gated DeltaNet conv1d, vector kernel against the
one-channel kernel.

Qwen3.8-Flash-Next's conv is `conv_dim = 2 * 2048 + 6144 = 10240` channels
wide, 2560 per device at TP=4. Each shape runs decode batches and one
prefill sequence, for each activation dtype, with the layer's fp32 pool.
Each arm's time is a `perf_counter_ns` window around `OUTER`
enqueues, divided by `OUTER`, arms interleaved per rep; the printed
figure is the median over `REPS`.
The SiLU rows time the vector kernel with `SILU` off and on in the two arms,
at GLM-5.3-Flash's 3072 fp32 channels per device at TP=8,
as the stock op runs it.
"""

from std.math import sin
from std.time import perf_counter_ns

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.state_space import (
    gated_delta_conv1d_fwd_npu,
    gated_delta_conv1d_fwd_scalar_npu,
)

comptime STATE = DType.float32
comptime K = 4
comptime WARMUP = 2
comptime OUTER = 10
comptime REPS = 7


def _median(var xs: List[Float64]) -> Float64:
    sort(xs)
    return xs[len(xs) // 2]


def bench_shape[
    WORK: DType, SILU_AB: Bool = False
](ctx: DeviceContext, conv_dim: Int, batch: Int, seq_len: Int) raises:
    var tokens = batch * seq_len
    var q_elems = tokens * conv_dim
    var state_elems = batch * conv_dim * (K - 1)

    var host = List(
        length=q_elems,
        fill_with=lambda (i: Int) -> Scalar[WORK]: Scalar[WORK](
            sin(Float32(i) * 0.013)
        ),
    )
    var w_host = List(
        length=conv_dim * K,
        fill_with=lambda (i: Int) -> Scalar[WORK]: Scalar[WORK](
            sin(Float32(i) * 0.071)
        ),
    )
    var s_host = List(length=state_elems, fill=Scalar[STATE](0))
    var roff = List(
        length=batch + 1,
        fill_with=lambda (b: Int) {seq_len} -> UInt32: UInt32(b * seq_len),
    )
    var slots = List(
        length=batch, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )

    var in_d = ctx.enqueue_create_buffer[WORK](q_elems)
    var out_d = ctx.enqueue_create_buffer[WORK](q_elems)
    var w_d = ctx.enqueue_create_buffer[WORK](conv_dim * K)
    var s_d = ctx.enqueue_create_buffer[STATE](state_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(in_d, host)
    ctx.enqueue_copy(w_d, w_host)
    ctx.enqueue_copy(s_d, s_host)
    ctx.enqueue_copy(roff_d, roff)
    ctx.enqueue_copy(slot_d, slots)
    ctx.synchronize()

    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()
    var in_p = in_d.unsafe_ptr().as_unsafe_any_origin()
    var w_p = w_d.unsafe_ptr().as_unsafe_any_origin()
    var s_p = s_d.unsafe_ptr().as_unsafe_any_origin()
    var slot_p = slot_d.unsafe_ptr().as_unsafe_any_origin()
    var roff_p = roff_d.unsafe_ptr().as_unsafe_any_origin()

    @always_inline
    @__allow_legacy_any_origin_fields
    def run(vector: Bool) raises {imm}:
        if vector:
            gated_delta_conv1d_fwd_npu[KERNEL_SIZE=K](
                out_p, in_p, w_p, s_p, slot_p, roff_p, batch, conv_dim, ctx
            )
        elif SILU_AB:
            gated_delta_conv1d_fwd_npu[KERNEL_SIZE=K, SILU=SILU_AB](
                out_p, in_p, w_p, s_p, slot_p, roff_p, batch, conv_dim, ctx
            )
        else:
            gated_delta_conv1d_fwd_scalar_npu[KERNEL_SIZE=K](
                out_p, in_p, w_p, s_p, slot_p, roff_p, batch, conv_dim, ctx
            )

    for _ in range(WARMUP):
        run(True)
        run(False)
    ctx.synchronize()

    var vec_us = List[Float64]()
    var scalar_us = List[Float64]()
    for _ in range(REPS):
        for arm in range(2):
            var t0 = perf_counter_ns()
            for _ in range(OUTER):
                run(arm == 0)
            ctx.synchronize()
            var us = Float64(perf_counter_ns() - t0) / Float64(OUTER) / 1e3
            if arm == 0:
                vec_us.append(us)
            else:
                scalar_us.append(us)

    var v = _median(vec_us^)
    var s = _median(scalar_us^)
    comptime if SILU_AB:
        print(
            WORK,
            "conv_dim=",
            conv_dim,
            "batch=",
            batch,
            "seq_len=",
            seq_len,
            "silu_off_us=",
            v,
            "silu_on_us=",
            s,
        )
    else:
        print(
            WORK,
            "conv_dim=",
            conv_dim,
            "batch=",
            batch,
            "seq_len=",
            seq_len,
            "vector_us=",
            v,
            "scalar_us=",
            s,
            "speedup=",
            s / v,
        )

    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = in_d^
    _ = out_d^
    _ = w_d^
    _ = s_d^
    _ = roff_d^
    _ = slot_d^
    _ = host^
    _ = w_host^
    _ = s_host^
    _ = roff^
    _ = slots^


def main() raises:
    print("== bench_gated_delta_conv1d (fp32 pool) ==")
    with DeviceContext.qaic() as ctx:
        comptime for work in [DType.float16, DType.bfloat16, DType.float32]:
            for conv_dim in [2560, 10240]:
                for batch in [1, 8, 32]:
                    bench_shape[work](ctx, conv_dim, batch, 1)
                bench_shape[work](ctx, conv_dim, 1, 2048)
        for batch in [1, 8, 32]:
            bench_shape[DType.float32, SILU_AB=True](ctx, 3072, batch, 1)
        bench_shape[DType.float32, SILU_AB=True](ctx, 3072, 1, 2048)
