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
"""Wall time of the Gated DeltaNet recurrence, VTCM kernel against one
`elementwise` work-item per state column.

The shapes are Qwen3.8-Flash-Next's per device at TP=4: 4 key heads, 12
value heads, `KD = VD = 128`, so `conv_dim = 2560`. Each dtype runs decode
batches and one prefill sequence with the layer's fp32 pool. Each arm's time
is a `perf_counter_ns` window around `outer` enqueues, divided by `outer`,
arms interleaved per rep; the printed figure is the median over `REPS`.
"""

from std.math import rsqrt, sin
from std.time import perf_counter_ns
from max.algorithm import elementwise
from layout import Coord, coord_to_index_list
from std.utils.index import IndexList

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.state_space import gated_delta_recurrence_fwd_npu

comptime STATE = DType.float32
comptime KD = 128
comptime VD = 128
comptime NK = 4
comptime NV = 12
comptime KEY_DIM = NK * KD
comptime VALUE_DIM = NV * VD
comptime CONV_DIM = 2 * KEY_DIM + VALUE_DIM
comptime WARMUP = 1
comptime REPS = 5


def _median(var xs: List[Float64]) -> Float64:
    sort(xs)
    return xs[len(xs) // 2]


def _column_recurrence[
    work_dtype: DType, state_dtype: DType
](
    p_out: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    p_qkv: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    p_decay: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    p_beta: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    p_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    p_slot: Pointer[UInt32, MutUnsafeAnyOrigin],
    p_roff: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    ctx: DeviceContext,
) raises:
    """The baseline: one work-item per (sequence, value head, column),
    reading its operands from DDR."""

    @__allow_legacy_any_origin_fields
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_out,
        var p_qkv,
        var p_decay,
        var p_beta,
        var p_state,
        var p_slot,
        var p_roff,
    }:
        var idx = rebind[IndexList[2]](coord_to_index_list(coord))
        var b = idx[0] // NV
        var h = idx[0] % NV
        var vd = idx[1]
        var kh = h // (NV // NK)
        var col = (Int(p_slot.unsafe_offset(b)[]) * NV + h) * KD * VD + vd
        var state = SIMD[DType.float32, KD](0)
        comptime for k in range(KD):
            state[k] = Float32(p_state.unsafe_offset(col + k * VD)[])
        for t in range(
            Int(p_roff.unsafe_offset(b)[]), Int(p_roff.unsafe_offset(b + 1)[])
        ):
            var row = t * CONV_DIM
            var q = SIMD[DType.float32, KD](0)
            var kr = SIMD[DType.float32, KD](0)
            comptime for k in range(KD):
                q[k] = Float32(p_qkv.unsafe_offset(row + kh * KD + k)[])
                kr[k] = Float32(
                    p_qkv.unsafe_offset(row + KEY_DIM + kh * KD + k)[]
                )
            var q_factor = rsqrt((q * q).reduce_add() + 1e-6) * rsqrt(
                Float32(KD)
            )
            var k_inv = rsqrt((kr * kr).reduce_add() + 1e-6)
            var decay = Float32(p_decay.unsafe_offset(t * NV + h)[])
            var beta = Float32(p_beta.unsafe_offset(t * NV + h)[])
            var v = Float32(
                p_qkv.unsafe_offset(row + 2 * KEY_DIM + h * VD + vd)[]
            )
            state = state * decay
            var delta = beta * (v - (state * kr).reduce_add() * k_inv)
            state = state + kr * (delta * k_inv)
            p_out.unsafe_offset(t * VALUE_DIM + h * VD + vd)[] = Scalar[
                work_dtype
            ]((state * q).reduce_add() * q_factor)
        comptime for k in range(KD):
            p_state.unsafe_offset(col + k * VD)[] = Scalar[state_dtype](
                state[k]
            )

    elementwise[simd_width=1](
        body, Coord(IndexList[2](batch_size * NV, VD)), ctx
    )


def bench_shape[
    WORK: DType
](ctx: DeviceContext, batch: Int, seq_len: Int, outer: Int) raises:
    var tokens = batch * seq_len
    var qkv_elems = tokens * CONV_DIM
    var gate_elems = tokens * NV
    var state_elems = batch * NV * KD * VD

    var qkv = List(
        length=qkv_elems,
        fill_with=lambda (i: Int) -> Scalar[WORK]: Scalar[WORK](
            sin(Float32(i) * 0.013)
        ),
    )
    var gates = List(length=gate_elems, fill=Scalar[WORK](0.9))
    var s_host = List(length=state_elems, fill=Scalar[STATE](0))
    var roff = List(
        length=batch + 1,
        fill_with=lambda (b: Int) {seq_len} -> UInt32: UInt32(b * seq_len),
    )
    var slots = List(
        length=batch, fill_with=lambda (b: Int) -> UInt32: UInt32(b)
    )

    var qkv_d = ctx.enqueue_create_buffer[WORK](qkv_elems)
    var decay_d = ctx.enqueue_create_buffer[WORK](gate_elems)
    var beta_d = ctx.enqueue_create_buffer[WORK](gate_elems)
    var out_d = ctx.enqueue_create_buffer[WORK](tokens * VALUE_DIM)
    var s_d = ctx.enqueue_create_buffer[STATE](state_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(qkv_d, qkv)
    ctx.enqueue_copy(decay_d, gates)
    ctx.enqueue_copy(beta_d, gates)
    ctx.enqueue_copy(s_d, s_host)
    ctx.enqueue_copy(roff_d, roff)
    ctx.enqueue_copy(slot_d, slots)
    ctx.synchronize()

    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()
    var qkv_p = qkv_d.unsafe_ptr().as_unsafe_any_origin()
    var decay_p = decay_d.unsafe_ptr().as_unsafe_any_origin()
    var beta_p = beta_d.unsafe_ptr().as_unsafe_any_origin()
    var s_p = s_d.unsafe_ptr().as_unsafe_any_origin()
    var slot_p = slot_d.unsafe_ptr().as_unsafe_any_origin()
    var roff_p = roff_d.unsafe_ptr().as_unsafe_any_origin()

    @always_inline
    @__allow_legacy_any_origin_fields
    def run(vtcm: Bool) raises {imm}:
        if vtcm:
            gated_delta_recurrence_fwd_npu[KEY_HEAD_DIM=KD, VALUE_HEAD_DIM=VD](
                out_p,
                qkv_p,
                decay_p,
                beta_p,
                s_p,
                slot_p,
                roff_p,
                batch,
                NV,
                NK,
                KEY_DIM,
                CONV_DIM,
                ctx,
            )
        else:
            _column_recurrence(
                out_p, qkv_p, decay_p, beta_p, s_p, slot_p, roff_p, batch, ctx
            )

    for _ in range(WARMUP):
        run(True)
        run(False)
    ctx.synchronize()

    var vtcm_us = List[Float64]()
    var column_us = List[Float64]()
    for _ in range(REPS):
        for arm in range(2):
            var t0 = perf_counter_ns()
            for _ in range(outer):
                run(arm == 0)
            ctx.synchronize()
            var us = Float64(perf_counter_ns() - t0) / Float64(outer) / 1e3
            if arm == 0:
                vtcm_us.append(us)
            else:
                column_us.append(us)

    var v = _median(vtcm_us^)
    var c = _median(column_us^)
    print(
        WORK,
        "batch=",
        batch,
        "seq_len=",
        seq_len,
        "vtcm_us=",
        v,
        "column_us=",
        c,
        "speedup=",
        c / v,
    )

    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_d^
    _ = decay_d^
    _ = beta_d^
    _ = out_d^
    _ = s_d^
    _ = roff_d^
    _ = slot_d^
    _ = qkv^
    _ = gates^
    _ = s_host^
    _ = roff^
    _ = slots^


def main() raises:
    print("== bench_gated_delta_recurrence (fp32 pool, TP=4 shapes) ==")
    with DeviceContext.qaic() as ctx:
        comptime for work in [DType.float16, DType.bfloat16, DType.float32]:
            for batch in [1, 8, 32]:
                bench_shape[work](ctx, batch, 1, 10)
            bench_shape[work](ctx, 1, 512, 2)
            bench_shape[work](ctx, 1, 2048, 1)
