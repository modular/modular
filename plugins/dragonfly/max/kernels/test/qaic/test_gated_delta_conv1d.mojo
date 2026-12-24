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
"""Differential test for the Gated DeltaNet conv1d kernels against an f64
host model.

Both kernels, the vector one (`gated_delta_conv1d_fwd_npu`, one HVX vector
of channels, 32 for fp32 and 64 for fp16 and bf16) and the one-channel
fallback (`gated_delta_conv1d_fwd_scalar_npu`), run a ragged batch holding a
prefill, a decode step, an empty sequence, and sequences shorter than the
window, each reading and updating a pool slot out of order. The activations
and the pool are independent dtypes: fp32/fp32, fp16 and bf16 activations
with an fp32 pool, and fp16 for both. The fallback also runs at kernel size
2, a width the vector kernel does not compile. Checks:

- Every output row matches the host model.
- Each used slot ends holding the last K-1 entries of its sequence's
  window and input, exactly; for a short sequence that keeps part of the old
  window.
- Slots no sequence names are left untouched.
- With `WRITE_STATE=False` the output is the same and the pool is untouched.
- With `SILU`, at fp32 activations, each output is SiLU of the host sum.
"""

from std.math import exp, sin
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.state_space import (
    conv1d_vector_lanes,
    gated_delta_conv1d_fwd_npu,
    gated_delta_conv1d_fwd_scalar_npu,
)


def _value(i: Int, scale: Float64) -> Float32:
    return Float32(sin(Float64(i + 1) * scale) * 0.8)


def _ext[
    work_dtype: DType, state_dtype: DType, K: Int
](
    state: ImmPointer[Scalar[state_dtype], _],
    qkv: ImmPointer[Scalar[work_dtype], _],
    base: Int,
    start: Int,
    conv_dim: Int,
    c: Int,
    i: Int,
) -> Float32:
    """Entry `i` of channel `c`'s ext: the old window (oldest first), then the
    sequence's inputs, each widened from the dtype it is stored in."""
    if i < K - 1:
        return Float32(state.unsafe_offset(base + i)[])
    return Float32(qkv.unsafe_offset((start + i - (K - 1)) * conv_dim + c)[])


def _run_case[
    work_dtype: DType,
    state_dtype: DType,
    VECTOR: Bool,
    WRITE_STATE: Bool,
    nseq: Int,
    *,
    K: Int = 4,
    SILU: Bool = False,
](
    ctx: DeviceContext,
    name: String,
    conv_dim: Int,
    seq_lens: Array[Int, nseq],
    slots: Array[Int, nseq],
    max_slots: Int,
    pad: Int = 0,
) raises -> Bool:
    # `pad` extra channels per pool row: the kernels step by the row width.
    var stride = conv_dim + pad
    var batch = nseq
    var total = 0
    for b in range(batch):
        total += seq_lens[b]
    var q_elems = max(total, 1) * conv_dim
    var state_elems = max_slots * stride * (K - 1)

    var qkv = List(
        length=q_elems,
        fill_with=lambda (i: Int) -> Scalar[work_dtype]: Scalar[work_dtype](
            _value(i, 0.0371)
        ),
    )
    var weight = List(
        length=conv_dim * K,
        fill_with=lambda (i: Int) -> Scalar[work_dtype]: Scalar[work_dtype](
            _value(i, 0.113)
        ),
    )

    def state_init(i: Int) -> Scalar[state_dtype]:
        return Scalar[state_dtype](_value(i, 0.0593))

    var state = List(length=state_elems, fill_with=state_init)
    var state_in = List(length=state_elems, fill_with=state_init)
    var out = List(length=q_elems, fill=Scalar[work_dtype](-99.0))
    var roff = List(length=batch + 1, fill=UInt32(0))
    var slot_ids = List(length=batch, fill=UInt32(0))
    roff[0] = 0
    for b in range(batch):
        roff[b + 1] = roff[b] + UInt32(seq_lens[b])
        slot_ids[b] = UInt32(slots[b])

    var qkv_d = ctx.enqueue_create_buffer[work_dtype](q_elems)
    var w_d = ctx.enqueue_create_buffer[work_dtype](conv_dim * K)
    var state_d = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var out_d = ctx.enqueue_create_buffer[work_dtype](q_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(qkv_d, qkv)
    ctx.enqueue_copy(w_d, weight)
    ctx.enqueue_copy(state_d, state)
    ctx.enqueue_copy(out_d, out)
    ctx.enqueue_copy(roff_d, roff)
    ctx.enqueue_copy(slot_d, slot_ids)

    comptime if VECTOR:
        gated_delta_conv1d_fwd_npu[
            KERNEL_SIZE=K, WRITE_STATE=WRITE_STATE, SILU=SILU
        ](
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            w_d.unsafe_ptr().as_unsafe_any_origin(),
            state_d.unsafe_ptr().as_unsafe_any_origin(),
            slot_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            conv_dim,
            ctx,
            stride,
        )
    else:
        gated_delta_conv1d_fwd_scalar_npu[
            KERNEL_SIZE=K, WRITE_STATE=WRITE_STATE, SILU=SILU
        ](
            out_d.unsafe_ptr().as_unsafe_any_origin(),
            qkv_d.unsafe_ptr().as_unsafe_any_origin(),
            w_d.unsafe_ptr().as_unsafe_any_origin(),
            state_d.unsafe_ptr().as_unsafe_any_origin(),
            slot_d.unsafe_ptr().as_unsafe_any_origin(),
            roff_d.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            conv_dim,
            ctx,
            stride,
        )
    ctx.synchronize()
    ctx.enqueue_copy(out, out_d)
    ctx.enqueue_copy(state, state_d)
    ctx.synchronize()

    var ok = True
    var errors = 0
    var used = List[Bool](length=max_slots, fill=False)
    for b in range(batch):
        var slot = slots[b]
        used[slot] = True
        var start = Int(roff[b])
        var n = seq_lens[b]
        for c in range(conv_dim):
            var base = (slot * stride + c) * (K - 1)
            for t in range(n):
                var want_f = Float32(0)
                for k in range(K):
                    want_f += Float32(weight[c * K + k]) * _ext[
                        work_dtype, state_dtype, K
                    ](
                        state_in.unsafe_ptr(),
                        qkv.unsafe_ptr(),
                        base,
                        start,
                        conv_dim,
                        c,
                        t + k,
                    )
                comptime if SILU:
                    var sum = Float64(want_f)
                    want_f = Float32(sum / (1.0 + exp(-sum)))
                # The kernel sums in fp32 and rounds to `work_dtype` once, so
                # the reference is rounded the same way. An HVX sum can differ
                # from it by a couple of fp32 ulps, which flips the rounding of
                # a sum that lands on a tie, so either neighbor passes. fp32
                # has no rounding step to hide that difference.
                var got = out[(start + t) * conv_dim + c]
                var slack = Float32(1e-6) * abs(want_f)
                var differ = (
                    got != Scalar[work_dtype](want_f)
                    and got != Scalar[work_dtype](want_f - slack)
                    and got != Scalar[work_dtype](want_f + slack)
                )
                comptime if work_dtype == DType.float32:
                    differ = abs(Float64(got) - Float64(want_f)) > 1e-5 * (
                        1.0 + abs(Float64(want_f))
                    )
                if differ:
                    if errors < 8:
                        print(
                            "  out mismatch b=",
                            b,
                            "t=",
                            t,
                            "c=",
                            c,
                            "got=",
                            got,
                            "want=",
                            want_f,
                        )
                    errors += 1
            for j in range(K - 1):
                var want_s = Scalar[state_dtype](
                    _ext[work_dtype, state_dtype, K](
                        state_in.unsafe_ptr(),
                        qkv.unsafe_ptr(),
                        base,
                        start,
                        conv_dim,
                        c,
                        n + j,
                    )
                ) if WRITE_STATE else state_in[base + j]
                var got_s = state[base + j]
                if got_s != want_s:
                    if errors < 8:
                        print(
                            "  state mismatch b=",
                            b,
                            "c=",
                            c,
                            "j=",
                            j,
                            "got=",
                            got_s,
                            "want=",
                            want_s,
                        )
                    errors += 1
    for slot in range(max_slots):
        var first = 0 if not used[slot] else conv_dim * (K - 1)
        for i in range(first, stride * (K - 1)):
            var at = slot * stride * (K - 1) + i
            if state[at] != state_in[at]:
                if errors < 8:
                    print("  unused state", slot, "written at", i)
                errors += 1
    if errors:
        ok = False
    print("  ", name, "PASS" if ok else "FAIL", "errors=", errors)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = slot_ids^
    return ok


def _check[
    work_dtype: DType, state_dtype: DType
](ctx: DeviceContext, label: String) raises -> Bool:
    """The ragged batch at `work_dtype` activations and a `state_dtype` pool.

    The vector cases use two HVX vectors of channels, so fp16 and bf16 cover
    128 channels and fp32 covers 64. The scalar cases use 40 channels, which
    is a whole vector for none of them.
    """
    comptime lanes = conv1d_vector_lanes[work_dtype]()
    var seq_lens = [37, 1, 0, 2, 5, 1]
    var slots = [4, 0, 6, 2, 7, 5]
    var decode_lens = [1, 1, 1]
    var decode_slots = [2, 0, 1]
    var ok = True
    ok &= _run_case[work_dtype, state_dtype, True, True](
        ctx, label + " vector", 2 * lanes, seq_lens, slots, 9
    )
    ok &= _run_case[work_dtype, state_dtype, True, False](
        ctx, label + " vector read-only", 2 * lanes, seq_lens, slots, 9
    )
    ok &= _run_case[work_dtype, state_dtype, True, True](
        ctx, label + " vector decode", 2 * lanes, decode_lens, decode_slots, 3
    )
    ok &= _run_case[work_dtype, state_dtype, False, True](
        ctx, label + " scalar", 40, seq_lens, slots, 9
    )
    ok &= _run_case[work_dtype, state_dtype, False, False](
        ctx, label + " scalar read-only", 40, seq_lens, slots, 9
    )
    ok &= _run_case[work_dtype, state_dtype, True, True](
        ctx,
        label + " vector padded rows",
        2 * lanes,
        seq_lens,
        slots,
        9,
        3 * lanes,
    )
    ok &= _run_case[work_dtype, state_dtype, False, True](
        ctx, label + " scalar padded rows", 40, seq_lens, slots, 9, 24
    )
    comptime if work_dtype == DType.float32:
        ok &= _run_case[work_dtype, state_dtype, True, True, SILU=True](
            ctx, label + " vector silu", 2 * lanes, seq_lens, slots, 9
        )
        ok &= _run_case[work_dtype, state_dtype, True, True, SILU=True](
            ctx,
            label + " vector decode silu",
            2 * lanes,
            decode_lens,
            decode_slots,
            3,
        )
        ok &= _run_case[work_dtype, state_dtype, False, True, SILU=True](
            ctx, label + " scalar silu", 40, seq_lens, slots, 9
        )
    ok &= _run_case[work_dtype, state_dtype, False, True, K=2](
        ctx, label + " scalar k2", 40, seq_lens, slots, 9
    )
    ok &= _run_case[work_dtype, state_dtype, False, False, K=2](
        ctx, label + " scalar k2 read-only", 40, seq_lens, slots, 9
    )
    return ok


def main() raises:
    print("== test_gated_delta_conv1d ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        # fp32 throughout, then the production split (model dtype activations,
        # fp32 pool) for both model dtypes, then a pool stored in fp16.
        ok &= _check[DType.float32, DType.float32](ctx, "f32/f32")
        ok &= _check[DType.float16, DType.float32](ctx, "f16/f32")
        ok &= _check[DType.bfloat16, DType.float32](ctx, "bf16/f32")
        ok &= _check[DType.float16, DType.float16](ctx, "f16/f16")
        # A single sequence wide enough (conv_dim 10240, 4096 rows) that
        # each core's body loop needs more than one VTCM tile even at the
        # single-buffered budget, exercising the double-buffered pipeline
        # across real tile boundaries rather than its single-tile fallback.
        ok &= _run_case[DType.float16, DType.float32, True, True](
            ctx, "f16/f32 vector multi-tile", 10240, [4096], [0], 1
        )
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
