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
"""Differential test for the Gated DeltaNet recurrence against an f64 host
model.

`gated_delta_recurrence_fwd_npu` runs ragged batches with two value heads
per key head: a prefill longer than one staged tile next to decode steps,
short sequences and an empty one; a single prefill three tiles long; and a
decode batch with several units per core. Each reads and updates a pool
slot out of order. The activations and the pool are independent dtypes:
fp32/fp32, fp16 and bf16 activations with an fp32 pool, and fp16 for both.
Checks:

- Every output row matches the host model, to the activation dtype.
- Each used slot ends holding the host model's final state, to the pool
  dtype.
- Slots no sequence names are left untouched.
"""

from std.math import sin, sqrt
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.state_space import gated_delta_recurrence_fwd_npu

comptime KD = 128
comptime VD = 128
comptime NK = 2
comptime NV = 4
comptime KEY_DIM = NK * KD
comptime VALUE_DIM = NV * VD
comptime CONV_DIM = 2 * KEY_DIM + VALUE_DIM


def _wave(i: Int, scale: Float64) -> Float64:
    return sin(Float64(i + 1) * scale)


def _tolerance[dtype: DType]() -> Float64:
    """The error allowed relative to the largest reference magnitude."""
    comptime if dtype == DType.float32:
        return 1e-4
    elif dtype == DType.float16:
        return 3e-3
    else:
        return 2e-2


def _run_case[
    work_dtype: DType, state_dtype: DType, nseq: Int
](
    ctx: DeviceContext,
    name: String,
    seq_lens: Array[Int, nseq],
    slots: Array[Int, nseq],
    max_slots: Int,
) raises -> Bool:
    var batch = nseq
    var total = 0
    for b in range(batch):
        total += seq_lens[b]
    var rows = max(total, 1)
    var qkv_elems = rows * CONV_DIM
    var gate_elems = rows * NV
    var out_elems = rows * VALUE_DIM
    var tile = KD * VD
    var state_elems = max_slots * NV * tile

    var qkv = List(
        length=qkv_elems,
        fill_with=lambda (i: Int) -> Scalar[work_dtype]: Scalar[work_dtype](
            0.8 * _wave(i, 0.0371)
        ),
    )
    var decay = List(
        length=gate_elems,
        fill_with=lambda (i: Int) -> Scalar[work_dtype]: Scalar[work_dtype](
            0.9 + 0.09 * _wave(i, 0.731)
        ),
    )
    var beta = List(
        length=gate_elems,
        fill_with=lambda (i: Int) -> Scalar[work_dtype]: Scalar[work_dtype](
            0.5 + 0.4 * _wave(i, 0.317)
        ),
    )

    def state_init(i: Int) -> Scalar[state_dtype]:
        return Scalar[state_dtype](0.1 * _wave(i, 0.0593))

    var state = List(length=state_elems, fill_with=state_init)
    var state_in = List(length=state_elems, fill_with=state_init)
    var out = List(length=out_elems, fill=Scalar[work_dtype](-99.0))
    var roff = List(length=batch + 1, fill=UInt32(0))
    var slot_ids = List(length=batch, fill=UInt32(0))
    roff[0] = 0
    for b in range(batch):
        roff[b + 1] = roff[b] + UInt32(seq_lens[b])
        slot_ids[b] = UInt32(slots[b])

    var qkv_d = ctx.enqueue_create_buffer[work_dtype](qkv_elems)
    var decay_d = ctx.enqueue_create_buffer[work_dtype](gate_elems)
    var beta_d = ctx.enqueue_create_buffer[work_dtype](gate_elems)
    var state_d = ctx.enqueue_create_buffer[state_dtype](state_elems)
    var out_d = ctx.enqueue_create_buffer[work_dtype](out_elems)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var slot_d = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(qkv_d, qkv)
    ctx.enqueue_copy(decay_d, decay)
    ctx.enqueue_copy(beta_d, beta)
    ctx.enqueue_copy(state_d, state)
    ctx.enqueue_copy(out_d, out)
    ctx.enqueue_copy(roff_d, roff)
    ctx.enqueue_copy(slot_d, slot_ids)

    gated_delta_recurrence_fwd_npu[KEY_HEAD_DIM=KD, VALUE_HEAD_DIM=VD](
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        qkv_d.unsafe_ptr().as_unsafe_any_origin(),
        decay_d.unsafe_ptr().as_unsafe_any_origin(),
        beta_d.unsafe_ptr().as_unsafe_any_origin(),
        state_d.unsafe_ptr().as_unsafe_any_origin(),
        slot_d.unsafe_ptr().as_unsafe_any_origin(),
        roff_d.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        NV,
        NK,
        KEY_DIM,
        CONV_DIM,
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(out, out_d)
    ctx.enqueue_copy(state, state_d)
    ctx.synchronize()

    # The host model, in f64 from the stored inputs.
    var want_out = List[Float64](length=out_elems, fill=0.0)
    var want_state = List[Float64](length=state_elems, fill=0.0)
    for i in range(state_elems):
        want_state[i] = Float64(state_in[i])
    var s = List[Float64](length=tile, fill=0.0)
    var kv = List[Float64](length=VD, fill=0.0)
    for b in range(batch):
        var start = Int(roff[b])
        for h in range(NV):
            var base = (slots[b] * NV + h) * tile
            for i in range(tile):
                s[i] = want_state[base + i]
            var kh = h // (NV // NK)
            for t in range(seq_lens[b]):
                var row = (start + t) * CONV_DIM
                var qq = 0.0
                var kk = 0.0
                for k in range(KD):
                    var q = Float64(qkv[row + kh * KD + k])
                    var kr = Float64(qkv[row + KEY_DIM + kh * KD + k])
                    qq += q * q
                    kk += kr * kr
                var q_factor = 1.0 / sqrt(qq + 1e-6) / sqrt(Float64(KD))
                var k_inv = 1.0 / sqrt(kk + 1e-6)
                var d = Float64(decay[(start + t) * NV + h])
                var be = Float64(beta[(start + t) * NV + h])
                for i in range(tile):
                    s[i] *= d
                for v in range(VD):
                    kv[v] = 0.0
                for k in range(KD):
                    var kr = Float64(qkv[row + KEY_DIM + kh * KD + k])
                    for v in range(VD):
                        kv[v] += s[k * VD + v] * kr
                for v in range(VD):
                    var value = Float64(qkv[row + 2 * KEY_DIM + h * VD + v])
                    kv[v] = be * (value - kv[v] * k_inv) * k_inv
                for k in range(KD):
                    var kr = Float64(qkv[row + KEY_DIM + kh * KD + k])
                    for v in range(VD):
                        s[k * VD + v] += kr * kv[v]
                for v in range(VD):
                    var acc = 0.0
                    for k in range(KD):
                        acc += s[k * VD + v] * Float64(qkv[row + kh * KD + k])
                    want_out[(start + t) * VALUE_DIM + h * VD + v] = (
                        acc * q_factor
                    )
            for i in range(tile):
                want_state[base + i] = s[i]

    var errors = 0
    var out_scale = 1e-3
    for i in range(out_elems):
        out_scale = max(out_scale, abs(want_out[i]))
    var out_tol = _tolerance[work_dtype]() * out_scale
    var worst_out = 0.0
    for b in range(batch):
        var start = Int(roff[b])
        for t in range(seq_lens[b]):
            for c in range(VALUE_DIM):
                var at = (start + t) * VALUE_DIM + c
                var err = abs(Float64(out[at]) - want_out[at])
                worst_out = max(worst_out, err)
                if err > out_tol:
                    if errors < 8:
                        print(
                            "  out mismatch b=",
                            b,
                            "t=",
                            t,
                            "c=",
                            c,
                            "got=",
                            out[at],
                            "want=",
                            want_out[at],
                        )
                    errors += 1

    var used = List[Bool](length=max_slots, fill=False)
    for b in range(batch):
        used[slots[b]] = True
    var state_scale = 1e-3
    for i in range(state_elems):
        state_scale = max(state_scale, abs(want_state[i]))
    var state_tol = _tolerance[state_dtype]() * state_scale
    var worst_state = 0.0
    for slot in range(max_slots):
        for i in range(NV * tile):
            var at = slot * NV * tile + i
            if not used[slot]:
                if state[at] != state_in[at]:
                    if errors < 8:
                        print("  unused slot", slot, "written at", i)
                    errors += 1
                continue
            var err = abs(Float64(state[at]) - want_state[at])
            worst_state = max(worst_state, err)
            if err > state_tol:
                if errors < 8:
                    print(
                        "  state mismatch slot=",
                        slot,
                        "i=",
                        i,
                        "got=",
                        state[at],
                        "want=",
                        want_state[at],
                    )
                errors += 1

    var ok = errors == 0
    print(
        "  ",
        name,
        "PASS" if ok else "FAIL",
        "errors=",
        errors,
        "out_err=",
        worst_out / out_scale,
        "state_err=",
        worst_state / state_scale,
    )

    # The kernels reach the device buffers through pointers that don't keep
    # them alive, and the host list's last use is an async copy; keep them all
    # alive past the sync.
    _ = qkv_d^
    _ = decay_d^
    _ = beta_d^
    _ = state_d^
    _ = out_d^
    _ = roff_d^
    _ = slot_d^
    _ = slot_ids^
    return ok


def _check[
    work_dtype: DType, state_dtype: DType
](ctx: DeviceContext, label: String) raises -> Bool:
    var ok = True
    ok &= _run_case[work_dtype, state_dtype](
        ctx,
        label + " ragged",
        [300, 1, 0, 2, 37, 1],
        [4, 0, 6, 2, 7, 5],
        9,
    )
    ok &= _run_case[work_dtype, state_dtype](
        ctx, label + " long prefill", [600], [1], 2
    )
    var decode_lens = Array[Int, 24](fill=1)
    var decode_slots = Array[Int, 24](fill=0)
    for i in range(24):
        decode_slots[i] = (i * 7) % 25
    ok &= _run_case[work_dtype, state_dtype](
        ctx, label + " decode", decode_lens, decode_slots, 25
    )
    return ok


def main() raises:
    print("== test_gated_delta_recurrence ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok &= _check[DType.float32, DType.float32](ctx, "f32/f32")
        ok &= _check[DType.float16, DType.float32](ctx, "f16/f32")
        ok &= _check[DType.bfloat16, DType.float32](ctx, "bf16/f32")
        ok &= _check[DType.float16, DType.float16](ctx, "f16/f16")
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
