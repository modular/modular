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
# The Qwen3.8 QSA decode attention stages at 1 to 48 rows: deferred partials
# bit for bit against pointer mode over one-page-per-granule selections, and
# the merge-gate stage against a host merge (f64 grading: the int8 test).

# Run:
#   ./bazelw test --config=remote-ai100 --local_test_jobs=1 --test_output=all \
#     //plugins/dragonfly/max/kernels/test/qaic:test_qwen4_exp_qsa_attn_decode.mojo.test

from std.math import abs, ceildiv, exp, max, min
from std.testing import assert_true
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.qwen4_exp.qsa_attn_decode import (
    qsa_attn_decode_merge_gate_stage,
    qsa_attn_decode_partial_stage,
    qsa_attn_partial_row_floats,
)
from builtin_kernels.qaic.state_space.deferred_state import (
    DEFERRED_COUNT_UNIT,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS

comptime F16P = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32P = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32P = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U32P = Pointer[UInt32, MutUnsafeAnyOrigin]

comptime HD = 256
comptime NQ = 3
comptime PAGE = 128
comptime LAYERS = 2
comptime LAYER = 1
comptime WIDTH = 2051
comptime CONTEXT = 4099
comptime PAGES = ceildiv(CONTEXT, PAGE)
comptime SPREAD = 64
"""Blocks between a row's consecutive pages: 64 blocks of 256 KiB put each
page in a 16 MiB granule of its own."""
comptime BLOCK_ELEMS = 2 * LAYERS * PAGE * HD


def _hash(x: UInt64) -> UInt64:
    var z = x + 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _sample(index: Int, salt: UInt64) -> Float32:
    return Float32(Int(_hash(UInt64(index) + salt) & 1023)) / 1024 - 0.5


def attn_ptr(
    q: F16P,
    kv: F16P,
    partials: F32P,
    sel: I32P,
    cnt: I32P,
    lut: U32P,
    cl: U32P,
    rows: Int,
):
    qsa_attn_decode_partial_stage[DRAGONFLY_NUM_CORES, NQ, HD, WIDTH](
        q,
        kv,
        partials,
        sel,
        cnt,
        lut,
        cl,
        rows,
        PAGES,
        LAYERS,
        LAYER,
        Float32(0.0625),
        PAGE,
    )


def attn_deferred(
    q: F16P,
    kv: DeferredBuffer[DType.float16],
    partials: F32P,
    sel: I32P,
    cnt: I32P,
    lut: U32P,
    cl: U32P,
    rows: Int,
    kv_units: Int,
):
    # The layer passes the pool's handle in its pointer slot.
    var handle = (UInt64(kv._handle_hi) << 32) | UInt64(kv._handle_lo)
    qsa_attn_decode_partial_stage[
        DRAGONFLY_NUM_CORES, NQ, HD, WIDTH, deferred_kv=True
    ](
        q,
        F16P(unsafe_from_address=Int(handle)),
        partials,
        sel,
        cnt,
        lut,
        cl,
        rows,
        PAGES,
        LAYERS,
        LAYER,
        Float32(0.0625),
        PAGE,
        kv_units,
    )


def merge_gate(partials: F32P, qg: F16P, gated: F16P, rows: Int):
    qsa_attn_decode_merge_gate_stage[DRAGONFLY_NUM_CORES, NQ, HD](
        partials, qg, gated, rows
    )


def _deferred_case(ctx: DeviceContext, rows: Int) raises -> Bool:
    """Deferred partials equal pointer-mode partials bit for bit."""
    comptime assert SPREAD * BLOCK_ELEMS * 2 >= 16 * 1024 * 1024
    var blocks = PAGES * SPREAD
    var pool_n = blocks * BLOCK_ELEMS
    var q_n = rows * NQ * HD
    var pf = qsa_attn_partial_row_floats(NQ, HD)
    var q = List(length=q_n, fill=Float16(0))
    var kv = List(length=pool_n, fill=Float16(0))
    var sel = List(length=rows * WIDTH, fill=Int32(0))
    var cnt = List(length=rows, fill=Int32(0))
    var cl = List(length=rows, fill=UInt32(0))
    var lut = List(length=rows * PAGES, fill=UInt32(0))
    for i in range(q_n):
        q[i] = (_sample(i, 3) * 2).cast[.float16]()
    var counts = [2051, 1000, 37, 2051, 513, 1800, 4, 2050]
    for b in range(rows):
        cnt[b] = Int32(counts[b % 8])
        cl[b] = UInt32(CONTEXT - 1)
        for j in range(WIDTH):
            # A permutation of the row's 4-key pools, so a core's slice
            # spans many pages.
            var tok = Int32(4096 + j - 2048)
            if j < 2048:
                var pool = ((j // 4) * 37 + b * 11) % 1024
                tok = Int32(pool * 4 + j % 4)
            sel[b * WIDTH + j] = tok
        for p in range(PAGES):
            var blk = p * SPREAD + b % SPREAD
            lut[b * PAGES + p] = UInt32(blk)
            # The live layer's K and V rows of the block.
            for plane in range(2):
                var at = (
                    blk * BLOCK_ELEMS + (plane * LAYERS + LAYER) * PAGE * HD
                )
                for e in range(PAGE * HD):
                    kv[at + e] = _sample(at + e, 7).cast[.float16]()
    var q_d = ctx.enqueue_create_buffer[.float16](q_n)
    var kv_d = ctx.enqueue_create_buffer[.float16](pool_n)
    var sel_d = ctx.enqueue_create_buffer[.int32](rows * WIDTH)
    var cnt_d = ctx.enqueue_create_buffer[.int32](rows)
    var cl_d = ctx.enqueue_create_buffer[.uint32](rows)
    var lut_d = ctx.enqueue_create_buffer[.uint32](rows * PAGES)
    var pa_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    var pb_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    ctx.enqueue_copy(q_d, q.unsafe_ptr())
    ctx.enqueue_copy(kv_d, kv.unsafe_ptr())
    ctx.enqueue_copy(sel_d, sel.unsafe_ptr())
    ctx.enqueue_copy(cnt_d, cnt.unsafe_ptr())
    ctx.enqueue_copy(cl_d, cl.unsafe_ptr())
    ctx.enqueue_copy(lut_d, lut.unsafe_ptr())
    pa_d.enqueue_fill(Float32(0))
    pb_d.enqueue_fill(Float32(0))
    ctx.synchronize()
    ctx.enqueue_function[attn_ptr](
        q_d.unsafe_ptr(),
        kv_d.unsafe_ptr(),
        pa_d.unsafe_ptr(),
        sel_d.unsafe_ptr(),
        cnt_d.unsafe_ptr(),
        lut_d.unsafe_ptr(),
        cl_d.unsafe_ptr(),
        rows,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.enqueue_function[attn_deferred](
        q_d.unsafe_ptr(),
        DeferredBuffer[DType.float16](
            unsafe_device_ptr=kv_d.unsafe_ptr().as_unsafe_any_origin(),
            count=pool_n,
        ),
        pb_d.unsafe_ptr(),
        sel_d.unsafe_ptr(),
        cnt_d.unsafe_ptr(),
        lut_d.unsafe_ptr(),
        cl_d.unsafe_ptr(),
        rows,
        pool_n // DEFERRED_COUNT_UNIT,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.synchronize()
    var pa = List(length=rows * pf, fill=Float32(0))
    var pb = List(length=rows * pf, fill=Float32(0))
    ctx.enqueue_copy(pa.unsafe_ptr(), pa_d)
    ctx.enqueue_copy(pb.unsafe_ptr(), pb_d)
    ctx.synchronize()
    var mismatches = 0
    var nonzero = 0
    for i in range(rows * pf):
        if pa[i].to_bits() != pb[i].to_bits():
            mismatches += 1
        if pa[i] != 0:
            nonzero += 1
    var ok = mismatches == 0 and nonzero > 0
    print(
        "deferred partials rows=",
        rows,
        " bit_mismatches=",
        mismatches,
        " nonzero=",
        nonzero,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = q_d^
    _ = kv_d^
    _ = sel_d^
    _ = cnt_d^
    _ = cl_d^
    _ = lut_d^
    _ = pa_d^
    _ = pb_d^
    # Async copies read these host lists: keep them alive past the sync.
    _ = q^
    _ = kv^
    _ = sel^
    _ = cnt^
    _ = cl^
    _ = lut^
    return ok


def _merge_case(ctx: DeviceContext, rows: Int) raises -> Bool:
    """The merged, gated rows against a host merge of the same partials."""
    comptime Q = NQ * HD
    var pf = qsa_attn_partial_row_floats(NQ, HD)
    var mo = 16 * Q
    var parts = List(length=rows * pf, fill=Float32(0))
    var qg = List(length=rows * 2 * Q, fill=Float16(0))
    for t in range(rows):
        for c in range(DRAGONFLY_NUM_CORES):
            for g in range(NQ):
                var mi = t * pf + mo + g * 16 + c
                # Every fifth (row, core, head) has no keys.
                if (t + c + g) % 5 == 4:
                    parts[mi] = Float32(-1.0e30)
                    continue
                parts[mi] = _sample(mi, 21) * 6
                parts[mi + 64] = _sample(mi, 23) + 1.0
                for d in range(HD):
                    var oi = t * pf + (c * NQ + g) * HD + d
                    parts[oi] = _sample(oi, 25) * 2
    for i in range(rows * 2 * Q):
        qg[i] = (_sample(i, 27) * 8).cast[.float16]()
    var p_d = ctx.enqueue_create_buffer[.float32](rows * pf)
    var qg_d = ctx.enqueue_create_buffer[.float16](rows * 2 * Q)
    var o_d = ctx.enqueue_create_buffer[.float16](rows * Q)
    ctx.enqueue_copy(p_d, parts.unsafe_ptr())
    ctx.enqueue_copy(qg_d, qg.unsafe_ptr())
    o_d.enqueue_fill(Float16(0))
    ctx.synchronize()
    ctx.enqueue_function[merge_gate](
        p_d.unsafe_ptr(),
        qg_d.unsafe_ptr(),
        o_d.unsafe_ptr(),
        rows,
        grid_dim=DRAGONFLY_NUM_CORES,
        block_dim=NPU_ALL_THREADS,
    )
    ctx.synchronize()
    var got = List(length=rows * Q, fill=Float16(0))
    ctx.enqueue_copy(got.unsafe_ptr(), o_d)
    ctx.synchronize()
    # The kernel's exp and reciprocal approximations (~1e-4) and fp16
    # roundings of the attention, the sigmoid and the product: 4e-3.
    var bad = 0
    var worst = Float64(0)
    for t in range(rows):
        for g in range(NQ):
            var mb = Float64(-1.0e300)
            for c in range(DRAGONFLY_NUM_CORES):
                mb = max(mb, Float64(parts[t * pf + mo + g * 16 + c]))
            var w = List[Float64](length=DRAGONFLY_NUM_CORES, fill=0)
            var l = Float64(0)
            for c in range(DRAGONFLY_NUM_CORES):
                var mi = t * pf + mo + g * 16 + c
                w[c] = exp(Float64(parts[mi]) - mb)
                l += Float64(parts[mi + 64]) * w[c]
            for d in range(HD):
                var acc = Float64(0)
                for c in range(DRAGONFLY_NUM_CORES):
                    acc += Float64(parts[t * pf + (c * NQ + g) * HD + d]) * w[c]
                var attn = acc / l if l > 0 else Float64(0)
                var gate = Float64(qg[t * 2 * Q + (2 * g + 1) * HD + d])
                gate = max(Float64(-30), min(Float64(30), gate))
                var ref_val = attn / (exp(-gate) + 1)
                var err = abs(Float64(got[t * Q + g * HD + d]) - ref_val)
                worst = max(worst, err)
                if not (err <= 4.0e-3 * abs(ref_val) + 2.0e-3):
                    bad += 1
    var ok = bad == 0
    print(
        "merge gate rows=",
        rows,
        " worst_abs=",
        worst,
        " bad=",
        bad,
        " -> ",
        "PASS" if ok else "FAIL",
    )
    _ = p_d^
    _ = qg_d^
    _ = o_d^
    _ = parts^
    _ = qg^
    return ok


def main() raises:
    var ok = True
    with DeviceContext.qaic() as ctx:
        for rows in [1, 6, 12, 24, 48]:
            ok = _deferred_case(ctx, rows) and ok
        for rows in [1, 6, 12, 24, 48]:
            ok = _merge_case(ctx, rows) and ok
    assert_true(ok)
