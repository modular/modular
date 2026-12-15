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
# Device-dispatch correctness tests for the topK kernel.
#
# Each test allocates host buffers, fills them, runs the reference scalar K-fold,
# dispatches to the device via DeviceContext, copies back, and compares.
#
# Run (local HW):
#   ./bazelw test --config=local-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_topk.mojo.test
from std.math import abs, min
from std.sys import exit
from std.utils.numerics import min_or_neg_inf

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.topk import _core_row_range, topk
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


# ===--------------------------------------------------------------------------===
# Utilities
# ===--------------------------------------------------------------------------===


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def ref_topk[
    dtype: DType
](
    values_out: MutPointer[Scalar[dtype], _],
    indices_out: MutPointer[Int64, _],
    inp: ImmPointer[Scalar[dtype], _],
    num_rows: Int,
    n: Int,
    k: Int,
):
    """Scalar K-fold reference: reads inp, writes to a scratch copy.
    Tie-breaking: lowest-index occurrence wins (strict > scan from index 0)."""
    for row in range(num_rows):
        var scratch = List(
            length=n,
            fill_with=lambda (i: Int) {inp, row, n} -> Scalar[
                dtype
            ]: inp.unsafe_offset(row * n + i)[],
        )
        for ki in range(k):
            var max_val = scratch[0]
            var max_idx = 0
            for i in range(1, n):
                if scratch[i] > max_val:
                    max_val = scratch[i]
                    max_idx = i
            values_out.unsafe_offset(row * k + ki)[] = max_val
            indices_out.unsafe_offset(row * k + ki)[] = Int64(max_idx)
            scratch[max_idx] = min_or_neg_inf[dtype]()


# ===--------------------------------------------------------------------------===
# Row-partition arithmetic test (no device needed)
# ===--------------------------------------------------------------------------===


def test_row_range() -> Bool:
    print("== test_row_range ==")
    var passed = True

    # 17 rows / 16 NSPs: remainder=1, core 0 gets 2 rows, cores 1-15 get 1.
    var total = 0
    for core_id in range(16):
        var rows, start = _core_row_range(core_id, 17, 16)
        total += rows
        var want_rows = 2 if core_id < 1 else 1
        var want_start = (
            core_id * 2 if core_id < 1 else 1 * 2 + (core_id - 1) * 1
        )
        if rows != want_rows or start != want_start:
            print(
                "  FAIL core=",
                core_id,
                "rows=",
                rows,
                "want",
                want_rows,
                "start=",
                start,
                "want",
                want_start,
            )
            passed = False
    if total != 17:
        print("  FAIL total=", total, "expected 17")
        passed = False

    # 256 rows / 16 NSPs: even split, 16 rows each, no remainder.
    for core_id in range(16):
        var rows, start = _core_row_range(core_id, 256, 16)
        if rows != 16 or start != core_id * 16:
            print(
                "  FAIL even core=",
                core_id,
                "rows=",
                rows,
                "start=",
                start,
            )
            passed = False

    # 5 rows / 1 NSP: single-NSP decode path.
    var rows1, start1 = _core_row_range(0, 5, 1)
    if rows1 != 5 or start1 != 0:
        print("  FAIL single-NSP rows=", rows1, "start=", start1)
        passed = False

    # At the core count the host dispatch actually launches, the ranges must be
    # contiguous from 0 and sum to num_rows: every row is owned by exactly one
    # core that exists. A split sized for more cores than the target has leaves
    # the rows past the last live core unwritten.
    var row_counts = List[Int]()
    row_counts.append(1)
    row_counts.append(7)
    row_counts.append(20)
    row_counts.append(257)
    for ci in range(len(row_counts)):
        var num_rows = row_counts[ci]
        var active = min(DRAGONFLY_NUM_CORES, num_rows)
        var next_start = 0
        for core_id in range(active):
            var rows, start = _core_row_range(core_id, num_rows, active)
            if start != next_start:
                print(
                    "  FAIL coverage rows=",
                    num_rows,
                    "core=",
                    core_id,
                    "start=",
                    start,
                    "want",
                    next_start,
                )
                passed = False
            next_start = start + rows
        if next_start != num_rows:
            print(
                "  FAIL coverage rows=",
                num_rows,
                "covered",
                next_start,
                "over",
                active,
                "cores",
            )
            passed = False

    print("  ->", "PASS" if passed else "FAIL")
    return passed


# ===--------------------------------------------------------------------------===
# Device dispatch check
# ===--------------------------------------------------------------------------===


def check[
    dtype: DType
](
    num_rows: Int,
    n: Int,
    k: Int,
    inp: ImmPointer[Scalar[dtype], _],
    tol: Float32,
) raises -> Bool:
    """Run ref and device topK on inp, compare values and indices."""
    var values_ref = List(length=num_rows * k, fill=Scalar[dtype](0))
    var indices_ref = List(length=num_rows * k, fill=Int64(0))
    # Poison the outputs before dispatch. An output row no live core is assigned
    # keeps whatever the buffer already held, and a freshly zeroed buffer reads
    # back as a plausible index 0 with value 0; -inf / -1 cannot.
    var values_host = List(length=num_rows * k, fill=min_or_neg_inf[dtype]())
    var indices_host = List(length=num_rows * k, fill=Int64(-1))

    ref_topk[dtype](
        values_ref.unsafe_ptr(), indices_ref.unsafe_ptr(), inp, num_rows, n, k
    )

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[dtype](num_rows * n)
        var values_dev = ctx.enqueue_create_buffer[dtype](num_rows * k)
        var indices_dev = ctx.enqueue_create_buffer[.int64](num_rows * k)
        ctx.enqueue_copy(input_dev, inp)
        ctx.enqueue_copy(values_dev, values_host)
        ctx.enqueue_copy(indices_dev, indices_host)
        ctx.synchronize()

        # Through the host dispatch, not `topk_kernel` directly: the core count
        # it launches and the divisor the kernel splits rows by come from the
        # same value, and re-deriving it here would hide a disagreement.
        topk[dtype=dtype](
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            values_dev.unsafe_ptr().as_unsafe_any_origin(),
            indices_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            n,
            k,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(values_host, values_dev)
        ctx.enqueue_copy(indices_host, indices_dev)
        ctx.synchronize()

    var max_val_err = Float32(0)
    var idx_mismatch = 0
    for row in range(num_rows):
        for ki in range(k):
            var off = row * k + ki
            var ve = abs(
                values_host[off].cast[.float32]()
                - values_ref[off].cast[.float32]()
            )
            if ve > max_val_err:
                max_val_err = ve
            if indices_host[off] != indices_ref[off]:
                idx_mismatch += 1

    var passed = max_val_err <= tol and idx_mismatch == 0

    return passed


# ===--------------------------------------------------------------------------===
# Individual test cases
# ===--------------------------------------------------------------------------===


def test_baseline() raises -> Bool:
    print("== test_baseline: [1,128] fp16 k=8 ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xDEADBEEF))
    var inp = List(length=1 * 128, fill=Scalar[dtype](0))
    for i in range(128):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](1, 128, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_prefill() raises -> Bool:
    print("== test_prefill: [256,128] fp16 k=8 ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xC0FFEE01))
    var inp = List(length=256 * 128, fill=Scalar[dtype](0))
    for i in range(256 * 128):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](256, 128, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_short_row() raises -> Bool:
    print("== test_short_row: [1,32] fp16 k=1 (N < HVX width) ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xABCD1234))
    var inp = List(length=1 * 32, fill=Scalar[dtype](0))
    for i in range(32):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](1, 32, 1, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_exact_width() raises -> Bool:
    print("== test_exact_width: [8,64] fp16 k=8 (N = HVX width) ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0x12345678))
    var inp = List(length=8 * 64, fill=Scalar[dtype](0))
    for i in range(8 * 64):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](8, 64, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_tail() raises -> Bool:
    print("== test_tail: [4,65] fp16 k=4 (N = HVX width + 1) ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xFEEDFACE))
    var inp = List(length=4 * 65, fill=Scalar[dtype](0))
    for i in range(4 * 65):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](4, 65, 4, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_large_n() raises -> Bool:
    print("== test_large_n: [4,512] fp16 k=8 ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xBEEFCAFE))
    var inp = List(length=4 * 512, fill=Scalar[dtype](0))
    for i in range(4 * 512):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](4, 512, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_argmax() raises -> Bool:
    print("== test_argmax: [4,128] fp16 k=1 ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0xCAFEBABE))
    var inp = List(length=4 * 128, fill=Scalar[dtype](0))
    for i in range(4 * 128):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](4, 128, 1, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_duplicates() raises -> Bool:
    # All elements equal: K-fold must return indices 0,1,...,k-1 (lowest first).
    print("== test_duplicates: [4,128] fp16 k=8 all-equal input ==")
    comptime dtype = DType.float16
    var fill_val = Scalar[dtype](Float32(0.5))
    var inp = List(length=4 * 128, fill=fill_val)
    var ok = check[dtype](4, 128, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_bf16() raises -> Bool:
    print("== test_bf16: [4,128] bf16 k=8 ==")
    comptime dtype = DType.bfloat16
    var rng = Rng(s=UInt32(0xDEADC0DE))
    var inp = List(length=4 * 128, fill=Scalar[dtype](0))
    for i in range(4 * 128):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](4, 128, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_many_rows() raises -> Bool:
    # 1000 rows: more rows than the target has cores, so the dispatch clamps to
    # `DRAGONFLY_NUM_CORES` and each core takes a many-row slice.
    print("== test_many_rows: [1000,128] fp16 k=8 (NSP clamp) ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0x0BADF00D))
    var inp = List(length=1000 * 128, fill=Scalar[dtype](0))
    for i in range(1000 * 128):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](1000, 128, 8, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_router_shape() raises -> Bool:
    # gemma4 MoE router shape: n = num_experts = 8, k = top_k_experts = 2.
    # k > n // 8 (2 > 1), the exact shape the relaxed host-op assert now
    # permits. N < HVX width exercises the all-tail path. A few rows checks
    # decode (1 token) plus small multi-row prefill.
    print("== test_router_shape: [4,8] fp16 k=2 (gemma4 MoE router) ==")
    comptime dtype = DType.float16
    var rng = Rng(s=UInt32(0x600D5EED))
    var inp = List(length=4 * 8, fill=Scalar[dtype](0))
    for i in range(4 * 8):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](4, 8, 2, inp.unsafe_ptr(), Float32(0.0))
    # Decode (single row) at the same n/k.
    ok = ok and check[dtype](1, 8, 2, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_qsa_production_geometry_single_row() raises -> Bool:
    # Standalone repro of the `QSAIndexer.select()` production-geometry bug: n =
    # 527, k = 512, 5 real columns and the rest `-inf`; isolates it to
    # `mo.top_k` alone.
    print("== test_qsa_production_geometry_single_row: [1,527] fp16 k=512 ==")
    comptime dtype = DType.float16
    comptime n = 15 + 512
    comptime k = 512
    comptime n_real = 5
    var rng = Rng(s=UInt32(0x51A5BEE5))
    var inp = List(length=n, fill=Scalar[dtype](0))
    for i in range(n):
        if i < n_real:
            inp[i] = Scalar[dtype](
                rng.next_unit() * Float32(2.0) - Float32(1.0)
            )
        else:
            inp[i] = min_or_neg_inf[dtype]()
    var ok = check[dtype](1, n, k, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_qsa_production_geometry_single_row_fp32() raises -> Bool:
    # Same shape, but fp32, the dtype `score_blocks` actually feeds `top_k`
    # (every other case here is fp16 or bf16).
    print(
        "== test_qsa_production_geometry_single_row_fp32: [1,527] fp32 k=512 =="
    )
    comptime dtype = DType.float32
    comptime n = 15 + 512
    comptime k = 512
    comptime n_real = 5
    var rng = Rng(s=UInt32(0x51A5BEE5))
    var inp = List(length=n, fill=Scalar[dtype](0))
    for i in range(n):
        if i < n_real:
            inp[i] = Scalar[dtype](
                rng.next_unit() * Float32(2.0) - Float32(1.0)
            )
        else:
            inp[i] = min_or_neg_inf[dtype]()
    var ok = check[dtype](1, n, k, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_qsa_production_geometry_multi_row() raises -> Bool:
    # Same shape, but 60 rows under QSA's causal block mask (visible count
    # `min((t+1)//4, 15)`), straddling the NSP/thread partition like production
    # prefill.
    print("== test_qsa_production_geometry_multi_row: [60,527] fp16 k=512 ==")
    comptime dtype = DType.float16
    comptime n = 15 + 512
    comptime k = 512
    comptime max_blocks = 15
    comptime ratio = 4
    comptime num_rows = 60
    var rng = Rng(s=UInt32(0x51A5BEE6))
    var inp = List(length=num_rows * n, fill=Scalar[dtype](0))
    for row in range(num_rows):
        var visible = min((row + 1) // ratio, max_blocks)
        for i in range(n):
            if i < visible:
                inp[row * n + i] = Scalar[dtype](
                    rng.next_unit() * Float32(2.0) - Float32(1.0)
                )
            else:
                inp[row * n + i] = min_or_neg_inf[dtype]()
    var ok = check[dtype](num_rows, n, k, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_qsa_production_geometry_single_row_real_max_blocks() raises -> Bool:
    # Same failing query, at the real row width (`n = 550 + 512 = 1062`); only
    # `n` changes.
    print(
        "== test_qsa_production_geometry_single_row_real_max_blocks:"
        " [1,1062] fp32 k=512 =="
    )
    comptime dtype = DType.float32
    comptime n = 550 + 512
    comptime k = 512
    comptime n_real = 5
    var rng = Rng(s=UInt32(0x51A5BEE7))
    var inp = List(length=n, fill=Scalar[dtype](0))
    for i in range(n):
        if i < n_real:
            inp[i] = Scalar[dtype](
                rng.next_unit() * Float32(2.0) - Float32(1.0)
            )
        else:
            inp[i] = min_or_neg_inf[dtype]()
    var ok = check[dtype](1, n, k, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_qsa_production_geometry_multi_row_fp32() raises -> Bool:
    # fp32 counterpart of `test_qsa_production_geometry_multi_row` -- see
    # `test_qsa_production_geometry_single_row_fp32` for why fp32 is the
    # dtype that matters here.
    print(
        "== test_qsa_production_geometry_multi_row_fp32: [60,527] fp32 k=512 =="
    )
    comptime dtype = DType.float32
    comptime n = 15 + 512
    comptime k = 512
    comptime max_blocks = 15
    comptime ratio = 4
    comptime num_rows = 60
    var rng = Rng(s=UInt32(0x51A5BEE6))
    var inp = List(length=num_rows * n, fill=Scalar[dtype](0))
    for row in range(num_rows):
        var visible = min((row + 1) // ratio, max_blocks)
        for i in range(n):
            if i < visible:
                inp[row * n + i] = Scalar[dtype](
                    rng.next_unit() * Float32(2.0) - Float32(1.0)
                )
            else:
                inp[row * n + i] = min_or_neg_inf[dtype]()
    var ok = check[dtype](num_rows, n, k, inp.unsafe_ptr(), Float32(0.0))
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def _random_case[
    dtype: DType
](num_rows: Int, n: Int, k: Int, seed: UInt32) raises -> Bool:
    """Check topK over a `[num_rows, n]` input of values in [-1, 1)."""
    var rng = Rng(s=seed)
    var inp = List(length=num_rows * n, fill=Scalar[dtype](0))
    for i in range(num_rows * n):
        inp[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))
    var ok = check[dtype](num_rows, n, k, inp.unsafe_ptr(), Float32(0.0))
    if not ok:
        print("  FAIL rows=", num_rows, "n=", n, "k=", k)
    return ok


def test_row_counts() raises -> Bool:
    # Rows are split across cores and then, within a core, across compute
    # threads by `row % NUM_COMPUTE_THREADS`. A row count that divides evenly
    # into both cannot catch a mis-sized split: rows owned by a partition that
    # never runs come back unwritten, and the cases above all divide evenly.
    # These straddle both boundaries, in both directions.
    print("== test_row_counts: rows straddling the core/thread splits ==")
    comptime dtype = DType.float16
    var r5 = _random_case[dtype](5, 8, 2, UInt32(0x51EED001))
    var r8 = _random_case[dtype](8, 8, 2, UInt32(0x51EED002))
    var r12 = _random_case[dtype](12, 128, 8, UInt32(0x51EED003))
    var r17 = _random_case[dtype](17, 128, 8, UInt32(0x51EED004))
    var r64 = _random_case[dtype](64, 128, 8, UInt32(0x51EED005))
    var ok = r5 and r8 and r12 and r17 and r64
    print("  ->", "PASS" if ok else "FAIL")
    return ok


# ===--------------------------------------------------------------------------===
# Main
# ===--------------------------------------------------------------------------===


def main() raises:
    var t_range = test_row_range()
    var t_base = test_baseline()
    var t_prefill = test_prefill()
    var t_short = test_short_row()
    var t_width = test_exact_width()
    var t_tail = test_tail()
    var t_large = test_large_n()
    var t_argmax = test_argmax()
    var t_dups = test_duplicates()
    var t_bf16 = test_bf16()
    var t_many = test_many_rows()
    var t_router = test_router_shape()
    var t_counts = test_row_counts()
    var t_qsa_single = test_qsa_production_geometry_single_row()
    var t_qsa_multi = test_qsa_production_geometry_multi_row()
    var t_qsa_single_f32 = test_qsa_production_geometry_single_row_fp32()
    var t_qsa_multi_f32 = test_qsa_production_geometry_multi_row_fp32()
    var t_qsa_real_mb = (
        test_qsa_production_geometry_single_row_real_max_blocks()
    )

    var all_ok = (
        t_range
        and t_base
        and t_prefill
        and t_short
        and t_width
        and t_tail
        and t_large
        and t_argmax
        and t_dups
        and t_bf16
        and t_many
        and t_router
        and t_counts
        and t_qsa_single
        and t_qsa_multi
        and t_qsa_single_f32
        and t_qsa_multi_f32
        and t_qsa_real_mb
    )

    print("")
    print("==== summary ====")
    print("  row_range      :", "PASS" if t_range else "FAIL")
    print("  baseline       :", "PASS" if t_base else "FAIL")
    print("  prefill        :", "PASS" if t_prefill else "FAIL")
    print("  short_row      :", "PASS" if t_short else "FAIL")
    print("  exact_width    :", "PASS" if t_width else "FAIL")
    print("  tail           :", "PASS" if t_tail else "FAIL")
    print("  large_n        :", "PASS" if t_large else "FAIL")
    print("  argmax         :", "PASS" if t_argmax else "FAIL")
    print("  duplicates     :", "PASS" if t_dups else "FAIL")
    print("  bf16           :", "PASS" if t_bf16 else "FAIL")
    print("  many_rows      :", "PASS" if t_many else "FAIL")
    print("  router_shape   :", "PASS" if t_router else "FAIL")
    print("  row_counts     :", "PASS" if t_counts else "FAIL")
    print("  qsa_prod_single:", "PASS" if t_qsa_single else "FAIL")
    print("  qsa_prod_multi :", "PASS" if t_qsa_multi else "FAIL")
    print("  qsa_prod_sg_f32:", "PASS" if t_qsa_single_f32 else "FAIL")
    print("  qsa_prod_mu_f32:", "PASS" if t_qsa_multi_f32 else "FAIL")
    print("  qsa_real_mb    :", "PASS" if t_qsa_real_mb else "FAIL")

    if not all_ok:
        exit(1)
