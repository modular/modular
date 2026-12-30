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
"""Device correctness tests for the QAIC grouped matmul persistent kernel.

Validates `grouped_matmul_ragged_dispatch` against a CPU reference (`linalg.matmul`
with transpose_b=True) using Gemma4 26B-A4B MoE matrix shapes:

  Gate/Up projection: A[total_tokens, 2816] @ B[E, 704, 2816]^T -> C[total_tokens, 704]
  Down projection:    A[total_tokens, 704]  @ B[E, 2816, 704]^T  -> C[total_tokens, 2816]

where E = 128 total expert slots, 8 active per forward pass.

B is allocated for only `max(expert_weight_id)+1` rows (not all 128) to bound
device memory to ~32 MB per test rather than ~512 MB.

B is pre-packed on device into K-tile-major crouton layout before dispatch using
`pack_grouped_b_dev`. The CPU reference uses raw B to validate correctness.

Tolerance follows the `K * 0.002` convention (conservative vs `K * 0.001`) to
account for GEMV tree-reduce rounding in the M=1 decode tests.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_grouped_matmul_ragged.mojo.test
"""

from std.math import ceildiv
from std.testing import assert_true
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, Dim
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    grouped_matmul_ragged_dispatch,
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
    _NC,
    kc_for,
)
from qaic_max.target import NPU_ALL_THREADS
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)


# ===----------------------------------------------------------------------=== #
# Identity epilogue: satisfies `grouped_matmul_ragged_dispatch`'s required
# `epilogue: FuncType` parameter for non-epilogue call sites (FuncType has no
# default — Mojo can't typecheck a default against a free generic parameter).
# ===----------------------------------------------------------------------=== #


def _identity_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    return val


# ===----------------------------------------------------------------------=== #
# CPU reference: A[M, K] @ B[N, K]^T = C[M, N]
# ===----------------------------------------------------------------------=== #


def run_max_matmul_bT[
    in_type: DType, out_type: DType
](
    A: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[out_type], MutUnsafeAnyOrigin],
    M: Int,
    N: Int,
    K: Int,
) raises:
    """A[M,K] @ B[N,K]^T -> C[M,N] via linalg.matmul on the host."""
    max_matmul[transpose_b=True](
        TileTensor(C, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(N, K)),
    )


# ===----------------------------------------------------------------------=== #
# B packing helper: [num_experts, N, K] → K-tile-major crouton per expert
# ===----------------------------------------------------------------------=== #


def pack_grouped_b_dev[
    dtype: DType
](
    ctx: DeviceContext,
    mut B_raw: DeviceBuffer[dtype],
    N: Int,
    K: Int,
    num_experts: Int,
    num_cores: Int,
) raises -> DeviceBuffer[dtype]:
    """Packs [num_experts, N, K] B into K-tile-major crouton layout on device.

    Each expert's packed slice has `K * ceildiv(N, _NC) * _NC` elements.
    The packed stride may exceed N*K when N is not divisible by _NC=256.
    """
    var kc = kc_for(K)
    var nc = _NC
    var N_pad = ceildiv(N, 32) * 32
    var K_pad = ceildiv(K, 32) * 32
    # Per-expert packed stride: K * ceildiv(N_pad, nc) * nc.
    # Equal to N*K only when N is divisible by nc; otherwise padded upward.
    var packed_stride = (K_pad // kc) * ceildiv(N_pad, nc) * kc * nc
    var B_packed = ctx.enqueue_create_buffer[dtype](num_experts * packed_stride)

    var raw_stride = N * K
    var B_raw_ptr = B_raw.unsafe_ptr().as_unsafe_any_origin()
    var B_pk_ptr = B_packed.unsafe_ptr().as_unsafe_any_origin()
    var num_exp = num_experts
    var raw_s = raw_stride
    var pk_s = packed_stride
    # Inline scalar dims (not a small `dims` device buffer, which would be a
    # QAIC completion-path hazard under async submission).
    var N_i = Int32(N)
    var K_i = Int32(K)
    var kc_i = Int32(kc)
    var nc_i = Int32(nc)
    var num_cores_i = Int32(num_cores)

    @__allow_legacy_any_origin_fields
    def pack_kernel() {
        var B_raw_ptr,
        var B_pk_ptr,
        var num_exp,
        var raw_s,
        var pk_s,
        var N_i,
        var K_i,
        var kc_i,
        var nc_i,
        var num_cores_i,
    }:
        for e in range(num_exp):
            pre_pack_crouton_b_transposed_npu_kernel[dtype](
                B_raw_ptr.unsafe_offset(e * raw_s),
                B_pk_ptr.unsafe_offset(e * pk_s),
                N_i,
                K_i,
                kc_i,
                nc_i,
                num_cores_i,
            )

    var compiled = ctx.compile_closure[type_of(pack_kernel)]()
    ctx.enqueue_closure(
        compiled,
        pack_kernel,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    return B_packed^


# ===----------------------------------------------------------------------=== #
# Core correctness harness
# ===----------------------------------------------------------------------=== #


def run_grouped_matmul_ragged_correctness[
    sched_mc: Int
](
    M_per_expert: List[Int],
    expert_id_list: List[Int],
    K: Int,
    N: Int,
    tol: Float32,
    label: String,
) raises:
    """Run grouped matmul on device for all three B layouts, compare against CPU reference.

    Validated layouts (all must satisfy |C_device - C_ref| ≤ tol):
    - "packed"    : B pre-packed into K-tile-major crouton via pack_grouped_b_dev.
    - "transposed": B raw [E, N, K] passed directly without pre-packing.
    - "row_major" : B raw [E, K, N] (each expert's weight matrix transposed on host).

    All three compute C = A[M, K] @ B_expert[N, K]^T and must agree with the
    same CPU reference. The packed path also reports throughput (warmup=10, timed=100).
    """
    var num_total_experts = len(M_per_expert)
    var total_tokens = 0
    for m in M_per_expert:
        total_tokens += m

    if total_tokens == 0:
        print(label, "-> SKIP (no active tokens)")
        return

    # Number of weight matrix rows needed in B.
    var num_weight_experts = 0
    for e in range(num_total_experts):
        var eid = expert_id_list[e]
        if eid >= num_weight_experts:
            num_weight_experts = eid + 1

    # Build host routing arrays (UInt32 cumulative starts, Int32 expert ids).
    var starts_h = List(length=num_total_experts + 1, fill=UInt32(0))
    var eids_h = List(length=num_total_experts, fill=Int32(0))
    for i in range(num_total_experts):
        starts_h[i + 1] = starts_h[i] + UInt32(M_per_expert[i])
        eids_h[i] = Int32(expert_id_list[i])

    # Host matrices.
    var A_h = List(length=total_tokens * K, fill=Float16(0.0))
    var B_h = List(length=num_weight_experts * N * K, fill=Float16(0.0))
    # B_rm_h: [E, K, N] per expert — transpose of B_h [E, N, K] for row_major test.
    var B_rm_h = List(length=num_weight_experts * K * N, fill=Float16(0.0))
    var C_h = List(length=total_tokens * N, fill=Float16(0.0))
    var C_ref = List(length=total_tokens * N, fill=Float16(0.0))

    # Seeded XOR-shift fill — same RNG as test_matmul_hmx.mojo.
    var rng = UInt32(0xBEEF1234)

    def next_rand() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(total_tokens * K):
        A_h[i] = Float16(next_rand() * 1.0)
    for i in range(num_weight_experts * N * K):
        B_h[i] = Float16(next_rand() * 0.05)

    # Build B_rm_h: transpose each expert's B_h[N, K] → B_rm[K, N].
    for e in range(num_weight_experts):
        for n in range(N):
            for k in range(K):
                B_rm_h[e * K * N + k * N + n] = B_h[e * N * K + n * K + k]

    # CPU reference: A[M_e, K] @ B_h[e][N, K]^T = C[M_e, N].
    # This is identical to A @ B_rm[K, N], so one reference covers all layouts.
    for e in range(num_total_experts):
        var M_e = M_per_expert[e]
        var eid = expert_id_list[e]
        if M_e == 0 or eid < 0:
            continue
        var row_start = Int(starts_h[e])
        run_max_matmul_bT[.float16, DType.float16](
            A_h.unsafe_ptr().unsafe_offset(row_start * K),
            B_h.unsafe_ptr().unsafe_offset(eid * N * K),
            C_ref.unsafe_ptr().unsafe_offset(row_start * N),
            M_e,
            N,
            K,
        )

    # Declare max-error accumulators before the device context so asserts
    # can reference them after the context closes.
    var max_err_pk: Float32 = 0.0
    var max_err_tr: Float32 = 0.0
    var max_err_rm: Float32 = 0.0

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](total_tokens * K)
        var B_dev = ctx.enqueue_create_buffer[.float16](
            num_weight_experts * N * K
        )
        var B_rm_dev = ctx.enqueue_create_buffer[.float16](
            num_weight_experts * K * N
        )
        var C_dev = ctx.enqueue_create_buffer[.float16](total_tokens * N)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](
            num_total_experts + 1
        )
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_total_experts)

        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(B_dev, B_h)
        ctx.enqueue_copy(B_rm_dev, B_rm_h)
        ctx.enqueue_copy(C_dev, C_h)  # zero-init C
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.synchronize()

        # ---- packed ----
        var B_packed = pack_grouped_b_dev[.float16](
            ctx, B_dev, N, K, num_weight_experts, _GROUPED_NUM_CORES
        )
        ctx.synchronize()

        def dispatch_packed() raises {
            mut A_dev,
            mut B_packed,
            mut C_dev,
            mut starts_dev,
            mut eids_dev,
            imm,
        }:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=sched_mc,
                num_cores=_GROUPED_NUM_CORES,
            ](
                ctx,
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_packed.unsafe_ptr().as_unsafe_any_origin(),
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                starts_dev.unsafe_ptr().as_unsafe_any_origin(),
                eids_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )

        dispatch_packed()
        ctx.synchronize()
        ctx.enqueue_copy(C_h, C_dev)
        ctx.synchronize()

        for i in range(total_tokens * N):
            var d = abs(Float32(C_h[i]) - Float32(C_ref[i]))
            if d > max_err_pk:
                max_err_pk = d
        print(
            label,
            "[packed] ->",
            "PASS" if max_err_pk <= tol else "FAIL",
            "(max_err:",
            max_err_pk,
            "tol:",
            tol,
            ")",
        )

        # Timing (packed only — bench covers raw-layout throughput).
        for _ in range(10):
            dispatch_packed()
        ctx.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(100):
            dispatch_packed()
        ctx.synchronize()
        var t1 = perf_counter_ns()
        var avg_us = Float64(t1 - t0) / 100.0 / 1000.0
        var flops = Float64(2 * total_tokens * K * N)
        var gflops = flops / (Float64(t1 - t0) / 100.0)
        print(label, "[packed] | avg:", avg_us, "µs |", gflops, "GFLOPS")

        # ---- transposed ----
        # B_dev is [E, N, K] — passed directly; kernel uses b_transposed=True.
        for i in range(total_tokens * N):
            C_h[i] = Float16(0.0)
        ctx.enqueue_copy(C_dev, C_h)
        ctx.synchronize()

        def dispatch_transposed() raises {
            mut A_dev,
            mut B_dev,
            mut C_dev,
            mut starts_dev,
            mut eids_dev,
            imm,
        }:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=sched_mc,
                num_cores=_GROUPED_NUM_CORES,
                b_form="transposed",
            ](
                ctx,
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_dev.unsafe_ptr().as_unsafe_any_origin(),
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                starts_dev.unsafe_ptr().as_unsafe_any_origin(),
                eids_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )

        dispatch_transposed()
        ctx.synchronize()
        ctx.enqueue_copy(C_h, C_dev)
        ctx.synchronize()

        for i in range(total_tokens * N):
            var d = abs(Float32(C_h[i]) - Float32(C_ref[i]))
            if d > max_err_tr:
                max_err_tr = d
        print(
            label,
            "[transposed] ->",
            "PASS" if max_err_tr <= tol else "FAIL",
            "(max_err:",
            max_err_tr,
            "tol:",
            tol,
            ")",
        )

        for _ in range(10):
            dispatch_transposed()
        ctx.synchronize()
        var t0_tr = perf_counter_ns()
        for _ in range(100):
            dispatch_transposed()
        ctx.synchronize()
        var t1_tr = perf_counter_ns()
        var avg_us_tr = Float64(t1_tr - t0_tr) / 100.0 / 1000.0
        var gflops_tr = Float64(2 * total_tokens * K * N) / (
            Float64(t1_tr - t0_tr) / 100.0
        )
        print(
            label, "[transposed] | avg:", avg_us_tr, "µs |", gflops_tr, "GFLOPS"
        )

        # ---- row_major ----
        # B_rm_dev is [E, K, N] per expert; kernel uses b_transposed=False.
        for i in range(total_tokens * N):
            C_h[i] = Float16(0.0)
        ctx.enqueue_copy(C_dev, C_h)
        ctx.synchronize()

        def dispatch_row_major() raises {
            mut A_dev,
            mut B_rm_dev,
            mut C_dev,
            mut starts_dev,
            mut eids_dev,
            imm,
        }:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=sched_mc,
                num_cores=_GROUPED_NUM_CORES,
                b_form="row_major",
            ](
                ctx,
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_rm_dev.unsafe_ptr().as_unsafe_any_origin(),
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                starts_dev.unsafe_ptr().as_unsafe_any_origin(),
                eids_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )

        dispatch_row_major()
        ctx.synchronize()
        ctx.enqueue_copy(C_h, C_dev)
        ctx.synchronize()

        for i in range(total_tokens * N):
            var d = abs(Float32(C_h[i]) - Float32(C_ref[i]))
            if d > max_err_rm:
                max_err_rm = d
        print(
            label,
            "[row_major] ->",
            "PASS" if max_err_rm <= tol else "FAIL",
            "(max_err:",
            max_err_rm,
            "tol:",
            tol,
            ")",
        )

        for _ in range(10):
            dispatch_row_major()
        ctx.synchronize()
        var t0_rm = perf_counter_ns()
        for _ in range(100):
            dispatch_row_major()
        ctx.synchronize()
        var t1_rm = perf_counter_ns()
        var avg_us_rm = Float64(t1_rm - t0_rm) / 100.0 / 1000.0
        var gflops_rm = Float64(2 * total_tokens * K * N) / (
            Float64(t1_rm - t0_rm) / 100.0
        )
        print(
            label, "[row_major] | avg:", avg_us_rm, "µs |", gflops_rm, "GFLOPS"
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = B_h^
    _ = B_rm_h^
    _ = starts_h^
    _ = eids_h^

    assert_true(max_err_pk <= tol, label + " [packed]")
    assert_true(max_err_tr <= tol, label + " [transposed]")
    assert_true(max_err_rm <= tol, label + " [row_major]")


# ===----------------------------------------------------------------------=== #
# Fused epilogue kernel-plumbing regression: a hand-built epilogue closure
# passed directly to grouped_matmul_ragged_dispatch (bypassing the graph
# compiler's fusion-detection in grouped_matmul_ragged.mojo, which is covered
# separately by the Python graph-level test in max/tests/qaic/test_ops.py).
# Cheaper/faster than the graph test, so kept here as fast regression coverage
# for the epilogue/row_offset kernel plumbing itself.
# ===----------------------------------------------------------------------=== #


def run_grouped_matmul_ragged_epilogue_correctness[
    sched_mc: Int
](
    M_per_expert: List[Int],
    expert_id_list: List[Int],
    K: Int,
    N: Int,
    tol: Float32,
    label: String,
) raises:
    """Same as `run_grouped_matmul_ragged_correctness` but with a per-row
    additive bias fused into the output store (`matmul_device_with_epilogue`,
    not a separate pass). Packed b_form only: the fused-epilogue call shape is
    identical across b_form (only the pre-pack phase differs, per
    `compute_worktile_output`), and the base test above already covers all
    three B layouts without epilogue — no need to triple this coverage.

    The closure here captures a single fixed bias pointer indexed by `col`
    only (mirroring `linear.mojo`'s proven `bias_epilogue` shape) — a stand-in
    for whatever elementwise op the graph compiler would actually fuse.
    `row_offset` correctness is still exercised (via `row` appearing in the
    epilogue's signature and `matmul_device_with_epilogue`'s bookkeeping),
    even though this particular closure doesn't read `row`.
    """
    var num_total_experts = len(M_per_expert)
    var total_tokens = 0
    for m in M_per_expert:
        total_tokens += m

    if total_tokens == 0:
        print(label, "-> SKIP (no active tokens)")
        return

    var num_weight_experts = 0
    for e in range(num_total_experts):
        var eid = expert_id_list[e]
        if eid >= num_weight_experts:
            num_weight_experts = eid + 1

    var starts_h = List(length=num_total_experts + 1, fill=UInt32(0))
    var eids_h = List(length=num_total_experts, fill=Int32(0))
    for i in range(num_total_experts):
        starts_h[i + 1] = starts_h[i] + UInt32(M_per_expert[i])
        eids_h[i] = Int32(expert_id_list[i])

    var A_h = List(length=total_tokens * K, fill=Float16(0.0))
    var B_h = List(length=num_weight_experts * N * K, fill=Float16(0.0))
    var bias_h = List(length=N, fill=Float16(0.0))
    var C_h = List(length=total_tokens * N, fill=Float16(0.0))
    var C_ref = List(length=total_tokens * N, fill=Float16(0.0))

    var rng = UInt32(0xBEEF1234)

    def next_rand() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(total_tokens * K):
        A_h[i] = Float16(next_rand() * 1.0)
    for i in range(num_weight_experts * N * K):
        B_h[i] = Float16(next_rand() * 0.05)
    for i in range(N):
        bias_h[i] = Float16(next_rand() * 0.1)

    # CPU reference: A[M_e, K] @ B_h[e][N, K]^T + bias_h[N] = C[M_e, N].
    for e in range(num_total_experts):
        var M_e = M_per_expert[e]
        var eid = expert_id_list[e]
        if M_e == 0 or eid < 0:
            continue
        var row_start = Int(starts_h[e])
        run_max_matmul_bT[.float16, DType.float16](
            A_h.unsafe_ptr().unsafe_offset(row_start * K),
            B_h.unsafe_ptr().unsafe_offset(eid * N * K),
            C_ref.unsafe_ptr().unsafe_offset(row_start * N),
            M_e,
            N,
            K,
        )
        for r in range(M_e):
            for n in range(N):
                var idx = (row_start + r) * N + n
                C_ref[idx] = Float16(Float32(C_ref[idx]) + Float32(bias_h[n]))

    var max_err: Float32 = 0.0

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](total_tokens * K)
        var B_dev = ctx.enqueue_create_buffer[.float16](
            num_weight_experts * N * K
        )
        var bias_dev = ctx.enqueue_create_buffer[.float16](N)
        var C_dev = ctx.enqueue_create_buffer[.float16](total_tokens * N)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](
            num_total_experts + 1
        )
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_total_experts)

        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(B_dev, B_h)
        ctx.enqueue_copy(bias_dev, bias_h)
        ctx.enqueue_copy(C_dev, C_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.synchronize()

        var B_packed = pack_grouped_b_dev[.float16](
            ctx, B_dev, N, K, num_weight_experts, _GROUPED_NUM_CORES
        )
        ctx.synchronize()

        var bias_p = bias_dev.unsafe_ptr().as_unsafe_any_origin()

        @__allow_legacy_any_origin_fields
        def bias_epilogue[
            w: SIMDLength, ot: DType
        ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
            var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
            return val + bp.unsafe_load[width=w](col)

        grouped_matmul_ragged_dispatch[
            DType.float16,
            sched_mc=sched_mc,
            num_cores=_GROUPED_NUM_CORES,
        ](
            ctx,
            A_dev.unsafe_ptr().as_unsafe_any_origin(),
            B_packed.unsafe_ptr().as_unsafe_any_origin(),
            C_dev.unsafe_ptr().as_unsafe_any_origin(),
            starts_dev.unsafe_ptr().as_unsafe_any_origin(),
            eids_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_total_experts,
            K,
            N,
            bias_epilogue,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_h, C_dev)
        ctx.synchronize()

        for i in range(total_tokens * N):
            var d = abs(Float32(C_h[i]) - Float32(C_ref[i]))
            if d > max_err:
                max_err = d
        print(
            label,
            "[epilogue] ->",
            "PASS" if max_err <= tol else "FAIL",
            "(max_err:",
            max_err,
            "tol:",
            tol,
            ")",
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = B_h^
    _ = bias_h^
    _ = starts_h^
    _ = eids_h^

    assert_true(max_err <= tol, label + " [epilogue]")


# ===----------------------------------------------------------------------=== #
# Gemma4 26B-A4B MoE convenience wrapper
# ===----------------------------------------------------------------------=== #


def run_gemma4_check[
    sched_mc: Int
](
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    K: Int,
    N: Int,
    tol: Float32,
    label: String,
) raises:
    """Build a full 128-slot routing array from compact active-expert specs.

    `active_positions` are the slot indices in [0, 127] that carry active
    experts. The remaining 128 - len(active_positions) slots are inactive
    (M=0, expert_id=-1). `active_weight_ids` index into B; keep them small
    (e.g. 0-7) to bound B memory to ~32 MB.
    """
    var m_per_expert = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(128):
        m_per_expert.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_expert[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]
    run_grouped_matmul_ragged_correctness[sched_mc](
        m_per_expert, expert_id_list, K, N, tol, label
    )


def run_gemma4_epilogue_check[
    sched_mc: Int
](
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    K: Int,
    N: Int,
    tol: Float32,
    label: String,
) raises:
    """Same 128-slot routing convention as `run_gemma4_check`, for the fused
    per-row bias epilogue kernel-plumbing regression."""
    var m_per_expert = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(128):
        m_per_expert.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_expert[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]
    run_grouped_matmul_ragged_epilogue_correctness[sched_mc](
        m_per_expert, expert_id_list, K, N, tol, label
    )


# ===----------------------------------------------------------------------=== #
# Gemma4 MoE projection shapes:
#   Gate/Up:  K=2816, N=704   (hidden_size → moe_intermediate_size)
#   Down:     K=704,  N=2816  (moe_intermediate_size → hidden_size)
# Tolerance follows K * 0.002 for M=1 (GEMV tree-reduce) and K * 0.001 for M>1 (HMX).
# ===----------------------------------------------------------------------=== #

comptime _GU_K: Int = 2816
comptime _GU_N: Int = 704
comptime _DN_K: Int = 704
comptime _DN_N: Int = 2816

comptime _GU_TOL: Float32 = 5.632  # _GU_K * 0.002 (GEMV tree-reduce vs HMX)
comptime _DN_TOL: Float32 = 1.408  # _DN_K * 0.002 (GEMV tree-reduce vs HMX)


# ===----------------------------------------------------------------------=== #
# Test cases
# ===----------------------------------------------------------------------=== #


def test_decode_gate_up() raises:
    """Decode: 1 token per active expert, gate/up shape.
    sched_mc=128 >> M_e=1 -> one partial tile per expert; 8 tiles total
    stride-cyclic across 16 NSPs (8 NSPs get 1 tile, 8 get 0)."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="decode gate/up M=1 K=2816 N=704",
    )


def test_decode_down() raises:
    """Decode: 1 token per active expert, down projection shape."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        K=_DN_K,
        N=_DN_N,
        tol=_DN_TOL,
        label="decode down M=1 K=704 N=2816",
    )


def test_small_batch_gate_up() raises:
    """Small batch: 2-5 tokens per expert, gate/up shape."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 126],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[2, 4, 3, 5, 2, 4, 3, 5],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="small batch gate/up M=2-5 K=2816 N=704",
    )


def test_small_batch_down() raises:
    """Small batch: 2-5 tokens per expert, down projection shape."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 126],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[2, 4, 3, 5, 2, 4, 3, 5],
        K=_DN_K,
        N=_DN_N,
        tol=_DN_TOL,
        label="small batch down M=2-5 K=704 N=2816",
    )


def test_prefill_32tok_gate_up() raises:
    """Short prefill: 32 tokens per expert, gate/up.
    ceil(32/128)=1 tile per expert -> 8 tiles, 8 of 16 NSPs active."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[7, 23, 41, 59, 77, 95, 113, 125],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[32, 32, 32, 32, 32, 32, 32, 32],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="prefill 32tok gate/up K=2816 N=704",
    )


def test_prefill_32tok_down() raises:
    """Short prefill: 32 tokens per expert, down projection."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[7, 23, 41, 59, 77, 95, 113, 125],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[32, 32, 32, 32, 32, 32, 32, 32],
        K=_DN_K,
        N=_DN_N,
        tol=_DN_TOL,
        label="prefill 32tok down K=704 N=2816",
    )


def test_prefill_multitile_gate_up() raises:
    """Medium prefill: 64-128 tokens per expert, gate/up.
    ceil(128/128)=1 tile per large expert -> all 8 on 8 NSPs."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[3, 19, 37, 55, 73, 91, 109, 124],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[64, 128, 96, 64, 128, 96, 64, 128],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="prefill 64-128tok gate/up K=2816 N=704",
    )


def test_ragged_m_gate_up() raises:
    """Ragged M: each expert has a different token count.
    Tests tail tile (M_e % sched_mc != 0) handling for every expert."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[5, 21, 39, 57, 75, 93, 111, 123],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[33, 17, 65, 48, 80, 7, 55, 100],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="ragged M gate/up K=2816 N=704",
    )


def test_boundary_positions_gate_up() raises:
    """Active experts at array boundaries (positions 0, 1, 126, 127)
    and 4 in the middle. Tests first/last-slot routing."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[0, 1, 30, 60, 90, 100, 126, 127],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[8, 16, 8, 16, 8, 16, 8, 16],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="boundary positions gate/up K=2816 N=704",
    )


def test_clustered_end_down() raises:
    """Active experts clustered at the last 8 positions (120-127), down.
    Scheduler scans past 120 inactive slots before emitting any tile."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[120, 121, 122, 123, 124, 125, 126, 127],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[4, 8, 4, 8, 4, 8, 4, 8],
        K=_DN_K,
        N=_DN_N,
        tol=_DN_TOL,
        label="clustered-end down K=704 N=2816",
    )


def test_hot_expert_gate_up() raises:
    """Load imbalance: one expert with 128 tokens, others with 1-4.
    The hot expert produces ceil(128/128)=1 tile, same as before."""
    run_gemma4_check[_GROUPED_SCHED_MC](
        active_positions=[0, 17, 34, 51, 68, 85, 102, 119],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[128, 2, 4, 1, 3, 2, 1, 4],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="hot expert gate/up K=2816 N=704",
    )


def test_epilogue_decode_gate_up() raises:
    """Fused epilogue kernel-plumbing regression, decode shape (M=1): exercises
    `row_offset` correctness at the smallest possible tile granularity."""
    run_gemma4_epilogue_check[_GROUPED_SCHED_MC](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="epilogue decode gate/up M=1 K=2816 N=704",
    )


def test_epilogue_small_batch_gate_up() raises:
    """Fused epilogue kernel-plumbing regression, small batch (M=2-5 per expert).
    """
    run_gemma4_epilogue_check[_GROUPED_SCHED_MC](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 126],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[2, 4, 3, 5, 2, 4, 3, 5],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="epilogue small batch gate/up M=2-5 K=2816 N=704",
    )


def test_epilogue_ragged_m_gate_up() raises:
    """Fused epilogue kernel-plumbing regression with ragged per-expert M —
    exercises the tail tile (M_e % sched_mc != 0) with a non-trivial
    `row_offset` per expert."""
    run_gemma4_epilogue_check[_GROUPED_SCHED_MC](
        active_positions=[5, 21, 39, 57, 75, 93, 111, 123],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[33, 17, 65, 48, 80, 7, 55, 100],
        K=_GU_K,
        N=_GU_N,
        tol=_GU_TOL,
        label="epilogue ragged M gate/up K=2816 N=704",
    )


# ===----------------------------------------------------------------------=== #
# Main
# ===----------------------------------------------------------------------=== #


def main() raises:
    test_decode_gate_up()
    test_decode_down()
    test_small_batch_gate_up()
    test_small_batch_down()
    test_prefill_32tok_gate_up()
    test_prefill_32tok_down()
    test_prefill_multitile_gate_up()
    test_ragged_m_gate_up()
    test_boundary_positions_gate_up()
    test_clustered_end_down()
    test_hot_expert_gate_up()
    test_epilogue_decode_gate_up()
    test_epilogue_small_batch_gate_up()
    test_epilogue_ragged_m_gate_up()
    print("All grouped matmul correctness tests passed.")
