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

# mojo --target-accelerator=qaic:aic100 \
#      -I ~/modular/plugins/dragonfly/max/kernels/src \
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_matmul_hmx.mojo
# Add -D full to run the extra epilogue coverage sweep.
#
# DragonflyMatmulUniversal matmul correctness suite (the sole backend is
# MATMUL_GENERIC_KIND; the M=1 and few-row decode fast paths route to GEMV).
# Covers:
#   1. Host-adapter correctness (`backend_test`): plain + fused-bias epilogue
#      across a range of shapes (small-M, the few-row GEMV band and the shapes
#      just outside it, wide-N 16-bit-UDMA-stride regressions, GPT-2 XL
#      prefill), all routed through `matmul_adapter`.
#   2. Direct MATMUL_GENERIC_KIND correctness (`backend_test_generic`): explicit
#      (MC, KC, NC), fresh / caller-packed / auto-prepack B, num_cores 1 and 16.
#   3. Device-dispatcher end-to-end (`device_dispatch_test`): drives
#      `matmul_kernel` with `b_scratch` sized by `matmul_scratch_sizes`.
#   4. Fused epilogue via the host adapter (`matmul_epilogue_test`,
#      `matmul_generic_epilogue_test`).
#   5. Dims that are not a multiple of 32 (`unaligned_test` and the direct /
#      device cases next to it): M, K and N tails for both B layouts, on both
#      the fresh and the auto-prepack B paths.
from std.math import ceildiv, inf, isfinite, nan
from max.gpu.host import DeviceContext, Dim
from std.sys import is_defined
from std.time import perf_counter_ns
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from std.testing import assert_equal

from builtin_kernels.qaic.matmul.adapter import matmul as matmul_adapter
from builtin_kernels.qaic.matmul.adapter import (
    _gemv_batch_band_applies,
    matmul_universal_combined_kernel,
)
from builtin_kernels.qaic.matmul.device_adapter import (
    matmul_kernel,
    matmul_scratch_sizes,
)
from builtin_kernels.qaic.matmul.matmul_smem_alloc import (
    generic_b_scratch_elems,
    generic_use_prepack,
    GENERIC_BPACKED_MIN_M_TILES,
)
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from qaic_max.target import NPU_ALL_THREADS, NPU_NUM_CORES
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_npu_kernel,
    pre_pack_crouton_b_transposed_npu_kernel,
)


def run_max_matmul[
    in_type: DType, out_type: DType, transpose_b: Bool = False
](
    A: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[out_type], MutUnsafeAnyOrigin],
    M: Int,
    N: Int,
    K: Int,
) raises:
    """MAX's linalg.matmul on host pointers. transpose_b=True means B is
    stored row-major as (N, K) instead of (K, N)."""
    comptime if transpose_b:
        max_matmul[transpose_b=True](
            TileTensor(C, row_major(M, N)),
            TileTensor(A, row_major(M, K)),
            TileTensor(B, row_major(N, K)),
        )
    else:
        max_matmul(
            TileTensor(C, row_major(M, N)),
            TileTensor(A, row_major(M, K)),
            TileTensor(B, row_major(K, N)),
        )


def check[
    dtype: DType
](
    C_got: Pointer[Scalar[dtype], _],
    C_ref: Pointer[Scalar[dtype], _],
    nelems: Int,
    K: Int,
    tag: StringLiteral,
) raises:
    var atol = Scalar[dtype](Float64(K) * 0.001)
    var max_err: Scalar[dtype] = 0.0
    # Counted apart from max_err, because a NaN loses every `>` comparison.
    var n_nonfinite = 0
    for i in range(nelems):
        var got = C_got.unsafe_offset(i)[]
        if not isfinite(got):
            n_nonfinite += 1
            continue
        var d = abs(got - C_ref.unsafe_offset(i)[])
        if d > max_err:
            max_err = d
    var ok = max_err <= atol and n_nonfinite == 0
    print(
        "  ",
        tag,
        "max_err=",
        max_err,
        "atol=",
        atol,
        "nonfinite=",
        n_nonfinite,
        "->",
        "PASS" if ok else "FAIL",
    )
    if not ok:
        raise Error(tag + " failed")


def band_test[
    b_transposed: Bool, in_band: Bool
](M: Int, K: Int, N: Int, backend_tag: StringLiteral) raises:
    """`backend_test` plus an assertion on which dispatch the shape selects.

    The plain half of a shape with `in_band=True` runs on the batched GEMV, and
    an `in_band=False` shape falls through to the generic backend. Correctness
    alone cannot tell those apart, so pin the routing against the adapter's own
    predicate.
    """
    assert_equal(
        _gemv_batch_band_applies(M, K, N),
        in_band,
        String(
            "shape ",
            backend_tag,
            " no longer selects the dispatch its coverage assumes",
        ),
    )
    backend_test[b_transposed](M, K, N, backend_tag)


def unaligned_test[
    b_transposed: Bool, expect_prepack: Bool
](M: Int, K: Int, N: Int, backend_tag: StringLiteral) raises:
    """`backend_test` with a NaN guard after B, pinned to one B path.

    The adapter picks the auto-prepack or the fresh per-tile croutonize at
    run time from the tile grid, and the two read B tails with different
    code. Assert which one this shape takes, as `band_test` does for the
    GEMV band, so a tiling change cannot quietly move the coverage.
    """
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[DType.float16](M_pad, N_pad, K_pad)
    assert_equal(
        generic_use_prepack(ceildiv(M_pad, p.MC), ceildiv(N_pad, p.NC)),
        expect_prepack,
        String(
            "shape ",
            backend_tag,
            " no longer selects the B path its coverage assumes",
        ),
    )
    backend_test[b_transposed, nan_guard=True](M, K, N, backend_tag)


def backend_test[
    b_transposed: Bool = True,
    num_cores: Int = NPU_NUM_CORES,
    run_plain: Bool = True,
    run_epi: Bool = True,
    nan_guard: Bool = False,
](M: Int, K: Int, N: Int, backend_tag: StringLiteral) raises:
    """Run both plain-matmul and bias-epilogue for a single shape.

    Exercises has_epilogue=False and has_epilogue=True paths through
    matmul_universal_combined_kernel via the host adapter. The shape and
    b_transposed flag determine which backend the adapter selects.

    run_plain / run_epi gate the two halves independently so the plain
    (no-epilogue) path can be measured in isolation from the fused-epilogue
    path (the plain `check` raises before the epilogue call would run when
    both are enabled).

    nan_guard=True fills a band of device memory after B with NaN, so data a
    kernel reads from past the end of B gives a large or non-finite error if
    it reaches a real output, instead of a plausible value.
    """
    comptime dtype = DType.float16
    print(
        "=== backend=",
        backend_tag,
        " M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " b_transposed=",
        b_transposed,
        " ===",
    )

    # Wider than any over-read of up to 31 padded rows of either B layout.
    var b_guard = 32 * (K + N) if nan_guard else 0
    var A = List(length=M * K, fill=Scalar[dtype](0))
    var B = List(length=K * N + b_guard, fill=Scalar[dtype](0))
    var bias = List(length=N, fill=Scalar[dtype](0))
    var C_npu = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref_plain = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref_epi = List(length=M * N, fill=Scalar[dtype](0))

    var rng = UInt32(0xCAFEBABE)

    def rnd() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(M * K):
        A[i] = Scalar[dtype](rnd() * 1.0)
    for i in range(K * N):
        B[i] = Scalar[dtype](rnd() * 0.05)
    for i in range(K * N, K * N + b_guard):
        B[i] = nan[dtype]()
    for i in range(N):
        bias[i] = Scalar[dtype](rnd() * 0.1)

    # CPU reference — plain matmul
    run_max_matmul[dtype, dtype, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref_plain.unsafe_ptr(),
        M,
        N,
        K,
    )
    # CPU reference — matmul + per-column bias
    run_max_matmul[dtype, dtype, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref_epi.unsafe_ptr(),
        M,
        N,
        K,
    )
    for m in range(M):
        for n in range(N):
            C_ref_epi[m * N + n] = C_ref_epi[m * N + n] + bias[n]

    var ctx = DeviceContext.qaic()
    var A_d = ctx.enqueue_create_buffer[dtype](M * K)
    var B_d = ctx.enqueue_create_buffer[dtype](K * N + b_guard)
    var bias_d = ctx.enqueue_create_buffer[dtype](N)
    var C_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.enqueue_copy(bias_d, bias)
    ctx.synchronize()

    var a_ptr = A_d.unsafe_ptr().as_unsafe_any_origin()
    var b_ptr = B_d.unsafe_ptr().as_unsafe_any_origin()
    var c_ptr = C_d.unsafe_ptr().as_unsafe_any_origin()

    # --- has_epilogue=False ---
    comptime if run_plain:
        matmul_adapter[num_cores=num_cores, b_transposed=b_transposed](
            c_ptr,
            a_ptr,
            b_ptr,
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_npu, C_d)
        ctx.synchronize()
        check[dtype](
            C_npu.unsafe_ptr(),
            C_ref_plain.unsafe_ptr(),
            M * N,
            K,
            backend_tag + " plain",
        )

    # --- has_epilogue=True (per-column bias add) ---
    comptime if run_epi:
        for i in range(M * N):
            C_npu[i] = Scalar[dtype](0.0)
        ctx.enqueue_copy(C_d, C_npu)
        ctx.synchronize()

        var bias_p = bias_d.unsafe_ptr()
        var n_cols = N

        # Poison any chunk that reaches past N, so a kernel that hands the
        # epilogue a wrong column fails every time instead of flaking.
        def bias_epilogue[
            w: SIMDLength, ot: DType
        ](row: Int, col: Int, val: SIMD[ot, w]) {
            var bias_p, var n_cols
        } -> SIMD[ot, w]:
            if col + Int(w) > n_cols:
                return SIMD[ot, w](inf[ot]())
            var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
            return val + bp.unsafe_load[width=w](col)

        matmul_adapter[num_cores=num_cores, b_transposed=b_transposed](
            c_ptr,
            a_ptr,
            b_ptr,
            Int32(M),
            Int32(K),
            Int32(N),
            bias_epilogue,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_npu, C_d)
        ctx.synchronize()
        check[dtype](
            C_npu.unsafe_ptr(),
            C_ref_epi.unsafe_ptr(),
            M * N,
            K,
            backend_tag + " bias-epilogue",
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = B^
    _ = bias^


def backend_test_generic[
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    //,
    b_transposed: Bool = True,
    num_cores: Int = 4,
    b_packed: Bool = False,
    b_auto_prepack: Bool = False,
    nan_guard: Bool = False,
](
    M: Int,
    K: Int,
    N: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    backend_tag: StringLiteral,
    epilogue: EpiType,
) raises:
    """Direct correctness for MATMUL_GENERIC_KIND (the fallthrough backend).

    With `b_auto_prepack=True` this exercises the cross-NSP shared B-crouton
    prepack (`_prepack_b_into_scratch` + barrier, then the packed-read tile
    sweep) from RAW B; the result must match the same fp32 reference as the
    fresh (both flags False) path. (`b_packed=True` instead means the caller
    supplied ALREADY-packed B, read directly — covered by a dedicated fixture.)
    Launches
    `matmul_universal_combined_kernel[MATMUL_GENERIC_KIND, ...]` directly with
    explicit (MC, KC, NC) — a direct-dispatch idiom — so the k-tile count
    (`num_k = K_pad // KC`), M/N tile grid, and per-NSP tile distribution are
    exactly controllable. Checked against the CPU/MAX reference. KC must divide
    K_pad (generic has no K-tail). Covers even / odd / 1 k-tiles, the
    tail-tile-coverage path (total_output_tiles % num_cores != 0), N-tails, and
    both B layouts. `nan_guard` is `backend_test`'s guard band after B.
    """
    comptime dtype = DType.float16
    comptime HMX_M: Int = 32

    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M

    var num_m_tiles = ceildiv(M_pad, MC)
    var num_n_tiles = ceildiv(N_pad, NC)
    var num_k_tiles = ceildiv(K_pad, KC)
    var total_output_tiles = num_m_tiles * num_n_tiles

    print(
        "=== generic backend=",
        backend_tag,
        " M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " b_transposed=",
        b_transposed,
        " (MC=",
        MC,
        " KC=",
        KC,
        " NC=",
        NC,
        " num_k=",
        num_k_tiles,
        " tiles=",
        total_output_tiles,
        " cores=",
        num_cores,
        " tiles%cores=",
        total_output_tiles % num_cores,
        ") ===",
    )

    var b_guard = 32 * (K + N) if nan_guard else 0
    var A = List(length=M * K, fill=Scalar[dtype](0))
    # B stored [N, K] for b_transposed=True, else [K, N].
    var B = List(length=K * N + b_guard, fill=Scalar[dtype](0))
    var C_npu = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))

    var rng = UInt32(0xCAFEBABE)

    def rnd() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    # Random inputs (NOT all-ones): an all-ones probe gives integer sums that
    # are exact in fp16 for K < 2048, hiding both real accumulation error AND a
    # cross-batch accumulation bug that only shifts magnitude. Random values with
    # sign cancellation exercise the crouton-domain running sum across every
    # depth-4 batch boundary against a real fp32-accumulated MAX reference.
    for i in range(M * K):
        A[i] = Scalar[dtype](rnd())
    for i in range(K * N):
        B[i] = Scalar[dtype](rnd())
    for i in range(K * N, K * N + b_guard):
        B[i] = nan[dtype]()

    run_max_matmul[dtype, dtype, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        N,
        K,
    )

    var ctx = DeviceContext.qaic()
    var A_d = ctx.enqueue_create_buffer[dtype](M * K)
    var B_d = ctx.enqueue_create_buffer[dtype](K * N + b_guard)
    var C_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.synchronize()

    # b_scratch: the shared tile-major B-crouton grid the b_auto_prepack cross-NSP
    # prepack writes and the tile sweep reads. Sized for the auto-prepack case; a
    # 1-element dummy otherwise (fresh / caller-packed never dereference it — the
    # caller-packed read draws directly from B_dev).
    var scratch_elems = 1
    comptime if b_auto_prepack:
        scratch_elems = generic_b_scratch_elems(
            KC, NC, num_n_tiles, num_k_tiles, num_cores
        )
    var b_scr = ctx.enqueue_create_buffer[dtype](scratch_elems)
    var bc_ptr = (
        b_scr.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )

    var a_ptr = A_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var b_ptr = B_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var c_ptr = C_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var M_r = Int32(M)
    var K_r = Int32(K)
    var N_r = Int32(N)
    var M_p = Int32(M_pad)
    var K_p = Int32(K_pad)
    var N_p = Int32(N_pad)
    var MC_i = Int32(MC)
    var KC_i = Int32(KC)
    var NC_i = Int32(NC)
    var ncm = Int32(num_cores)
    var epi = epilogue

    @__allow_legacy_any_origin_fields
    def kern() {
        var a_ptr,
        var b_ptr,
        var c_ptr,
        var M_r,
        var K_r,
        var N_r,
        var M_p,
        var K_p,
        var N_p,
        var MC_i,
        var KC_i,
        var NC_i,
        var ncm,
        var epi,
        var bc_ptr,
    }:
        matmul_universal_combined_kernel[
            dtype,
            MATMUL_GENERIC_KIND,
            b_transposed,
            b_packed,
            b_auto_prepack,
        ](
            a_ptr,
            b_ptr,
            EpilogueStore(
                c_ptr.unsafe_bitcast[Scalar[dtype]](),
                Int(M_r),
                Int(N_r),
                epi,
            ),
            M_r,
            K_r,
            N_r,
            M_p,
            K_p,
            N_p,
            MC_i,
            KC_i,
            NC_i,
            ncm,
            Int32(0),
            bc_ptr,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern)](),
        kern,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    ctx.enqueue_copy(C_npu, C_d)
    ctx.synchronize()
    _ = A_d^
    _ = B_d^
    _ = b_scr^

    check[dtype](C_npu.unsafe_ptr(), C_ref.unsafe_ptr(), M * N, K, backend_tag)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = B^


def device_dispatch_test[
    b_transposed: Bool = True,
    num_cores: Int = NPU_NUM_CORES,
    expect_prepack: Bool = False,
](M: Int, K: Int, N: Int, backend_tag: StringLiteral) raises:
    """End-to-end correctness for the DEVICE dispatcher (device_adapter.mojo).

    Drives `matmul_kernel` — the exact @inline(.never) device entry the fused GPT-2
    layers reach through `convd_kernel` → `matmul_impl` — with a `b_scratch`
    allocated host-side by `matmul_scratch_sizes` (the shared buffer every
    `fused_layer.mojo` / `fused_post_mha.mojo` caller sizes). This is the
    dispatcher's own path (not the direct-kernel `backend_test_generic`), so it
    verifies BOTH the shape-driven b_auto_prepack selection AND that
    `matmul_scratch_sizes` sizes `b_scratch` large enough for the generic
    cross-NSP prepack grid — the out-of-bounds device-write hazard when the
    device dispatcher gained auto-prepack parity with the host dispatcher.

    `expect_prepack=True` asserts (raises if not) that this shape's num_m_tiles
    reaches GENERIC_BPACKED_MIN_M_TILES, so the run genuinely exercises the
    auto-prepack branch (and thus the resized `b_scratch`). `expect_prepack=False`
    exercises the fresh (no-DDR-scratch) branch. Checked against the CPU/MAX fp32
    reference.
    """
    comptime dtype = DType.float16
    comptime HMX_M: Int = 32

    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M

    # Predict the dispatcher's branch from the shape (mirrors matmul_impl).
    var pg = get_matmul_params_generic[dtype](M_pad, N_pad, K_pad)
    var num_m_tiles = ceildiv(M_pad, pg.MC)
    var fires_prepack = num_m_tiles >= GENERIC_BPACKED_MIN_M_TILES

    var sizes = matmul_scratch_sizes[dtype](M, K, N, num_cores)

    print(
        "=== device-dispatch backend=",
        backend_tag,
        " M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " b_transposed=",
        b_transposed,
        " (generic MC=",
        pg.MC,
        " KC=",
        pg.KC,
        " NC=",
        pg.NC,
        " num_m_tiles=",
        num_m_tiles,
        " prepack=",
        fires_prepack,
        " b_scratch_elems=",
        sizes[1],
        ") ===",
    )

    if expect_prepack and not fires_prepack:
        raise Error(
            backend_tag
            + ": expected auto-prepack to fire (num_m_tiles >="
            " GENERIC_BPACKED_MIN_M_TILES) but it did not — test is no longer"
            " exercising the resized-b_scratch path"
        )
    if fires_prepack != expect_prepack:
        raise Error(
            backend_tag
            + ": prepack expectation mismatch (fires="
            + String(fires_prepack)
            + " expect="
            + String(expect_prepack)
            + ")"
        )

    var A = List(length=M * K, fill=Scalar[dtype](0))
    # B stored [N, K] for b_transposed=True, else [K, N].
    var B = List(length=K * N, fill=Scalar[dtype](0))
    var C_npu = List(length=M * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))

    var rng = UInt32(0xCAFEBABE)

    def rnd() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(M * K):
        A[i] = Scalar[dtype](rnd())
    for i in range(K * N):
        B[i] = Scalar[dtype](rnd())

    run_max_matmul[dtype, dtype, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        N,
        K,
    )

    var ctx = DeviceContext.qaic()
    var A_d = ctx.enqueue_create_buffer[dtype](M * K)
    var B_d = ctx.enqueue_create_buffer[dtype](K * N)
    var C_d = ctx.enqueue_create_buffer[dtype](M * N)
    # Scratch buffers sized exactly as the fused-layer callers do. b_scratch must
    # cover the generic auto-prepack grid when it fires; a_scratch / c_packed are
    # accepted by matmul_impl but unused internally.
    var a_scr = ctx.enqueue_create_buffer[dtype](sizes[0])
    var b_scr = ctx.enqueue_create_buffer[dtype](sizes[1])
    var c_scr = ctx.enqueue_create_buffer[dtype](sizes[2])
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.synchronize()

    comptime func = matmul_kernel[
        dtype=dtype, num_cores=num_cores, b_transposed=b_transposed
    ]
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        ctx.compile_function[func](),
        C_d.unsafe_ptr(),
        A_d.unsafe_ptr(),
        B_d.unsafe_ptr(),
        Int32(M),
        Int32(K),
        Int32(N),
        a_scr.unsafe_ptr(),
        b_scr.unsafe_ptr(),
        c_scr.unsafe_ptr(),
    )
    ctx.synchronize()
    ctx.enqueue_copy(C_npu, C_d)
    ctx.synchronize()
    _ = A_d^
    _ = B_d^
    _ = C_d^
    _ = a_scr^
    _ = b_scr^
    _ = c_scr^

    check[dtype](C_npu.unsafe_ptr(), C_ref.unsafe_ptr(), M * N, K, backend_tag)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = B^


def matmul_epilogue_test[
    b_transposed: Bool = False
](M: Int, N: Int, K: Int) raises:
    """Validate the `matmul_adapter` overload that takes a fused elementwise
    epilogue closure. Reference = MAX matmul + bias-add per column; we pass an
    epilogue that adds bias[col] to each value. Routes through the generic
    backend (or the M=1 GEMV fast path). b_transposed=True means B is (N × K)
    row-major.
    """
    comptime in_type = DType.float16
    print(
        "=== matmul+epi  ",
        M,
        "x",
        N,
        "x",
        K,
        " b_transposed=",
        b_transposed,
        " ===",
    )

    def b_init(i: Int) -> Float16:
        var v = ((i * 1103515245 + 0xCAFEBABE) >> 11) % 1024
        return Float16(Float32(Int(v) - 512) / 512.0 * 0.25)

    var A = List(
        length=M * K,
        fill_with=lambda (i: Int) {K} -> Float16: Float16(
            Float32(i - K // 2) / Float32(K) * 0.5
        ),
    )
    var B = List(length=K * N, fill_with=b_init)
    var bias = List(
        length=N,
        fill_with=lambda (i: Int) {N} -> Float16: Float16(
            Float32(i) / Float32(N) * 0.1 - 0.05
        ),
    )
    var C_npu = List(length=M * N, fill=Scalar[in_type](0))
    var C_ref = List(length=M * N, fill=Scalar[in_type](0))

    run_max_matmul[in_type, in_type, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        N,
        K,
    )
    for m in range(M):
        for n in range(N):
            C_ref[m * N + n] = C_ref[m * N + n] + bias[n]

    var ctx = DeviceContext.qaic()
    var A_d = ctx.enqueue_create_buffer[in_type](M * K)
    var B_d = ctx.enqueue_create_buffer[in_type](K * N)
    var bias_d = ctx.enqueue_create_buffer[in_type](N)
    var C_d = ctx.enqueue_create_buffer[in_type](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.enqueue_copy(bias_d, bias)
    ctx.synchronize()

    var bias_p = bias_d.unsafe_ptr()

    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
        var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
        return val + bp.unsafe_load[width=w](col)

    matmul_adapter[num_cores=NPU_NUM_CORES, b_transposed=b_transposed](
        C_d.unsafe_ptr().as_unsafe_any_origin(),
        A_d.unsafe_ptr().as_unsafe_any_origin(),
        B_d.unsafe_ptr().as_unsafe_any_origin(),
        Int32(M),
        Int32(K),
        Int32(N),
        bias_epilogue,
        ctx,
    )
    ctx.enqueue_copy(C_npu, C_d)
    ctx.synchronize()

    var atol = Float32(K) * Float32(0.002)
    var max_abs_err: Float32 = 0.0
    var n_mismatch: Int = 0
    for i in range(M * N):
        var expected = Float32(C_ref[i])
        var got = Float32(C_npu[i])
        var diff = got - expected
        var abs_diff = diff if diff >= 0.0 else -diff
        if abs_diff > max_abs_err:
            max_abs_err = abs_diff
        if abs_diff > atol:
            n_mismatch += 1
    var verdict = "PASS" if n_mismatch == 0 else "FAIL"
    print(
        "  max_abs_err=",
        max_abs_err,
        " atol=",
        atol,
        " mismatch=",
        n_mismatch,
        "/",
        M * N,
        "->",
        verdict,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = B^
    _ = bias^


def matmul_generic_epilogue_test[
    b_transposed: Bool = False,
    strict: Bool = False,
](M: Int, N: Int, K: Int) raises:
    """Validate the generic backend + fused bias epilogue for one (M, N, K).

    Reference: MAX linalg.matmul + bias-add per column.
    NPU path: matmul_adapter with a bias_epilogue closure (has_epilogue=True),
    which routes to MATMUL_GENERIC_KIND. Complements `backend_test`'s epilogue
    coverage with GPT-2 XL prefill shapes.

    strict=True tightens the tolerance to a few fp16 ULPs (absolute atol
    0.0625) AND raises on any mismatch. It is used for the num_k_tiles==1 &&
    num_n_tiles>1 shape class, where PRS+FP32 accumulation used to inject a
    max_err=0.25 zig-zag regression (47b0e662753): the plain single-pass path
    drives that shape to ~2.4e-4, so this tolerance detects the regression that
    the default K*0.002 tolerance (several units wide) silently passes.
    """
    comptime in_type = DType.float16
    print(
        "=== generic+epi M=",
        M,
        " N=",
        N,
        " K=",
        K,
        " b_transposed=",
        b_transposed,
        " ===",
    )

    def b_init(i: Int) -> Float16:
        var v = ((i * 1103515245 + 0xCAFEBABE) >> 11) % 1024
        return Float16(Float32(Int(v) - 512) / 512.0 * 0.25)

    var A = List(
        length=M * K,
        fill_with=lambda (i: Int) {K} -> Float16: Float16(
            Float32(i - K // 2) / Float32(K) * 0.5
        ),
    )
    var B = List(length=K * N, fill_with=b_init)
    var bias = List(
        length=N,
        fill_with=lambda (i: Int) {N} -> Float16: Float16(
            Float32(i) / Float32(N) * 0.1 - 0.05
        ),
    )
    var C_npu = List(length=M * N, fill=Scalar[in_type](0))
    var C_ref = List(length=M * N, fill=Scalar[in_type](0))

    run_max_matmul[in_type, in_type, transpose_b=b_transposed](
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        N,
        K,
    )
    for m in range(M):
        for n in range(N):
            C_ref[m * N + n] = C_ref[m * N + n] + bias[n]

    var ctx = DeviceContext.qaic()
    var A_d = ctx.enqueue_create_buffer[in_type](M * K)
    var B_d = ctx.enqueue_create_buffer[in_type](K * N)
    var bias_d = ctx.enqueue_create_buffer[in_type](N)
    var C_d = ctx.enqueue_create_buffer[in_type](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.enqueue_copy(bias_d, bias)
    ctx.synchronize()

    var bias_p = bias_d.unsafe_ptr()

    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
        var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
        return val + bp.unsafe_load[width=w](col)

    matmul_adapter[num_cores=NPU_NUM_CORES, b_transposed=b_transposed](
        C_d.unsafe_ptr().as_unsafe_any_origin(),
        A_d.unsafe_ptr().as_unsafe_any_origin(),
        B_d.unsafe_ptr().as_unsafe_any_origin(),
        Int32(M),
        Int32(K),
        Int32(N),
        bias_epilogue,
        ctx,
    )
    ctx.enqueue_copy(C_npu, C_d)
    ctx.synchronize()

    var atol = Float32(0.0625) if strict else Float32(K) * Float32(0.002)
    var max_abs_err: Float32 = 0.0
    var n_mismatch: Int = 0
    for i in range(M * N):
        var expected = Float32(C_ref[i])
        var got = Float32(C_npu[i])
        var diff = got - expected
        var abs_diff = diff if diff >= 0.0 else -diff
        if abs_diff > max_abs_err:
            max_abs_err = abs_diff
        if abs_diff > atol:
            n_mismatch += 1
    var verdict = "PASS" if n_mismatch == 0 else "FAIL"
    print(
        "  max_abs_err=",
        max_abs_err,
        " atol=",
        atol,
        " mismatch=",
        n_mismatch,
        "/",
        M * N,
        "->",
        verdict,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = B^
    _ = bias^

    comptime if strict:
        if n_mismatch != 0:
            raise Error(
                "M-partition num_k_tiles==1 regression: max_abs_err exceeds"
                " tight fp16 tolerance (PRS zig-zag error not gated)"
            )


def main() raises:
    comptime if not is_defined["hvx"]() and not is_defined["dump_asm"]():
        # ==== Host-adapter backend correctness (plain + bias epilogue) ====
        # Every shape routes through the generic backend via matmul_adapter; the
        # tags below are the shape's historical dispatch class (kept as labels).
        # Wide-N cases regress the 16-bit UDMA stride overflow (N_real*2 > 65535,
        # e.g. GPT-2 XL lm_head N=50257).
        print("\n==== DragonflyMatmulUniversal: backend correctness ====")
        backend_test[True](4096, 4096, 4096, "square-4096")
        backend_test[True](1024, 768, 768, "small-768")
        # small-768 GPT-2 QKV. The relaxed selector picks NC=2048 here; this
        # checks the larger-NC / fewer-N-tile path is correct on device.
        backend_test[True](768, 2304, 768, "small-768 QKV NC=2048")
        backend_test[True](192, 4096, 4096, "small-M-192")
        backend_test[True, num_cores=1](336, 1600, 4096, "1NSP multi-j")
        backend_test[True](336, 1600, 4800, "XL QKV")
        backend_test[True](336, 1600, 1600, "XL c_proj")
        backend_test[True](336, 1600, 6400, "XL c_fc")
        backend_test[True](336, 6400, 1600, "XL c_proj_mlp")
        backend_test[True](336, 1600, 32768, "wide-N boundary (N_real*2=65536)")
        backend_test[True](336, 1600, 50257, "wide-N XL lm_head")
        backend_test[True](336, 1600, 65536, "wide-N clean")
        backend_test[False](336, 6400, 32768, "wide-N (b_t=False)")
        # Row-major B (b_transposed=False) at a clean shape.
        backend_test[False](1024, 2048, 2048, "clean (b_t=False)")

        # Few-row GEMV band. The first four land inside the adapter's
        # `_GEMV_BATCH_*` bounds and route to gemv_batched_kernel; the last three
        # sit just outside one bound each and must fall through to the generic
        # backend. `band_test` asserts which side of the band each shape is on,
        # so changing a bound fails here instead of silently invalidating the
        # labels. Each shape's bias-epilogue half always takes the generic
        # backend, since the batched GEMV has no fused-epilogue variant.
        band_test[True, in_band=True](2, 4096, 4096, "GEMV band M low, K edge")
        band_test[True, in_band=True](4, 5376, 5376, "GEMV band unroll=1")
        band_test[True, in_band=True](5, 2048, 4096, "GEMV band unroll=2")
        band_test[True, in_band=True](8, 1600, 8192, "GEMV band N edge")
        band_test[True, in_band=False](9, 2048, 4096, "over GEMV band M")
        band_test[True, in_band=False](4, 2048, 8448, "over GEMV band N")
        band_test[True, in_band=False](4, 2016, 4096, "GEMV band, K unaligned")

        # ==== MATMUL_GENERIC_KIND direct correctness (fallthrough backend) ====
        # Explicit (MC, KC, NC) exercise: even / odd / 1 k-tiles, the
        # tail-tile-coverage path (total_output_tiles % num_cores != 0, incl.
        # >1 tile per NSP), N-tails, and both B layouts.
        print("\n==== DragonflyMatmulUniversal: MATMUL_GENERIC_KIND ====")
        # M,K,N,MC,KC,NC
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            1024,
            128,
            1024,
            256,
            128,
            256,
            "generic even-k num_k=1",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            256,
            512,
            128,
            128,
            256,
            "generic even-k num_k=2",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            384,
            768,
            128,
            128,
            256,
            "generic odd-k num_k=3",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            512,
            512,
            128,
            128,
            256,
            "generic even-k num_k=4",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            1024,
            512,
            128,
            128,
            256,
            "generic even-k num_k=8",
            matmul_no_epilogue,
        )
        # Cross-batch coverage (num_k > RING_DEPTH=4): these force >1 depth-4 batch,
        # so the GLOBAL-first copy-vs-add accumulation must fold batch 2+ onto the
        # running sum (not overwrite it). K = num_k * KC (KC=128).
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            640,
            512,
            128,
            128,
            256,
            "generic cross-batch num_k=5",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            768,
            512,
            128,
            128,
            256,
            "generic cross-batch num_k=6",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            1152,
            512,
            128,
            128,
            256,
            "generic cross-batch num_k=9",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            1536,
            512,
            128,
            128,
            256,
            "generic cross-batch num_k=12",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            2176,
            512,
            128,
            128,
            256,
            "generic cross-batch num_k=17",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=False, num_cores=NPU_NUM_CORES](
            512,
            1152,
            512,
            128,
            128,
            256,
            "generic cross-batch b_t=False num_k=9",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            512,
            128,
            512,
            128,
            128,
            256,
            "generic num_k=1",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=False, num_cores=NPU_NUM_CORES](
            512,
            256,
            512,
            128,
            128,
            256,
            "generic b_t=False num_k=2",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            2176,
            256,
            32,
            128,
            128,
            32,
            "generic tail-coverage 17 tiles",
            matmul_no_epilogue,
        )
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            256, 128, 160, 128, 128, 64, "generic N-tail", matmul_no_epilogue
        )
        # A-crouton reuse (num_k==1, ≥2 same-m tiles per NSP): 1 m-tile × 64
        # n-tiles, all m=0, so each NSP reuses the A crouton left in
        # Ac_crouton0 for its later tiles instead of re-croutonizing. Gates the
        # reuse path against the fp32 ref.
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            128,
            128,
            16384,
            128,
            128,
            256,
            "generic A-reuse 4tiles/nsp num_k=1",
            matmul_no_epilogue,
        )
        # GPT-2-derived shapes at M=336 with the hard-KC-capped
        # get_matmul_params_generic (AB_CAP=1 MiB, KC ≤ 2048). These are the exact
        # (MC, KC, NC) that get_matmul_params_generic now selects for these layers —
        # a params-selection change can regrow NC / reshape tiles differently than
        # the num_k-only sweep covers, so exercise the real production tuples. The
        # single-K-tile and the mid-KC (1536, 2048) shapes weren't exercised by the
        # earlier num_k~4 sweep, so cover them explicitly.
        # small QKV: K=768 N=2304 → MC=256 KC=768 NC=256 num_k=1.
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            336,
            768,
            2304,
            256,
            768,
            256,
            "generic gpt2 small-QKV num_k=1",
            matmul_no_epilogue,
        )
        # small mlp_c_proj: K=3072 N=768 → MC=256 KC=1536 NC=256 num_k=2.
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            336,
            3072,
            768,
            256,
            1536,
            256,
            "generic gpt2 small-mlp_c_proj num_k=2",
            matmul_no_epilogue,
        )
        # medium mlp_c_proj: K=4096 N=1024 → MC=128 KC=2048 NC=256 num_k=2.
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            336,
            4096,
            1024,
            128,
            2048,
            256,
            "generic gpt2 medium-mlp_c_proj num_k=2",
            matmul_no_epilogue,
        )
        # xl mlp_c_proj: K=6400 N=1600 → MC=128 KC=1600 NC=256 num_k=4.
        backend_test_generic[b_transposed=True, num_cores=NPU_NUM_CORES](
            336,
            6400,
            1600,
            128,
            1600,
            256,
            "generic gpt2 xl-mlp_c_proj num_k=4",
            matmul_no_epilogue,
        )

        # ==== Cross-NSP shared B-crouton prepack (b_auto_prepack=True) ====
        # b_auto_prepack=True routes MATMUL_GENERIC_KIND through
        # `_prepack_b_into_scratch` + a cross-NSP barrier from RAW B, then reads
        # the packed grid in the tile sweep (skipping the per-tile HVX
        # croutonize). Output must match the same fp32 reference as the fresh
        # path. All shapes force num_m_tiles>1 (the shape regime the auto-prepack
        # targets).
        #
        # num_cores=NPU_NUM_CORES (the full grid): the cross-NSP barrier
        # `qshim_sync_nsps` is only exercised at the full NSP grid on this
        # device — the same grid the production benches (ffn_c_proj, Gemma4)
        # and every other prologue barrier use. A partial grid hangs it (the
        # same reason the prologues special-case num_cores==1), and auto-prepack
        # generic is only ever launched at the full grid, so these cases match
        # the real dispatch.
        print(
            "\n==== DragonflyMatmulUniversal: MATMUL_GENERIC_KIND auto-prepack"
            " ===="
        )
        # Smallest num_m_tiles>1 shape — first exercise of the (new) cross-NSP
        # barrier in this dispatch path. total_output_tiles=2, so every other
        # NSP owns no output tile yet must still reach the barrier (idle-NSP
        # no-deadlock coverage): M=64/MC=32 => 2 m-rows, 1 n-tile, 1 k-tile.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            64,
            32,
            32,
            32,
            32,
            32,
            "generic b_packed smallest+idle",
            matmul_no_epilogue,
        )
        # Idle-output NSP that STILL runs a prepack slot: num_k=3 => 3 B-prepack
        # tiles across NSP0..2, but only NSP0/NSP1 own an output tile — NSP2 does
        # prepack work then owns nothing, and every NSP reaches the barrier.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            64,
            96,
            32,
            32,
            32,
            32,
            "generic b_packed idle-out prepack-active",
            matmul_no_epilogue,
        )
        # num_m_tiles==1 (single m-row, many n-tiles): the prepack must run even
        # with one m-row (the sweep always consumes the packed grid; skipping it
        # would read an unpopulated b_scratch). M=32/MC=32 => 1 m-row, num_n=8.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            32,
            64,
            512,
            32,
            64,
            64,
            "generic b_packed num_m=1 (single m-row)",
            matmul_no_epilogue,
        )
        # Multi-m-row per NSP (the redundancy the mechanism eliminates): M=1024/
        # MC=32 => 32 m-rows, several per NSP; single k-tile.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            1024,
            64,
            64,
            32,
            64,
            64,
            "generic b_packed 2 m-rows/nsp num_k=1",
            matmul_no_epilogue,
        )
        # Multi-m-row per NSP + multi-k-tile.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            1024,
            128,
            64,
            32,
            64,
            64,
            "generic b_packed 2 m-rows/nsp num_k=2",
            matmul_no_epilogue,
        )
        # Multi-n batch (exercises the packed tile-sweep depth-4 ring across a
        # sub-batch): M=512/MC=32 => 16 m-rows, num_n=3 => a 3-tile batch per NSP.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            512,
            64,
            192,
            32,
            64,
            64,
            "generic b_packed num_n=3 batch",
            matmul_no_epilogue,
        )
        # Partial-row straddle: num_m=17 => 51 tiles / 16 => tiles_per_nsp=4,
        # which num_n=3 does not divide, so an NSP block starts mid-row (n_start
        # != 0 packed reads).
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            544,
            64,
            96,
            32,
            32,
            32,
            "generic b_packed straddle num_k=2",
            matmul_no_epilogue,
        )
        # N-tail with b_transposed=True: the prepack zero-pads the tail crouton to
        # the 32-wide boundary, which matches the consumer's y_dim, so the tail is
        # correct. N=160, NC=64 => num_n=3 with a 32-wide tail tile.
        backend_test_generic[
            b_transposed=True, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            1024,
            64,
            160,
            32,
            64,
            64,
            "generic b_packed N-tail",
            matmul_no_epilogue,
        )
        # Row-major B (b_transposed=False), clean N (NC divides N_pad, no N-tail).
        backend_test_generic[
            b_transposed=False, num_cores=NPU_NUM_CORES, b_auto_prepack=True
        ](
            1024,
            128,
            128,
            32,
            64,
            64,
            "generic b_packed b_t=False num_k=2",
            matmul_no_epilogue,
        )

        # ==== num_cores=1 standalone GENERIC (grouped-matmul dispatch shape) ====
        # The grouped-matmul migration solves each scheduler work-tile with
        # DragonflyMatmulUniversal[MATMUL_GENERIC_KIND] at num_cores=1 (a standalone
        # single-NSP solve). num_cores=1 is a NEW instantiation of this backend:
        # one NSP owns every output tile, and the cross-NSP barrier is never
        # invoked (strictly less sync surface than the full-grid case above).
        # These cover the FRESH read (b_form transposed/row_major analog) and the
        # single-NSP auto-prepack barrier branch (the `else` double-sync), plus
        # the exact real Gemma4 gate/up (K=2816, N=704) and down (K=704, N=2816)
        # geometry — fresh here, the packed read of the same shapes is validated
        # end-to-end against the CPU reference by test_grouped_matmul_ragged.
        print(
            "\n==== DragonflyMatmulUniversal: MATMUL_GENERIC_KIND num_cores=1"
            " ===="
        )
        # Fresh, b_transposed=True, multi-m-row on the single NSP.
        backend_test_generic[b_transposed=True, num_cores=1](
            512,
            256,
            512,
            128,
            128,
            256,
            "generic nc=1 fresh b_t",
            matmul_no_epilogue,
        )
        # Fresh, row-major (b_transposed=False).
        backend_test_generic[b_transposed=False, num_cores=1](
            512,
            256,
            512,
            128,
            128,
            256,
            "generic nc=1 fresh rm",
            matmul_no_epilogue,
        )
        # Single-NSP auto-prepack: exercises the num_cores==1 barrier branch.
        backend_test_generic[
            b_transposed=True, num_cores=1, b_auto_prepack=True
        ](
            512,
            128,
            512,
            128,
            128,
            256,
            "generic nc=1 auto-prepack",
            matmul_no_epilogue,
        )
        # Real gate/up geometry (K=2816 single k-tile, N=704), fresh, num_cores=1.
        backend_test_generic[b_transposed=True, num_cores=1](
            512,
            2816,
            704,
            64,
            2816,
            256,
            "generic nc=1 gate/up fresh",
            matmul_no_epilogue,
        )
        # Real down geometry (K=704, N=2816), fresh, num_cores=1.
        backend_test_generic[b_transposed=True, num_cores=1](
            512,
            704,
            2816,
            512,
            704,
            256,
            "generic nc=1 down fresh",
            matmul_no_epilogue,
        )
        # GENERIC b_transposed=False (row-major) FRESH with a PARTIAL N-tail.
        # The trailing n-tile has nc_curr < NC, so the raw B DMA must land the
        # ring lane at row stride nc_curr (the crouton conversion's y_dim), NOT
        # at the full NC — otherwise every raw row after the first is misaligned
        # vs what the row-major croutonize reads, corrupting the VALID output
        # columns (regression test for the `_dma_b` row-major tail clamp; the
        # tails that are not a multiple of 32 are covered further down). Real
        # Gemma4 gate/up geometry
        # (K=2816 single k-tile, N=704, NC=256 => tail=192), num_cores=1 — the
        # exact grouped-matmul dispatch shape this bug once blocked.
        backend_test_generic[b_transposed=False, num_cores=1](
            512,
            2816,
            704,
            64,
            2816,
            256,
            "generic nc=1 rm N-tail",
            matmul_no_epilogue,
        )
        # Small row-major N-tail across every NSP (N=160, NC=64 => tail=32).
        backend_test_generic[b_transposed=False, num_cores=NPU_NUM_CORES](
            256, 128, 160, 128, 128, 64, "generic rm N-tail", matmul_no_epilogue
        )

        # ==== Dims that are not a multiple of 32 ====
        # HMX computes on 32x32 tiles, so each dim is padded up to a multiple
        # of 32 and its last tile is partial. A partial N-tile of row-major B
        # is read at its real width but must land in VTCM at the padded width
        # the crouton conversion reads, and a partial K-tile of either layout
        # must read only real rows and zero the rest. Each case fills the
        # memory after B with NaN, so B data read from past its end fails the
        # check if it reaches a real output.
        print("\n==== dims not a multiple of 32 ====")
        unaligned_test[False, expect_prepack=False](
            40, 96, 80, "rm N-tail 40x96x80"
        )
        unaligned_test[False, expect_prepack=False](
            32, 64, 80, "rm N-tail, M and K aligned"
        )
        unaligned_test[True, expect_prepack=False](
            40, 96, 80, "b_t N-tail 40x96x80"
        )
        # N_pad=320 at NC=256: the tail is the 2nd n-tile, 44 of 64 columns.
        unaligned_test[False, expect_prepack=False](
            64, 128, 300, "rm N-tail in the 2nd n-tile"
        )
        unaligned_test[False, expect_prepack=False](40, 96, 20, "rm N < 32")
        # `test_qaic_matmul`'s graph shape (test_ops.py): K and N both < 32.
        unaligned_test[False, expect_prepack=False](4, 8, 4, "rm K, N < 32")
        # Row-major B has no GEMV fast path, so M=1 runs the generic backend.
        unaligned_test[False, expect_prepack=False](1, 96, 80, "rm M=1 N-tail")
        unaligned_test[False, expect_prepack=False](37, 50, 64, "rm K-tail")
        unaligned_test[False, expect_prepack=False](
            40, 100, 80, "rm K-tail and N-tail"
        )
        unaligned_test[True, expect_prepack=False](
            40, 100, 80, "b_t K-tail and N-tail"
        )
        # K_pad=2112 splits into 2 k-tiles; the tail is in the 2nd.
        unaligned_test[False, expect_prepack=False](
            37, 2100, 333, "rm M, K and N tails, num_k=2"
        )
        # 16 m-tiles at MC=512, so these take the cross-NSP B prepack.
        unaligned_test[False, expect_prepack=True](
            8192, 96, 80, "rm N-tail, auto-prepack"
        )
        unaligned_test[False, expect_prepack=True](
            8192, 100, 80, "rm K-tail and N-tail, auto-prepack"
        )
        unaligned_test[True, expect_prepack=True](
            8192, 100, 80, "b_t K-tail and N-tail, auto-prepack"
        )
        # Gemma4 26B-A4B dense-MLP down-proj at TP=4 (K = 2112/4 = 528) over a
        # full 8192-token prefill chunk.
        unaligned_test[True, expect_prepack=True](
            8192, 528, 256, "b_t K=528, auto-prepack"
        )
        # M,K,N,MC,KC,NC
        backend_test_generic[
            b_transposed=False, num_cores=NPU_NUM_CORES, nan_guard=True
        ](
            256,
            100,
            300,
            128,
            64,
            128,
            "generic rm K-tail and N-tail num_k=2",
            matmul_no_epilogue,
        )
        # 16 n-tiles in one batch: the 40-column tail is the last tile of the
        # 4th ring sub-batch, so it arrives by prefetch.
        backend_test_generic[b_transposed=False, num_cores=1, nan_guard=True](
            64,
            64,
            1000,
            32,
            64,
            64,
            "generic nc=1 rm N-tail in the last ring lane",
            matmul_no_epilogue,
        )
        backend_test_generic[
            b_transposed=False,
            num_cores=NPU_NUM_CORES,
            b_auto_prepack=True,
            nan_guard=True,
        ](
            1024,
            100,
            80,
            32,
            64,
            64,
            "generic b_packed rm K-tail and N-tail",
            matmul_no_epilogue,
        )
        backend_test_generic[
            b_transposed=True,
            num_cores=NPU_NUM_CORES,
            b_auto_prepack=True,
            nan_guard=True,
        ](
            1024,
            100,
            80,
            32,
            64,
            64,
            "generic b_packed b_t K-tail and N-tail",
            matmul_no_epilogue,
        )
        device_dispatch_test[b_transposed=False, expect_prepack=False](
            40, 96, 80, "device fresh rm N-tail (40x96x80)"
        )
        device_dispatch_test[b_transposed=False, expect_prepack=True](
            8192, 100, 80, "device prepack rm K-tail and N-tail (8192x100x80)"
        )

        # ==== Device dispatcher (device_adapter.mojo) end-to-end ====
        # Drives `matmul_kernel` (the entry the fused GPT-2 layers reach via
        # convd_kernel -> matmul_impl) with b_scratch sized by
        # matmul_scratch_sizes. Verifies the device dispatcher's generic
        # auto-prepack parity with the host dispatcher AND that the shared
        # b_scratch is large enough for the cross-NSP prepack grid (the OOB
        # device-write hazard). All at the full 16-NSP grid (the only grid the
        # cross-NSP prepack barrier is validated on and the only one the fused
        # callers use).
        print("\n==== device dispatcher: generic auto-prepack parity ====")
        # Large M: num_m_tiles = M_pad/MC >= 8192/512 = 16, so the dispatcher
        # takes the b_auto_prepack branch and writes the resized b_scratch grid.
        device_dispatch_test[b_transposed=True, expect_prepack=True](
            8192, 4096, 4096, "device large-M prepack (8192x4096x4096)"
        )
        # Small M (real GPT-2 XL mlp_c_proj / QKV device-path shapes): fresh
        # per-tile croutonize branch, no DDR scratch dereferenced.
        device_dispatch_test[b_transposed=True, expect_prepack=False](
            336, 6400, 1600, "device fresh XL mlp_c_proj (336x6400x1600)"
        )
        device_dispatch_test[b_transposed=True, expect_prepack=False](
            336, 1600, 4800, "device fresh XL QKV (336x1600x4800)"
        )

        # ==== Generic backend + fused epilogue (GPT-2 XL shapes) ====
        print("\n==== generic + fused epilogue (GPT-2 XL) ====")
        matmul_generic_epilogue_test[b_transposed=True](336, 1600, 6400)
        # num_k_tiles==1 && num_n_tiles>1: a strict fp16 tolerance that gates
        # (raises on) the PRS zig-zag regression Stage 1 removed. Under PRS these
        # regressed to max_abs_err=0.25; the plain single-pass path drives them
        # to ~1-2e-4.
        matmul_generic_epilogue_test[b_transposed=True, strict=True](
            544, 4800, 1600
        )
        matmul_generic_epilogue_test[b_transposed=True, strict=True](
            544, 1600, 1600
        )

        # ==== Host-adapter fused epilogue (small + wide shapes) ====
        print("\n==== matmul+epilogue (adapter) ====")
        matmul_epilogue_test(1024, 64, 64)
        matmul_epilogue_test(8, 64, 64)
        matmul_epilogue_test[b_transposed=True](8, 64, 64)
        matmul_epilogue_test[b_transposed=True](192, 4096, 4096)
        # Adapter-level has_epilogue wiring at the decode (M=1) and few-row
        # batched-GEMV shapes the epilogue-forwarding fixes on this branch
        # target. `bias_epilogue` above already reads `col`, so this is also
        # sensitive to the row/col argument order fixed earlier on this
        # branch: at M=1 `row` is always 0 (alone insufficient to catch a
        # swap), but the M=4 case below has `row` nonzero for 3 of its 4 rows.
        matmul_epilogue_test[b_transposed=True](1, 64, 64)
        matmul_epilogue_test[b_transposed=True](4, 1000, 192)
        comptime if is_defined["full"]():
            # Extra epilogue coverage — run locally with -D full.
            print("\n==== matmul+epilogue: GPT-2 prefill (b_transposed) ====")
            matmul_epilogue_test[b_transposed=True](768, 768, 768)
            matmul_epilogue_test[b_transposed=True](768, 3072, 768)
            matmul_epilogue_test[b_transposed=True](768, 768, 3072)
            matmul_epilogue_test[b_transposed=True](768, 64, 64)
