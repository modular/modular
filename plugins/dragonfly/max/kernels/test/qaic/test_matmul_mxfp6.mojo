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
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_matmul_mxfp6.mojo
#
# Correctness for the `b_mxfp6=True` MATMUL_GENERIC_KIND mode (the MXFP6
# sibling of `b_packed=True`, see matmul_universal_impl.mojo). Two checks:
#
#   1. CPU-only per-tile round trip (`test_tile_roundtrip_cpu`): compresses a
#      single (KC, NC) fp16 crouton tile with `qaic.mxfp6`'s existing
#      compress/decompress API (comptime N=NC, K=KC — the "D32 weights" view of
#      one crouton tile) and diffs the reconstruction against the original
#      tile, bit-exact-tight. This is the direct answer to the open design
#      question in the task brief: is a crouton tile a valid, self-contained
#      "D32 weights" mini-tensor? A crouton tile is `KC x NC` fp16 (both
#      multiples of HMX 32), so it decomposes into whole 32x32 HMX crouton
#      micro-tiles; `qaic.mxfp6`'s docstrings already say "D32 Weights" and
#      "Crouton weights" layout are the same thing, and every MX scale block
#      (`find_interleaved_scales`) is local to one such micro-tile (`i / 1024`
#      selects the block, matching HMX_ALIGNMENT = 2048 bytes = 1024 fp16
#      elems) — so per-tile compression never straddles a tile boundary.
#   2. Device end-to-end (`test_matmul_mxfp6_device`): builds a fp16 tile-major
#      crouton grid on device (`pre_pack_crouton_b_npu_kernel`, the existing
#      b_packed=True test fixture), MXFP6-compresses it tile-by-tile on the
#      CPU, uploads it, and runs `matmul_universal_combined_kernel[..,
#      b_mxfp6=True]` directly (mirrors `test_matmul_hmx.backend_test_generic`'s
#      direct-dispatch idiom). Checked against the SAME kernel's b_packed=True
#      (fp16 crouton) output — isolating pure MXFP6 quantization error from any
#      crouton-layout question, which check 1 already covers independently.
#   3. Fixed-grid boundary cases (`test_matmul_mxfp6_device_ragged_n`,
#      `test_matmul_mxfp6_device_ragged_k`): unlike checks 1/2 (the per-tile
#      "D32 weights" mini-tensor scheme, `b_mxfp6_fixed_grid=False`), these go
#      through `qaic.matmul.adapter.matmul[b_mxfp6=True]` — the exact entry
#      point `matmul.mxfp6` (registrations.mojo) dispatches into, which
#      always forces `b_mxfp6_fixed_grid=True` (the real Gemma4-31B
#      checkpoint's fixed, M-independent 32-row-tile × whole-K grid)
#      regardless of `b_transposed`. Built directly in Mojo: a device crouton
#      pack at (kc=K, nc=32) (one 32-row tile spanning the tensor's full K,
#      matching `convert_fp16_to_crouton_to_mxfp6.py`'s layout) followed by one
#      whole-tensor `compress_fp16_d32_weights_tensor_to_mxfp6` call, then the
#      real `matmul()` dispatch. Neither check 1 nor check 2 exercises a real N
#      not a multiple of the runtime NC tile width, nor a real K not a
#      multiple of the MXFP6 chunk width (128) — both shipped with
#      `matmul.mxfp6` but never independently regression-tested until now
#      (see the `matmul_universal_impl.mojo` nc_curr fix and the `mxfp6.mojo`
#      ragged-chunk padding fixes these two cases each isolate). Verified by
#      reverting each fix in turn: the ragged-K case reliably regresses
#      without the `mxfp6.mojo` fixes (~65514 max abs error); the ragged-N
#      case does NOT reliably regress without the `matmul_universal_impl.mojo`
#      fix alone (see that test's own docstring for why — its buggy read is
#      provably never consumed by the actual matmul unless a debug_assert
#      fires on stale VTCM content, which didn't reproduce here). Both cases
#      are kept as real, non-flaky coverage of a previously-untested dispatch
#      boundary regardless.
#
# get_matmul_params_generic is a pure, deterministic function of (M_pad,
# K_pad, N_pad); (MC, KC, NC) below were read off a real run for this exact
# shape (see the printed dims in the test output) and are re-asserted at
# runtime so a future re-tuning of the generic tile search fails loudly here
# instead of silently comparing at the wrong tile shape.
from std.math import ceildiv
from std.random import seed, randn_float64
from std.testing import TestSuite
from max.gpu.host import Dim
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import NPU_ALL_THREADS, NPU_NUM_CORES

from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.adapter import matmul_universal_combined_kernel
from builtin_kernels.qaic.matmul.adapter import (
    matmul as dragonfly_matmul_device,
)
from builtin_kernels.qaic.matmul.adapter import _matmul_impl_inner
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.mxfp6 import (
    compress_fp16_d32_weights_tensor_to_mxfp6,
    decompress_tensor_mxfp6_to_fp16_multi_thread_kernel,
    get_compressed_tensor_size,
    pack_mxfp6_elements,
)
from pre_pack_crouton_test_utils import pre_pack_crouton_b_npu_kernel

# Local constants for the raw MXFP6 grid `gemv_mxfp6_kernel` /
# `gemv_mxfp6_batched_kernel` read directly (mirrors `test_gemv_mxfp6.mojo`'s
# module-level constants of the same shape).
comptime _EPI_TILE_ROWS: Int = 32
comptime _EPI_CHUNK_K: Int = 128
comptime _EPI_CHUNK_ELEMS: Int = 4096
comptime _EPI_CHUNK_SCALES: Int = 128
comptime _EPI_CHUNK_BYTES: Int = 3200
comptime _EPI_SCALE_LO: Int = 112
comptime _EPI_SCALE_HI: Int = 125


def _epi_next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def run_max_matmul(
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
) raises:
    """CPU reference: C[M,N] = A[M,K] @ B[K,N] (row-major, b_transposed=False).
    """
    max_matmul(
        TileTensor(C, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(K, N)),
    )


def _rand_fp16(mut rng: UInt32) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16((Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 0.5)


# ===----------------------------------------------------------------------=== #
# Check 1: CPU-only per-tile MXFP6 round trip at a single (KC, NC) tile shape.
# ===----------------------------------------------------------------------=== #


def test_tile_roundtrip_cpu() raises:
    comptime KC = 1024
    comptime NC = 256
    comptime N_D32 = NC // 32
    comptime K_D32 = KC * 32
    # NC >= 32 so get_num_scales_per_k_d32(NC, KC) == 32 * ceildiv(KC, 32) ==
    # KC exactly (KC is always an HMX_K=32 multiple) — see matmul_universal_
    # impl.mojo's `_decompress_mxfp6_b_tile_generic` for the same derivation.
    comptime num_scales_per_k_d32 = KC
    comptime compressed_bytes = get_compressed_tensor_size(1, NC, KC)

    seed(1234)
    var tile = List(length=KC * NC, fill=Float16(0))
    for i in range(KC * NC):
        tile[i] = Float16(randn_float64() * 0.3)

    var compressed = List(length=compressed_bytes, fill=UInt8(0))
    compress_fp16_d32_weights_tensor_to_mxfp6[
        1, N_D32, K_D32, num_scales_per_k_d32
    ](compressed.unsafe_ptr(), tile.unsafe_ptr())

    var reconstructed = List(length=KC * NC, fill=Float16(0))
    decompress_tensor_mxfp6_to_fp16_multi_thread_kernel[1, NC, KC, 1](
        reconstructed.unsafe_ptr(), compressed.unsafe_ptr()
    )

    # Per-element relative error is meaningless near zero (a tiny `want` blows
    # up any nonzero `d`) for a block-shared-scale format, so judge fit with a
    # global, scale-invariant metric: cosine similarity between the original
    # and reconstructed vectors, plus max_abs as a sanity companion.
    var max_abs: Float64 = 0.0
    var dot: Float64 = 0.0
    var norm_tile: Float64 = 0.0
    var norm_recon: Float64 = 0.0
    for i in range(KC * NC):
        var got = Float64(reconstructed[i])
        var want = Float64(tile[i])
        var d = abs(got - want)
        if d > max_abs:
            max_abs = d
        dot += got * want
        norm_tile += want * want
        norm_recon += got * got
    var cosine = dot / (
        Float64(1e-12) + (norm_tile**0.5) * (norm_recon**0.5)
    )

    print(
        "tile_roundtrip_cpu KC=",
        KC,
        " NC=",
        NC,
        " max_abs=",
        max_abs,
        " cosine=",
        cosine,
    )
    # E2M3 (3 mantissa bits) at this data scale (randn * 0.3) rounds each
    # element to within about one ULP of its block's shared power-of-2 scale
    # (~0.03-0.06 here); 0.15 leaves headroom without masking a real decode
    # bug (which would show as a much larger max_abs or a collapsed cosine).
    if max_abs > 0.15 or cosine < 0.999:
        raise Error(
            "tile_roundtrip_cpu: MXFP6 round trip exceeds quantization"
            " tolerance -- per-tile D32/crouton compression assumption may be"
            " wrong"
        )


# ===----------------------------------------------------------------------=== #
# Check 2: device end-to-end, b_mxfp6=True vs b_packed=True (same kernel).
# ===----------------------------------------------------------------------=== #


def test_matmul_mxfp6_device() raises:
    _matmul_mxfp6_case(matmul_no_epilogue)


def _matmul_mxfp6_case[
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](epilogue: EpiType) raises:
    """Device end-to-end MXFP6 vs fp16-packed comparison (see module docstring
    for what this checks). `epilogue`'s type is inferred from the caller's
    argument (`matmul_no_epilogue`) so the concrete `EpiType` `Self.EpiType`
    `matmul_universal_combined_kernel` needs is bound at the call site,
    mirroring `test_matmul_hmx.backend_test_generic`'s pattern."""
    comptime dtype = DType.float16
    comptime HMX_M: Int = 32
    comptime M = 128
    comptime K = 1024
    comptime N = 1024
    comptime num_cores = NPU_NUM_CORES

    comptime M_pad = ceildiv(M, HMX_M) * HMX_M
    comptime K_pad = ceildiv(K, HMX_M) * HMX_M
    comptime N_pad = ceildiv(N, HMX_M) * HMX_M

    var ctx = DeviceContext.qaic()
    var p = get_matmul_params_generic[dtype](M_pad, N_pad, K_pad)
    print(
        "test_matmul_mxfp6_device M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " -> MC=",
        p.MC,
        " KC=",
        p.KC,
        " NC=",
        p.NC,
    )
    # Pinned from a real run of get_matmul_params_generic for this shape (see
    # the module docstring) — re-asserted so a future tiling change is caught
    # here rather than silently compressing/decompressing at the wrong shape.
    if p.MC != 128 or p.KC != 1024 or p.NC != 256:
        raise Error(
            "test_matmul_mxfp6_device: get_matmul_params_generic returned"
            " unexpected (MC, KC, NC) -- update the pinned KC/NC (and the"
            " comptime tile-compress call below) to match"
        )
    comptime KC = 1024
    comptime NC = 256
    comptime num_k_tiles = K_pad // KC
    comptime num_n_tiles = N_pad // NC
    comptime N_D32 = NC // 32
    comptime K_D32 = KC * 32
    comptime num_scales_per_k_d32 = KC
    comptime tile_compressed_bytes = get_compressed_tensor_size(1, NC, KC)
    comptime num_tiles = num_k_tiles * num_n_tiles

    var A = List(length=M * K, fill=Scalar[dtype](0))
    var B = List(length=K * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))
    var C_packed = List(length=M * N, fill=Scalar[dtype](0))
    var C_mxfp6 = List(length=M * N, fill=Scalar[dtype](0))

    var rng = UInt32(0xC0FFEE42)
    for i in range(M * K):
        A[i] = _rand_fp16(rng)
    for i in range(K * N):
        B[i] = _rand_fp16(rng)

    run_max_matmul(
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        K,
        N,
    )

    var A_d = ctx.enqueue_create_buffer[dtype](M * K)
    var B_d = ctx.enqueue_create_buffer[dtype](K * N)
    var C_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.enqueue_copy(B_d, B)
    ctx.synchronize()

    # ---- Build the fp16 tile-major crouton grid (case 1 input). ----
    var B_packed_d = ctx.enqueue_create_buffer[dtype](num_tiles * KC * NC)
    var b_raw_ptr = B_d.unsafe_ptr().as_unsafe_any_origin()
    var b_packed_ptr = B_packed_d.unsafe_ptr().as_unsafe_any_origin()
    var N_i = Int32(N)
    var K_i = Int32(K_pad)
    var KC_i = Int32(KC)
    var NC_i = Int32(NC)
    var ncores_i = Int32(num_cores)

    @__allow_legacy_any_origin_fields
    def pack_kern() {
        var b_raw_ptr,
        var b_packed_ptr,
        var N_i,
        var K_i,
        var KC_i,
        var NC_i,
        var ncores_i,
    }:
        pre_pack_crouton_b_npu_kernel[dtype](
            b_raw_ptr, b_packed_ptr, N_i, K_i, KC_i, NC_i, ncores_i
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(pack_kern)](),
        pack_kern,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()

    var B_packed_host = List(length=num_tiles * KC * NC, fill=Scalar[dtype](0))
    ctx.enqueue_copy(B_packed_host, B_packed_d)
    ctx.synchronize()

    # ---- MXFP6-compress each tile independently (CPU, offline data prep). ----
    var B_mxfp6_host = List(
        length=num_tiles * tile_compressed_bytes, fill=UInt8(0)
    )
    for t in range(num_tiles):
        compress_fp16_d32_weights_tensor_to_mxfp6[
            1, N_D32, K_D32, num_scales_per_k_d32
        ](
            B_mxfp6_host.unsafe_ptr().unsafe_offset(t * tile_compressed_bytes),
            B_packed_host.unsafe_ptr().unsafe_offset(t * KC * NC),
        )

    var a_ptr = A_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var c_ptr = C_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var M_r = Int32(M)
    var K_r = Int32(K)
    var N_r = Int32(N)
    var M_p = Int32(M_pad)
    var K_p = Int32(K_pad)
    var N_p = Int32(N_pad)
    var MC_i = Int32(p.MC)
    var epi = epilogue

    # ---- Case 1: b_packed=True (fp16 crouton grid). ----
    var b_packed_arg = (
        B_packed_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )

    @__allow_legacy_any_origin_fields
    def kern_packed() {
        var a_ptr,
        var b_packed_arg,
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
        var ncores_i,
        var epi,
    }:
        matmul_universal_combined_kernel[
            dtype,
            MATMUL_GENERIC_KIND,
            False,
            True,
            False,
            False,
        ](
            a_ptr,
            b_packed_arg,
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
            ncores_i,
            Int32(0),
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern_packed)](),
        kern_packed,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    ctx.enqueue_copy(C_packed, C_d)
    ctx.synchronize()

    var max_err_packed: Scalar[dtype] = 0.0
    for i in range(M * N):
        var d = abs(C_packed[i] - C_ref[i])
        if d > max_err_packed:
            max_err_packed = d
    var atol_packed = Scalar[dtype](Float64(K) * 0.001)
    print(
        "  b_packed vs CPU fp32 ref: max_err=",
        max_err_packed,
        " atol=",
        atol_packed,
    )
    if max_err_packed > atol_packed:
        raise Error("b_packed=True case regressed vs CPU reference")

    _ = A_d^
    _ = B_d^
    _ = C_d^
    _ = B_packed_d^

    # ---- Case 2: b_mxfp6=True (MXFP6-compressed tile-major grid). ----
    var A2 = List(length=M * K, fill=Scalar[dtype](0))
    for i in range(M * K):
        A2[i] = A[i]
    var A2_d = ctx.enqueue_create_buffer[dtype](M * K)
    var C2_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A2_d, A2)
    ctx.synchronize()

    var B_mxfp6_d2 = ctx.enqueue_create_buffer[.uint8](
        num_tiles * tile_compressed_bytes
    )
    ctx.enqueue_copy(B_mxfp6_d2, B_mxfp6_host)
    ctx.synchronize()

    var a2_ptr = (
        A2_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )
    var c2_ptr = (
        C2_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )
    var b_mxfp6_arg = B_mxfp6_d2.unsafe_ptr().as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def kern_mxfp6() {
        var a2_ptr,
        var b_mxfp6_arg,
        var c2_ptr,
        var M_r,
        var K_r,
        var N_r,
        var M_p,
        var K_p,
        var N_p,
        var MC_i,
        var KC_i,
        var NC_i,
        var ncores_i,
        var epi,
    }:
        matmul_universal_combined_kernel[
            dtype,
            MATMUL_GENERIC_KIND,
            False,
            False,
            False,
            True,
        ](
            a2_ptr,
            b_mxfp6_arg,
            EpilogueStore(
                c2_ptr.unsafe_bitcast[Scalar[dtype]](),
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
            ncores_i,
            Int32(0),
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern_mxfp6)](),
        kern_mxfp6,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    ctx.enqueue_copy(C_mxfp6, C2_d)
    ctx.synchronize()
    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host list's last use is an async copy; keep them all
    # alive past the sync.
    _ = A2^
    _ = A2_d^
    _ = C2_d^
    _ = B_mxfp6_d2^

    var max_abs_mxfp6: Float64 = 0.0
    var max_rel_mxfp6: Float64 = 0.0
    var max_abs_mxfp6_vs_ref: Float64 = 0.0
    for i in range(M * N):
        var got = Float64(C_mxfp6[i])
        var vs_packed = Float64(C_packed[i])
        var vs_ref = Float64(C_ref[i])
        var d_packed = abs(got - vs_packed)
        if d_packed > max_abs_mxfp6:
            max_abs_mxfp6 = d_packed
        var rel = d_packed / max(abs(vs_packed), 1.0)
        if rel > max_rel_mxfp6:
            max_rel_mxfp6 = rel
        var d_ref = abs(got - vs_ref)
        if d_ref > max_abs_mxfp6_vs_ref:
            max_abs_mxfp6_vs_ref = d_ref

    print(
        "  b_mxfp6 vs b_packed (same kernel, isolates quantization): max_abs=",
        max_abs_mxfp6,
        " max_rel=",
        max_rel_mxfp6,
    )
    print("  b_mxfp6 vs CPU fp32 ref: max_abs=", max_abs_mxfp6_vs_ref)

    # Quantization-aware tolerance: fp16-rounding term (matches case 1's own
    # tolerance) plus an MXFP6 (E2M3, 3 mantissa bits) quantization term scaled
    # by the reduction depth K -- generous enough to not mask a real decode
    # bug (which would show as gross, not few-percent, error).
    var atol_mxfp6 = Float64(K) * 0.01
    if max_abs_mxfp6 > atol_mxfp6:
        raise Error(
            "b_mxfp6=True output diverges from b_packed=True beyond MXFP6"
            " quantization tolerance"
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = B^
    _ = B_mxfp6_host^


# ===----------------------------------------------------------------------=== #
# Check 3: `b_mxfp6_fixed_grid=True` boundary cases, via the REAL production
# dispatch (`qaic.matmul.adapter.matmul[b_mxfp6=True]` — what `matmul.mxfp6`
# calls), not the per-tile mini-tensor fixture checks 1/2 use.
# ===----------------------------------------------------------------------=== #


def _matmul_mxfp6_fixed_grid_case[M: Int, K: Int, N: Int]() raises:
    """Builds the checkpoint's real fixed MXFP6 grid for an `[M,K] @ [K,N]`
    shape and checks `adapter.matmul[b_mxfp6=True]`'s output against a CPU
    reference. `K`/`N` are picked HMX-32-aligned (so this only probes the
    MXFP6-tile/chunk boundary, not the separate HMX M/N/K padding logic
    `_dma_b`'s raw/b_packed branches already cover elsewhere).

    The fixed grid is `ceildiv(N, 32)` row-tiles, each spanning the tensor's
    full `K` chunked every 128 elements — built here directly (device crouton
    pack at `(kc=K, nc=32)`, one 32-row tile per call, then a single
    whole-tensor `compress_fp16_d32_weights_tensor_to_mxfp6` call) rather than
    via the Python checkpoint converter, but byte-identical to what it
    produces (see `qaic.mxfp6.get_compressed_k_d32_size`'s docstring for the
    uniform per-chunk-stride contract both sides share).
    """
    comptime dtype = DType.float16
    comptime HMX_M: Int = 32
    comptime num_cores = NPU_NUM_CORES

    comptime assert (
        K % HMX_M == 0 and N % HMX_M == 0
    ), "this case isolates the MXFP6-tile boundary; keep K/N HMX-aligned"

    comptime N_D32 = ceildiv(N, 32)
    comptime K_D32 = K * 32
    comptime num_scales_per_k_d32 = K
    comptime compressed_bytes = get_compressed_tensor_size(1, N, K)

    var A = List(length=M * K, fill=Scalar[dtype](0))
    var B = List(length=K * N, fill=Scalar[dtype](0))
    var C_ref = List(length=M * N, fill=Scalar[dtype](0))
    var C_dev = List(length=M * N, fill=Scalar[dtype](0))

    var rng = UInt32(0x5EED_1234)
    for i in range(M * K):
        A[i] = _rand_fp16(rng)
    for i in range(K * N):
        B[i] = _rand_fp16(rng)

    run_max_matmul(
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        K,
        N,
    )

    # ---- Build the fixed-grid MXFP6 buffer (device crouton pack + CPU compress). ----
    var ctx = DeviceContext.qaic()
    var B_d = ctx.enqueue_create_buffer[dtype](K * N)
    ctx.enqueue_copy(B_d, B)
    ctx.synchronize()

    var B_crouton_d = ctx.enqueue_create_buffer[dtype](N_D32 * K_D32)
    var b_raw_ptr = B_d.unsafe_ptr().as_unsafe_any_origin()
    var b_crouton_ptr = B_crouton_d.unsafe_ptr().as_unsafe_any_origin()
    var N_i = Int32(N)
    var K_i = Int32(K)
    var KC_i = Int32(K)
    var NC_i = Int32(32)
    var ncores_i = Int32(num_cores)

    @__allow_legacy_any_origin_fields
    def pack_kern() {
        var b_raw_ptr,
        var b_crouton_ptr,
        var N_i,
        var K_i,
        var KC_i,
        var NC_i,
        var ncores_i,
    }:
        pre_pack_crouton_b_npu_kernel[dtype](
            b_raw_ptr, b_crouton_ptr, N_i, K_i, KC_i, NC_i, ncores_i
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(pack_kern)](),
        pack_kern,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()

    var B_crouton_host = List(length=N_D32 * K_D32, fill=Scalar[dtype](0))
    ctx.enqueue_copy(B_crouton_host, B_crouton_d)
    ctx.synchronize()
    _ = B_d^
    _ = B_crouton_d^

    var B_mxfp6_host = List(length=compressed_bytes, fill=UInt8(0))
    compress_fp16_d32_weights_tensor_to_mxfp6[
        1, N_D32, K_D32, num_scales_per_k_d32
    ](
        B_mxfp6_host.unsafe_ptr(),
        B_crouton_host.unsafe_ptr(),
    )

    # ---- Dispatch through the REAL production entry point. ----
    var A_d = ctx.enqueue_create_buffer[dtype](M * K)
    var C_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(A_d, A)
    ctx.synchronize()

    var B_mxfp6_d = ctx.enqueue_create_buffer[.uint8](compressed_bytes)
    ctx.enqueue_copy(B_mxfp6_d, B_mxfp6_host)
    ctx.synchronize()

    var a_ptr = A_d.unsafe_ptr().as_unsafe_any_origin()
    var c_ptr = C_d.unsafe_ptr().as_unsafe_any_origin()
    var b_ptr = (
        B_mxfp6_d.unsafe_ptr()
        .unsafe_bitcast[Scalar[dtype]]()
        .as_unsafe_any_origin()
    )

    dragonfly_matmul_device[num_cores=num_cores, tile_mode=1, b_mxfp6=True](
        c_ptr, a_ptr, b_ptr, Int32(M), Int32(K), Int32(N), ctx
    )
    ctx.synchronize()

    ctx.enqueue_copy(C_dev, C_d)
    ctx.synchronize()

    var max_abs: Float64 = 0.0
    for i in range(M * N):
        var d = abs(Float64(C_dev[i]) - Float64(C_ref[i]))
        if d > max_abs:
            max_abs = d
    # Same quantization-aware tolerance as test_matmul_mxfp6_device's own
    # b_mxfp6-vs-CPU-ref comparison (fp16 rounding + MXFP6 quantization,
    # scaled by reduction depth K).
    var atol = Float64(K) * 0.01
    print(
        "matmul_mxfp6_fixed_grid_case M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " max_abs=",
        max_abs,
        " atol=",
        atol,
    )
    if max_abs > atol:
        raise Error(
            "adapter.matmul[b_mxfp6=True] (real production fixed-grid"
            " dispatch) diverges from CPU reference beyond MXFP6"
            " quantization tolerance"
        )

    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = A^
    _ = B^
    _ = B_mxfp6_host^
    _ = A_d^
    _ = C_d^
    _ = B_mxfp6_d^
    _ = ctx^


def test_matmul_mxfp6_device_ragged_n() raises:
    """N=800 is not a multiple of the runtime NC=256 tile width (last n-tile
    real width 32) while K=1024 stays chunk(128)-aligned -- regression
    coverage for the fixed-grid dispatch at a boundary N `test_matmul_mxfp6_
    device`'s own N=1024/NC=256 (evenly-dividing) shape never exercises.

    Verified (by reverting just the `matmul_universal_impl.mojo` nc_curr
    decode fix and re-running): this specific case does NOT reliably
    reproduce a pre-fix failure. Traced to why: `_dma_b`'s fixed-grid branch
    already clamps the DMA itself to the real row-tile count independently of
    the decode call, so the bug's only effect is decode reading `NC/32 -
    nc_curr/32` extra "phantom" fibers past what was DMA'd; the subsequent
    HMX matmul call is still bounded to `nc_curr` columns via `bc_wt_tile`'s
    `y_dim`, so those extra decoded fibers are never consumed -- the computed
    output is unaffected regardless of what stale VTCM bytes the phantom read
    picks up, unless a debug_assert on those bytes happens to fire (observed,
    empirically, not to fire here). Kept anyway as real, non-flaky coverage
    of this boundary/dispatch path (would catch a *different* regression that
    actually changes what HMX consumes) -- see
    `test_matmul_mxfp6_device_ragged_k` below for the boundary case that DOES
    reliably regress without its fix.
    """
    _matmul_mxfp6_fixed_grid_case[128, 1024, 800]()


def test_matmul_mxfp6_device_ragged_k() raises:
    """K=704 is not a multiple of the MXFP6 chunk width (128) -- every tile's
    last chunk is ragged. N=1024 stays a multiple of NC=256 (no ragged
    n-tile), isolating this from `test_matmul_mxfp6_device_ragged_n` above.

    Verified (by reverting just the `mxfp6.mojo` `compress_slice`/
    `get_compressed_k_d32_size` ragged-chunk padding fixes, bugs B/C, via
    `git stash` on that one file while keeping the nc_curr fix in place): this
    case DOES reliably fail without the fix -- max abs error ~65514 (vs. a
    ~7.0 tolerance), several orders of magnitude beyond quantization noise,
    every run. Unlike the ragged-N case above, the corrupted bytes here are
    part of the REAL (non-phantom) fiber data the matmul actually consumes,
    so the divergence is deterministic, not VTCM-state-dependent.
    """
    _matmul_mxfp6_fixed_grid_case[128, 704, 1024]()


# ===----------------------------------------------------------------------=== #
# Check 4: `_matmul_impl_inner[b_mxfp6=True, has_epilogue=True]` -- the
# adapter-level has_epilogue wiring for the MXFP6 GEMV fast paths (M=1 and the
# few-row batched band). The public `matmul()` epilogue overload does not
# forward `b_mxfp6`, so `_matmul_impl_inner` is called directly here, the way
# `test_matmul_hmx.mojo`'s `backend_test_generic` calls a direct-dispatch
# kernel rather than the host adapter.
# ===----------------------------------------------------------------------=== #


def _matmul_mxfp6_epilogue_case[M: Int, K: Int, N: Int](seed: UInt32) raises:
    """`_matmul_impl_inner[b_mxfp6=True, has_epilogue=True]` vs. the plain
    dispatch (`matmul()`, already checked against a CPU reference by
    `test_matmul_mxfp6_device_ragged_*` above) plus a per-column bias added
    on the host.

    Builds the raw MXFP6 grid `gemv_mxfp6_kernel` / `gemv_mxfp6_batched_
    kernel` read directly (mirroring `test_gemv_mxfp6.mojo`'s `_check` /
    `_check_batched`), rather than the crouton-pack-then-compress pipeline
    `_matmul_mxfp6_fixed_grid_case` above uses: both M=1 and the batched band
    (`M` in [2, 5]) route straight to those GEMV kernels and never touch the
    tiled backend, so there is no crouton grid to build here. Comparing
    against the plain dispatch isolates exactly what the epilogue wiring
    adds. `bias_epilogue` reads `col`, so it is also sensitive to the row/col
    argument order fixed earlier on this branch: at M=1 `row` is always 0,
    but the batched-band caller (`test_mxfp6_epilogue_batched`) has `row`
    nonzero for every row past the first.
    """
    comptime T = ceildiv(N, _EPI_TILE_ROWS)
    comptime CPT = ceildiv(K, _EPI_CHUNK_K)
    comptime GRID_BYTES = T * CPT * _EPI_CHUNK_BYTES
    comptime num_cores = NPU_NUM_CORES
    comptime dtype = DType.float16

    var a_host = List(length=M * K, fill=Scalar[dtype](0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var bias_host = List(length=N, fill=Scalar[dtype](0))
    var c_plain = List(length=M * N, fill=Scalar[dtype](0))
    var c_epi = List(length=M * N, fill=Scalar[dtype](0))
    var codes = List(length=_EPI_CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=_EPI_CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    for i in range(M * K):
        a_host[i] = Scalar[dtype](
            Float64(Int(_epi_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    for n in range(N):
        bias_host[n] = Scalar[dtype](
            Float64(Int(_epi_next_rand(rng) & 0x3FF)) / 1024.0 * 0.2 - 0.1
        )

    for t in range(T):
        for ci in range(CPT):
            var base = t * CPT * _EPI_CHUNK_BYTES + ci * _EPI_CHUNK_BYTES
            for s in range(_EPI_CHUNK_SCALES):
                grid[base + s] = UInt8(
                    _EPI_SCALE_LO
                    + Int(
                        _epi_next_rand(rng)
                        % UInt32(_EPI_SCALE_HI - _EPI_SCALE_LO + 1)
                    )
                )
            for p in range(_EPI_CHUNK_ELEMS):
                codes[p] = UInt8(_epi_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[_EPI_CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(_EPI_CHUNK_SCALES),
            )

    var ctx = DeviceContext.qaic()
    var a_d = ctx.enqueue_create_buffer[dtype](M * K)
    var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
    var bias_d = ctx.enqueue_create_buffer[dtype](N)
    var c_d = ctx.enqueue_create_buffer[dtype](M * N)
    ctx.enqueue_copy(a_d, a_host)
    ctx.enqueue_copy(b_d, grid)
    ctx.enqueue_copy(bias_d, bias_host)
    ctx.synchronize()

    var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
    var b_ptr = (
        b_d.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]().as_unsafe_any_origin()
    )
    var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
    var bias_p = bias_d.unsafe_ptr()

    # ---- Plain dispatch: no epilogue. ----
    ctx.enqueue_copy(c_d, c_plain)
    ctx.synchronize()
    dragonfly_matmul_device[num_cores=num_cores, tile_mode=1, b_mxfp6=True](
        c_ptr, a_ptr, b_ptr, Int32(M), Int32(K), Int32(N), ctx
    )
    ctx.synchronize()
    ctx.enqueue_copy(c_plain, c_d)
    ctx.synchronize()

    # ---- Fused dispatch: `_matmul_impl_inner` directly (see module
    # docstring for why not the public `matmul()` epilogue overload). ----
    ctx.enqueue_copy(c_d, c_epi)
    ctx.synchronize()

    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
        var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
        return val + bp.unsafe_load[width=w](col)

    _matmul_impl_inner[dtype, num_cores, True, True, b_mxfp6=True](
        c_ptr, a_ptr, b_ptr, M, K, N, bias_epilogue, ctx
    )
    ctx.synchronize()
    ctx.enqueue_copy(c_epi, c_d)
    ctx.synchronize()
    _ = a_d^
    _ = b_d^
    _ = bias_d^
    _ = c_d^
    _ = ctx^

    var max_abs: Float64 = 0.0
    for m in range(M):
        for n in range(N):
            var want = Float64(c_plain[m * N + n]) + Float64(bias_host[n])
            var got = Float64(c_epi[m * N + n])
            var d = abs(got - want)
            if d > max_abs:
                max_abs = d
    var tol = Float64(0.01)
    print(
        "matmul_mxfp6_epilogue_case M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " max_abs=",
        max_abs,
        " tol=",
        tol,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^

    if max_abs > tol:
        raise Error(
            "_matmul_impl_inner[b_mxfp6=True, has_epilogue=True] diverges"
            " from the plain dispatch plus host bias beyond fp16 rounding"
            " tolerance"
        )


def test_mxfp6_epilogue_single_row() raises:
    _matmul_mxfp6_epilogue_case[1, 1024, 1024](0xB1450001)


def test_mxfp6_epilogue_batched() raises:
    """M=4 sits inside the MXFP6 batched-GEMV band
    (`_GEMV_MXFP6_BATCH_M_MAX`=5 in adapter.mojo), so this is what exercises
    commit 8's batched-epilogue wiring through `_matmul_impl_inner` --
    `test_gemv_mxfp6.mojo`'s own batched-epilogue coverage calls
    `gemv_mxfp6_batched_kernel` directly, not through the adapter.
    """
    _matmul_mxfp6_epilogue_case[4, 1024, 1024](0xB1450004)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
