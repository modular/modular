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
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_matmul_dims_overflow.mojo
#
# Regression for the MATMUL_GENERIC_KIND packed-B DMA width overflow: the
# b_packed=True crouton-tile load reads a fixed KC*NC tile whose byte size is the
# 2D-DMA width AND row stride. Those fields are 16 bits (65535 B max), so a raw
# 2D submit would truncate a KC*NC tile bigger than 65535 B to a short copy; the
# read must instead take the stride-checked linear-DMA fallback. This gate runs
# the REAL Gemma4-31B weight-GEMM shapes (lm_head, fused MLP_gate_up, MLP_down)
# at the (MC, KC, NC) that `get_matmul_params_generic` resolves for large-prefill
# M, where a single crouton tile lands 7-8x past the 65535-byte limit, and
# asserts the b_packed=True kernel is bit-exact against the known-good
# b_packed=False path on the same shapes (a truncating 2D submit would diverge).
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, Dim
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.adapter import matmul_universal_combined_kernel
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.matmul.epilogue import EpilogueStore, plain_store
from qaic_max.target import NPU_ALL_THREADS, NPU_NUM_CORES
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)

comptime NUM_CORES: Int = NPU_NUM_CORES

# 16-bit UDMA width/stride limit (bytes). A crouton tile at or below this fits a
# single 2D submit; above it the packed read must fall back to a linear DMA.
comptime DMA_WIDTH_LIMIT: Int = 65535


def run_host_matmul_bT[
    in_type: DType, out_type: DType
](
    A: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[out_type], MutUnsafeAnyOrigin],
    M: Int,
    N: Int,
    K: Int,
) raises:
    """A[M,K] @ B[N,K]^T -> C[M,N] on the host (B stored row-major N x K)."""
    max_matmul[transpose_b=True](
        TileTensor(C, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(N, K)),
    )


def pack_b_transposed_dev[
    dtype: DType
](
    ctx: DeviceContext,
    mut B_raw: DeviceBuffer[dtype],
    N: Int,
    K: Int,
    KC: Int,
    NC: Int,
    num_cores: Int,
) raises -> DeviceBuffer[dtype]:
    """Pre-pack a transposed [N, K] weight into the K-tile-major crouton grid the
    b_packed=True GENERIC read consumes: fixed KC*NC tiles ordered (p, j) with
    N-tile stride ceildiv(N_pad, NC). This is the exact layout
    `pre_pack_crouton_b_transposed_npu_kernel` writes and `matmul_universal`
    reads at off=(p*num_n + j)*KC*NC — so it stands in for the model's
    init-time weight pre-pack while giving the test a raw B to also feed the
    b_packed=False reference."""
    var N_pad = ceildiv(N, 32) * 32
    var K_pad = ceildiv(K, 32) * 32
    # Packed stride mirrors pre_pack_crouton_b_transposed_npu_kernel's tile grid:
    # (K_pad//KC) k-tiles x ceildiv(N_pad, NC) n-tiles, each KC*NC elems.
    var packed_elems = (K_pad // KC) * ceildiv(N_pad, NC) * KC * NC
    var B_packed = ctx.enqueue_create_buffer[dtype](packed_elems)

    var B_raw_ptr = B_raw.unsafe_ptr().as_unsafe_any_origin()
    var B_pk_ptr = B_packed.unsafe_ptr().as_unsafe_any_origin()
    # Inline scalar dims (not a small `dims` device buffer, which would be a
    # QAIC completion-path hazard under async submission).
    var N_i = Int32(N)
    var K_i = Int32(K)
    var kc_i = Int32(KC)
    var nc_i = Int32(NC)
    var num_cores_i = Int32(num_cores)

    @__allow_legacy_any_origin_fields
    def pack_kernel() {
        var B_raw_ptr,
        var B_pk_ptr,
        var N_i,
        var K_i,
        var kc_i,
        var nc_i,
        var num_cores_i,
    }:
        pre_pack_crouton_b_transposed_npu_kernel[dtype](
            B_raw_ptr,
            B_pk_ptr,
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


@inline(.always)
def _launch_generic[
    in_type: DType, b_packed: Bool, has_epilogue: Bool
](
    ctx: DeviceContext,
    A_p: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    B_p: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    C_p: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    bias_p: Pointer[Scalar[in_type], MutUnsafeAnyOrigin],
    M: Int,
    K: Int,
    N: Int,
    M_pad: Int,
    K_pad: Int,
    N_pad: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    num_cores: Int,
) raises:
    """Launches MATMUL_GENERIC_KIND directly (bypassing the host shape dispatch)
    with EXPLICIT (MC, KC, NC), so b_packed True/False run the SAME leaf and
    differ only in the B tile DMA. `has_epilogue=True` fuses a `bias[col]` add
    (the fused-projection path). The caller-packed read (b_packed=True) draws B
    directly from `B_p`; `b_scratch` is a 1-element dummy — the b_packed / fresh
    paths never dereference it. `bias_p` is marshaled as a kernel arg
    unconditionally (a valid buffer even when the epilogue ignores it)."""
    var a_ptr = A_p.unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var b_ptr = B_p.unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var c_ptr = C_p.unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    # 1-element dummy b_scratch: fresh / caller-packed never dereference it.
    var b_scr = ctx.enqueue_create_buffer[in_type](1)
    var bc_ptr = (
        b_scr.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )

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
    var bp_cap = bias_p

    @__allow_legacy_any_origin_fields
    def kern() {
        var a_ptr,
        var b_ptr,
        var c_ptr,
        var bp_cap,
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
        var bc_ptr,
    }:
        # Hoisted to the closure's top scope: a nested capture list only
        # resolves names declared directly in the enclosing closure body, not
        # inside a `comptime if` branch. Unused on the no-epilogue path.
        var bp = bp_cap

        comptime if has_epilogue:

            @__allow_legacy_any_origin_fields
            def bias_epilogue[
                w: SIMDLength, ot: DType
            ](row: Int, col: Int, val: SIMD[ot, w]) {var bp} -> SIMD[ot, w]:
                var b = bp.unsafe_bitcast[Scalar[ot]]()
                return val + b.unsafe_load[width=w](col)

            matmul_universal_combined_kernel[
                in_type,
                MATMUL_GENERIC_KIND,
                True,  # b_transposed
                b_packed,
                False,  # b_auto_prepack
            ](
                a_ptr,
                b_ptr,
                EpilogueStore(
                    c_ptr.unsafe_bitcast[Scalar[in_type]](),
                    Int(M_r),
                    Int(N_r),
                    bias_epilogue,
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
                Int32(0),  # NC_per_nsp: unused by the generic backend
                bc_ptr,
            )
        else:
            matmul_universal_combined_kernel[
                in_type,
                MATMUL_GENERIC_KIND,
                True,  # b_transposed
                b_packed,
                False,  # b_auto_prepack
            ](
                a_ptr,
                b_ptr,
                plain_store(
                    c_ptr.unsafe_bitcast[Scalar[in_type]](), Int(M_r), Int(N_r)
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
                Int32(0),  # NC_per_nsp: unused by the generic backend
                bc_ptr,
            )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern)](),
        kern,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    _ = b_scr^


def check_generic_packed_b_dims_overflow_exact(
    M: Int, N: Int, K: Int, MC: Int, KC: Int, NC: Int
) raises:
    """Bit-exact gate for the MATMUL_GENERIC_KIND packed-B path (transposed
    weight).

    C_ref  = GENERIC[b_packed=False] (in-kernel per-tile B croutonize; the
             known-good on-device path).
    C_pack = GENERIC[b_packed=True]  (reads the pre-packed crouton grid — the
             path whose per-tile DMA width AND stride are KC*NC*elem_bytes).
    Both run the SAME leaf with the SAME (MC, KC, NC) and differ only in the B
    tile DMA, so they must match bit-for-bit. (KC, NC) are chosen so a single
    crouton tile far exceeds the 65535-byte 16-bit 2D-DMA width/stride limit,
    forcing the linear-DMA fallback; a raw 2D submit would truncate the tile and
    diverge. A looser C_ref-vs-host check guards against a shared kernel
    regression a bit-exact self-check alone would miss.
    """
    comptime in_type = DType.float16
    var tile_bytes = KC * NC * 2
    print(
        "=== generic packed-B dims-overflow exact: M=",
        M,
        " N=",
        N,
        " K=",
        K,
        " ===",
    )
    print(
        "  MC=",
        MC,
        " KC=",
        KC,
        " NC=",
        NC,
        " -> crouton tile_bytes=",
        tile_bytes,
        " (16-bit DMA width/stride limit=",
        DMA_WIDTH_LIMIT,
        ")",
        sep="",
    )
    if tile_bytes <= DMA_WIDTH_LIMIT:
        raise Error(
            "test misconfigured: KC*NC*elem_bytes must exceed the 65535-byte"
            " DMA limit to exercise the overflow regime"
        )

    var M_pad = ceildiv(M, 32) * 32
    var N_pad = ceildiv(N, 32) * 32
    var K_pad = ceildiv(K, 32) * 32
    print("  M_pad=", M_pad, " N_pad=", N_pad, " K_pad=", K_pad, sep="")

    # Host inputs. B is the transposed weight, row-major N x K.
    var A_h = List(length=M * K, fill=Scalar[in_type](0))
    var B_h = List(length=N * K, fill=Scalar[in_type](0))
    var C_ref = List(length=M * N, fill=Scalar[in_type](0))
    var C_pack = List(length=M * N, fill=Scalar[in_type](0))
    var C_host = List(length=M * N, fill=Scalar[in_type](0))

    # Seeded XOR-shift fill (same RNG style as sibling qaic matmul tests).
    var rng = UInt32(0xBEEF1234)

    def next_rand() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(M * K):
        A_h[i] = Scalar[in_type](next_rand() * 0.5)
    for i in range(N * K):
        B_h[i] = Scalar[in_type](next_rand() * 0.05)

    run_host_matmul_bT[in_type, in_type](
        A_h.unsafe_ptr(),
        B_h.unsafe_ptr(),
        C_host.unsafe_ptr(),
        M,
        N,
        K,
    )

    with DeviceContext.qaic() as ctx:
        var A_d = ctx.enqueue_create_buffer[in_type](M * K)
        var B_d = ctx.enqueue_create_buffer[in_type](N * K)
        var C_ref_d = ctx.enqueue_create_buffer[in_type](M * N)
        var C_pack_d = ctx.enqueue_create_buffer[in_type](M * N)
        ctx.enqueue_copy(A_d, A_h)
        ctx.enqueue_copy(B_d, B_h)
        ctx.enqueue_copy(C_ref_d, C_ref)  # zero-init
        ctx.enqueue_copy(C_pack_d, C_pack)  # zero-init
        ctx.synchronize()

        # Path 1: b_packed=False — raw N x K B, in-kernel crouton pack. `bias_p`
        # is unused (has_epilogue=False); pass A_d as a valid placeholder buffer.
        _launch_generic[in_type, b_packed=False, has_epilogue=False](
            ctx,
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            B_d.unsafe_ptr().as_unsafe_any_origin(),
            C_ref_d.unsafe_ptr().as_unsafe_any_origin(),
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            K,
            N,
            M_pad,
            K_pad,
            N_pad,
            MC,
            KC,
            NC,
            NUM_CORES,
        )
        ctx.enqueue_copy(C_ref, C_ref_d)
        ctx.synchronize()

        # Pre-pack the SAME weight into the tile-major crouton grid, then run
        # b_packed=True over it: this is the read whose per-tile DMA
        # width/stride is KC*NC*elem_bytes > 65535.
        var B_pack_d = pack_b_transposed_dev[in_type](
            ctx, B_d, N, K, KC, NC, NUM_CORES
        )
        ctx.synchronize()

        # Path 2: b_packed=True — read the pre-packed crouton tiles directly.
        _launch_generic[in_type, b_packed=True, has_epilogue=False](
            ctx,
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            B_pack_d.unsafe_ptr().as_unsafe_any_origin(),
            C_pack_d.unsafe_ptr().as_unsafe_any_origin(),
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            K,
            N,
            M_pad,
            K_pad,
            N_pad,
            MC,
            KC,
            NC,
            NUM_CORES,
        )
        ctx.enqueue_copy(C_pack, C_pack_d)
        ctx.synchronize()

    # Bit-exact: reinterpret fp16 as its raw 16-bit pattern and compare.
    var ref_bits = C_ref.unsafe_ptr().unsafe_bitcast[UInt16]()
    var pack_bits = C_pack.unsafe_ptr().unsafe_bitcast[UInt16]()
    var n_bit_mismatch: Int = 0
    var first_idx: Int = -1
    for i in range(M * N):
        if ref_bits.unsafe_offset(i)[] != pack_bits.unsafe_offset(i)[]:
            n_bit_mismatch += 1
            if first_idx < 0:
                first_idx = i
    if n_bit_mismatch != 0:
        print(
            "  BIT-EXACT FAIL: ",
            n_bit_mismatch,
            "/",
            M * N,
            " mismatched; first idx=",
            first_idx,
            " ref=",
            C_ref[first_idx],
            " packed=",
            C_pack[first_idx],
            sep="",
        )
        raise Error("generic b_packed=True not bit-exact vs b_packed=False")
    print("  bit-exact PASS: C_pack == C_ref for all ", M * N, " elems", sep="")

    # Sanity: on-device C_ref vs host matmul within fp16 accumulation tolerance.
    var max_abs: Float32 = 0.0
    var atol = Float32(K) * 0.001
    for i in range(M * N):
        var d = abs(Float32(C_ref[i]) - Float32(C_host[i]))
        if d > max_abs:
            max_abs = d
    if max_abs > atol:
        print("  SANITY FAIL: max_abs_diff=", max_abs, " atol=", atol)
        raise Error("generic C_ref diverges from host reference")
    print("  sanity PASS: max_abs_diff=", max_abs, " atol=", atol)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = B_h^


def check_generic_epi_packed_b_dims_overflow_exact(
    M: Int, N: Int, K: Int, MC: Int, KC: Int, NC: Int
) raises:
    """Bit-exact gate for the MATMUL_GENERIC_KIND WITH-EPILOGUE packed-B path.

    Same width-overflow regression net as
    `check_generic_packed_b_dims_overflow_exact`, but through the fused-bias
    epilogue leaf — the path the fused projections (c_attn / c_proj / MLP)
    consume their init-packed weights through:

    C_ref  = GENERIC[has_epilogue=True, b_packed=False] (in-kernel B croutonize)
             + bias.
    C_pack = GENERIC[has_epilogue=True, b_packed=True]   (reads pre-packed
             crouton B, per-tile DMA width/stride KC*NC*elem_bytes) + bias.
    Both run the SAME leaf with the SAME (MC, KC, NC); only the B tile DMA
    differs, so they must match bit-for-bit. (KC, NC) put a single crouton tile
    well past the 65535-byte 16-bit 2D-DMA limit. A looser C_ref-vs-host check
    guards against a shared kernel regression a self-check alone would miss.
    """
    comptime in_type = DType.float16
    var tile_bytes = KC * NC * 2
    print(
        "=== generic EPILOGUE packed-B dims-overflow exact: M=",
        M,
        " N=",
        N,
        " K=",
        K,
        " ===",
    )
    print(
        "  MC=",
        MC,
        " KC=",
        KC,
        " NC=",
        NC,
        " -> crouton tile_bytes=",
        tile_bytes,
        " (16-bit DMA width/stride limit=",
        DMA_WIDTH_LIMIT,
        ")",
        sep="",
    )
    if tile_bytes <= DMA_WIDTH_LIMIT:
        raise Error(
            "test misconfigured: KC*NC*elem_bytes must exceed the 65535-byte"
            " DMA limit to exercise the overflow regime"
        )

    var M_pad = ceildiv(M, 32) * 32
    var N_pad = ceildiv(N, 32) * 32
    var K_pad = ceildiv(K, 32) * 32
    print("  M_pad=", M_pad, " N_pad=", N_pad, " K_pad=", K_pad, sep="")

    var A_h = List(length=M * K, fill=Scalar[in_type](0))
    var B_h = List(length=N * K, fill=Scalar[in_type](0))
    var bias_h = List(length=N, fill=Scalar[in_type](0))
    var C_ref = List(length=M * N, fill=Scalar[in_type](0))
    var C_pack = List(length=M * N, fill=Scalar[in_type](0))
    var C_host = List(length=M * N, fill=Scalar[in_type](0))

    var rng = UInt32(0xBEEF1234)

    def next_rand() {mut rng} -> Float64:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    for i in range(M * K):
        A_h[i] = Scalar[in_type](next_rand() * 0.5)
    for i in range(N * K):
        B_h[i] = Scalar[in_type](next_rand() * 0.05)
    for i in range(N):
        bias_h[i] = Scalar[in_type](next_rand() * 0.1)

    # Host reference: A @ B^T, then broadcast-add bias over rows.
    run_host_matmul_bT[in_type, in_type](
        A_h.unsafe_ptr(),
        B_h.unsafe_ptr(),
        C_host.unsafe_ptr(),
        M,
        N,
        K,
    )
    for r in range(M):
        for col in range(N):
            C_host[r * N + col] = Scalar[in_type](
                Float32(C_host[r * N + col]) + Float32(bias_h[col])
            )

    with DeviceContext.qaic() as ctx:
        var A_d = ctx.enqueue_create_buffer[in_type](M * K)
        var B_d = ctx.enqueue_create_buffer[in_type](N * K)
        var bias_d = ctx.enqueue_create_buffer[in_type](N)
        var C_ref_d = ctx.enqueue_create_buffer[in_type](M * N)
        var C_pack_d = ctx.enqueue_create_buffer[in_type](M * N)
        ctx.enqueue_copy(A_d, A_h)
        ctx.enqueue_copy(B_d, B_h)
        ctx.enqueue_copy(bias_d, bias_h)
        ctx.enqueue_copy(C_ref_d, C_ref)  # zero-init
        ctx.enqueue_copy(C_pack_d, C_pack)  # zero-init
        ctx.synchronize()

        # Path 1: b_packed=False — raw N x K B, in-kernel crouton pack + bias.
        _launch_generic[in_type, b_packed=False, has_epilogue=True](
            ctx,
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            B_d.unsafe_ptr().as_unsafe_any_origin(),
            C_ref_d.unsafe_ptr().as_unsafe_any_origin(),
            bias_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            K,
            N,
            M_pad,
            K_pad,
            N_pad,
            MC,
            KC,
            NC,
            NUM_CORES,
        )
        ctx.enqueue_copy(C_ref, C_ref_d)
        ctx.synchronize()

        # Pre-pack the SAME weight into the tile-major crouton grid, then run
        # b_packed=True over it through the SAME with-epilogue leaf.
        var B_pack_d = pack_b_transposed_dev[in_type](
            ctx, B_d, N, K, KC, NC, NUM_CORES
        )
        ctx.synchronize()

        # Path 2: b_packed=True — read pre-packed crouton B + bias.
        _launch_generic[in_type, b_packed=True, has_epilogue=True](
            ctx,
            A_d.unsafe_ptr().as_unsafe_any_origin(),
            B_pack_d.unsafe_ptr().as_unsafe_any_origin(),
            C_pack_d.unsafe_ptr().as_unsafe_any_origin(),
            bias_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            K,
            N,
            M_pad,
            K_pad,
            N_pad,
            MC,
            KC,
            NC,
            NUM_CORES,
        )
        ctx.enqueue_copy(C_pack, C_pack_d)
        ctx.synchronize()

    var ref_bits = C_ref.unsafe_ptr().unsafe_bitcast[UInt16]()
    var pack_bits = C_pack.unsafe_ptr().unsafe_bitcast[UInt16]()
    var n_bit_mismatch: Int = 0
    var first_idx: Int = -1
    for i in range(M * N):
        if ref_bits.unsafe_offset(i)[] != pack_bits.unsafe_offset(i)[]:
            n_bit_mismatch += 1
            if first_idx < 0:
                first_idx = i
    if n_bit_mismatch != 0:
        print(
            "  BIT-EXACT FAIL: ",
            n_bit_mismatch,
            "/",
            M * N,
            " mismatched; first idx=",
            first_idx,
            " ref=",
            C_ref[first_idx],
            " packed=",
            C_pack[first_idx],
            sep="",
        )
        raise Error(
            "generic epilogue b_packed=True not bit-exact vs b_packed=False"
        )
    print("  bit-exact PASS: C_pack == C_ref for all ", M * N, " elems", sep="")

    # Sanity: on-device C_ref vs host matmul+bias within fp16 tolerance.
    var max_abs: Float32 = 0.0
    var atol = Float32(K) * 0.001
    for i in range(M * N):
        var d = abs(Float32(C_ref[i]) - Float32(C_host[i]))
        if d > max_abs:
            max_abs = d
    if max_abs > atol:
        print("  SANITY FAIL: max_abs_diff=", max_abs, " atol=", atol)
        raise Error("generic epilogue C_ref diverges from host reference")
    print("  sanity PASS: max_abs_diff=", max_abs, " atol=", atol)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = B_h^
    _ = bias_h^


def main() raises:
    # Real Gemma4-31B weight-GEMM shapes (hidden=5376, intermediate=21504, fused
    # gate+up = 2*21504 = 43008, vocab=262144) at the (MC, KC, NC) that
    # `get_matmul_params_generic` resolves for large-prefill M. Any M_pad >= 1024
    # trips the MC-pinning branch, so all three shapes land the SAME MC=512 with
    # a KC*NC crouton tile far past the 65535-byte 16-bit 2D-DMA limit (fp16,
    # elem_bytes=2):
    #   lm_head     K=5376,  N=262144 -> MC=512 KC=896  NC=256 -> 458752 B (7.0x)
    #   MLP_gate_up K=5376,  N=43008  -> MC=512 KC=896  NC=256 -> 458752 B (7.0x)
    #   MLP_down    K=21504, N=5376   -> MC=512 KC=1024 NC=256 -> 524288 B (8.0x)
    # These (MC, KC, NC) are M-invariant across M=8192 and M=16384 (M enters
    # only via the >= 2*MC_TARGET pinning gate, which both satisfy), so the
    # checked property -- a function of KC*NC alone -- is identical at both M.
    #
    # lm_head N reduction: this test co-resides the raw B panel AND its
    # pre-packed crouton copy on device (it packs the SAME weight it feeds the
    # b_packed=False reference). At lm_head's real N=262144 each B panel is
    # N*K*2 ~= 2.8 GiB, and the two together exceed what a single pack dispatch
    # can map on device -- a limit driven by N*K (the panel size), NOT by M. So
    # the real prefill M=8192/16384 is KEPT (the axis under test) and only N is
    # reduced to 8192 (32 NC=256 n-tiles, ample to exercise the packed n-tile
    # stride); the checked DMA-width property is a function of KC*NC only and is
    # unchanged by N. MLP_gate_up (N=43008) and MLP_down (K=21504) keep their
    # full real N/K -- their B panels (<= 0.5 GiB) co-reside comfortably.
    print(
        "==== MATMUL_GENERIC_KIND packed-B DMA width-overflow regression"
        " (real Gemma4-31B shapes) ===="
    )
    # lm_head (K=5376): real prefill M, N reduced for packed-panel co-residency
    # (see above); real production tile params (512, 896, 256).
    check_generic_packed_b_dims_overflow_exact(8192, 8192, 5376, 512, 896, 256)
    check_generic_packed_b_dims_overflow_exact(16384, 8192, 5376, 512, 896, 256)
    # MLP_gate_up (K=5376, N=43008 = 2*intermediate): full M=8192 / M=16384.
    check_generic_packed_b_dims_overflow_exact(8192, 43008, 5376, 512, 896, 256)
    check_generic_packed_b_dims_overflow_exact(
        16384, 43008, 5376, 512, 896, 256
    )
    # MLP_down (K=21504 = intermediate, N=5376 = hidden): full M=8192 / M=16384.
    check_generic_packed_b_dims_overflow_exact(
        8192, 5376, 21504, 512, 1024, 256
    )
    check_generic_packed_b_dims_overflow_exact(
        16384, 5376, 21504, 512, 1024, 256
    )

    print(
        "==== MATMUL_GENERIC_KIND WITH-EPILOGUE packed-B width-overflow"
        " regression (real Gemma4-31B shapes) ===="
    )
    # Same six shapes through the fused-bias-epilogue leaf: the fused projections
    # consume their init-packed weights via this leaf, so its packed-read DMA
    # must be width-safe too.
    check_generic_epi_packed_b_dims_overflow_exact(
        8192, 8192, 5376, 512, 896, 256
    )
    check_generic_epi_packed_b_dims_overflow_exact(
        16384, 8192, 5376, 512, 896, 256
    )
    check_generic_epi_packed_b_dims_overflow_exact(
        8192, 43008, 5376, 512, 896, 256
    )
    check_generic_epi_packed_b_dims_overflow_exact(
        16384, 43008, 5376, 512, 896, 256
    )
    check_generic_epi_packed_b_dims_overflow_exact(
        8192, 5376, 21504, 512, 1024, 256
    )
    check_generic_epi_packed_b_dims_overflow_exact(
        16384, 5376, 21504, 512, 1024, 256
    )
    print("ALL PASS")
