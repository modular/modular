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
"""Device correctness for `grouped_matmul_ragged_dispatch[..., b_form="mxfp6"]`.

Companion to `test_grouped_matmul_ragged.mojo` (packed/transposed/row_major)
and `test_matmul_mxfp6.mojo` (point-wise b_mxfp6=True). Validates the NEW
"mxfp6" b_form added to `grouped_matmul_ragged_kernel.mojo`: each expert's B is
the real Gemma4-31B-checkpoint-style FIXED, M-independent MXFP6 grid --
`ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)` chunks/tile x 3200 bytes/chunk --
the SAME format and decode path (`_dma_b`'s `b_mxfp6_fixed_grid=True` branch)
`matmul.mxfp6` already uses for the point-wise matmul. Only the per-expert
addressing wrapper is new; no MXFP6 decode math is reinvented here.

Per-expert fixture construction: `pre_pack_crouton_b_transposed_npu_kernel`
(the same helper "packed"'s test uses) built with `kc=K` (a single k-tile
spanning the WHOLE K) and `nc=32` (one row-tile at a time) produces exactly
`ceildiv(N, 32)` contiguous `[K, 32]` fp16 crouton blocks -- precisely the
per-row-tile "D32 weights" granularity the fixed grid compresses (see
`qaic.mxfp6`'s `get_num_scales_per_k_d32` / `get_compressed_tensor_size`).
Each block is then MXFP6-compressed independently
(`compress_fp16_d32_weights_tensor_to_mxfp6`) and the per-expert byte streams
are concatenated -- no Python checkpoint converter needed for this synthetic
fixture, only real Gemma4-31B-MoE weights would need one (see
`grouped_matmul_ragged_kernel.mojo`'s module docstring).

Tolerance mirrors `test_matmul_mxfp6.mojo`'s `K * 0.01` (fp16-rounding term
plus an MXFP6 E2M3 quantization term scaled by the reduction depth).

Regression coverage for three ragged-shape bugs this test first exposed, each
fixed at its own site (see the comments there): the tile-sweep decode passing
the nominal `NC` rather than the boundary-clamped `nc_curr`
(`matmul_universal_impl.mojo`), and `compress_slice` padding a ragged last
chunk with an undecodable scale byte and with a short, non-uniform code region
(`qaic/mxfp6.mojo`). Bug 1 is latent in the point-wise `matmul.mxfp6` path
too; `test_matmul_mxfp6.mojo` misses it only because its N=1024/NC=256 divides
evenly.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_grouped_matmul_ragged_mxfp6.mojo.test
"""

from std.math import ceildiv
from std.testing import assert_true
from std.sys import size_of
from max.gpu.host import DeviceBuffer, Dim
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.grouped_matmul_ragged.grouped_gemv_mxfp6 import (
    grouped_gemv_mxfp6_applies,
    grouped_gemv_mxfp6_dispatch,
)
from builtin_kernels.qaic.grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    grouped_matmul_ragged_dispatch,
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
)
from builtin_kernels.qaic.mxfp6 import (
    compress_fp16_d32_weights_tensor_to_mxfp6,
    get_compressed_tensor_size,
)
from qaic_max.target import NPU_ALL_THREADS
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)


def _identity_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    return val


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


def _rand_fp16(mut rng: UInt32) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16((Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 0.5)


# ===----------------------------------------------------------------------=== #
# Per-expert B builder: raw [N, K] -> per-row-tile crouton -> CPU MXFP6
# compress each 32-row tile's FULL-K span -> concatenate into the fixed grid
# -> upload the compressed per-expert grid.
# ===----------------------------------------------------------------------=== #


def build_mxfp6_grouped_b[
    dtype: DType,
    N: Int,
    K: Int,
](
    ctx: DeviceContext,
    B_raw_h: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_experts: Int,
    num_cores: Int,
) raises -> DeviceBuffer[dtype]:
    """Builds the "mxfp6" per-expert fixed grid from host raw [E, N, K] B.

    Matches `matmul.mxfp6`'s real-checkpoint format exactly (`_dma_b`'s
    b_mxfp6_fixed_grid docs): `ceildiv(N, 32)` row-tiles, each the WHOLE K
    span chunked every 128 elements -- independent of any (KC, NC) a runtime
    matmul call might pick. N/K are comptime (`compress_fp16_d32_weights_
    tensor_to_mxfp6` requires comptime tile-shape parameters, mirroring
    `test_matmul_mxfp6.mojo`'s own comptime-pinned M/K/N).
    """
    comptime HMX_TILE: Int = 32
    comptime num_row_tiles = ceildiv(N, HMX_TILE)
    var tile_bytes = get_compressed_tensor_size(1, HMX_TILE, K)
    var per_expert_bytes = num_row_tiles * tile_bytes
    var per_expert_elems = per_expert_bytes // size_of[Scalar[dtype]]()

    var raw_stride = N * K
    var B_raw_dev = ctx.enqueue_create_buffer[dtype](num_experts * raw_stride)
    ctx.enqueue_copy(B_raw_dev, B_raw_h)
    ctx.synchronize()

    # ---- Pack each expert's raw [N, K] into row-tile-granularity crouton
    #      blocks on device: kc=K (single k-tile spanning the whole K), nc=32
    #      (one row-tile at a time) -- the exact granularity the fixed grid
    #      compresses independently. ----
    var crouton_stride = num_row_tiles * K * HMX_TILE
    var B_crouton_dev = ctx.enqueue_create_buffer[dtype](
        num_experts * crouton_stride
    )
    var b_raw_ptr = B_raw_dev.unsafe_ptr().as_unsafe_any_origin()
    var b_crouton_ptr = B_crouton_dev.unsafe_ptr().as_unsafe_any_origin()
    var N_i = Int32(N)
    var K_i = Int32(K)
    var kc_i = Int32(K)
    var nc_i = Int32(HMX_TILE)
    var num_cores_i = Int32(num_cores)
    var num_exp = num_experts

    @__allow_legacy_any_origin_fields
    def pack_kernel() {
        var b_raw_ptr,
        var b_crouton_ptr,
        var num_exp,
        var raw_stride,
        var crouton_stride,
        var N_i,
        var K_i,
        var kc_i,
        var nc_i,
        var num_cores_i,
    }:
        for e in range(num_exp):
            pre_pack_crouton_b_transposed_npu_kernel[dtype](
                b_raw_ptr.unsafe_offset(e * raw_stride),
                b_crouton_ptr.unsafe_offset(e * crouton_stride),
                N_i,
                K_i,
                kc_i,
                nc_i,
                num_cores_i,
            )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(pack_kernel)](),
        pack_kernel,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()

    var B_crouton_h = List(
        length=num_experts * crouton_stride, fill=Scalar[dtype](0)
    )
    ctx.enqueue_copy(B_crouton_h, B_crouton_dev)
    ctx.synchronize()

    # ---- CPU: MXFP6-compress each row-tile's full-K "D32 weights" mini-
    #      tensor independently (N_D32=1 since nc=32 -> one 32-row group).
    #      Inlines get_num_scales_per_k_d32(HMX_TILE, K)'s formula
    #      (min(N, 32) * ceildiv(K, 32), N=HMX_TILE=32 here) as a comptime
    #      value -- `compress_fp16_d32_weights_tensor_to_mxfp6` needs a
    #      compile-time parameter, not the runtime Int that function returns.
    comptime num_scales_per_k_d32 = HMX_TILE * ceildiv(K, HMX_TILE)
    var B_mxfp6_h = List(length=num_experts * per_expert_bytes, fill=UInt8(0))
    for e in range(num_experts):
        for t in range(num_row_tiles):
            compress_fp16_d32_weights_tensor_to_mxfp6[
                1, 1, K * HMX_TILE, num_scales_per_k_d32
            ](
                B_mxfp6_h.unsafe_ptr()
                .unsafe_offset(e * per_expert_bytes)
                .unsafe_offset(t * tile_bytes),
                (
                    B_crouton_h.unsafe_ptr()
                    .unsafe_offset(e * crouton_stride)
                    .unsafe_offset(t * K * HMX_TILE)
                ).unsafe_bitcast[Float16](),
            )

    var B_mxfp6_dev = ctx.enqueue_create_buffer[dtype](
        num_experts * per_expert_elems
    )
    # Host -> device copy: the raw-pointer 3-arg `enqueue_copy` overload is
    # device-to-device only (both pointers must already be JIT-registered
    # device pointers), so the 2-arg (DeviceBuffer, host pointer) HtoD
    # overload is required here -- bitcast the host UInt8 buffer to the
    # DeviceBuffer's own dtype so the size (in elements) matches exactly.
    ctx.enqueue_copy(
        B_mxfp6_dev, B_mxfp6_h.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]()
    )
    ctx.synchronize()

    # The pack kernel reaches the device buffers through pointers that don't
    # keep them alive, and the host list's last use is an async copy; keep
    # them all alive past the sync.
    _ = B_mxfp6_h^
    _ = B_raw_dev^
    _ = B_crouton_dev^
    return B_mxfp6_dev^


# ===----------------------------------------------------------------------=== #
# Core correctness harness
# ===----------------------------------------------------------------------=== #


def run_grouped_matmul_ragged_mxfp6_correctness[
    K: Int, N: Int
](
    M_per_expert: List[Int],
    expert_id_list: List[Int],
    tol: Float32,
    label: String,
    use_gate: Bool = False,
    weight_scale: Float64 = 0.1,
    act_scale: Float64 = 1.0,
) raises:
    """K/N are comptime (not runtime args, unlike test_grouped_matmul_ragged.
    mojo's harness): `build_mxfp6_grouped_b` needs them as compile-time
    parameters to feed `compress_fp16_d32_weights_tensor_to_mxfp6`.

    `use_gate=True` routes through `grouped_gemv_mxfp6_applies` exactly as
    `GroupedMatmulRaggedMxfp6.execute` does, instead of calling the tiled
    dispatch unconditionally -- so these callers exercise the production
    dispatch gate itself, not just one side of it.

    `weight_scale` and `act_scale` multiply the uniform `[-0.5, 0.5)` weights
    and activations.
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

    var A_h = List(length=total_tokens * K, fill=Float16(0))
    var B_h = List(length=num_weight_experts * N * K, fill=Float16(0))
    var C_h = List(length=total_tokens * N, fill=Float16(0))
    var C_ref = List(length=total_tokens * N, fill=Float16(0))

    var rng = UInt32(0xBEEF1234)
    for i in range(total_tokens * K):
        A_h[i] = Float16(Float64(_rand_fp16(rng)) * act_scale)
    for i in range(num_weight_experts * N * K):
        B_h[i] = Float16(Float64(_rand_fp16(rng)) * weight_scale)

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

    var max_err: Float32 = 0.0

    with DeviceContext.qaic() as ctx:
        var B_mxfp6 = build_mxfp6_grouped_b[.float16, N=N, K=K](
            ctx,
            B_h.unsafe_ptr(),
            num_weight_experts,
            _GROUPED_NUM_CORES,
        )

        var A_dev = ctx.enqueue_create_buffer[.float16](total_tokens * K)
        var C_dev = ctx.enqueue_create_buffer[.float16](total_tokens * N)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](
            num_total_experts + 1
        )
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_total_experts)

        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(C_dev, C_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.synchronize()

        if use_gate and grouped_gemv_mxfp6_applies(
            _GROUPED_NUM_CORES, num_total_experts, total_tokens, K, N
        ):
            grouped_gemv_mxfp6_dispatch[num_cores=_GROUPED_NUM_CORES](
                ctx,
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_mxfp6.unsafe_ptr()
                .unsafe_bitcast[UInt8]()
                .as_unsafe_any_origin(),
                starts_dev.unsafe_ptr().as_unsafe_any_origin(),
                eids_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_total_experts,
                total_tokens,
                K,
                N,
            )
        else:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=_GROUPED_SCHED_MC,
                num_cores=_GROUPED_NUM_CORES,
                b_form="mxfp6",
            ](
                ctx,
                A_dev.unsafe_ptr().as_unsafe_any_origin(),
                B_mxfp6.unsafe_ptr().as_unsafe_any_origin(),
                C_dev.unsafe_ptr().as_unsafe_any_origin(),
                starts_dev.unsafe_ptr().as_unsafe_any_origin(),
                eids_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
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
            "[mxfp6] ->",
            "PASS" if max_err <= tol else "FAIL",
            "(max_err:",
            max_err,
            "tol:",
            tol,
            ")",
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = starts_h^
    _ = eids_h^
    _ = A_h^

    assert_true(max_err <= tol, label + " [mxfp6]")


def run_gemma4_mxfp6_check[
    K: Int, N: Int
](
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    tol: Float32,
    label: String,
    use_gate: Bool = False,
) raises:
    """Same 128-slot routing convention as test_grouped_matmul_ragged.mojo's
    `run_gemma4_check`."""
    var m_per_expert = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(128):
        m_per_expert.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_expert[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]
    run_grouped_matmul_ragged_mxfp6_correctness[K=K, N=N](
        m_per_expert, expert_id_list, tol, label, use_gate=use_gate
    )


# ===----------------------------------------------------------------------=== #
# Gemma4 MoE projection shapes (same as test_grouped_matmul_ragged.mojo):
#   Gate/Up:  K=2816, N=704   (hidden_size -> moe_intermediate_size)
#   Down:     K=704,  N=2816  (moe_intermediate_size -> hidden_size)
# Tolerance follows test_matmul_mxfp6.mojo's `K * 0.01` (fp16-rounding term
# plus an MXFP6 E2M3 quantization term scaled by the reduction depth).
# ===----------------------------------------------------------------------=== #

comptime _GU_K: Int = 2816
comptime _GU_N: Int = 704
comptime _DN_K: Int = 704
comptime _DN_N: Int = 2816

comptime _GU_TOL: Float32 = 28.16  # _GU_K * 0.01
comptime _DN_TOL: Float32 = 7.04  # _DN_K * 0.01


def test_mxfp6_decode_gate_up() raises:
    """Decode: 1 token per active expert, gate/up shape."""
    run_gemma4_mxfp6_check[K=_GU_K, N=_GU_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_GU_TOL,
        label="mxfp6 decode gate/up M=1 K=2816 N=704",
    )


def test_mxfp6_decode_down() raises:
    """Decode: 1 token per active expert, down projection shape."""
    run_gemma4_mxfp6_check[K=_DN_K, N=_DN_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_DN_TOL,
        label="mxfp6 decode down M=1 K=704 N=2816",
    )


def test_mxfp6_small_batch_gate_up() raises:
    """Small batch: 2-5 tokens per expert, gate/up shape."""
    run_gemma4_mxfp6_check[K=_GU_K, N=_GU_N](
        active_positions=[0, 18, 36, 54, 72, 90, 108, 126],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[2, 4, 3, 5, 2, 4, 3, 5],
        tol=_GU_TOL,
        label="mxfp6 small batch gate/up M=2-5 K=2816 N=704",
    )


def test_mxfp6_ragged_m_gate_up() raises:
    """Ragged M: each expert has a different token count (tail-tile coverage,
    and each work-tile against the same expert resolves the same (KC, NC) --
    see grouped_matmul_ragged_kernel.mojo's KC/NC derivation note)."""
    run_gemma4_mxfp6_check[K=_GU_K, N=_GU_N](
        active_positions=[5, 21, 39, 57, 75, 93, 111, 123],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[33, 17, 65, 48, 80, 7, 55, 100],
        tol=_GU_TOL,
        label="mxfp6 ragged M gate/up K=2816 N=704",
    )


# TP=2/4 MXFP6 MoE tensor-parallel shard shapes (moe_intermediate_size=704
# split across devices) -- NEVER previously exercised at the kernel level
# (every case above uses the full, un-sharded 704/2816); diagnostic for
# gemma4-moe-mxfp6-tp4-repack-attempt's still-open TP>1 numerical divergence.
comptime _DN_K_TP2: Int = 352  # 704 // 2, moe_intermediate_size TP=2 shard.
comptime _DN_K_TP4: Int = 176  # 704 // 4.
comptime _DN_TOL_TP2: Float32 = 3.52  # _DN_K_TP2 * 0.01
comptime _DN_TOL_TP4: Float32 = 1.76  # _DN_K_TP4 * 0.01


def test_mxfp6_decode_down_tp2_shard() raises:
    """Decode: down_proj at TP=2's per-device K=352 (never tested before)."""
    run_gemma4_mxfp6_check[K=_DN_K_TP2, N=_DN_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_DN_TOL_TP2,
        label="mxfp6 decode down TP=2 shard M=1 K=352 N=2816",
    )


def test_mxfp6_decode_down_tp4_shard() raises:
    """Decode: down_proj at TP=4's per-device K=176 (never tested before)."""
    run_gemma4_mxfp6_check[K=_DN_K_TP4, N=_DN_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_DN_TOL_TP4,
        label="mxfp6 decode down TP=4 shard M=1 K=176 N=2816",
    )


# ===----------------------------------------------------------------------=== #
# Grouped MXFP6 GEMV (small-M decode path): dispatch-gate coverage.
# ===----------------------------------------------------------------------=== #


def test_mxfp6_gemv_asymmetric_shape() raises:
    """K != N and num_total_experts != total_rows in one shape, on purpose --
    a transposed operand at the dispatch call site would not pass this."""
    assert_true(
        grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 5, 4, 96, 150),
        "asymmetric shape should route through the GEMV",
    )
    run_grouped_matmul_ragged_mxfp6_correctness[K=96, N=150](
        M_per_expert=[1, 0, 2, 0, 1],
        expert_id_list=[0, -1, 1, -1, 2],
        tol=0.96,  # K * 0.01
        label="mxfp6 gemv asymmetric K=96 N=150 experts=5 rows=4",
        use_gate=True,
    )


def test_mxfp6_gemv_decode_gate_up() raises:
    """The real decode gate/up shape, through the production gate."""
    assert_true(
        grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 128, 8, _GU_K, _GU_N),
        "decode gate/up shape should route through the GEMV",
    )
    run_gemma4_mxfp6_check[K=_GU_K, N=_GU_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_GU_TOL,
        label="mxfp6 gemv decode gate/up M=1 K=2816 N=704",
        use_gate=True,
    )


def test_mxfp6_gemv_decode_down() raises:
    """The real decode down-projection shape, through the production gate."""
    assert_true(
        grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 128, 8, _DN_K, _DN_N),
        "decode down shape should route through the GEMV",
    )
    run_gemma4_mxfp6_check[K=_DN_K, N=_DN_N](
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        tol=_DN_TOL,
        label="mxfp6 gemv decode down M=1 K=704 N=2816",
        use_gate=True,
    )


def test_mxfp6_gemv_ragged_and_inactive() raises:
    """M_e > 1 for one expert, plus an inactive (M_e == 0) slot, through the
    production gate."""
    assert_true(
        grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 6, 7, _GU_K, _GU_N),
        "small ragged shape should route through the GEMV",
    )
    run_grouped_matmul_ragged_mxfp6_correctness[K=_GU_K, N=_GU_N](
        M_per_expert=[3, 0, 1, 2, 0, 1],
        expert_id_list=[0, -1, 1, 2, -1, 3],
        tol=_GU_TOL,
        label="mxfp6 gemv ragged M_e>1 + inactive slot K=2816 N=704",
        use_gate=True,
    )


def test_mxfp6_gemv_total_rows_boundary_falls_back() raises:
    """`total_rows` one past GROUPED_GEMV_SMALL_ROWS_MAX (16): the gate must
    decline, and the tiled fallback it declines to must still be correct."""
    assert_true(
        not grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 2, 17, 96, 150),
        "total_rows=17 should fall back to the tiled path",
    )
    run_grouped_matmul_ragged_mxfp6_correctness[K=96, N=150](
        M_per_expert=[9, 8],
        expert_id_list=[0, 1],
        tol=0.96,  # K * 0.01
        label="mxfp6 gemv total_rows boundary (17) falls back K=96 N=150",
        use_gate=True,
    )


def test_mxfp6_gemv_tile_bound_falls_back() raises:
    """`total_rows` at its gated max and N large enough that the per-worker
    tile count still exceeds `_MAX_TILES_PER_WORKER`: 16 active experts x
    ceildiv(9600, 32) = ceildiv(16 * 300, 64) = 75 tiles/worker, over the 64
    cap. A gate bounding on num_total_experts alone, or on total_rows alone,
    gets this shape wrong in opposite directions. The 16 active slots reuse one
    compressed weight only to keep the CPU-side compression cheap at this N."""
    assert_true(
        not grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 128, 16, 64, 9600),
        (
            "N=9600 at total_rows=16 should exceed the tightened per-worker"
            " tile bound"
        ),
    )
    run_gemma4_mxfp6_check[K=64, N=9600](
        active_positions=[
            0,
            8,
            16,
            24,
            32,
            40,
            48,
            56,
            64,
            72,
            80,
            88,
            96,
            104,
            112,
            120,
        ],
        active_weight_ids=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        tol=0.64,  # K * 0.01
        label="mxfp6 gemv tile-bound boundary falls back K=64 N=9600",
        use_gate=True,
    )


def test_mxfp6_gemv_vtcm_bound_falls_back() raises:
    """A K whose staged activation alone would overrun VTCM: the gate must
    decline on the footprint bound, with `total_rows` and the per-worker tile
    count both well inside theirs. Predicate-only -- the shape is far past any
    real one, and the tiled path it declines to is already run by the two
    boundary cases above."""
    assert_true(
        not grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 128, 16, 400000, 32),
        "K=400000 at total_rows=16 should exceed the VTCM budget",
    )


def test_mxfp6_gemv_row_width_bound_falls_back() raises:
    """A K whose row width overflows the 2D DMA descriptor's 16-bit field: the
    gate must decline, with every other bound satisfied (total_rows 8, one
    row-tile per expert, footprint well inside VTCM). Predicate-only, for the
    same reason as the VTCM case."""
    assert_true(
        not grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 128, 8, 40000, 32),
        "K*2 = 80000 should exceed the 2D descriptor's 16-bit width field",
    )


# Weights up to 4096 give most blocks a scale byte in (128, 137], which takes
# the wide decode path. Small activations keep the outputs in fp16 range; the
# tolerance is `K * 0.01` scaled by the operand sizes.
comptime _WIDE_WEIGHT_SCALE: Float64 = 8192.0
comptime _WIDE_ACT_SCALE: Float64 = 1.0 / 1024.0
comptime _WIDE_GU_TOL: Float32 = _GU_TOL * Float32(
    _WIDE_WEIGHT_SCALE / 0.1 * _WIDE_ACT_SCALE
)


def test_mxfp6_wide_scales_tiled() raises:
    """Scale bytes above 128 through the tiled (decompress) path."""
    run_grouped_matmul_ragged_mxfp6_correctness[K=_GU_K, N=_GU_N](
        M_per_expert=[40, 24],
        expert_id_list=[0, 1],
        tol=_WIDE_GU_TOL,
        label="mxfp6 wide scales tiled K=2816 N=704",
        weight_scale=_WIDE_WEIGHT_SCALE,
        act_scale=_WIDE_ACT_SCALE,
    )


def test_mxfp6_wide_scales_gemv() raises:
    """Scale bytes above 128 through the GEMV path."""
    assert_true(
        grouped_gemv_mxfp6_applies(_GROUPED_NUM_CORES, 6, 7, _GU_K, _GU_N),
        "small ragged shape should route through the GEMV",
    )
    run_grouped_matmul_ragged_mxfp6_correctness[K=_GU_K, N=_GU_N](
        M_per_expert=[3, 0, 1, 2, 0, 1],
        expert_id_list=[0, -1, 1, 2, -1, 3],
        tol=_WIDE_GU_TOL,
        label="mxfp6 wide scales gemv K=2816 N=704",
        use_gate=True,
        weight_scale=_WIDE_WEIGHT_SCALE,
        act_scale=_WIDE_ACT_SCALE,
    )


def main() raises:
    test_mxfp6_decode_gate_up()
    test_mxfp6_decode_down()
    test_mxfp6_small_batch_gate_up()
    test_mxfp6_ragged_m_gate_up()
    test_mxfp6_decode_down_tp2_shard()
    test_mxfp6_decode_down_tp4_shard()
    test_mxfp6_gemv_asymmetric_shape()
    test_mxfp6_gemv_decode_gate_up()
    test_mxfp6_gemv_decode_down()
    test_mxfp6_gemv_ragged_and_inactive()
    test_mxfp6_gemv_total_rows_boundary_falls_back()
    test_mxfp6_gemv_tile_bound_falls_back()
    test_mxfp6_gemv_vtcm_bound_falls_back()
    test_mxfp6_gemv_row_width_bound_falls_back()
    test_mxfp6_wide_scales_tiled()
    test_mxfp6_wide_scales_gemv()
    print("All grouped matmul MXFP6 correctness tests passed.")
