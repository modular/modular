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
"""Device correctness for the grouped MXFP4 GEMV decode path
(`qaic.grouped_matmul_ragged.grouped_gemv_mxfp4`), the width swap of
`test_grouped_matmul_ragged_mxfp6.mojo`'s GEMV half at the MiniMax-M3.1-Flash
per-SoC (TP=8) decode shapes: gate/up K=6144 N=384 and down K=384 N=6144, 128
expert slots with exactly 4 active and 1 routed row each -- the batch-1 shape
the kernel exists for, with inactive (expert_id = -1, zero-length span) slots
interleaved throughout.

Per-expert fixture construction mirrors the MXFP6 test's exactly, with
`compress_fp16_d32_weights_tensor_to_mxfp4` in place of the MXFP6 packer:
`pre_pack_crouton_b_transposed_npu_kernel` at kc=K, nc=32 produces the
per-row-tile crouton blocks, each is MXFP4-compressed independently, and the
per-expert byte streams are concatenated in `expert_ids` order.

Tolerance is the MXFP6 test's `K * 0.01` scaled 4x for E2M1: both formats'
`get_scale` keep a block's largest element in [2, 4) after scaling, where
E2M3's grid step is 0.25 and E2M1's is 1.0 -- so an element's worst-case
quantization error, and the per-term error it contributes to the output, is
exactly 4x E2M3's. Same raw-fp16-B reference and reduction-depth scaling as
`test_grouped_matmul_ragged_mxfp6.mojo`.

Shapes `grouped_gemv_mxfp4_applies` declines are predicate-only here; the
tiled MXFP4 path they fall back to (`b_form="mxfp4"` through
`grouped_matmul_ragged_kernel.mojo`) is device-covered by
`test_grouped_matmul_ragged_mxfp4.mojo`, including the total_rows and
per-worker-tile boundaries asserted below.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_grouped_gemv_mxfp4.mojo.test
"""

from std.math import ceildiv
from std.testing import assert_true
from std.sys import size_of
from max.gpu.host import DeviceBuffer, Dim
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    grouped_gemv_mxfp4_applies,
    grouped_gemv_mxfp4_dispatch,
)
from builtin_kernels.qaic.grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    _GROUPED_NUM_CORES,
)
from builtin_kernels.qaic.mxfp4 import (
    compress_fp16_d32_weights_tensor_to_mxfp4,
    get_compressed_tensor_size,
)
from qaic_max.target import NPU_ALL_THREADS
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)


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
# Per-expert B builder: raw [N, K] -> per-row-tile crouton -> CPU MXFP4
# compress each 32-row tile's FULL-K span -> concatenate into the fixed grid
# -> upload the compressed per-expert grid.
# ===----------------------------------------------------------------------=== #


def build_mxfp4_grouped_b[
    dtype: DType,
    N: Int,
    K: Int,
](
    ctx: DeviceContext,
    B_raw_h: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    num_experts: Int,
    num_cores: Int,
) raises -> DeviceBuffer[dtype]:
    """Builds the "mxfp4" per-expert fixed grid from host raw [E, N, K] B.

    The MXFP4 test counterpart of `test_grouped_matmul_ragged_mxfp6.mojo`'s
    `build_mxfp6_grouped_b`: `ceildiv(N, 32)` row-tiles, each the WHOLE K span
    chunked every 128 elements, compressed with the reference MXFP4 packer.
    N/K are comptime (`compress_fp16_d32_weights_tensor_to_mxfp4` requires
    comptime tile-shape parameters, mirroring the MXFP6 test's comptime-pinned
    M/K/N).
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

    # Pack each expert's raw [N, K] into row-tile-granularity crouton blocks
    # on device: kc=K (single k-tile spanning the whole K), nc=32 (one
    # row-tile at a time) -- the exact granularity the fixed grid compresses
    # independently.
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

    # CPU: MXFP4-compress each row-tile's full-K "D32 weights" mini-tensor
    # independently (N_D32=1 since nc=32 -> one 32-row group). Inlines
    # get_num_scales_per_k_d32(HMX_TILE, K)'s formula (min(N, 32) *
    # ceildiv(K, 32), N=HMX_TILE=32 here) as a comptime value --
    # `compress_fp16_d32_weights_tensor_to_mxfp4` needs a compile-time
    # parameter, not the runtime Int that function returns.
    comptime num_scales_per_k_d32 = HMX_TILE * ceildiv(K, HMX_TILE)
    var B_mxfp4_h = List(length=num_experts * per_expert_bytes, fill=UInt8(0))
    for e in range(num_experts):
        for t in range(num_row_tiles):
            compress_fp16_d32_weights_tensor_to_mxfp4[
                1, 1, K * HMX_TILE, num_scales_per_k_d32
            ](
                B_mxfp4_h.unsafe_ptr()
                .unsafe_offset(e * per_expert_bytes)
                .unsafe_offset(t * tile_bytes),
                (
                    B_crouton_h.unsafe_ptr()
                    .unsafe_offset(e * crouton_stride)
                    .unsafe_offset(t * K * HMX_TILE)
                ).unsafe_bitcast[Float16](),
            )

    var B_mxfp4_dev = ctx.enqueue_create_buffer[dtype](
        num_experts * per_expert_elems
    )
    # Host -> device copy: the raw-pointer 3-arg `enqueue_copy` overload is
    # device-to-device only, so the 2-arg (DeviceBuffer, host pointer) HtoD
    # overload is required here -- bitcast the host UInt8 buffer to the
    # DeviceBuffer's own dtype so the size (in elements) matches exactly.
    ctx.enqueue_copy(
        B_mxfp4_dev, B_mxfp4_h.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]()
    )
    ctx.synchronize()

    # The pack kernel reaches the device buffers through pointers that don't
    # keep them alive, and the host list's last use is an async copy; keep
    # them all alive past the sync.
    _ = B_mxfp4_h^
    _ = B_raw_dev^
    _ = B_crouton_dev^
    return B_mxfp4_dev^


# ===----------------------------------------------------------------------=== #
# Core correctness harness
# ===----------------------------------------------------------------------=== #


def run_grouped_gemv_mxfp4_correctness[
    K: Int, N: Int
](
    M_per_expert: List[Int],
    expert_id_list: List[Int],
    tol: Float32,
    label: String,
    weight_scale: Float64 = 0.1,
    act_scale: Float64 = 1.0,
) raises:
    """K/N are comptime (not runtime args): `build_mxfp4_grouped_b` needs them
    as compile-time parameters to feed
    `compress_fp16_d32_weights_tensor_to_mxfp4`.

    Every shape here must pass `grouped_gemv_mxfp4_applies` -- asserted up
    front, since there is no fallback dispatch in this test (the tiled path
    a decline would route to is `test_grouped_matmul_ragged_mxfp4.mojo`'s
    coverage).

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

    assert_true(
        grouped_gemv_mxfp4_applies(
            _GROUPED_NUM_CORES, num_total_experts, total_tokens, K, N
        ),
        label + ": shape should route through the grouped MXFP4 GEMV",
    )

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
        var B_mxfp4 = build_mxfp4_grouped_b[.float16, N=N, K=K](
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

        grouped_gemv_mxfp4_dispatch[num_cores=_GROUPED_NUM_CORES](
            ctx,
            C_dev.unsafe_ptr().as_unsafe_any_origin(),
            A_dev.unsafe_ptr().as_unsafe_any_origin(),
            B_mxfp4.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
            starts_dev.unsafe_ptr().as_unsafe_any_origin(),
            eids_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_total_experts,
            total_tokens,
            K,
            N,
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
            "[mxfp4] ->",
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

    assert_true(max_err <= tol, label + " [mxfp4]")


def run_minimax_mxfp4_check[
    K: Int, N: Int
](
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    tol: Float32,
    label: String,
    weight_scale: Float64 = 0.1,
    act_scale: Float64 = 1.0,
) raises:
    """The M3.1 128-slot routing convention: 4 of 128 slots active at decode,
    inactive slots carrying expert_id = -1 and a zero-length span."""
    var m_per_expert = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(128):
        m_per_expert.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_expert[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]
    run_grouped_gemv_mxfp4_correctness[K=K, N=N](
        m_per_expert,
        expert_id_list,
        tol,
        label,
        weight_scale=weight_scale,
        act_scale=act_scale,
    )


# ===----------------------------------------------------------------------=== #
# MiniMax-M3.1-Flash MoE projection shapes (TP=8, per SoC):
#   Gate/Up:  K=6144, N=384  (hidden_size -> moe_intermediate_size)
#   Down:     K=384,  N=6144 (moe_intermediate_size -> hidden_size)
# Tolerance is the MXFP6 test's `K * 0.01` scaled 4x for E2M1 (see the module
# docstring).
# ===----------------------------------------------------------------------=== #

comptime _GU_K: Int = 6144
comptime _GU_N: Int = 384
comptime _DN_K: Int = 384
comptime _DN_N: Int = 6144

comptime _GU_TOL: Float32 = 245.76  # _GU_K * 0.04
comptime _DN_TOL: Float32 = 15.36  # _DN_K * 0.04


def test_mxfp4_gemv_decode_gate_up() raises:
    """The batch-1 decode gate/up shape: 4 of 128 experts active, 1 routed row
    each, inactive slots interleaved."""
    assert_true(
        grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 128, 4, _GU_K, _GU_N),
        "decode gate/up shape should route through the GEMV",
    )
    run_minimax_mxfp4_check[K=_GU_K, N=_GU_N](
        active_positions=[3, 41, 77, 120],
        active_weight_ids=[0, 1, 2, 3],
        active_m=[1, 1, 1, 1],
        tol=_GU_TOL,
        label="mxfp4 gemv decode gate/up M=1 K=6144 N=384",
    )


def test_mxfp4_gemv_decode_down() raises:
    """The batch-1 decode down-projection shape: 192 row-tiles per active
    expert, so the flat (expert, row-tile) dealing runs widest here."""
    assert_true(
        grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 128, 4, _DN_K, _DN_N),
        "decode down shape should route through the GEMV",
    )
    run_minimax_mxfp4_check[K=_DN_K, N=_DN_N](
        active_positions=[3, 41, 77, 120],
        active_weight_ids=[0, 1, 2, 3],
        active_m=[1, 1, 1, 1],
        tol=_DN_TOL,
        label="mxfp4 gemv decode down M=1 K=384 N=6144",
    )


def test_mxfp4_gemv_small_batch_gate_up() raises:
    """M_e > 1 through the row loop: 2 and 3 routed rows in two experts'
    groups, with 126 inactive slots between them."""
    run_minimax_mxfp4_check[K=_GU_K, N=_GU_N](
        active_positions=[7, 90],
        active_weight_ids=[0, 1],
        active_m=[2, 3],
        tol=_GU_TOL,
        label="mxfp4 gemv small batch gate/up M_e=2,3 K=6144 N=384",
    )


def test_mxfp4_gemv_asymmetric_shape() raises:
    """K != N, expert_id != slot index, a K ragged past the last chunk
    (chunks_per_tile=1 covering a 128-wide padded span of K=96) and an N with
    a partial last row-tile (150 = 4x32 + 22) in one shape, on purpose -- a
    transposed operand at the dispatch call site would not pass this."""
    run_grouped_gemv_mxfp4_correctness[K=96, N=150](
        M_per_expert=[1, 0, 2, 0, 1],
        expert_id_list=[0, -1, 1, -1, 2],
        tol=3.84,  # K * 0.04
        label="mxfp4 gemv asymmetric K=96 N=150 experts=5 rows=4",
    )


# ===----------------------------------------------------------------------=== #
# Dispatch-gate coverage: the False side is predicate-only (the tiled path
# it declines to runs on device in test_grouped_matmul_ragged_mxfp4.mojo).
# ===----------------------------------------------------------------------=== #


def test_mxfp4_gemv_total_rows_boundary_falls_back() raises:
    """`total_rows` one past GROUPED_GEMV_SMALL_ROWS_MAX (16): the gate must
    decline."""
    assert_true(
        not grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 2, 17, 96, 150),
        "total_rows=17 should fall back to the tiled path",
    )


def test_mxfp4_gemv_tile_bound_falls_back() raises:
    """`total_rows` at its gated max and N large enough that the per-worker
    tile count still exceeds `_MAX_TILES_PER_WORKER`: 16 active experts x
    ceildiv(9600, 32) = 300 tiles each, over the 64-per-worker cap. A gate
    bounding on num_total_experts alone, or on total_rows alone, gets this
    shape wrong in opposite directions."""
    assert_true(
        not grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 128, 16, 64, 9600),
        (
            "N=9600 at total_rows=16 should exceed the tightened per-worker"
            " tile bound"
        ),
    )


def test_mxfp4_gemv_row_width_bound_falls_back() raises:
    """A K past the packed-descriptor fast path's 16-bit width field: the
    gate must decline, with every other bound satisfied."""
    assert_true(
        not grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 128, 8, 40000, 32),
        (
            "K*2 = 80000 should exceed the packed 2D descriptor's 16-bit width"
            " field"
        ),
    )


def test_mxfp4_gemv_vtcm_bound_falls_back() raises:
    """A K whose staged activation alone would overrun VTCM: the gate must
    decline on the footprint bound, with `total_rows` and the per-worker tile
    count both well inside theirs."""
    assert_true(
        not grouped_gemv_mxfp4_applies(_GROUPED_NUM_CORES, 128, 16, 400000, 32),
        "K=400000 at total_rows=16 should exceed the VTCM budget",
    )


# Weights scaled to span [4096, 8192) give most blocks a scale byte of 138,
# above the folded range's 128, taking the wide decode path (the same driver
# `test_matmul_mxfp6.mojo` uses). Small activations keep the outputs in fp16
# range; the tolerance is the E2M1 term scaled by the operand sizes.
comptime _WIDE_WEIGHT_SCALE: Float64 = 8192.0
comptime _WIDE_ACT_SCALE: Float64 = 1.0 / 1024.0
comptime _WIDE_GU_TOL: Float32 = _GU_TOL * Float32(
    _WIDE_WEIGHT_SCALE / 0.1 * _WIDE_ACT_SCALE
)


def test_mxfp4_wide_scales_gemv() raises:
    """Scale bytes above 128 (the `wide_chunk_scales` residual path) through
    the GEMV, with M_e > 1 and inactive slots for good measure."""
    run_grouped_gemv_mxfp4_correctness[K=_GU_K, N=_GU_N](
        M_per_expert=[3, 0, 1, 2, 0, 1],
        expert_id_list=[0, -1, 1, 2, -1, 3],
        tol=_WIDE_GU_TOL,
        label="mxfp4 wide scales gemv K=6144 N=384",
        weight_scale=_WIDE_WEIGHT_SCALE,
        act_scale=_WIDE_ACT_SCALE,
    )


def main() raises:
    test_mxfp4_gemv_decode_gate_up()
    test_mxfp4_gemv_decode_down()
    test_mxfp4_gemv_small_batch_gate_up()
    test_mxfp4_gemv_asymmetric_shape()
    test_mxfp4_gemv_total_rows_boundary_falls_back()
    test_mxfp4_gemv_tile_bound_falls_back()
    test_mxfp4_gemv_row_width_bound_falls_back()
    test_mxfp4_gemv_vtcm_bound_falls_back()
    test_mxfp4_wide_scales_gemv()
    print("All grouped MXFP4 GEMV correctness tests passed.")
