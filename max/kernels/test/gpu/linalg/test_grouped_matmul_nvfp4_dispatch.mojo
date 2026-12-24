# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Accuracy test for grouped_matmul_nvfp4_dispatch.

Tests the dispatch function that selects optimal kernel configuration based
on (N, K) shape. Verifies correctness against vendor_blas reference for:
- Dispatch-tuned shapes: N=4096,K=7168 and N=7168,K=2048, plus
  N=2048,K=4096, which decodes at the grouped decode stages
- Fallback path for unknown shapes: grouped decode stages for an even
  k-tile count, default decode stages for an odd one, auto stages
  otherwise
- Various active expert counts, token patterns, and -1 expert IDs
- Per-row input scales (`a_row_scales`) in every dispatch regime
"""
from std.math import align_up, ceildiv

import linalg.matmul.vendor.blas as vendor_blas
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel
from std.memory import Pointer
from internal_utils import assert_almost_equal
from std.testing import assert_equal, assert_false, assert_true
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d.dispatch import (
    DECODE_AVG_M,
    DECODE_DEFAULT_STAGES,
    DECODE_K_GROUP,
    DECODE_K_GROUP_STAGES,
    DECODE_WIDE_BN_AVG_M,
    SMALL_PREFILL_AVG_M,
    _decode_bn_for_tokens,
    _k_group,
    M_TILE_ROWS,
    _large_prefill_bn_for_tokens,
    _large_prefill_mma_bn,
    _tuned_stages,
    _wide_tile_fills,
)
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d import (
    grouped_matmul_nvfp4_dispatch,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.row_scales import (
    RealRowScales,
)
from std.random import random_float64, random_ui64, seed, rand
from layout import Coord, Idx, TileTensor, row_major
from linalg.fp4_utils import (
    SF_MN_GROUP_SIZE,
    SF_ATOM_M,
    SF_ATOM_K,
    NVFP4_SF_DTYPE,
    NVFP4_SF_VECTOR_SIZE,
    set_scale_factor,
)


def _test_dispatch[
    num_experts: Int,
    N: Int,
    K: Int,
    check_row_scales: Bool = False,
    pdl_level: PDLLevel = PDLLevel.ON,
](
    num_active_experts: Int,
    num_tokens_by_expert: List[Int],
    expert_ids: List[Int],
    ctx: DeviceContext,
) raises:
    """Test grouped_matmul_nvfp4_dispatch against vendor_blas reference.

    Follows the same reference-computation pattern as
    test_grouped_matmul_sm100_block_fp4.mojo but calls the dispatch function
    which selects all config parameters based on (N, K).

    `pdl_level` selects the kernel's PDL mode.

    With `check_row_scales`, also runs the dispatch with bf16 per-row input
    scales twice. Power-of-two scales commute with every rounding step, so
    that output must equal the unscaled output times the row scale exactly.
    Arbitrary scales are then checked against the vendor reference scaled
    per row on the host.
    """
    seed(1234)
    comptime a_type = DType.uint8
    comptime b_type = DType.uint8
    comptime c_type = DType.bfloat16
    comptime scales_dtype = NVFP4_SF_DTYPE
    comptime packed_K = K // 2
    comptime SF_VECTOR_SIZE = NVFP4_SF_VECTOR_SIZE
    comptime transpose_b = True

    var total_num_tokens = 0
    for i in range(len(num_tokens_by_expert)):
        total_num_tokens += num_tokens_by_expert[i]
    var M = total_num_tokens

    print(
        t"  N={N} K={K} M={M} experts={num_active_experts}/{num_experts}",
        sep="",
    )

    # --- Host allocations ---
    var a_shape = row_major(M, Idx[packed_K])
    var b_shape = row_major(Idx[num_experts], Idx[N], Idx[packed_K])
    var c_shape = row_major(M, Idx[N])

    var a_size = M * packed_K
    var b_size = num_experts * N * packed_K
    var c_size = M * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var a_host = TileTensor(a_host_ptr, a_shape)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var b_host = TileTensor(b_host_ptr, b_shape)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_host = TileTensor(c_host_ptr, c_shape)
    var c_host_ref_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_host_ref = TileTensor(c_host_ref_ptr, c_shape)

    # --- Device allocations ---
    var a_device = ctx.enqueue_create_buffer[a_type](a_size)
    var a_tensor = TileTensor(a_device, a_shape)
    var b_device = ctx.enqueue_create_buffer[b_type](b_size)
    var b_tensor = TileTensor(b_device, b_shape)
    var c_device = ctx.enqueue_create_buffer[c_type](c_size)
    var c_tensor = TileTensor(c_device, c_shape)
    var c_device_ref = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_tensor = TileTensor(c_device_ref, c_shape)

    var a_offsets_device = ctx.enqueue_create_buffer[.uint32](
        num_active_experts + 1
    )
    var a_offsets_tensor = TileTensor(
        a_offsets_device,
        row_major(num_active_experts + 1),
    )
    var a_scale_offsets_device = ctx.enqueue_create_buffer[.uint32](
        num_active_experts
    )
    var a_scale_offsets_tensor = TileTensor(
        a_scale_offsets_device,
        row_major(num_active_experts),
    )
    var expert_ids_device = ctx.enqueue_create_buffer[.int32](
        num_active_experts
    )
    var expert_ids_tensor = TileTensor(
        expert_ids_device,
        row_major(num_active_experts),
    )
    var expert_scales_device = ctx.enqueue_create_buffer[.float32](num_experts)

    # --- Offsets & expert IDs ---
    var a_offsets_host_ptr = ctx.enqueue_create_host_buffer[.uint32](
        num_active_experts + 1
    )
    var a_scale_offsets_ptr = ctx.enqueue_create_host_buffer[.uint32](
        num_active_experts
    )
    var expert_ids_host_ptr = ctx.enqueue_create_host_buffer[.int32](
        num_experts
    )
    var expert_scales_host_ptr = ctx.enqueue_create_host_buffer[.float32](
        num_experts
    )

    # Non-trivial expert scales: 1 + (i+1)/num_experts
    for i in range(num_experts):
        expert_scales_host_ptr[i] = 1.0 + Float32(i + 1) / Float32(num_experts)

    var a_scale_dim0 = 0
    a_offsets_host_ptr[0] = 0
    for i in range(num_active_experts):
        a_scale_offsets_ptr[i] = UInt32(
            a_scale_dim0
            - Int(a_offsets_host_ptr[i] // UInt32(SF_MN_GROUP_SIZE))
        )
        var local_m = num_tokens_by_expert[i]
        a_offsets_host_ptr[i + 1] = a_offsets_host_ptr[i] + UInt32(local_m)
        a_scale_dim0 += ceildiv(local_m, SF_MN_GROUP_SIZE)
        expert_ids_host_ptr[i] = Int32(expert_ids[i])

    # --- Scale factor dimensions ---
    comptime k_groups = ceildiv(K, SF_VECTOR_SIZE * SF_ATOM_K)
    comptime n_groups = ceildiv(N, SF_MN_GROUP_SIZE)

    var a_scales_shape = row_major(
        a_scale_dim0,
        Idx[k_groups],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var b_scales_shape = row_major(
        Idx[num_experts],
        Idx[n_groups],
        Idx[k_groups],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )

    var a_scales_total = a_scales_shape.product()
    var b_scales_total = b_scales_shape.product()

    var a_scales_host_ptr = ctx.enqueue_create_host_buffer[scales_dtype](
        a_scales_total
    )
    var a_scales_host = TileTensor(a_scales_host_ptr, a_scales_shape)
    var b_scales_host_ptr = ctx.enqueue_create_host_buffer[scales_dtype](
        b_scales_total
    )
    var b_scales_host = TileTensor(b_scales_host_ptr, b_scales_shape)

    var a_scales_device = ctx.enqueue_create_buffer[scales_dtype](
        a_scales_total
    )
    var a_scales_tensor = TileTensor(a_scales_device, a_scales_shape)
    var b_scales_device = ctx.enqueue_create_buffer[scales_dtype](
        b_scales_total
    )
    var b_scales_tensor = TileTensor(b_scales_device, b_scales_shape)

    # --- Initialize data ---
    rand(a_host.as_span(), min=0, max=255)
    rand(b_host.as_span(), min=0, max=255)

    var a_scales_tensor_host = TileTensor(a_scales_host_ptr, a_scales_shape)

    # Initialize a_scales to 0, then set valid regions to power-of-2 values
    for i in range(a_scales_host.num_elements()):
        a_scales_host._storage.unsafe_offset(i)[] = Scalar[scales_dtype](0.0)
    rand(b_scales_host.as_span())

    # Set a_scales for active expert regions
    for i in range(num_active_experts):
        var start = Int(a_offsets_host_ptr[i])
        var end = Int(a_offsets_host_ptr[i + 1])
        var local_m = end - start
        var actual_start = (
            start // SF_MN_GROUP_SIZE + Int(a_scale_offsets_ptr[i])
        ) * SF_MN_GROUP_SIZE
        var actual_end = actual_start + local_m
        for idx0 in range(actual_start, actual_end):
            for idx1 in range(
                0,
                align_up(K, SF_VECTOR_SIZE * SF_ATOM_K),
                SF_VECTOR_SIZE,
            ):
                if idx1 < K:
                    var scale_value = (
                        (1 << random_ui64(0, 2))
                        .cast[.float32]()
                        .cast[scales_dtype]()
                    )
                    set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                        a_scales_tensor_host, idx0, idx1, scale_value
                    )

    # Zero unused b_scales regions
    for e in range(num_experts):
        var expert_slice_size = (
            Int(b_scales_host.dim(1))
            * Int(b_scales_host.dim(2))
            * Int(b_scales_host.dim(3))
            * Int(b_scales_host.dim(4))
            * Int(b_scales_host.dim(5))
        )
        var b_scales_tensor_expert_slice = TileTensor(
            b_scales_host_ptr.unsafe_ptr().unsafe_offset(e * expert_slice_size),
            row_major(
                Idx[n_groups],
                Idx[k_groups],
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1]],
                Idx[SF_ATOM_K],
            ),
        )
        for idx0 in range(align_up(N, SF_MN_GROUP_SIZE)):
            for idx1 in range(
                0,
                align_up(K, SF_VECTOR_SIZE * SF_ATOM_K),
                SF_VECTOR_SIZE,
            ):
                if idx0 >= N or idx1 >= K:
                    set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                        b_scales_tensor_expert_slice,
                        idx0,
                        idx1,
                        Scalar[scales_dtype](0.0),
                    )

    # --- Copy to device ---
    ctx.enqueue_copy(a_device, a_host_ptr)
    ctx.enqueue_copy(b_device, b_host_ptr)
    ctx.enqueue_copy(a_offsets_device, a_offsets_host_ptr)
    ctx.enqueue_copy(a_scale_offsets_device, a_scale_offsets_ptr)
    ctx.enqueue_copy(expert_ids_device, expert_ids_host_ptr)
    ctx.enqueue_copy(a_scales_device, a_scales_host_ptr)
    ctx.enqueue_copy(b_scales_device, b_scales_host_ptr)
    ctx.enqueue_copy(expert_scales_device, expert_scales_host_ptr)

    # --- Build TileTensors (5D/6D scales need explicit row_major layout) ---
    var a_scales_tt = TileTensor(
        a_scales_device,
        row_major(
            Int64(a_scale_dim0),
            Idx[k_groups],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        ),
    )
    var b_scales_tt = TileTensor(
        b_scales_device,
        row_major(
            Idx[num_experts],
            Idx[n_groups],
            Idx[k_groups],
            Idx[SF_ATOM_M[0]],
            Idx[SF_ATOM_M[1]],
            Idx[SF_ATOM_K],
        ),
    )
    var expert_scales_tt = TileTensor(
        expert_scales_device,
        row_major(Int64(num_experts)),
    )

    # --- Call dispatch function (MOGG argument order) ---
    grouped_matmul_nvfp4_dispatch[transpose_b=transpose_b, pdl_level=pdl_level](
        c_tensor,
        a_tensor,
        b_tensor,
        a_scales_tt,
        b_scales_tt,
        a_offsets_tensor,
        a_scale_offsets_tensor,
        expert_ids_tensor,
        expert_scales_tt,
        num_active_experts,
        total_num_tokens,
        ctx,
    )
    ctx.synchronize()

    # --- Reference computation via vendor_blas (per-expert) ---

    for i in range(num_active_experts):
        var start = Int(a_offsets_host_ptr[i])
        var end = Int(a_offsets_host_ptr[i + 1])
        var expert_id = expert_ids_host_ptr[i]

        if expert_id < 0 or end - start == 0:
            continue

        var c_slice = TileTensor(
            c_ref_tensor.ptr_at_offset(Coord(start, 0)),
            row_major((end - start, Idx[N])),
        )

        var new_a_tensor = TileTensor(
            a_tensor.ptr_at_offset(Coord(start, 0)),
            row_major((end - start, Idx[packed_K])),
        )

        var new_b_tensor = TileTensor(
            b_tensor.ptr_at_offset(Coord(Int(expert_id), 0, 0)),
            row_major((Idx[N], Idx[packed_K])),
        )

        var new_b_scales_tensor = TileTensor(
            b_scales_tensor.ptr_at_offset(Coord(Int(expert_id), 0, 0, 0, 0, 0)),
            row_major(
                Idx[n_groups],
                Idx[k_groups],
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1]],
                Idx[SF_ATOM_K],
            ),
        )

        var a_scales_start = start // SF_MN_GROUP_SIZE + Int(
            a_scale_offsets_ptr[i]
        )
        var new_a_scales_tensor = TileTensor(
            a_scales_tensor.ptr_at_offset(Coord(a_scales_start, 0, 0, 0, 0)),
            row_major(
                ceildiv(end - start, SF_MN_GROUP_SIZE),
                Idx[k_groups],
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1]],
                Idx[SF_ATOM_K],
            ),
        )

        var expert_scale = expert_scales_host_ptr[Int(expert_id)]
        vendor_blas.matmul(
            ctx,
            c_slice,
            new_a_tensor,
            new_b_tensor,
            a_scales=new_a_scales_tensor,
            b_scales=new_b_scales_tensor,
            transpose_b=transpose_b,
            c_row_major=True,
            alpha=expert_scale,
        )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_device)
    ctx.enqueue_copy(c_host_ref_ptr, c_device_ref)
    ctx.synchronize()

    # Zero output regions for skipped experts (expert_id == -1 or 0 tokens)
    for i in range(num_active_experts):
        var start = Int(a_offsets_host_ptr[i])
        var end = Int(a_offsets_host_ptr[i + 1])
        if expert_ids_host_ptr[i] < 0 or end - start == 0:
            for j in range(start * N, end * N):
                c_host_ptr[j] = Scalar[c_type](0)
                c_host_ref_ptr[j] = Scalar[c_type](0)

    assert_almost_equal(
        c_host._storage,
        c_host_ref._storage,
        c_host.num_elements(),
        atol=1e-2,
        rtol=1e-2,
    )

    comptime if check_row_scales:
        var row_scales_host = ctx.enqueue_create_host_buffer[.bfloat16](M)
        var row_scales_device = ctx.enqueue_create_buffer[.bfloat16](M)
        var c_rs_host = ctx.enqueue_create_host_buffer[c_type](c_size)
        var c_expected = ctx.enqueue_create_host_buffer[c_type](c_size)
        var row_scales = RealRowScales(row_scales_device.unsafe_ptr().as_imm())
        comptime for pass_idx in range(2):
            comptime pow2 = pass_idx == 0
            for m in range(M):
                comptime if pow2:
                    row_scales_host[m] = (
                        (1 << random_ui64(0, 6)).cast[.float32]() / 8
                    ).cast[.bfloat16]()
                else:
                    row_scales_host[m] = random_float64(0.25, 4.0).cast[
                        .bfloat16
                    ]()
            ctx.enqueue_copy(row_scales_device, row_scales_host)
            grouped_matmul_nvfp4_dispatch[
                transpose_b=transpose_b,
                pdl_level=pdl_level,
                RowScalesT=type_of(row_scales),
            ](
                c_tensor,
                a_tensor,
                b_tensor,
                a_scales_tt,
                b_scales_tt,
                a_offsets_tensor,
                a_scale_offsets_tensor,
                expert_ids_tensor,
                expert_scales_tt,
                num_active_experts,
                total_num_tokens,
                ctx,
                a_row_scales=row_scales,
            )
            ctx.enqueue_copy(c_rs_host, c_device)
            ctx.synchronize()

            for i in range(num_active_experts):
                var start = Int(a_offsets_host_ptr[i])
                var end = Int(a_offsets_host_ptr[i + 1])
                var skip = expert_ids_host_ptr[i] < 0
                for m in range(start, end):
                    for n in range(N):
                        var idx = m * N + n
                        if skip:
                            c_rs_host[idx] = 0
                            c_expected[idx] = 0
                            continue
                        var base: Scalar[c_type]
                        comptime if pow2:
                            base = c_host_ptr[idx]
                        else:
                            base = c_host_ref_ptr[idx]
                        c_expected[idx] = (
                            base.cast[.float32]()
                            * row_scales_host[m].cast[.float32]()
                        ).cast[c_type]()

            comptime if pow2:
                var mismatches = 0
                for idx in range(c_size):
                    if c_rs_host[idx] != c_expected[idx]:
                        if mismatches < 8:
                            print(
                                t"    row-scale mismatch at row {idx // N} col"
                                t" {idx % N} : {c_rs_host[idx]} vs"
                                t" {c_expected[idx]}"
                            )
                        mismatches += 1
                if mismatches != 0:
                    raise Error(
                        String(mismatches, " power-of-two row-scale mismatches")
                    )
            else:
                assert_almost_equal(
                    c_rs_host.unsafe_ptr(),
                    c_expected.unsafe_ptr(),
                    c_size,
                    atol=5e-2,
                    rtol=2e-2,
                )
        print("    row scales PASSED")
        _ = row_scales_device^

    print("    PASSED")

    # --- Cleanup ---
    _ = a_device^
    _ = b_device^
    _ = c_device^
    _ = c_device_ref^
    _ = a_scales_device^
    _ = b_scales_device^
    _ = a_offsets_device^
    _ = a_scale_offsets_device^
    _ = expert_ids_device^
    _ = expert_scales_device^


def test_tuned_stages() raises:
    """Pins the stage lookup: tuned rows, the decode default, and auto."""
    # Decode groups k-tiles only when the group divides the k-tile count.
    assert_equal(_k_group[2688, DECODE_AVG_M](), 1)
    assert_equal(_k_group[7168, DECODE_AVG_M](), DECODE_K_GROUP)
    assert_equal(_k_group[7168, SMALL_PREFILL_AVG_M](), 1)
    assert_equal(_k_group[7168, -1](), 1)
    # An untuned decode shape with an odd k-tile count, and the decode rows
    # the grouped default replaced.
    assert_equal(
        _tuned_stages[1856, 2688, DECODE_AVG_M](),
        Optional(DECODE_DEFAULT_STAGES),
    )
    assert_equal(
        _tuned_stages[4096, 7168, DECODE_AVG_M](),
        DECODE_K_GROUP_STAGES,
    )
    assert_equal(
        _tuned_stages[7168, 2048, DECODE_AVG_M](),
        DECODE_K_GROUP_STAGES,
    )
    assert_equal(
        _tuned_stages[2048, 4096, DECODE_AVG_M](),
        DECODE_K_GROUP_STAGES,
    )
    # Tuned prefill rows, and auto stages for untuned prefill.
    assert_equal(_tuned_stages[4096, 7168, -1](), Optional(7))
    assert_false(Bool(_tuned_stages[1856, 2688, SMALL_PREFILL_AVG_M]()))
    assert_false(Bool(_tuned_stages[2048, 4096, -1]()))


def test_large_prefill_mma_bn() raises:
    """Pins the large-prefill N tile rule: wide only where it is legal and
    unmetered, and never for a shape whose pipeline depth was measured for the
    narrow tile."""
    # A shape with no measured stage row takes the wide tile above 64 rows an
    # expert, with or without the fused SwiGLU epilogue: that epilogue pays one
    # pipeline stage for the wider tile's C scratch, and still wins.
    assert_equal(_large_prefill_mma_bn[3072, 4096, False](), 256)
    assert_equal(_large_prefill_mma_bn[2304, 3072, False](), 256)
    assert_equal(_large_prefill_mma_bn[3072, 4096, True](), 256)
    assert_equal(_large_prefill_mma_bn[2304, 3072, True](), 256)
    # N must hold a whole number of 256-wide tiles.
    assert_equal(_large_prefill_mma_bn[1856, 2688, False](), 128)
    assert_equal(_large_prefill_mma_bn[2048 + 128, 4096, False](), 128)
    # A measured stage row keeps its narrow tile; its depth was ablated for
    # that tile's per-stage shared memory. The same holds for the fused
    # epilogue.
    assert_equal(_large_prefill_mma_bn[4096, 7168, False](), 128)
    assert_equal(_large_prefill_mma_bn[7168, 2048, False](), 128)
    assert_equal(_large_prefill_mma_bn[7168, 256, False](), 128)
    assert_equal(_large_prefill_mma_bn[4096, 7168, True](), 128)
    # A short K keeps the narrow tile: the wide tile's single accumulator
    # stage cannot hide its epilogue behind a three-k-tile mainloop (Mistral
    # Large 4 rank-local down). The long-K gate/up shape keeps the wide tile.
    assert_equal(_large_prefill_mma_bn[6144, 768, False](), 128)
    assert_equal(_large_prefill_mma_bn[1536, 6144, True](), 256)


def test_wide_tile_fills() raises:
    """Pins the fill test: the wide tile needs M tiles that are mostly live rows.

    The narrow tile's cost tracks rows and the wide tile's tracks tiles, so they
    cross where the last M tile is about a third full. Measured rows an expert:
    the wide tile wins at 256, 448, 512, 640 and 683 and loses at 341 and 384.
    """
    # Zero padding takes the wide tile, whatever the multiple.
    assert_true(_wide_tile_fills(256))
    assert_true(_wide_tile_fills(512))
    # A last tile two thirds empty does not.
    assert_false(_wide_tile_fills(341))
    assert_false(_wide_tile_fills(384))
    # A last tile a quarter empty does.
    assert_true(_wide_tile_fills(448))
    assert_true(_wide_tile_fills(640))
    assert_true(_wide_tile_fills(683))
    # Degenerate counts keep the narrow tile rather than divide by zero.
    assert_false(_wide_tile_fills(0))
    assert_false(_wide_tile_fills(1))
    assert_true(_wide_tile_fills(M_TILE_ROWS))


def test_large_prefill_tile() raises:
    """Pins the tile the dispatch launches for one large-prefill batch.

    The fill rule is a runtime quantity, so this asserts the combined
    legality-and-fill helper with the same `(total_m, num_active_experts)` the
    dispatch passes, not just the legality rule.
    """
    # 448 rows an expert leaves a 64-row tail in the last 256-row M tile, so
    # the dispatch launches the wide tile there.
    assert_equal(
        _large_prefill_bn_for_tokens[2304, 3072, False](6 * 448, 6), 256
    )
    # 96 rows leaves a 160-row tail; the same shape falls back to 128.
    assert_equal(
        _large_prefill_bn_for_tokens[2304, 3072, False](6 * 96, 6), 128
    )
    # A shape with a measured stage row stays at 128 even when its fill is
    # wide enough.
    assert_equal(
        _large_prefill_bn_for_tokens[4096, 7168, False](6 * 448, 6), 128
    )
    # No active expert floors to one rather than dividing by zero.
    assert_equal(_large_prefill_bn_for_tokens[2304, 3072, False](448, 0), 256)


def test_decode_tile() raises:
    """Pins the decode tile: the 16-wide tile starts above six rows an expert.

    The top of the decode band has several tokens per expert, so an 8-wide tile
    walks each weight tile more than once. The dispatch calls this helper with
    the same `(total_m, num_active_experts)` the test passes, so the test pins
    the tile the launch uses.
    """
    # At the threshold and below the tile stays 8 wide, down to one row an
    # expert.
    assert_equal(_decode_bn_for_tokens(8 * DECODE_WIDE_BN_AVG_M, 8), 8)
    assert_equal(_decode_bn_for_tokens(8, 8), 8)
    assert_equal(_decode_bn_for_tokens(1, 1), 8)
    # One row more than the threshold, and the whole top of the band.
    assert_equal(_decode_bn_for_tokens(8 * DECODE_WIDE_BN_AVG_M + 1, 8), 16)
    assert_equal(_decode_bn_for_tokens(8 * DECODE_AVG_M, 8), 16)
    # 128 active experts: four rows each stays narrow, seven goes wide.
    assert_equal(_decode_bn_for_tokens(4 * 128, 128), 8)
    assert_equal(_decode_bn_for_tokens(7 * 128, 128), 16)
    # No active expert reads as an empty batch, not a division.
    assert_equal(_decode_bn_for_tokens(0, 0), 8)


def main() raises:
    test_tuned_stages()
    test_decode_tile()
    test_wide_tile_fills()
    test_large_prefill_mma_bn()
    test_large_prefill_tile()
    with DeviceContext() as ctx:
        # ============================================================
        # 1. Dispatch-tuned shape: N=4096, K=7168 (DeepSeek V3 up-proj)
        #    Should select stages=6 automatically
        # ============================================================
        print("=== Tuned shape: N=4096, K=7168 (auto stages=6) ===")

        # 1a: Multiple experts, various token counts
        print("  1a: 4 experts, mixed token counts")
        _test_dispatch[6, 4096, 7168](
            4,
            [128, 256, 512, 1024],
            [0, 3, 2, 4],
            ctx,
        )

        # 1b: Small token counts (MoE decode regime)
        print("  1b: 4 experts, very small tokens (2 each)")
        _test_dispatch[6, 4096, 7168, True](
            4,
            [2, 2, 2, 2],
            [0, 1, 2, 3],
            ctx,
        )

        # 1c: Single expert
        print("  1c: 1 active expert")
        _test_dispatch[6, 4096, 7168](
            1,
            [64],
            [3],
            ctx,
        )

        # 1d: Unaligned token counts
        print("  1d: unaligned tokens")
        _test_dispatch[6, 4096, 7168, True](
            3,
            [65, 129, 257],
            [2, 0, 1],
            ctx,
        )

        # 1e: -1 expert IDs (inactive experts skipped by kernel)
        print("  1e: -1 expert IDs")
        _test_dispatch[6, 4096, 7168, True](
            3,
            [128, 256, 512],
            [-1, 0, 2],
            ctx,
        )

        # ============================================================
        # 2. Dispatch-tuned shape: N=7168, K=2048 (DeepSeek V3 down-proj)
        #    Should select stages=4 automatically
        # ============================================================
        print("\n=== Tuned shape: N=7168, K=2048 (auto stages=4) ===")

        # 2a: Multiple experts
        print("  2a: 4 experts, mixed tokens")
        _test_dispatch[6, 7168, 2048](
            4,
            [128, 256, 512, 1024],
            [0, 3, 2, 4],
            ctx,
        )

        # 2b: Small tokens
        print("  2b: small tokens")
        _test_dispatch[6, 7168, 2048](
            4,
            [2, 2, 2, 2],
            [0, 1, 2, 3],
            ctx,
        )

        # 2c: Single expert, unaligned
        print("  2c: single expert, unaligned")
        _test_dispatch[6, 7168, 2048](
            1,
            [129],
            [3],
            ctx,
        )

        # 2d: -1 expert IDs mixed with valid
        print("  2d: -1 expert IDs mixed")
        _test_dispatch[6, 7168, 2048](
            4,
            [0, 3, 1, 2],
            [-1, 2, -1, 0],
            ctx,
        )

        # ============================================================
        # 3. Fallback path (unknown shapes: auto stages, default decode stages)
        # ============================================================
        print(
            "\n=== Fallback: unknown shapes (auto stages, default decode"
            " stages) ==="
        )

        # 3a: Standard shape, no dispatch match
        print("  3a: N=2048, K=1024 (auto)")
        _test_dispatch[6, 2048, 1024](
            4,
            [512, 1000, 2000, 3000],
            [0, 3, 2, 4],
            ctx,
        )

        # 3b: Unaligned tokens
        print("  3b: N=2048, K=1024, unaligned tokens")
        _test_dispatch[4, 2048, 1024](
            3,
            [64 + 1, 1024 + 3, 128 * 3 + 2],
            [2, 0, 1],
            ctx,
        )

        # 3c: Small tokens
        print("  3c: N=2048, K=1024, small tokens")
        _test_dispatch[4, 2048, 1024](
            3,
            [31, 97, 63],
            [2, 0, 1],
            ctx,
        )

        # 3d: Very small MoE-like
        print("  3d: N=2048, K=1024, very small tokens")
        _test_dispatch[6, 2048, 1024](
            4,
            [0, 1, 2, 3],
            [0, 3, 2, 4],
            ctx,
        )

        # 3e: Decode shape without a tuned row (default decode stages), with
        # N not a multiple of the 128-row tile and an odd K-iteration count.
        print("  3e: N=1856, K=2688, decode (default stages)")
        _test_dispatch[8, 1856, 2688](
            4,
            [3, 1, 5, 2],
            [0, 3, 5, 7],
            ctx,
        )

        # ============================================================
        # 4. Expert activity sweep (1-8 active, important regime)
        # ============================================================
        print("\n=== Expert activity sweep (1-8 active) ===")

        # Use tuned shape to exercise dispatch path
        print("  4a: 1 active expert")
        _test_dispatch[8, 4096, 7168](
            1,
            [64],
            [5],
            ctx,
        )

        print("  4b: 2 active experts")
        _test_dispatch[8, 4096, 7168](
            2,
            [64, 128],
            [5, 2],
            ctx,
        )

        print("  4c: 4 active experts")
        _test_dispatch[8, 4096, 7168](
            4,
            [64, 128, 32, 96],
            [5, 2, 7, 0],
            ctx,
        )

        print("  4d: 8 active experts")
        _test_dispatch[8, 4096, 7168](
            8,
            [32, 64, 48, 96, 16, 80, 64, 128],
            [0, 1, 2, 3, 4, 5, 6, 7],
            ctx,
        )

        # ============================================================
        # 5. Edge cases
        # ============================================================
        print("\n=== Edge cases ===")

        # 5a: All -1 expert IDs (no work)
        print("  5a: all -1 expert IDs")
        _test_dispatch[4, 2048, 1024](
            3,
            [128, 256, 512],
            [-1, -1, -1],
            ctx,
        )

        # 5b: Zero tokens for some experts
        print("  5b: zero tokens mixed")
        _test_dispatch[6, 2048, 1024](
            4,
            [0, 256, 0, 512],
            [0, 1, 2, 3],
            ctx,
        )

        # 5c: Mixed -1 IDs and zero tokens on tuned shape
        print("  5c: -1 IDs + zero tokens on tuned shape")
        _test_dispatch[6, 4096, 7168, True](
            4,
            [0, 64, 128, 0],
            [-1, 2, 4, -1],
            ctx,
        )

        # 5d: Just-off-alignment tokens on tuned shape
        print("  5d: just-off-alignment on N=7168,K=2048")
        _test_dispatch[6, 7168, 2048](
            4,
            [127, 257, 513, 1025],
            [0, 3, 2, 4],
            ctx,
        )

        # ============================================================
        # 6. Prefill path (estimated_total_m >= num_active_experts * 8)
        #    Uses mma_bn=128, cta_group=2 via _dispatch_prefill
        # ============================================================
        print(
            "\n=== Prefill path (estimated_total_m >= num_active_experts *"
            " 8) ==="
        )

        # 6a: Tuned shape, moderate tokens
        print("  6a: N=4096, K=7168, 4 experts, 128 tok each")
        _test_dispatch[6, 4096, 7168](
            4,
            [128, 128, 128, 128],
            [0, 1, 2, 3],
            ctx,
        )

        # 6b: Tuned shape, larger tokens (prefill regime)
        print("  6b: N=4096, K=7168, 4 experts, 256 tok each")
        _test_dispatch[6, 4096, 7168](
            4,
            [256, 256, 256, 256],
            [0, 1, 2, 3],
            ctx,
        )

        # 6c: Down-proj shape
        print("  6c: N=7168, K=2048, 4 experts, mixed tokens")
        _test_dispatch[6, 7168, 2048](
            4,
            [128, 256, 192, 96],
            [0, 3, 2, 4],
            ctx,
        )

        # 6d: Unaligned tokens on prefill path
        print("  6d: N=4096, K=7168, unaligned tokens")
        _test_dispatch[6, 4096, 7168, True](
            3,
            [129, 257, 193],
            [2, 0, 1],
            ctx,
        )

        # 6e: Single expert, large M
        print("  6e: N=7168, K=2048, 1 expert, 512 tokens")
        _test_dispatch[6, 7168, 2048](
            1,
            [512],
            [3],
            ctx,
        )

        # 6f: Mixed -1 IDs on prefill path
        print("  6f: N=4096, K=7168, -1 IDs mixed")
        _test_dispatch[6, 4096, 7168](
            4,
            [128, 256, 128, 256],
            [-1, 2, -1, 4],
            ctx,
        )

        # 6g: Many experts (Kimi K2.5 like)
        print("  6g: N=4096, K=7168, 8 experts, 96 tok each")
        _test_dispatch[8, 4096, 7168](
            8,
            [96, 96, 96, 96, 96, 96, 96, 96],
            [0, 1, 2, 3, 4, 5, 6, 7],
            ctx,
        )

        # 6h: Fallback shape on prefill path
        print("  6h: N=2048, K=1024, fallback prefill")
        _test_dispatch[4, 2048, 1024](
            3,
            [256, 128, 192],
            [2, 0, 1],
            ctx,
        )

        # ============================================================
        # 7. cp.async SFB path: group_size < 128 (SF_MN_GROUP_SIZE)
        #    When tokens_per_expert < 128 for an expert, the SfbTMALoad
        #    warp uses cp.async instead of TMA to avoid wasting BW on
        #    OOB zero-fill in full 128-row SF atoms.
        # ============================================================
        print("\n=== cp.async SFB: small group_size < 128 ===")

        # 7a: All experts have very small groups (cp.async for all)
        print("  7a: N=4096, K=7168, all tiny groups")
        _test_dispatch[6, 4096, 7168](
            4,
            [1, 2, 3, 4],
            [0, 1, 2, 3],
            ctx,
        )

        # 7b: Mixed cp.async and TMA within one launch
        print("  7b: N=4096, K=7168, mixed cp.async(4,1) + TMA(256,200)")
        _test_dispatch[6, 4096, 7168](
            4,
            [4, 256, 1, 200],
            [0, 1, 2, 3],
            ctx,
        )

        # 7c: Boundary: gs=127 (cp.async) and gs=128 (TMA)
        print("  7c: N=4096, K=7168, boundary 127/128")
        _test_dispatch[6, 4096, 7168](
            4,
            [127, 128, 64, 256],
            [0, 1, 2, 3],
            ctx,
        )

        # 7d: Same tests on down-proj shape
        print("  7d: N=7168, K=2048, mixed small/large")
        _test_dispatch[6, 7168, 2048](
            4,
            [8, 512, 16, 300],
            [0, 3, 2, 4],
            ctx,
        )

        # 7e: Single expert, single token
        print("  7e: N=4096, K=7168, 1 expert, 1 token")
        _test_dispatch[6, 4096, 7168](
            1,
            [1],
            [3],
            ctx,
        )

        # 7f: Many experts, all small (Kimi K2.5 decode-like)
        print("  7f: N=4096, K=7168, 8 experts, 1 tok each")
        _test_dispatch[8, 4096, 7168](
            8,
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7],
            ctx,
        )

        # ============================================================
        # 8. Kimi K2.5 TP=8 shapes
        #    N=512, K=7168 (gate+up, TP-sharded on N)
        #    N=7168, K=256 (down-proj, TP-sharded on K)
        # ============================================================
        print("\n=== Kimi K2.5 TP=8: N=512, K=7168 (gate+up) ===")

        # 8a: Decode regime (avg_m = 1): 9 experts at 1 tok each
        print("  8a: N=512, K=7168, decode 9 experts @ 1 tok")
        _test_dispatch[9, 512, 7168](
            9,
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            ctx,
        )

        # 8b: Decode with -1 masking (id<0 experts skipped by kernel)
        print("  8b: N=512, K=7168, decode with -1 IDs mixed")
        _test_dispatch[8, 512, 7168, True](
            8,
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, -1, 2, -1, 4, -1, 6, -1],
            ctx,
        )

        # 8c: Decode b8 pattern: shared (8 tok) + 8 routed (1 tok each)
        print("  8c: N=512, K=7168, decode shared + 8 routed")
        _test_dispatch[9, 512, 7168](
            9,
            [8, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            ctx,
        )

        # 8d: Small prefill regime (8 < avg_m <= 64): 8 experts @ 40 tok
        print("  8d: N=512, K=7168, small prefill 8 experts @ 40 tok")
        _test_dispatch[8, 512, 7168, True](
            8,
            [40, 40, 40, 40, 40, 40, 40, 40],
            [0, 1, 2, 3, 4, 5, 6, 7],
            ctx,
        )

        # 8e: Large prefill regime (avg_m > 64): 4 experts @ 128 tok
        print("  8e: N=512, K=7168, large prefill 4 experts @ 128 tok")
        _test_dispatch[4, 512, 7168](
            4,
            [128, 128, 128, 128],
            [0, 1, 2, 3],
            ctx,
        )

        print("\n=== Kimi K2.5 TP=8: N=7168, K=256 (down-proj) ===")

        # 8f: Decode regime: 9 experts at 1 tok each
        print("  8f: N=7168, K=256, decode 9 experts @ 1 tok")
        _test_dispatch[9, 7168, 256](
            9,
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            ctx,
        )

        # 8g: Decode with -1 masking
        print("  8g: N=7168, K=256, decode with -1 IDs mixed")
        _test_dispatch[8, 7168, 256](
            8,
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, -1, 2, -1, 4, -1, 6, -1],
            ctx,
        )

        # 8h: Decode b8 pattern: shared + 8 routed
        print("  8h: N=7168, K=256, decode shared + 8 routed")
        _test_dispatch[9, 7168, 256](
            9,
            [8, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            ctx,
        )

        # 8i: Small prefill: 8 experts @ 40 tok
        print("  8i: N=7168, K=256, small prefill 8 experts @ 40 tok")
        _test_dispatch[8, 7168, 256](
            8,
            [40, 40, 40, 40, 40, 40, 40, 40],
            [0, 1, 2, 3, 4, 5, 6, 7],
            ctx,
        )

        # 8j: Large prefill: 4 experts @ 128 tok
        print("  8j: N=7168, K=256, large prefill 4 experts @ 128 tok")
        _test_dispatch[4, 7168, 256](
            4,
            [128, 128, 128, 128],
            [0, 1, 2, 3],
            ctx,
        )

        # ============================================================
        # 9. Inkling-Small gate+up shape
        #    N=2048, K=4096 decodes at the default decode stages
        #    (mma_bn=8, cta_group=1). The prefill case below is the
        #    first time the shape reaches the auto-maximizer, which is
        #    what it exists to pin.
        # ============================================================
        print("\n=== Inkling-Small gate+up: N=2048, K=4096 ===")

        # 9a: Decode regime: 9 experts at 1 tok each
        print("  9a: N=2048, K=4096, decode 9 experts @ 1 tok")
        _test_dispatch[9, 2048, 4096](
            9,
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            ctx,
        )

        # 9b: Large prefill: falls through to auto stages
        print("  9b: N=2048, K=4096, large prefill 4 experts @ 128 tok")
        _test_dispatch[4, 2048, 4096](
            4,
            [128, 128, 128, 128],
            [0, 1, 2, 3],
            ctx,
        )

        # 9c: The wide large-prefill N tile (256): 448 rows an expert leaves a
        # 64-row tail in the last 256-row M tile, inside the fill bound, so the
        # dispatch launches the wide tile. Nine N tiles of 256, one expert
        # skipped by id. Assert the tile here so a later fill change cannot
        # silently drop this coverage.
        var case_9c_tile = _large_prefill_bn_for_tokens[2304, 3072, False](
            6 * 448, 6
        )
        assert_equal(case_9c_tile, 256)
        print(
            "  9c: N=2304, K=3072, large prefill 6 experts @ 448 tok, tile=",
            case_9c_tile,
        )
        _test_dispatch[6, 2304, 3072](
            6,
            [448, 448, 448, 448, 448, 448],
            [0, 2, -1, 1, 3, 4],
            ctx,
        )

        # ============================================================
        # 10. Per-row input scales: prime and ragged token counts in each
        #     regime. The regime is picked at runtime, so one shape covers
        #     every row-scale epilogue. The N=512, K=7168 cases above cover
        #     the dispatch's separate launch path.
        # ============================================================
        print("\n=== Row scales: prime token counts ===")

        print("  10a: N=4096, K=7168, decode primes")
        _test_dispatch[6, 4096, 7168, True](
            4,
            [3, 7, 1, 5],
            [2, 0, 5, 1],
            ctx,
        )

        print("  10b: N=4096, K=7168, decode ragged, 6 experts")
        _test_dispatch[6, 4096, 7168, True](
            6,
            [5, 3, 1, 7, 2, 11],
            [0, 1, 2, 3, 4, 5],
            ctx,
        )

        print("  10c: N=4096, K=7168, small prefill primes")
        _test_dispatch[6, 4096, 7168, True](
            3,
            [31, 97, 61],
            [3, 0, 1],
            ctx,
        )

        print("  10d: N=4096, K=7168, large prefill primes with -1 IDs")
        _test_dispatch[6, 4096, 7168, True](
            5,
            [97, 13, 211, 5, 131],
            [3, 0, -1, 1, 4],
            ctx,
        )

        print("  10e: N=4096, K=7168, large prefill primes")
        _test_dispatch[6, 4096, 7168, True](
            3,
            [131, 257, 61],
            [5, 2, 4],
            ctx,
        )

        # ============================================================
        # 11. The OVERLAP_AT_BEGINNING level takes the same fence as ON
        # ============================================================
        print("\n=== PDL overlap at beginning ===")

        comptime early = PDLLevel.OVERLAP_AT_BEGINNING
        print("  11a: decode")
        _test_dispatch[4, 2048, 1024, False, early](
            3,
            [2, 7, 1],
            [3, 0, 1],
            ctx,
        )

        print("  11b: all -1 expert IDs")
        _test_dispatch[4, 2048, 1024, False, early](
            3,
            [128, 256, 512],
            [-1, -1, -1],
            ctx,
        )

        print("\n========================================")
        print("ALL DISPATCH TESTS PASSED!")
        print("========================================")
