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
"""Test _matmul_gpu dispatch paths on AMD GPUs.

Exercises the full dispatch logic in __init__.mojo for FP8 and BF16,
validating against vendor BLAS with random data and relative tolerance.
Covers the same shapes as test_ping_pong_shapes.mojo but goes through
the production dispatch path instead of calling ping_pong_matmul directly.
"""

from std.math import isfinite
from std.sys import get_defined_bool
from std.sys.info import _accelerator_arch

import linalg.matmul.vendor.blas as vendor_blas
from max.gpu import WARP_SIZE
from max.gpu.host import DeviceContext, HostBuffer
from layout import (
    Coord,
    Idx,
    TileTensor,
    row_major,
)
from layout._fillers import random
from linalg.gemv import _amd_small_m_gemv_route
from linalg.utils_gpu import MatmulConfig
from linalg.matmul.gpu import (
    _amd_bm16_small_m_block_n,
    _amd_k31_decode_warpk_tile,
    _amd_k31_merged_entry_f32_tile,
    _amd_k31_narrow_k,
    _amd_k31_small_m_tile,
    _amdgpu_get_mma_shape,
    _matmul_gpu,
    multistage_gemm,
)

from std.testing import assert_true


def test_dispatch_dynamic_m[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](
    ctx: DeviceContext, m: Int, data_min: Float64 = 0.0, data_max: Float64 = 1.0
) raises:
    """Test _matmul_gpu dispatch with runtime M, validated against vendor BLAS.
    """
    comptime b_type = a_type

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    var a_host = TileTensor(a_host_ptr, row_major(m, Idx[K]))
    random(a_host, Scalar[a_type](data_min), Scalar[a_type](data_max))

    var b_host = TileTensor(b_host_ptr, row_major[N, K]())
    random(b_host, Scalar[b_type](data_min), Scalar[b_type](data_max))

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    _matmul_gpu[
        use_tensor_core=True,
        transpose_b=True,
    ](c_tensor, a_tensor, b_tensor, ctx)

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    var rtol = Float32(0.01)
    var atol = Float32(1.0)
    var errors = 0
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)

    for i in range(c_size):
        var actual = c_host_ptr[i].cast[.float32]()
        var expected = c_ref_host_ptr[i].cast[.float32]()
        assert_true(isfinite(actual) and isfinite(expected))
        var abs_err = abs(actual - expected)
        var ref_mag = max(abs(expected), Float32(1.0))
        var rel_err = abs_err / ref_mag
        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if abs_err > atol and rel_err > rtol:
            errors += 1

    print(
        t"  M= {m}  errors= {errors} / {c_size}  max_abs= {max_abs_err} "
        t" max_rel= {max_rel_err}"
    )

    assert_true(errors == 0, msg=String("FAILED:", errors, "errors"))

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_fp32_narrow[
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int, expect_gemv: Bool) raises:
    """Tests the fp32 N<16 dispatch band (the KDA beta 12x7168 shape) with
    signed data against a naive host reference, and asserts the arm the
    dispatcher routes to at this M.
    """
    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[.float32](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[.float32](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[.float32](c_size)

    var a_host = TileTensor(a_host_ptr, a_shape)
    random(a_host, -1.0, 1.0)
    var b_host = TileTensor(b_host_ptr, b_shape)
    random(b_host, -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[.float32](a_size)
    var b_dev = ctx.enqueue_create_buffer[.float32](b_size)
    var c_dev = ctx.enqueue_create_buffer[.float32](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)

    var route = _amd_small_m_gemv_route[.float32, .float32, .float32, N, K](m)
    assert_true(
        route[0] == expect_gemv,
        msg=String(
            "wrong dispatch arm at M=",
            m,
            ": small-m gemv=",
            route[0],
        ),
    )

    _matmul_gpu[
        use_tensor_core=True,
        transpose_b=True,
    ](c_tensor, a_tensor, b_tensor, ctx)

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.synchronize()

    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    ctx.synchronize()

    comptime f32_roundoff = 1.1920928955078125e-7
    comptime reference_error_factor = 4.0
    var errors = 0
    var max_err = Float64(0)
    for i in range(m):
        for j in range(N):
            var acc = Float64(0)
            var sum_abs = Float64(0)
            for kk in range(K):
                var product = (
                    a_host_ptr[i * K + kk].cast[.float64]()
                    * b_host_ptr[j * K + kk].cast[.float64]()
                )
                acc += product
                sum_abs += abs(product)
            var error = abs(c_host_ptr[i * N + j].cast[.float64]() - acc)
            if error > max_err:
                max_err = error
            if (
                error
                > reference_error_factor * Float64(K) * f32_roundoff * sum_abs
            ):
                errors += 1

    print(
        t"  M= {m}  gemv= {route[0]}  errors= {errors} / {c_size}  max_err="
        t" {max_err}"
    )
    assert_true(errors == 0, msg=String("FAILED:", errors, "errors"))


def count_vendor_blas_mismatches[
    c_type: DType,
](
    actual: HostBuffer[c_type],
    reference: HostBuffer[c_type],
    num_elems: Int,
    rtol: Float32,
    atol: Float32,
    mut max_abs_err: Float32,
    mut max_rel_err: Float32,
) raises -> Int:
    """Counts the elements of `actual` that differ from `reference` by more
    than both `atol` and `rtol`, and records the worst-case errors.

    `rel_err` divides by `max(|expected|, 1)`, so a near-zero reference is
    judged on the absolute tolerance alone.
    """
    var errors = 0
    max_abs_err = 0.0
    max_rel_err = 0.0

    for i in range(num_elems):
        var got = actual[i].cast[.float32]()
        var expected = reference[i].cast[.float32]()
        assert_true(isfinite(got) and isfinite(expected))
        var abs_err = abs(got - expected)
        var ref_mag = max(abs(expected), Float32(1.0))
        var rel_err = abs_err / ref_mag
        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if abs_err > atol and rel_err > rtol:
            errors += 1
    return errors


def check_matches_vendor_blas[
    c_type: DType,
](
    actual: HostBuffer[c_type],
    reference: HostBuffer[c_type],
    num_elems: Int,
    arm_label: String,
    rtol: Float32 = 0.01,
    atol: Float32 = 1.0,
) raises:
    """Asserts `actual` matches the vendor BLAS `reference` within `rtol` and
    `atol` and prints both worst-case errors, with `arm_label` naming the arm
    under test.
    """
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)
    var errors = count_vendor_blas_mismatches(
        actual, reference, num_elems, rtol, atol, max_abs_err, max_rel_err
    )

    print(
        t"  {arm_label}  errors= {errors} / {num_elems}  max_abs="
        t" {max_abs_err}  max_rel= {max_rel_err}"
    )

    assert_true(errors == 0, msg=String(t"FAILED: {errors} errors"))


def test_fp8_one_warp_wide_k_tile[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int) raises:
    """Checks the partial-M tail of a one-warp fp8 tile with `BK = 256`.

    `AMDMatmul._refuse_one_warp_wide_k` exempts fp8, so this launches the
    exact one-warp config (block = warp = (16, 32, 256), one warp-k
    partition) and compares against vendor BLAS.
    """
    comptime b_type = a_type
    comptime config = MatmulConfig[a_type, b_type, c_type, True](
        block_tile_shape=(16, 32, 256),
        warp_tile_shape=(16, 32, 256),
        mma_shape=_amdgpu_get_mma_shape[a_type, True](),
        num_pipeline_stages=1,
        num_warp_k_partitions=1,
    )

    # The exemption only matters while the tile is one warp wide.
    comptime assert (
        config.num_threads() == WARP_SIZE
    ), "the fp8 exemption test must launch exactly one warp"

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    multistage_gemm[transpose_b=True, config=config](
        c_tensor, a_tensor, b_tensor, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    check_matches_vendor_blas(
        c_host_ptr,
        c_ref_host_ptr,
        c_size,
        String(t"M={m}  fp8 one-warp tile 16x32x256"),
    )

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_narrow_k_route[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int, expect_arm: Bool) raises:
    """Tests one narrow-K arm point: asserts the routing table, then runs the
    shape through the dispatcher and compares against vendor BLAS.

    The table is the whole of the decision, so `expect_arm` is the assertion
    that keeps the route firing: the arm dispatches only where
    `_amd_k31_narrow_k` says so, and deleting the arm from the dispatcher (or
    widening the band without measuring the new cells) shows up here as a
    shape that should have taken the measured tile and does not, or the
    reverse.
    """
    comptime b_type = a_type

    var routed = _amd_k31_narrow_k[c_type, a_type, b_type, N, K](m)
    assert_true(
        routed == expect_arm,
        msg=String(
            "wrong narrow-K route at N=",
            N,
            " K=",
            K,
            " M=",
            m,
            ": got ",
            routed,
            " expected ",
            expect_arm,
        ),
    )

    # Only the admitted cell runs the GEMM: the rejection cells exist to pin
    # the band's edges, and re-running the same shape through vendor BLAS for
    # each edge costs more than it proves.
    if not expect_arm:
        return

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    check_matches_vendor_blas(
        c_host_ptr,
        c_ref_host_ptr,
        c_size,
        String("M= ", m, "  narrow-K routed"),
    )

    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_bm16_band[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int, expect_block_n: Int) raises:
    """Tests one small-M bf16 band point: asserts the band table, asserts
    the delivered launch count (so deleting the dispatch arm while keeping
    the table fails), then checks numerics against vendor BLAS on signed
    random data (partial M tiles included).
    """
    comptime b_type = a_type

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    var block_n = _amd_bm16_small_m_block_n[c_type, a_type, b_type, N, K](m)
    assert_true(
        block_n == expect_block_n,
        msg=String("wrong BM16 band arm at M=", m, ": block_n=", block_n),
    )

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    var rtol = Float32(0.01)
    var atol = Float32(1.0)
    var errors = 0
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)

    for i in range(c_size):
        var actual = c_host_ptr[i].cast[.float32]()
        var expected = c_ref_host_ptr[i].cast[.float32]()
        assert_true(isfinite(actual) and isfinite(expected))
        var abs_err = abs(actual - expected)
        var ref_mag = max(abs(expected), Float32(1.0))
        var rel_err = abs_err / ref_mag
        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if abs_err > atol and rel_err > rtol:
            errors += 1

    print(
        t"  M= {m}  block_n= {block_n} "
        t" errors= {errors} / {c_size}  max_abs= {max_abs_err}  "
        t" max_rel= {max_rel_err}"
    )

    assert_true(errors == 0, msg=String("FAILED:", errors, "errors"))

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_bm16_bias_epilogue[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int, blas_ref: Bool = False) raises:
    """Checks the compute epilogue through the BM16 band arm: computes
    out = acc + bias[n] and compares against the plain dispatch output
    plus the same bias (the plain arm is BLAS-checked by the band test).

    With `blas_ref` the reference is vendor BLAS plus the bias, compared
    within the BLAS tolerance, for cells where the plain dispatch takes the
    same arm as the epilogue launch and would only check the arm against
    itself.
    """
    comptime b_type = a_type

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var bias_host_ptr = ctx.enqueue_create_host_buffer[c_type](N)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)
    random(TileTensor(bias_host_ptr, row_major(N)), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var bias_dev = ctx.enqueue_create_buffer[c_type](N)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(bias_dev, bias_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape).as_imm()
    var b_tensor = TileTensor(b_dev, b_shape).as_imm()
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)
    # `var` capture, not `imm`: a `{imm ...}`-captured TileTensor faults the
    # kernel at the bias load (the closure's device pointer arrives unusable);
    # the `{var ...}` capture is the idiom every working epilogue closure in
    # this tree uses (`bench_matmul`, the OOB tests below).
    var bias_tensor = TileTensor(bias_dev, row_major(N))

    @inline(.always)
    def add_bias[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var bias_tensor} -> SIMD[
        dtype, width
    ]:
        comptime assert idx.rank == 2, "the matmul epilogue contract is rank 2"
        var bias = bias_tensor.load[width=width, alignment=1]((Int(idx[1]),))
        return val + rebind[SIMD[dtype, width]](bias)

    if blas_ref:
        vendor_blas.matmul(
            ctx,
            c_ref_tensor,
            a_tensor,
            b_tensor,
            c_row_major=True,
            transpose_b=True,
        )
    else:
        _matmul_gpu[use_tensor_core=True, transpose_b=True](
            c_ref_tensor, a_tensor, b_tensor, ctx
        )
    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, add_bias, ctx
    )

    ctx.synchronize()
    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    if blas_ref:
        for i in range(c_size):
            c_ref_host_ptr[i] = c_ref_host_ptr[i] + bias_host_ptr[i % N]
        check_matches_vendor_blas(
            c_host_ptr,
            c_ref_host_ptr,
            c_size,
            String(t"bias-epilogue vs BLAS M={m}"),
        )
        ctx.synchronize()
        _ = a_dev^
        _ = b_dev^
        _ = bias_dev^
        _ = c_dev^
        _ = c_ref_dev^
        ctx.synchronize()
        return

    var errors = 0
    for row in range(m):
        for col in range(N):
            var expected = c_ref_host_ptr[row * N + col] + bias_host_ptr[col]
            if c_host_ptr[row * N + col] != expected:
                errors += 1
                if errors <= 5:
                    print(
                        t"  BIAS MISMATCH [ {row} , {col} ]: got"
                        t" {c_host_ptr[row * N + col]} expected {expected}"
                    )
    print(t"  bias-epilogue M= {m}  errors= {errors} / {c_size}")
    assert_true(errors == 0, msg=String("BIAS EPILOGUE FAILED:", errors))

    _ = a_dev^
    _ = b_dev^
    _ = bias_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_k31_tile[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](
    ctx: DeviceContext,
    m: Int,
    expect_code: Int,
    expect_warpk: Bool = False,
) raises:
    """Tests one K3.1 decode band point: asserts the measured-tile table,
    then checks numerics against vendor BLAS on signed random data (partial
    M tiles included).

    The table is the whole of the change, so a wrong code here means the
    dispatcher launches a different arm than the one that was measured;
    `expect_code == 0` is the "auto-scored arm, unchanged" assertion that
    keeps every other shape off the band. `expect_warpk` is the same
    assertion for `_amd_k31_decode_warpk_tile`, whose route is checked
    before the table above.
    """
    comptime b_type = a_type

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    var tile_code = _amd_k31_small_m_tile[c_type, a_type, b_type, N, K](m)
    assert_true(
        tile_code == expect_code,
        msg=String("wrong K3.1 band arm at M=", m, ": code=", tile_code),
    )
    var warpk_tile = _amd_k31_decode_warpk_tile[c_type, a_type, b_type, N, K](m)
    assert_true(
        warpk_tile == expect_warpk,
        msg=String(t"wrong K3.1 decode warp-K tile at M={m}: {warpk_tile}"),
    )

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    check_matches_vendor_blas(
        c_host_ptr,
        c_ref_host_ptr,
        c_size,
        String("M= ", m, "  code= ", tile_code),
    )

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_dispatch_compute_fn[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int) raises:
    """Checks that the compute-closure `_matmul_gpu` stores exactly the
    closure applied to what the plain dispatch stores, at the closure's
    index."""
    comptime b_type = a_type
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](m * K)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](N * K)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    random(TileTensor(a_host_ptr, row_major(m, Idx[K])))
    random(TileTensor(b_host_ptr, row_major[N, K]()))

    var a_dev = ctx.enqueue_create_buffer[a_type](m * K)
    var b_dev = ctx.enqueue_create_buffer[b_type](N * K)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)
    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_memset(c_dev, 0)
    ctx.enqueue_memset(c_ref_dev, 0)

    var a_tensor = TileTensor(a_dev, row_major(m, Idx[K])).as_imm()
    var b_tensor = TileTensor(b_dev, row_major(Idx[N], Idx[K])).as_imm()
    var c_tensor = TileTensor(c_dev, row_major(m, Idx[N]))
    var c_ref_tensor = TileTensor(c_ref_dev, row_major(m, Idx[N]))

    var scale: Int = 2

    def scale_odd_rows_negated[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var scale} -> SIMD[dtype, width]:
        comptime assert idx.rank == 2, "the matmul epilogue contract is rank 2"
        var row_scale = -scale if Int(idx[0]) % 2 == 1 else scale
        return val * SIMD[dtype, width](row_scale)

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_ref_tensor, a_tensor, b_tensor, ctx
    )
    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, scale_odd_rows_negated, ctx
    )

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    var errors = 0
    for i in range(c_size):
        var row_scale = -2 if (i // N) % 2 == 1 else 2
        var expected = c_ref_host_ptr[i] * Scalar[c_type](row_scale)
        if c_host_ptr[i] != expected:
            errors += 1
            if errors <= 5:
                print(
                    t"  MISMATCH [ {i // N} , {i % N} ]: got"
                    t" {c_host_ptr[i]} expected {expected}"
                )
    print(t"  compute_fn M= {m}  N= {N}  K= {K}  errors= {errors}")
    assert_true(errors == 0, msg=String("COMPUTE_FN FAILED:", errors))


def test_oob_diagnostic[
    a_type: DType,
    c_type: DType,
    M: Int,
    N: Int,
    K: Int,
    alloc_M: Int,
](ctx: DeviceContext) raises:
    """Detect OOB reads/writes along M by using oversized buffers with sentinels.

    Allocates buffers padded along M only (N-dimension padding is tested via
    the epilogue test since C's stride=N prevents correct N-padding detection).
    - A: [alloc_M, K] with poison in rows [M, alloc_M)
    - C: [alloc_M, N] with sentinel in rows [M, alloc_M)
    The kernel sees [M, N, K] but the allocations extend past M.
    """
    comptime assert alloc_M > M, "alloc_M must be larger than M"
    comptime assert alloc_M % 256 == 0, "alloc_M should be 256-aligned"

    comptime b_type = a_type
    comptime sentinel = Float32(-999.0)
    comptime poison = Float32(99.0)

    var a_alloc_size = alloc_M * K
    var b_size = N * K
    var c_alloc_size = alloc_M * N
    var c_valid_size = M * N

    # Host allocations (oversized for A and C)
    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_alloc_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_alloc_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_valid_size)

    # Initialize A: random for rows [0, M), poison for rows [M, alloc_M)
    var a_host = TileTensor(a_host_ptr, row_major[alloc_M, K]())
    random(a_host)
    for i in range(M * K, alloc_M * K):
        a_host_ptr[i] = Scalar[a_type](poison)

    # Initialize B: random
    var b_host = TileTensor(b_host_ptr, row_major[N, K]())
    random(b_host)

    # Initialize C: kernel writes the full valid region [0, M); sentinel out
    # the trailing rows [M, alloc_M) to detect OOB writes.
    for i in range(c_valid_size, c_alloc_size):
        c_host_ptr[i] = Scalar[c_type](sentinel)

    # Device allocations
    var a_dev = ctx.enqueue_create_buffer[a_type](a_alloc_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_alloc_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_valid_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    # TileTensors: kernel sees [M, N/K] but backed by larger allocation
    var a_tensor = TileTensor(a_dev, row_major(Idx[M], Idx[K]))
    var b_tensor = TileTensor(b_dev, row_major(Idx[N], Idx[K]))
    var c_tensor = TileTensor(c_dev, row_major(Idx[M], Idx[N]))
    var c_ref_tensor = TileTensor(c_ref_dev, row_major(Idx[M], Idx[N]))

    # Run kernel under test
    _matmul_gpu[
        use_tensor_core=True,
        transpose_b=True,
    ](c_tensor, a_tensor, b_tensor, ctx)

    # Reference
    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    # Copy back full C (including sentinel region) and reference
    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    # --- Check 1: sentinel region (rows M..alloc_M) should be untouched ---
    var oob_writes = 0
    for i in range(c_valid_size, c_alloc_size):
        var val = c_host_ptr[i].cast[.float32]()
        if val != sentinel:
            oob_writes += 1
            if oob_writes <= 5:
                var row, col = divmod(i, N)
                print(
                    t"  OOB WRITE [ {row} , {col} ]: expected sentinel"
                    t" {sentinel} got {val}"
                )
    if oob_writes > 5:
        print("  ... and", oob_writes - 5, "more OOB writes")

    # --- Check 2: valid region (rows 0..M) should match reference ---
    var rtol = Float32(0.01)
    var atol = Float32(1.0)
    var accuracy_errors = 0
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)

    for i in range(c_valid_size):
        var actual = c_host_ptr[i].cast[.float32]()
        var expected = c_ref_host_ptr[i].cast[.float32]()
        assert_true(isfinite(actual) and isfinite(expected))
        var abs_err = abs(actual - expected)
        var ref_mag = max(abs(expected), Float32(1.0))
        var rel_err = abs_err / ref_mag

        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err

        if abs_err > atol and rel_err > rtol:
            accuracy_errors += 1
            if accuracy_errors <= 5:
                var row, col = divmod(i, N)
                print(
                    t"  ACCURACY [ {row} , {col} ]: got {actual} expected"
                    t" {expected} abs= {abs_err} rel= {rel_err}"
                )
    if accuracy_errors > 5:
        print("  ... and", accuracy_errors - 5, "more accuracy errors")

    print(
        t"\n    oob_writes= {oob_writes} / {c_alloc_size - c_valid_size} "
        t" accuracy_errors= {accuracy_errors} / {c_valid_size}  max_abs="
        t" {max_abs_err}  max_rel= {max_rel_err}"
    )

    assert_true(
        oob_writes == 0,
        msg=String("OOB WRITES DETECTED:", oob_writes, "elements corrupted"),
    )
    assert_true(
        accuracy_errors == 0,
        msg=String(
            "ACCURACY FAILED:", accuracy_errors, "errors (poison read?)"
        ),
    )

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_oob_epilogue[
    a_type: DType,
    c_type: DType,
    M: Int,
    N: Int,
    K: Int,
    alloc_M: Int,
    alloc_N: Int = N,
](ctx: DeviceContext) raises:
    """Detect OOB writes through the epilogue lambda path along M and/or N.

    The epilogue writes to a separate output buffer using global (m, n)
    coordinates. The output buffer is [alloc_M, alloc_N] filled with sentinel,
    so any write outside the valid [M, N] region is detectable regardless of
    the kernel's C tensor stride.
    """
    comptime assert alloc_M >= M, "alloc_M must be >= M"
    comptime assert alloc_N >= N, "alloc_N must be >= N"
    comptime assert (
        alloc_M > M or alloc_N > N
    ), "at least one dimension must be padded"

    comptime b_type = a_type
    comptime sentinel = Float32(-999.0)
    comptime poison = Float32(99.0)

    var a_alloc_size = alloc_M * K
    var b_alloc_size = alloc_N * K
    var c_size = M * N
    var out_alloc_size = alloc_M * alloc_N

    # Host allocations
    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_alloc_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_alloc_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    # Output: sentinel everywhere — epilogue should only write [0..M, 0..N].
    var out_host_ptr = ctx.enqueue_create_host_buffer[c_type](out_alloc_size)
    for i in range(out_alloc_size):
        out_host_ptr[i] = Scalar[c_type](sentinel)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    # A: random for [0, M), poison for [M, alloc_M)
    var a_host = TileTensor(a_host_ptr, row_major[alloc_M, K]())
    random(a_host)

    for i in range(M * K, alloc_M * K):
        a_host_ptr[i] = Scalar[a_type](poison)

    # B: random for [0, N), poison for [N, alloc_N) (transpose_b layout)
    var b_host = TileTensor(b_host_ptr, row_major[alloc_N, K]())

    random(b_host)

    for i in range(N * K, alloc_N * K):
        b_host_ptr[i] = Scalar[b_type](poison)

    # Device allocations
    var a_dev = ctx.enqueue_create_buffer[a_type](a_alloc_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_alloc_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var out_dev = ctx.enqueue_create_buffer[c_type](out_alloc_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(out_dev, out_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    # TileTensors: kernel sees [M, N, K]
    var a_tensor = TileTensor(a_dev, row_major(Idx[M], Idx[K]))
    var b_tensor = TileTensor(b_dev, row_major(Idx[N], Idx[K]))
    var c_tensor = TileTensor(c_dev, row_major(Idx[M], Idx[N]))
    var c_ref_tensor = TileTensor(c_ref_dev, row_major(Idx[M], Idx[N]))

    # Output buffer: [alloc_M, alloc_N] so OOB writes in both dims are visible
    var out_tensor = TileTensor(
        out_dev.unsafe_ptr(),
        row_major(Idx[alloc_M], Idx[alloc_N]),
    )

    # Epilogue writes to out_tensor using global (m, n) coordinates
    @inline(.always)
    def epilogue_fn[
        _dtype: DType,
        width: SIMDLength,
        *,
        alignment: Int,
    ](idx: Coord, val: SIMD[_dtype, width]) {var out_tensor}:
        comptime assert idx.rank == 2, "the matmul epilogue contract is rank 2"
        comptime assert idx.flat_rank == out_tensor.flat_rank
        out_tensor.store[alignment=alignment](
            idx, rebind[SIMD[c_type, width]](val)
        )

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, epilogue_fn, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(out_host_ptr, out_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    # --- Check 1: sentinel region [alloc_M, alloc_N] outside [M, N] ---
    var oob_writes = 0
    for row in range(alloc_M):
        for col in range(alloc_N):
            if row < M and col < N:
                continue
            var val = out_host_ptr[row * alloc_N + col].cast[.float32]()
            if val != sentinel:
                oob_writes += 1
                if oob_writes <= 5:
                    print(
                        t"  OOB WRITE [ {row} , {col} ]: expected sentinel"
                        t" {sentinel} got {val}"
                    )
    if oob_writes > 5:
        print("  ... and", oob_writes - 5, "more OOB writes")

    # --- Check 2: valid region [0..M, 0..N] matches reference ---
    var rtol = Float32(0.01)
    var atol = Float32(1.0)
    var accuracy_errors = 0
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)

    for row in range(M):
        for col in range(N):
            var actual = out_host_ptr[row * alloc_N + col].cast[.float32]()
            var expected = c_ref_host_ptr[row * N + col].cast[.float32]()
            assert_true(isfinite(actual) and isfinite(expected))
            var abs_err = abs(actual - expected)
            var ref_mag = max(abs(expected), Float32(1.0))
            var rel_err = abs_err / ref_mag

            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if rel_err > max_rel_err:
                max_rel_err = rel_err

            if abs_err > atol and rel_err > rtol:
                accuracy_errors += 1
                if accuracy_errors <= 5:
                    print(
                        t"  ACCURACY [ {row} , {col} ]: got {actual} expected"
                        t" {expected} abs= {abs_err} rel= {rel_err}"
                    )
    if accuracy_errors > 5:
        print("  ... and", accuracy_errors - 5, "more accuracy errors")

    var sentinel_count = alloc_M * alloc_N - M * N
    print(
        t"\n    oob_writes= {oob_writes} / {sentinel_count}  accuracy_errors="
        t" {accuracy_errors} / {c_size}  max_abs= {max_abs_err}  max_rel="
        t" {max_rel_err}"
    )

    assert_true(
        oob_writes == 0,
        msg=String("EPILOGUE OOB WRITES:", oob_writes, "elements corrupted"),
    )
    assert_true(
        accuracy_errors == 0,
        msg=String("EPILOGUE ACCURACY FAILED:", accuracy_errors, "errors"),
    )

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = out_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def test_oob_epilogue_dynamic_m[
    a_type: DType,
    c_type: DType,
    N: Int,
    K: Int,
](ctx: DeviceContext, m: Int) raises:
    """OOB epilogue test with runtime M dimension.

    N and K are comptime (required by the kernel), M is runtime.
    Allocates with padding above M for OOB detection.
    """
    comptime b_type = a_type
    # -999 rounds to -1000 in bf16; use an exactly representable sentinel.
    comptime sentinel = Float32(-992.0 if c_type == .bfloat16 else -999.0)
    comptime poison = Float32(99.0)

    # Pad M up to next multiple of 256 + 256 buffer
    var alloc_m = ((m + 255) // 256 + 1) * 256

    var a_alloc_size = alloc_m * K
    var b_size = N * K
    var c_size = m * N
    var out_alloc_size = alloc_m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_alloc_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    # Output: sentinel everywhere — epilogue should only write [0..M, 0..N].
    var out_host_ptr = ctx.enqueue_create_host_buffer[c_type](out_alloc_size)
    for i in range(out_alloc_size):
        out_host_ptr[i] = Scalar[c_type](sentinel)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    # A: random for [0, M), poison for [M, alloc_m)
    var a_host = TileTensor(a_host_ptr, row_major(alloc_m, Idx[K]))
    random(a_host)

    for i in range(m * K, alloc_m * K):
        a_host_ptr[i] = Scalar[a_type](poison)

    # B: random
    var b_host = TileTensor(b_host_ptr, row_major[N, K]())
    random(b_host)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_alloc_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var out_dev = ctx.enqueue_create_buffer[c_type](out_alloc_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(out_dev, out_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    # Dynamic M: TileTensors with runtime M dimension
    var a_tensor = TileTensor(a_dev, row_major(m, Idx[K]))
    var b_tensor = TileTensor(b_dev, row_major(Idx[N], Idx[K]))
    var c_tensor = TileTensor(c_dev, row_major(m, Idx[N]))
    var c_ref_tensor = TileTensor(c_ref_dev, row_major(m, Idx[N]))

    var out_tensor = TileTensor(
        out_dev.unsafe_ptr(), row_major(alloc_m, Idx[N])
    )

    @inline(.always)
    def epilogue_fn[
        _dtype: DType,
        width: SIMDLength,
        *,
        alignment: Int,
    ](idx: Coord, val: SIMD[_dtype, width]) {var out_tensor}:
        comptime assert idx.rank == 2, "the matmul epilogue contract is rank 2"
        comptime assert idx.flat_rank == out_tensor.flat_rank
        out_tensor.store[alignment=alignment](
            idx, rebind[SIMD[c_type, width]](val)
        )

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, epilogue_fn, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(out_host_ptr, out_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    # Check OOB writes
    var oob_writes = 0
    for i in range(c_size, out_alloc_size):
        var val = out_host_ptr[i].cast[.float32]()
        if val != sentinel:
            oob_writes += 1
            if oob_writes <= 3:
                print(
                    t"  OOB [ {i // N} , {i % N} ]: sentinel {sentinel} got"
                    t" {val}"
                )

    # Check accuracy
    var rtol = Float32(0.01)
    var atol = Float32(1.0)
    var accuracy_errors = 0
    var max_abs_err = Float32(0.0)
    var max_rel_err = Float32(0.0)

    for i in range(c_size):
        var actual = out_host_ptr[i].cast[.float32]()
        var expected = c_ref_host_ptr[i].cast[.float32]()
        assert_true(isfinite(actual) and isfinite(expected))
        var abs_err = abs(actual - expected)
        var ref_mag = max(abs(expected), Float32(1.0))
        var rel_err = abs_err / ref_mag
        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if abs_err > atol and rel_err > rtol:
            accuracy_errors += 1

    print(
        t"  M= {m}  oob= {oob_writes}  acc_err= {accuracy_errors} / {c_size} "
        t" max_abs= {max_abs_err}  max_rel= {max_rel_err}"
    )

    assert_true(oob_writes == 0, msg=String("OOB:", oob_writes))
    assert_true(accuracy_errors == 0, msg=String("ACC:", accuracy_errors))

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = out_dev^
    _ = c_ref_dev^
    ctx.synchronize()


# Tolerances for the fp32-output merged entry. Observed worst error against
# vendor BLAS is fp32 accumulation order only; bf16 rounding is ~2^-9 relative.
comptime fp32_rtol = Float32(5e-4)
comptime fp32_atol = Float32(5e-3)


def test_dispatch_merged_entry_f32(
    ctx: DeviceContext, m: Int, expect_code: Int
) raises:
    """Tests the K3.1 merged MoE entry fp32 band at (N=6016, K=7168).

    Asserts the measured-table code first (a wrong code means the dispatcher
    launches an arm that was never measured), then runs the production
    dispatch and checks it against vendor BLAS.
    """
    comptime a_type = DType.bfloat16
    comptime b_type = DType.bfloat16
    comptime c_type = DType.float32
    comptime N = 6016
    comptime K = 7168

    var a_shape = row_major(m, Idx[K])
    var b_shape = row_major(Idx[N], Idx[K])
    var c_shape = row_major(m, Idx[N])

    var a_size = m * K
    var b_size = N * K
    var c_size = m * N

    var a_host_ptr = ctx.enqueue_create_host_buffer[a_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[b_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)
    var c_ref_host_ptr = ctx.enqueue_create_host_buffer[c_type](c_size)

    random(TileTensor(a_host_ptr, a_shape), -1.0, 1.0)
    random(TileTensor(b_host_ptr, b_shape), -1.0, 1.0)

    var a_dev = ctx.enqueue_create_buffer[a_type](a_size)
    var b_dev = ctx.enqueue_create_buffer[b_type](b_size)
    var c_dev = ctx.enqueue_create_buffer[c_type](c_size)
    var c_ref_dev = ctx.enqueue_create_buffer[c_type](c_size)

    ctx.enqueue_copy(a_dev, a_host_ptr)
    ctx.enqueue_copy(b_dev, b_host_ptr)
    ctx.enqueue_copy(c_dev, c_host_ptr)
    ctx.enqueue_copy(c_ref_dev, c_ref_host_ptr)

    var a_tensor = TileTensor(a_dev, a_shape)
    var b_tensor = TileTensor(b_dev, b_shape)
    var c_tensor = TileTensor(c_dev, c_shape)
    var c_ref_tensor = TileTensor(c_ref_dev, c_shape)

    var tile_code = _amd_k31_merged_entry_f32_tile[
        c_type, a_type, b_type, N, K
    ](m)
    assert_true(
        tile_code == expect_code,
        msg=String(
            t"wrong merged-entry fp32 band arm at M={m}: code={tile_code}"
        ),
    )

    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        c_tensor, a_tensor, b_tensor, ctx
    )

    vendor_blas.matmul(
        ctx,
        c_ref_tensor,
        a_tensor,
        b_tensor,
        c_row_major=True,
        transpose_b=True,
    )

    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_dev)
    ctx.enqueue_copy(c_ref_host_ptr, c_ref_dev)
    ctx.synchronize()

    # fp32 output must match vendor BLAS at fp32 accumulation error, far
    # inside bf16 rounding. The bound is only meaningful if rounding the
    # reference to bf16 would break it, so check that first.
    var rounded = ctx.enqueue_create_host_buffer[c_type](c_size)
    for i in range(c_size):
        rounded[i] = c_ref_host_ptr[i].cast[.bfloat16]().cast[c_type]()
    var rounded_abs = Float32(0.0)
    var rounded_rel = Float32(0.0)
    var rounded_errors = count_vendor_blas_mismatches(
        rounded,
        c_ref_host_ptr,
        c_size,
        fp32_rtol,
        fp32_atol,
        rounded_abs,
        rounded_rel,
    )
    assert_true(
        rounded_errors > 0,
        msg="the fp32 bound passes bf16-rounded output, so it cannot test fp32",
    )

    check_matches_vendor_blas(
        c_host_ptr,
        c_ref_host_ptr,
        c_size,
        String(t"M={m}  code={tile_code}"),
        fp32_rtol,
        fp32_atol,
    )

    ctx.synchronize()
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    _ = c_ref_dev^
    ctx.synchronize()


def check_merged_entry_f32_table() raises:
    """The merged-entry fp32 band is pinned to the measured (N, K) family,
    the measured M cells, the fp32 output and bf16 inputs."""
    comptime gfx950 = _accelerator_arch() == "amdgpu:gfx950"
    var checked = 0

    comptime for nk in [
        (6016, 7168),
        (6016, 6144),
        (5120, 7168),
        (6016, 8192),
        (8192, 7168),
    ]:
        comptime for m in [1, 3, 4, 6, 16, 17, 24]:
            comptime expect = (
                1 if (
                    gfx950 and nk[0] == 6016 and nk[1] == 7168 and 4 <= m <= 16
                ) else 0
            )
            var code = _amd_k31_merged_entry_f32_tile[
                .float32, .bfloat16, .bfloat16, nk[0], nk[1]
            ](m)
            assert_true(
                code == expect,
                msg=String(
                    t"wrong merged-entry fp32 band at N={nk[0]} K={nk[1]}"
                    t" M={m}: code={code}"
                ),
            )
            checked += 1

    # A bf16 output keeps the default arm: the BM16 band owns that shape, and
    # a non-bf16 `a_type` is a different kernel family entirely.
    comptime for c in [DType.bfloat16, DType.float16]:
        var code = _amd_k31_merged_entry_f32_tile[
            c, .bfloat16, .bfloat16, 6016, 7168
        ](6)
        assert_true(
            code == 0,
            msg=String(t"merged-entry fp32 band fired for c_type={c}"),
        )
        checked += 1

    print(t"  merged-entry fp32 band table: {checked} cells")


def main() raises:
    with DeviceContext() as ctx:
        print("Testing _matmul_gpu AMD dispatch paths")
        print("=" * 60)

        # K3.1's merged MoE entry (N=6016, K=7168, fp32 out): the measured
        # band table first, then the dispatch itself against vendor BLAS
        # below the band (M=3), at both measured cells (M=6, 16), and past
        # the upper edge (M=17).
        check_merged_entry_f32_table()
        test_dispatch_merged_entry_f32(ctx, 3, 0)
        # The tile is gfx950-only: other AMD targets keep the default arm.
        comptime merged_code = (
            1 if _accelerator_arch() == "amdgpu:gfx950" else 0
        )
        test_dispatch_merged_entry_f32(ctx, 6, merged_code)
        test_dispatch_merged_entry_f32(ctx, 16, merged_code)
        test_dispatch_merged_entry_f32(ctx, 17, 0)

        var router_m: List[Int] = [1, 2, 3, 4, 5, 8, 13, 16, 17, 32, 48, 64]
        for m in router_m:
            test_dispatch_dynamic_m[.float32, .float32, 288, 4096](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 256, 6144](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 128, 6144](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 24, 16384](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 32, 4096](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 64, 2048](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 576, 2048](ctx, m)
            test_dispatch_dynamic_m[.float32, .float32, 580, 2048](ctx, m)
            # N=896 stays on tiled GEMM for M>1, including cache-resident weights.
            test_dispatch_dynamic_m[.float32, .float32, 896, 7168](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 32, 2880](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 128, 2816](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 128, 4096](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 256, 6144](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 288, 4096](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 384, 7168](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 576, 2048](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 576, 7168](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .float32, 288, 4096](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 2048, 2048](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 6144, 4096](ctx, m)
            # GLM-5.3-Flash's KDA beta and fused input projections (TP4).
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 16, 4096](ctx, m)
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 6416, 4096](ctx, m)

        # fp32 12x7168 (the KDA beta projection): gfx950 routes 2 <= M <= 64
        # to the single-launch static-K small-M GEMV (rpb2 through M=32,
        # rpb4 above); every other AMD target and M >= 65 keep the tiled
        # GEMM arms: skinny-deep split-K(16) + reduce through M=32, the
        # auto-tuned single launch above.
        comptime gfx950 = _accelerator_arch() == "amdgpu:gfx950"
        var kda_beta_m: List[Int] = [1, 2, 4, 8, 16, 17, 24, 32, 33, 48, 64, 65]
        for m in kda_beta_m:
            test_dispatch_fp32_narrow[12, 7168](ctx, m, gfx950 and 2 <= m <= 64)

        # gfx950 static-K tier cells: every tier's band edges
        # and the partial row blocks the rpb arms create, signed data
        # against vendor BLAS, both output dtypes the band admits.
        # bf16 N in [64, 128] reaches M=64.
        var tier_m: List[Int] = [3, 5, 7, 17, 23, 33, 63]
        for m in tier_m:
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 128, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .float32, 128, 7168](
                ctx, m, -1.0, 1.0
            )
        # bf16 N in (128, 576] keeps the existing M <= 16 band: partial row
        # blocks at M <= 16 stay covered; M past 16 keeps the tiled GEMM
        # (the static-K extension there measured slower warm).
        var mid_band_m: List[Int] = [3, 5, 7]
        for m in mid_band_m:
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 576, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .float32, 576, 7168](
                ctx, m, -1.0, 1.0
            )
        # bf16 N in (576, 2048] reaches M=8.
        var wide_tier_m: List[Int] = [3, 5, 7, 8]
        for m in wide_tier_m:
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 1536, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .float32, 1536, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 2048, 4096](
                ctx, m, -1.0, 1.0
            )
        # bf16 N past 2048 admits M=2 only.
        test_dispatch_dynamic_m[.bfloat16, .bfloat16, 3584, 7168](
            ctx, 2, -1.0, 1.0
        )
        test_dispatch_dynamic_m[.bfloat16, .bfloat16, 4608, 7168](
            ctx, 2, -1.0, 1.0
        )
        test_dispatch_dynamic_m[.bfloat16, .float32, 4608, 7168](
            ctx, 2, -1.0, 1.0
        )

        # The narrow-K bf16 MoE-exit projection (N=7168, K=1216, 92 launches
        # per decode step) takes the block (16, 16) / block_k 128 AMDMatmul
        # arm on gfx950. Each cell asserts the route first, then numerics on
        # partial M tiles.
        var narrow_k_m: List[Int] = [6, 24, 48]
        for m in narrow_k_m:
            test_dispatch_narrow_k_route[.bfloat16, .bfloat16, 7168, 1216](
                ctx, m, gfx950
            )
        # The band's edges: M=1 and M=65 stay on the default arm, and the
        # o_proj (K=1536, parity at every tile tried) plus the wide-K
        # entry shape stay out of the band entirely.
        var narrow_k_edge_m: List[Int] = [1, 65]
        for m in narrow_k_edge_m:
            test_dispatch_narrow_k_route[.bfloat16, .bfloat16, 7168, 1216](
                ctx, m, False
            )
        test_dispatch_narrow_k_route[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 24, False
        )
        test_dispatch_narrow_k_route[.bfloat16, .bfloat16, 6016, 7168](
            ctx, 6, False
        )
        # fp32 output keeps the default arm, like the other measured bands.
        test_dispatch_narrow_k_route[.bfloat16, .float32, 7168, 1216](
            ctx, 24, False
        )

        # bf16 128x7168 (the KDA f_a projection) and 576x7168 (the MLA kv_a
        # projection): K = 7 x 1024, so on gfx950 the static-K stage covers
        # them at 128 threads (M bands 2..8, plus the N=576 column at
        # 9..16). Signed data against vendor BLAS, both output dtypes the
        # band admits.
        var bf16_k1024_m: List[Int] = [2, 3, 4, 5, 8, 13, 16]
        for m in bf16_k1024_m:
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 128, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 576, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .float32, 128, 7168](
                ctx, m, -1.0, 1.0
            )
            test_dispatch_dynamic_m[.bfloat16, .float32, 576, 7168](
                ctx, m, -1.0, 1.0
            )

        # ============================================================
        # Small-M bf16 BM16 bands (gfx950): band edges, one M
        # outside each band, partial M tiles, and dtype gates, against
        # vendor BLAS on signed data.
        # ============================================================
        print("\nBF16 - BM16 small-M bands:")

        # 8192 < N < 16384, K >= 4096 and 1024-aligned: M 2..16 -> BM16 x
        # BN16 (8448x7168).
        # N = 8192 and N >= 16384 keep the default arm: the 4-wave gate
        # still covers N = 8192, so the base launch there is split-K, and
        # at N >= 16384 the auto tile fills the GPU and the band arm
        # measured slower (the 20480x7168 LM head).
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 2, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 16, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 8448, 7168](ctx, 17, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 8192, 7168](ctx, 4, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 20480, 7168](ctx, 4, 0)

        # 4096 <= N < 8192, K >= 4096 and 1024-aligned: M 4..16 -> BN16
        # (4608x7168). M=3 and M >= 17 keep the default arm (BN32 lost warm
        # at M 17..24).
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](ctx, 3, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](
            ctx, 4, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](
            ctx, 13, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](
            ctx, 16, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](ctx, 17, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 4608, 7168](ctx, 25, 0)
        # fp32 output keeps the default arm even in-band.
        test_dispatch_bm16_band[.bfloat16, .float32, 4608, 7168](ctx, 4, 0)

        # The two shapes the K3.1 decode trace actually runs through this
        # arm: `6288x7168` (KDA fused q|k|v|g|b|f_a, 69 layers) and
        # `6016x7168` (merged MoE entry). These cells assert the band table
        # only (`_amd_bm16_small_m_block_n`): for 6288x7168 at M=6 and M=12 the
        # decode warp-K tile below is checked first and takes the launch, so
        # the BM16 x BN16 x BK256 4-warp tile is what runs at 6016x7168.
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 6288, 7168](
            ctx, 6, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 6288, 7168](
            ctx, 12, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 6288, 7168](ctx, 24, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 6016, 7168](
            ctx, 6, 16 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 6016, 7168](ctx, 24, 0)

        # N == 7168, 3584 <= K < 4096: M 24..48 -> BN32.
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](ctx, 23, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 24, 32 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 32, 32 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 47, 32 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 48, 32 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 3584](ctx, 64, 0)
        # N == 7168, K == 1536: only M == 48 routes (M 24..32 lost warm).
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](ctx, 16, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](ctx, 24, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](ctx, 32, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](ctx, 47, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 48, 32 if gfx950 else 0
        )
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 1536](ctx, 64, 0)

        # N == 7168, K == 768: the default arm keeps every M (the isolated
        # cold win at M == 48 flipped warm).
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 768](ctx, 32, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 768](ctx, 47, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 768](ctx, 48, 0)
        test_dispatch_bm16_band[.bfloat16, .bfloat16, 7168, 768](ctx, 64, 0)
        # ============================================================
        # K3.1 decode bands (gfx950): the 7168x1536 `o_proj` and the
        # 8448x7168 dense-MLP gate+up. Each cell asserts the table and
        # checks numerics against vendor BLAS; code 0 cells are the
        # "auto-scored arm untouched" assertions for nearby shapes.
        # ============================================================
        print("\nBF16 - K3.1 decode bands:")

        # 7168x1536 o_proj: M 64 -> BM16 x BN64, M 128 -> BM64 x BN64,
        # M 256 -> BM64 x BN128. M=32 keeps the auto-scored arm (within 1% of
        # the best tile), M=47 sits between the two bands and M=48 takes the
        # BM16 x BN32 band (see the bm16 cells above); the decode warp-K route
        # is bounded to M <= 24 here, so it shadows none of them. M=512 keeps
        # the auto-scored arm.
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 32, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 47, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 64, 1 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](ctx, 100, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 128, 2 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 256, 3 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](ctx, 512, 0)
        # Same N with a different K is outside the pinned family.
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 768](ctx, 128, 0)

        # Decode warp-K tiles (every band starts at M=6, the smallest measured
        # M): `expect_code` stays 0 for these cells (the
        # measured-tile table has no cell at decode M) while `expect_warpk`
        # asserts the new arm, which the dispatcher checks before that table.
        # The two 7168-K shapes take it only to M=16 (the arms they already
        # had win again at M=24), the two 1536-K shapes to M=24 (the largest M
        # they were measured at). M=1 never reaches the route in the dispatcher
        # (the GEMV intercept takes it) and is asserted off here too.
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](
            ctx, 1, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 1, 0, False
        )
        # M=2 and M=5 were not measured, so every family keeps its prior arm.
        comptime for nk in [
            (6400, 1536),
            (7168, 1536),
            (7168, 3584),
            (6288, 7168),
        ]:
            test_dispatch_k31_tile[.bfloat16, .bfloat16, nk[0], nk[1]](
                ctx, 2, 0, False
            )
            test_dispatch_k31_tile[.bfloat16, .bfloat16, nk[0], nk[1]](
                ctx, 5, 0, False
            )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](
            ctx, 6, 0, gfx950
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 6, 0, gfx950
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](
            ctx, 24, 0, gfx950
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 24, 0, gfx950
        )
        # Cells past each family's bound: the route must be off, so the
        # launch keeps the arm it had before this route (M=48 on the o_proj is
        # the BM16 x BN32 cell the bound exists to stop shadowing).
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6288, 7168](
            ctx, 17, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 17, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](
            ctx, 25, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 25, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](
            ctx, 48, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](
            ctx, 48, 0, False
        )
        # 7168x3584 (MoE exit) and 6288x7168 (packed KDA q|k|v|g|b): the tile
        # wins at M 6, 12 and 16, so it must route there, and must not route at
        # M=24 (3.7% and 28.2% slower) or beyond.
        for m in [6, 12, 16]:
            test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 3584](
                ctx, m, 0, gfx950
            )
            test_dispatch_k31_tile[.bfloat16, .bfloat16, 6288, 7168](
                ctx, m, 0, gfx950
            )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 1, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6288, 7168](
            ctx, 1, 0, False
        )
        for m in [17, 24, 48, 49, 64]:
            test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 3584](
                ctx, m, 0, False
            )
            test_dispatch_k31_tile[.bfloat16, .bfloat16, 6288, 7168](
                ctx, m, 0, False
            )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 6400, 1536](ctx, 49, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 1536](ctx, 49, 0)
        # fp32 output keeps the arm it had; fp32 input is not bf16 either.
        test_dispatch_k31_tile[.bfloat16, .float32, 6288, 7168](
            ctx, 6, 0, False
        )
        test_dispatch_k31_tile[.float32, .float32, 6288, 7168](ctx, 6, 0, False)
        # N = 2112 K = 7168 (mla_q_b) is measured slower on this tile and
        # stays out; 7168x2304 is not a pinned family either (only the four
        # above route, and all of their K is 512-aligned).
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 2112, 7168](
            ctx, 6, 0, False
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 7168, 2304](
            ctx, 6, 0, False
        )
        # fp32 output keeps the auto-scored arm even in-band.
        test_dispatch_k31_tile[.bfloat16, .float32, 7168, 1536](ctx, 128, 0)

        # 8448x7168 dense-MLP gate+up: M 17..64 -> split-K(4) 64x64,
        # M 65..128 -> split-K(2) 128x128, M 129..256 -> split-K(4)
        # 128x128 BK64. M=16 keeps the BM16 band, M=512 the auto arm.
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](ctx, 16, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 32, 4 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 64, 4 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 65, 5 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 128, 5 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 129, 6 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](
            ctx, 256, 6 if gfx950 else 0
        )
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8448, 7168](ctx, 512, 0)
        # Neighbouring shapes keep the auto-scored arm: 8192 sits inside
        # the 4-wave gate, 20480 is the LM head, 4608 the KDA qkv.
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 8192, 7168](ctx, 128, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 20480, 7168](ctx, 128, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 4608, 7168](ctx, 128, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 16384, 6656](ctx, 128, 0)
        test_dispatch_k31_tile[.bfloat16, .bfloat16, 2304, 16384](ctx, 128, 0)

        # fp16 inputs keep the default arm.
        test_dispatch_bm16_band[.float16, .float16, 7168, 768](ctx, 48, 0)

        # Compute epilogue through the BM16 band arm: out = acc + bias[n]
        # on a bf16 output (the production 7168x3584 residual add rides
        # the same compute_fn path).
        print("\nBF16 - BM16 band bias epilogue (7168x3584):")
        var bm16_epilogue_m: List[Int] = [24, 32, 48]
        for m in bm16_epilogue_m:
            test_dispatch_bm16_bias_epilogue[.bfloat16, .bfloat16, 7168, 3584](
                ctx, m
            )
        # The same epilogue at M=6, where the decode warp-K tile takes the
        # launch; the reference is vendor BLAS plus the bias because the plain
        # dispatch would take the same tile.
        test_dispatch_bm16_bias_epilogue[.bfloat16, .bfloat16, 7168, 3584](
            ctx, 6, True
        )
        # The merged MoE entry shape (fp32 out) with a closure: the tile is
        # plain-launch only, so the closure launch takes the default arm.
        test_dispatch_bm16_bias_epilogue[.bfloat16, .float32, 6016, 7168](
            ctx, 6, True
        )

        test_oob_epilogue_dynamic_m[.float32, .float32, 288, 4096](ctx, 8)
        test_oob_epilogue_dynamic_m[.bfloat16, .bfloat16, 32, 4096](ctx, 8)

        # ============================================================
        # BF16 tests (N=4096, K=4096)
        # ============================================================
        print("\nBF16 - Various M values (N=4096, K=4096):")
        var bf16_m: List[Int] = [4096, 1000, 300, 100, 16, 128, 192]
        for i in range(len(bf16_m)):
            test_dispatch_dynamic_m[.bfloat16, .bfloat16, 4096, 4096](
                ctx, bf16_m[i]
            )

        # ============================================================
        # FP8 M=256, N=256, Test K % BK != 0
        # ============================================================

        # One-warp fp8 tile with BK = 256 (exempt from the one-warp refusal).
        var one_warp_wide_k_m: List[Int] = [6, 16, 40]
        for m in one_warp_wide_k_m:
            test_fp8_one_warp_wide_k_tile[.float8_e4m3fn, .float32, 1536, 2048](
                ctx, m
            )

        print("\nFP8 M=256, N=256, Test K % BK != 0")
        print("  K = 128,", end=" ")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 256, 128](ctx, 256)

        print("  K = 192,", end=" ")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 256, 192](ctx, 256)

        print("  K = 256,", end=" ")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 256, 256](ctx, 256)

        print("  K = 320,", end=" ")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 256, 320](ctx, 256)

        print("  K = 384,", end=" ")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 256, 384](ctx, 256)

        # ============================================================
        # FP8 N=4096 K=4096 (covers standard GEMM, pingpong, skinny)
        # ============================================================
        print("\nFP8 - Various M values (N=4096, K=4096):")
        var fp8_4096_m: List[Int] = [
            1,
            16,
            32,
            64,
            75,
            100,
            127,
            128,
            200,
            256,
            288,
            300,
            512,
            960,
            992,
            1000,
            1001,
            1024,
            1088,
            2048,
            4096,
        ]
        for i in range(len(fp8_4096_m)):
            test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 4096, 4096](
                ctx, fp8_4096_m[i]
            )

        # ============================================================
        # FP8 N=16384 K=2048 (output proj shape)
        # ============================================================
        print("\nFP8 - Various M values (N=16384, K=2048):")
        var fp8_16384_m: List[Int] = [300, 750, 8192]
        for i in range(len(fp8_16384_m)):
            test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 16384, 2048](
                ctx, fp8_16384_m[i]
            )

        # ============================================================
        # FP8 N=2304 K=16384 (fused QKV shape)
        # ============================================================
        print("\nFP8 - Various M values (N=2304, K=16384):")
        var fp8_2304_m: List[Int] = [16, 75, 300, 600, 1024]
        for i in range(len(fp8_2304_m)):
            test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 2304, 16384](
                ctx, fp8_2304_m[i]
            )

        # ============================================================
        # FP8 N=2048 K=2048 (small square)
        # ============================================================
        print("\nFP8 - Various M values (N=2048, K=2048):")
        test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 2048, 2048](ctx, 2048)

        # ============================================================
        # FP8 N=7168 K=1024 (attention out proj, TP=8 shard)
        # ============================================================
        # M=17..32 picks a block_n=64 config whose BK=1024 exceeds K / 2.
        print("\nFP8 - Various M values (N=7168, K=1024):")
        var fp8_7168_m: List[Int] = [16, 17, 24, 32, 33]
        for i in range(len(fp8_7168_m)):
            test_dispatch_dynamic_m[.float8_e4m3fn, .float32, 7168, 1024](
                ctx, fp8_7168_m[i]
            )

        # ============================================================
        # OOB diagnostic: detect reads/writes past M
        # ============================================================
        print("\nFP8 - OOB diagnostic (padded buffers):")

        print("  M=300 alloc=1024 N=4096 K=16384...", end="")
        test_oob_diagnostic[
            .float8_e4m3fn,
            .float32,
            300,
            4096,
            16384,
            alloc_M=1024,
        ](ctx)
        print(" PASSED")

        print("  M=500 alloc=1024 N=4096 K=16384...", end="")
        test_oob_diagnostic[
            .float8_e4m3fn,
            .float32,
            500,
            16384,
            16384,
            alloc_M=1024,
        ](ctx)
        print(" PASSED")

        print("  M=100 alloc=512 N=4096 K=16384...", end="")
        test_oob_diagnostic[
            .float8_e4m3fn,
            .float32,
            100,
            4096,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        print("  M=256 alloc=512 N=4096 K=16384 (aligned, control)...", end="")
        test_oob_diagnostic[
            .float8_e4m3fn,
            .float32,
            256,
            4096,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        # ============================================================
        # OOB diagnostic with epilogue lambda (production path)
        # ============================================================
        print("\nFP8 - OOB epilogue diagnostic (production write path):")

        print("  M=256 alloc=512 N=256 K=256...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            256,
            256,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        print("  M=256 alloc=512 N=256 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            256,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        print("  M=300 alloc=512 N=256 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            300,
            256,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        print("  M=300 alloc=1024 N=4096 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            300,
            4096,
            16384,
            alloc_M=1024,
        ](ctx)
        print(" PASSED")

        print("  M=500 alloc=1024 N=4096 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            500,
            4096,
            16384,
            alloc_M=1024,
        ](ctx)
        print(" PASSED")

        print("  M=100 alloc=512 N=4096 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            100,
            4096,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        print("  M=256 alloc=512 N=4096 K=16384 (aligned, control)...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            4096,
            16384,
            alloc_M=512,
        ](ctx)
        print(" PASSED")

        # ============================================================
        # OOB epilogue: N-dimension padding (sharded B)
        # ============================================================
        print("\nFP8 - OOB epilogue (N-dimension padding):")

        print("  M=256 N=3000 allocN=4096 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            3000,
            16384,
            alloc_M=256,
            alloc_N=4096,
        ](ctx)
        print(" PASSED")

        print("  M=256 N=2304 allocN=4096 K=16384 (N aligned)...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            2304,
            16384,
            alloc_M=256,
            alloc_N=4096,
        ](ctx)
        print(" PASSED")

        print("  M=256 N=500 allocN=1024 K=16384...", end="")
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            256,
            500,
            16384,
            alloc_M=256,
            alloc_N=1024,
        ](ctx)
        print(" PASSED")

        print(
            "  M=300 N=3000 allocM=1024 allocN=4096 K=16384 (both padded)...",
            end="",
        )
        test_oob_epilogue[
            .float8_e4m3fn,
            .float32,
            300,
            3000,
            16384,
            alloc_M=1024,
            alloc_N=4096,
        ](ctx)
        print(" PASSED")

        # ============================================================
        # Compute-closure dispatch: each kernel applies the closure
        # before its own store into c.
        # ============================================================
        print("\nCompute closure through _matmul_gpu:")
        test_dispatch_compute_fn[.float32, .float32, 288, 4096](ctx, 8)
        test_dispatch_compute_fn[.bfloat16, .bfloat16, 128, 4096](ctx, 8)
        test_dispatch_compute_fn[.bfloat16, .bfloat16, 4096, 4096](ctx, 100)
        test_dispatch_compute_fn[.float8_e4m3fn, .float32, 256, 192](ctx, 256)
        test_dispatch_compute_fn[.float8_e4m3fn, .float32, 3000, 16384](
            ctx, 300
        )
        var compute_fp8_m: List[Int] = [1, 16, 64, 300, 2048]
        for i in range(len(compute_fp8_m)):
            test_dispatch_compute_fn[.float8_e4m3fn, .float32, 4096, 4096](
                ctx, compute_fp8_m[i]
            )
        test_dispatch_compute_fn[.float8_e4m3fn, .bfloat16, 2304, 16384](
            ctx, 75
        )

        comptime run_llama3_sizes = get_defined_bool[
            "RUN_LLAMA3_SIZES", False
        ]()
        comptime if run_llama3_sizes:
            # ============================================================
            # Llama3-405B TP=4: all observed M values × all layer shapes
            # ============================================================
            # TP=4 weight shapes (transpose_b, so N = output dim):
            #   Fused QKV:   N=4608,  K=16384
            #   Output proj: N=16384, K=4096
            #   Gate/Up:     N=13312, K=16384
            #   Down proj:   N=16384, K=13312

            var runtime_m_values: List[Int] = [
                140,
                154,
                158,
                159,
                162,
                165,
                166,
                174,
                175,
                179,
                187,
                195,
                199,
                204,
                211,
                215,
                217,
                220,
                222,
                225,
                229,
                232,
                235,
                237,
                238,
                241,
                243,
                246,
                257,
                258,
                261,
                272,
                273,
                277,
                282,
                2702,
                8192,
            ]

            # --- Fused QKV: N=4608, K=16384 ---
            print("\nFP8 - Llama3-405B TP=4: Fused QKV (N=4608, K=16384):")
            for i in range(len(runtime_m_values)):
                test_oob_epilogue_dynamic_m[
                    .float8_e4m3fn, .float32, 4608, 16384
                ](ctx, runtime_m_values[i])
            print(" PASSED")

            # --- Output proj: N=16384, K=4096 ---
            print("\nFP8 - Llama3-405B TP=4: Output proj (N=16384, K=4096):")
            for i in range(len(runtime_m_values)):
                test_oob_epilogue_dynamic_m[
                    .float8_e4m3fn, .float32, 16384, 4096
                ](ctx, runtime_m_values[i])
            print(" PASSED")

            # --- Gate/Up proj: N=13312, K=16384 ---
            print("\nFP8 - Llama3-405B TP=4: Gate/Up proj (N=13312, K=16384):")
            for i in range(len(runtime_m_values)):
                test_oob_epilogue_dynamic_m[
                    .float8_e4m3fn, .float32, 13312, 16384
                ](ctx, runtime_m_values[i])
            print(" PASSED")

            # --- Down proj: N=16384, K=13312 ---
            print("\nFP8 - Llama3-405B TP=4: Down proj (N=16384, K=13312):")
            for i in range(len(runtime_m_values)):
                test_oob_epilogue_dynamic_m[
                    .float8_e4m3fn, .float32, 16384, 13312
                ](ctx, runtime_m_values[i])
            print(" PASSED")

        print("\n" + "=" * 60)
        print("All tests passed!")
