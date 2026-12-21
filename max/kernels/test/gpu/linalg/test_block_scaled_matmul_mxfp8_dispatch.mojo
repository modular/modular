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
"""Dispatch coverage test for the high-level MXFP8 `block_scaled_matmul`.

`block_scaled_matmul` (the entry point behind the
`matmul.dynamic.block.scaled` op) routes every MXFP8 shape through the Mojo
`heuristic_and_outliers_dispatch`. That heuristic only enumerates configs for
M up to 8192, so a large-M shape such as the 30k-token prefill in KERN-3024
(M=30000, N=128, K=6144) produced a config the dispatcher never built and used
to hard-error with "heuristic dispatch found no config for this shape (the
vendor fallback is NVFP4-only)."

This test exercises both regimes against a `naive_block_scaled_matmul`
reference:
  * a heuristic-covered shape (M <= 8192) that hits the Mojo kernel, and
  * the KERN-3024 large-M shape that must now fall back to the vendor
    (cuBLASLt) MXFP8 block-scaled matmul.

It also runs every decode shape with tuning-table rows at M values inside
and at the edges of each row, and checks that a compute closure that needs
column vectors gets them from every kind of config.
"""

from std.math import ceildiv, align_up
from std.os import abort
from std.random import rand, random_ui64
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel
from max.gpu.compute.arch.mma_nvidia_sm100 import UMMAKind

from internal_utils import assert_almost_equal
from layout import (
    Coord,
    CoordLike,
    Idx,
    TileTensor,
    row_major,
)
from std.testing import assert_equal, assert_raises, assert_true

from linalg.block_scaled_quantization import (
    block_scaled_matmul,
    naive_block_scaled_matmul,
)
from linalg.fp4_utils import (
    SF_ATOM_M,
    SF_ATOM_K,
    SF_MN_GROUP_SIZE,
    MXFP8_SF_VECTOR_SIZE,
    MXFP8_SF_DTYPE,
    set_scale_factor,
)
from linalg.matmul.gpu.sm100.block_scaled_dispatch import (
    DISPATCH_HIT,
    _block_scaled_matmul_with_epilogue,
    heuristic_and_outliers_dispatch,
)
from linalg.matmul.gpu.sm100.block_scaled_matmul import (
    _blackwell_block_scaled_matmul_impl,
)
from linalg.matmul.gpu.sm100.config import BlockScaledMatmulConfig
from linalg.matmul.gpu.sm100_structured.structured_kernels.tile_scheduler_splitk import (
    SPLITK_COUNTER_SLOTS,
)
from linalg.utils import _as_compute_fn, no_compute_fn, no_epilogue_fn


def test_mxfp8_dispatch[
    NType: CoordLike,
    KType: CoordLike,
    //,
    input_type: DType,
    output_type: DType,
    pdl_level: PDLLevel = PDLLevel.OFF,
    check_vector_compute: Bool = False,
    col_period: Int = 0,
    col_start: Int = 0,
    pass_col_start: Int = col_start,
    fp32_mma_n: Int = 0,
](
    ctx: DeviceContext,
    m: Int,
    n: NType,
    k: KType,
    expect_heuristic_hit: Bool,
) raises:
    """Run the high-level `block_scaled_matmul` for an MXFP8 shape and compare
    against the naive reference. N and K are static; M is dynamic (matching the
    dynamic token dimension of the failing op).

    When `expect_heuristic_hit` is set, also runs
    `heuristic_and_outliers_dispatch` with an epilogue closure and with a
    compute closure, each against the same reference. With
    `check_vector_compute`, also runs a closure that swaps each pair of
    columns, which only works on column vectors. With `col_period`, the
    closure swaps only the columns at or past `col_start` in each period,
    and the matmul is told that the changed columns start at
    `pass_col_start`. With `fp32_mma_n`, also runs the 2-SM 256 x
    `fp32_mma_n` config with a float32 output and requires it to round to
    the bits of the same config's bfloat16 output."""
    var M = m
    var N = Int(n)
    var K = Int(k)

    comptime scales_type = MXFP8_SF_DTYPE
    comptime SF_VECTOR_SIZE = MXFP8_SF_VECTOR_SIZE

    print(
        t"in/out dtypes=({input_type}, {output_type}, {scales_type})  problem"
        t" shape=(M={M}, N={N}, K={K})"
    )

    var a_shape = row_major(M, Idx[KType.static_value])
    var b_shape = row_major(Idx[NType.static_value], Idx[KType.static_value])
    var c_shape = row_major(M, Idx[NType.static_value])

    var a_scales_shape = row_major(
        ceildiv(M, SF_MN_GROUP_SIZE),
        Idx[ceildiv(KType.static_value, SF_VECTOR_SIZE * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var b_scales_shape = row_major(
        Idx[ceildiv(NType.static_value, SF_MN_GROUP_SIZE)],
        Idx[ceildiv(KType.static_value, SF_VECTOR_SIZE * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )

    var a_size = M * K
    var b_size = N * K
    var c_size = M * N
    var a_scales_size = a_scales_shape.product()
    var b_scales_size = b_scales_shape.product()

    var a_host_ptr = ctx.enqueue_create_host_buffer[input_type](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[input_type](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[output_type](c_size)
    var c_host_ref_ptr = ctx.enqueue_create_host_buffer[output_type](c_size)

    var a_scales_host_ptr = ctx.enqueue_create_host_buffer[scales_type](
        a_scales_size
    )
    var b_scales_host_ptr = ctx.enqueue_create_host_buffer[scales_type](
        b_scales_size
    )

    var a_device = ctx.enqueue_create_buffer[input_type](a_size)
    var b_device = ctx.enqueue_create_buffer[input_type](b_size)
    var c_device = ctx.enqueue_create_buffer[output_type](c_size)
    var c_device_ref = ctx.enqueue_create_buffer[output_type](c_size)
    var a_scales_device = ctx.enqueue_create_buffer[scales_type](a_scales_size)
    var b_scales_device = ctx.enqueue_create_buffer[scales_type](b_scales_size)

    rand(a_host_ptr.unsafe_ptr(), a_size)
    rand(b_host_ptr.unsafe_ptr(), b_size)

    var a_scales_host = TileTensor(a_scales_host_ptr, a_scales_shape)
    # NOTE: unused scales must be 0.0 or we hit accuracy issues.
    for idx0 in range(align_up(M, SF_MN_GROUP_SIZE)):
        for idx1 in range(
            0, align_up(K, SF_VECTOR_SIZE * SF_ATOM_K), SF_VECTOR_SIZE
        ):
            if idx0 < M and idx1 < K:
                var scale_value = (
                    (1 << random_ui64(0, 3))
                    .cast[.float32]()
                    .cast[scales_type]()
                )
                set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                    a_scales_host, idx0, idx1, scale_value
                )
            else:
                set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                    a_scales_host, idx0, idx1, Scalar[scales_type](0.0)
                )

    var b_scales_host = TileTensor(b_scales_host_ptr, b_scales_shape)
    for idx0 in range(align_up(N, SF_MN_GROUP_SIZE)):
        for idx1 in range(
            0, align_up(K, SF_VECTOR_SIZE * SF_ATOM_K), SF_VECTOR_SIZE
        ):
            if idx0 < N and idx1 < K:
                var scale_value = (
                    (1 << random_ui64(0, 3))
                    .cast[.float32]()
                    .cast[scales_type]()
                )
                set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                    b_scales_host, idx0, idx1, scale_value
                )
            else:
                set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                    b_scales_host, idx0, idx1, Scalar[scales_type](0.0)
                )

    ctx.enqueue_copy(a_device, a_host_ptr)
    ctx.enqueue_copy(b_device, b_host_ptr)
    ctx.enqueue_copy(a_scales_device, a_scales_host_ptr)
    ctx.enqueue_copy(b_scales_device, b_scales_host_ptr)

    var a = TileTensor(a_device, a_shape)
    var b = TileTensor(b_device, b_shape)
    var c = TileTensor(c_device, c_shape)
    var c_ref = TileTensor(c_device_ref, c_shape)
    var a_scales = TileTensor(a_scales_device, a_scales_shape)
    var b_scales = TileTensor(b_scales_device, b_scales_shape)

    # High-level dispatch: this is the path that hard-errored for large M.
    block_scaled_matmul[
        SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        transpose_b=True,
        pdl_level=pdl_level,
    ](c, a, b, a_scales, b_scales, Float32(1.0), ctx)

    naive_block_scaled_matmul[
        scaling_kind=UMMAKind.KIND_MXF8F6F4,
        SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        transpose_b=True,
    ](
        c_ref,
        a,
        b,
        a_scales,
        b_scales,
        ctx,
    )

    ctx.enqueue_copy(c_host_ptr, c_device)
    ctx.enqueue_copy(c_host_ref_ptr, c_device_ref)
    ctx.synchronize()

    assert_almost_equal(
        c_host_ptr.unsafe_ptr(),
        c_host_ref_ptr.unsafe_ptr(),
        c_size,
        atol=1e-2,
        rtol=1e-2,
    )
    print("  -> PASSED")

    comptime if fp32_mma_n > 0:
        comptime accum_stages = 1 if fp32_mma_n > 128 else 2
        comptime config_bf16 = BlockScaledMatmulConfig[
            input_type, input_type, .bfloat16, scales_type, scales_type, True
        ](
            scaling_kind=UMMAKind.KIND_MXF8F6F4,
            mma_shape=(256, fp32_mma_n, 32),
            cta_group=2,
            cluster_shape=(2, 1, 1),
            num_accum_pipeline_stages=accum_stages,
        )
        comptime config_fp32 = BlockScaledMatmulConfig[
            input_type, input_type, .float32, scales_type, scales_type, True
        ](
            scaling_kind=UMMAKind.KIND_MXF8F6F4,
            mma_shape=(256, fp32_mma_n, 32),
            cta_group=2,
            cluster_shape=(2, 1, 1),
            num_accum_pipeline_stages=accum_stages,
        )
        print(
            "  pipeline stages: bfloat16 C",
            config_bf16.num_pipeline_stages,
            ", float32 C",
            config_fp32.num_pipeline_stages,
        )
        var c_bf16_device = ctx.enqueue_create_buffer[.bfloat16](c_size)
        var c_fp32_device = ctx.enqueue_create_buffer[.float32](c_size)
        var c_bf16 = TileTensor(c_bf16_device, c_shape)
        var c_fp32 = TileTensor(c_fp32_device, c_shape)
        _block_scaled_matmul_with_epilogue[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            transpose_b=True,
            config=config_bf16,
        ](
            c_bf16,
            a,
            b,
            a_scales,
            b_scales,
            Float32(1.0),
            no_epilogue_fn,
            no_compute_fn,
            ctx,
        )
        _block_scaled_matmul_with_epilogue[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            transpose_b=True,
            config=config_fp32,
        ](
            c_fp32,
            a,
            b,
            a_scales,
            b_scales,
            Float32(1.0),
            no_epilogue_fn,
            no_compute_fn,
            ctx,
        )
        var host_bf16 = ctx.enqueue_create_host_buffer[.bfloat16](c_size)
        var host_fp32 = ctx.enqueue_create_host_buffer[.float32](c_size)
        ctx.enqueue_copy(host_bf16, c_bf16_device)
        ctx.enqueue_copy(host_fp32, c_fp32_device)
        ctx.synchronize()
        var nonzero = 0
        for i in range(c_size):
            # Both configs accumulate identically, so the float32 result
            # must round to exactly the bfloat16 one.
            assert_equal(
                host_fp32[i].cast[.bfloat16]().to_bits(),
                host_bf16[i].to_bits(),
            )
            if host_bf16[i] != 0:
                nonzero += 1
        assert_true(nonzero > 0)
        print("  -> PASSED (float32 output rounds to bfloat16 output)")

    if expect_heuristic_hit:

        def store_fn[
            _dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[_dtype, width]) {var c}:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            c.store(idx, rebind[SIMD[output_type, width]](val))

        def identity_fn[
            _dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[_dtype, width]) -> SIMD[_dtype, width]:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            return val

        comptime for use_compute in [False, True]:
            c_device.enqueue_fill(Scalar[output_type](0))
            var status: Int
            comptime if use_compute:
                status = heuristic_and_outliers_dispatch[
                    SF_VECTOR_SIZE=SF_VECTOR_SIZE
                ](
                    c,
                    a,
                    b,
                    a_scales,
                    b_scales,
                    Float32(1.0),
                    _as_compute_fn(identity_fn),
                    ctx,
                )
            else:
                # `store_fn` owns `c`; the reference is already on the host, so
                # `c_ref` carries the output shape.
                status = heuristic_and_outliers_dispatch[
                    SF_VECTOR_SIZE=SF_VECTOR_SIZE
                ](c_ref, a, b, a_scales, b_scales, Float32(1.0), store_fn, ctx)
            assert_equal(status, DISPATCH_HIT)
            ctx.enqueue_copy(c_host_ptr, c_device)
            ctx.synchronize()
            assert_almost_equal(
                c_host_ptr.unsafe_ptr(),
                c_host_ref_ptr.unsafe_ptr(),
                c_size,
                atol=1e-2,
                rtol=1e-2,
            )
            print("  -> PASSED (heuristic dispatch, compute=", use_compute, ")")

    comptime if check_vector_compute:

        def swap_pairs[
            _dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[_dtype, width]) -> SIMD[_dtype, width]:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            comptime if width == 1:
                abort()
            else:
                comptime if col_period > 0:
                    if Int(idx[1]) % col_period < col_start:
                        return val
                var even, odd = val.deinterleave()
                return rebind[SIMD[_dtype, width]](odd.interleave(even))

        c_device.enqueue_fill(Scalar[output_type](0))
        block_scaled_matmul[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            transpose_b=True,
            has_compute_fn=True,
            compute_fn_needs_vectors=True,
            compute_fn_col_period=col_period,
            compute_fn_col_start=pass_col_start,
            pdl_level=pdl_level,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            Float32(1.0),
            ctx,
            compute_fn=_as_compute_fn(swap_pairs),
        )
        ctx.enqueue_copy(c_host_ptr, c_device)
        ctx.synchronize()
        var want = c_host_ref_ptr.unsafe_ptr()
        for i in range(0, c_size, 2):
            comptime if col_period > 0:
                if i % N % col_period < col_start:
                    continue
            var even = want.unsafe_offset(i)[]
            want.unsafe_offset(i)[] = want.unsafe_offset(i + 1)[]
            want.unsafe_offset(i + 1)[] = even
        assert_almost_equal(
            c_host_ptr.unsafe_ptr(),
            want,
            c_size,
            atol=1e-2,
            rtol=1e-2,
        )
        print("  -> PASSED (column-vector compute)")

    _ = a_device^
    _ = b_device^
    _ = c_device^
    _ = c_device_ref^
    _ = a_scales_device^
    _ = b_scales_device^


def test_prefill_compute_precision[
    mma_n: Int, round_input: Bool = False
](ctx: DeviceContext,) raises:
    comptime M = 513
    comptime N = 256
    comptime K = 128
    comptime scales_type = MXFP8_SF_DTYPE
    comptime SF = MXFP8_SF_VECTOR_SIZE
    comptime config = BlockScaledMatmulConfig[
        .float8_e4m3fn,
        .float8_e4m3fn,
        .bfloat16,
        scales_type,
        scales_type,
        True,
    ](
        scaling_kind=UMMAKind.KIND_MXF8F6F4,
        mma_shape=(256, mma_n, 32),
        cta_group=2,
        cluster_shape=(2, 1, 1),
        num_accum_pipeline_stages=1 if mma_n == 256 else 2,
    )
    var a_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](M * K)
    var b_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](N * K)
    for i in range(M * K):
        a_host[i] = 0
    for i in range(N * K):
        b_host[i] = 0
    # The exact accumulator 1 + 2^-13 rounds to 1 in bf16. Subtracting
    # 1 inside the closure must preserve the low bits for raw callbacks.
    for i in range(M):
        a_host[i * K] = 1
        a_host[i * K + 1] = Float32(1.0 / 64).cast[.float8_e4m3fn]()
    for i in range(N):
        b_host[i * K] = 1
        b_host[i * K + 1] = Float32(1.0 / 128).cast[.float8_e4m3fn]()

    var a_sf_shape = row_major(
        ceildiv(M, SF_MN_GROUP_SIZE),
        Idx[ceildiv(K, SF * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var b_sf_shape = row_major(
        Idx[ceildiv(N, SF_MN_GROUP_SIZE)],
        Idx[ceildiv(K, SF * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var a_sf_host = ctx.enqueue_create_host_buffer[scales_type](
        a_sf_shape.product()
    )
    var b_sf_host = ctx.enqueue_create_host_buffer[scales_type](
        b_sf_shape.product()
    )
    for i in range(a_sf_shape.product()):
        a_sf_host[i] = 0
    for i in range(b_sf_shape.product()):
        b_sf_host[i] = 0
    var a_sf = TileTensor(a_sf_host, a_sf_shape)
    var b_sf = TileTensor(b_sf_host, b_sf_shape)
    for i in range(M):
        for k in range(0, K, SF):
            set_scale_factor[SF_VECTOR_SIZE=SF](
                a_sf, i, k, Scalar[scales_type](1)
            )
    for i in range(N):
        for k in range(0, K, SF):
            set_scale_factor[SF_VECTOR_SIZE=SF](
                b_sf, i, k, Scalar[scales_type](1)
            )

    var a_dev = ctx.enqueue_create_buffer[.float8_e4m3fn](M * K)
    var b_dev = ctx.enqueue_create_buffer[.float8_e4m3fn](N * K)
    var a_sf_dev = ctx.enqueue_create_buffer[scales_type](a_sf_shape.product())
    var b_sf_dev = ctx.enqueue_create_buffer[scales_type](b_sf_shape.product())
    var fused_dev = ctx.enqueue_create_buffer[.bfloat16](M * N)
    var separate_dev = ctx.enqueue_create_buffer[.bfloat16](M * N)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.enqueue_copy(a_sf_dev, a_sf_host)
    ctx.enqueue_copy(b_sf_dev, b_sf_host)
    var a = TileTensor(a_dev, row_major(M, Idx[K]))
    var b = TileTensor(b_dev, row_major(Idx[N], Idx[K]))
    var a_scales = TileTensor(a_sf_dev, a_sf_shape)
    var b_scales = TileTensor(b_sf_dev, b_sf_shape)
    var fused = TileTensor(fused_dev, row_major(M, Idx[N]))
    var separate = TileTensor(separate_dev, row_major(M, Idx[N]))

    @inline(.always)
    def subtract_one[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, value: SIMD[dtype, width]) -> SIMD[dtype, width]:
        comptime if round_input:
            # Graph compute callbacks cast to their logical dtype before
            # evaluating the fused expression, then widen the result.
            return (
                (value.cast[.bfloat16]().cast[.float32]() - 1)
                .cast[.bfloat16]()
                .cast[dtype]()
            )
        else:
            return value - 1

    var fused_host = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
    var separate_host = ctx.enqueue_create_host_buffer[.bfloat16](M * N)
    for scale in [Float32(1), Float32(1 - 1.0 / 8192)]:
        _blackwell_block_scaled_matmul_impl[
            transpose_b=True,
            K=K,
            config=config,
            pdl_level=PDLLevel.OFF,
            has_epilogue_fn=False,
            has_compute_fn=True,
        ](
            fused,
            a,
            b,
            a_scales,
            b_scales,
            no_epilogue_fn,
            _as_compute_fn(subtract_one),
            ctx,
            scale,
        )
        _block_scaled_matmul_with_epilogue[
            SF_VECTOR_SIZE=SF,
            transpose_b=True,
            config=config,
            pdl_level=PDLLevel.OFF,
            has_compute_fn=True,
        ](
            separate,
            a,
            b,
            a_scales,
            b_scales,
            scale,
            no_epilogue_fn,
            _as_compute_fn(subtract_one),
            ctx,
        )
        ctx.enqueue_copy(fused_host, fused_dev)
        ctx.enqueue_copy(separate_host, separate_dev)
        ctx.synchronize()
        print(
            t"precision"
            t" mma_n={mma_n} round_input={round_input} scale={scale} fused={fused_host[0]} separate={separate_host[0]}"
        )
        for i in range(M * N):
            assert_equal(fused_host[i].to_bits(), separate_host[i].to_bits())
            comptime if round_input:
                assert_equal(fused_host[i], 0)
            else:
                if scale == 1:
                    assert_equal(
                        fused_host[i], Float32(1.0 / 8192).cast[.bfloat16]()
                    )
                else:
                    # Contraction is permitted, not required. Both results
                    # exclude ignoring the non-unit tensor scale.
                    assert_true(
                        fused_host[i] == 0
                        or fused_host[i]
                        == Float32(-1.0 / 67108864).cast[.bfloat16]()
                    )


def test_splitk_matches_single_k[
    NType: CoordLike, KType: CoordLike, //, num_split_k: Int
](ctx: DeviceContext, m: Int, n: NType, k: KType) raises:
    """Runs the swap-AB 256 x 64 tile with `num_split_k` K splits and with one,
    on the same operands, and requires the outputs to agree to one bfloat16
    rounding: the splits sum their fp32 partials in a different order."""
    comptime scales_type = MXFP8_SF_DTYPE
    comptime SF_VECTOR_SIZE = MXFP8_SF_VECTOR_SIZE
    var N = Int(n)
    var K = Int(k)
    print(t"split-K={num_split_k} vs 1: M={m} N={N} K={K}")

    var a_shape = row_major(m, Idx[KType.static_value])
    var b_shape = row_major(Idx[NType.static_value], Idx[KType.static_value])
    var c_shape = row_major(m, Idx[NType.static_value])
    var a_scales_shape = row_major(
        ceildiv(m, SF_MN_GROUP_SIZE),
        Idx[ceildiv(KType.static_value, SF_VECTOR_SIZE * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var b_scales_shape = row_major(
        Idx[ceildiv(NType.static_value, SF_MN_GROUP_SIZE)],
        Idx[ceildiv(KType.static_value, SF_VECTOR_SIZE * SF_ATOM_K)],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    var a_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](m * K)
    var b_host = ctx.enqueue_create_host_buffer[.float8_e4m3fn](N * K)
    var a_scales_host = ctx.enqueue_create_host_buffer[scales_type](
        a_scales_shape.product()
    )
    var b_scales_host = ctx.enqueue_create_host_buffer[scales_type](
        b_scales_shape.product()
    )
    rand(a_host.unsafe_ptr(), m * K)
    rand(b_host.unsafe_ptr(), N * K)
    var a_scales_tt = TileTensor(a_scales_host, a_scales_shape)
    var b_scales_tt = TileTensor(b_scales_host, b_scales_shape)
    # Every K block of every row gets its own scale, so a split that read the
    # scales of the wrong K range would show.
    for idx0 in range(align_up(m, SF_MN_GROUP_SIZE)):
        for idx1 in range(
            0, align_up(K, SF_VECTOR_SIZE * SF_ATOM_K), SF_VECTOR_SIZE
        ):
            var value = Scalar[scales_type](0.0)
            if idx0 < m and idx1 < K:
                value = (
                    (1 << random_ui64(0, 3))
                    .cast[.float32]()
                    .cast[scales_type]()
                )
            set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                a_scales_tt, idx0, idx1, value
            )
    for idx0 in range(align_up(N, SF_MN_GROUP_SIZE)):
        for idx1 in range(
            0, align_up(K, SF_VECTOR_SIZE * SF_ATOM_K), SF_VECTOR_SIZE
        ):
            var value = Scalar[scales_type](0.0)
            if idx0 < N and idx1 < K:
                value = (
                    (1 << random_ui64(0, 3))
                    .cast[.float32]()
                    .cast[scales_type]()
                )
            set_scale_factor[SF_VECTOR_SIZE=SF_VECTOR_SIZE](
                b_scales_tt, idx0, idx1, value
            )

    var a_device = ctx.enqueue_create_buffer[.float8_e4m3fn](m * K)
    var b_device = ctx.enqueue_create_buffer[.float8_e4m3fn](N * K)
    var a_scales_device = ctx.enqueue_create_buffer[scales_type](
        a_scales_shape.product()
    )
    var b_scales_device = ctx.enqueue_create_buffer[scales_type](
        b_scales_shape.product()
    )
    var c_split_device = ctx.enqueue_create_buffer[.bfloat16](m * N)
    var c_single_device = ctx.enqueue_create_buffer[.bfloat16](m * N)
    ctx.enqueue_copy(a_device, a_host)
    ctx.enqueue_copy(b_device, b_host)
    ctx.enqueue_copy(a_scales_device, a_scales_host)
    ctx.enqueue_copy(b_scales_device, b_scales_host)
    var a = TileTensor(a_device, a_shape)
    var b = TileTensor(b_device, b_shape)
    var a_scales = TileTensor(a_scales_device, a_scales_shape)
    var b_scales = TileTensor(b_scales_device, b_scales_shape)
    var c_split = TileTensor(c_split_device, c_shape)
    var c_single = TileTensor(c_single_device, c_shape)

    comptime config_split = BlockScaledMatmulConfig[
        .float8_e4m3fn,
        .float8_e4m3fn,
        .bfloat16,
        scales_type,
        scales_type,
        True,
    ](
        scaling_kind=UMMAKind.KIND_MXF8F6F4,
        mma_shape=(256, 64, 32),
        cta_group=2,
        cluster_shape=(2, 1, 1),
        AB_swapped=True,
        num_accum_pipeline_stages=2,
        num_clc_pipeline_stages=0,
        num_split_k=num_split_k,
    )
    comptime config_single = BlockScaledMatmulConfig[
        .float8_e4m3fn,
        .float8_e4m3fn,
        .bfloat16,
        scales_type,
        scales_type,
        True,
    ](
        scaling_kind=UMMAKind.KIND_MXF8F6F4,
        mma_shape=(256, 64, 32),
        cta_group=2,
        cluster_shape=(2, 1, 1),
        AB_swapped=True,
        num_accum_pipeline_stages=2,
        num_clc_pipeline_stages=0,
    )
    # Three launches of the split kernel in a row check that the counters
    # come back to a state the next launch can use.
    for _ in range(3):
        _block_scaled_matmul_with_epilogue[
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
            transpose_b=True,
            config=config_split,
        ](
            c_split,
            a,
            b,
            a_scales,
            b_scales,
            Float32(1.0),
            no_epilogue_fn,
            no_compute_fn,
            ctx,
        )
    _block_scaled_matmul_with_epilogue[
        SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        transpose_b=True,
        config=config_single,
    ](
        c_single,
        a,
        b,
        a_scales,
        b_scales,
        Float32(1.0),
        no_epilogue_fn,
        no_compute_fn,
        ctx,
    )
    var host_split = ctx.enqueue_create_host_buffer[.bfloat16](m * N)
    var host_single = ctx.enqueue_create_host_buffer[.bfloat16](m * N)
    ctx.enqueue_copy(host_split, c_split_device)
    ctx.enqueue_copy(host_single, c_single_device)
    ctx.synchronize()
    var nonzero = 0
    var differing = 0
    for i in range(m * N):
        var x = host_split[i].cast[.float32]()
        var y = host_single[i].cast[.float32]()
        if x != y:
            differing += 1
        if y != 0:
            nonzero += 1
    assert_true(nonzero > 0)
    assert_almost_equal(
        host_split.unsafe_ptr(),
        host_single.unsafe_ptr(),
        m * N,
        atol=0.0,
        rtol=1.0 / 128.0,
    )
    print("  -> PASSED, differing elements:", differing, "of", m * N)


def test_tuned_decode_shape[N: Int, K: Int](ctx: DeviceContext) raises:
    # M inside and at the edges of the shape's tuning-table rows, plus one
    # past the last row. PDL on turns on the rows' weight prefetch.
    for m in [1, 17, 61, 64, 65, 96, 127, 128, 129, 151, 191, 193]:
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, m, Idx[N], Idx[K], expect_heuristic_hit=True
        )
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16, PDLLevel.ON](
            ctx, m, Idx[N], Idx[K], expect_heuristic_hit=False
        )


def main() raises:
    with DeviceContext() as ctx:
        test_prefill_compute_precision[256](ctx)
        test_prefill_compute_precision[128](ctx)
        test_prefill_compute_precision[256, True](ctx)
        test_prefill_compute_precision[128, True](ctx)
        test_tuned_decode_shape[1792, 5120](ctx)
        test_tuned_decode_shape[4096, 1280](ctx)
        test_tuned_decode_shape[4608, 5120](ctx)
        test_tuned_decode_shape[5120, 2304](ctx)
        test_tuned_decode_shape[5120, 8192](ctx)
        test_tuned_decode_shape[32768, 1280](ctx)
        test_tuned_decode_shape[7168, 24576](ctx)

        # K splits against one: the decode o_proj row, at both ends of its M
        # range and at a ragged one, plus a K that does not split evenly into
        # whole K groups.
        for m in range(17, 65):
            test_splitk_matches_single_k[2](ctx, m, Idx[1024], Idx[6144])
        for m in [17, 33, 42, 64]:
            test_splitk_matches_single_k[2](ctx, m, Idx[7168], Idx[24576])
        test_splitk_matches_single_k[2](ctx, 42, Idx[2048], Idx[3200])

        # Each context takes one of the device's split-K counter slots, so the
        # last of these runs on per-call partials and counters.
        for _ in range(SPLITK_COUNTER_SLOTS):
            with DeviceContext() as extra_ctx:
                test_splitk_matches_single_k[2](
                    extra_ctx, 42, Idx[1024], Idx[6144]
                )

        # Heuristic-covered shape (M <= 8192): exercises the Mojo block-scaled
        # kernel path and guards against a regression there.
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, 4096, Idx[128], Idx[6144], expect_heuristic_hit=True
        )

        # Small-M decode regime: the heuristic routes to the small-BN kernel.
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, 16, Idx[128], Idx[6144], expect_heuristic_hit=True
        )

        # Decode-regime dense shapes (M3.1 shared expert and fused QKV). At
        # these M compute closures run separately except on small-BN; store
        # redirects stay fused. Check both against the same reference.
        for m in [8, 16, 36, 130]:
            test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
                ctx, m, Idx[3072], Idx[6144], expect_heuristic_hit=True
            )
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, 36, Idx[6144], Idx[3072], expect_heuristic_hit=True
        )
        # The same shapes at prefill M, where the compute closure also runs
        # separately; 513 and 4097 are ragged against every tile size.
        for m in [513, 4097]:
            test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
                ctx, m, Idx[3072], Idx[6144], expect_heuristic_hit=True
            )
            test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
                ctx, m, Idx[6144], Idx[3072], expect_heuristic_hit=True
            )
        # Float32 output from the 2-SM 256 x 256 (one accumulator stage) and
        # 256 x 128 (two) tiles the prefill path writes its closure input
        # with, at ragged and aligned M.
        for m in [513, 4097]:
            test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16, fp32_mma_n=256](
                ctx, m, Idx[3072], Idx[6144], expect_heuristic_hit=False
            )
            test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16, fp32_mma_n=128](
                ctx, m, Idx[6144], Idx[3072], expect_heuristic_hit=False
            )
        # m in (8, 16] with N past one wave of SM tiles skips the small-BN
        # kernel.
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, 12, Idx[9856], Idx[6144], expect_heuristic_hit=True
        )

        # A closure that needs column vectors, on a small-BN config, below
        # and above the 512-row split, and at a size where the heuristic swaps
        # A and B.
        for m in [8, 300, 513, 2053]:
            test_mxfp8_dispatch[
                .float8_e4m3fn, .bfloat16, check_vector_compute=True
            ](ctx, m, Idx[2048], Idx[1280], expect_heuristic_hit=False)

        # The same closure changing only the last 64 columns of each
        # 512-column head, as the RoPE tail does, so a separate pass visits
        # only those. Decode and prefill rows at the q projection's width,
        # with prime and ragged counts.
        for m in [1, 7, 48, 144, 300, 513, 577, 2053]:
            test_mxfp8_dispatch[
                .float8_e4m3fn,
                .bfloat16,
                check_vector_compute=True,
                col_period=512,
                col_start=448,
            ](ctx, m, Idx[32768], Idx[1280], expect_heuristic_hit=False)
        # A pass told the changed columns start 16 late must fail, both on a
        # config that swaps A and B and on one below the 512-row split.
        for m in [48, 300]:
            with assert_raises():
                test_mxfp8_dispatch[
                    .float8_e4m3fn,
                    .bfloat16,
                    check_vector_compute=True,
                    col_period=512,
                    col_start=448,
                    pass_col_start=464,
                ](ctx, m, Idx[32768], Idx[1280], expect_heuristic_hit=False)

        # KERN-3024: 30k-token prefill. The heuristic has no config for this
        # M, so the dispatcher must fall back to the vendor (cuBLASLt) MXFP8
        # block-scaled matmul instead of raising.
        test_mxfp8_dispatch[.float8_e4m3fn, .bfloat16](
            ctx, 30000, Idx[128], Idx[6144], expect_heuristic_hit=False
        )

    print("\n=== ALL TESTS PASSED ===\n")
