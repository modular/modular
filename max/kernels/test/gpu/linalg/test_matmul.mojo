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
# mojo build --debug-level=full --mcmodel=medium --large-data-threshold=1048576
# to build this file if running into linking issues with large PTX kernels.

from std.sys import (
    bit_width_of,
    simd_width_of,
    size_of,
)

import linalg.matmul.vendor.blas as vendor_blas
from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext
from layout import Coord, Idx, TileTensor, row_major, coord_to_index_list
from layout._fillers import arange as arange, random
from linalg.matmul.gpu import _matmul_gpu, multistage_gemm
from linalg.utils_gpu import MatmulConfig
from test_utils.math import ulp_distance
from std.testing import assert_almost_equal

from std.utils import IndexList
from std.utils.index import Index


comptime epilogue_func_type = def[
    dtype: DType, width: SIMDLength, *, alignment: Int = 1
](IndexList[2], IndexList[2], SIMD[dtype, width]) thin -> SIMD[dtype, width]


@inline(.always)
def epilogue_test_fn[
    dtype: DType, width: SIMDLength, *, alignment: Int = 1
](
    idx: IndexList[2],
    dim_space: IndexList[2],
    val: SIMD[dtype, width],
) -> SIMD[
    dtype, width
]:
    var bias = SIMD[dtype, width](0)

    comptime for i in range(width):
        bias[i] = (
            0.5
            + Float64(idx[0] + idx[1] + i)
            / Float64(dim_space[0] + dim_space[1])
        ).cast[dtype]()

    return val + bias


def select_max_ulp_distance[
    lambda_fn: Optional[epilogue_func_type]
](max_ulp_distance: Optional[Int]) -> Int:
    if case .some(max_ulp_distance) = max_ulp_distance:
        return max_ulp_distance
    else:
        comptime if lambda_fn:
            return 4
        return 2


def test[
    dtype: DType,
    /,
    *,
    N: Int,
    K: Int,
    transpose_b: Bool = False,
    arange_a: Bool = False,
    arange_b: Bool = False,
    lambda_fn: Optional[epilogue_func_type] = None,
    config: Optional[MatmulConfig[dtype, dtype, dtype, transpose_b]] = None,
](
    ctx: DeviceContext,
    m: Int,
    n: Int,
    k: Int,
    rtol: Float64 = 1e-3 if dtype == .float32 else 1e-2,
    max_ulp_distance: Optional[Int] = None,
) raises:
    print(m, "x", n, "x", k)

    var a_size = m * k
    var b_size = n * k if transpose_b else k * n
    var c_size = m * n

    # Host allocations
    var a_host_ptr = ctx.enqueue_create_host_buffer[dtype](a_size)
    var b_host_ptr = ctx.enqueue_create_host_buffer[dtype](b_size)
    var c_host_ptr = ctx.enqueue_create_host_buffer[dtype](c_size)
    var c_host_ref_ptr = ctx.enqueue_create_host_buffer[dtype](c_size)

    var a_host = TileTensor(
        a_host_ptr,
        row_major(m, Idx[K]),
    )
    var b_host = TileTensor(
        b_host_ptr,
        row_major(
            Idx[N if transpose_b else K],
            Idx[K if transpose_b else N],
        ),
    )
    var c_host = TileTensor(
        c_host_ptr,
        row_major(m, Idx[N]),
    )
    var c_host_ref = TileTensor(
        c_host_ref_ptr,
        row_major(m, Idx[N]),
    )

    # Device allocations
    var a_device_buffer = ctx.enqueue_create_buffer[dtype](a_size)
    var b_device_buffer = ctx.enqueue_create_buffer[dtype](b_size)
    var c_device_buffer = ctx.enqueue_create_buffer[dtype](c_size)
    var c_device_ref_buffer = ctx.enqueue_create_buffer[dtype](c_size)

    var a_device = TileTensor(
        a_device_buffer,
        row_major(m, Idx[K]),
    )
    var b_device = TileTensor(
        b_device_buffer,
        row_major(
            Idx[N if transpose_b else K],
            Idx[K if transpose_b else N],
        ),
    )
    var c_device = TileTensor(
        c_device_buffer,
        row_major(m, Idx[N]),
    )
    var c_device_ref = TileTensor(
        c_device_ref_buffer,
        row_major(m, Idx[N]),
    )

    # Initialize matmul operands
    comptime if arange_a:
        arange(a_host)
    else:
        random(a_host)

    comptime if arange_b:
        arange(b_host)
    else:
        random(b_host)

    _ = c_host.fill(0)
    _ = c_host_ref.fill(0)

    # Move operands to the Device
    ctx.enqueue_copy(a_device_buffer, a_host_ptr)
    ctx.enqueue_copy(b_device_buffer, b_host_ptr)
    ctx.enqueue_copy(c_device_buffer, c_host_ptr)
    ctx.enqueue_copy(c_device_ref_buffer, c_host_ref_ptr)

    comptime if case .some(func) = lambda_fn:

        def compute_fn[
            _dtype: DType, width: SIMDLength, *, alignment: Int
        ](idx: Coord, val: SIMD[_dtype, width]) {var m, var n} -> SIMD[
            _dtype, width
        ]:
            comptime assert (
                idx.rank == 2
            ), "the matmul epilogue contract is rank 2"
            return func(
                IndexList[2](Int(idx[0]), Int(idx[1])),
                (m, n),
                val,
            )

        comptime if case .some(cfg) = config:
            multistage_gemm[
                transpose_b=transpose_b,
                config=cfg,
            ](
                c_device,
                a_device,
                b_device,
                compute_fn,
                ctx,
            )
        else:
            _matmul_gpu[
                use_tensor_core=True,
                transpose_b=transpose_b,
            ](
                c_device,
                a_device,
                b_device,
                compute_fn,
                ctx,
            )
    else:
        comptime if case .some(cfg) = config:
            multistage_gemm[
                transpose_b=transpose_b,
                config=cfg,
            ](
                c_device,
                a_device,
                b_device,
                ctx,
            )
        else:
            _matmul_gpu[
                use_tensor_core=True,
                transpose_b=transpose_b,
            ](
                c_device,
                a_device,
                b_device,
                ctx,
            )

    ctx.synchronize()

    vendor_blas.matmul(
        ctx,
        c_device_ref,
        a_device,
        b_device,
        c_row_major=True,
        transpose_b=transpose_b,
    )

    comptime pack_size = simd_width_of[dtype, target=ctx.target]()

    @inline(.always)
    def func[simd_width: Int, alignment: Int = 1](idx0: Coord) {var}:
        var val = c_device_ref.load[width=simd_width](idx0)

        var update_val = val

        comptime if case .some(element_lambda) = lambda_fn:
            update_val = element_lambda(
                rebind[IndexList[2]](coord_to_index_list(idx0)), (m, n), val
            )

        c_device_ref.store[alignment=alignment * size_of[dtype]()](
            idx0, update_val
        )

    comptime if lambda_fn:
        elementwise[pack_size](
            func,
            (m, n),
            ctx,
        )
    ctx.synchronize()

    ctx.enqueue_copy(c_host_ptr, c_device_buffer)
    ctx.enqueue_copy(c_host_ref_ptr, c_device_ref_buffer)
    ctx.synchronize()

    var _max_ulp_distance = select_max_ulp_distance[lambda_fn](max_ulp_distance)
    for mi in range(m):
        for ni in range(n):
            var expect = c_host_ref[mi, ni][0]
            var actual = c_host[mi, ni][0]

            comptime if bit_width_of[dtype]() <= 16:
                var ulp_dist = ulp_distance(actual, expect)
                if ulp_dist <= _max_ulp_distance:
                    continue

            assert_almost_equal(actual, expect, rtol=rtol)

    # Cleanup
    _ = a_device_buffer^
    _ = b_device_buffer^
    _ = c_device_buffer^
    _ = c_device_ref_buffer^


def main() raises:
    with DeviceContext() as ctx:
        print("===> tfloat32-float32 mma")
        test[
            .float32,
            arange_a=True,
            arange_b=True,
            N=Int(12288),
            K=Int(4096),
        ](ctx, 512, 12288, 4096)
        test[.float32, arange_a=True, N=Int(384), K=Int(128)](
            ctx, 256, 384, 128
        )
        test[.float32, arange_b=True, N=Int(4096), K=Int(4096)](
            ctx, 128, 4096, 4096
        )
        test[
            .float32,
            arange_a=True,
            arange_b=True,
            N=Int(12288),
            K=Int(4096),
        ](ctx, 512, 12288, 4096)
        test[.float32, N=Int(4096), K=Int(11008)](ctx, 23, 4096, 11008)
        test[.float32, N=Int(4096), K=Int(12288)](ctx, 67, 4096, 12288)
        test[.float32, N=Int(4096), K=Int(4096)](ctx, 555, 4096, 4096)
        # The split-K outlier rows, one M per row.
        for m in [1, 37, 67, 131]:
            test[.float32, transpose_b=True, N=Int(512), K=Int(5120)](
                ctx, m, 512, 5120
            )

        print("===> bfloat16-float32 mma")
        test[
            .bfloat16,
            arange_a=True,
            transpose_b=True,
            config=MatmulConfig[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                transpose_b=True,
            ](
                block_tile_shape=(Int(64), Int(128), Int(64)),
                warp_tile_shape=(Int(16), Int(128), Int(64)),
                num_pipeline_stages=3,
            ),
            N=Int(128),
            K=Int(128),
        ](ctx, 100, 128, 128)
        test[.bfloat16, arange_b=True, N=Int(12288), K=Int(3072)](
            ctx, 1024, 12288, 3072
        )
        test[
            .bfloat16,
            arange_a=True,
            arange_b=True,
            N=Int(5120),
            K=Int(3072),
        ](ctx, 1024, 5120, 3072)
        test[.bfloat16, N=Int(3072), K=Int(32768)](ctx, 1024, 3072, 32768)
        test[.bfloat16, N=Int(3072), K=Int(3072)](ctx, 1024, 3072, 3072)
        # On SM100 these (N, K) take the SM100 GEMM at M 1 instead of GEMV.
        test[.bfloat16, transpose_b=True, N=Int(32768), K=Int(1280)](
            ctx, 1, 32768, 1280
        )
        test[.bfloat16, transpose_b=True, N=Int(4096), K=Int(1280)](
            ctx, 1, 4096, 1280
        )
        test[.bfloat16, transpose_b=True, N=Int(4096), K=Int(1280)](
            ctx, 3, 4096, 1280
        )

        comptime if ctx.target.is_nvidia_gpu():
            test[
                .bfloat16,
                transpose_b=True,
                config=MatmulConfig[
                    .bfloat16,
                    .bfloat16,
                    .bfloat16,
                    transpose_b=True,
                ](
                    block_tile_shape=(Int(16), Int(64), Int(64)),
                    warp_tile_shape=(Int(16), Int(64), Int(32)),
                    num_pipeline_stages=3,
                    num_k_partitions=1,
                    num_warp_k_partitions=2,
                ),
                N=Int(4096),
                K=Int(4096),
            ](ctx, 32, 4096, 4096)
            test[
                .bfloat16,
                transpose_b=True,
                config=MatmulConfig[
                    .bfloat16,
                    .bfloat16,
                    .bfloat16,
                    transpose_b=True,
                ](
                    block_tile_shape=(Int(32), Int(64), Int(32)),
                    warp_tile_shape=(Int(16), Int(64), Int(32)),
                    num_pipeline_stages=3,
                    num_k_partitions=1,
                    num_warp_k_partitions=4,
                ),
                N=Int(4096),
                K=Int(4096),
            ](ctx, 32, 4096, 4096)

        print("===> tfloat32-float32 mma with epilogue")
        test[
            .float32,
            lambda_fn=epilogue_test_fn,
            N=Int(3072),
            K=Int(3072),
        ](ctx, 999, 3072, 3072)
        test[
            .float32,
            lambda_fn=epilogue_test_fn,
            N=Int(12288),
            K=Int(2048),
        ](ctx, 777, 12288, 2048)

        print("===> bfloat16-float32 mma with epilogue")
        # Our default split-k reduction precision is output precision. For
        # bfloat16, we need a larger tolerance since the reference may reduce
        # in float32.
        test[
            .bfloat16,
            arange_a=True,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            config=MatmulConfig[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                transpose_b=True,
            ](
                block_tile_shape=(Int(64), Int(128), Int(64)),
                warp_tile_shape=(Int(16), Int(128), Int(64)),
                num_pipeline_stages=3,
            ),
            N=Int(128),
            K=Int(128),
        ](ctx, 100, 128, 128)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(3072),
            K=Int(12288),
        ](ctx, 14, 3072, 12288, rtol=2e-2)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(12288),
            K=Int(3072),
        ](ctx, 33, 12288, 3072)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(5120),
            K=Int(3072),
        ](ctx, 101, 5120, 3072)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(3072),
            K=Int(32768),
        ](ctx, 400, 3072, 32768, rtol=2e-2)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(3072),
            K=Int(3072),
        ](ctx, 910, 3072, 3072)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(6144),
            K=Int(4096),
        ](ctx, 50, 6144, 4096)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(4096),
            K=Int(4096),
        ](ctx, 22, 4096, 4096)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(28672),
            K=Int(4096),
        ](ctx, 88, 28672, 4096)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(4096),
            K=Int(14336),
        ](ctx, 100, 4096, 14336)
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(128256),
            K=Int(4096),
        ](ctx, 600, 128256, 4096)

        # Unaligned N: N * size_of(bfloat16) % 16 != 0, so a tile GEMM's TMA
        # output descriptor is misaligned and the dispatcher has to route
        # around it. At m <= 64 the split-K GEMV takes these, odd N included.
        # The three m values land in its three tile_m bands.
        print("===> bfloat16 unaligned N")
        test[.bfloat16, transpose_b=True, N=Int(258), K=Int(4096)](
            ctx, 6, 258, 4096
        )
        test[.bfloat16, transpose_b=True, N=Int(258), K=Int(4096)](
            ctx, 12, 258, 4096
        )
        test[.bfloat16, transpose_b=True, N=Int(258), K=Int(4096)](
            ctx, 64, 258, 4096
        )
        test[.bfloat16, transpose_b=True, N=Int(257), K=Int(4096)](
            ctx, 6, 257, 4096
        )
        test[.bfloat16, transpose_b=True, N=Int(514), K=Int(4096)](
            ctx, 32, 514, 4096
        )

        print("===> bfloat16 small N")
        test[.bfloat16, transpose_b=True, N=Int(32), K=Int(5120)](
            ctx, 3, 32, 5120
        )
        test[.bfloat16, transpose_b=True, N=Int(128), K=Int(512)](
            ctx, 5, 128, 512
        )
        # GLM-5.3-Flash's KDA low-rank (N 128) and TP4 per-rank beta (N 16)
        # projections at speculative-verify M: every row, ragged M included.
        for m in [2, 3, 4, 7, 8, 16, 17, 20, 24, 25, 28, 33, 40, 61, 64]:
            test[.bfloat16, transpose_b=True, N=Int(128), K=Int(4096)](
                ctx, m, 128, 4096
            )
        for m in [2, 3, 4, 5, 16, 33, 64]:
            test[.bfloat16, transpose_b=True, N=Int(16), K=Int(4096)](
                ctx, m, 16, 4096
            )
        # GLM-5.3's o_proj (N 6144, K 16384) and shared-expert down projection
        # (N 6144, K 2048) at DP8 MTP5 verify M: every row's edges, ragged M
        # included, and the shapes the rows leave to the heuristic.
        for m in [16, 17, 23, 31, 32, 64, 65, 79, 80, 81, 95, 96, 97]:
            test[.bfloat16, transpose_b=True, N=Int(6144), K=Int(16384)](
                ctx, m, 6144, 16384
            )
            test[.bfloat16, transpose_b=True, N=Int(6144), K=Int(2048)](
                ctx, m, 6144, 2048
            )
        for m in [20, 72, 90]:
            test[
                .bfloat16,
                transpose_b=True,
                lambda_fn=epilogue_test_fn,
                N=Int(6144),
                K=Int(16384),
            ](ctx, m, 6144, 16384)
        # GLM-5.3's q_b (N 16384, K 2048) and fused q_a + kv_a (N 2624,
        # K 6144) projections: the 25-31 row band and its neighbors.
        for m in [24, 25, 30, 31, 32]:
            test[.bfloat16, transpose_b=True, N=Int(16384), K=Int(2048)](
                ctx, m, 16384, 2048
            )
            test[.bfloat16, transpose_b=True, N=Int(2624), K=Int(6144)](
                ctx, m, 2624, 6144
            )
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(2624),
            K=Int(6144),
        ](ctx, 30, 2624, 6144)
        # GLM-5.3's MoE router gate (N 256, K 6144): the split-K row's edges,
        # ragged M included, and the first M past it.
        for m in [1, 2, 31, 33, 72, 97, 144, 192, 193]:
            test[.bfloat16, transpose_b=True, N=Int(256), K=Int(6144)](
                ctx, m, 256, 6144
            )
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(256),
            K=Int(6144),
        ](ctx, 72, 256, 6144)
        # GLM-5.3's indexer key projection (N 128, K 6144): the split-K row's
        # edges, ragged M included, and the first M past it.
        for m in [1, 2, 31, 33, 72, 97, 144, 192, 256, 257]:
            test[.bfloat16, transpose_b=True, N=Int(128), K=Int(6144)](
                ctx, m, 128, 6144
            )
        test[
            .bfloat16,
            transpose_b=True,
            lambda_fn=epilogue_test_fn,
            N=Int(128),
            K=Int(6144),
        ](ctx, 72, 128, 6144)
        # GLM-5.3-Flash's KDA gate up-projections at TP4 (N 2048, K 128): every
        # row's edges, ragged M included, and the first M past the rows.
        for m in [2, 8, 31, 32, 33, 64, 65, 96, 97, 128, 129, 192, 193]:
            test[.bfloat16, transpose_b=True, N=Int(2048), K=Int(128)](
                ctx, m, 2048, 128
            )
        for m in [24, 72, 168]:
            test[
                .bfloat16,
                transpose_b=True,
                lambda_fn=epilogue_test_fn,
                N=Int(2048),
                K=Int(128),
            ](ctx, m, 2048, 128)
