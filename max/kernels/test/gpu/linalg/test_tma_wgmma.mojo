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

from std.sys import size_of

import linalg.matmul.vendor.blas as vendor_blas
from max.gpu import warp_id, lane_id
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu import block_idx, thread_idx
from layout import Coord, Idx, TensorLayout, TileTensor, coord, row_major
from layout.tile_tensor import stack_allocation
from layout._fillers import arange
from layout._host_device_tile_tensor import HostDeviceTileTensor
from layout.tile_io import copy_local_to_dram
from layout.tensor_core_async import (
    TensorCoreAsync,
    tile_layout_k_major_typed,
    tile_layout_mn_major_typed,
    warpgroup_fence,
)
from layout.tma_async import (
    SharedMemBarrier,
    TMATensorTile,
    create_tensor_tile,
)
from std.memory import unsafe_stack_allocation
from std.testing import assert_almost_equal

from std.utils.coord import DynamicCoord
from std.utils.index import IndexList
from std.utils.numerics import get_accum_type


comptime _ARegTile[dtype: DType, num_frags: Int, frag_size: Int] = TileTensor[
    dtype,
    type_of(row_major[num_frags, frag_size]()),
    MutUntrackedOrigin,
    address_space=.local,
]


@inline(.always)
def _load_a_reg_tile[
    dtype: DType, BM: Int, BK: Int, wgmma_shape: DynamicCoord[.int, 3]
](smem_tile: TileTensor[dtype, address_space=.shared, ...]) -> _ARegTile[
    dtype,
    (BM // wgmma_shape[0]) * (BK // wgmma_shape[2]),
    wgmma_shape[0] * wgmma_shape[2] // 128,
]:
    """Loads the warp group's A fragments for every WGMMA from shared memory.

    Row `m_mma + k_mma * num_m_mmas` of the result holds one fragment in the
    register order the 16-bit `wgmma.m64nNk16` A operand expects: the lane's
    pair at (row, col), then (row + 8, col), (row, col + 8), (row + 8, col + 8)
    with row = 16 * warp + lane // 4 and col = 2 * (lane % 4).
    """
    comptime WGMMA_M = wgmma_shape[0]
    comptime WGMMA_K = wgmma_shape[2]
    comptime assert WGMMA_M == 64 and WGMMA_K == 16 and size_of[dtype]() == 2
    comptime num_m_mmas = BM // WGMMA_M
    comptime num_k_mmas = BK // WGMMA_K
    comptime frag_size = WGMMA_M * WGMMA_K // 128

    var ret = stack_allocation[dtype=dtype, address_space=.local, alignment=16](
        row_major[num_m_mmas * num_k_mmas, frag_size]()
    )

    var lane = Int(lane_id())
    var row = Int(warp_id()) * (WGMMA_M // 4) + lane // 4
    var col = (lane % 4) * 2

    comptime for m_mma in range(num_m_mmas):
        comptime for k_mma in range(num_k_mmas):
            comptime r_id = m_mma + k_mma * num_m_mmas
            comptime for i in range(4):
                var r = m_mma * WGMMA_M + row + (i % 2) * 8
                var c = k_mma * WGMMA_K + col + (i // 2) * 8
                ret.store(
                    (Idx[r_id], Idx[2 * i]),
                    smem_tile.load[width=2]((r, c)),
                )
    return ret


@__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
def tma_wgmma_kernel[
    CLayout: TensorLayout,
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    block_tile_shape: Coord[Int, Int, Int],
    wgmma_shape: DynamicCoord[.int, 3],
    transpose_b: Bool = True,
    a_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    b_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    a_smem: Bool = True,
    c_origin: MutOrigin,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    c: TileTensor[c_type, CLayout, c_origin],
    num_iters_dev: Int32,
):
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime if transpose_b:
        _tma_wgmma_body[
            tile_layout_k_major_typed[b_type, BN, BK, b_swizzle],
            a_type,
            b_type,
            c_type,
            a_tile_shape,
            a_desc_shape,
            b_tile_shape,
            b_desc_shape,
            block_tile_shape,
            wgmma_shape,
            transpose_b=transpose_b,
            a_swizzle=a_swizzle,
            b_swizzle=b_swizzle,
            a_smem=a_smem,
        ](a_tma_op, b_tma_op, c, num_iters_dev)
    else:
        _tma_wgmma_body[
            tile_layout_mn_major_typed[b_type, BN, BK, b_swizzle],
            a_type,
            b_type,
            c_type,
            a_tile_shape,
            a_desc_shape,
            b_tile_shape,
            b_desc_shape,
            block_tile_shape,
            wgmma_shape,
            transpose_b=transpose_b,
            a_swizzle=a_swizzle,
            b_swizzle=b_swizzle,
            a_smem=a_smem,
        ](a_tma_op, b_tma_op, c, num_iters_dev)


@inline(.always)
def _tma_wgmma_body[
    CLayout: TensorLayout,
    BSmemLayout: TensorLayout,
    //,
    b_smem_layout: BSmemLayout,
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    block_tile_shape: Coord[Int, Int, Int],
    wgmma_shape: DynamicCoord[.int, 3],
    transpose_b: Bool = True,
    a_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    b_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    a_smem: Bool = True,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    c: TileTensor[mut=True, c_type, CLayout, _],
    num_iters_dev: Int32,
):
    comptime assert c.rank == c.flat_rank == 2
    comptime assert type_of(c).LayoutType.shape_known
    var num_iters = Int(num_iters_dev)
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime num_m_mmas = BM // wgmma_shape[0]
    comptime num_n_mmas = BN // wgmma_shape[1]

    comptime a_smem_layout = tile_layout_k_major_typed[
        a_type, BM, BK, a_swizzle
    ]
    comptime assert type_of(a_smem_layout).all_dims_known
    comptime assert BSmemLayout.all_dims_known

    var a_smem_tile = TileTensor[address_space=.shared](
        unsafe_stack_allocation[
            BM * BK,
            Scalar[a_type],
            address_space=.shared,
            alignment=128,
        ](),
        a_smem_layout,
    )

    var b_smem_tile = TileTensor[address_space=.shared](
        unsafe_stack_allocation[
            BN * BK,
            Scalar[b_type],
            address_space=.shared,
            alignment=128,
        ](),
        b_smem_layout,
    )

    comptime accum_type = get_accum_type[a_type]()
    var wgmma_op = TensorCoreAsync[
        accum_type,
        a_type,
        b_type,
        wgmma_shape,
        a_swizzle=a_swizzle,
        b_swizzle=b_swizzle,
        transpose_b=transpose_b,
    ]()

    comptime c_frag_size = wgmma_shape[0] * wgmma_shape[1] // 128
    var c_reg_tile = stack_allocation[
        dtype=accum_type, address_space=.local, alignment=16
    ](row_major[num_m_mmas * num_n_mmas, c_frag_size]())

    _ = c_reg_tile.fill(0.0)

    comptime a_expected_bytes = BM * BK * size_of[a_type]()
    comptime b_expected_bytes = BN * BK * size_of[b_type]()
    comptime expected_bytes = a_expected_bytes + b_expected_bytes

    var mbar = unsafe_stack_allocation[
        1,
        SharedMemBarrier,
        address_space=.shared,
        alignment=8,
    ]()
    if thread_idx.x == 0:
        mbar[0].init()

    var phase: UInt32 = 0

    for i in range(num_iters):
        if thread_idx.x == 0:
            mbar[0].expect_bytes(Int32(expected_bytes))
            a_tma_op.async_copy(
                a_smem_tile,
                mbar[0],
                (i * BK, block_idx.y * BM),
            )
            b_tma_op.async_copy(
                b_smem_tile,
                mbar[0],
                (
                    i * BK,
                    block_idx.x * BN,
                )
                if transpose_b
                else (
                    block_idx.x * BN,
                    i * BK,
                ),
            )

        # Ensure all threads sees initialized mbarrier
        barrier()

        mbar[0].wait(phase)
        phase ^= 1

        warpgroup_fence(c_reg_tile)
        wgmma_op.arrive()

        comptime if a_smem:
            wgmma_op.wgmma(a_smem_tile, b_smem_tile, c_reg_tile)
        else:
            var a_reg_tile = _load_a_reg_tile[a_type, BM, BK, wgmma_shape](
                a_smem_tile
            )
            wgmma_op.wgmma(a_reg_tile, b_smem_tile, c_reg_tile)
        wgmma_op.commit_group()
        warpgroup_fence(c_reg_tile)
        wgmma_op.wait_group()

        barrier()

    var c_gmem_tile = c.tile[BM, BN](block_idx.y, block_idx.x)

    comptime for m_mma in range(num_m_mmas):
        comptime for n_mma in range(num_n_mmas):
            comptime mma_id = n_mma * num_m_mmas + m_mma

            # (m_mma, n_mma) is coordinates for a warp group's tile.
            # A warp group is 4x1 warps.
            var warp_tile = c_gmem_tile.tile[
                wgmma_shape[0] // 4, wgmma_shape[1]
            ](m_mma * 4 + warp_id(), n_mma)

            # Tile at (mma_id, 0) is a long vector containing all fragments
            # for this warp.
            var c_frag = c_reg_tile.tile[1, c_frag_size](mma_id, 0)
            var c_output_frag = stack_allocation[
                dtype=c_type, address_space=.local, alignment=16
            ](row_major[1, c_frag_size]())

            # Scalar views avoid requiring wider SIMD alignment on C registers.
            comptime for i in range(c_frag_size):
                c_output_frag.tile[1, 1](0, i).copy_from(
                    c_frag.tile[1, 1](0, i)
                )

            # A warp is organized as row_major(8, 4) and each thread owns 2 contiguous
            # elementwise. This pattern repeats to fill the warp tile.
            copy_local_to_dram[row_major[8, 4]()](
                warp_tile.vectorize[1, 2](), c_output_frag.vectorize[1, 2]()
            )


def test_tma_wgmma[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    prob_shape: IndexList[3],
    block_tile_shape: Coord[Int, Int, Int],
    wgmma_shape: DynamicCoord[.int, 3],
    transpose_b: Bool = True,
    a_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    b_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
    a_smem: Bool = True,
](ctx: DeviceContext) raises:
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]

    comptime WGMMA_M = wgmma_shape[0]
    comptime WGMMA_N = wgmma_shape[1]
    comptime WGMMA_K = wgmma_shape[2]

    print(
        "wgmma_"
        + ("s" if a_smem else "r")
        + "s_bf16_bf16_f32 block tile "
        + String(block_tile_shape)
        + " transb="
        + String(transpose_b)
        + "; inst shape "
        + String(wgmma_shape)
        + " A "
        + String(a_swizzle)
        + " B "
        + String(b_swizzle)
    )

    comptime M = prob_shape[0]
    comptime N = prob_shape[1]
    comptime K = prob_shape[2]

    var a = HostDeviceTileTensor[a_type](row_major[M, K](), ctx)
    arange(a.host_tensor())

    var b = HostDeviceTileTensor[b_type](
        row_major[N if transpose_b else K, K if transpose_b else N](), ctx
    )
    arange(b.host_tensor())

    var c = HostDeviceTileTensor[c_type](row_major[M, N](), ctx)

    var c_ref = HostDeviceTileTensor[c_type](row_major[M, N](), ctx)

    a.to_device()
    b.to_device()

    var a_tma_op = create_tensor_tile[coord[BM, BK], swizzle_mode=a_swizzle](
        ctx, a.device_tensor()
    )
    var b_tma_op = create_tensor_tile[
        coord[BN if transpose_b else BK, BK if transpose_b else BN],
        swizzle_mode=b_swizzle,
    ](ctx, b.device_tensor())

    var c_tt = c.device_tensor()
    comptime kernel = tma_wgmma_kernel[
        type_of(row_major[M, N]()),
        a_type,
        b_type,
        c_type,
        type_of(a_tma_op).tile_shape,
        type_of(a_tma_op).desc_shape,
        type_of(b_tma_op).tile_shape,
        type_of(b_tma_op).desc_shape,
        block_tile_shape,
        wgmma_shape,
        transpose_b=transpose_b,
        a_swizzle=a_swizzle,
        b_swizzle=b_swizzle,
        a_smem=a_smem,
        c_origin=c_tt.origin,
    ]

    ctx.enqueue_function[kernel](
        a_tma_op,
        b_tma_op,
        c_tt,
        Int32(K // BK),
        grid_dim=(N // BN, M // BM),
        block_dim=(128),
    )

    vendor_blas.matmul(
        ctx,
        c_ref.device_tensor(),
        a.device_tensor(),
        b.device_tensor(),
        c_row_major=True,
        transpose_b=transpose_b,
    )

    ctx.synchronize()

    c.to_host()
    c_ref.to_host()
    var c_host = c.host_tensor()
    var c_host_ref = c_ref.host_tensor()

    for m in range(M):
        for n in range(N):
            assert_almost_equal(
                c_host[m, n], c_host_ref[m, n], atol=1e-3, rtol=1e-4
            )

    _ = a^
    _ = b^
    _ = c^
    _ = c_ref^


def main() raises:
    with DeviceContext() as ctx:
        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (128, 16, 32),
            (128, 16, 32),
            (64, 8, 16),
        ](ctx)

        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (64, 8, 64),
            (64, 8, 64),
            (64, 8, 16),
        ](ctx)

        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (64, 8, 64),
            (64, 8, 64),
            (64, 8, 16),
            a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
            b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
        ](ctx)

        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (128, 16, 32),
            (128, 16, 32),
            (64, 8, 16),
            a_swizzle=TensorMapSwizzle.SWIZZLE_64B,
            b_swizzle=TensorMapSwizzle.SWIZZLE_64B,
        ](ctx)

        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (128, 16, 16),
            (128, 16, 16),
            (64, 8, 16),
            a_swizzle=TensorMapSwizzle.SWIZZLE_32B,
            b_swizzle=TensorMapSwizzle.SWIZZLE_32B,
        ](ctx)

        comptime for log2BN in range(6, 8):
            comptime BN = 1 << log2BN
            test_tma_wgmma[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                (128, 256, 64),
                (64, BN, 64),
                (64, 64, 16),
                a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                transpose_b=True,
            ](ctx)

            test_tma_wgmma[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                (128, 256, 64),
                (64, BN, 64),
                (64, 64, 16),
                a_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                transpose_b=False,
            ](ctx)

            test_tma_wgmma[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                (128, 256, 16),
                (64, BN, 16),
                (64, 64, 16),
                a_swizzle=TensorMapSwizzle.SWIZZLE_NONE,
                b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                transpose_b=False,
            ](ctx)

            test_tma_wgmma[
                .bfloat16,
                .bfloat16,
                .bfloat16,
                (128, 256, 16),
                (64, BN, 16),
                (64, 64, 16),
                a_swizzle=TensorMapSwizzle.SWIZZLE_NONE,
                b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
                a_smem=False,
                transpose_b=False,
            ](ctx)

        test_tma_wgmma[
            .bfloat16,
            .bfloat16,
            .bfloat16,
            (64, 8, 64),
            (64, 8, 64),
            (64, 8, 16),
            a_swizzle=TensorMapSwizzle.SWIZZLE_NONE,
            b_swizzle=TensorMapSwizzle.SWIZZLE_128B,
            a_smem=False,
            transpose_b=True,
        ](ctx)
