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
"""Tests `tcgen05.mma` B reuse (`.collector::b::fill` / `::lastuse`) on Rubin.

Each CTA owns two 128-row halves of A. For every instruction-K slice the
kernel issues a `keep` MMA on the first half, which loads B from shared memory
and holds it in the collector buffer, then a `reuse` MMA on the second half,
which reads that B from the collector. The two halves accumulate into separate
tensor-memory accumulators. The K loop is a single stage with no warp
specialization: one TMA load, one MMA batch and one barrier round per K tile.

With `cta_group == 2` the M=256 instruction takes 128 rows from each CTA of the
pair, so each CTA's accumulator holds exactly the rows that CTA loaded.
"""

from std.sys import size_of

import linalg.matmul.vendor.blas as vendor_blas
from max.gpu.sync import barrier
from max.gpu.primitives.cluster import (
    block_rank_in_cluster,
    cluster_sync,
    elect_one_sync_with_mask,
)
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu import block_idx, lane_id, warp_id
from max.gpu.memory import external_memory
from max.gpu.compute.arch.mma_nvidia_sm100 import *
from max.gpu.compute.arch.tcgen05 import *
from layout import Coord, TensorLayout, TileTensor, coord, row_major
from layout._fillers import random
from layout._host_device_tile_tensor import HostDeviceTileTensor
from layout.tensor_core_async import tile_layout_k_major_typed
from layout.tma_async import SharedMemBarrier, TMATensorTile, create_tensor_tile
from std.testing import assert_almost_equal

from std.utils.index import IndexList
from std.utils.numerics import get_accum_type, max_finite, min_finite
from std.utils.static_tuple import StaticTuple

# Rows of A per CTA per MMA instruction. A CTA owns two such halves.
comptime HALF_M = 128


@__llvm_metadata(
    `nvvm.cluster_dim`=StaticTuple[Int32, 3](Int32(cta_group), 1, 1)
)
@__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
def tma_umma_b_reuse_kernel[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_tile_shape: Coord,
    b_tile_shape: Coord,
    c_layout: TensorLayout,
    c_origin: MutOrigin,
    a_desc_shape: Coord,
    b_desc_shape: Coord,
    BK: Int,
    MMA_N: Int,
    swizzle: TensorMapSwizzle,
    cta_group: Int,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    c: TileTensor[c_type, c_layout, c_origin],
    num_iters_dev: Int32,
):
    var num_iters = Int(num_iters_dev)
    comptime assert a_type == b_type and a_type == DType.float8_e4m3fn

    comptime MMA_M = HALF_M * cta_group
    comptime MMA_K = 32  # kind::f8f6f4 instruction K for 8-bit inputs.
    comptime BM = 2 * HALF_M  # A rows per CTA: the keep and reuse halves.
    comptime BN = MMA_N // cta_group  # B rows (N) per CTA.

    comptime a_smem_layout = tile_layout_k_major_typed[a_type, BM, BK, swizzle]
    comptime b_smem_layout = tile_layout_k_major_typed[b_type, BN, BK, swizzle]

    comptime a_half_elems = HALF_M * BK
    comptime a_smem_bytes = BM * BK * size_of[a_type]()
    comptime b_smem_bytes = BN * BK * size_of[b_type]()
    # The leader CTA's barrier counts the bytes loaded by every CTA of the
    # pair, since each load is issued with `cta_group`.
    comptime expected_bytes = cta_group * (a_smem_bytes + b_smem_bytes)

    var smem = external_memory[UInt8, address_space=.shared, alignment=8]()
    var a_smem = smem.unsafe_bitcast[Scalar[a_type]]()
    var b_smem = smem.unsafe_offset(a_smem_bytes).unsafe_bitcast[
        Scalar[b_type]
    ]()
    var smem_pool = (
        smem.unsafe_offset(a_smem_bytes)
        .unsafe_offset(b_smem_bytes)
        .unsafe_bitcast[Int64]()
    )
    var tma_mbar = smem_pool.unsafe_bitcast[SharedMemBarrier]()
    var mma_mbar = smem_pool.unsafe_offset(2).unsafe_bitcast[SharedMemBarrier]()
    var ptr_tmem_addr = smem_pool.unsafe_offset(4).unsafe_bitcast[UInt32]()

    comptime accum_type = get_accum_type[a_type]()

    var elect_one_warp = warp_id() == 0
    var elect_one_thread = elect_one_sync_with_mask()
    var elect_one_cta = block_rank_in_cluster() % 2 == 0
    var peer_id = Int(block_rank_in_cluster()) % cta_group
    # Two accumulators of MMA_N columns each: keep half, then reuse half.
    comptime max_tmem_cols = 512
    comptime assert 2 * MMA_N <= max_tmem_cols

    if elect_one_warp:
        tcgen05_alloc[Int32(cta_group)](ptr_tmem_addr, max_tmem_cols)

    barrier()

    if elect_one_warp and elect_one_thread:
        tma_mbar[].init()
        mma_mbar[].init()

    cluster_sync()

    var tma_phase: UInt32 = 0
    var mma_phase: UInt32 = 0
    var tmem_addr = ptr_tmem_addr[]
    var acc_keep = tmem_addr
    var acc_reuse = tmem_addr + UInt32(MMA_N)

    comptime aSBO = type_of(a_smem_layout).static_stride[1] * size_of[a_type]()
    comptime aLBO = type_of(a_smem_layout).static_stride[3] * size_of[a_type]()
    comptime bSBO = type_of(b_smem_layout).static_stride[1] * size_of[b_type]()
    comptime bLBO = type_of(b_smem_layout).static_stride[3] * size_of[b_type]()

    var a0_desc = MMASmemDescriptor.create[aSBO, aLBO, swizzle](a_smem)
    var a1_desc = a0_desc + a_half_elems * size_of[a_type]()
    var b_desc = MMASmemDescriptor.create[bSBO, bLBO, swizzle](b_smem)

    comptime idesc = UMMAInsDescriptor[UMMAKind.KIND_F8F6F4].create[
        accum_type,
        a_type,
        b_type,
        (UInt32(MMA_M), UInt32(MMA_N)),
        transpose_b=True,
    ]()
    # Every CTA of the pair is signalled when the MMAs finish.
    comptime mma_arrive_mask = UInt16((1 << cta_group) - 1)

    var a_row = Int(block_idx.x) * BM
    var b_row = Int(block_idx.y) * MMA_N + peer_id * BN

    for i in range(num_iters):
        if elect_one_warp and elect_one_thread:
            if elect_one_cta:
                tma_mbar[].expect_bytes(Int32(expected_bytes))
            comptime for h in range(2):
                a_tma_op.async_copy[cta_group](
                    TileTensor(
                        a_smem.unsafe_offset(h * a_half_elems),
                        row_major[HALF_M, BK](),
                    ),
                    tma_mbar[],
                    (i * BK, a_row + h * HALF_M),
                )
            b_tma_op.async_copy[cta_group](
                TileTensor(b_smem, row_major[BN, BK]()),
                tma_mbar[],
                (i * BK, b_row),
            )

        if elect_one_cta:
            tma_mbar[].wait(tma_phase)
            tma_phase ^= 1

            if elect_one_warp and elect_one_thread:
                comptime for j in range(BK // MMA_K):
                    comptime k_offset = j * MMA_K * size_of[a_type]()
                    var c_scale = UInt32(0 if i == 0 and j == 0 else 1)
                    # Load B from shared memory and keep it in the collector.
                    mma[cta_group, b_reuse=UMMABReuse.keep](
                        a0_desc + k_offset,
                        b_desc + k_offset,
                        acc_keep,
                        idesc,
                        c_scale,
                    )
                    # Same B descriptor: B comes from the collector.
                    mma[cta_group, b_reuse=UMMABReuse.reuse](
                        a1_desc + k_offset,
                        b_desc + k_offset,
                        acc_reuse,
                        idesc,
                        c_scale,
                    )
                mma_arrive_multicast[cta_group](mma_mbar, mma_arrive_mask)

        mma_mbar[].wait(mma_phase)
        mma_phase ^= 1

    # Epilogue: TMEM lane l holds row l of each 128-row half, so warp w reads
    # rows [32w, 32w + 32) of both accumulators.
    comptime ld_repeat = min(MMA_N, 64)
    comptime num_ld_iters = MMA_N // ld_repeat

    comptime for h in range(2):
        var c_half = c.tile[HALF_M, MMA_N](
            Int(block_idx.x) * 2 + h, Int(block_idx.y)
        )
        comptime for ld_i in range(num_ld_iters):
            var c_frag = tcgen05_ld[
                datapaths=32,
                bits=32,
                repeat=ld_repeat,
                dtype=accum_type,
                pack=False,
                width=ld_repeat,
            ](tmem_addr + UInt32(h * MMA_N + ld_i * ld_repeat))
            tcgen05_load_wait()

            var c_gmem_frag = c_half.tile[32, ld_repeat](
                Int(warp_id()), ld_i
            ).vectorize[1, 2]()
            comptime for v in range(ld_repeat // 2):
                c_gmem_frag[Int(lane_id()), v] = rebind[
                    type_of(c_gmem_frag).ElementType
                ](
                    SIMD[accum_type, 2](
                        rebind[Scalar[accum_type]](c_frag[2 * v]),
                        rebind[Scalar[accum_type]](c_frag[2 * v + 1]),
                    ).cast[c_type]()
                )

    # All warps have finished reading TMEM before it is released.
    barrier()
    if elect_one_warp:
        tcgen05_release_allocation_lock[Int32(cta_group)]()
        tcgen05_dealloc[Int32(cta_group)](tmem_addr, max_tmem_cols)


def test_tma_umma_b_reuse[
    *,
    prob_shape: IndexList[3],
    MMA_N: Int,
    swizzle: TensorMapSwizzle,
    cta_group: Int,
](ctx: DeviceContext) raises:
    comptime ab_type = DType.float8_e4m3fn
    comptime c_type = DType.bfloat16
    comptime BK = swizzle.bytes() // size_of[ab_type]()
    comptime BM = 2 * HALF_M
    comptime BN = MMA_N // cta_group

    comptime M = prob_shape[0]
    comptime N = prob_shape[1]
    comptime K = prob_shape[2]
    comptime assert M % (BM * cta_group) == 0
    comptime assert N % MMA_N == 0
    comptime assert K % BK == 0

    print(
        "cta_group=",
        cta_group,
        " MMA=(",
        HALF_M * cta_group,
        ", ",
        MMA_N,
        ") ",
        swizzle,
        " prob=",
        prob_shape,
        sep="",
    )

    var a = HostDeviceTileTensor[ab_type](row_major[M, K](), ctx)
    random(
        a.host_tensor(), min=min_finite[ab_type](), max=max_finite[ab_type]()
    )
    var b = HostDeviceTileTensor[ab_type](row_major[N, K](), ctx)
    random(
        b.host_tensor(), min=min_finite[ab_type](), max=max_finite[ab_type]()
    )
    var c = HostDeviceTileTensor[c_type](row_major[M, N](), ctx)
    var c_ref = HostDeviceTileTensor[c_type](row_major[M, N](), ctx)

    a.to_device()
    b.to_device()
    var a_dev = a.device_tensor()
    var b_dev = b.device_tensor()
    var c_dev = c.device_tensor()

    var a_tma_op = create_tensor_tile[coord[HALF_M, BK], swizzle_mode=swizzle](
        ctx, a_dev
    )
    var b_tma_op = create_tensor_tile[coord[BN, BK], swizzle_mode=swizzle](
        ctx, b_dev
    )

    # A and B tiles, then the TMA and MMA mbarriers and the TMEM address.
    comptime smem_size = (BM + BN) * BK * size_of[ab_type]() + 16 + 16 + 16

    comptime kernel = tma_umma_b_reuse_kernel[
        ab_type,
        ab_type,
        c_type,
        type_of(a_tma_op).tile_shape,
        type_of(b_tma_op).tile_shape,
        type_of(c_dev).LayoutType,
        c_dev.origin,
        type_of(a_tma_op).desc_shape,
        type_of(b_tma_op).desc_shape,
        BK,
        MMA_N,
        swizzle,
        cta_group,
    ]

    ctx.enqueue_function[kernel](
        a_tma_op,
        b_tma_op,
        c_dev,
        Int32(K // BK),
        grid_dim=(M // BM, N // MMA_N, 1),
        block_dim=(128),
        shared_mem_bytes=smem_size,
    )

    vendor_blas.matmul(
        ctx,
        c_ref.device_tensor(),
        a_dev,
        b_dev,
        c_row_major=True,
        transpose_b=True,
    )
    ctx.synchronize()

    c.to_host()
    c_ref.to_host()
    var c_host = c.host_tensor()
    var c_host_ref = c_ref.host_tensor()
    for m in range(M):
        for n in range(N):
            assert_almost_equal(
                c_host[m, n],
                c_host_ref[m, n],
                atol=0.01,
                rtol=0.01,
                msg=String(m) + ", " + String(n),
            )


def main() raises:
    with DeviceContext() as ctx:
        comptime for swizzle in [
            TensorMapSwizzle.SWIZZLE_32B,
            TensorMapSwizzle.SWIZZLE_64B,
            TensorMapSwizzle.SWIZZLE_128B,
        ]:
            comptime BK = swizzle.bytes()
            # Single CTA: M=128 instruction, two halves per CTA.
            test_tma_umma_b_reuse[
                prob_shape=(512, 256, 4 * BK),
                MMA_N=128,
                swizzle=swizzle,
                cta_group=1,
            ](ctx)
            # CTA pair: M=256 instruction, 128 rows from each CTA.
            test_tma_umma_b_reuse[
                prob_shape=(512, 256, 4 * BK),
                MMA_N=128,
                swizzle=swizzle,
                cta_group=2,
            ](ctx)
            # Widest N: two 256-column accumulators fill TMEM.
            test_tma_umma_b_reuse[
                prob_shape=(1024, 512, 4 * BK),
                MMA_N=256,
                swizzle=swizzle,
                cta_group=2,
            ](ctx)
