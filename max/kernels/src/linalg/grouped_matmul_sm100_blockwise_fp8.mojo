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

"""Provides blockwise-scaled FP8 grouped GEMM kernels for SM100 (B200) GPUs."""

from std.math import ceildiv, gcd
from std.math.uutils import umod, ufloordiv
from std.sys import align_of, inlined_assembly, size_of, simd_width_of
from max.gpu.host.info import B200, H100, MI355X, _is_sm10x_gpu
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id
from std.collections.string.string_span import get_static_string
from max.gpu import WARP_SIZE
from max.gpu.sync import barrier
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from max.gpu.primitives.cluster import (
    block_rank_in_cluster,
    cluster_sync,
    elect_one_sync,
    elect_one_sync_with_mask,
)
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu import (
    block_id_in_cluster,
    thread_idx,
    block_idx,
    lane_id,
    warp_id as get_warp_id,
)
from max.gpu.memory import (
    async_copy,
    external_memory,
    fence_async_view_proxy,
    fence_mbarrier_init,
)
from max.gpu.sync import (
    async_copy_arrive,
    named_barrier,
    named_barrier_arrive,
    syncwarp,
    umma_arrive_leader_cta,
    mbarrier_arrive,
)
from max.gpu.compute.arch.mma_nvidia_sm100 import *
from max.gpu.compute.arch.tcgen05 import *
from layout import (
    coord,
    Coord,
    Idx,
    ImmTileTensor,
    TensorLayout,
    TileTensor,
    TMemEngine,
    TMem16x256bRegisters,
    TMemStorage,
    TMEM_NUM_COLS,
    TMEM_NUM_LANES,
    row_major,
    stack_allocation,
    tmem_cell,
    tmem_copy_async,
    tmem_16x256b,
)
from layout.layout import Layout, upcast, zipped_divide
from layout.swizzle import make_swizzle
from layout.tensor_core_async import tile_layout_k_major_typed
from layout.tma_async import (
    PipelineState,
    SharedMemBarrier,
    TMATensorTile,
    _idx_product,
    create_tensor_tile,
    create_tma_tile,
)
from std.logger import Logger
from linalg.fp8_quantization import naive_blockwise_scaled_fp8_grouped_matmul
from linalg.matmul.gpu.amd.blockwise_scaled_fp8_grouped_matmul_amd import (
    blockwise_scaled_fp8_grouped_matmul_amd,
)

from std.utils.coord import Coord
from std.utils.numerics import get_accum_type
from std.utils.static_tuple import StaticTuple

from .arch.sm100 import MmaOpSM100_SS
from .matmul.gpu.sm100.config import MatmulConfig
from .matmul.gpu.sm100.matmul import WarpRole, consumer_main_loop, stsm_helper
from .matmul.gpu.sm100.pipeline import ProducerConsumerPipeline
from structured_kernels.tile_types import (
    SMemTileArray2D,
)
from .grouped_matmul_tile_scheduler import TileScheduler, warp_scan_pays
from .utils import ElementwiseEpilogueFn, no_epilogue_fn

comptime logger = Logger()

comptime ACCUM_LAYOUT = Layout(
    shape=coord[TMEM_NUM_LANES, TMEM_NUM_COLS],
    stride=coord[1, TMEM_NUM_LANES],
)
"""The whole TMEM allocation as a lane-by-column grid."""
# 32-bit indices: TMEM addresses are 32-bit, so the layout math that
# produces view offsets should not widen them.
comptime AccumTile = TileTensor[
    _,
    type_of(ACCUM_LAYOUT),
    MutAnyOrigin,
    Engine=TMemEngine,
    linear_idx_type=DType.uint32,
]
comptime AccumStorage = TMemStorage[_, MutAnyOrigin]
comptime FRAGMENT_LANES = 16
"""Lanes of the block a `tmem_16x256b` view covers."""


@inline(.always)
def _accum_row[
    mma_shape: Coord[Int, Int, Int], cta_group: Int
](lane: Int) -> Int:
    """Returns the accumulator row stored in TMEM lane `lane`.

    With `cta_group=1` and M=64 each warp uses only the first 16 lanes of
    its quadrant, so row `r` is lane `32 * (r // 16) + r % 16`; every other
    configuration stores row `r` in lane `r`.
    """
    comptime if mma_shape[0] == 64 and cta_group == 1:
        return (lane // WARP_SIZE) * FRAGMENT_LANES + lane % WARP_SIZE
    else:
        return lane


@__llvm_metadata(
    `nvvm.cluster_dim`=StaticTuple[Int32, 3](
        Int32(cluster_shape[0]),
        Int32(cluster_shape[1]),
        Int32(cluster_shape[2]),
    )
)
@__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
@__name(
    t"matmul_sm100_grouped_blockwise_scaled_fp8_1d2d_{a_type}_{b_type}_{c_type}{"_epilogue_fn" if has_epilogue_fn else ""}",
)
def matmul_sm100_grouped_blockwise_scaled_fp8_1d2d_kernel[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    accum_type: DType,
    a_layout: TensorLayout,
    c_layout: TensorLayout,
    a_offsets_layout: TensorLayout,
    expert_ids_layout: TensorLayout,
    a_scales_layout: TensorLayout,
    b_scales_layout: TensorLayout,
    c_static_N: Int,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    block_tile_shape: Coord[Int, Int, Int],
    mma_shape: Coord[Int, Int, Int],
    transpose_b: Bool = True,
    cluster_shape: Coord[Int, Int, Int] = Coord[Int, Int, Int](1, 1, 1),
    a_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    b_swizzle: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_128B,
    num_threads: Int = 128,
    EpilogueFnType: ElementwiseEpilogueFn = type_of(no_epilogue_fn),
    has_epilogue_fn: Bool = False,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    a_offsets: TileTensor[.uint32, a_offsets_layout, ImmAnyOrigin],
    expert_ids: TileTensor[.int32, expert_ids_layout, ImmAnyOrigin],
    c: TileTensor[c_type, c_layout, MutAnyOrigin],
    a_scales: TileTensor[a_scales_type, a_scales_layout, ImmAnyOrigin],
    b_scales: TileTensor[b_scales_type, b_scales_layout, ImmAnyOrigin],
    num_iters: Int32,
    epilogue_fn: EpilogueFnType,
):
    comptime assert a_offsets.flat_rank == expert_ids.flat_rank == 1
    comptime assert c.flat_rank == a_scales.flat_rank == 2
    comptime assert b_scales.flat_rank == 3
    var _num_iters = Int(num_iters)
    comptime assert transpose_b, "Only support transposed B"
    comptime assert num_threads == 128
    comptime assert (
        accum_type == .float32
    ), "Only support float32 for accumulator"

    var expert_idx = block_idx.z
    var M = a_offsets[expert_idx + 1] - a_offsets[expert_idx]
    comptime N = c_static_N
    comptime K = a_layout.static_shape[1]

    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]
    comptime num_m_mmas = BM // MMA_M
    comptime num_n_mmas = BN // MMA_N
    comptime num_k_mmas = BK // MMA_K

    comptime assert N % BN == 0, "N must be divisible by BN"
    comptime assert (
        BN <= BK or gcd(BN, BK) == BN - BK
    ), "BN <= BK or gcd(BN, BK) == BN - BK"

    var a_start_row_vec = a_offsets[expert_idx]
    comptime assert a_start_row_vec.length == 1
    var a_start_row = a_start_row_vec[0]

    var expert_vec = expert_ids[expert_idx]
    comptime assert expert_vec.length == 1

    var expert = expert_vec[0]

    var b_start_row = expert * Int32(N)

    var m_start = block_idx.y * BM
    var n_start = block_idx.x * BN
    var a_m_start = Int(a_start_row) + m_start
    var b_n_start = Int(b_start_row) + n_start
    if m_start >= Int(M) or n_start >= N:
        return

    comptime b_scales_expert = b_scales.static_shape[0]
    comptime b_scales_n = b_scales.static_shape[1]
    comptime b_scales_k = b_scales.static_shape[2]
    comptime a_scales_k = a_scales.static_shape[0]

    var b_scales_2d = b_scales.reshape(
        row_major[b_scales_expert * b_scales_n, b_scales_k]()
    )
    comptime assert b_scales_2d.flat_rank == 2

    comptime assert (
        N % b_scales_n == 0 and K % b_scales_k == 0 and K % a_scales_k == 0
    ), "N and K must be divisible by b_scales.shape[1] and b_scales.shape[2]"

    comptime B_SCALING_BLOCK_N = N // b_scales_n
    comptime B_SCALING_BLOCK_K = K // b_scales_k
    comptime A_SCALING_BLOCK = K // a_scales_k
    comptime assert (
        BK == B_SCALING_BLOCK_K == B_SCALING_BLOCK_N == A_SCALING_BLOCK
    ), String(
        t"Only support SCALING SIZE of 128! got:{BK} {B_SCALING_BLOCK_K} "
        t"{B_SCALING_BLOCK_N} {A_SCALING_BLOCK}"
    )

    comptime a_smem_layout = tile_layout_k_major_typed[
        a_type, BM, BK, swizzle_mode=a_swizzle
    ]
    comptime b_smem_layout = tile_layout_k_major_typed[
        b_type, BN, BK, swizzle_mode=b_swizzle
    ]

    var a_smem = rebind[
        MutPointer[Scalar[a_type], MutAnyOrigin, address_space=.shared]
    ](
        external_memory[
            Scalar[a_type],
            address_space=.shared,
            alignment=128,
            name="tmem_test_dynamic_shared_memory",
        ]()
    )

    comptime a_size = Int(a_smem_layout.product())
    comptime b_size = Int(b_smem_layout.product())
    comptime a_scales_size = BM

    comptime assert (
        (a_size * size_of[a_type]()) % 128
    ) == 0, "preserve alignment"
    comptime assert (
        (b_size * size_of[b_type]()) % 128
    ) == 0, "preserve alignment"
    comptime assert (
        (a_scales_size * size_of[a_scales_type]()) % 16
    ) == 0, "preserve alignment"

    var b_smem = a_smem.unsafe_offset(a_size).unsafe_bitcast[Scalar[b_type]]()

    var a_smem_tile = TileTensor(a_smem, a_smem_layout)
    var b_smem_tile = TileTensor(b_smem, b_smem_layout)

    var ptr_tmem_addr = b_smem.unsafe_offset(b_size).unsafe_bitcast[UInt32]()

    comptime a_expected_bytes = a_size * size_of[a_type]()
    comptime b_expected_bytes = b_size * size_of[b_type]()
    comptime expected_bytes = a_expected_bytes + b_expected_bytes

    var tma_mbar = ptr_tmem_addr.unsafe_offset(2).unsafe_bitcast[
        SharedMemBarrier
    ]()
    var mma_mbar = tma_mbar.unsafe_offset(1)

    if thread_idx.x == 0:
        tma_mbar[].init()
        mma_mbar[].init()

    var tma_phase: UInt32 = 0
    var mma_phase: UInt32 = 0

    var warp_id = get_warp_id()
    var elect_one_warp = ufloordiv(thread_idx.x, WARP_SIZE) == 0
    var elect_one_thread = thread_idx.x == 0
    var elect_one_cta = block_rank_in_cluster() % 2 == 0
    comptime max_tmem_cols = 512

    if elect_one_warp:
        tcgen05_alloc[1](ptr_tmem_addr, max_tmem_cols)

    barrier()

    var tmem_addr = ptr_tmem_addr[]

    var mma_op = MmaOpSM100_SS[
        c_type,
        a_type,
        b_type,
        block_tile_shape,
        mma_shape,
        accum_type=accum_type,
        cta_group=1,
        a_swizzle=a_swizzle,
        b_swizzle=b_swizzle,
        transpose_b=transpose_b,
    ]()

    # final results accumulator regs for C
    comptime c_frag_size = MMA_M * MMA_N // num_threads
    var c_frag = Array[Scalar[accum_type], c_frag_size](
        fill=Scalar[accum_type](0)
    )

    # The accumulator is read 8 columns at a time; a wider fragment would
    # cost registers. Each warp owns one 16-lane block of its quadrant.
    comptime FRAG_COLS = 8
    comptime total_repeat = BN // FRAG_COLS
    comptime FragRegs = TMem16x256bRegisters[FRAG_COLS]
    var accum = AccumTile[accum_type](
        AccumStorage[accum_type](tmem_addr), ACCUM_LAYOUT
    )
    var warp_block_row = 2 * Int(warp_id)

    for k_iter in range(_num_iters):
        if elect_one_thread:
            tma_mbar[].expect_bytes(Int32(expected_bytes))

            var k_start = k_iter * BK
            a_tma_op.async_copy(
                a_smem_tile,
                tma_mbar[],
                (k_start, a_m_start),
            )

            b_tma_op.async_copy(
                b_smem_tile,
                tma_mbar[],
                (k_start, b_n_start) if transpose_b else (
                    b_n_start,
                    k_start,
                ),
            )

        tma_mbar[].wait(tma_phase)
        tma_phase ^= 1

        if elect_one_thread:
            mma_op.mma(
                a_smem_tile,
                b_smem_tile,
                tmem_addr,
                init_c=(True),  # Initialize C on first iteration
            )

            mma_op.commit(mma_mbar)

        mma_mbar[].wait(mma_phase)
        mma_phase ^= 1

        comptime for ld_iter in range(total_repeat):
            var frag_view = tmem_16x256b(
                accum.tile[FRAGMENT_LANES, FRAG_COLS](
                    Coord(warp_block_row, Idx[ld_iter])
                )
            )
            var c_frag_temp = stack_allocation[
                dtype=accum_type, address_space=.local
            ](FragRegs)
            c_frag_temp.copy_from(frag_view)

            var b_scale: Scalar[accum_type]
            var b_scale_m_offset = Int(expert * Int32(b_scales_n))

            comptime if BN != BK:
                var global_n = block_idx.x * BN

                var begin_n = min(BN, BK - umod(global_n, BK))
                comptime end_n = BN  # if N % BN !=0 then it should be  min(BN, N - block_idx.x * BN)

                var idx0 = ufloordiv(global_n, BK)
                var next_n = begin_n if begin_n < end_n else BN

                if ld_iter < (next_n // 8):
                    b_scale = b_scales_2d[b_scale_m_offset + idx0, k_iter].cast[
                        accum_type
                    ]()
                else:
                    b_scale = b_scales_2d[
                        b_scale_m_offset + idx0 + 1, k_iter
                    ].cast[accum_type]()

            else:
                b_scale = b_scales_2d[
                    b_scale_m_offset + block_idx.x, k_iter
                ].cast[accum_type]()

            comptime for i in range(2):
                var local_m = _accum_row[mma_shape, 1](
                    tmem_cell(frag_view, Coord(coord[0, i], Idx[0]))[0]
                )
                # The last tile can extend beyond this expert's scale rows.
                var a_scale = Scalar[accum_type](0)
                if m_start + local_m < Int(M):
                    a_scale = a_scales[k_iter, a_m_start + local_m].cast[
                        accum_type
                    ]()

                var scale = a_scale * b_scale
                var scale_pair = SIMD[accum_type, 2](scale)

                comptime idx = ld_iter * type_of(
                    FragRegs
                ).static_product + 2 * i
                var c_pair = SIMD[accum_type, 2](c_frag[idx], c_frag[idx + 1])
                var t_pair = SIMD[accum_type, 2](
                    c_frag_temp[coord[0, i], Idx[0]],
                    c_frag_temp[coord[1, i], Idx[0]],
                )
                var result = c_pair + t_pair * scale_pair
                c_frag[idx] = result[0]
                c_frag[idx + 1] = result[1]

        barrier()

    if elect_one_warp:
        tcgen05_release_allocation_lock[1]()
        tcgen05_dealloc[1](tmem_addr, max_tmem_cols)

    comptime num_warps = num_threads // WARP_SIZE
    warp_id = ufloordiv(thread_idx.x, WARP_SIZE)

    var c_by_expert = c[Int(a_start_row) : Int(a_start_row + M), :]
    var ctile, ctile_coords, _ = c_by_expert.tile_with_offset[BM, BN](
        (block_idx.y, block_idx.x)
    )

    comptime for m_mma in range(num_m_mmas):
        comptime for n_mma in range(num_n_mmas):
            comptime mma_id = n_mma * num_m_mmas + m_mma

            var c_gmem_warp_tile, _c_gmem_warp_tile_coords, _ = (
                ctile.tile_with_offset[MMA_M // num_warps, MMA_N](
                    (4 * m_mma + warp_id, n_mma)
                )
            )
            # `Coord` has no element-wise arithmetic, so add the two
            # coordinate pairs element by element.
            var c_gmem_warp_tile_coords = (
                Int(ctile_coords[0]) + Int(_c_gmem_warp_tile_coords[0]),
                Int(ctile_coords[1]) + Int(_c_gmem_warp_tile_coords[1]),
            )

            var c_gmem_frag, _c_gmem_frag_coords, _ = (
                c_gmem_warp_tile.vectorize[1, 2]().distribute_with_offset[
                    row_major[8, 4]()
                ](lane_id())
            )
            var new_c_gmem_frag_coords = _c_gmem_frag_coords
            new_c_gmem_frag_coords[1] *= 2
            var c_gmem_frag_coords = (
                c_gmem_warp_tile_coords[0] + Int(new_c_gmem_frag_coords[0]),
                c_gmem_warp_tile_coords[1] + Int(new_c_gmem_frag_coords[1]),
            )

            comptime assert c_gmem_frag.flat_rank == 2
            comptime num_vecs_m = c_gmem_frag.static_shape[0]
            comptime num_vecs_n = c_gmem_frag.static_shape[1]

            comptime for n_vec in range(num_vecs_n):
                comptime for m_vec in range(num_vecs_m):
                    comptime i_vec = n_vec * num_vecs_m + m_vec
                    comptime dst_m_offset = m_vec * 8
                    comptime dst_n_offset = n_vec * 4 * 2
                    var m = UInt32(c_gmem_frag_coords[0] + dst_m_offset)
                    var n = UInt32(c_gmem_frag_coords[1] + dst_n_offset)

                    if m < M and n < UInt32(N):
                        var c_mn = SIMD[accum_type, 2](
                            c_frag[2 * i_vec], c_frag[2 * i_vec + 1]
                        ).cast[c_type]()

                        comptime if has_epilogue_fn:
                            comptime alignment = align_of[SIMD[c_type, 2]]()
                            epilogue_fn[c_type, 2, alignment=alignment](
                                (Int(a_start_row + m), Int(n)), c_mn
                            )
                        else:
                            c_gmem_frag[m_vec, n_vec] = rebind[
                                c_gmem_frag.ElementType
                            ](c_mn)


def grouped_matmul_sm100_blockwise_scaled_fp8[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    transpose_b: Bool,
    //,
    *,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    a_offsets: TileTensor[
        mut=False, a_offsets_type, address_space=.generic, ...
    ],
    expert_ids: TileTensor[
        mut=False, expert_ids_type, address_space=.generic, ...
    ],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Launches the basic (non-persistent) SM100 blockwise-scaled FP8 grouped GEMM kernel.

    Builds TMA descriptors for A and B and enqueues
    `matmul_sm100_grouped_blockwise_scaled_fp8_1d2d_kernel` with a grid of
    `(N/BN, max_tokens/BM, num_active_experts)` blocks.

    Parameters:
        c_type: Element type of the output `C` tensor (inferred).
        a_type: Element type of the input `A` tensor (inferred). Must be
            `float8_e4m3fn`.
        b_type: Element type of the input `B` tensor (inferred). Must be
            `float8_e4m3fn`.
        a_scales_type: Element type of the `a_scales` tensor (inferred).
        b_scales_type: Element type of the `b_scales` tensor (inferred).
        a_offsets_type: Element type of the `a_offsets` tensor (inferred).
        expert_ids_type: Element type of the `expert_ids` tensor (inferred).
        transpose_b: Whether `B` is stored transposed (inferred). Must be
            `True`.
        config: Matmul configuration specifying block tile shape, MMA
            shape, and TMA swizzle modes.

    Args:
        c: Output tensor of shape `[total_tokens, N]` holding the
            grouped matmul results.
        a: Input activation tensor of shape `[total_tokens, K]` in FP8.
        b: Input weight tensor of shape `[num_experts, N, K]` in FP8.
        a_scales: Per-block scales for `A` of shape `[K // BK, total_tokens]`
            where `BK` is the scaling block size.
        b_scales: Per-block scales for `B` of shape `[num_experts, N // BN,
            K // BK]` where `BN` and `BK` are the scaling block sizes.
        a_offsets: Cumulative row offsets per expert, length
            `num_active_experts + 1`. Entry `i + 1` minus entry `i` gives
            the row count for expert `i`.
        expert_ids: Expert index for each active expert slot, mapping the
            grid Z index to the corresponding row offset in `B`.
        max_num_tokens_per_expert: Maximum number of tokens assigned to any
            single expert, used to size the grid M dimension.
        num_active_experts: Number of active experts in this grouped
            matmul, used to size the grid Z dimension.
        ctx: Device context used to enqueue the kernel.
    """
    _grouped_matmul_sm100_blockwise_scaled_fp8_impl[
        config=config, has_epilogue_fn=False
    ](
        c,
        a,
        b,
        a_scales,
        b_scales,
        a_offsets,
        expert_ids,
        max_num_tokens_per_expert,
        num_active_experts,
        no_epilogue_fn,
        ctx,
    )


def grouped_matmul_sm100_blockwise_scaled_fp8[
    EpilogueFnType: ElementwiseEpilogueFn,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    transpose_b: Bool,
    //,
    *,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    a_offsets: TileTensor[
        mut=False, a_offsets_type, address_space=.generic, ...
    ],
    expert_ids: TileTensor[
        mut=False, expert_ids_type, address_space=.generic, ...
    ],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Same as the plain overload, storing each output through `epilogue_fn`.

    The kernel never writes `c`; it only supplies the output shape.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn` (inferred).
        c_type: Element type of the output `C` tensor (inferred).
        a_type: Element type of the input `A` tensor (inferred).
        b_type: Element type of the input `B` tensor (inferred).
        a_scales_type: Element type of the `a_scales` tensor (inferred).
        b_scales_type: Element type of the `b_scales` tensor (inferred).
        a_offsets_type: Element type of the `a_offsets` tensor (inferred).
        expert_ids_type: Element type of the `expert_ids` tensor (inferred).
        transpose_b: Whether `B` is stored transposed (inferred).
        config: Matmul configuration specifying block tile shape, MMA
            shape, and TMA swizzle modes.

    Args:
        c: Output tensor of shape `[total_tokens, N]`; carries the shape.
        a: Input activation tensor of shape `[total_tokens, K]` in FP8.
        b: Input weight tensor of shape `[num_experts, N, K]` in FP8.
        a_scales: Per-block scales for `A`.
        b_scales: Per-block scales for `B`.
        a_offsets: Cumulative row offsets per expert.
        expert_ids: Expert index for each active expert slot.
        max_num_tokens_per_expert: Maximum number of tokens assigned to any
            single expert.
        num_active_experts: Number of active experts in this grouped matmul.
        epilogue_fn: Stores each output value at its global `(m, n)`.
        ctx: Device context used to enqueue the kernel.
    """
    _grouped_matmul_sm100_blockwise_scaled_fp8_impl[
        config=config, has_epilogue_fn=True
    ](
        c,
        a,
        b,
        a_scales,
        b_scales,
        a_offsets,
        expert_ids,
        max_num_tokens_per_expert,
        num_active_experts,
        epilogue_fn,
        ctx,
    )


def _grouped_matmul_sm100_blockwise_scaled_fp8_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    transpose_b: Bool,
    //,
    *,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    has_epilogue_fn: Bool,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    a_offsets: TileTensor[
        mut=False, a_offsets_type, address_space=.generic, ...
    ],
    expert_ids: TileTensor[
        mut=False, expert_ids_type, address_space=.generic, ...
    ],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    comptime assert config.transpose_b, "Only support transposed B"

    comptime assert (
        a_type == b_type and a_type == .float8_e4m3fn
    ), "Only support float8_e4m3fn for A and B"

    comptime accum_type = get_accum_type[a_type]()

    # Extract compile-time shapes from TileTensors.
    comptime num_experts = b.static_shape[0]
    comptime N = c.static_shape[1]
    comptime K = a.static_shape[1]

    comptime BM = config.block_tile_shape[0]
    comptime BN = config.block_tile_shape[1]
    comptime BK = config.block_tile_shape[2]

    comptime assert BK == 128, "blockwise scaled fp8 only works with BK = 128"

    var a_scales_1 = Int(a_scales.dim[1]())
    assert a_scales_1 == Int(c.dim[0]()), "a_scales.dim(1) must be equal to M"

    var a_scales_0 = Int(a_scales.dim[0]())
    assert K % a_scales_0 == 0 and (K // a_scales_0) == BK, (
        "K must be divisible by a_scales.dim(0) and BK must be equal to K"
        " // a_scales.dim(0)"
    )

    var b_scales_0 = Int(b_scales.dim[1]())
    var b_scales_1 = Int(b_scales.dim[2]())
    assert (N % b_scales_0 == 0 and (N // b_scales_0) == BK) and (
        K % b_scales_1 == 0 and (K // b_scales_1) == BK
    ), (
        "N must be divisible by b_scales.dim(0) and BK must be equal to N"
        " // b_scales.dim(0) and K must be divisible by b_scales.dim(1) and"
        " BK must be equal to K // b_scales.dim(1)"
    )

    logger.info(
        "Executing SM100 Basic Grouped 1D2D Blockwise Scaled FP8 GEMM"
        " (BLOCK_SCALE_SIZE = 128)"
    )
    logger.info("Max tokens per expert: ", max_num_tokens_per_expert)
    logger.info("Number of active experts: ", num_active_experts)
    logger.info(
        "A Scales Shape: [",
        a_scales.dim[0](),
        ", ",
        a_scales.dim[1](),
        "]",
        sep="",
    )
    logger.info(
        "B Scales Shape: [",
        b_scales.dim[0](),
        ", ",
        b_scales.dim[1](),
        ", ",
        b_scales.dim[2](),
        "]",
        sep="",
    )

    var a_tma_op = create_tensor_tile[
        coord[BM, BK], swizzle_mode=config.a_swizzle
    ](ctx, a)

    # Reshape 3D weights to 2D for TMA.
    var b_2d = b.reshape(row_major[num_experts * N, K]())
    comptime b_m = BN if config.transpose_b else BK
    comptime b_n = BK if config.transpose_b else BN
    comptime b_tile_shape = coord[b_m, b_n]

    var b_tma_op = create_tensor_tile[
        b_tile_shape, swizzle_mode=config.b_swizzle
    ](ctx, b_2d)

    comptime smem_use = (
        BM * size_of[a_type]() + BN * size_of[b_type]()
    ) * BK + 24 + size_of[a_scales_type]() * BM

    comptime block_dim = 128

    comptime kernel = matmul_sm100_grouped_blockwise_scaled_fp8_1d2d_kernel[
        a_type,
        b_type,
        c_type,
        a_scales_type,
        b_scales_type,
        accum_type,
        type_of(a).LayoutType,
        type_of(c).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
        type_of(a_scales).LayoutType,
        type_of(b_scales).LayoutType,
        N,
        type_of(a_tma_op).tile_shape,
        type_of(a_tma_op).desc_shape,
        type_of(b_tma_op).tile_shape,
        type_of(b_tma_op).desc_shape,
        config.block_tile_shape,
        config.mma_shape,
        transpose_b=config.transpose_b,
        a_swizzle=config.a_swizzle,
        b_swizzle=config.b_swizzle,
        num_threads=block_dim,
        EpilogueFnType=EpilogueFnType,
        has_epilogue_fn=has_epilogue_fn,
    ]

    ctx.enqueue_function[kernel](
        a_tma_op,
        b_tma_op,
        a_offsets.as_unsafe_any_origin(),
        expert_ids.as_unsafe_any_origin(),
        c.as_unsafe_any_origin(),
        a_scales.as_unsafe_any_origin(),
        b_scales.as_unsafe_any_origin(),
        Int32(ceildiv(K, BK)),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(
                ceildiv(N, BN),
                ceildiv(max_num_tokens_per_expert, BM),
                num_active_experts,
            ),
            block_dim=(block_dim),
            shared_mem_bytes=smem_use,
        ),
        host_args=(epilogue_fn,),
    )


@inline(.always)
def _get_accumulator_size[
    *,
    c_smem_layout: TensorLayout,
    block_tile_shape: Coord[Int, Int, Int],
    mma_shape: Coord[Int, Int, Int],
    cta_group: Int,
]() -> Coord[Int, Int]:
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]

    comptime num_m_mmas = BM // (mma_shape[0] // cta_group)
    comptime num_n_mmas = BN // (mma_shape[1] // cta_group)

    comptime assert num_m_mmas == 1 and num_n_mmas == 1

    comptime stageN = c_smem_layout.static_shape[1]
    comptime cg2_num_stages = MMA_N // stageN if MMA_M == 256 else MMA_N // stageN // 2
    comptime cg1_num_stages = MMA_N // stageN
    comptime num_stages = cg2_num_stages if cta_group == 2 else cg1_num_stages
    comptime data_paths = 16
    comptime bits = 256
    comptime repeats = stageN // (bits // 32)

    comptime num_elements_per_load = bits // 32  # each element in tmem is 4 bytes, 32 bits
    comptime fragment_size = (data_paths * num_elements_per_load) // WARP_SIZE
    comptime num_elements = repeats * fragment_size

    return (num_stages, num_elements)


@inline(.always)
def _a_scales_tile_fits_tma[
    a_scales_type: DType, BM: Int
](m_tile_global_start: Int, total_m: Int) -> Bool:
    """Whether the `a_scales` TMA can load this tile's BM-entry strip.

    A itself always loads by TMA: its row stride is K bytes, and rows past
    the A buffer read as zeros. A tile may also read BM rows past this
    expert's end into the next expert's rows; the epilogue masks them with
    m < M (per-expert count), so they are never written.

    The scales TMA needs more:
      * the strip stays within total_m, so it never reads past the buffer,
      * m_tile_global_start is aligned (column offset within a K row), and
      * total_m is aligned, since it is the K-row stride: at any K>0 the scales
        byte offset is k * total_m * size_of(scales), which is only 16-byte
        aligned when the stride itself is.
    Either misalignment faults with ILLEGAL_INSTRUCTION on B200, the start
    row included. When the scales TMA cannot take the strip, the producer
    warp copies it.
    """
    comptime SCALES_M_ALIGN = 16 // size_of[a_scales_type]()
    return (
        (total_m - m_tile_global_start) >= BM
        and m_tile_global_start % SCALES_M_ALIGN == 0
        and total_m % SCALES_M_ALIGN == 0
    )


@inline(.always)
def _copy_a_scales_strip_from_gmem[
    a_scales_type: DType,
    a_scales_gmem_layout: TensorLayout,
    *,
    BM: Int,
](
    a_scales_gmem: TileTensor[
        a_scales_type, a_scales_gmem_layout, ImmAnyOrigin
    ],
    a_scales_smem_tile: TileTensor[
        mut=True, a_scales_type, address_space=.shared, ...
    ],
    expert_end_row: Int,
    m_tile_global_start: Int,
    iter_idx: Int,
    stage_mbar: MutPointer[Int64, _, address_space=.shared],
):
    """Warp copy of the BM-entry `a_scales` strip of one K block into SMEM.
    Rows at or past the current expert's end are zeroed. All lanes of the
    calling warp must execute this.

    With 4-byte scales the copies are asynchronous and `stage_mbar` tracks
    them, so the warp does not wait for a global load before it issues the
    stage's TMAs. Each K block would otherwise cost one global load latency.
    """
    comptime assert a_scales_gmem.flat_rank == a_scales_smem_tile.flat_rank == 2
    var lane = lane_id()
    comptime for i in range(ceildiv(BM, WARP_SIZE)):
        var row = i * WARP_SIZE + lane
        if row < BM:
            var g_row = m_tile_global_start + row
            comptime if size_of[a_scales_type]() == 4:
                var in_expert = g_row < expert_end_row
                async_copy[4, fill=Scalar[a_scales_type](0)](
                    a_scales_gmem.ptr_at_offset(
                        Coord(iter_idx, min(g_row, expert_end_row - 1))
                    ).unsafe_address_space_cast[.global](),
                    a_scales_smem_tile.ptr_at_offset(Coord(0, row)),
                    src_size=Int32(4) if in_expert else 0,
                )
            else:
                var sv = Scalar[a_scales_type](0)
                if g_row < expert_end_row:
                    sv = a_scales_gmem[iter_idx, g_row]
                a_scales_smem_tile[0, row] = sv
    comptime if size_of[a_scales_type]() == 4:
        async_copy_arrive(stage_mbar)


@inline(.always)
def load_AB[
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    a_scales_tile_shape: Coord,
    a_scales_desc_shape: Coord,
    num_pipeline_stages: Int,
    expert_ids_layout: TensorLayout,
    a_scales_gmem_layout: TensorLayout,
    /,
    *,
    a_smem_layout_t: TensorLayout,
    a_smem_layout: a_smem_layout_t,
    b_smem_layout_t: TensorLayout,
    b_smem_layout: b_smem_layout_t,
    a_scales_smem_layout_t: TensorLayout,
    a_scales_smem_layout: a_scales_smem_layout_t,
    block_tile_shape: Coord[Int, Int, Int],
    mma_shape: Coord[Int, Int, Int],
    cta_group: Int = 1,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    a_scales_tma_op: TMATensorTile[
        a_scales_type,
        a_scales_tile_shape,
        a_scales_desc_shape,
    ],
    a_smem_base: MutPointer[Scalar[a_type], _, address_space=.shared],
    b_smem_base: MutPointer[Scalar[b_type], _, address_space=.shared],
    a_scales_smem_base: MutPointer[
        Scalar[a_scales_type], _, address_space=.shared
    ],
    load_mma_pipeline: ProducerConsumerPipeline[num_pipeline_stages],
    peer_cta_coord: Tuple[Int, Int, Int],
    work_tile_coord: Tuple[Int, Int],
    a_multicast_mask: UInt16,
    b_multicast_mask: UInt16,
    iter_idx: Int,
    elect_one_cta: Bool,
    scheduler: TileScheduler,
    expert_ids: TileTensor[.int32, expert_ids_layout, ImmAnyOrigin],
    a_scales_gmem: TileTensor[
        a_scales_type, a_scales_gmem_layout, ImmAnyOrigin
    ],
    scales_by_warp: Bool,
    expert_end_row: Int,
    fence_scales: Bool,
):
    """Issues multicast TMA loads for A, B, and A scales into the producer stage of the load-MMA pipeline.

    Waits for the consumer (MMA) to release the buffer, then launches
    async multicast TMA copies of A, B, and the matching A scales strip
    into the current pipeline stage's SMEM and signals completion through
    the stage's mbarrier. When `scales_by_warp` is set, the calling warp
    copies the A scales strip instead, for tiles the scales TMA cannot take
    (see `_a_scales_tile_fits_tma`).

    Parameters:
        a_type: Element dtype of the A activation operand (inferred).
        b_type: Element dtype of the B weight operand (inferred).
        a_scales_type: Element dtype of the A per-block scales (inferred).
        a_tile_shape: Shape of each A TMA tile copy (inferred).
        a_desc_shape: Descriptor shape of the A TMA tensor (inferred).
        b_tile_shape: Shape of each B TMA tile copy (inferred).
        b_desc_shape: Descriptor shape of the B TMA tensor (inferred).
        a_scales_tile_shape: Shape of each A scales TMA tile copy
            (inferred).
        a_scales_desc_shape: Descriptor shape of the A scales TMA
            tensor (inferred).
        num_pipeline_stages: Number of load-MMA pipeline buffer
            stages (inferred).
        expert_ids_layout: Layout of the expert-IDs mapping tensor
            (inferred).
        a_scales_gmem_layout: Layout of the A per-block scales tensor in
            global memory (inferred).
        a_smem_layout_t: Type of the SMEM layout of the A tile buffer.
        a_smem_layout: SMEM layout of the A tile buffer.
        b_smem_layout_t: Type of the SMEM layout of the B tile buffer.
        b_smem_layout: SMEM layout of the B tile buffer.
        a_scales_smem_layout_t: Type of the SMEM layout of the A scales
            strip.
        a_scales_smem_layout: SMEM layout of the A scales strip.
        block_tile_shape: Block tile shape as (BM, BN, BK).
        mma_shape: MMA instruction shape as (MMA_M, MMA_N, MMA_K).
        cta_group: CTA group size, 1 or 2 (defaults to 1).

    Args:
        a_tma_op: TMA descriptor for loading A activation tiles.
        b_tma_op: TMA descriptor for loading B weight tiles.
        a_scales_tma_op: TMA descriptor for loading A scales tiles.
        a_smem_base: Base pointer to the A SMEM buffer.
        b_smem_base: Base pointer to the B SMEM buffer.
        a_scales_smem_base: Base pointer to the A scales SMEM buffer.
        load_mma_pipeline: Producer-consumer pipeline between load and
            MMA warps.
        peer_cta_coord: Peer CTA coordinates as (peer_id, mma_coord_m,
            mma_coord_n).
        work_tile_coord: Work tile coordinates as (m, n).
        a_multicast_mask: Multicast mask selecting CTAs for A TMA loads.
        b_multicast_mask: Multicast mask selecting CTAs for B TMA loads.
        iter_idx: K-iteration index of the current tile.
        elect_one_cta: Whether this CTA is the elected leader for the
            cluster.
        scheduler: Tile scheduler tracking the current group and work
            tile.
        expert_ids: Mapping from group index to expert row offset in B.
        a_scales_gmem: A per-block scales tensor in global memory, read
            by the warp copy when `scales_by_warp` is set.
        scales_by_warp: Whether the calling warp copies the A scales strip
            instead of the scales TMA.
        expert_end_row: Global row index one past the last row of the
            current expert; the warp copy zeroes the scales at or past it.
        fence_scales: Whether an earlier tile of this CTA took the warp
            copy, so a scales TMA must fence first.
    """
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]

    comptime a_expected_bytes = a_smem_layout_t.static_product * size_of[
        a_type
    ]()
    comptime b_expected_bytes = b_smem_layout_t.static_product * size_of[
        b_type
    ]()
    comptime a_scales_expected_bytes = _idx_product[
        a_scales_desc_shape
    ]() * size_of[a_scales_type]()
    # Leader CTAs expect SMEM from itself and their peers
    comptime expected_bytes = cta_group * (
        a_expected_bytes + b_expected_bytes + a_scales_expected_bytes
    )

    comptime assert expert_ids.rank == 1
    comptime assert expert_ids.flat_rank == 1

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_scales_tma_load_size = _idx_product[a_scales_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[0].static_value
    comptime b_tma_rows = b_desc_shape.Ts[0].static_value

    var stage = load_mma_pipeline.producer_stage()

    # Wait until MMA (consumer) has used the buffer.
    load_mma_pipeline.wait_consumer()

    var a_gmem_slice_coord = peer_cta_coord[2] * a_tma_rows + work_tile_coord[0]
    var expert_id = expert_ids[Int(scheduler.current_group_idx)]
    var b_gmem_slice_coord_vec = type_of(expert_id)(
        peer_cta_coord[1] * b_tma_rows
        + peer_cta_coord[0] * BN
        + work_tile_coord[1]
    ) + expert_id * type_of(expert_id)(scheduler.static_MN)
    comptime assert b_gmem_slice_coord_vec.length == 1
    var b_gmem_slice_coord = Int(b_gmem_slice_coord_vec[0])

    comptime a_smem_tile_size = a_smem_layout_t.static_product
    comptime b_smem_tile_size = b_smem_layout_t.static_product
    comptime a_scales_smem_tile_size = a_scales_smem_layout_t.static_product

    var a_smem_tile = TileTensor(
        a_smem_base.unsafe_offset(Int(stage) * a_smem_tile_size),
        a_smem_layout,
    )
    var b_smem_tile = TileTensor(
        b_smem_base.unsafe_offset(Int(stage) * b_smem_tile_size),
        b_smem_layout,
    )
    var a_scales_smem_tile = TileTensor(
        a_scales_smem_base.unsafe_offset(Int(stage) * a_scales_smem_tile_size),
        a_scales_smem_layout,
    )

    var a_smem_slice = type_of(a_smem_tile)(
        a_smem_tile.unsafe_ptr().unsafe_offset(
            peer_cta_coord[2] * a_tma_load_size
        ),
        a_smem_tile.layout,
    )
    var b_smem_slice = type_of(b_smem_tile)(
        b_smem_tile.unsafe_ptr().unsafe_offset(
            peer_cta_coord[1] * b_tma_load_size
        ),
        b_smem_tile.layout,
    )
    var tma_mbar = load_mma_pipeline.producer_mbar(stage)

    # The peer CTA of a pair would not see this warp's writes.
    comptime assert cta_group == 1, "the scales warp copy assumes one CTA"
    if scales_by_warp:
        _copy_a_scales_strip_from_gmem[BM=BM](
            a_scales_gmem,
            a_scales_smem_tile,
            expert_end_row,
            work_tile_coord[0],
            iter_idx,
            tma_mbar[].unsafe_ptr(),
        )
        syncwarp()

    if not scales_by_warp and fence_scales:
        # An earlier tile's warp copy wrote this slot, and its copies have
        # landed. Each lane fences its own generic writes before the
        # async-proxy write below.
        fence_async_view_proxy()

    if elect_one_sync():
        if elect_one_cta:
            tma_mbar[].expect_bytes(
                Int32(
                    expected_bytes
                    - (a_scales_expected_bytes if scales_by_warp else 0)
                )
            )

        a_tma_op.async_multicast_load[cta_group](
            a_smem_slice,
            tma_mbar[],
            (iter_idx * BK, a_gmem_slice_coord),
            a_multicast_mask,
        )

        b_tma_op.async_multicast_load[cta_group](
            b_smem_slice,
            tma_mbar[],
            (iter_idx * BK, b_gmem_slice_coord),
            b_multicast_mask,
        )

        if not scales_by_warp:
            a_scales_tma_op.async_copy[cta_group](
                a_scales_smem_tile,
                tma_mbar[],
                (work_tile_coord[0], iter_idx),
            )


@inline(.always)
def multi_stage_reg_epilogue[
    c_tile_shape: Coord,
    c_desc_shape: Coord,
    accum_type: DType,
    /,
    *,
    c_smem_layout_t: TensorLayout,
    c_smem_layout: c_smem_layout_t,
    c_type: DType,
    c_static_N: Int,
    block_tile_shape: Coord[Int, Int, Int],
    mma_shape: Coord[Int, Int, Int],
    is_lower_frag_required: Bool,
    cta_group: Int,
    num_output_warps: Int,
    c_swizzle: TensorMapSwizzle,
](
    c_upper_main_tile: TileTensor[accum_type, _, _, address_space=.local, ...],
    c_lower_main_tile: TileTensor[accum_type, _, _, address_space=.local, ...],
    c_smem_base: MutPointer[
        Scalar[c_type], MutAnyOrigin, address_space=.shared
    ],
    c_tma_op: TMATensorTile[c_type, c_tile_shape, c_desc_shape],
    c: TileTensor[mut=True, c_type, ...],
    c_coord: Tuple[Int, Int],
    elect_one_warp: Bool,
    group_end_idx: UInt32,
):
    """Writes the accumulated C fragments from registers to global memory through a staged shared-memory buffer.

    Casts the upper (and optionally lower) accumulator fragments to the
    output dtype, packs them into SMEM via the STSM helper, and then
    either issues TMA async stores or performs a cooperative warp store
    to global memory, depending on the output dtype and tile bounds.

    Parameters:
        c_tile_shape: Shape of each C TMA tile copy (inferred).
        c_desc_shape: Descriptor shape of the C TMA tensor (inferred).
        accum_type: Accumulator dtype of the register tiles (inferred).
        c_smem_layout_t: Type of the SMEM layout of the C staging buffer.
        c_smem_layout: SMEM layout of the C staging buffer.
        c_type: Element dtype of the output `C` tensor.
        c_static_N: Compile-time N dimension of the output matrix, used
            as the row stride for global stores.
        block_tile_shape: Block tile shape as (BM, BN, BK).
        mma_shape: MMA instruction shape as (MMA_M, MMA_N, MMA_K).
        is_lower_frag_required: Whether the lower accumulator fragment
            must be packed and stored to SMEM.
        cta_group: CTA group size, 1 or 2.
        num_output_warps: Number of output warps participating in the
            epilogue store.
        c_swizzle: TMA swizzle mode for the C SMEM buffer.

    Args:
        c_upper_main_tile: Upper accumulator register tile holding the
            staged MMA results to be stored.
        c_lower_main_tile: Lower accumulator register tile holding the
            staged MMA results to be stored.
        c_smem_base: Base pointer to the C SMEM staging buffer.
        c_tma_op: TMA descriptor for storing C output tiles.
        c: Output `C` tensor in global memory.
        c_coord: Output tile coordinates as (m, n) in the `C` matrix.
        elect_one_warp: Whether this warp is the elected leader for TMA
            stores.
        group_end_idx: One-past-the-last row index of the current group;
            rows at or past it are masked out during the store.
    """
    comptime assert (
        c_upper_main_tile.flat_rank == c_lower_main_tile.flat_rank == 2
    )

    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]

    comptime num_m_mmas = BM // (mma_shape[0] // cta_group)
    comptime num_n_mmas = BN // (mma_shape[1] // cta_group)

    comptime assert num_m_mmas == 1 and num_n_mmas == 1

    comptime num_stages = type_of(c_upper_main_tile).static_shape[0]
    comptime fragments_per_stage = type_of(c_upper_main_tile).static_shape[1]
    # A stage's fragment spreads a 16-lane block over the warp, so the block
    # has twice as many columns as a thread holds registers.
    comptime stageN = fragments_per_stage * WARP_SIZE // FRAGMENT_LANES
    comptime data_paths = FRAGMENT_LANES

    comptime swizzle = make_swizzle[c_type, c_swizzle]()

    var warp_id = get_warp_id()

    comptime for stage in range(num_stages):
        var upper_frag = c_upper_main_tile.load[
            width=fragments_per_stage, alignment=align_of[Scalar[accum_type]]()
        ](coord[stage, 0])
        var lower_frag = c_lower_main_tile.load[
            width=fragments_per_stage, alignment=align_of[Scalar[accum_type]]()
        ](coord[stage, 0])

        # Assume double-buffer for shared memory packing
        comptime c_smem_tile_size = c_smem_layout_t.static_product
        # 128B alignment comes from external_memory and aligned buffer offsets.
        var c_smem_tile = TileTensor(
            c_smem_base.unsafe_offset((stage % 2) * c_smem_tile_size),
            c_smem_layout,
        )
        comptime c_smem_tile_m = 32 if cta_group == 2 else BM // num_output_warps
        var c_smem_warp_tt = c_smem_tile.tile[c_smem_tile_m, stageN](warp_id, 0)

        var c_smem_warp_tile_upper = c_smem_warp_tt.tile[data_paths, stageN](
            0, 0
        )
        var upper_st = Array[Scalar[c_type], fragments_per_stage](
            uninitialized=True
        )

        comptime cast_width = 4 // size_of[Scalar[c_type]]()
        comptime for _i in range(fragments_per_stage // cast_width):
            comptime offset = _i * cast_width
            var src = SIMD[accum_type, cast_width]()
            comptime for _j in range(cast_width):
                src[_j] = upper_frag[offset + _j]
            var casted = src.cast[c_type]()
            comptime for _j in range(cast_width):
                upper_st[offset + _j] = casted[_j]
        stsm_helper[swizzle, stageN, swizzle_mode=c_swizzle](
            upper_st, c_smem_warp_tile_upper
        )

        var c_smem_warp_tile_lower = c_smem_warp_tt.tile[data_paths, stageN](
            1, 0
        )

        comptime if is_lower_frag_required:
            var lower_st = Array[Scalar[c_type], fragments_per_stage](
                uninitialized=True
            )

            comptime for _i in range(fragments_per_stage // cast_width):
                comptime offset = _i * cast_width
                var src = SIMD[accum_type, cast_width]()
                comptime for _j in range(cast_width):
                    src[_j] = lower_frag[offset + _j]
                var casted = src.cast[c_type]()
                comptime for _j in range(cast_width):
                    lower_st[offset + _j] = casted[_j]
            stsm_helper[swizzle, stageN, swizzle_mode=c_swizzle](
                lower_st, c_smem_warp_tile_lower
            )

        # Guard the write to shared memory is done.
        named_barrier[Int32(num_output_warps * WARP_SIZE)]()

        var lane = lane_id()

        comptime CG2_TMA_BM = c_smem_layout_t.static_shape[
            0
        ] if MMA_M == 256 else BM
        comptime CG1_TMA_BM = c_smem_layout_t.static_shape[0]
        comptime TMA_BM = CG2_TMA_BM if cta_group == 2 else CG1_TMA_BM

        var cg2_elect_one_warp = (
            warp_id == 0 if MMA_M == 256 else ufloordiv(warp_id, 2) == 0
        )
        var cg1_elect_one_warp = warp_id == 0
        var elect_one_warp = (
            cg2_elect_one_warp if cta_group == 2 else cg1_elect_one_warp
        )

        var coord_n_mma_m256 = c_coord[1] + (stage * stageN)
        var coord_n_mma_m128 = (
            c_coord[1] + (stage * stageN) + (BN * ufloordiv(warp_id, 2))
        )

        var cg2_coord_n = coord_n_mma_m256 if MMA_M == 256 else coord_n_mma_m128
        var cg1_coord_n = coord_n_mma_m256
        var coord_n = cg2_coord_n if cta_group == 2 else cg1_coord_n
        var coord_m = c_coord[0]
        var cg2_c_smem_coord_m = 0 if MMA_M == 256 else ufloordiv(warp_id, 2)
        var cg1_c_smem_coord_m = 0
        var c_smem_coord_m = (
            cg2_c_smem_coord_m if cta_group == 2 else cg1_c_smem_coord_m
        )

        if (
            size_of[c_type]() != 2
            or UInt32(coord_m) + UInt32(TMA_BM) > group_end_idx
        ):
            comptime output_threads = num_output_warps * WARP_SIZE
            comptime c_smem_M = c_smem_layout_t.static_shape[0]
            comptime simd_size = simd_width_of[c_type]()
            comptime alignment = align_of[SIMD[c_type, simd_size]]()
            comptime thread_n = stageN // simd_size
            comptime assert (
                stageN % simd_size == 0
            ), "stageN must be divisible by simd_size"
            comptime assert (
                output_threads % thread_n == 0
            ), "output_threads must be divisible by thread_n"
            comptime thread_shape = coord[output_threads // thread_n, thread_n]

            comptime for i in range(c_smem_M // TMA_BM):
                var c_smem_split = c_smem_tile.tile[TMA_BM, stageN](i, 0)
                var c_smem_split_flat = c_smem_split.reshape(
                    row_major[TMA_BM * stageN]()
                )
                # Dim-0 tiles retain the row-major parent's (stageN, 1) strides.
                comptime split_layout = Layout(
                    Coord(Idx[TMA_BM], Idx[stageN]),
                    Coord(
                        Idx[c_smem_layout_t.static_stride[0]],
                        Idx[c_smem_layout_t.static_stride[1]],
                    ),
                )
                comptime zipped = zipped_divide[thread_shape](
                    upcast[factor=simd_size](split_layout)
                )
                # Rows each thread covers: the outer mode of the zipped
                # layout, whose column extent is 1 by construction.
                comptime rows_per_thread = zipped.static_shape[2]

                comptime for j in range(rows_per_thread):
                    var linear_idx = zipped.__call__[linear_idx_type=.uint32](
                        Coord(thread_idx.x, Idx[j])
                    ) * UInt32(simd_size)
                    var cmem_crd = split_layout.idx2crd[out_dtype=.uint32](
                        Int(linear_idx)
                    )
                    var local_i = Int(cmem_crd[0])
                    var local_j = Int(cmem_crd[1])
                    var global_i: Int = coord_m + local_i
                    var global_j: Int = coord_n + local_j
                    if global_i < Int(group_end_idx):
                        var src = c_smem_split_flat.load[
                            width=simd_size, alignment=alignment
                        ](
                            (
                                linear_idx if size_of[c_type]()
                                != 2 else swizzle(linear_idx),
                            )
                        )
                        c.store[alignment=alignment]((global_i, global_j), src)
        else:
            var c_smem_split = c_smem_tile.tile[TMA_BM, stageN](
                c_smem_coord_m, 0
            )

            if elect_one_warp and lane == 0:
                fence_async_view_proxy()
                c_tma_op.async_store(
                    c_smem_split,
                    (coord_n, coord_m),
                )
                c_tma_op.commit_group()

            # Keep one tma store in fly
            comptime if stage < num_stages - 1:
                c_tma_op.wait_group[1]()
            # Last stage guard all tma store to finish
            else:
                c_tma_op.wait_group[0]()

        comptime if stage > 0 and stage < num_stages - 1:
            # Guard the tma read from shared memory is done.
            named_barrier[Int32(num_output_warps * WARP_SIZE)]()


@inline(.always)
def _fma_pair[
    dtype: DType
](a: SIMD[dtype, 2], b: SIMD[dtype, 2], c: SIMD[dtype, 2]) -> SIMD[dtype, 2]:
    """Returns `a * b + c` as one `fma.rn.f32x2`.

    `SIMD.fma` on pairs from the promotions' registers comes out of LLVM as
    two scalar FMAs, so the packed instruction is written out.
    """
    comptime assert dtype == DType.float32, "fma.rn.f32x2 takes f32 pairs"
    return inlined_assembly[
        "fma.rn.f32x2 $0, $1, $2, $3;",
        SIMD[dtype, 2],
        constraints="=l,l,l,l",
        has_side_effect=False,
    ](a, b, c)


@inline(.always)
def _mul_pair[
    dtype: DType
](a: SIMD[dtype, 2], b: SIMD[dtype, 2]) -> SIMD[dtype, 2]:
    """Returns `a * b` as one `mul.rn.f32x2`; see `_fma_pair`."""
    comptime assert dtype == DType.float32, "mul.rn.f32x2 takes f32 pairs"
    return inlined_assembly[
        "mul.rn.f32x2 $0, $1, $2;",
        SIMD[dtype, 2],
        constraints="=l,l,l",
        has_side_effect=False,
    ](a, b)


@inline(.always)
def _promote_swapped_block[
    dtype: DType, rows: Int, width: Int
](
    acc: SIMD[dtype, rows],
    partials: Array[Scalar[dtype], width],
    a_scales: SIMD[dtype, rows],
    b_scale: Scalar[dtype],
) -> SIMD[dtype, rows]:
    """Returns `acc + partials * (a_scales * b_scale)` in f32x2 pairs."""
    # `tcgen05_ld` sizes its Array as `(1024 * rows) // 1024`, which does not
    # fold to `rows` when this signature is parsed, so the width is separate.
    comptime assert (
        width == rows and rows % 2 == 0
    ), "partials needs one value per row, and an even number of rows"
    var out = acc
    comptime for t in range(0, rows, 2):
        out = out.insert[offset=t](
            _fma_pair(
                SIMD[dtype, 2](partials[t], partials[t + 1]),
                _mul_pair(
                    a_scales.slice[2, offset=t](), SIMD[dtype, 2](b_scale)
                ),
                out.slice[2, offset=t](),
            )
        )
    return out


@inline(.always)
def _promote_and_store_swapped[
    pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    c_type: DType,
    c_layout: TensorLayout,
    a_scales_type: DType,
    b_scales_type: DType,
    b_scales_layout: TensorLayout,
    expert_ids_layout: TensorLayout,
    /,
    *,
    block_tile_shape: Coord[Int, Int, Int],
    CLUSTER_SIZE: Int32,
    stage_stride_cols: Int,
    a_scales_stage_stride: Int,
](
    c: TileTensor[c_type, c_layout, MutAnyOrigin],
    b_scales: TileTensor[b_scales_type, b_scales_layout, ImmAnyOrigin],
    b_scales_n: Int,
    a_scales_smem_base: MutPointer[
        Scalar[a_scales_type], _, address_space=.shared
    ],
    mut mma_output_pipeline: ProducerConsumerPipeline[
        num_accum_pipeline_stages
    ],
    tmem_addr: UInt32,
    mut load_mma_pipeline: ProducerConsumerPipeline[pipeline_stages],
    work_tile_coord: Tuple[Int, Int],
    num_k_iters: Int,
    expert_ids: TileTensor[.int32, expert_ids_layout, ImmAnyOrigin],
    scheduler: TileScheduler,
):
    """Accumulates one swapped-AB tile over K and stores its rows of C.

    With AB swapped the accumulator holds the tile's `BN` weight rows on TMEM
    lanes and its `BM` token rows on columns, so each epilogue thread owns
    one column of C. Per K block it scales its `BM` partial sums by each
    token's A scale times the block's one B scale, in the order the unswapped
    promotion uses, and finally stores the rows below the expert's end.

    Parameters:
        pipeline_stages: Number of load-MMA pipeline stages (inferred).
        num_accum_pipeline_stages: Number of MMA-output pipeline stages
            (inferred).
        c_type: Element dtype of C (inferred).
        c_layout: Layout of C (inferred).
        a_scales_type: Element dtype of the A scales (inferred).
        b_scales_type: Element dtype of the B scales (inferred).
        b_scales_layout: Layout of the B scales (inferred).
        expert_ids_layout: Layout of the expert IDs (inferred).
        block_tile_shape: Tile shape as (token rows `BM`, weight rows `BN`,
            `BK`).
        CLUSTER_SIZE: Number of CTAs in the cluster.
        stage_stride_cols: TMEM column stride between accumulator stages.
        a_scales_stage_stride: Elements between the A scales strips of
            consecutive load stages in SMEM.

    Args:
        c: Output tensor `[total_tokens, N]`.
        b_scales: B scales `[num_experts * N // BN, K // BK]`.
        b_scales_n: Rows of `b_scales` per expert.
        a_scales_smem_base: Base of the A scales strips in SMEM.
        mma_output_pipeline: Pipeline carrying accumulators from the MMA warp.
        tmem_addr: Base TMEM address of the accumulator allocation.
        load_mma_pipeline: Pipeline whose stages hold the A scales strips.
        work_tile_coord: Tile origin as (token row, weight row).
        num_k_iters: K blocks of the tile.
        expert_ids: Mapping from group index to expert.
        scheduler: Tile scheduler positioned at the tile's group.
    """
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime accum_type = DType.float32
    comptime assert BN == 4 * WARP_SIZE, "one weight row per epilogue thread"

    var warp_id = get_warp_id()
    var expert_id = expert_ids[Int(scheduler.current_group_idx)]
    var b_scale_row = Int(expert_id) * b_scales_n + work_tile_coord[1] // BN
    # A warp reads only its own 32-lane quarter of TMEM.
    var warp_tmem = tmem_addr + (UInt32(warp_id * WARP_SIZE) << 16)

    var acc = SIMD[accum_type, BM](0)
    # Two K blocks a round: one TMEM load wait covers both, so the promotion
    # keeps up with the load pipeline. An odd last block runs alone.
    var k_iter = 0
    while k_iter + 1 < num_k_iters:
        var b0 = b_scales[b_scale_row, k_iter].cast[accum_type]()
        var b1 = b_scales[b_scale_row, k_iter + 1].cast[accum_type]()
        var ls0 = load_mma_pipeline.consumer_stage()
        var os0 = mma_output_pipeline.consumer_stage()
        mma_output_pipeline.wait_producer()
        var as0 = (
            a_scales_smem_base.unsafe_offset(Int(ls0) * a_scales_stage_stride)
            .unsafe_load[width=BM, alignment=16]()
            .cast[accum_type]()
        )
        load_mma_pipeline.consumer_step()
        mma_output_pipeline.consumer_step()
        var ls1 = load_mma_pipeline.consumer_stage()
        var os1 = mma_output_pipeline.consumer_stage()
        mma_output_pipeline.wait_producer()
        var as1 = (
            a_scales_smem_base.unsafe_offset(Int(ls1) * a_scales_stage_stride)
            .unsafe_load[width=BM, alignment=16]()
            .cast[accum_type]()
        )
        load_mma_pipeline.consumer_step()
        mma_output_pipeline.consumer_step()
        syncwarp()
        if lane_id() < Int(CLUSTER_SIZE):
            _ = load_mma_pipeline.consumer_mbar(ls0)[].arrive()
            _ = load_mma_pipeline.consumer_mbar(ls1)[].arrive()
        syncwarp()
        var f0 = tcgen05_ld[
            datapaths=32, bits=32, repeat=BM, dtype=accum_type, pack=False
        ](warp_tmem + os0 * UInt32(stage_stride_cols))
        var f1 = tcgen05_ld[
            datapaths=32, bits=32, repeat=BM, dtype=accum_type, pack=False
        ](warp_tmem + os1 * UInt32(stage_stride_cols))
        tcgen05_load_wait()
        _ = mbarrier_arrive(mma_output_pipeline.consumer_mbar(os0))
        _ = mbarrier_arrive(mma_output_pipeline.consumer_mbar(os1))
        acc = _promote_swapped_block(acc, f0, as0, b0)
        acc = _promote_swapped_block(acc, f1, as1, b1)
        k_iter += 2
    if k_iter < num_k_iters:
        var b0 = b_scales[b_scale_row, k_iter].cast[accum_type]()
        var ls0 = load_mma_pipeline.consumer_stage()
        var os0 = mma_output_pipeline.consumer_stage()
        mma_output_pipeline.wait_producer()
        var as0 = (
            a_scales_smem_base.unsafe_offset(Int(ls0) * a_scales_stage_stride)
            .unsafe_load[width=BM, alignment=16]()
            .cast[accum_type]()
        )
        load_mma_pipeline.consumer_step()
        mma_output_pipeline.consumer_step()
        syncwarp()
        if lane_id() < Int(CLUSTER_SIZE):
            _ = load_mma_pipeline.consumer_mbar(ls0)[].arrive()
        syncwarp()
        var f0 = tcgen05_ld[
            datapaths=32, bits=32, repeat=BM, dtype=accum_type, pack=False
        ](warp_tmem + os0 * UInt32(stage_stride_cols))
        tcgen05_load_wait()
        _ = mbarrier_arrive(mma_output_pipeline.consumer_mbar(os0))
        acc = _promote_swapped_block(acc, f0, as0, b0)

    var group_end = Int(
        rebind[UInt32](
            scheduler.group_offsets[Int(scheduler.current_group_idx + 1)]
        )
    )
    var col = work_tile_coord[1] + warp_id * WARP_SIZE + lane_id()
    comptime for t in range(BM):
        var row = work_tile_coord[0] + t
        if row < group_end:
            c[row, col] = acc[t].cast[c_type]()


@inline(.always)
def promote_accumulators[
    pipeline_stages: Int,
    num_accum_pipeline_stages: Int,
    accum_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    b_scales_layout: TensorLayout,
    expert_ids_layout: TensorLayout,
    /,
    *,
    a_scales_smem_layout: TensorLayout,
    block_tile_shape: Coord[Int, Int, Int],
    mma_shape: Coord[Int, Int, Int],
    cta_group: Int,
    CLUSTER_SIZE: Int32,
    is_lower_frag_required: Bool,
    num_output_warps: Int,
    stage_stride_cols: Int,
](
    b_scales: TileTensor[b_scales_type, b_scales_layout, ImmAnyOrigin],
    b_scales_n: Int,
    a_scales_smem_base: MutPointer[
        Scalar[a_scales_type], _, address_space=.shared
    ],
    c_upper_main_tile: TileTensor[
        mut=True, accum_type, _, _, address_space=.local, ...
    ],
    c_lower_main_tile: TileTensor[
        mut=True, accum_type, _, _, address_space=.local, ...
    ],
    mma_output_pipeline: ProducerConsumerPipeline[num_accum_pipeline_stages],
    tmem_addr: UInt32,
    load_mma_pipeline: ProducerConsumerPipeline[pipeline_stages],
    work_tile_coord: Tuple[Int, Int],
    elect_one_warp: Bool,
    k_iter: Int,
    problem_shape: StaticTuple[Int32, 3],
    expert_ids: TileTensor[.int32, expert_ids_layout, ImmAnyOrigin],
    scheduler: TileScheduler,
):
    """Loads MMA outputs from TMEM and accumulates them into register C fragments with blockwise FP8 scaling.

    Reads the per-stage TMEM accumulator fragments, fetches the matching
    A scales from SMEM and B scales from global memory, multiplies them
    into a per-fragment scale, and accumulates the scaled products into
    the upper and lower register tiles for the epilogue.

    Parameters:
        pipeline_stages: Number of load-MMA pipeline buffer stages
            (inferred).
        num_accum_pipeline_stages: Number of MMA-output pipeline buffer
            stages (inferred).
        accum_type: Accumulator dtype for the MMA result (inferred);
            must be `float32`.
        a_scales_type: Element dtype of the A per-block scales
            (inferred).
        b_scales_type: Element dtype of the B per-block scales
            (inferred).
        b_scales_layout: Layout of the B per-block scales tensor
            (inferred).
        expert_ids_layout: Layout of the expert-IDs mapping tensor
            (inferred).
        a_scales_smem_layout: SMEM layout for the A scales strip.
        block_tile_shape: Block tile shape as (BM, BN, BK).
        mma_shape: MMA instruction shape as (MMA_M, MMA_N, MMA_K).
        cta_group: CTA group size, 1 or 2.
        CLUSTER_SIZE: Number of CTAs in the cluster, used to gate the
            load-mbar arrive.
        is_lower_frag_required: Whether the lower accumulator fragment
            must be loaded and accumulated.
        num_output_warps: Number of epilogue output warps participating
            in the promotion.
        stage_stride_cols: TMEM column stride between consecutive
            MMA-output pipeline stages.

    Args:
        b_scales: Per-block scales for `B` of shape `[num_experts,
            N // BN, K // BK]`, read to fetch the B scale for the
            current K block.
        b_scales_n: N dimension of the B scales tensor (columns per
            expert), used to compute the expert row offset into
            `b_scales`.
        a_scales_smem_base: Base pointer to the A scales SMEM buffer.
        c_upper_main_tile: Upper accumulator register tile of shape
            `(num_stages, num_elements)` that the scaled MMA fragments
            are accumulated into.
        c_lower_main_tile: Lower accumulator register tile of shape
            `(num_stages, num_elements)` that the scaled MMA fragments
            are accumulated into when `is_lower_frag_required`.
        mma_output_pipeline: Producer-consumer pipeline carrying TMEM
            accumulator fragments from the MMA warp.
        tmem_addr: Base TMEM address of the accumulator allocation.
        load_mma_pipeline: Producer-consumer pipeline between the load
            and MMA warps, used to track the A scales SMEM stage.
        work_tile_coord: Work tile coordinates as (m, n); `n` selects
            the B scale index.
        elect_one_warp: Whether this warp is the elected leader warp.
        k_iter: K-iteration index of the current tile, used to index
            the A and B scales.
        problem_shape: Problem shape as (M, N, K) of the grouped GEMM.
        expert_ids: Mapping from group index to expert row offset in
            `B`.
        scheduler: Tile scheduler tracking the current group and work
            tile.
    """
    comptime assert b_scales.rank == b_scales.flat_rank == 2
    comptime assert expert_ids.rank == expert_ids.flat_rank == 1

    comptime assert (
        c_upper_main_tile.flat_rank == c_lower_main_tile.flat_rank == 2
    )

    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]

    comptime num_m_mmas = BM // (mma_shape[0] // cta_group)
    comptime num_n_mmas = BN // (mma_shape[1] // cta_group)

    comptime assert num_m_mmas == 1 and num_n_mmas == 1

    comptime assert (
        a_scales_type == b_scales_type and accum_type == .float32
    ), "a_scales_type must equal b_scales_type, and accum_type must be float32"
    comptime assert type_of(c_upper_main_tile).flat_rank == 2
    comptime assert type_of(c_lower_main_tile).flat_rank == 2

    var M = problem_shape[0]
    var N = problem_shape[1]
    var K = problem_shape[2]

    comptime num_stages = type_of(c_upper_main_tile).static_shape[0]
    comptime num_elements = type_of(c_upper_main_tile).static_shape[1]
    # A stage's fragment spreads a 16-lane block over the warp, so the block
    # has twice as many columns as a thread holds registers.
    comptime stageN = num_elements * WARP_SIZE // FRAGMENT_LANES
    comptime FragRegs = TMem16x256bRegisters[stageN]
    comptime assert type_of(FragRegs).static_product == num_elements
    comptime repeats = type_of(FragRegs).static_shape[2]

    var bn = work_tile_coord[1]

    var tma_load_stage_index = load_mma_pipeline.consumer_stage()

    # scale_b index calculation when MMA_N != BK(128)
    var b_scale_idx0 = 0
    var b_scale_next_n = 0
    var b_scale_0: Scalar[accum_type]
    var b_scale_1: Scalar[accum_type]
    var expert_id = expert_ids[Int(scheduler.current_group_idx)]
    var b_scale_m_offset = expert_id * type_of(expert_id)(b_scales_n)

    comptime if MMA_N != BK:
        comptime assert stageN <= gcd(MMA_N, BK) and (
            gcd(MMA_N, BK) % stageN == 0
        ), (
            "gcd(MMA_N, BK) must be divisible by stageN. If not then this"
            " step should be updated to support non-divisible case"
            " accordingly"
        )

        var global_bn_start = bn
        var begin_n = min(BK - umod(global_bn_start, BK), MMA_N)
        var end_n = min(N - Int32(global_bn_start), Int32(MMA_N))

        # find the first b_scale index just by dividing by block size (128)
        # we use `b_scale_next_n` to find the second b_scale index later
        b_scale_idx0 = ufloordiv(global_bn_start, BK)
        # If MMA_N > BK (128) then we should use two scales_b in each block. `next_n` determines the border between the two scales_b.
        # Example: N = 960, MMA_N = 192, num_of_b_scales: ceildiv(960, BK) = 8
        # <------------------------------------ MMA_N (192) ------------------------------------>
        # <-------------------------128------------------------------>|<----------64------------>
        # <-------------------------block_scales[idx0]--------------->|<--block_scales[idx0+1]-->
        #                                                           next_n(128)

        # this condition determines the border between the two scale_b and whether we have two scale_b in this block or one
        b_scale_next_n = begin_n if begin_n < Int(end_n) else MMA_N
        # Example 1: N = 896, MMA_N = 192, num_of_b_scales: ceildiv(896, BK) = 7
        # This will be the last block on the horizontal axis i.e., work_tile_block[1] == 4
        # <------------------------------------ MMA_N (192) ------------------------------------>
        # <------------------------------------------------------------------------------------->|<
        # <-----------------------------------block_scales[6]----------------------------------->|<
        #                                                                                     next_n (192)

        # Example 2: N = 904, MMA_N = 192, num_of_b_scales: ceildiv(N, BK) = 8
        # This will be the last block on the horizontal axis i.e., work_tile_block[1] == 4
        # <------------------------------------ MMA_N (192) ------------------------------------>
        # <-------------------------128------------------------------>|<----------64------------>
        # <-------------------------block_scales[6]------------------>|<-----block_scales[7]---->
        #                                                           next_n(128)

        # prefetch b scales
        b_scale_0 = b_scales[
            b_scale_m_offset + type_of(b_scale_m_offset)(b_scale_idx0),
            k_iter,
        ].cast[accum_type]()
        # this mean in this block we have two scale_b
        if b_scale_next_n < MMA_N:
            b_scale_1 = b_scales[
                b_scale_m_offset + type_of(b_scale_m_offset)(b_scale_idx0) + 1,
                k_iter,
            ].cast[accum_type]()
        else:
            b_scale_1 = 0.0

    else:
        # when MMA_N == BK == 128 we only have one scale_b per block
        b_scale_0 = b_scales[
            b_scale_m_offset + type_of(b_scale_m_offset)(ufloordiv(bn, MMA_N)),
            k_iter,
        ].cast[accum_type]()
        b_scale_1 = 0.0

    var warp_id = get_warp_id()

    # Each warp reads its rows as 16-lane blocks of the pipeline stage's
    # column block, placed per the tcgen05 data-path layouts: A/D and F
    # put warp w at the start of its quadrant, lane 32w, with F (M=64)
    # using only the first 16 lanes; B (cta_group=2, M=128) pairs warps
    # on lanes and splits them across columns.
    var upper_block_row: Int
    var block_col: Int
    comptime if cta_group == 1 or MMA_M == 256:
        upper_block_row = 2 * Int(warp_id)
        block_col = 0
    else:
        comptime assert (
            BN % stageN == 0
        ), "BN must be a multiple of the stage width to tile by stages"
        upper_block_row = 2 * (Int(warp_id) % 2)
        block_col = (BN // stageN) * (Int(warp_id) // 2)
    var staged_c_col = block_col * stageN

    var accum = AccumTile[accum_type](
        AccumStorage[accum_type](tmem_addr), ACCUM_LAYOUT
    )
    var mma_output_stage = mma_output_pipeline.consumer_stage()
    var stage_tile = accum.tile[TMEM_NUM_LANES, stage_stride_cols](
        Coord(Idx[0], Int(mma_output_stage))
    )
    mma_output_pipeline.wait_producer()

    comptime a_scales_smem_tile_size = a_scales_smem_layout.static_product
    var a_scales_smem = TileTensor(
        a_scales_smem_base.unsafe_offset(
            Int(tma_load_stage_index) * a_scales_smem_tile_size
        ),
        row_major[
            a_scales_smem_layout.static_shape[0],
            a_scales_smem_layout.static_shape[1],
        ](),
    )
    comptime assert type_of(a_scales_smem).flat_rank == 2

    # The A scale of a register is that of the accumulator row its cell is
    # in; the rows do not depend on the stage, so read them from stage 0.
    var upper_view = tmem_16x256b(
        stage_tile.tile[FRAGMENT_LANES, stageN](
            Coord(upper_block_row, block_col)
        )
    )
    var lower_view = tmem_16x256b(
        stage_tile.tile[FRAGMENT_LANES, stageN](
            Coord(upper_block_row + 1, block_col)
        )
    )
    var upper_sfa_smem = SIMD[accum_type, 2]()
    var lower_sfa_smem = SIMD[accum_type, 2]()
    comptime for i in range(2):
        comptime cell_coord = Coord(coord[0, i], Idx[0])
        var upper_row = _accum_row[mma_shape, cta_group](
            tmem_cell(upper_view, cell_coord)[0]
        )
        upper_sfa_smem[i] = a_scales_smem[0, upper_row].cast[accum_type]()
        comptime if is_lower_frag_required:
            var lower_row = _accum_row[mma_shape, cta_group](
                tmem_cell(lower_view, cell_coord)[0]
            )
            lower_sfa_smem[i] = a_scales_smem[0, lower_row].cast[accum_type]()

    syncwarp()
    if lane_id() < Int(CLUSTER_SIZE):
        _ = load_mma_pipeline.consumer_mbar(tma_load_stage_index)[].arrive()
    syncwarp()

    comptime for stage in range(num_stages):
        var upper_frag = stack_allocation[
            dtype=accum_type, address_space=.local
        ](FragRegs)
        var lower_frag = stack_allocation[
            dtype=accum_type, address_space=.local
        ](FragRegs)
        tmem_copy_async(
            upper_frag,
            tmem_16x256b(
                stage_tile.tile[FRAGMENT_LANES, stageN](
                    Coord(upper_block_row, block_col + stage)
                )
            ),
        )
        comptime if is_lower_frag_required:
            tmem_copy_async(
                lower_frag,
                tmem_16x256b(
                    stage_tile.tile[FRAGMENT_LANES, stageN](
                        Coord(upper_block_row + 1, block_col + stage)
                    )
                ),
            )
        TMemEngine.wait_load()

        comptime if stage == num_stages - 1:
            comptime if cta_group == 1:
                _ = mbarrier_arrive(
                    mma_output_pipeline.consumer_mbar(mma_output_stage)
                )
            else:
                umma_arrive_leader_cta(
                    mma_output_pipeline.consumer_mbar(mma_output_stage)
                )

        var b_scale: Scalar[accum_type]

        comptime if MMA_N != BK:
            # check if we cross the border between the two scale_b
            b_scale = (
                b_scale_0 if (stage * stageN + staged_c_col)
                < b_scale_next_n else b_scale_1
            )
        else:
            b_scale = b_scale_0

        # The two columns of a register pair are in one row and use its
        # scale, so one packed FMA updates both.
        comptime align = align_of[Scalar[accum_type]]()
        var upper_scales = upper_sfa_smem * b_scale
        var lower_scales = lower_sfa_smem * b_scale
        comptime for r in range(repeats):
            comptime for i in range(2):
                comptime cell = Coord(coord[0, i], Idx[r])
                comptime k = Int(FragRegs(cell))
                c_upper_main_tile.store[width=2, alignment=align](
                    coord[stage, k],
                    _fma_pair(
                        upper_frag.load[width=2, alignment=align](cell),
                        SIMD[accum_type, 2](upper_scales[i]),
                        c_upper_main_tile.load[width=2, alignment=align](
                            coord[stage, k]
                        ),
                    ),
                )
                comptime if is_lower_frag_required:
                    c_lower_main_tile.store[width=2, alignment=align](
                        coord[stage, k],
                        _fma_pair(
                            lower_frag.load[width=2, alignment=align](cell),
                            SIMD[accum_type, 2](lower_scales[i]),
                            c_lower_main_tile.load[width=2, alignment=align](
                                coord[stage, k]
                            ),
                        ),
                    )


@__llvm_metadata(
    `nvvm.cluster_dim`=StaticTuple[Int32, 3](
        Int32(cluster_shape[0]),
        Int32(cluster_shape[1]),
        Int32(cluster_shape[2]),
    )
)
@__llvm_arg_metadata(a_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(b_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(c_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(a_scales_tma_op, `nvvm.grid_constant`)
@__name(
    t"blackwell_gmm_warp_specialized_blockwise_fp8_{a_type}_{b_type}_{c_type}",
)
def blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    c_tile_shape: Coord,
    c_desc_shape: Coord,
    a_scales_tile_shape: Coord,
    a_scales_desc_shape: Coord,
    a_scales_type: DType,
    OffsetsLayoutType: TensorLayout,
    a_scales_gmem_layout: TensorLayout,
    b_scales_type: DType,
    b_scales_layout: TensorLayout,
    c_layout: TensorLayout,
    transpose_b: Bool,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    num_pipeline_stages: Int,
    cluster_shape: Coord[Int, Int, Int],
    expert_n: Int,
    expert_ids_layout: TensorLayout,
    b_scales_n: Int,
    swap_ab: Bool = False,
    warp_scan: Bool = False,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    num_active_experts: Int32,
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    c_tma_op: TMATensorTile[c_type, c_tile_shape, c_desc_shape],
    c: TileTensor[c_type, c_layout, MutAnyOrigin],
    a_scales_tma_op: TMATensorTile[
        a_scales_type,
        a_scales_tile_shape,
        a_scales_desc_shape,
    ],
    a_offsets: ImmTileTensor[.uint32, OffsetsLayoutType, ImmAnyOrigin],
    num_iters: Int32,
    b_scales: TileTensor[b_scales_type, b_scales_layout, ImmAnyOrigin],
    expert_ids: TileTensor[.int32, expert_ids_layout, ImmAnyOrigin],
    problem_shape: StaticTuple[Int32, 3],
    a_scales_gmem: TileTensor[
        a_scales_type, a_scales_gmem_layout, ImmAnyOrigin
    ],
):
    comptime assert a_scales_gmem.rank == b_scales.rank == 2
    comptime assert a_scales_gmem.flat_rank == b_scales.flat_rank == 2
    comptime assert expert_ids.rank == expert_ids.flat_rank == 1

    var _num_active_experts = Int(num_active_experts)
    var _num_iters = Int(num_iters)
    comptime num_output_warps = 4

    comptime accum_type = get_accum_type[a_type]()

    comptime assert (
        b_scales_type == a_scales_type and accum_type == .float32
    ), "a_scales_type must equal b_scales_type, and accum_type must be float32"
    comptime assert transpose_b, "only support k-major B"

    comptime SCHEDULER_THREADS = WARP_SIZE
    comptime TMA_LOAD_THREADS = WARP_SIZE
    comptime MMA_THREADS = WARP_SIZE
    comptime EPILOGUE_THREADS = num_output_warps * WARP_SIZE
    comptime CLUSTER_SIZE = config.cluster_shape[0] * config.cluster_shape[1]
    comptime clc_producer_arv_count = 1
    comptime clc_consumer_arv_count = SCHEDULER_THREADS + CLUSTER_SIZE * (
        TMA_LOAD_THREADS + MMA_THREADS + EPILOGUE_THREADS
    )

    # For ld from TMEM, use same per-stage stride in column field.
    comptime NUM_TMEM_COLS = 512
    comptime stage_stride_cols = NUM_TMEM_COLS // config.num_accum_pipeline_stages

    comptime clc_throttle_producer_arv_count = TMA_LOAD_THREADS
    comptime clc_throttle_consumer_arv_count = SCHEDULER_THREADS

    comptime accum_pipeline_producer_arv_count = 1
    comptime accum_pipeline_consumer_arv_count = config.cta_group * EPILOGUE_THREADS

    comptime BM = config.block_tile_shape[0]
    comptime BN = config.block_tile_shape[1]
    comptime BK = config.block_tile_shape[2]
    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    comptime assert BK == 128, "Only support BK = 128"
    comptime assert MMA_N <= BK or gcd(MMA_N, BK) == MMA_N - BK, String(
        t"MMA_N <= BK or gcd(MMA_N, BK) == MMA_N - BK. MMA_N={MMA_N}, GCD="
        t"{gcd(MMA_N, BK)}"
    )

    comptime num_m_mmas = BM // (config.mma_shape[0] // config.cta_group)
    comptime num_n_mmas = BN // (config.mma_shape[1] // config.cta_group)
    comptime num_k_mmas = BK // config.mma_shape[2]

    comptime CLUSTER_M: Int = config.cluster_shape[0]
    comptime CLUSTER_N: Int = config.cluster_shape[1]

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[0].static_value
    comptime b_tma_rows = b_desc_shape.Ts[0].static_value
    # keep the physical SMEM buffer BM x MMA_N
    comptime a_smem_layout = tile_layout_k_major_typed[
        a_type, BM, BK, swizzle_mode=config.a_swizzle
    ]
    # B is K-major only, as asserted at the top of the kernel.
    comptime b_smem_layout = tile_layout_k_major_typed[
        b_type, BN, BK, swizzle_mode=config.b_swizzle
    ]

    # TMA writes each stage's scales strip to a 128-byte-aligned address.
    comptime a_scales_smem_layout = row_major[
        1, max(BM, 128 // size_of[a_scales_type]())
    ]()

    var base_ptr_smem = external_memory[
        Scalar[a_type],
        address_space=.shared,
        alignment=128,
    ]()

    comptime a_smem_size = a_smem_layout.size() * num_pipeline_stages
    comptime b_smem_size = b_smem_layout.size() * num_pipeline_stages
    comptime c_smem_size = config.output_tile_shape[
        0
    ] * config.output_tile_shape[1] * config.num_output_stages

    comptime a_scales_smem_size = a_scales_smem_layout.size() * num_pipeline_stages

    var a_smem_base = base_ptr_smem
    var b_smem_base = a_smem_base.unsafe_offset(a_smem_size).unsafe_bitcast[
        Scalar[b_type]
    ]()
    var c_smem_base = b_smem_base.unsafe_offset(b_smem_size).unsafe_bitcast[
        Scalar[c_type]
    ]()
    var a_scales_smem_base = c_smem_base.unsafe_offset(
        c_smem_size
    ).unsafe_bitcast[Scalar[a_scales_type]]()

    # TileTensor views of the same SMEM for consumer_main_loop (MMA path).
    var a_smem_tt = SMemTileArray2D[
        a_type,
        BM,
        BK,
        num_pipeline_stages,
        config.a_swizzle.bytes(),
    ](a_smem_base)
    var b_smem_tt = SMemTileArray2D[
        b_type,
        BN,
        BK,
        num_pipeline_stages,
        config.b_swizzle.bytes(),
    ](b_smem_base)
    var load_mma_mbar_ptr = (
        a_scales_smem_base.unsafe_offset(a_scales_smem_size)
    ).unsafe_bitcast[SharedMemBarrier]()

    # Load warp as producer and mma warp as consumer
    var load_mma_pipeline = ProducerConsumerPipeline[num_pipeline_stages](
        load_mma_mbar_ptr
    )

    var mma_output_mbar_ptr = load_mma_mbar_ptr.unsafe_offset(
        2 * num_pipeline_stages
    )
    var mma_output_pipeline = ProducerConsumerPipeline[
        config.num_accum_pipeline_stages
    ](mma_output_mbar_ptr)

    var clc_full_mbar_ptr = mma_output_mbar_ptr.unsafe_offset(
        2 * config.num_accum_pipeline_stages
    )
    var clc_empty_mbar_ptr = clc_full_mbar_ptr.unsafe_offset(
        config.num_clc_pipeline_stages
    )

    # Load warp as producer and scheduler warp as consumer.
    # No data dependence. Introduce dependence to prevent CLC goes too ahead.
    # In the extreme case, all ctas keep querying next work simultaneously,
    # there will be no guarantee they get balanced number of tiles.
    var load_clc_pipeline = ProducerConsumerPipeline[
        config.num_clc_pipeline_stages
    ](clc_empty_mbar_ptr.unsafe_offset(config.num_clc_pipeline_stages))

    var clc_response_ptr = (
        clc_empty_mbar_ptr.unsafe_offset(3 * config.num_clc_pipeline_stages)
    ).unsafe_bitcast[Int128]()

    var tmem_dealloc_mbar_ptr = (
        clc_response_ptr.unsafe_offset(config.num_clc_pipeline_stages)
    ).unsafe_bitcast[Int64]()

    var ptr_tmem_addr = tmem_dealloc_mbar_ptr.unsafe_offset(1).unsafe_bitcast[
        UInt32
    ]()

    var clc_response = clc_response_ptr.unsafe_bitcast[UInt128]()
    var clc_full_mbar = clc_full_mbar_ptr.unsafe_bitcast[SharedMemBarrier]()
    var clc_empty_mbar = clc_empty_mbar_ptr.unsafe_bitcast[SharedMemBarrier]()
    var tmem_dealloc_mbar = tmem_dealloc_mbar_ptr.unsafe_bitcast[
        SharedMemBarrier
    ]()

    var elect_one_warp = ufloordiv(thread_idx.x, WARP_SIZE) == 0
    var elect_one_thread = elect_one_sync_with_mask()
    var elect_one_cta = (
        block_rank_in_cluster() % 2 == 0 if config.cta_group == 2 else True
    )
    var is_first_cta_in_cluster = block_rank_in_cluster() == 0
    comptime max_tmem_cols = 512

    if elect_one_warp and elect_one_thread:
        a_tma_op.prefetch_descriptor()
        b_tma_op.prefetch_descriptor()
        c_tma_op.prefetch_descriptor()
        a_scales_tma_op.prefetch_descriptor()

        load_mma_pipeline.init_mbars(
            Int32(1),
            Int32(
                config.cluster_shape[0] // config.cta_group
                + config.cluster_shape[1]
                - 1
                + CLUSTER_SIZE * (EPILOGUE_THREADS // 32)
            ),
        )

        mma_output_pipeline.init_mbars(
            accum_pipeline_producer_arv_count,
            Int32(accum_pipeline_consumer_arv_count),
        )
        load_clc_pipeline.init_mbars(
            Int32(clc_throttle_producer_arv_count),
            Int32(clc_throttle_consumer_arv_count),
        )

        tmem_dealloc_mbar[].init(Int32(EPILOGUE_THREADS * config.cta_group))

    comptime for i in range(config.num_clc_pipeline_stages):
        clc_full_mbar.unsafe_offset(i)[].init(clc_producer_arv_count)
        clc_empty_mbar.unsafe_offset(i)[].init(Int32(clc_consumer_arv_count))

    fence_mbarrier_init()
    cluster_sync()

    var clc_pipe_producer_state = PipelineState[config.num_clc_pipeline_stages](
        0, 1, 0
    )
    var clc_pipe_consumer_state = PipelineState[
        config.num_clc_pipeline_stages
    ]()

    var mma_op = MmaOpSM100_SS[
        c_type,
        a_type,
        b_type,
        config.block_tile_shape,
        config.mma_shape,
        accum_type=accum_type,
        cta_group=config.cta_group,
        cluster_shape=config.cluster_shape,
        a_swizzle=config.a_swizzle,
        b_swizzle=config.b_swizzle,
        transpose_b=transpose_b,
    ]()
    # Swapped AB puts the tile's weight rows on the MMA's M side and its
    # token rows on N.
    var swap_mma_op = MmaOpSM100_SS[
        c_type,
        b_type,
        a_type,
        (BN, BM, BK),
        (BN, BM, MMA_K),
        accum_type=accum_type,
        cta_group=1,
        a_swizzle=config.b_swizzle,
        b_swizzle=config.a_swizzle,
        transpose_b=transpose_b,
    ]()

    # var scheduler = TileScheduler[
    #     num_stages = config.num_clc_pipeline_stages,
    #     cluster_shape = Index[dtype = DType.uint32](
    #         config.cluster_shape[0],
    #         config.cluster_shape[1],
    #         config.cluster_shape[2],
    #     ),
    #     block_swizzle_size = config.block_swizzle_size,
    #     rasterize_order = config.raster_order,
    # ](cluster_dim, clc_response, clc_full_mbar, clc_empty_mbar)

    # Everything above touches only this CTA's descriptors, shared memory and
    # mbarriers, so it overlaps the predecessor grid's tail. The predecessor
    # writes `a_offsets`, `expert_ids`, A and its scales, and the scheduler
    # reads `a_offsets` first, so every warp waits here. The wait is a call,
    # which keeps ptxas from moving read-only loads above it; the scheduler
    # still reads the offsets with plain loads, as the bf16 kernel does.
    comptime if pdl_level > PDLLevel.OFF:
        wait_on_dependent_grids()

    var scheduler = TileScheduler[
        static_MN=expert_n,
        cluster=(
            config.cluster_shape[0],
            config.cluster_shape[1],
            config.cluster_shape[2],
        ),
        cta_group=config.cta_group,
        tile_shape=config.block_tile_shape,
        swapAB=False,
        invariant_offsets=pdl_level == PDLLevel.OFF,
        warp_scan=warp_scan,
    ](_num_active_experts, a_offsets)

    var work_info = scheduler.fetch_next_work()

    var rank_m = block_id_in_cluster.x
    var rank_n = block_id_in_cluster.y

    # (peer_id, mma_coord_m, mma_coord_n)
    var peer_cta_coord = (
        umod(rank_m, config.cta_group),
        ufloordiv(rank_m, config.cta_group),
        rank_n,
    )  # v,m,n

    var a_multicast_mask: UInt16 = 0x0
    var b_multicast_mask: UInt16 = 0x0

    # TODO: find a generic way to calculate multicast mask
    comptime for i in range(CLUSTER_N):
        a_multicast_mask |= UInt16(1 << (i * CLUSTER_M))
    # they all have the same v and m, but different n,

    comptime for i in range(CLUSTER_M // config.cta_group):
        b_multicast_mask |= UInt16(1 << (i * config.cta_group))

    a_multicast_mask <<= UInt16(rank_m)
    b_multicast_mask <<= UInt16(peer_cta_coord[0])
    b_multicast_mask <<= UInt16(rank_n * CLUSTER_M)

    var self_mask = 1 << Int(block_rank_in_cluster())
    var peer_mask = 1 << Int(block_rank_in_cluster() + 1)
    var mma_complete_mask = self_mask | peer_mask

    if WarpRole.is_main_load():
        # var required_clc_query = True

        var total_m = Int(a_scales_gmem.dim[1]())
        var warp_copied = False

        while not work_info.is_done():
            if (
                not work_info.is_valid()
                or expert_ids[Int(scheduler.current_group_idx)] < 0
            ):
                work_info = scheduler.fetch_next_work()
                continue
            # DO TMA LOAD

            var expert_end_row = Int(
                rebind[UInt32](
                    scheduler.group_offsets[
                        Int(scheduler.current_group_idx + 1)
                    ]
                )
            )
            var m_tile_global_start = Int(work_info.m)
            var scales_by_warp = not _a_scales_tile_fits_tma[
                a_scales_type, config.block_tile_shape[0]
            ](m_tile_global_start, total_m)

            for i in range(_num_iters):
                load_AB[
                    a_smem_layout_t=type_of(a_smem_layout),
                    a_smem_layout=a_smem_layout,
                    b_smem_layout_t=type_of(b_smem_layout),
                    b_smem_layout=b_smem_layout,
                    a_scales_smem_layout_t=type_of(a_scales_smem_layout),
                    a_scales_smem_layout=a_scales_smem_layout,
                    block_tile_shape=config.block_tile_shape,
                    mma_shape=config.mma_shape,
                    cta_group=config.cta_group,
                ](
                    a_tma_op,
                    b_tma_op,
                    a_scales_tma_op,
                    a_smem_base,
                    b_smem_base,
                    a_scales_smem_base,
                    load_mma_pipeline,
                    peer_cta_coord,
                    (Int(work_info.m), Int(work_info.n)),
                    a_multicast_mask,
                    b_multicast_mask,
                    i,
                    elect_one_cta,
                    scheduler,
                    expert_ids,
                    a_scales_gmem,
                    scales_by_warp,
                    expert_end_row,
                    warp_copied,
                )
                load_mma_pipeline.producer_step()
            warp_copied = warp_copied or scales_by_warp

            syncwarp()
            var next_work_info = scheduler.fetch_next_work()
            work_info = next_work_info

        comptime for i in range(num_pipeline_stages):
            load_mma_pipeline.wait_consumer()
            load_mma_pipeline.producer_step()

    if WarpRole.is_mma():
        tcgen05_alloc[Int32(config.cta_group)](ptr_tmem_addr, max_tmem_cols)
        syncwarp()
        # non blocking, arrives and proceeds
        named_barrier_arrive[Int32(MMA_THREADS + EPILOGUE_THREADS)](1)

        # The allocation stays below the wait: a CTA holding the SM's TMEM
        # while it waits could deadlock against a predecessor CTA still
        # resident on the SM. Releasing dependents only lets them be
        # scheduled; their own wait blocks until this grid completes, and
        # this CTA already holds its TMEM, so they cannot starve it.
        comptime if pdl_level == PDLLevel.OVERLAP_AT_BEGINNING:
            launch_dependent_grids()

        var tmem_addr = ptr_tmem_addr[]

        while not work_info.is_done():
            if (
                not work_info.is_valid()
                or expert_ids[Int(scheduler.current_group_idx)] < 0
            ):
                work_info = scheduler.fetch_next_work()
                continue
            # scheduler fetch next work
            var next_work_info = scheduler.fetch_next_work()
            # DO MMA
            if elect_one_cta:
                for _ in range(_num_iters):
                    var mma_output_mma_stage = (
                        mma_output_pipeline.producer_stage()
                    )
                    mma_output_pipeline.wait_consumer()
                    var tmem_offset = tmem_addr + (
                        mma_output_mma_stage * UInt32(stage_stride_cols)
                    )

                    comptime if swap_ab:
                        var mma_stage = load_mma_pipeline.consumer_stage()
                        load_mma_pipeline.wait_producer()
                        if elect_one_sync():
                            swap_mma_op.mma(
                                b_smem_tt[mma_stage],
                                a_smem_tt[mma_stage],
                                tmem_offset,
                                init_c=True,
                            )
                            swap_mma_op.commit(
                                load_mma_pipeline.consumer_mbar(mma_stage)
                            )
                    else:
                        consumer_main_loop[
                            block_tile_shape=config.block_tile_shape,
                            mma_shape=config.mma_shape,
                            cta_group=config.cta_group,
                            cluster_shape=config.cluster_shape,
                        ](
                            tmem_offset,
                            a_smem_tt,
                            b_smem_tt,
                            load_mma_pipeline,
                            mma_op,
                            elect_one_warp,
                            0,
                            0,
                        )
                    load_mma_pipeline.consumer_step()

                    # mma arrive multicast will track completion of all mma prior to this barrier.
                    if elect_one_sync():
                        comptime if config.cta_group == 1:
                            mma_arrive[config.cta_group](
                                mma_output_pipeline.producer_mbar(
                                    mma_output_mma_stage
                                )
                            )
                        else:
                            mma_arrive_multicast[config.cta_group](
                                mma_output_pipeline.producer_mbar(
                                    mma_output_mma_stage
                                ),
                                UInt16(mma_complete_mask),
                            )
                    mma_output_pipeline.producer_step()

            work_info = next_work_info

        tcgen05_release_allocation_lock[Int32(config.cta_group)]()

        # wait for epilogue to finish
        tmem_dealloc_mbar[].wait()

        tcgen05_dealloc[Int32(config.cta_group)](tmem_addr, max_tmem_cols)

    if WarpRole.is_epilogue():
        named_barrier[Int32(MMA_THREADS + EPILOGUE_THREADS)](1)
        var tmem_addr = ptr_tmem_addr[]

        while not work_info.is_done():
            if not work_info.is_valid():
                work_info = scheduler.fetch_next_work()
                continue

            comptime if swap_ab:
                _promote_and_store_swapped[
                    block_tile_shape=config.block_tile_shape,
                    CLUSTER_SIZE=Int32(CLUSTER_SIZE),
                    stage_stride_cols=stage_stride_cols,
                    a_scales_stage_stride=a_scales_smem_layout.static_product,
                ](
                    c,
                    b_scales,
                    b_scales_n,
                    a_scales_smem_base,
                    mma_output_pipeline,
                    tmem_addr,
                    load_mma_pipeline,
                    work_tile_coord=(Int(work_info.m), Int(work_info.n)),
                    num_k_iters=_num_iters,
                    expert_ids=expert_ids,
                    scheduler=scheduler,
                )
                work_info = scheduler.fetch_next_work()
                continue

            # TODO: zero output

            comptime c_smem_layout = row_major[
                config.output_tile_shape[0], config.output_tile_shape[1]
            ]()
            comptime reg_info = _get_accumulator_size[
                c_smem_layout=type_of(c_smem_layout),
                block_tile_shape=config.block_tile_shape,
                mma_shape=config.mma_shape,
                cta_group=config.cta_group,
            ]()

            comptime is_lower_frag_required = not (
                config.cta_group == 1 and config.block_tile_shape[0] == 64
            )
            # final results accumulator regs for C
            var c_upper_main_tile = stack_allocation[
                dtype=accum_type, address_space=.local
            ](row_major[reg_info[0], reg_info[1]]())

            var c_lower_main_tile = stack_allocation[
                dtype=accum_type, address_space=.local
            ](row_major[reg_info[0], reg_info[1]]())

            _ = c_upper_main_tile.fill(0.0)

            comptime if is_lower_frag_required:
                _ = c_lower_main_tile.fill(0.0)

            for k_iter in range(_num_iters):
                promote_accumulators[
                    a_scales_smem_layout=type_of(a_scales_smem_layout),
                    block_tile_shape=config.block_tile_shape,
                    mma_shape=config.mma_shape,
                    cta_group=config.cta_group,
                    CLUSTER_SIZE=Int32(CLUSTER_SIZE),
                    is_lower_frag_required=is_lower_frag_required,
                    num_output_warps=num_output_warps,
                    stage_stride_cols=stage_stride_cols,
                ](
                    b_scales,
                    b_scales_n,
                    a_scales_smem_base,
                    c_upper_main_tile,
                    c_lower_main_tile,
                    mma_output_pipeline,
                    tmem_addr,
                    load_mma_pipeline,
                    work_tile_coord=(Int(work_info.m), Int(work_info.n)),
                    elect_one_warp=elect_one_warp,
                    k_iter=k_iter,
                    problem_shape=problem_shape,
                    expert_ids=expert_ids,
                    scheduler=scheduler,
                )
                load_mma_pipeline.consumer_step()
                mma_output_pipeline.consumer_step()

            # TODO (KERN-2081): investigate why this barrier is needed and if we can move/remove it
            named_barrier[Int32(num_output_warps * WARP_SIZE)]()

            # wait for CUDA core promotion to finish and store result
            # scheduler fetch next work
            multi_stage_reg_epilogue[
                c_smem_layout_t=type_of(c_smem_layout),
                c_smem_layout=c_smem_layout,
                c_static_N=expert_n,
                block_tile_shape=config.block_tile_shape,
                mma_shape=config.mma_shape,
                is_lower_frag_required=is_lower_frag_required,
                cta_group=config.cta_group,
                num_output_warps=num_output_warps,
                c_swizzle=config.c_swizzle,
            ](
                c_upper_main_tile,
                c_lower_main_tile,
                c_smem_base.as_unsafe_any_origin(),
                c_tma_op,
                c,
                c_coord=(Int(work_info.m), Int(work_info.n)),
                elect_one_warp=elect_one_warp,
                group_end_idx=rebind[UInt32](
                    scheduler.group_offsets[
                        Int(scheduler.current_group_idx + 1)
                    ]
                ),
            )

            var next_work_info = scheduler.fetch_next_work()
            work_info = next_work_info

        comptime if config.cta_group == 2:
            _ = tmem_dealloc_mbar[].arrive_cluster(block_rank_in_cluster() ^ 1)
        _ = tmem_dealloc_mbar[].arrive()

    # A dependent's own wait still blocks until this grid has completed and
    # its stores are visible.
    comptime if pdl_level > PDLLevel.OFF and (
        pdl_level != PDLLevel.OVERLAP_AT_BEGINNING
    ):
        launch_dependent_grids()


def grouped_matmul_sm100_blockwise_scaled_fp8_persistent[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    transpose_b: Bool,
    //,
    *,
    config: MatmulConfig[a_type, b_type, c_type, transpose_b],
    swap_ab: Bool = False,
    warp_scan: Bool = False,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    a_offsets: TileTensor[
        mut=False, a_offsets_type, address_space=.generic, ...
    ],
    expert_ids: TileTensor[
        mut=False, expert_ids_type, address_space=.generic, ...
    ],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Launches the persistent warp-specialized SM100 blockwise-scaled FP8 grouped GEMM kernel.

    Builds TMA descriptors for A, B, C, and A scales, sizes the
    pipeline stages from available SMEM, and enqueues
    `blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel` with a
    grid of one block per SM. Falls back to the naive blockwise FP8
    grouped matmul when the A scales K-row stride is not 16-byte aligned.

    Parameters:
        c_type: Element type of the output `C` tensor (inferred).
        a_type: Element type of the input `A` tensor (inferred). Must be
            `float8_e4m3fn`.
        b_type: Element type of the input `B` tensor (inferred). Must be
            `float8_e4m3fn`.
        a_scales_type: Element type of the `a_scales` tensor (inferred).
            Must equal `b_scales_type`.
        b_scales_type: Element type of the `b_scales` tensor (inferred).
            Must equal `a_scales_type`.
        a_offsets_type: Element type of the `a_offsets` tensor (inferred).
        expert_ids_type: Element type of the `expert_ids` tensor (inferred).
        transpose_b: Whether `B` is stored transposed (inferred). Must be
            `True`.
        config: Matmul configuration specifying block tile shape, MMA
            shape, and TMA swizzle modes. Must have `cta_group == 1` and
            `cluster_shape == (1, 1, 1)`.
        swap_ab: Whether the MMA runs transposed: the tile's 128 weight
            rows on its M side and its token rows on N, so a tile of a few
            routed rows does not fill a 64-row MMA and its promotion.
            `config.mma_shape` then gives (token rows, weight rows, MMA_K)
            of a tile; the token rows must be a power of two from 16, and
            N a multiple of the 128 weight rows.
        warp_scan: Whether the lanes of a warp scan a warp of groups at once
            for the next tile (`TileScheduler`'s `warp_scan`); see
            `warp_scan_pays` for when that is faster.
        pdl_level: Programmatic dependent launch level. Above
            `PDLLevel.OFF` the kernel waits for its predecessor grid before
            its first global read. `PDLLevel.OVERLAP_AT_BEGINNING` releases
            dependent grids after the TMEM allocation, any other level at
            the end of the kernel (defaults to
            `PDLLevel.OVERLAP_AT_BEGINNING`).

    Args:
        c: Output tensor of shape `[total_tokens, N]` holding the
            grouped matmul results.
        a: Input activation tensor of shape `[total_tokens, K]` in FP8.
            `K` must be a multiple of `BK`.
        b: Contiguous row-major weight tensor of shape
            `[num_experts, N, K]` in FP8.
        a_scales: Per-block scales for `A` of shape `[K // BK,
            total_tokens]` where `BK` is the scaling block size. The
            `total_tokens * size_of(a_scales_type)` byte stride must be
            16-byte aligned or this kernel falls back to the naive path.
        b_scales: Contiguous row-major scales for `B` of shape
            `[num_experts, N // BN, K // BK]` where `BN` and `BK` are the
            scaling block sizes.
        a_offsets: Cumulative row offsets per expert, length
            `num_active_experts + 1`. Entry `i + 1` minus entry `i` gives
            the row count for expert `i`.
        expert_ids: Expert index for each active expert slot, mapping the
            grid Z index to the corresponding row offset in `B`.
        max_num_tokens_per_expert: Maximum number of tokens assigned to any
            single expert, used to size the grid M dimension.
        num_active_experts: Number of active experts in this grouped
            matmul, used to size the grid Z dimension.
        ctx: Device context used to enqueue the kernel.
    """
    comptime assert config.cta_group == 1, "Only support cta_group == 1"
    comptime assert (
        config.cluster_shape[0] == 1
        and config.cluster_shape[1] == 1
        and config.cluster_shape[2] == 1
    ), String(
        t"Only support cluster_shape == (1, 1, 1). Got {config.cluster_shape}"
    )
    comptime assert transpose_b, "Only support transposed B"

    comptime assert (
        a_type == b_type and a_type == .float8_e4m3fn
    ), "Only support float8_e4m3fn"

    comptime assert (
        a_scales_type == b_scales_type
    ), "a_scales_type must equal b_scales_type"

    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    comptime BM = MMA_M // config.cta_group
    comptime BN = MMA_N // config.cta_group
    comptime BK = config.block_tile_shape[2]

    comptime assert not config.AB_swapped, "Swapped AB is not supported"

    # Extract compile-time shapes from TileTensors.
    comptime num_experts = b.static_shape[0]
    comptime N = c.static_shape[1]
    comptime K = a.static_shape[1]

    # The swapped epilogue bounds its stores by token row only, so every
    # tile's weight rows must lie inside N.
    comptime assert not swap_ab or (
        BN == 128
        and N % BN == 0
        and BM >= 16
        and BM.is_power_of_two()
        and BM <= 512 // config.num_accum_pipeline_stages
        # The promotion waits on two stages before it releases either.
        and config.num_accum_pipeline_stages >= 2
        and config.num_pipeline_stages >= 2
    ), "swap_ab needs 128 weight rows dividing N and a power-of-two token tile"

    # `_copy_a_scales_strip_from_gmem` reads one scale row per BK step without
    # masking the K-tail, so any caller must size K to a BK multiple.
    comptime assert K % BK == 0, "K must be a multiple of BK"

    comptime assert a.rank == c.rank == a_scales.rank == 2
    comptime assert a.flat_rank == c.flat_rank == a_scales.flat_rank == 2
    comptime assert b.rank == b_scales.rank == 3
    comptime assert b.flat_rank == b_scales.flat_rank == 3
    comptime assert a_offsets.rank == expert_ids.rank == 1
    comptime assert a_offsets.flat_rank == expert_ids.flat_rank == 1
    comptime assert b.is_row_major and b_scales.is_row_major

    # `create_tma_tile` rejects an `a_scales` whose K-row byte stride
    # (= total_m * size_of(scales)) is not 16-byte aligned. Detect that
    # at the host and fall back to the naive grouped FP8 kernel — the
    # per-tile `_a_scales_tile_fits_tma` predicate alone is not enough,
    # because descriptor creation fails before any tile runs.
    var total_m = Int(a_scales.dim(1))
    if total_m * size_of[a_scales_type]() % 16 != 0:
        naive_blockwise_scaled_fp8_grouped_matmul[
            BLOCK_DIM_M=16,
            BLOCK_DIM_N=16,
            transpose_b=transpose_b,
            scales_granularity_mnk=Coord[Int, Int, Int](1, 128, 128),
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            expert_ids,
            max_num_tokens_per_expert,
            num_active_experts,
            ctx,
        )
        return

    var a_tma_op = create_tensor_tile[
        coord[BM // config.cluster_shape[1], BK],
        swizzle_mode=config.a_swizzle,
    ](ctx, a)

    comptime expert_n = N
    # Reshape 3D weights to 2D for TMA.
    var b_2d = b.reshape(Coord(Idx[num_experts * N], Idx[K]))
    comptime g_bn = BN // (config.cluster_shape[0] // config.cta_group)
    comptime g_bm = g_bn if transpose_b else BK
    comptime g_bn2 = BK if transpose_b else g_bn
    var b_tma_op = create_tensor_tile[
        coord[g_bm, g_bn2],
        swizzle_mode=config.b_swizzle,
    ](ctx, b_2d)

    var a_scales_tma_op = create_tma_tile[1, BM](ctx, a_scales)

    # For MMA_M=128, output tile has 128 rows and each 64 rows belongs to one c tile.
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-b
    comptime gbf_c_m = (
        config.output_tile_shape[0] if (
            MMA_M == 256 or config.cta_group == 1
        ) else 64
    )
    comptime gbf_c_n = config.output_tile_shape[1]
    comptime c_tma_tile_shape = coord[gbf_c_m, gbf_c_n]

    var c_tma_op = create_tensor_tile[
        c_tma_tile_shape,
        swizzle_mode=config.c_swizzle,
    ](ctx, c)

    comptime b200_smem = B200.gpu_info().shared_memory_per_multiprocessor - 1024
    comptime a_smem_bytes_per_stage = BM * BK * size_of[a_type]()
    comptime b_smem_bytes_per_stage = BN * BK * size_of[b_type]()
    comptime a_scales_smem_bytes_per_stage = max(
        BM * size_of[a_scales_type](), 128
    )
    comptime AB_smem_per_stage = a_smem_bytes_per_stage + b_smem_bytes_per_stage

    comptime c_smem_bytes = config.output_tile_shape[
        0
    ] * config.output_tile_shape[1] * config.num_output_stages * size_of[
        c_type
    ]()

    comptime MBAR_BYTES = size_of[Int64]()  # 8 bytes per barrier
    comptime CLC_RESPONSE_BYTES = size_of[Int128]()  # 16 bytes per response
    comptime TMEM_ADDR_BYTES = size_of[
        Int32
    ]()  # 4 bytes or 32 bits for tensor memory address

    comptime accum_full_mbar_bytes = MBAR_BYTES * config.num_accum_pipeline_stages
    comptime accum_empty_mbar_bytes = MBAR_BYTES * config.num_accum_pipeline_stages

    comptime clc_response_bytes = CLC_RESPONSE_BYTES * config.num_clc_pipeline_stages
    comptime clc_full_mbar_bytes = MBAR_BYTES * config.num_clc_pipeline_stages
    comptime clc_empty_mbar_bytes = MBAR_BYTES * config.num_clc_pipeline_stages
    comptime clc_throttle_full_mbar_bytes = MBAR_BYTES * config.num_clc_pipeline_stages
    comptime clc_throttle_empty_mbar_bytes = MBAR_BYTES * config.num_clc_pipeline_stages

    comptime tmem_addr_bytes = TMEM_ADDR_BYTES
    comptime tmem_dealloc_mbar_bytes = MBAR_BYTES

    comptime tmem_writeout_smem = c_smem_bytes + tmem_addr_bytes + tmem_dealloc_mbar_bytes
    comptime accum_smem = accum_full_mbar_bytes + accum_empty_mbar_bytes
    comptime clc_smem = (
        clc_response_bytes
        + clc_full_mbar_bytes
        + clc_empty_mbar_bytes
        + clc_throttle_full_mbar_bytes
        + clc_throttle_empty_mbar_bytes
    )
    comptime smem_leftover = (b200_smem) - (
        clc_smem + accum_smem + tmem_writeout_smem
    )

    comptime tma_mbar_bytes_per_stage = MBAR_BYTES
    comptime mma_mbar_bytes_per_stage = MBAR_BYTES

    comptime producer_consumer_smem_per_stage = (
        AB_smem_per_stage
        + a_scales_smem_bytes_per_stage
        + tma_mbar_bytes_per_stage
        + mma_mbar_bytes_per_stage
    )

    comptime max_pipeline_stages: Int = (
        smem_leftover // producer_consumer_smem_per_stage
    )

    comptime assert (
        max_pipeline_stages >= 1
    ), "not enough smem even for one pipeline stage!"

    comptime producer_consumer_smem = producer_consumer_smem_per_stage * max_pipeline_stages

    comptime smem_size = (
        clc_smem + accum_smem + producer_consumer_smem + tmem_writeout_smem
    )

    # Extract scale shapes from TileTensors and reshape b_scales to 2D.
    comptime b_scales_expert = b_scales.static_shape[0]
    comptime b_scales_n = b_scales.static_shape[1]
    comptime b_scales_k = b_scales.static_shape[2]
    comptime a_scales_k = a_scales.static_shape[0]
    var b_scales_2d = b_scales.reshape(
        Coord(Idx[b_scales_expert * b_scales_n], Idx[b_scales_k])
    )

    comptime kernel = blackwell_gmm_tma_umma_warp_specialized_blockwise_fp8_kernel[
        a_type,
        b_type,
        c_type,
        type_of(a_tma_op).tile_shape,
        type_of(a_tma_op).desc_shape,
        type_of(b_tma_op).tile_shape,
        type_of(b_tma_op).desc_shape,
        type_of(c_tma_op).tile_shape,
        type_of(c_tma_op).desc_shape,
        type_of(a_scales_tma_op).tile_shape,
        type_of(a_scales_tma_op).desc_shape,
        a_scales_type,
        type_of(a_offsets).LayoutType,
        type_of(a_scales.layout),
        b_scales_type,
        type_of(b_scales_2d.layout),
        type_of(c.layout),
        transpose_b=transpose_b,
        config=config,
        num_pipeline_stages=max_pipeline_stages,
        cluster_shape=config.cluster_shape,
        expert_n=expert_n,
        expert_ids_layout=type_of(expert_ids.layout),
        b_scales_n=b_scales_n,
        swap_ab=swap_ab,
        warp_scan=warp_scan,
        pdl_level=pdl_level,
    ]

    # TODO
    var grid_dim = (
        B200.gpu_info().sm_count,
        1,
        1,
    )

    comptime cluster_shape = config.cluster_shape

    # TODO
    var problem_shape = StaticTuple[Int32, 3](
        Int32(max_num_tokens_per_expert), Int32(N), Int32(K)
    )

    ctx.enqueue_function[kernel](
        Int32(num_active_experts),
        a_tma_op,
        b_tma_op,
        c_tma_op,
        c.as_unsafe_any_origin(),
        a_scales_tma_op,
        a_offsets.as_unsafe_any_origin(),
        Int32(ceildiv(K, BK)),
        b_scales_2d.as_unsafe_any_origin(),
        expert_ids.as_unsafe_any_origin(),
        problem_shape,
        a_scales.as_unsafe_any_origin(),
        execution_config=GridBlockAttributeLaunchConfig(
            grid_dim=grid_dim,
            # 1 TMA, 1 MMA, 1 Scheduler, 4 EPILOGUE warps
            block_dim=(32 * 7),
            shared_mem_bytes=smem_size,
            attributes=pdl_launch_attributes(pdl_level),
        ),
    )


# ===----------------------------------------------------------------------=== #
# TileTensor primary implementation
# ===----------------------------------------------------------------------=== #


def sm100_decode_token_rows[N: Int, K: Int]() -> Int:
    """Token rows of the SM100 swapped-AB decode tile for an expert GEMM of
    `N` output columns and `K` reduction, or 0 when decode keeps the 64-row
    tile.

    While the groups average a few rows (decode), a swapped tile carries them
    without padding a 64-row MMA, and its promotion scales one weight row a
    thread. Scoped to the expert GEMMs measured in their models: GLM-5.3-Flash
    (hidden 4096, expert width 2048) and a hidden-6144 model with expert width
    2048, whose down projection averages under 2 rows a group, where 16 token
    rows run faster than 32.
    TODO(KERN-3992): widen to other expert shapes once they are measured in
    their models.
    """
    comptime if N == 4096 and (K == 4096 or K == 2048 or K == 6144):
        return 32
    elif N == 6144 and K == 2048:
        return 16
    return 0


@inline(.always)
def grouped_matmul_dynamic_scaled_fp8[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    a_scales_type: DType,
    b_scales_type: DType,
    a_offsets_type: DType,
    expert_ids_type: DType,
    //,
    input_scale_granularity: StaticString,
    weight_scale_granularity: StaticString,
    m_scale_granularity: Int,
    n_scale_granularity: Int,
    k_scale_granularity: Int,
    transpose_b: Bool = False,
    static_grid_z: Bool = False,
    pdl_level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING,
](
    c: TileTensor[mut=True, c_type, address_space=.generic, ...],
    a: TileTensor[mut=False, a_type, address_space=.generic, ...],
    b: TileTensor[mut=False, b_type, address_space=.generic, ...],
    a_scales: TileTensor[mut=False, a_scales_type, address_space=.generic, ...],
    b_scales: TileTensor[mut=False, b_scales_type, address_space=.generic, ...],
    a_offsets: TileTensor[
        mut=False, a_offsets_type, address_space=.generic, ...
    ],
    expert_ids: TileTensor[
        mut=False, expert_ids_type, address_space=.generic, ...
    ],
    max_num_tokens_per_expert: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
    decode_grid_m_cap: Int = 0,
    estimated_total_m: Int = 0,
) raises:
    """TileTensor primary implementation of `grouped_matmul_dynamic_scaled_fp8`.

    `estimated_total_m` is the caller's estimate of the routed rows in the
    call (0 when unknown); on SM100 it picks the tile size. `pdl_level` is
    the SM100 persistent kernel's programmatic dependent launch level
    (`grouped_matmul_sm100_blockwise_scaled_fp8_persistent`); the other
    kernels ignore it.
    """
    comptime assert c.rank == 2 and c.flat_rank == 2
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 3 and b.flat_rank == 3
    comptime assert a_scales.rank == 2 and a_scales.flat_rank == 2
    comptime assert b_scales.rank == 3 and b_scales.flat_rank == 3
    comptime assert a_offsets.rank == 1 and a_offsets.flat_rank == 1
    comptime assert expert_ids.rank == 1 and expert_ids.flat_rank == 1

    comptime assert (
        _is_sm10x_gpu(ctx.default_device_info)
        or ctx.default_device_info == H100.gpu_info()
        or ctx.target.is_amd_gpu()
    ), "Only support SM100, SM90, or AMD GPUs"
    comptime assert (
        m_scale_granularity == 1
        and n_scale_granularity == k_scale_granularity == 128
    ), "Only support (1,128,128) scale granularity"
    comptime assert transpose_b, "Only support transpose_b = True"
    comptime assert (
        a_type == b_type == .float8_e4m3fn
    ), "input A and B dtype should be float8_e4m3fn"
    comptime assert a_scales_type == b_scales_type and (
        a_scales_type == .float32 or a_scales_type == .bfloat16
    ), "input A and B scales dtype should be float32 or bfloat16"
    comptime assert (
        input_scale_granularity == "block"
        and weight_scale_granularity == "block"
    ), "Only support block-wise scale granularity"
    comptime assert a_offsets_type == .uint32, (
        "Only uint32 is supported for a_offsets in grouped blockwise scaled"
        " fp8 matmul"
    )
    comptime assert expert_ids_type == .int32, (
        "Only int32 is supported for expert_ids in grouped blockwise scaled"
        " fp8 matmul"
    )

    # Materialize runtime M dimension (may be required for TileTensor dim
    # caching before the value is used inside dispatch functions).
    _ = Int(a.dim[0]())

    if num_active_experts == 0 or max_num_tokens_per_expert == 0:
        return

    @inline(.always)
    def description_fn() {
        var c, var a, var a_scales, var b_scales, imm
    } -> String:
        # fmt: off
        return String(
            "(gpu",
            ";A=", c.dim(0), "x", a.dim(1), "x", a_type,
            ";C=", c.dim(0), "x", c.dim(1), "x", c_type,
            ";A_scales=[", a_scales.dim(0), ",", a_scales.dim(1), "]",
            ";B_scales=[", b_scales.dim(0), ",", b_scales.dim(1), ",", b_scales.dim(2), "]",
            ";num_experts=", b.static_shape[0],
            ";num_active_experts=", num_active_experts,
            ";max_num_tokens_per_expert=", max_num_tokens_per_expert,
            ";scale_granularity=(", m_scale_granularity, ",", n_scale_granularity, ",", k_scale_granularity, ")",
            ")"
        )
        # fmt: on

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        get_static_string[
            "grouped_matmul_dynamic_scaled_fp8_",
            String(t"{a_type}x{b_type}_to_{c_type}"),
            String(t"_scales_{a_scales_type}"),
        ](),
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(ctx),
    ):
        comptime if _is_sm10x_gpu(ctx.default_device_info):
            # static_grid_z / decode_grid_m_cap are honored only by the AMD
            # tiled blockwise-FP8 grouped kernel below.
            if decode_grid_m_cap:
                raise Error(
                    "decode_grid_m_cap is only honored by the AMD tiled"
                    " blockwise-FP8 grouped matmul"
                )
            comptime assert not static_grid_z, (
                "static_grid_z is only honored by the AMD tiled blockwise-FP8"
                " grouped matmul"
            )

            # MMA_N=128 halves the number of dispatched (expert, n) tiles vs
            # 64, which dominates runtime for small-M-per-expert decode.
            @inline(.always)
            def launch[
                mma_m: Int,
                swap_ab: Bool = False,
                accum_stages: Int = 2,
                warp_scan: Bool = False,
            ]() raises {imm}:
                comptime config = MatmulConfig[
                    a_type, b_type, c_type, transpose_b
                ](
                    cluster_shape=(1, 1, 1),
                    mma_shape=(mma_m, 128, 32),
                    cta_group=1,
                    AB_swapped=False,
                    k_group_size=1,
                    num_accum_pipeline_stages=accum_stages,
                )
                # Pass TileTensors directly — conversion happens inside.
                grouped_matmul_sm100_blockwise_scaled_fp8_persistent[
                    config=config,
                    swap_ab=swap_ab,
                    warp_scan=warp_scan,
                    pdl_level=pdl_level,
                ](
                    c,
                    a,
                    b,
                    a_scales,
                    b_scales,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                )

            # Once the rows average more than 128 a group (prefill), one
            # 128-row tile reads a group's weights half as often as two 64-row
            # tiles. `max_num_tokens_per_expert` cannot make this choice: the
            # expert-parallel path passes its static dispatch capacity there.
            comptime prefill_m = 128
            comptime decode_m = sm100_decode_token_rows[
                c.static_shape[1], a.static_shape[1]
            ]()
            comptime decode_rows_per_group = 8
            if estimated_total_m > prefill_m * num_active_experts:
                launch[prefill_m]()
                return
            comptime if decode_m > 0:
                if (
                    estimated_total_m > 0
                    and estimated_total_m
                    <= decode_rows_per_group * num_active_experts
                ):
                    if warp_scan_pays(estimated_total_m, num_active_experts):
                        launch[
                            decode_m,
                            swap_ab=True,
                            accum_stages=8,
                            warp_scan=True,
                        ]()
                    else:
                        launch[decode_m, swap_ab=True, accum_stages=8]()
                    return
            launch[64]()
            return

        else:
            # AMD gfx950 routes the E4M3 fp32-scale case to the tiled MFMA
            # kernel; anything else falls through to the naive reference below.
            comptime N = c.static_shape[1]
            comptime K = a.static_shape[1]
            comptime amd_tiled = (
                ctx.default_device_info == MI355X.gpu_info()
                and a_scales_type == .float32
                and b_scales_type == .float32
                and N > 0
                and K > 0
                and K % 128 == 0
                and N % 128 == 0
            )
            comptime if amd_tiled:
                blockwise_scaled_fp8_grouped_matmul_amd[
                    transpose_b=transpose_b,
                    N_SCALE=n_scale_granularity,
                    K_SCALE=k_scale_granularity,
                    static_grid_z=static_grid_z,
                ](
                    c,
                    a,
                    b,
                    a_scales,
                    b_scales,
                    a_offsets.bitcast[.uint32](),
                    expert_ids.bitcast[.int32](),
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                    decode_grid_m_cap,
                )
            else:
                # static_grid_z / decode_grid_m_cap are honored only by the AMD
                # tiled blockwise-FP8 grouped kernel above.
                if decode_grid_m_cap:
                    raise Error(
                        "decode_grid_m_cap is only honored by the AMD tiled"
                        " blockwise-FP8 grouped matmul"
                    )
                comptime assert not static_grid_z, (
                    "static_grid_z is only honored by the AMD tiled"
                    " blockwise-FP8 grouped matmul"
                )

                naive_blockwise_scaled_fp8_grouped_matmul[
                    BLOCK_DIM_M=16,
                    BLOCK_DIM_N=16,
                    transpose_b=transpose_b,
                    scales_granularity_mnk=Coord[Int, Int, Int](
                        m_scale_granularity,
                        n_scale_granularity,
                        k_scale_granularity,
                    ),
                ](
                    c,
                    a,
                    b,
                    a_scales,
                    b_scales,
                    a_offsets,
                    expert_ids,
                    max_num_tokens_per_expert,
                    num_active_experts,
                    ctx,
                )
