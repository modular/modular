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

"""Implements the warp-specialized block-scaled matmul kernel for SM100 (B200) GPUs, supporting MXFP8, MXFP4, NVFP4, and W4A8 (MXFP8 x MXFP4) block-scaled formats with TMA-based loads and UMMA tensor core operations."""

from std.math import align_up, ceildiv
from std.math.uutils import umod, ufloordiv
from std.sys import size_of

from max.gpu import WARP_SIZE, block_idx, grid_dim, thread_idx
from max.gpu.sync import barrier
from max.gpu.primitives.cluster import (
    block_rank_in_cluster,
    elect_one_sync,
    elect_one_sync_with_mask,
    cluster_wait,
    cluster_arrive_relaxed,
    cluster_sync,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.nvidia import GridBlockAttributeLaunchConfig
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.host.info import B200
from max.gpu import block_id_in_cluster
from max.gpu import warp_id as get_warp_id
from max.gpu.memory import (
    external_memory,
    fence_mbarrier_init,
)
from max.gpu.compute.arch.mma_nvidia_sm100 import *
from max.gpu.primitives.grid_controls import (
    launch_dependent_grids,
    pdl_launch_attributes,
    PDLLevel,
    wait_on_dependent_grids,
)
from max.gpu.sync import (
    named_barrier,
    named_barrier_arrive,
    syncwarp,
)
from max.gpu.compute.arch.tcgen05 import *
from layout import Coord, TileTensor, coord
from layout.coord import ComptimeInt, Idx
from layout.layout import Layout
from layout.tma_async import (
    PipelineState,
    SharedMemBarrier,
    TMATensorTile,
    _idx_product,
    create_tensor_tile,
)
from structured_kernels.kernel_common import _to_batched_3d
from structured_kernels.tile_types import (
    SMemTileArray2D,
    SMemTileArray2DRowMajor,
    SMemTileArrayWithLayout,
    internal_sf_k_major,
    sf_tile_dim0,
    sf_tile_dim1,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.config import (
    OutputPipelineConfig,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.output_writer import (
    TileWriter,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.tile_pipeline import (
    OutputStage,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.tile_scheduler_splitk import (
    SPLITK_COUNTER_SLOTS,
    SPLITK_COUNTER_STRIDE,
    SPLITK_SLOT_WORDS,
    SPLITK_TILE_COUNTERS,
    SplitKTileCounters,
    TileScheduler as SplitKTileScheduler,
    splitk_k_tiles_per_split,
    splitk_partials,
    splitk_tile_counters,
)

from std.utils.coord import Coord
from std.utils.index import Index
from std.utils.static_tuple import StaticTuple

from ....arch.sm100 import MmaOpSM100_BlockScaled_SS
from ....utils import (
    ElementwiseComputeFn,
    ElementwiseEpilogueFn,
    no_compute_fn,
    no_epilogue_fn,
)
from .config import BlockScaledMatmulConfig
from .tile_scheduler import TileScheduler

from ..profiler import (
    MatmulProfileWarp,
    MatmulWarpSpecializationWorkSpaceManager,
)
from structured_kernels.pipeline import ProducerConsumerPipeline
from structured_kernels.pipeline_backend import MbarPtr
from linalg.fp4_utils import (
    MXFP4_SF_DTYPE,
    MXFP8_SF_DTYPE,
    NVFP4_SF_DTYPE,
    SF_MN_GROUP_SIZE,
    SF_K_GROUP_SIZE,
    SF_ATOM_M,
    SF_ATOM_K,
    _is_packed_fp4,
    is_w4a8_operand_pair,
)
from .matmul import (
    WarpRole,
)
from linalg.matmul.gpu.sm100_structured.default.matmul import (
    _splitk_context,
)
from linalg.matmul.gpu.sm100.block_scaled_matmul_small_bn import (
    _blackwell_block_scaled_matmul_small_bn_impl,
)


struct B200BlockScaledMatmulSmem[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    config: BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ],
]:
    """Defines the shared memory layout for the B200 block-scaled matmul kernel, including A/B/C tiles, scale factor tiles, and pipeline barriers for TMA-MMA, accumulator, CLC, and TMEM deallocation.
    """

    comptime BM = Self.config.block_tile_shape[0]
    comptime BN = Self.config.block_tile_shape[1]
    comptime BK = Self.config.block_tile_shape[2]
    comptime output_m = Self.config.output_tile_shape[0]
    comptime output_n = Self.config.output_tile_shape[1]

    comptime MMA_M = Self.config.mma_shape[0]
    comptime MMA_N = Self.config.mma_shape[1]
    comptime MMA_K = Self.config.mma_shape[2]

    comptime AType = Scalar[Self.a_type]
    comptime BType = Scalar[Self.b_type]
    comptime CType = Scalar[Self.c_type]
    comptime AScalesType = Scalar[Self.sfa_dtype]
    comptime BScalesType = Scalar[Self.sfb_dtype]

    comptime a_smem_size = (Self.BM * Self.BK * Self.config.num_pipeline_stages)
    comptime b_smem_size = (Self.BN * Self.BK * Self.config.num_pipeline_stages)
    comptime c_smem_size = (
        Self.output_m * Self.output_n * Self.config.num_output_stages
    )

    comptime sfa_smem_size = (
        Self.config.num_sf_k_tiles
        * (Self.BM // SF_MN_GROUP_SIZE)
        * Self.config.sf_block_atom_size
        * Self.config.num_pipeline_stages
    )
    comptime sfb_smem_size = (
        Self.config.num_sf_k_tiles
        * (align_up(Self.MMA_N, SF_MN_GROUP_SIZE) // SF_MN_GROUP_SIZE)
        * Self.config.sf_block_atom_size
        * Self.config.num_pipeline_stages
    )

    comptime num_group_pipeline_stages = (
        Self.config.num_pipeline_stages // Self.config.k_group_size
    )

    # AB pipelines
    var a_smem: Array[Self.AType, Self.a_smem_size]
    var b_smem: Array[Self.BType, Self.b_smem_size]
    var c_smem: Array[Self.CType, Self.c_smem_size]
    var sfa_smem: Array[Self.AScalesType, Self.sfa_smem_size]
    var sfb_smem: Array[Self.BScalesType, Self.sfb_smem_size]

    var tma_mma_mbars: Array[
        SharedMemBarrier, Self.num_group_pipeline_stages * 2
    ]
    # ACCUM
    var accum_mbars: Array[
        SharedMemBarrier, Self.config.num_accum_pipeline_stages * 2
    ]

    # CLC
    var clc_mbars_full: Array[
        SharedMemBarrier, Self.config.num_clc_pipeline_stages
    ]
    var clc_mbars_empty: Array[
        SharedMemBarrier, Self.config.num_clc_pipeline_stages
    ]
    var clc_throttle_mbars: Array[
        SharedMemBarrier, Self.config.num_clc_pipeline_stages * 2
    ]
    var clc_response: Array[UInt128, Self.config.num_clc_pipeline_stages]

    # TMEM
    var tmem_dealloc_mbar: Array[SharedMemBarrier, 1]
    var tmem_addr: Array[UInt32, 1]


def _tma_tile_gmem_bytes[
    dtype: DType, other_dtype: DType, smem_elems: Int
]() -> Int:
    """Returns the global-memory bytes one TMA load of an operand tile reads.

    An mbarrier transaction count is in global-memory bytes. A packed-FP4
    operand fills `smem_elems` shared-memory bytes from half as many packed
    ones, and a barrier told to expect the shared-memory figure never
    completes.

    Parameters:
        dtype: The operand's element dtype.
        other_dtype: The other operand's element dtype.
        smem_elems: Elements in the operand's shared-memory tile.

    Returns:
        The tile's transaction size in bytes.
    """
    comptime smem_bytes = smem_elems * size_of[dtype]()
    return (
        smem_bytes // 2 if _is_packed_fp4[dtype, other_dtype]() else smem_bytes
    )


@inline(.always)
def load_AB_SFA_SFB[
    a_type: DType,
    b_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    sfa_tma_dtype: DType,  # may differ from sfa_dtype (uint16 for 4D TMA)
    sfb_tma_dtype: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    sfa_tile_shape: Coord,
    sfa_desc_shape: Coord,
    sfb_tile_shape: Coord,
    sfb_desc_shape: Coord,
    a_dim0: Int,
    a_dim1: Int,
    a_num_tiles: Int,
    a_swizzle_bytes: Int,
    b_dim0: Int,
    b_dim1: Int,
    b_num_tiles: Int,
    b_swizzle_bytes: Int,
    num_pipeline_stages: Int,
    /,
    *,
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    num_sf_k_tiles: Int,
    cta_group: Int = 1,
    k_group_size: Int = 1,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    sfa_tma_op: TMATensorTile[sfa_tma_dtype, sfa_tile_shape, sfa_desc_shape],
    sfb_tma_op: TMATensorTile[sfb_tma_dtype, sfb_tile_shape, sfb_desc_shape],
    a_smem_tiles: SMemTileArray2D[
        a_type, a_dim0, a_dim1, a_num_tiles, a_swizzle_bytes
    ],
    b_smem_tiles: SMemTileArray2D[
        b_type, b_dim0, b_dim1, b_num_tiles, b_swizzle_bytes
    ],
    sfa_smem_tiles: SMemTileArrayWithLayout[sfa_dtype, ...],
    sfb_smem_tiles: SMemTileArrayWithLayout[sfb_dtype, ...],
    load_mma_pipeline: ProducerConsumerPipeline[num_pipeline_stages],
    peer_cta_coord: Tuple[Int, Int, Int],
    work_tile_coord: Tuple[Int, Int, Int],
    a_multicast_mask: UInt16,
    b_multicast_mask: UInt16,
    iter_idx: UInt32,
    elect_one_cta: Bool,
):
    """Issues multicast TMA loads for A, B, and their scale factors (SFA, SFB) into a pipeline stage of shared memory.

    Parameters:
        a_type: Element dtype of the A operand matrix (inferred).
        b_type: Element dtype of the B operand matrix (inferred).
        sfa_dtype: Element dtype of the A scale factors (inferred).
        sfb_dtype: Element dtype of the B scale factors (inferred).
        sfa_tma_dtype: Element dtype used for the SFA TMA descriptor; may
            differ from `sfa_dtype` (for example `uint16` for 4D TMA)
            (inferred).
        sfb_tma_dtype: Element dtype used for the SFB TMA descriptor; may
            differ from `sfb_dtype` (for example `uint16` for 4D TMA)
            (inferred).
        a_tile_shape: Per-tile shape of the A TMA load (inferred).
        a_desc_shape: Full descriptor shape of the A TMA load (inferred).
        b_tile_shape: Per-tile shape of the B TMA load (inferred).
        b_desc_shape: Full descriptor shape of the B TMA load (inferred).
        sfa_tile_shape: Per-tile shape of the SFA TMA load (inferred).
        sfa_desc_shape: Full descriptor shape of the SFA TMA load
            (inferred).
        sfb_tile_shape: Per-tile shape of the SFB TMA load (inferred).
        sfb_desc_shape: Full descriptor shape of the SFB TMA load
            (inferred).
        a_dim0: Row count of each A SMEM tile (inferred).
        a_dim1: Column count of each A SMEM tile (inferred).
        a_num_tiles: Total number of A SMEM tiles across all pipeline
            stages (inferred).
        a_swizzle_bytes: Swizzle stride in bytes for the A SMEM tiles
            (inferred).
        b_dim0: Row count of each B SMEM tile (inferred).
        b_dim1: Column count of each B SMEM tile (inferred).
        b_num_tiles: Total number of B SMEM tiles across all pipeline
            stages (inferred).
        b_swizzle_bytes: Swizzle stride in bytes for the B SMEM tiles
            (inferred).
        num_pipeline_stages: Number of producer/consumer stages in the
            A/B/SFA/SFB load and MMA pipeline (inferred).
        block_tile_shape: Block tile shape as `(BM, BN, BK)` in elements.
        mma_shape: MMA atom shape as `(MMA_M, MMA_N, MMA_K)` in elements.
        num_sf_k_tiles: Number of scale-factor K-tiles loaded per
            K-group iteration.
        cta_group: Number of CTAs cooperating per MMA group (defaults
            to 1).
        k_group_size: Number of K-tiles loaded per pipeline stage
            (defaults to 1).

    Args:
        a_tma_op: TMA tensor tile descriptor for loading A from global
            memory.
        b_tma_op: TMA tensor tile descriptor for loading B from global
            memory.
        sfa_tma_op: TMA tensor tile descriptor for loading SFA (A scale
            factors) from global memory.
        sfb_tma_op: TMA tensor tile descriptor for loading SFB (B scale
            factors) from global memory.
        a_smem_tiles: SMEM tile array holding the A operand tiles.
        b_smem_tiles: SMEM tile array holding the B operand tiles.
        sfa_smem_tiles: SMEM tile array holding the A scale-factor tiles.
        sfb_smem_tiles: SMEM tile array holding the B scale-factor tiles.
        load_mma_pipeline: Producer/consumer pipeline synchronizing
            A/B/SFA/SFB loads with MMA consumption.
        peer_cta_coord: `(v, m, n)` coordinates of this CTA within the
            cluster, used to compute SMEM slice offsets for multicast
            distribution.
        work_tile_coord: `(M, N, batch)` coordinates of the output tile
            being computed.
        a_multicast_mask: Multicast bitmask selecting which CTAs receive
            the A TMA load.
        b_multicast_mask: Multicast bitmask selecting which CTAs receive
            the B TMA load.
        iter_idx: Current K-iteration index within the tile loop, in
            units of individual K-tiles.
        elect_one_cta: Whether this CTA is elected as the leader for
            mbarrier byte-count programming.
    """
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_M = mma_shape[0]
    comptime MMA_N = mma_shape[1]
    comptime MMA_K = mma_shape[2]

    comptime a_expected_bytes = _tma_tile_gmem_bytes[
        a_type, b_type, a_dim0 * a_dim1
    ]()
    comptime b_expected_bytes = _tma_tile_gmem_bytes[
        b_type, a_type, b_dim0 * b_dim1
    ]()
    comptime sfa_expected_bytes = (
        type_of(sfa_smem_tiles).tile_size * size_of[sfa_dtype]()
    )
    comptime sfb_expected_bytes = (
        type_of(sfb_smem_tiles).tile_size * size_of[sfb_dtype]()
    )

    # Leader CTAs expect SMEM from itself and their peers
    comptime expected_bytes = (
        cta_group
        * (
            a_expected_bytes
            + b_expected_bytes
            + sfa_expected_bytes
            + sfb_expected_bytes
        )
    ) * k_group_size

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[1].static_value
    comptime b_tma_rows = b_desc_shape.Ts[1].static_value

    var stage = load_mma_pipeline.producer_stage()
    var tma_mbar = load_mma_pipeline.producer_mbar(stage)
    var a_gmem_slice_coord = (
        peer_cta_coord[2] * a_tma_rows + work_tile_coord[0] * BM
    )
    var b_gmem_slice_coord = (
        peer_cta_coord[1] * b_tma_rows
        + peer_cta_coord[0] * BN
        + work_tile_coord[1] * MMA_N
    )
    var batch_coord = work_tile_coord[2]

    # Wait until MMA (consumer) has used the buffer.
    load_mma_pipeline.wait_consumer()

    if elect_one_sync():
        if elect_one_cta:
            tma_mbar[].expect_bytes(Int32(expected_bytes))

        for jj in range(k_group_size):
            var j = UInt32(jj)
            var offset = stage * UInt32(k_group_size) + j
            var a_smem_tile = a_smem_tiles[offset]
            var b_smem_tile = b_smem_tiles[offset]
            var sfa_smem_tile = sfa_smem_tiles[offset]
            var sfb_smem_tile = sfb_smem_tiles[offset]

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

            a_tma_op.async_multicast_load_3d[cta_group](
                a_smem_slice,
                tma_mbar[],
                (
                    Int(iter_idx + j) * BK,
                    a_gmem_slice_coord,
                    batch_coord,
                ),
                a_multicast_mask,
            )

            b_tma_op.async_multicast_load_3d[cta_group](
                b_smem_slice,
                tma_mbar[],
                (
                    Int(iter_idx + j) * BK,
                    b_gmem_slice_coord,
                    batch_coord,
                ),
                b_multicast_mask,
            )
            # 4D uint16 TMA for SF (avoids 2x overfetch from 16-byte innermost)
            # View the same SMEM tile as uint16 for the TMA copy.
            var sfa_smem_u16 = sfa_smem_tile.bitcast[sfa_tma_dtype]()
            sfa_tma_op.async_copy_4d[cta_group](
                sfa_smem_u16,
                tma_mbar[],
                (
                    0,
                    Int(iter_idx + j) * num_sf_k_tiles,
                    work_tile_coord[0] * (BM // SF_MN_GROUP_SIZE),
                    batch_coord,
                ),
            )

            # View the same SMEM tile as uint16 for the TMA copy.
            var sfb_smem_u16 = sfb_smem_tile.bitcast[sfb_tma_dtype]()
            sfb_tma_op.async_copy_4d[cta_group](
                sfb_smem_u16,
                tma_mbar[],
                (
                    0,
                    Int(iter_idx + j) * num_sf_k_tiles,
                    (work_tile_coord[1] * MMA_N) // SF_MN_GROUP_SIZE,
                    batch_coord,
                ),
            )


@inline(.always)
def _prefetch_weight_tiles[
    a_type: DType,
    b_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    sfa_tma_dtype: DType,
    sfb_tma_dtype: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    sfa_tile_shape: Coord,
    sfa_desc_shape: Coord,
    sfb_tile_shape: Coord,
    sfb_desc_shape: Coord,
    a_dim0: Int,
    a_dim1: Int,
    a_num_tiles: Int,
    a_swizzle_bytes: Int,
    b_dim0: Int,
    b_dim1: Int,
    b_num_tiles: Int,
    b_swizzle_bytes: Int,
    num_pipeline_stages: Int,
    /,
    *,
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    num_sf_k_tiles: Int,
    cta_group: Int = 1,
    k_group_size: Int = 1,
    AB_swapped: Bool = False,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    sfa_tma_op: TMATensorTile[sfa_tma_dtype, sfa_tile_shape, sfa_desc_shape],
    sfb_tma_op: TMATensorTile[sfb_tma_dtype, sfb_tile_shape, sfb_desc_shape],
    a_smem_tiles: SMemTileArray2D[
        a_type, a_dim0, a_dim1, a_num_tiles, a_swizzle_bytes
    ],
    b_smem_tiles: SMemTileArray2D[
        b_type, b_dim0, b_dim1, b_num_tiles, b_swizzle_bytes
    ],
    sfa_smem_tiles: SMemTileArrayWithLayout[sfa_dtype, ...],
    sfb_smem_tiles: SMemTileArrayWithLayout[sfb_dtype, ...],
    load_mma_pipeline: ProducerConsumerPipeline[num_pipeline_stages],
    peer_cta_coord: Tuple[Int, Int, Int],
    work_tile_coord: Tuple[Int, Int, Int],
    a_multicast_mask: UInt16,
    b_multicast_mask: UInt16,
    stage: UInt32,
    tma_mbar: MbarPtr,
    iter_idx: UInt32,
    elect_one_cta: Bool,
):
    """Phase 1 of PDL weight prefetch: waits for the pipeline slot, sets full
    expected_bytes on the barrier, then issues weight-side TMA loads only.
    The caller must call producer_step() after this returns.
    AB_swapped=False: weight = B + SFB. AB_swapped=True: weight = A + SFA.
    """
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_N = mma_shape[1]

    comptime a_expected_bytes = _tma_tile_gmem_bytes[
        a_type, b_type, a_dim0 * a_dim1
    ]()
    comptime b_expected_bytes = _tma_tile_gmem_bytes[
        b_type, a_type, b_dim0 * b_dim1
    ]()
    comptime sfa_expected_bytes = (
        type_of(sfa_smem_tiles).tile_size * size_of[sfa_dtype]()
    )
    comptime sfb_expected_bytes = (
        type_of(sfb_smem_tiles).tile_size * size_of[sfb_dtype]()
    )
    comptime expected_bytes = (
        cta_group
        * (
            a_expected_bytes
            + b_expected_bytes
            + sfa_expected_bytes
            + sfb_expected_bytes
        )
    ) * k_group_size

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[1].static_value
    comptime b_tma_rows = b_desc_shape.Ts[1].static_value

    var a_gmem_slice_coord = (
        peer_cta_coord[2] * a_tma_rows + work_tile_coord[0] * BM
    )
    var b_gmem_slice_coord = (
        peer_cta_coord[1] * b_tma_rows
        + peer_cta_coord[0] * BN
        + work_tile_coord[1] * MMA_N
    )
    var batch_coord = work_tile_coord[2]

    load_mma_pipeline.wait_consumer()

    if elect_one_sync():
        if elect_one_cta:
            tma_mbar[].expect_bytes(Int32(expected_bytes))

        for jj in range(k_group_size):
            var j = UInt32(jj)
            var offset = stage * UInt32(k_group_size) + j

            comptime if not AB_swapped:
                var b_smem_tile = b_smem_tiles[offset]
                var b_smem_slice = type_of(b_smem_tile)(
                    b_smem_tile.unsafe_ptr().unsafe_offset(
                        peer_cta_coord[1] * b_tma_load_size
                    ),
                    b_smem_tile.layout,
                )
                b_tma_op.async_multicast_load_3d[cta_group](
                    b_smem_slice,
                    tma_mbar[],
                    (
                        Int(iter_idx + j) * BK,
                        b_gmem_slice_coord,
                        batch_coord,
                    ),
                    b_multicast_mask,
                )
                var sfb_smem_tile = sfb_smem_tiles[offset]
                var sfb_smem_u16 = sfb_smem_tile.bitcast[sfb_tma_dtype]()
                sfb_tma_op.async_copy_4d[cta_group](
                    sfb_smem_u16,
                    tma_mbar[],
                    (
                        0,
                        Int(iter_idx + j) * num_sf_k_tiles,
                        (work_tile_coord[1] * MMA_N) // SF_MN_GROUP_SIZE,
                        batch_coord,
                    ),
                )
            else:
                var a_smem_tile = a_smem_tiles[offset]
                var a_smem_slice = type_of(a_smem_tile)(
                    a_smem_tile.unsafe_ptr().unsafe_offset(
                        peer_cta_coord[2] * a_tma_load_size
                    ),
                    a_smem_tile.layout,
                )
                a_tma_op.async_multicast_load_3d[cta_group](
                    a_smem_slice,
                    tma_mbar[],
                    (
                        Int(iter_idx + j) * BK,
                        a_gmem_slice_coord,
                        batch_coord,
                    ),
                    a_multicast_mask,
                )
                var sfa_smem_tile = sfa_smem_tiles[offset]
                var sfa_smem_u16 = sfa_smem_tile.bitcast[sfa_tma_dtype]()
                sfa_tma_op.async_copy_4d[cta_group](
                    sfa_smem_u16,
                    tma_mbar[],
                    (
                        0,
                        Int(iter_idx + j) * num_sf_k_tiles,
                        work_tile_coord[0] * (BM // SF_MN_GROUP_SIZE),
                        batch_coord,
                    ),
                )


@inline(.always)
def _complete_activation_tiles[
    a_type: DType,
    b_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    sfa_tma_dtype: DType,
    sfb_tma_dtype: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    sfa_tile_shape: Coord,
    sfa_desc_shape: Coord,
    sfb_tile_shape: Coord,
    sfb_desc_shape: Coord,
    a_dim0: Int,
    a_dim1: Int,
    a_num_tiles: Int,
    a_swizzle_bytes: Int,
    b_dim0: Int,
    b_dim1: Int,
    b_num_tiles: Int,
    b_swizzle_bytes: Int,
    /,
    *,
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    num_sf_k_tiles: Int,
    cta_group: Int = 1,
    k_group_size: Int = 1,
    AB_swapped: Bool = False,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    sfa_tma_op: TMATensorTile[sfa_tma_dtype, sfa_tile_shape, sfa_desc_shape],
    sfb_tma_op: TMATensorTile[sfb_tma_dtype, sfb_tile_shape, sfb_desc_shape],
    a_smem_tiles: SMemTileArray2D[
        a_type, a_dim0, a_dim1, a_num_tiles, a_swizzle_bytes
    ],
    b_smem_tiles: SMemTileArray2D[
        b_type, b_dim0, b_dim1, b_num_tiles, b_swizzle_bytes
    ],
    sfa_smem_tiles: SMemTileArrayWithLayout[sfa_dtype, ...],
    sfb_smem_tiles: SMemTileArrayWithLayout[sfb_dtype, ...],
    peer_cta_coord: Tuple[Int, Int, Int],
    work_tile_coord: Tuple[Int, Int, Int],
    a_multicast_mask: UInt16,
    b_multicast_mask: UInt16,
    stage: UInt32,
    tma_mbar: MbarPtr,
    iter_idx: UInt32,
):
    """Phase 2 of PDL weight prefetch: issues activation-side TMA loads into
    the barrier established by _prefetch_weight_tiles. Call after
    wait_on_dependent_grids(). No pipeline operations: caller owns step().
    AB_swapped=False: activation = A + SFA. AB_swapped=True: activation = B + SFB.
    """
    comptime BM = block_tile_shape[0]
    comptime BN = block_tile_shape[1]
    comptime BK = block_tile_shape[2]
    comptime MMA_N = mma_shape[1]

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[1].static_value
    comptime b_tma_rows = b_desc_shape.Ts[1].static_value

    var a_gmem_slice_coord = (
        peer_cta_coord[2] * a_tma_rows + work_tile_coord[0] * BM
    )
    var b_gmem_slice_coord = (
        peer_cta_coord[1] * b_tma_rows
        + peer_cta_coord[0] * BN
        + work_tile_coord[1] * MMA_N
    )
    var batch_coord = work_tile_coord[2]

    if elect_one_sync():
        for jj in range(k_group_size):
            var j = UInt32(jj)
            var offset = stage * UInt32(k_group_size) + j

            comptime if not AB_swapped:
                var a_smem_tile = a_smem_tiles[offset]
                var a_smem_slice = type_of(a_smem_tile)(
                    a_smem_tile.unsafe_ptr().unsafe_offset(
                        peer_cta_coord[2] * a_tma_load_size
                    ),
                    a_smem_tile.layout,
                )
                a_tma_op.async_multicast_load_3d[cta_group](
                    a_smem_slice,
                    tma_mbar[],
                    (
                        Int(iter_idx + j) * BK,
                        a_gmem_slice_coord,
                        batch_coord,
                    ),
                    a_multicast_mask,
                )
                var sfa_smem_tile = sfa_smem_tiles[offset]
                var sfa_smem_u16 = sfa_smem_tile.bitcast[sfa_tma_dtype]()
                sfa_tma_op.async_copy_4d[cta_group](
                    sfa_smem_u16,
                    tma_mbar[],
                    (
                        0,
                        Int(iter_idx + j) * num_sf_k_tiles,
                        work_tile_coord[0] * (BM // SF_MN_GROUP_SIZE),
                        batch_coord,
                    ),
                )
            else:
                var b_smem_tile = b_smem_tiles[offset]
                var b_smem_slice = type_of(b_smem_tile)(
                    b_smem_tile.unsafe_ptr().unsafe_offset(
                        peer_cta_coord[1] * b_tma_load_size
                    ),
                    b_smem_tile.layout,
                )
                b_tma_op.async_multicast_load_3d[cta_group](
                    b_smem_slice,
                    tma_mbar[],
                    (
                        Int(iter_idx + j) * BK,
                        b_gmem_slice_coord,
                        batch_coord,
                    ),
                    b_multicast_mask,
                )
                var sfb_smem_tile = sfb_smem_tiles[offset]
                var sfb_smem_u16 = sfb_smem_tile.bitcast[sfb_tma_dtype]()
                sfb_tma_op.async_copy_4d[cta_group](
                    sfb_smem_u16,
                    tma_mbar[],
                    (
                        0,
                        Int(iter_idx + j) * num_sf_k_tiles,
                        (work_tile_coord[1] * MMA_N) // SF_MN_GROUP_SIZE,
                        batch_coord,
                    ),
                )


@inline(.always)
def consumer_main_loop[
    accum_type: DType,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    a_dim0: Int,
    a_dim1: Int,
    a_num_tiles: Int,
    a_swizzle_bytes: Int,
    b_dim0: Int,
    b_dim1: Int,
    b_num_tiles: Int,
    b_swizzle_bytes: Int,
    a_swizzle: TensorMapSwizzle,
    b_swizzle: TensorMapSwizzle,
    transpose_b: Bool,
    pipeline_stages: Int,
    scaling_kind: UMMAKind,
    /,
    *,
    block_tile_shape: Tuple[Int, Int, Int],
    mma_shape: Tuple[Int, Int, Int],
    SFA_NUM_COLS: Int,
    SFB_NUM_COLS: Int,
    cta_group: Int = 1,
    cluster_shape: Tuple[Int, Int, Int] = (1, 1, 1),
    k_group_size: Int = 1,
](
    tmem_addr: UInt32,
    sfa_tmem: UInt32,
    sfb_tmem: UInt32,
    a_smem_tiles: SMemTileArray2D[
        a_type, a_dim0, a_dim1, a_num_tiles, a_swizzle_bytes
    ],
    b_smem_tiles: SMemTileArray2D[
        b_type, b_dim0, b_dim1, b_num_tiles, b_swizzle_bytes
    ],
    sfa_smem_tiles: SMemTileArrayWithLayout[sfa_dtype, ...],
    sfb_smem_tiles: SMemTileArrayWithLayout[sfb_dtype, ...],
    load_mma_pipeline: ProducerConsumerPipeline[pipeline_stages],
    mma_op: MmaOpSM100_BlockScaled_SS[
        c_type,
        a_type,
        b_type,
        sfa_dtype,
        sfb_dtype,
        scaling_kind,
        block_tile_shape,
        mma_shape,
        accum_type=accum_type,
        cta_group=cta_group,
        cluster_shape=cluster_shape,
        a_swizzle=a_swizzle,
        b_swizzle=b_swizzle,
        transpose_b=transpose_b,
    ],
    elect_one_warp: Bool,
    iter_idx: UInt32,
    k_start: UInt32,
    work_tile_coord: Tuple[Int, Int],
):
    """TileTensor-based consumer_main_loop for block-scaled MMA.

    Accepts SMemTileArray2D for A/B tiles and SMemTileArrayWithLayout for
    scale factor tiles, calling the TileTensor MMA path.
    """
    comptime MMA_N = mma_shape[1]

    # Compute sfb_tmem_adj from work_tile_coord.
    var sfb_tmem_adj: UInt32
    comptime if MMA_N in (64, 192):
        sfb_tmem_adj = UInt32(umod(work_tile_coord[1], 2)) * 2
    else:
        sfb_tmem_adj = UInt32(0)

    var stage = load_mma_pipeline.consumer_stage()

    load_mma_pipeline.wait_producer()

    if elect_one_sync():
        for jj in range(k_group_size):
            var j = UInt32(jj)
            var offset = stage * UInt32(k_group_size) + j
            var a_smem_tile = a_smem_tiles[offset]
            var b_smem_tile = b_smem_tiles[offset]
            var sfa_smem_tile = sfa_smem_tiles[offset]
            var sfb_smem_tile = sfb_smem_tiles[offset]

            var sfa_tmem_offset = sfa_tmem + offset * UInt32(SFA_NUM_COLS)
            var sfb_tmem_offset = sfb_tmem + offset * UInt32(SFB_NUM_COLS)

            mma_op.mma(
                a_smem_tile,
                b_smem_tile,
                sfa_smem_tile,
                sfb_smem_tile,
                tmem_addr,
                sfa_tmem_offset,
                sfb_tmem_offset,
                init_c=(
                    (iter_idx + j) == k_start
                ),  # Initialize C on first iteration
                sfb_tmem_adj=sfb_tmem_adj,
            )
        mma_op.commit(load_mma_pipeline.consumer_mbar(stage))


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
@__llvm_arg_metadata(sfa_tma_op, `nvvm.grid_constant`)
@__llvm_arg_metadata(sfb_tma_op, `nvvm.grid_constant`)
@__name(
    StaticString(config.get_kernel_name())
    + StaticString("_epilogue_fn" if has_epilogue_fn else "")
    + StaticString("_compute_fn" if has_compute_fn else ""),
)
def blackwell_block_scaled_tma_umma_warp_specialized_kernel[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    sfa_dtype: DType,
    sfb_dtype: DType,
    a_tile_shape: Coord,
    a_desc_shape: Coord,
    b_tile_shape: Coord,
    b_desc_shape: Coord,
    c_tile_shape: Coord,
    c_desc_shape: Coord,
    sfa_tma_dtype: DType,  # may differ from sfa_dtype (e.g. uint16 for 4D SF TMA)
    sfb_tma_dtype: DType,
    sfa_tile_shape: Coord,
    sfa_desc_shape: Coord,
    sfb_tile_shape: Coord,
    sfb_desc_shape: Coord,
    transpose_b: Bool,
    config: BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ],
    # Need because nvvm.cluster_dim only takes StaticTuple
    cluster_shape: Coord[Int, Int, Int] = Coord[Int, Int, Int](1, 1, 1),
    pdl_level: PDLLevel = PDLLevel(),
    max_profiled_tiles_per_SM: UInt32 = 0,
    *,
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    a_tma_op: TMATensorTile[a_type, a_tile_shape, a_desc_shape],
    b_tma_op: TMATensorTile[b_type, b_tile_shape, b_desc_shape],
    c_tma_op: TMATensorTile[c_type, c_tile_shape, c_desc_shape],
    sfa_tma_op: TMATensorTile[sfa_tma_dtype, sfa_tile_shape, sfa_desc_shape],
    sfb_tma_op: TMATensorTile[sfb_tma_dtype, sfb_tile_shape, sfb_desc_shape],
    cluster_dim: StaticTuple[Int32, 3],
    mnk: StaticTuple[UInt32, 3],
    workspace: Span[UInt64, MutUnsafeUntrackedOrigin],
    alpha: Float32,
    c_ptr: MutPointer[Scalar[c_type], MutAnyOrigin],
    c_row_stride: UInt32,
    counter_slot: Int32,
    splitk_scratch: MutPointer[Scalar[DType.float32], MutUnsafeUntrackedOrigin],
    splitk_scratch_counters: MutPointer[UInt32, MutUnsafeUntrackedOrigin],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
):
    """Implements the warp-specialized block-scaled matmul kernel for SM100 GPUs using TMA for global-to-shared loads and UMMA for tensor core MMA.

    With `config.num_split_k > 1` the grid's z extent indexes K splits instead
    of the batch. The splits of a tile exchange fp32 partials through
    the kernel's fp32 partials (a device global, one slice per `counter_slot`)
    and sum them in the epilogue, which stores C through `c_ptr`. A negative
    `counter_slot` means the context has no slot: the partials and the
    zero-initialized tile counters are then the per-call `splitk_scratch` and
    `splitk_scratch_counters`. Otherwise `c_ptr`, `c_row_stride`,
    `counter_slot` and the scratch pointers are unused.
    """
    comptime assert transpose_b, "only support k-major B"

    comptime register_based_epilogue = config.register_based_epilogue

    comptime num_output_warps = 4

    comptime SCHEDULER_THREADS = WARP_SIZE
    comptime TMA_LOAD_THREADS = WARP_SIZE
    comptime MMA_THREADS = WARP_SIZE
    comptime EPILOGUE_THREADS = num_output_warps * WARP_SIZE
    comptime CLUSTER_SIZE = config.cluster_shape[0] * config.cluster_shape[1]
    comptime clc_producer_arv_count = 1
    comptime clc_consumer_arv_count = SCHEDULER_THREADS + CLUSTER_SIZE * (
        TMA_LOAD_THREADS + MMA_THREADS + EPILOGUE_THREADS
    )

    comptime clc_throttle_producer_arv_count = TMA_LOAD_THREADS
    comptime clc_throttle_consumer_arv_count = SCHEDULER_THREADS

    comptime accum_pipeline_producer_arv_count = 1
    comptime accum_pipeline_consumer_arv_count = (
        config.cta_group * EPILOGUE_THREADS
    )

    comptime BM = config.block_tile_shape[0]
    comptime BN = config.block_tile_shape[1]
    comptime BK = config.block_tile_shape[2]
    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    # For ld from TMEM, use same per-stage stride in column field.
    comptime NUM_TMEM_COLS = 512
    comptime SFA_NUM_COLS = config.num_sf_k_tiles * (BM // 32)
    comptime SFB_NUM_COLS = config.num_sf_k_tiles * (
        align_up(MMA_N, SF_MN_GROUP_SIZE) // 32
    )
    comptime stage_stride_cols = config.mma_shape[1]

    comptime assert (
        (
            config.num_sf_k_tiles == 1
            and config.scaling_kind == UMMAKind.KIND_MXF8F6F4
        )
        or (
            config.num_sf_k_tiles == 2
            and config.scaling_kind == UMMAKind.KIND_MXF4
        )
        or (
            config.num_sf_k_tiles == 4
            and config.scaling_kind == UMMAKind.KIND_MXF4NVF4
        )
    ), "Only support MXF8F6F4 (k=1), MXF4 (k=2), or MXF4NVF4 (k=4)"

    comptime assert (
        config.num_accum_pipeline_stages * MMA_N
        + (SFA_NUM_COLS + SFB_NUM_COLS) * config.num_pipeline_stages
        <= NUM_TMEM_COLS
    ), "sfa_tmem and sfb_tmem exceed tmem_cols"

    comptime num_m_mmas = BM // (config.mma_shape[0] // config.cta_group)
    comptime num_n_mmas = BN // (config.mma_shape[1] // config.cta_group)
    comptime num_k_mmas = BK // config.mma_shape[2]

    comptime CLUSTER_M = config.cluster_shape[0]
    comptime CLUSTER_N = config.cluster_shape[1]

    comptime a_tma_load_size = _idx_product[a_desc_shape]()
    comptime b_tma_load_size = _idx_product[b_desc_shape]()
    comptime a_tma_rows = a_desc_shape.Ts[1].static_value
    comptime b_tma_rows = b_desc_shape.Ts[1].static_value

    comptime SmemType = B200BlockScaledMatmulSmem[
        a_type,
        b_type,
        c_type,
        sfa_dtype,
        sfb_dtype,
        transpose_b,
        config=config,
    ]

    ref smem_storage = external_memory[
        UInt8,
        address_space=.shared,
        alignment=128,
    ]().unsafe_bitcast[SmemType]()[]

    ref a_smem_storage = smem_storage.a_smem
    ref b_smem_storage = smem_storage.b_smem
    ref c_smem_storage = smem_storage.c_smem
    ref sfa_smem_storage = smem_storage.sfa_smem
    ref sfb_smem_storage = smem_storage.sfb_smem
    ref tma_mma_mbars_storage = smem_storage.tma_mma_mbars
    ref accum_mbars_storage = smem_storage.accum_mbars
    ref clc_mbars_full_storage = smem_storage.clc_mbars_full
    ref clc_mbars_empty_storage = smem_storage.clc_mbars_empty
    ref clc_response_storage = smem_storage.clc_response
    ref clc_throttle_storage = smem_storage.clc_throttle_mbars
    ref tmem_addr_storage = smem_storage.tmem_addr
    ref tmem_dealloc_mbar_storage = smem_storage.tmem_dealloc_mbar

    # TileTensor-based view of C SMEM for TileWriter epilogue.
    comptime output_m = config.output_tile_shape[0]
    comptime output_n = config.output_tile_shape[1]
    var c_tiles = SMemTileArray2DRowMajor[
        c_type, output_m, output_n, config.num_output_stages, 128
    ](c_smem_storage.unsafe_ptr())

    # Structured epilogue configuration.
    comptime opc = OutputPipelineConfig(
        config.num_accum_pipeline_stages, stage_stride_cols, config.cta_group
    )
    comptime TileWriterType = TileWriter[
        a_type=a_type,
        accum_type=.float32,
        block_tile_shape=config.block_tile_shape,
        mma_shape=(
            config.mma_shape[0],
            config.mma_shape[1],
            config.mma_shape[2],
        ),
        opc=opc,
        c_swizzle=config.c_swizzle,
        transpose_c=config.AB_swapped,
        c_smem_dim0=output_m,
        c_smem_dim1=output_n,
        num_output_stages=config.num_output_stages,
        num_output_warps=num_output_warps,
        batched=True,
    ]
    comptime OutputStageType = OutputStage[opc]

    # TileTensor views of shared memory for both TMA producer and MMA consumer.
    # SMemTileArray2D uses internal_k_major which matches tile_layout_k_major.
    # This requires transpose_b=True (enforced by block_scaled_dispatch).
    comptime assert (
        transpose_b
    ), "SMemTileArray2D uses K-major layout; transpose_b must be True"
    comptime num_ab_tiles = config.num_pipeline_stages
    var a_smem_tt = SMemTileArray2D[
        a_type,
        BM,
        BK,
        num_ab_tiles,
        config.a_swizzle.bytes(),
    ](a_smem_storage.unsafe_ptr())
    var b_smem_tt = SMemTileArray2D[
        b_type,
        BN,
        BK,
        num_ab_tiles,
        config.b_swizzle.bytes(),
    ](b_smem_storage.unsafe_ptr())

    # SF tile dimensions from shared helpers (avoids duplicating atom math).
    comptime sf_bk = SF_K_GROUP_SIZE[config.vec_sf_size] * config.num_sf_k_tiles
    comptime sfa_d0 = sf_tile_dim0[BM]
    comptime sfa_d1 = sf_tile_dim1[sf_bk, config.vec_sf_size]
    comptime sfb_mn = align_up(MMA_N, SF_MN_GROUP_SIZE)
    comptime sfb_d0 = sf_tile_dim0[sfb_mn]
    comptime sfb_d1 = sfa_d1  # Same K-dim computation

    comptime num_sf_tiles = config.num_pipeline_stages
    var sfa_smem_tt = SMemTileArrayWithLayout[
        sfa_dtype,
        internal_sf_k_major[sfa_d0, sfa_d1],
        num_sf_tiles,
    ](sfa_smem_storage.unsafe_ptr())
    var sfb_smem_tt = SMemTileArrayWithLayout[
        sfb_dtype,
        internal_sf_k_major[sfb_d0, sfb_d1],
        num_sf_tiles,
    ](sfb_smem_storage.unsafe_ptr())

    # Load warp as producer and mma warp as consumer
    # Dependence on MMA input in SMEM.
    # Consumer phase = 1 so that producer's wait on consumer passes trivially
    # at the start when buffer is empty.
    var load_mma_pipeline = ProducerConsumerPipeline[
        config.num_pipeline_stages // config.k_group_size
    ](
        tma_mma_mbars_storage.unsafe_ptr(),
    )

    # MMA warp as producer and Output warp as consumer.
    # Dependence on MMA output in TMEM.
    var mma_output_pipeline = ProducerConsumerPipeline[opc.num_stages](
        accum_mbars_storage.unsafe_ptr(),
    )

    # Load warp as producer and scheduler warp as consumer.
    # No data dependence. Introduce dependence to prevent CLC goes too ahead.
    # In the extreme case, all ctas keep querying next work simultaneously,
    # there will be no guarantee they get balanced number of tiles.
    var load_clc_pipeline = ProducerConsumerPipeline[
        config.num_clc_pipeline_stages
    ](
        clc_throttle_storage.unsafe_ptr(),
    )

    var ptr_tmem_addr: MutPointer[
        UInt32, origin_of(tmem_addr_storage), address_space=.shared
    ] = tmem_addr_storage.ptr()

    var clc_response = clc_response_storage.unsafe_ptr()
    var clc_full_mbar: MutPointer[
        SharedMemBarrier,
        origin_of(clc_mbars_full_storage),
        address_space=.shared,
    ] = clc_mbars_full_storage.unsafe_ptr()
    var clc_empty_mbar: MutPointer[
        SharedMemBarrier,
        origin_of(clc_mbars_empty_storage),
        address_space=.shared,
    ] = clc_mbars_empty_storage.unsafe_ptr()

    var tmem_dealloc_mbar = tmem_dealloc_mbar_storage.ptr()

    # hardcode to float32 for now as we only support FP32 accumulation for block scaled matmul
    # TODO: (KERN-2238) replace with get_accum_type[a_type]() when KERN-2238 is fixed and we can return FP32 for FP4-E2M1
    comptime accum_type = DType.float32

    var warp_id = get_warp_id()
    var elect_one_warp = warp_id == 0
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
        sfa_tma_op.prefetch_descriptor()
        sfb_tma_op.prefetch_descriptor()

        load_mma_pipeline.init_mbars(
            Int32(1),
            Int32(
                config.cluster_shape[0] // config.cta_group
                + config.cluster_shape[1]
                - 1
            ),
        )
        mma_output_pipeline.init_mbars(
            Int32(accum_pipeline_producer_arv_count),
            Int32(accum_pipeline_consumer_arv_count),
        )
        load_clc_pipeline.init_mbars(
            Int32(clc_throttle_producer_arv_count),
            Int32(clc_throttle_consumer_arv_count),
        )

        tmem_dealloc_mbar[].init(Int32(EPILOGUE_THREADS * config.cta_group))

        comptime for i in range(config.num_clc_pipeline_stages):
            clc_full_mbar.unsafe_offset(i)[].init(Int32(clc_producer_arv_count))
            clc_empty_mbar.unsafe_offset(i)[].init(
                Int32(clc_consumer_arv_count)
            )

    fence_mbarrier_init()

    comptime if CLUSTER_SIZE > 1:
        cluster_arrive_relaxed()

    var clc_pipe_producer_state = PipelineState[config.num_clc_pipeline_stages](
        0, 1, 0
    )
    var clc_pipe_consumer_state = PipelineState[
        config.num_clc_pipeline_stages
    ]()

    var mma_op = MmaOpSM100_BlockScaled_SS[
        c_type,
        a_type,
        b_type,
        sfa_dtype,
        sfb_dtype,
        config.scaling_kind,
        config.block_tile_shape,
        (config.mma_shape[0], config.mma_shape[1], config.mma_shape[2]),
        accum_type=accum_type,
        cta_group=config.cta_group,
        cluster_shape=config.cluster_shape,
        a_swizzle=config.a_swizzle,
        b_swizzle=config.b_swizzle,
        transpose_b=True,
    ]()

    var scheduler = TileScheduler[
        num_stages=config.num_clc_pipeline_stages,
        cluster_shape=config.cluster_shape,
        block_swizzle_size=config.block_swizzle_size,
        rasterize_order=config.raster_order,
    ](cluster_dim, clc_response, clc_full_mbar, clc_empty_mbar)

    var work_info = scheduler.initial_work_info()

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

    comptime batched = config.num_split_k == 1
    comptime assert batched or (
        config.num_clc_pipeline_stages == 0
        and config.AB_swapped
        and not has_epilogue_fn
        and not has_compute_fn
    ), "split-K needs a single wave, swapped A and B, and no fused epilogue"
    var num_iters: UInt32 = ceildiv(mnk[2], UInt32(BK))
    # A split covers a whole number of K groups; the last may be shorter.
    var k_iter0 = UInt32(0)
    comptime if not batched:
        var iters_per_split = UInt32(
            splitk_k_tiles_per_split(
                Int(num_iters), config.num_split_k, config.k_group_size
            )
        )
        k_iter0 = UInt32(block_idx.z) * iters_per_split
        num_iters = min(iters_per_split, num_iters - k_iter0)

    comptime MatmulProfilerType = MatmulProfileWarp[
        _, max_profiled_tiles_per_SM
    ]

    comptime if CLUSTER_SIZE > 1:
        cluster_wait()
    else:
        barrier()

    if WarpRole.is_main_load():
        with MatmulProfilerType[0](workspace, 0):
            var required_clc_query = True
            var first_tile_pf_done = UInt32(0)

            comptime if pdl_level > PDLLevel.OFF and config.prefetch_tiles_n > 0:
                comptime assert (
                    config.prefetch_tiles_n
                    <= config.num_pipeline_stages // config.k_group_size
                ), "prefetch_tiles_n must not exceed num_group_pipeline_stages"

                var prefetch_stages = Array[UInt32, config.prefetch_tiles_n](
                    uninitialized=True
                )
                var pf_work_coord = (
                    Int(work_info.m),
                    Int(work_info.n),
                    Int(work_info.k_start) if batched else 0,
                )

                # Phase 1: prefetch weight K-groups before PDL wait. The
                # weights (and weight scales) must be loaded straight from
                # the checkpoint, never written by a predecessor grid.
                comptime for pf in range(config.prefetch_tiles_n):
                    if UInt32(pf * config.k_group_size) < num_iters:
                        prefetch_stages[pf] = load_mma_pipeline.producer_stage()
                        _prefetch_weight_tiles[
                            block_tile_shape=config.block_tile_shape,
                            mma_shape=(
                                config.mma_shape[0],
                                config.mma_shape[1],
                                config.mma_shape[2],
                            ),
                            num_sf_k_tiles=config.num_sf_k_tiles,
                            cta_group=config.cta_group,
                            k_group_size=config.k_group_size,
                            AB_swapped=config.AB_swapped,
                        ](
                            a_tma_op,
                            b_tma_op,
                            sfa_tma_op,
                            sfb_tma_op,
                            a_smem_tt,
                            b_smem_tt,
                            sfa_smem_tt,
                            sfb_smem_tt,
                            load_mma_pipeline,
                            peer_cta_coord,
                            pf_work_coord,
                            a_multicast_mask,
                            b_multicast_mask,
                            prefetch_stages[pf],
                            load_mma_pipeline.producer_mbar(
                                prefetch_stages[pf]
                            ),
                            k_iter0 + UInt32(pf * config.k_group_size),
                            elect_one_cta,
                        )
                        load_mma_pipeline.producer_step()

                wait_on_dependent_grids()

                # Phase 2: complete activation K-groups after PDL wait
                comptime for pf in range(config.prefetch_tiles_n):
                    if UInt32(pf * config.k_group_size) < num_iters:
                        _complete_activation_tiles[
                            block_tile_shape=config.block_tile_shape,
                            mma_shape=(
                                config.mma_shape[0],
                                config.mma_shape[1],
                                config.mma_shape[2],
                            ),
                            num_sf_k_tiles=config.num_sf_k_tiles,
                            cta_group=config.cta_group,
                            k_group_size=config.k_group_size,
                            AB_swapped=config.AB_swapped,
                        ](
                            a_tma_op,
                            b_tma_op,
                            sfa_tma_op,
                            sfb_tma_op,
                            a_smem_tt,
                            b_smem_tt,
                            sfa_smem_tt,
                            sfb_smem_tt,
                            peer_cta_coord,
                            pf_work_coord,
                            a_multicast_mask,
                            b_multicast_mask,
                            prefetch_stages[pf],
                            load_mma_pipeline.producer_mbar(
                                prefetch_stages[pf]
                            ),
                            k_iter0 + UInt32(pf * config.k_group_size),
                        )

                first_tile_pf_done = min(
                    UInt32(config.prefetch_tiles_n),
                    num_iters // UInt32(config.k_group_size),
                )
            else:
                comptime if pdl_level > PDLLevel.OFF:
                    wait_on_dependent_grids()

            while work_info.is_valid():
                # CLC throttle prevents each CTA from going a few waves ahead.
                if is_first_cta_in_cluster and required_clc_query:
                    load_clc_pipeline.wait_consumer()
                    var load_clc_producer_state = (
                        load_clc_pipeline.producer_stage()
                    )
                    _ = load_clc_pipeline.producer_mbar(
                        load_clc_producer_state
                    )[].arrive()
                    load_clc_pipeline.producer_step()

                # DO TMA LOAD: first tile starts after prefetched K-groups
                for i in range(
                    first_tile_pf_done,
                    num_iters // UInt32(config.k_group_size),
                ):
                    load_AB_SFA_SFB[
                        block_tile_shape=config.block_tile_shape,
                        mma_shape=(
                            config.mma_shape[0],
                            config.mma_shape[1],
                            config.mma_shape[2],
                        ),
                        num_sf_k_tiles=config.num_sf_k_tiles,
                        cta_group=config.cta_group,
                        k_group_size=config.k_group_size,
                    ](
                        a_tma_op,
                        b_tma_op,
                        sfa_tma_op,
                        sfb_tma_op,
                        a_smem_tt,
                        b_smem_tt,
                        sfa_smem_tt,
                        sfb_smem_tt,
                        load_mma_pipeline,
                        peer_cta_coord,
                        (
                            Int(work_info.m),
                            Int(work_info.n),
                            Int(work_info.k_start) if batched else 0,
                        ),
                        a_multicast_mask,
                        b_multicast_mask,
                        k_iter0 + i * UInt32(config.k_group_size),
                        elect_one_cta,
                    )
                    load_mma_pipeline.producer_step()

                first_tile_pf_done = 0  # subsequent tiles load all K-groups

                syncwarp()
                var next_work_info = scheduler.fetch_next_work(
                    work_info, clc_pipe_consumer_state
                )
                work_info = next_work_info
                clc_pipe_consumer_state.step()

            # Prevent CTA to exit when a peer CTA is still working on mma.
            comptime for i in range(
                config.num_pipeline_stages // config.k_group_size
            ):
                load_mma_pipeline.wait_consumer()
                load_mma_pipeline.producer_step()

    # With no CLC pipeline stages each SM only processes its initial work, so
    # there is nothing to schedule. KERN-3311: fold that into the condition
    # rather than `return`ing -- a return would skip the cluster exit barrier
    # at the end of this kernel, leaving it divergent (undefined behavior).
    comptime has_clc_scheduling = config.num_clc_pipeline_stages != 0
    if (
        has_clc_scheduling
        and WarpRole.is_scheduler()
        and is_first_cta_in_cluster
    ):
        with MatmulProfilerType[1](workspace, 0):
            var required_clc_query = True

            comptime if pdl_level > PDLLevel.OFF:
                wait_on_dependent_grids()

            while work_info.is_valid():
                if required_clc_query:
                    load_clc_pipeline.wait_producer()
                    var load_clc_consumer_stage = (
                        load_clc_pipeline.consumer_stage()
                    )
                    _ = load_clc_pipeline.consumer_mbar(
                        load_clc_consumer_stage
                    )[].arrive()
                    load_clc_pipeline.consumer_step()

                    # advance to next work
                    clc_pipe_producer_state = scheduler.advance_to_next_work(
                        clc_pipe_producer_state
                    )

                # scheduler fetch next work
                var next_work_info = scheduler.fetch_next_work(
                    work_info, clc_pipe_consumer_state
                )

                work_info = next_work_info
                clc_pipe_consumer_state.step()

            # make sure all pipes are empty before kernel exit
            comptime for i in range(config.num_clc_pipeline_stages):
                clc_empty_mbar.unsafe_offset(
                    clc_pipe_producer_state.index()
                )[].wait(clc_pipe_producer_state.phase())
                clc_pipe_producer_state.step()

    if WarpRole.is_mma():
        with MatmulProfilerType[2](workspace, 0):
            tcgen05_alloc[Int32(config.cta_group)](ptr_tmem_addr, max_tmem_cols)
            syncwarp()
            # non blocking, arrives and proceeds
            named_barrier_arrive[Int32(MMA_THREADS + EPILOGUE_THREADS)](1)

            var tmem_addr = ptr_tmem_addr[]
            var sfa_tmem = tmem_addr + UInt32(
                config.num_accum_pipeline_stages * MMA_N
            )
            var sfb_tmem = sfa_tmem + UInt32(SFA_NUM_COLS) * UInt32(
                config.num_pipeline_stages
            )

            while work_info.is_valid():
                # scheduler fetch next work
                var next_work_info = scheduler.fetch_next_work(
                    work_info, clc_pipe_consumer_state
                )
                clc_pipe_consumer_state.step()
                # DO MMA
                if elect_one_cta:
                    var mma_output_mma_stage = (
                        mma_output_pipeline.producer_stage()
                    )
                    mma_output_pipeline.wait_consumer()
                    var tmem_offset = tmem_addr + (
                        mma_output_mma_stage * UInt32(stage_stride_cols)
                    )

                    for i in range(num_iters // UInt32(config.k_group_size)):
                        consumer_main_loop[
                            block_tile_shape=config.block_tile_shape,
                            mma_shape=(
                                config.mma_shape[0],
                                config.mma_shape[1],
                                config.mma_shape[2],
                            ),
                            SFA_NUM_COLS=SFA_NUM_COLS,
                            SFB_NUM_COLS=SFB_NUM_COLS,
                            cta_group=config.cta_group,
                            cluster_shape=config.cluster_shape,
                            k_group_size=config.k_group_size,
                        ](
                            tmem_offset,
                            sfa_tmem,
                            sfb_tmem,
                            a_smem_tt,
                            b_smem_tt,
                            sfa_smem_tt,
                            sfb_smem_tt,
                            load_mma_pipeline,
                            mma_op,
                            elect_one_warp,
                            i * UInt32(config.k_group_size),
                            0,
                            work_tile_coord=(
                                Int(work_info.m),
                                Int(work_info.n),
                            ),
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

            # KERN-3311: with cta_group=2 the peer CTA never issues MMA -- the
            # leader's multicast commit lands in both CTAs' TMEM -- so this warp
            # would reach the TMEM dealloc handshake without a hardware-backed
            # signal that the leader's MMA finished. Wait on the accumulator
            # barrier the epilogue waits on. Gated to no CLC stages, where each
            # cluster launch produces exactly one tile (stage 0).
            comptime if (
                config.cta_group == 2 and config.num_clc_pipeline_stages == 0
            ):
                if not elect_one_cta:
                    mma_output_pipeline.wait_producer()

            tcgen05_release_allocation_lock[Int32(config.cta_group)]()

            # wait for epilogue to finish
            tmem_dealloc_mbar[].wait()

            comptime if pdl_level > PDLLevel.OFF:
                launch_dependent_grids()

            tcgen05_dealloc[Int32(config.cta_group)](tmem_addr, max_tmem_cols)

    if WarpRole.is_epilogue():
        # A closure can read what the predecessor grid writes, such as a
        # residual. These warps skip the load warp's wait, and the barriers
        # after that wait do not keep their read-only loads below it (see
        # `wait_on_dependent_grids`).
        comptime if pdl_level > PDLLevel.OFF and (
            has_epilogue_fn or has_compute_fn or not batched
        ):
            wait_on_dependent_grids()
        named_barrier[Int32(MMA_THREADS + EPILOGUE_THREADS)](1)
        var tmem_addr = ptr_tmem_addr[]
        var tile_writer = TileWriterType(Pointer(to=c_tma_op))

        var tile_idx = 0

        while work_info.is_valid():
            with MatmulProfilerType[3](workspace, UInt32(tile_idx)):
                # Wait for MMA to finish this stage.
                var stage_idx = mma_output_pipeline.consumer_stage()
                mma_output_pipeline.wait_producer()
                var tmem_offset = (
                    stage_idx * UInt32(stage_stride_cols) + tmem_addr
                )

                # Create OutputStage from existing pipeline state.
                var output_stage = OutputStageType.from_raw(
                    mma_output_pipeline, stage_idx, tmem_offset
                )

                # TileWriter handles: TMEM load -> alpha scale -> SMEM write
                # -> TMA store -> arrive_consumer()
                comptime if not batched:
                    # Each split parks its fp32 partial, then every split sums
                    # its slice of the tile over all splits and stores C.
                    comptime SplitKReduce = SplitKTileScheduler[
                        0,
                        (BM, MMA_N, BK),
                        config.cluster_shape,
                        num_split_k=config.num_split_k,
                    ]
                    var tile = Int(
                        work_info.m * UInt32(grid_dim.y) + work_info.n
                    )
                    var split = Int(block_idx.z)
                    # Accumulator columns are output rows (swapped A and B);
                    # those past M hold no data and skip the exchange.
                    var valid_cols = min(
                        MMA_N, max(0, Int(mnk[0]) - Int(work_info.n) * MMA_N)
                    )
                    # One partial tile per resident CTA, for each counter slot.
                    comptime assert (
                        MMA_N <= 64
                    ), "the split-K partials are sized for MMA_N <= 64"
                    comptime slot_words = B200.gpu_info().sm_count * BM * 64
                    var tile_counters: SplitKTileCounters
                    var splitk_workspace: MutPointer[
                        Scalar[DType.float32], MutAnyOrigin
                    ]
                    if counter_slot >= 0:
                        tile_counters = splitk_tile_counters().unsafe_offset(
                            Int(counter_slot) * SPLITK_SLOT_WORDS
                        )
                        splitk_workspace = rebind[
                            MutPointer[Scalar[DType.float32], MutAnyOrigin]
                        ](
                            splitk_partials[SPLITK_COUNTER_SLOTS * slot_words]()
                            .unsafe_offset(Int(counter_slot) * slot_words)
                            .unsafe_address_space_cast[AddressSpace.generic]()
                        )
                    else:
                        tile_counters = (
                            splitk_scratch_counters.unsafe_address_space_cast[
                                AddressSpace.global
                            ]()
                        )
                        splitk_workspace = rebind[
                            MutPointer[Scalar[DType.float32], MutAnyOrigin]
                        ](splitk_scratch)
                    SplitKReduce.store_partial_slot_at(
                        output_stage.tmem.address(),
                        splitk_workspace,
                        Int(thread_idx.x),
                        tile,
                        split,
                        valid_cols,
                    )
                    output_stage.pipeline.arrive_consumer[config.cta_group](
                        output_stage.index
                    )
                    SplitKReduce.reduce_slice_at[
                        transpose_c=config.AB_swapped,
                        pieces_per_batch=max(1, 96 // (4 * config.num_split_k)),
                        monotonic_counters=True,
                    ](
                        splitk_workspace,
                        tile_counters,
                        c_ptr,
                        Int(c_row_stride),
                        Int(thread_idx.x),
                        tile,
                        split,
                        Int(work_info.m),
                        Int(work_info.n),
                        (mnk[0], mnk[1]),
                        alpha,
                        valid_cols,
                    )
                elif has_epilogue_fn:
                    tile_writer.write_batched(
                        c_tiles,
                        output_stage,
                        (work_info.m, work_info.n, work_info.k_start),
                        (mnk[0], mnk[1]),
                        epilogue_fn,
                        alpha,
                    )
                elif has_compute_fn:
                    tile_writer.write_batched(
                        c_tiles,
                        output_stage,
                        (work_info.m, work_info.n, work_info.k_start),
                        (mnk[0], mnk[1]),
                        compute_fn,
                        alpha,
                    )
                else:
                    tile_writer.write_batched(
                        c_tiles,
                        output_stage,
                        (work_info.m, work_info.n, work_info.k_start),
                        (mnk[0], mnk[1]),
                        alpha,
                    )
                mma_output_pipeline.consumer_step()

                var next_work_info = scheduler.fetch_next_work(
                    work_info, clc_pipe_consumer_state
                )
                work_info = next_work_info
                clc_pipe_consumer_state.step()

            tile_idx += 1

        comptime if config.cta_group == 2:
            _ = tmem_dealloc_mbar[].arrive_cluster(block_rank_in_cluster() ^ 1)
        _ = tmem_dealloc_mbar[].arrive()

    # KERN-3311: hold the cluster together until every CTA is finished. The
    # epilogue's cluster-mapped `arrive_cluster` above needs the peer CTA to
    # still be resident; if the peer retires first the arrive targets a departed
    # block (CUDBG_EXCEPTION_CLUSTER_BLOCK_NOT_PRESENT) and TMEM is then freed
    # for a pair that no longer jointly owns it. The setup-time cluster barrier
    # only orders mbarrier initialization. Gated on cta_group == 2, the only
    # config with that cross-CTA arrive.
    comptime if config.cta_group == 2:
        cluster_sync()


# =============================================================================
# TMA + Kernel Launch: operates on already-reshaped 3D TileTensors (A/B/C)
# and 5D TileTensors (scale factors)
# =============================================================================


def _check_operand_k_extent[
    operand_name: StaticString, K: Int, packed_fp4: Bool
](operand: TileTensor) raises:
    """Checks that a `(batch, rows, K)` operand spans `K` elements.

    A packed-FP4 operand holds two E2M1 values per `uint8`, so its row is
    `K // 2` bytes; every other operand holds one element per stored value. A
    static extent is checked at compile time. A dynamic one is checked before
    launch, because a row in the wrong unit reads out of bounds or hangs the
    load barrier instead of failing.

    Parameters:
        operand_name: Operand name for the error message.
        K: Reduction extent in elements.
        packed_fp4: Whether the operand is nibble-packed E2M1.

    Args:
        operand: The rank-3 operand.

    Raises:
        If a dynamic innermost extent does not span `K` elements.
    """
    comptime elems_per_value = 2 if packed_fp4 else 1
    comptime static_extent = type_of(operand).static_shape[2]
    comptime if static_extent > -1:
        comptime assert static_extent * elems_per_value == K, String(
            operand_name,
            " spans ",
            static_extent * elems_per_value,
            " K elements (innermost extent ",
            static_extent,
            ") but K = ",
            K,
        )
    else:
        var extent = Int(operand.dim[2]())
        if extent * elems_per_value != K:
            raise Error(
                operand_name,
                " spans ",
                extent * elems_per_value,
                " K elements (innermost extent ",
                extent,
                ") but K = ",
                K,
            )


def _create_tma_and_launch[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, _, _, transpose_b],
    register_based_epilogue: Bool = True,
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    a_3d: TileTensor,
    b_3d: TileTensor,
    c_3d: TileTensor,
    sfa_5d_tensor: TileTensor,
    sfb_5d_tensor: TileTensor,
    ctx: DeviceContext,
    alpha: Float32,
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
) raises:
    """Create TMA descriptors and launch the block-scaled matmul kernel.

    Takes 3D TileTensors for A/B/C and 5D TileTensors for scale factors.
    TMA descriptors and kernel launch live in the same scope to avoid
    lifetime issues with scoped TMA references.
    """
    comptime a_type = config.a_type
    comptime b_type = config.b_type
    comptime c_type = config.c_type
    comptime sfa_dtype = config.sfa_dtype
    comptime sfb_dtype = config.sfb_dtype

    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]
    comptime MMA_K = config.mma_shape[2]

    comptime BM = MMA_M // config.cta_group
    comptime BN = MMA_N // config.cta_group
    comptime BK = config.block_tile_shape[2]
    comptime cluster_shape = config.cluster_shape

    var B = Int(c_3d.dim[0]())
    var M = Int(c_3d.dim[1]())
    var N = Int(c_3d.dim[2]())
    var M_maybe_swapped = Int(a_3d.dim[1]())
    var N_maybe_swapped = Int(b_3d.dim[1]())

    comptime assert (
        ceildiv(K, BK) % config.k_group_size == 0
    ), "K iterations must be a multiple of k_group_size"

    # A split that starts at or past the last K tile would wrap its iteration
    # count and read beyond K.
    comptime total_k_tiles = ceildiv(K, BK)
    comptime assert (config.num_split_k - 1) * splitk_k_tiles_per_split(
        total_k_tiles, config.num_split_k, config.k_group_size
    ) < total_k_tiles, (
        "num_split_k leaves an empty split for this K and k_group_size;"
        " lower num_split_k"
    )

    comptime assert K % 16 == 0, String(
        t"Due to TMA limitations, K must be a multiple of 16 elements but "
        t"got K = {K}"
    )

    # K counts elements. Under W4A8 the weights stay nibble-packed in global
    # memory, K // 2 bytes per row, and the FP4 TMA copy pads them to one
    # shared-memory byte per element. `AB_swapped` has already moved the
    # weights into the A slot here, so either operand can be the packed one.
    comptime a_packed_fp4 = _is_packed_fp4[a_type, b_type]()
    comptime b_packed_fp4 = _is_packed_fp4[b_type, a_type]()
    # The FP4-only kinds keep both operands packed, and their callers pass K
    # in bytes or in elements alike (TMA zero-fills the K tiles past the row),
    # so only `kind::mxf8f6f4` has a single K unit to check.
    comptime if config.scaling_kind == UMMAKind.KIND_MXF8F6F4:
        _check_operand_k_extent["A", K, a_packed_fp4](a_3d)
        _check_operand_k_extent["B", K, b_packed_fp4](b_3d)

    # `cuTensorMapEncodeTiled` rejects a 16U4_ALIGN16B descriptor unless its
    # innermost global extent is a multiple of 128 elements and its swizzle is
    # NONE or 128B (the box check follows the descriptors). The descriptor
    # helper only `debug_assert`s the extent, which compiles out by default.
    comptime if a_packed_fp4 or b_packed_fp4:
        comptime assert K % 128 == 0, String(
            t"packed FP4 requires K to be a multiple of 128 elements but "
            t"got K = {K}"
        )
        comptime packed_swizzle = (
            config.a_swizzle if a_packed_fp4 else config.b_swizzle
        )
        comptime assert (
            packed_swizzle == TensorMapSwizzle.SWIZZLE_NONE
            or packed_swizzle == TensorMapSwizzle.SWIZZLE_128B
        ), String(
            "packed FP4 TMA requires SWIZZLE_NONE or SWIZZLE_128B but got ",
            packed_swizzle,
        )

    # A matrix TMA (from TileTensor)
    comptime a_tma_tile_shape = coord[1, BM // cluster_shape[1], BK]
    var a_tma_op = create_tensor_tile[
        a_tma_tile_shape,
        swizzle_mode=config.a_swizzle,
        __tile_shape=a_tma_tile_shape,
        unpack_fp4=a_packed_fp4,
    ](ctx, a_3d)

    # fmt: off
    # B matrix TMA (from TileTensor)
    comptime bsw_n = BN // (cluster_shape[0] // config.cta_group)
    comptime bsw_m = bsw_n if transpose_b else BK
    comptime bsw_n2 = BK if transpose_b else bsw_n
    comptime b_tma_tile_shape = coord[1, bsw_m, bsw_n2]
    var b_tma_op = create_tensor_tile[
        b_tma_tile_shape,
        swizzle_mode = config.b_swizzle,
        __tile_shape = b_tma_tile_shape,
        unpack_fp4 = b_packed_fp4,
    ](ctx, b_3d)

    # C matrix TMA (from TileTensor)
    # For MMA_M=128, output tile has 128 rows and each 64 rows belongs to one c tile.
    # https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-b
    comptime bs_m128_m = (
        64 if not config.AB_swapped else config.output_tile_shape[0]
    )
    comptime bs_m128_n = (
        config.output_tile_shape[1] if not config.AB_swapped else 64
    )
    comptime bs_use_full = MMA_M == 256 or config.cta_group == 1
    comptime bs_c_m = (
        config.output_tile_shape[0] if bs_use_full else bs_m128_m
    )
    comptime bs_c_n = (
        config.output_tile_shape[1] if bs_use_full else bs_m128_n
    )
    comptime c_tma_tile_shape = coord[1, bs_c_m, bs_c_n]

    comptime assert (not config.AB_swapped) or config.c_swizzle.bytes() == 128, "Only support 128B swizzle mode when AB_swapped is True"

    comptime bs_fin_1 = c_tma_tile_shape.Ts[1].static_value
    comptime bs_fin_2 = (
        c_tma_tile_shape.Ts[2].static_value
        if not config.AB_swapped
        else config.c_swizzle.bytes() // size_of[c_type]()
    )
    comptime c_tma_tile_shape_final = coord[1, bs_fin_1, bs_fin_2]
    var c_tma_op = create_tensor_tile[
        c_tma_tile_shape_final,
        swizzle_mode = config.c_swizzle,
        __tile_shape = c_tma_tile_shape_final,
    ](ctx, c_3d)
    # fmt: on

    comptime assert (
        not a_packed_fp4
        or type_of(a_tma_op).desc_shape.Ts[2].static_value == 128
    ) and (
        not b_packed_fp4
        or type_of(b_tma_op).desc_shape.Ts[2].static_value == 128
    ), "packed FP4 TMA requires a box of exactly 128 K elements"

    # Scale factor TMAs — use flattened 4D uint16 to avoid TMA 2× overfetch.
    #
    # SM100 TMA hardware rounds boxDim[0] up to 32 bytes minimum.
    # Original 5D tile (1, mn, k, 32, 16) has innermost=16 bytes → doubled!
    # Fix: reinterpret as 4D uint16 (1, mn, k, 256) like CUTLASS does.
    # 256 uint16 = 512 bytes innermost → boxDim[0]=256 ≤ 256 max, ≥ 32 min.
    # Total: 256 × num_sf_k_tiles = 256 × 4 = 1024 uint16 = 2048 bytes ✓
    comptime sf_atom_u16 = (
        SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K
    ) // 2  # 512 bytes / 2 = 256 uint16 elements

    # 4D uint16 views of SF tensors (same memory, reinterpreted)
    var sfa_4d_shape = Coord(
        Int64(sfa_5d_tensor.dim[0]()),
        Int64(sfa_5d_tensor.dim[1]()),
        Int64(sfa_5d_tensor.dim[2]()),
        Idx[sf_atom_u16],
    )
    var sfa_4d_layout = Layout(
        sfa_4d_shape,
        Coord(
            Int64(sfa_5d_tensor.dynamic_stride(0) // 2),
            Int64(sfa_5d_tensor.dynamic_stride(1) // 2),
            Int64(sfa_5d_tensor.dynamic_stride(2) // 2),
            Idx[1],
        ),
    )
    var sfa_4d_tensor = sfa_5d_tensor.bitcast[.uint16]().reshape(sfa_4d_layout)
    var sfb_4d_shape = Coord(
        Int64(sfb_5d_tensor.dim[0]()),
        Int64(sfb_5d_tensor.dim[1]()),
        Int64(sfb_5d_tensor.dim[2]()),
        Idx[sf_atom_u16],
    )
    var sfb_4d_layout = Layout(
        sfb_4d_shape,
        Coord(
            Int64(sfb_5d_tensor.dynamic_stride(0) // 2),
            Int64(sfb_5d_tensor.dynamic_stride(1) // 2),
            Int64(sfb_5d_tensor.dynamic_stride(2) // 2),
            Idx[1],
        ),
    )
    var sfb_4d_tensor = sfb_5d_tensor.bitcast[.uint16]().reshape(sfb_4d_layout)

    comptime sfa_tma_tile_shape = coord[
        1,
        BM // SF_MN_GROUP_SIZE,
        config.num_sf_k_tiles,
        sf_atom_u16,
    ]
    var sfa_tma_op = create_tensor_tile[
        sfa_tma_tile_shape,
        swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        __tile_shape=sfa_tma_tile_shape,
        __desc_shape=sfa_tma_tile_shape,
    ](ctx, sfa_4d_tensor)

    comptime sfb_tma_tile_shape = coord[
        1,
        align_up(MMA_N, SF_MN_GROUP_SIZE) // SF_MN_GROUP_SIZE,
        config.num_sf_k_tiles,
        sf_atom_u16,
    ]
    var sfb_tma_op = create_tensor_tile[
        sfb_tma_tile_shape,
        swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        __tile_shape=sfb_tma_tile_shape,
        __desc_shape=sfb_tma_tile_shape,
    ](ctx, sfb_4d_tensor)

    # Shared memory
    comptime SmemType = B200BlockScaledMatmulSmem[
        a_type,
        b_type,
        c_type,
        sfa_dtype,
        sfb_dtype,
        transpose_b,
        config=config,
    ]
    comptime smem_size = size_of[SmemType]()

    comptime max_profiled_tiles = max_profiled_tiles_per_SM.or_else(0)
    comptime enable_profiling = max_profiled_tiles > 0

    # Kernel instantiation
    comptime kernel = blackwell_block_scaled_tma_umma_warp_specialized_kernel[
        a_type,
        b_type,
        c_type,
        sfa_dtype,
        sfb_dtype,
        type_of(a_tma_op).tile_shape,
        type_of(a_tma_op).desc_shape,
        type_of(b_tma_op).tile_shape,
        type_of(b_tma_op).desc_shape,
        type_of(c_tma_op).tile_shape,
        type_of(c_tma_op).desc_shape,
        DType.uint16,  # sfa_tma_dtype (4D uint16 for TMA boxDim fix)
        DType.uint16,  # sfb_tma_dtype
        type_of(sfa_tma_op).tile_shape,
        type_of(sfa_tma_op).desc_shape,
        type_of(sfb_tma_op).tile_shape,
        type_of(sfb_tma_op).desc_shape,
        transpose_b,
        config=config,
        cluster_shape=config.cluster_shape,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles,
        EpilogueFnType=EpilogueFnType,
        ComputeFnType=ComputeFnType,
        has_epilogue_fn=has_epilogue_fn,
        has_compute_fn=has_compute_fn,
    ]

    # Grid and block dimensions. The z extent is the batch, or the K splits.
    var grid_dim = (
        align_up(ceildiv(M_maybe_swapped, BM), cluster_shape[0]),
        align_up(ceildiv(N_maybe_swapped, MMA_N), cluster_shape[1]),
        B if config.num_split_k == 1 else config.num_split_k,
    )

    var cluster_dim = StaticTuple[Int32, 3](
        Int32(ceildiv(grid_dim[0], cluster_shape[0])),
        Int32(ceildiv(grid_dim[1], cluster_shape[1])),
        1,
    )

    comptime load_warps = 1
    comptime mma_warps = 1
    comptime scheduler_warps = 1
    comptime epilogue_warps = 4

    var mnk = StaticTuple[UInt32, 3](UInt32(M), UInt32(N), UInt32(K))

    # Profiling workspace
    var workspace: Span[UInt64, MutUnsafeUntrackedOrigin]

    comptime if enable_profiling:
        workspace = MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].get_workspace(ctx)
    else:
        workspace = {}

    # Split-K state: the context's counter slot (see `_splitk_context`) or, for
    # a context past the last slot, per-call partials and counters cleared in
    # stream order. Unused, and left empty, without split-K.
    var counter_slot = Int32(-1)
    var scratch = Optional[DeviceBuffer[DType.float32]]()
    var scratch_counters = Optional[DeviceBuffer[DType.uint32]]()
    # Placeholders that the kernel does not read unless the slot is negative.
    var scratch_ptr = rebind[
        MutPointer[Scalar[DType.float32], MutUnsafeUntrackedOrigin]
    ](c_3d.unsafe_ptr())
    var scratch_counters_ptr = rebind[
        MutPointer[UInt32, MutUnsafeUntrackedOrigin]
    ](c_3d.unsafe_ptr())
    comptime if config.num_split_k > 1:
        if B != 1:
            raise Error("split-K does not support a batched matmul")
        var ctas = grid_dim[0] * grid_dim[1] * grid_dim[2]
        # The partials global holds one tile per CTA of a B200.
        var resident = min(
            ctx.device().multiprocessor_count(), B200.gpu_info().sm_count
        )
        if ctas > resident:
            raise Error(
                "split-K needs every CTA resident: grid of ",
                ctas,
                " CTAs on ",
                resident,
                " SMs",
            )
        var tiles = grid_dim[0] * grid_dim[1]
        if tiles > SPLITK_TILE_COUNTERS:
            raise Error(
                "split-K has ",
                SPLITK_TILE_COUNTERS,
                " tile counters; the grid has ",
                tiles,
                " tiles",
            )
        var state = _splitk_context(ctx, with_workspace=False)
        counter_slot = Int32(state.slot)
        if state.slot < 0:
            var partials = ctx.enqueue_create_buffer[DType.float32](
                ctas * BM * MMA_N
            )
            var counters = ctx.enqueue_create_buffer[DType.uint32](
                tiles * SPLITK_COUNTER_STRIDE
            )
            ctx.enqueue_memset(counters, 0)
            scratch_ptr = rebind[
                MutPointer[Scalar[DType.float32], MutUnsafeUntrackedOrigin]
            ](partials.unsafe_ptr())
            scratch_counters_ptr = rebind[
                MutPointer[UInt32, MutUnsafeUntrackedOrigin]
            ](counters.unsafe_ptr())
            scratch = partials^
            scratch_counters = counters^

    # Launch kernel
    ctx.enqueue_function[kernel](
        a_tma_op,
        b_tma_op,
        c_tma_op,
        sfa_tma_op,
        sfb_tma_op,
        cluster_dim,
        mnk,
        workspace,
        alpha,
        rebind[MutPointer[Scalar[c_type], MutAnyOrigin]](c_3d.unsafe_ptr()),
        UInt32(c_3d.dynamic_stride(1)),
        counter_slot,
        scratch_ptr,
        scratch_counters_ptr,
        execution_config=GridBlockAttributeLaunchConfig(
            grid_dim=grid_dim,
            # 1 TMA, 1 MMA, 1 Scheduler, 4 EPILOGUE warps
            block_dim=(
                32 * (load_warps + mma_warps + scheduler_warps + epilogue_warps)
            ),
            shared_mem_bytes=smem_size,
            attributes=pdl_launch_attributes(pdl_level),
        ),
        host_args=(epilogue_fn, compute_fn),
    )

    comptime if enable_profiling:
        ctx.synchronize()
        MatmulWarpSpecializationWorkSpaceManager[
            max_profiled_tiles
        ].dump_workspace_as_csv(ctx, workspace, "profile")

    _ = scratch^
    _ = scratch_counters^


def _blackwell_block_scaled_matmul_tma_umma_warp_specialized[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, sfa_dtype, sfb_dtype, transpose_b],
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    has_epilogue_fn: Bool = False,
    has_compute_fn: Bool = False,
](
    c_tensor: TileTensor,
    a_tensor: TileTensor,
    b_tensor: TileTensor,
    a_scales_tensor: TileTensor[sfa_dtype, ...],
    b_scales_tensor: TileTensor[sfb_dtype, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    alpha: Float32 = 1.0,
) raises:
    comptime assert (
        a_tensor.rank in (2, 3)
        and a_tensor.rank == b_tensor.rank == c_tensor.rank
    ), (
        "a_tensor, b_tensor, and c_tensor must have the same rank and be 2D"
        " (non-batched) or 3D (batched) TileTensors"
    )

    comptime assert transpose_b, "Only support transposed B"

    comptime assert (
        sfa_dtype == sfb_dtype
    ), "Only support same scales dtype for A and B"
    comptime assert sfa_dtype in (
        MXFP4_SF_DTYPE,
        MXFP8_SF_DTYPE,
        NVFP4_SF_DTYPE,
    ), (
        "Only support float8_e8m0fnu (MXFP8/MXFP4) or float8_e4m3fn (NVFP4)"
        " for scales"
    )

    comptime assert (
        config.scaling_kind == UMMAKind.KIND_MXF8F6F4
        or config.scaling_kind == UMMAKind.KIND_MXF4
        or config.scaling_kind == UMMAKind.KIND_MXF4NVF4
    ), "Only support MXF8F6F4, MXF4, or MXF4NVF4 for scaling kind"

    # Under `kind::mxf8f6f4` a `uint8` operand is read padded, and only the
    # W4A8 pair gets the padded TMA copy that produces that layout. Two `uint8`
    # operands would encode a legal descriptor under this kind but leave both
    # copies dense, so the tensor cores would read one nibble-packed byte per
    # element. The FP4-only kinds want exactly that dense layout.
    comptime assert config.scaling_kind != UMMAKind.KIND_MXF8F6F4 or (
        (
            config.a_type != .uint8
            or _is_packed_fp4[config.a_type, config.b_type]()
        )
        and (
            config.b_type != .uint8
            or _is_packed_fp4[config.b_type, config.a_type]()
        )
    ), String(
        (
            "kind::mxf8f6f4 accepts a nibble-packed operand only as the W4A8"
            " pair (E4M3 activations, E2M1 weights), but got a="
        ),
        config.a_type,
        " b=",
        config.b_type,
    )

    comptime assert config.cta_group in (
        1,
        2,
    ), "Only support cta_group == 1 or 2"

    comptime assert (
        config.num_split_k == 1 or not config.is_small_bn
    ), "split-K is implemented in the main block-scaled kernel only"
    comptime assert (
        config.l2_prefetch_k_groups == 0
    ), "the L2 weight prefetch is implemented in the small-BN kernel only"

    comptime assert (
        config.num_pipeline_stages % config.k_group_size == 0
    ), "num_pipeline_stages must be a multiple of k_group_size"

    comptime assert (
        a_scales_tensor.rank == b_scales_tensor.rank
    ), "a_scales and b_scales must have the same rank"

    comptime is_batched_matmul = a_scales_tensor.rank == 6

    comptime assert a_scales_tensor.rank in (
        5,
        6,
    ), "a_scales must be 5D (non-batched) or 6D (batched) tensors"

    comptime assert (
        a_scales_tensor.static_shape[3 if is_batched_matmul else 2]
        == b_scales_tensor.static_shape[3 if is_batched_matmul else 2]
        == SF_ATOM_M[0]
    ), ""
    comptime assert (
        a_scales_tensor.static_shape[4 if is_batched_matmul else 3]
        == b_scales_tensor.static_shape[4 if is_batched_matmul else 3]
        == SF_ATOM_M[1]
    ), ""
    comptime assert (
        a_scales_tensor.static_shape[5 if is_batched_matmul else 4]
        == b_scales_tensor.static_shape[5 if is_batched_matmul else 4]
        == SF_ATOM_K
    ), ""

    comptime MMA_M = config.mma_shape[0]
    comptime MMA_N = config.mma_shape[1]

    comptime if config.cta_group == 2:
        comptime assert MMA_M == 256 and MMA_N in (
            64,
            128,
            192,
            256,
        ), (
            "Only support cta_group == 2 with MMA_M == 256 and MMA_N in (64,"
            " 128, 192, 256)"
        )

    else:
        comptime assert MMA_M == 128 and MMA_N in (64, 128, 192, 256), (
            "Only support MMA_M == 128 and MMA_N in (64, 128, 256) when"
            " cta_group == 1"
        )

    # Reshape scale factors to 5D TileTensor for TMA.
    # TMA create_tensor_tile reads .layout.shape[i]() and .layout.stride[i]()
    # from the TileTensor, so we need a proper row_major 5D layout with the
    # right runtime/comptime dims.
    def _scales_5d_shape(
        scales: TileTensor,
    ) -> Coord[
        Int64,
        Int64,
        Int64,
        ComptimeInt[SF_ATOM_M[0]],
        ComptimeInt[SF_ATOM_M[1] * SF_ATOM_K],
    ]:
        comptime if is_batched_matmul:
            return Coord(
                Int64(scales.dim[0]()),
                Int64(scales.dim[1]()),
                Int64(scales.dim[2]()),
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1] * SF_ATOM_K],
            )
        else:
            return Coord(
                Int64(1),
                Int64(scales.dim[0]()),
                Int64(scales.dim[1]()),
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1] * SF_ATOM_K],
            )

    # The views keep the scales' own strides, so a batch may be a strided
    # slice of a larger scale tensor.
    def _scales_5d_stride(
        scales: TileTensor,
    ) -> Coord[
        Int64,
        Int64,
        Int64,
        ComptimeInt[SF_ATOM_M[1] * SF_ATOM_K],
        ComptimeInt[1],
    ]:
        comptime if is_batched_matmul:
            return Coord(
                Int64(scales.dynamic_stride(0)),
                Int64(scales.dynamic_stride(1)),
                Int64(scales.dynamic_stride(2)),
                Idx[SF_ATOM_M[1] * SF_ATOM_K],
                Idx[1],
            )
        else:
            return Coord(
                Int64(scales.dim[0]() * scales.dynamic_stride(0)),
                Int64(scales.dynamic_stride(0)),
                Int64(scales.dynamic_stride(1)),
                Idx[SF_ATOM_M[1] * SF_ATOM_K],
                Idx[1],
            )

    var sfa_5d_layout = Layout(
        _scales_5d_shape(a_scales_tensor), _scales_5d_stride(a_scales_tensor)
    )
    var sfa_5d_tensor = a_scales_tensor.as_imm().reshape(sfa_5d_layout)
    var sfb_5d_layout = Layout(
        _scales_5d_shape(b_scales_tensor), _scales_5d_stride(b_scales_tensor)
    )
    var sfb_5d_tensor = b_scales_tensor.as_imm().reshape(sfb_5d_layout)

    comptime if is_batched_matmul:
        _create_tma_and_launch[
            K=K,
            config=config,
            register_based_epilogue=config.register_based_epilogue,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](
            a_tensor,
            b_tensor,
            c_tensor,
            sfa_5d_tensor,
            sfb_5d_tensor,
            ctx,
            alpha,
            epilogue_fn,
            compute_fn,
        )
    else:
        _create_tma_and_launch[
            K=K,
            config=config,
            register_based_epilogue=config.register_based_epilogue,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](
            _to_batched_3d(a_tensor),
            _to_batched_3d(b_tensor),
            _to_batched_3d(c_tensor),
            sfa_5d_tensor,
            sfb_5d_tensor,
            ctx,
            alpha,
            epilogue_fn,
            compute_fn,
        )


def blackwell_block_scaled_matmul_tma_umma_warp_specialized[
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, sfa_dtype, sfb_dtype, transpose_b],
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_tensor: TileTensor,
    a_tensor: TileTensor,
    b_tensor: TileTensor,
    a_scales_tensor: TileTensor[sfa_dtype, ...],
    b_scales_tensor: TileTensor[sfb_dtype, ...],
    ctx: DeviceContext,
    alpha: Float32 = 1.0,
) raises:
    """Launch block-scaled FP8 matmul kernel on SM100.

    Computes C = scale(A) @ scale(B) where A and B are FP8 matrices with
    per-block scaling factors following MXFP8 conventions.

    A, B, C, and scale factors are all passed as TileTensors.
    A/B/C are 2D (non-batched) or 3D (batched).
    Scale factors are 5D (non-batched) or 6D (batched).

    When config.AB_swapped is True, internally swaps A and B operands
    (along with their scale factors) and transposes the output for better
    performance when M is small.

    When config.is_small_bn is True, use the small-BN kernel which is optimized for skinny GEMMs.

    A and B share a dtype, except for W4A8: `float8_e4m3fn` activations in A
    against nibble-packed E2M1 weights in B (`uint8`, `K // 2` bytes per row),
    both on E8M0 scales over 32 elements, under `kind::mxf8f6f4`. Under that
    kind `K` counts elements, so the W4A8 weight row is `K // 2` bytes.
    """
    _blackwell_block_scaled_matmul_impl[
        sfa_dtype,
        sfb_dtype,
        transpose_b,
        K=K,
        config=config,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
        has_epilogue_fn=False,
        has_compute_fn=False,
    ](
        c_tensor,
        a_tensor,
        b_tensor,
        a_scales_tensor,
        b_scales_tensor,
        no_epilogue_fn,
        no_compute_fn,
        ctx,
        alpha,
    )


def blackwell_block_scaled_matmul_tma_umma_warp_specialized[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, sfa_dtype, sfb_dtype, transpose_b],
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_tensor: TileTensor,
    a_tensor: TileTensor,
    b_tensor: TileTensor,
    a_scales_tensor: TileTensor[sfa_dtype, ...],
    b_scales_tensor: TileTensor[sfb_dtype, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
    alpha: Float32 = 1.0,
) raises:
    """Launches block-scaled matmul on SM100, delivering each output
    fragment to an epilogue closure instead of writing `c_tensor`.

    Parameters:
        EpilogueFnType: Type of `epilogue_fn`.
        sfa_dtype: Element dtype of the A scale factors.
        sfb_dtype: Element dtype of the B scale factors.
        transpose_b: Whether B is K-major; must be `True`.
        K: Contraction dimension size in elements.
        config: Kernel configuration (see the other overload).
        pdl_level: Programmatic dependent launch level.
        max_profiled_tiles_per_SM: Tiles to profile per SM, or `None`.

    Args:
        c_tensor: Output; only its shape is read.
        a_tensor: A operand, 2D or 3D (batched).
        b_tensor: B operand, 2D or 3D (batched).
        a_scales_tensor: A scale factors, 5D or 6D (batched).
        b_scales_tensor: B scale factors, 5D or 6D (batched).
        epilogue_fn: Stores each output value at its global `(m, n)`.
        ctx: Device context for kernel launch.
        alpha: Scalar multiplier applied to `A @ B`.
    """
    _blackwell_block_scaled_matmul_impl[
        sfa_dtype,
        sfb_dtype,
        transpose_b,
        K=K,
        config=config,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
        has_epilogue_fn=True,
        has_compute_fn=False,
    ](
        c_tensor,
        a_tensor,
        b_tensor,
        a_scales_tensor,
        b_scales_tensor,
        epilogue_fn,
        no_compute_fn,
        ctx,
        alpha,
    )


def blackwell_block_scaled_matmul_tma_umma_warp_specialized[
    ComputeFnType: ElementwiseComputeFn,
    //,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, sfa_dtype, sfb_dtype, transpose_b],
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
](
    c_tensor: TileTensor,
    a_tensor: TileTensor,
    b_tensor: TileTensor,
    a_scales_tensor: TileTensor[sfa_dtype, ...],
    b_scales_tensor: TileTensor[sfb_dtype, ...],
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    alpha: Float32 = 1.0,
) raises:
    """Launches block-scaled matmul on SM100, storing
    `compute_fn(idx, value)` into `c_tensor`.

    Parameters:
        ComputeFnType: Type of `compute_fn`.
        sfa_dtype: Element dtype of the A scale factors.
        sfb_dtype: Element dtype of the B scale factors.
        transpose_b: Whether B is K-major; must be `True`.
        K: Contraction dimension size in elements.
        config: Kernel configuration (see the other overload).
        pdl_level: Programmatic dependent launch level.
        max_profiled_tiles_per_SM: Tiles to profile per SM, or `None`.

    Args:
        c_tensor: Output, 2D or 3D (batched).
        a_tensor: A operand, 2D or 3D (batched).
        b_tensor: B operand, 2D or 3D (batched).
        a_scales_tensor: A scale factors, 5D or 6D (batched).
        b_scales_tensor: B scale factors, 5D or 6D (batched).
        compute_fn: Transforms each output value before it is stored.
        ctx: Device context for kernel launch.
        alpha: Scalar multiplier applied to `A @ B`.
    """
    _blackwell_block_scaled_matmul_impl[
        sfa_dtype,
        sfb_dtype,
        transpose_b,
        K=K,
        config=config,
        pdl_level=pdl_level,
        max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
        has_epilogue_fn=False,
        has_compute_fn=True,
    ](
        c_tensor,
        a_tensor,
        b_tensor,
        a_scales_tensor,
        b_scales_tensor,
        no_epilogue_fn,
        compute_fn,
        ctx,
        alpha,
    )


def _blackwell_block_scaled_matmul_impl[
    EpilogueFnType: ElementwiseEpilogueFn,
    ComputeFnType: ElementwiseComputeFn,
    //,
    sfa_dtype: DType,
    sfb_dtype: DType,
    transpose_b: Bool,
    *,
    K: Int,
    config: BlockScaledMatmulConfig[_, _, _, sfa_dtype, sfb_dtype, transpose_b],
    pdl_level: PDLLevel = PDLLevel.ON,
    max_profiled_tiles_per_SM: Optional[UInt32] = None,
    has_epilogue_fn: Bool,
    has_compute_fn: Bool,
](
    c_tensor: TileTensor,
    a_tensor: TileTensor,
    b_tensor: TileTensor,
    a_scales_tensor: TileTensor[sfa_dtype, ...],
    b_scales_tensor: TileTensor[sfb_dtype, ...],
    epilogue_fn: EpilogueFnType,
    compute_fn: ComputeFnType,
    ctx: DeviceContext,
    alpha: Float32,
) raises:
    comptime assert not (
        has_epilogue_fn and has_compute_fn
    ), "pass either an epilogue or a compute closure, not both"
    comptime a_type = config.a_type
    comptime b_type = config.b_type
    comptime if a_type != b_type:
        comptime assert is_w4a8_operand_pair[a_type, b_type](), String(
            (
                "A and B must share a dtype, or be the W4A8 pair"
                " (float8_e4m3fn activations, uint8 E2M1 weights), but got a="
            ),
            a_type,
            " b=",
            b_type,
        )
        comptime assert (
            sfa_dtype == MXFP8_SF_DTYPE
            and sfb_dtype == MXFP8_SF_DTYPE
            and config.scaling_kind == UMMAKind.KIND_MXF8F6F4
        ), (
            "W4A8 requires E8M0 scales on both operands and kind::mxf8f6f4."
            " NVFP4 (E4M3 scales over 16 elements) exists only under"
            " kind::mxf4nvf4, which takes E2M1 on both operands, so it cannot"
            " be mixed with E4M3 activations"
        )
        comptime assert not config.is_small_bn, (
            "the small-BN block-scaled kernel does not support W4A8: it lacks"
            " the padded FP4 TMA copy and its byte accounting"
        )

    comptime if config.is_small_bn:
        _blackwell_block_scaled_matmul_small_bn_impl[
            K=K,
            config=config,
            pdl_level=pdl_level,
            max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
            has_epilogue_fn=has_epilogue_fn,
            has_compute_fn=has_compute_fn,
        ](
            c_tensor,
            a_tensor,
            b_tensor,
            a_scales_tensor,
            b_scales_tensor,
            epilogue_fn,
            compute_fn,
            ctx,
            alpha,
        )

    else:
        comptime if config.AB_swapped:
            # When both A and B are K-major, C = A @ B'.
            # If we swap A and B: D = B @ A', and D' = (B @ A')' = A @ B' = C.
            # So swapping + transposing the output gives the same result.
            # The transpose is handled by transpose_c = config.AB_swapped in the
            # kernel.
            comptime new_config = config.swap_AB_type()
            _blackwell_block_scaled_matmul_tma_umma_warp_specialized[
                sfb_dtype,
                sfa_dtype,
                transpose_b,
                K=K,
                config=new_config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                c_tensor,
                b_tensor,
                a_tensor,
                b_scales_tensor,
                a_scales_tensor,
                epilogue_fn,
                compute_fn,
                ctx,
                alpha,
            )
        else:
            _blackwell_block_scaled_matmul_tma_umma_warp_specialized[
                sfa_dtype,
                sfb_dtype,
                transpose_b,
                K=K,
                config=config,
                pdl_level=pdl_level,
                max_profiled_tiles_per_SM=max_profiled_tiles_per_SM,
                has_epilogue_fn=has_epilogue_fn,
                has_compute_fn=has_compute_fn,
            ](
                c_tensor,
                a_tensor,
                b_tensor,
                a_scales_tensor,
                b_scales_tensor,
                epilogue_fn,
                compute_fn,
                ctx,
                alpha,
            )
